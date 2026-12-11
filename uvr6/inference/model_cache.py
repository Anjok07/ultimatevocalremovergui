"""Keep the last loaded network around, between files and between jobs.

The cache holds one loaded model (the most recent) so a batch run or a
De-mudder run reuses it instead of loading the checkpoint again for every
file and every pass. It releases the model when a different one is needed
and keeps it when the job ends, so the next job on the same
model (the usual case: another song, another try) skips the load and the
move to the device. One entry keeps GPU memory use identical to UVR5 in
ensemble runs.

A chain (a primary model with a secondary, a pre process model, a vocal
splitter, the 4 stem secondaries) needs two or more networks per file.
Rather than rebuilding each from disk every file, the network that has to
leave the device is parked: its weights move to host memory (``to("cpu")``,
an exact copy), up to the policy's ``park_bytes``, and the next request
for it moves them back instead of calling the loader. On a CPU device the
move is nothing and the park is simply a second network in RAM. Parking
happens in place, so a separator still holding a parked network holds the
host copy: a backend that runs its network after another model ran (the
Demucs pre process flow) asks the cache again right before use.

Who purges the device allocator (``devices.clear_gpu_cache``, a garbage
collection plus ``empty_cache``, and with it ``resources.trim_host_heap``:
milliseconds on the CPU after the startup freeze, up to a few tenths of a
second with a device allocator):

- the cache itself, when it moves a network off the device to make room
  for another, so two networks never sit on the device together.
- the job, through ``settle()`` when it ends. The end
  of a job is a decision of the resource policy
  (``ResourcePolicy.at_job_end``, read from the performance profile and
  how the job ended): a job that ended as it should (done, stopped) on the
  Auto, Custom or Maximum Throughput profile keeps the networks and the
  allocator's cached blocks, nothing is collected or handed back. Under
  memory pressure the allocator is purged once, and when the purge was
  not enough the networks go too (a release, with its own purge). The
  Conservative Memory profile releases everything at every end (UVR5's
  way).
- ``release()`` on a failure (an out of memory error's half built tensors
  included, through ``settle(state=FAILED)`` or a direct call), at the
  application's end, or when a model is to be unloaded.

Nothing else purges. The backends do not, the per file loop does not, and
the pipeline's error path does not purge on its own, because the release
that follows it would do the same work again. ``last_settle`` says in
words what the last settle did (the log reads it).
"""
from __future__ import annotations

import logging
import os
import sys
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Hashable

from uvr6.inference import device as devices
from uvr6.inference import resources
from uvr6.inference import timing

log = logging.getLogger(__name__)


def _modules(obj) -> list:
    """The torch modules inside a cached object: the object itself, or the modules of a tuple such
    as MDX-Net's (network, parameters). An ONNX Runtime session has none and is parked as it is."""
    torch = sys.modules.get("torch")
    if torch is None:
        return []
    if isinstance(obj, torch.nn.Module):
        return [obj]
    if isinstance(obj, (tuple, list)):
        return [item for item in obj if isinstance(item, torch.nn.Module)]
    return []


def _tensor_bytes(module) -> int:
    """The bytes the module's weights take. A layer that learns its shape on the first pass has
    weights with no size before that pass, and asking for it raises (a classic MDX-Net model, an
    ONNX file turned into torch, has such batch norms). Those weights hold nothing yet and count
    as nothing, so a model stopped while it loads can still leave the cache."""
    total = 0
    for group in (module.parameters(), module.buffers()):
        for t in group:
            try:
                total += t.numel() * t.element_size()
            except ValueError:
                continue
    return total


def _home_device(module):
    """Where the module's weights live (None for a module without tensors)."""
    for t in module.parameters():
        return t.device
    for t in module.buffers():
        return t.device
    return None


def _file_size(key: Hashable) -> int:
    """A size for an object without tensors (a session): its model file, named in the key."""
    if isinstance(key, tuple):
        for part in key:
            if isinstance(part, (str, os.PathLike)) and os.path.isfile(part):
                return os.path.getsize(part)
    return 0


def _device_of(key: Hashable):
    """The device a cache key names ("cuda", "cuda:1", "cpu", "mps", "privateuseone:0"), None when it names
    none. A key on the CPU says so: None would make a CPU run read the memory of the current
    NVIDIA card, which starts CUDA for nothing and, with that card full of another program, unloads
    the CPU's network at every switch."""
    if isinstance(key, tuple):
        for part in key:
            if isinstance(part, str) and part.startswith("cuda"):
                return part
        for part in key:
            if isinstance(part, str) and (part == "cpu" or part.startswith(("mps", "privateuseone"))):
                return part
    return None


def _on_gpu_session(obj: Any) -> bool:
    """An ONNX Runtime session whose first provider is not the CPU's."""
    providers = getattr(obj, "get_providers", None)
    if not callable(providers):
        return False
    try:
        names = providers()
    except Exception:  # noqa: BLE001
        return False
    return bool(names) and names[0] != "CPUExecutionProvider"


@dataclass
class _Parked:
    obj: Any
    homes: list = field(default_factory=list)   # (module, device) pairs to move back
    size: int = 0


class ModelCache:
    def __init__(self, max_items: int = 1, policy: resources.ResourcePolicy | None = None):
        self.max_items = max(1, max_items)
        self.policy = policy if policy is not None else resources.DEFAULT
        self._items: dict[Hashable, Any] = {}
        self._order: list[Hashable] = []
        self._parked: dict[Hashable, _Parked] = {}   # insertion order = age
        self._lock = threading.Lock()
        self.hits = 0              # found loaded
        self.misses = 0            # built by the loader
        self.evictions = 0         # moved off the device for another network
        self.revivals = 0          # moved back from the park instead of built
        self.last_settle = ""      # what the last settle did, for the log

    # ------------------------------------------------------------------ the one call the backends make
    def get_or_load(self, key: Hashable, loader: Callable[[], Any]) -> Any:
        with self._lock:
            if key in self._items:
                self.hits += 1
                self._order.remove(key)
                self._order.append(key)
                return self._items[key]
        # Evict before loading so two networks never sit on the GPU at once
        # (UVR5 freed each model before loading the next).
        evicted = []
        with self._lock:
            while len(self._order) >= self.max_items:
                old = self._order.pop(0)
                evicted.append((old, self._items.pop(old, None)))
            parked = self._parked.pop(key, None)
        if evicted:
            self.evictions += len(evicted)
            for old, item in evicted:
                self._park(old, item)
            del evicted, item
            devices.clear_gpu_cache()
        model = None
        if parked is not None:
            try:
                with timing.stage(timing.MODEL_LOAD):
                    model = self._revive(parked)
                self.revivals += 1
            except Exception as e:  # noqa: BLE001
                # the parked network could not go back to its card (out of memory, a device that
                # failed): it is let go and loaded fresh from its file, the same weights, so the run
                # goes on instead of stopping
                log.warning("a parked network could not go back to its device (%s), it is loaded again", e)
                resources.unload(parked.obj)
                del parked
                devices.clear_gpu_cache()
        if model is None:
            self.misses += 1
            with timing.stage(timing.MODEL_LOAD):
                model = loader()
        with self._lock:
            self._items[key] = model
            self._order.append(key)
        return model

    def holds(self, key: Hashable) -> bool:
        with self._lock:
            return key in self._items

    def keys(self) -> list:
        with self._lock:
            return list(self._order)

    def parked(self) -> list:
        with self._lock:
            return list(self._parked)

    # ------------------------------------------------------------------ parking
    def _park(self, key: Hashable, obj: Any) -> None:
        """Move an evicted object's weights off the device and keep it for the next request, or drop
        it when the policy parks nothing, memory is short, or it would not fit the budget."""
        if obj is None:
            return
        budget = self.policy.park_bytes
        if budget <= 0 or not self.policy.keep_models:
            resources.unload(obj)
            return
        modules = _modules(obj)
        if not modules and _on_gpu_session(obj):
            # an ONNX Runtime session on a GPU provider cannot leave the card: kept, its weights and
            # memory arena would stay there while the next network loads beside them
            resources.unload(obj)
            return
        size = resources.resident_bytes(obj)
        if size is None:
            size = sum(_tensor_bytes(m) for m in modules) if modules else _file_size(key)
        if size > budget or resources.under_pressure(self.policy, _device_of(key)):
            resources.unload(obj)
            return
        homes = []
        if resources.park(obj):            # the object moved its own resources off the device
            modules = []
        for module in modules:
            home = _home_device(module)
            if home is None:
                continue
            if home.type != "cpu":
                try:
                    module.to("cpu")
                except Exception as e:  # noqa: BLE001
                    # a device that failed cannot give its weights back: the network is let go
                    # instead of parked, so a run on the CPU is never stopped by it
                    log.warning("a cached network could not leave its device (%s) and was released", e)
                    resources.unload(obj)
                    return
            homes.append((module, home))
        dropped = []
        with self._lock:
            self._parked[key] = _Parked(obj, homes, size)
            while sum(p.size for p in self._parked.values()) > budget:
                oldest = next(iter(self._parked))
                if oldest == key:
                    break
                dropped.append(self._parked.pop(oldest))
        for item in dropped:
            resources.unload(item.obj)
        log.debug("parked %s (%d MB)", key, size // (1024 ** 2))

    @staticmethod
    def _revive(parked: _Parked) -> Any:
        for module, home in parked.homes:
            module.to(home)
        resources.revive(parked.obj)
        return parked.obj

    # ------------------------------------------------------------------ the job's end
    def settle(self, policy: resources.ResourcePolicy | None = None, state: str = resources.JobEnd.DONE) -> str:
        """The job ended in ``state`` (done, stopped, failed): do what the policy decides for it
        (``ResourcePolicy.at_job_end``) and say what happened in ``last_settle``.

        keep: nothing happens, the networks and the allocator's cached blocks wait for the next
        job. purge: the allocator's blocks go back and the host heap is trimmed, then the pressure
        is read again and the networks are released when the purge was not enough (the policy's
        PRESSURE state: the networks go before anything fails). release: everything goes, the
        allocator purged once, as a failed job does."""
        policy = policy if policy is not None else self.policy
        self.policy = policy
        pressure = None
        if state != resources.JobEnd.FAILED and policy.keep_models:
            pressure = resources.under_pressure(policy, self._last_device())   # on the networks' own card
        decision, reason = policy.at_job_end(state, pressure)
        if decision == resources.PURGE:
            devices.clear_gpu_cache()
            resources.trim_host_heap()
            still = resources.under_pressure(policy, self._last_device())
            if still:
                decision, reason = resources.RELEASE, f"{still}, still after the purge"
        if decision == resources.RELEASE:
            self.release(purge=True)
            self.last_settle = f"released ({reason})"
        elif decision == resources.PURGE:
            self.last_settle = f"purged ({reason})"
        else:
            self.last_settle = "kept"
        log.debug("job %s: %s", state, self.last_settle)
        return self.last_settle

    def release(self, purge: bool = True) -> None:
        """Drop every loaded and parked network. With ``purge`` the allocator is purged once, whether
        or not the cache held anything: a failed load leaves its pieces behind too. ``last_settle``
        says "released" afterwards (``settle`` adds the reason when it is the caller), so a job
        that failed never reads as "kept" in the log."""
        with self._lock:
            items = list(self._items.values()) + [p.obj for p in self._parked.values()]
            self._items.clear()
            self._order.clear()
            self._parked.clear()
        for item in items:
            resources.unload(item)
        del items
        if purge:
            devices.clear_gpu_cache()
            resources.trim_host_heap()
        self.last_settle = "released"

    def _last_device(self):
        with self._lock:
            keys = list(self._order) + list(self._parked)
        for key in reversed(keys):
            device = _device_of(key)
            if device is not None:
                return device
        return None

    def __len__(self) -> int:
        return len(self._items)
