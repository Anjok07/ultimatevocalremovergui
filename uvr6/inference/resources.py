"""The resource policy: what stays loaded between jobs,
and when memory is given back.

One policy for the whole application instead of cleanup calls scattered over the backends. The
states it knows:

    NORMAL        the last network stays loaded between jobs (the next job on the same model
                  skips the load and the move to the device), and the allocator keeps its cached
                  blocks too: the next job on the same model (another song, another try) finds
                  the memory it needs already mapped instead of asking the driver again. Nothing
                  is handed back per chunk or per file, and nothing at the
                  end of a job either, unless memory is short (see ``at_job_end``)
    MODEL SWITCH  a job needs another network: the one held leaves the device first, so two
                  networks never sit on the device together (the cache's own
                  rule). Its weights are parked in host memory, up to ``park_bytes``, so a
                  chain (a primary model with a secondary, a pre process model, a vocal splitter)
                  moves each network back instead of rebuilding it from disk for every file. The
                  allocator is purged once per switch, so the old network's blocks are free for
                  the new one
    PRESSURE      the host or the device is short of memory at the end of a job: the allocator's
                  cached blocks go back first (a purge), and when that is not enough the networks
                  are dropped too, before anything fails
    OOM           a job ran out of memory: the allocator is purged and the model's memory settings
                  step down, but only through settings that give the same audio (the batch
                  sizes). A setting that would change the result (a segment, Demucs' split mode)
                  is taken only with the user's permission, never silently
    FAILED        a job failed (an out of memory error included): everything is released and the
                  allocator purged, whatever the profile, so a half built network or the tensors
                  of the chunk in flight never survive the error

The end of a job is one explicit decision, ``ResourcePolicy.at_job_end(state)``, read from the
performance profile and how the job ended (``JobEnd``: done, stopped, failed):

    profile                     done / stopped                          failed
    Auto, Custom                keep, under pressure purge              release
    Maximum Throughput          keep (and park twice as much)           release
    Conservative Memory         release (UVR5's way)                    release

    keep      nothing happens: the networks stay, the allocator keeps its blocks, no garbage
              collection, no malloc_trim
    purge     the allocator's cached blocks go back to the driver and the host heap is trimmed,
              the networks stay. The cache reads the pressure again afterwards and releases the
              networks when the purge was not enough
    release   the networks go (loaded and parked), then the allocator is purged

A stop is not a failure: a stopped job keeps what a finished job keeps. The Conservative Memory
profile keeps UVR5's way: every network is dropped when the job ends and nothing is parked.

Memory pressure (``under_pressure``) reads the host (psutil), the CUDA device (``mem_get_info``)
and on Apple Silicon the unified memory through the ``torch.mps`` metrics that exist in the
installed torch (``driver_allocated_memory`` against ``recommended_max_memory``), each one
feature detected: a torch without one of them gives no answer for that side, never an error.

A backend can take part through its loaded object, by methods it may define (none is required,
the cache finds torch modules on its own):

    unload()          called when the object leaves the cache for good: free what it holds
    resident_bytes()  what parking it would hold in host memory (the budget), an int
    park()            move its own resources off the device for a while, return True when done
                      (the cache then leaves its modules alone)
    revive()          the object is wanted on the device again, after park()

Through these hooks a backend with workspaces or a runtime session of its own tells the cache
how its residency works instead of the cache guessing.
"""
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass

log = logging.getLogger(__name__)

NORMAL = "normal"
MODEL_SWITCH = "model switch"
PRESSURE = "pressure"
OOM = "oom"

# the end of job decisions (``ResourcePolicy.at_job_end``)
KEEP = "keep"          # nothing: the networks stay, the allocator keeps its cached blocks
PURGE = "purge"        # the allocator's cached blocks go back and the host heap is trimmed, the networks stay
RELEASE = "release"    # the networks go, loaded and parked, then the allocator is purged
DECISIONS = (KEEP, PURGE, RELEASE)

HOST_RESERVE_FRACTION = 0.08      # below this share of the host's RAM free, memory is short at the job's end
HOST_RESERVE_BYTES = 1536 * 1024 ** 2
DEVICE_RESERVE_FRACTION = 0.10    # the same for the device's memory (VRAM, or the unified memory on MPS)
PARK_BYTES = 1024 * 1024 ** 2     # host memory for the weights of networks parked off the device
PARK_BYTES_THROUGHPUT = 2 * PARK_BYTES   # Maximum Throughput parks more generously: a chain of big networks fits


class JobEnd:
    """How a job ended, for the end of job decision. Three plain strings, so a log line can
    show them as they are."""
    DONE = "done"          # the job finished as it should
    STOPPED = "stopped"    # the user stopped it: not a failure, the job cleaned up on its way out
    FAILED = "failed"      # an error, an out of memory error included
    ALL = (DONE, STOPPED, FAILED)


@dataclass(frozen=True)
class ResourcePolicy:
    keep_models: bool = True              # NORMAL: the last network stays loaded between jobs
    profile: str = ""                     # the performance profile the policy came from ("" when built by hand)
    host_reserve_fraction: float = HOST_RESERVE_FRACTION
    host_reserve_bytes: int = HOST_RESERVE_BYTES
    device_reserve_fraction: float = DEVICE_RESERVE_FRACTION
    park_bytes: int = PARK_BYTES          # MODEL SWITCH: weights kept in host memory for the next file

    @classmethod
    def from_settings(cls, settings) -> "ResourcePolicy":
        """The policy the performance profile asks for: Conservative Memory drops the networks when
        a job ends and parks nothing (UVR5's way), Maximum Throughput keeps the last one and parks
        twice as much, Auto and Custom keep the last one with the usual park."""
        from uvr6.inference import performance as P

        profile = str(getattr(settings, "performance_profile", P.PROFILE_AUTO) or P.PROFILE_AUTO)
        if profile == P.PROFILE_CONSERVATIVE:
            return cls(keep_models=False, profile=profile, park_bytes=0)
        if profile == P.PROFILE_THROUGHPUT:
            return cls(keep_models=True, profile=profile, park_bytes=PARK_BYTES_THROUGHPUT)
        return cls(keep_models=True, profile=profile)

    def at_job_end(self, state: str = JobEnd.DONE, pressure: str | None = None) -> tuple[str, str]:
        """The decision for a job that ended in ``state``: ``(KEEP | PURGE | RELEASE, why)``.

        A failed job releases everything whatever the profile (the strong cleanup: a half built
        network, an out of memory error's leftovers). The Conservative Memory profile releases at
        every end (UVR5's way). The others keep the networks and the allocator's cached blocks,
        because the next job is usually the same model on another file, and a purge only makes it
        ask the driver (or the heap) for the same memory again. The idle footprint a purge would
        save is what the pressure path gives back when it matters (tools/perf/cache_cycle.py
        compares the two).
        Under memory pressure the answer is a purge: the cache
        gives the cached blocks back and reads the pressure again, and releases the networks only
        when the purge was not enough. ``pressure`` is the answer of ``under_pressure`` (read here
        when not given), so a caller can hand in the situation it wants decided.

        A stop is not a failure: STOPPED decides like DONE."""
        if state == JobEnd.FAILED:
            return RELEASE, "the job failed"
        if not self.keep_models:
            from uvr6.inference import performance as P

            why = "the Conservative Memory profile" if self.profile == P.PROFILE_CONSERVATIVE else "the policy keeps no network"
            return RELEASE, why
        if pressure is None:
            pressure = under_pressure(self)
        if pressure:
            return PURGE, pressure
        return KEEP, ""


DEFAULT = ResourcePolicy()


def host_memory_free() -> int | None:
    """Bytes of host memory available now (None when it cannot be read)."""
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        return None


def host_memory_total() -> int:
    try:
        import psutil

        return int(psutil.virtual_memory().total)
    except Exception:
        return 0


def _loaded_torch():
    """torch when it has been imported, else None. The policy never imports torch itself: while
    torch is not in, no device is in use and there is no device pressure to read, and importing
    it costs seconds and half a gigabyte (the window asks about pressure before any job)."""
    return sys.modules.get("torch")


def device_memory_free(device=None) -> tuple[int, int] | None:
    """(free, total) bytes of the CUDA device ``device`` ("cuda", "cuda:1"; the current one when
    not given), None without one. Read on the run's own card, so a run on a second card is
    judged by that card's memory."""
    torch = _loaded_torch()
    if torch is None:
        return None
    try:
        if device is not None and not str(device).startswith("cuda"):
            return None
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(torch.device(str(device)) if device is not None else None)
            return int(free), int(total)
    except Exception:
        pass
    return None


MPS_METRICS = (("allocated", "current_allocated_memory"),    # bytes in tensors right now
               ("driver", "driver_allocated_memory"),        # bytes the Metal driver holds for the process (cached blocks included)
               ("recommended_max", "recommended_max_memory"))  # what Metal recommends the process stay under


def mps_memory() -> dict:
    """The ``torch.mps`` memory metrics this torch offers, in bytes, by the short names of
    ``MPS_METRICS``. Each function is feature detected (``hasattr``) and each call guarded: a
    torch without MPS, without ``torch.mps``, or with some of the functions missing answers with
    what it has, down to an empty dictionary. Never raises."""
    torch = _loaded_torch()
    if torch is None:
        return {}
    backend = getattr(getattr(torch, "backends", None), "mps", None)
    try:
        if backend is None or not backend.is_available():
            return {}
    except Exception:
        return {}
    mps = getattr(torch, "mps", None)
    if mps is None:
        return {}
    out: dict[str, int] = {}
    for key, name in MPS_METRICS:
        fn = getattr(mps, name, None)
        if not callable(fn):
            continue
        try:
            out[key] = int(fn())
        except Exception as e:
            log.debug("torch.mps.%s failed: %s", name, e)
    return out


def mps_pressure(policy: "ResourcePolicy", metrics: dict | None = None) -> str:
    """Why the unified memory is short on Apple Silicon ("" when it is not, or cannot be read).
    The driver's allocation (the cached blocks included, the number that grows while the
    allocator keeps them) is held against Metal's recommended maximum with the device reserve
    fraction: fewer than that share of the recommended maximum left means pressure. Without the
    recommended maximum there is no yardstick and no answer. Without the driver number the
    tensors' own bytes stand in (a weaker signal, it leaves the cached blocks out)."""
    metrics = mps_memory() if metrics is None else metrics
    limit = metrics.get("recommended_max", 0)
    if limit <= 0:
        return ""
    used = metrics.get("driver", metrics.get("allocated"))
    if used is None:
        return ""
    left = limit - used
    if left < int(limit * policy.device_reserve_fraction):
        return f"unified memory low ({max(0, left) / 1024 ** 2:.0f} MB of the recommended maximum left)"
    return ""


def under_pressure(policy: ResourcePolicy = DEFAULT, device=None) -> str:
    """Why memory is short right now ("" when it is not): the host under its reserve, the CUDA
    device (``device``, the current one when not given) under its reserve, or the unified memory
    on Apple Silicon under its reserve."""
    free = host_memory_free()
    total = host_memory_total()
    if free is not None and total > 0:
        reserve = max(policy.host_reserve_bytes, int(total * policy.host_reserve_fraction))
        if free < reserve:
            return f"host memory low ({free / 1024 ** 2:.0f} MB free)"
    card = device_memory_free(device)
    if card is not None:
        free, total = card
        if total > 0 and free < int(total * policy.device_reserve_fraction):
            return f"device memory low ({free / 1024 ** 2:.0f} MB free)"
    return mps_pressure(policy)


def trim_host_heap() -> None:
    """Give the freed heap back to the system (``malloc_trim``). glibc keeps freed memory in its
    arenas (one per thread that allocated, so one per job thread in the window) and returns it
    only from the top of the heap, so the idle footprint can sit a hundred megabytes above what
    the process needs. A trim takes a few milliseconds. It runs with a purge or a release, not
    at every job's end: the trimmed pages are the next job's working memory and come back as
    page faults. Linux and glibc only, the other allocators return memory on their own."""
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception as e:
        log.debug("malloc_trim unavailable: %s", e)


def resident_bytes(obj) -> int | None:
    """The object's own answer to what parking it costs, or None when it has none."""
    hook = getattr(obj, "resident_bytes", None)
    if callable(hook):
        try:
            return int(hook())
        except Exception as e:
            log.debug("resident_bytes hook failed: %s", e)
    return None


def park(obj) -> bool:
    """Let the object move its own resources off the device. True when it did."""
    hook = getattr(obj, "park", None)
    if callable(hook):
        try:
            return bool(hook())
        except Exception as e:
            log.debug("park hook failed: %s", e)
    return False


def revive(obj) -> None:
    hook = getattr(obj, "revive", None)
    if callable(hook):
        try:
            hook()
        except Exception as e:
            log.debug("revive hook failed: %s", e)


def unload(obj) -> None:
    """Give a cached object the chance to free what it holds (an ``unload`` method): the hook a
    backend declares for its own resources. Errors are logged, never raised: the cache is on its
    way out either way."""
    hook = getattr(obj, "unload", None)
    if callable(hook):
        try:
            hook()
        except Exception as e:
            log.debug("unload hook failed: %s", e)


__all__ = ["ResourcePolicy", "JobEnd", "DEFAULT", "NORMAL", "MODEL_SWITCH", "PRESSURE", "OOM", "KEEP", "PURGE", "RELEASE",
           "DECISIONS", "under_pressure", "mps_memory", "mps_pressure", "MPS_METRICS", "unload", "trim_host_heap",
           "resident_bytes", "park", "revive", "host_memory_free", "device_memory_free", "PARK_BYTES", "PARK_BYTES_THROUGHPUT"]
