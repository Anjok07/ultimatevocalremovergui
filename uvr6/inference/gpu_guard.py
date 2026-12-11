"""GPU Safe Mode: what UVR does so that a run does not take a weak or troubled graphics card down
with it.

A screen can go black when a run starts, and UVR cannot see a marginal power supply or a driver
fault coming. What it can do:

    the memory guard    a run on a CUDA card stays inside the memory that was free when it began.
                        Past that, the NVIDIA driver on Windows quietly borrows system memory, the
                        card stalls, and Windows may reset a card that also drives the display.
                        With the guard the run gets an ordinary out of memory error instead, and
                        ``performance.oom_fallback`` deals with it (the batch
                        first, then, only with the user's yes, smaller pieces).
    one chunk at a time the batch sizes of the run are one, whatever the profile says
    the rest            a short pause after every chunk, a share of the time the chunk took, so
                        the card is not held at full load for minutes on end
    crash memory        a small file is written when a GPU run starts and removed when it ends,
                        however it ends. A file left behind by a process that is gone means the
                        run never finished (a black screen, a driver reset, a power cut, a kill).
                        The next run finds it, keeps a record of what was running, and Auto turns
                        the safe mode on until the user turns it off.

None of this changes the sound: batch sizes give the same audio at any value, a pause computes
nothing, and the guard only makes an error arrive where a stall would have.

The setting is ``gpu_safe_mode`` (Settings, General):

    Auto (Recommended)  off, except: after a GPU run that did not finish, everything above. On a
                        CUDA card of the lowest memory tier, the memory guard alone.
    On                  everything above, always
    Off                 nothing, and the record of an unfinished run is forgotten

This module has no Qt and never lets a failure of its own stop a run.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

from uvr6 import constants as c

log = logging.getLogger(__name__)

MODE_AUTO = "Auto (Recommended)"
MODE_ON = "On"
MODE_OFF = "Off"
MODES = (MODE_AUTO, MODE_ON, MODE_OFF)

LEVEL_NONE = "none"        # nothing is done
LEVEL_GUARD = "guard"      # the memory guard alone
LEVEL_SAFE = "safe"        # the memory guard, one chunk at a time, the rest between chunks

MARKER_PREFIX = "gpu_run_"                 # gpu_run_<process id>.json, in the user data folder
RECORD_NAME = "gpu_safe_mode.json"         # the unfinished run Auto remembers
MARKER_MAX_AGE = 30 * 24 * 3600            # a marker nobody can vouch for goes after this long

GIB = 1024 ** 3
MEMORY_MARGIN_SHARE = 0.04                 # of the card, kept free under the guard for what torch does not count
MEMORY_MARGIN_MIN = 256 * 1024 ** 2
MEMORY_FRACTION_MIN = 0.10                 # the guard never asks for less than this share of the card

REST_SHARE = 0.25                          # the pause after a chunk, as a share of the time the chunk took
REST_MAX = 0.40                            # seconds: the longest single pause
REST_FLOOR = 0.02                          # seconds: work shorter than this earns no pause

_checked: set = set()                      # the folders whose markers this process has looked at
_capped: dict = {}                         # CUDA device index -> the fraction the guard set
_capped_bytes: dict = {}                   # CUDA device index -> the bytes that fraction allows
_lift: dict = {"allowed": False}           # whether this run's guard may be lifted (Protection.liftable)


@dataclass
class Protection:
    """What a run does to go easy on the card, and why."""
    level: str = LEVEL_NONE
    mode: str = MODE_AUTO
    reason: str = ""                # a clause that completes "GPU Safe Mode is on because ..."
    memory_cap_bytes: int = 0       # what the memory guard allowed (0: no guard, or not a CUDA card)
    liftable: bool = False          # the guard may come off as the last step before an out of memory error

    @property
    def active(self) -> bool:
        return self.level != LEVEL_NONE

    @property
    def guards_memory(self) -> bool:
        return self.level in (LEVEL_GUARD, LEVEL_SAFE)

    @property
    def rest_share(self) -> float:
        return REST_SHARE if self.level == LEVEL_SAFE else 0.0

    def console_line(self) -> str:
        """One line for the user's console (empty when nothing is worth saying there)."""
        if self.level != LEVEL_SAFE:
            return ""
        why = f" because {self.reason}" if self.reason else ""
        return (f"GPU Safe Mode is on{why}. This run works one chunk at a time, stays inside the card's free memory "
                "and rests the card between chunks. It is slower and sounds the same. "
                "To change it: Settings > General > GPU Safe Mode.")

    def log_line(self) -> str:
        """One line for the Process Log, whatever the level."""
        if self.level == LEVEL_NONE:
            return f"GPU Safe Mode: off for this run (setting {self.mode})"
        what = "the memory guard" if self.level == LEVEL_GUARD else "the memory guard, one chunk at a time, a rest between chunks"
        cap = f", at most {self.memory_cap_bytes / GIB:.1f} GiB of the card" if self.memory_cap_bytes else ""
        why = f" ({self.reason})" if self.reason else ""
        return f"GPU Safe Mode: {what}{cap}{why}"


# --- crash memory -----------------------------------------------------------------------------------
def _folder(paths) -> Path | None:
    folder = getattr(paths, "user_data_dir", None)
    return Path(folder) if folder else None


def _marker(folder: Path, pid: int | None = None) -> Path:
    return folder / f"{MARKER_PREFIX}{os.getpid() if pid is None else int(pid)}.json"


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(partial, path)


def begin_run(paths, description: str = "", model: str = "") -> None:
    """A GPU run starts: leave the file that says so. ``description`` is the run's start line (the
    models, the device, the batch sizes, the free memory), kept for whoever reads the record."""
    folder = _folder(paths)
    if folder is None:
        return
    try:
        _write(_marker(folder), {"pid": os.getpid(), "started": time.time(),
                                 "started_text": time.strftime("%d %B %Y, %H:%M"),
                                 "model": str(model)[:200], "run": str(description)[:1200]})
    except OSError as e:
        log.debug("the GPU run marker could not be written: %s", e)


def forget_run(paths, pid: int) -> None:
    """The run of process ``pid`` was ended by UVR itself (a child process stopped by the user's Stop): its
    file goes, so the next run does not take a Stop for a crash and turn the protection on."""
    folder = _folder(paths)
    if folder is None:
        return
    try:
        _marker(folder, pid).unlink()
    except FileNotFoundError:
        pass
    except OSError as e:
        log.debug("the GPU run marker of a stopped run could not be removed: %s", e)


def end_run(paths) -> None:
    """The run ended (done, stopped or failed with an error UVR caught): the file goes."""
    folder = _folder(paths)
    if folder is None:
        return
    try:
        _marker(folder).unlink()
    except FileNotFoundError:
        pass
    except OSError as e:
        log.debug("the GPU run marker could not be removed: %s", e)


def collect_unfinished(paths, force: bool = False) -> dict | None:
    """Look at the markers other processes left. One whose process is gone is a run that never
    finished: it becomes the record Auto reads, and is logged. Done once per process and folder
    (``force`` looks again). Returns the record made now, if any."""
    folder = _folder(paths)
    if folder is None or (str(folder) in _checked and not force):
        return None
    _checked.add(str(folder))
    found = None
    try:
        from uvr6.paths import PROCESS_ALIVE, PROCESS_GONE, process_state

        for path in sorted(folder.glob(f"{MARKER_PREFIX}*.json")):
            try:
                pid = int(path.stem[len(MARKER_PREFIX):])
            except ValueError:
                continue
            if pid == os.getpid():
                continue
            state = process_state(pid)
            if state == PROCESS_ALIVE:
                continue                        # another copy of UVR in the middle of its run
            data = _read(path)
            age = time.time() - float(data.get("started") or path.stat().st_mtime)
            if state != PROCESS_GONE and age < MARKER_MAX_AGE:
                continue                        # the system will not say: the marker waits
            try:
                path.unlink()
            except OSError:
                continue
            if state == PROCESS_GONE and data:
                if found is None or float(data.get("started") or 0) > float(found.get("started") or 0):
                    found = data
        if found is not None:
            found = {key: found.get(key) for key in ("started", "started_text", "model", "run")}
            found["noticed"] = time.strftime("%d %B %Y, %H:%M")
            _write(folder / RECORD_NAME, {"unfinished": found})
            log.warning("a GPU run did not finish (%s): %s", found.get("started_text"), found.get("run"))
    except Exception as e:  # noqa: BLE001 (the safety net never trips a run)
        log.debug("unfinished GPU runs could not be collected: %s", e)
    return found


def recorded_trouble(paths) -> dict | None:
    """The unfinished GPU run on record, None when there is none."""
    folder = _folder(paths)
    if folder is None:
        return None
    record = _read(folder / RECORD_NAME).get("unfinished")
    return record if isinstance(record, dict) and record else None


def clear_trouble(paths) -> None:
    folder = _folder(paths)
    if folder is None:
        return
    try:
        (folder / RECORD_NAME).unlink()
    except OSError:
        pass


# --- the decision -----------------------------------------------------------------------------------
def mode_of(settings) -> str:
    mode = str(getattr(settings, "gpu_safe_mode", MODE_AUTO) or MODE_AUTO)
    return mode if mode in MODES else MODE_AUTO


def decide(settings, device, paths=None) -> Protection:
    """The protection of a run on ``device`` (a ``performance.DeviceInfo``)."""
    mode = mode_of(settings)
    try:
        if mode == MODE_OFF:
            if paths is not None:
                clear_trouble(paths)            # the user's word: a later Auto starts fresh
            return Protection(LEVEL_NONE, mode)
        if not getattr(device, "is_gpu", False):
            return Protection(LEVEL_NONE, mode)
        if mode == MODE_ON:
            return Protection(LEVEL_SAFE, mode, "it is turned on in Settings")
        if paths is not None:
            collect_unfinished(paths)
            trouble = recorded_trouble(paths)
            if trouble:
                when = str(trouble.get("started_text") or "earlier")
                model = str(trouble.get("model") or "")
                return Protection(LEVEL_SAFE, mode, f"the last GPU run did not finish ({when}{', ' + model if model else ''})")
        from uvr6.inference import performance

        if getattr(device, "backend", "") == performance.BACKEND_CUDA and getattr(device, "memory_bytes", 0) > 0 \
                and device.tier == performance.TIER_LOW:
            return Protection(LEVEL_GUARD, mode, f"a graphics card with {device.memory_bytes / GIB:.0f} GB of memory")
        if lends_system_memory(device):
            # a card that quietly borrows system memory runs many times slower than one whose batch
            # steps down, so the guard is on for every such card. It may be
            # lifted again as the last step before an out of memory error (performance.oom_fallback), so
            # it never stops a run the borrowed memory would have finished.
            return Protection(LEVEL_GUARD, mode, "Windows lends a full NVIDIA card system memory, many times slower",
                              liftable=True)
    except Exception as e:  # noqa: BLE001
        log.debug("GPU Safe Mode could not decide: %s", e)
    return Protection(LEVEL_NONE, mode)


SPILL_GUARD = True          # Auto guards the memory of every NVIDIA card on Windows (see decide)


def lends_system_memory(device) -> bool:
    """A CUDA card whose driver answers a full card with system memory instead of an error: NVIDIA's on
    Windows (the CUDA Sysmem Fallback Policy of driver 536 and later)."""
    if not SPILL_GUARD or os.name != "nt":
        return False
    try:
        from uvr6.inference import device as devices
        from uvr6.inference import performance

        if getattr(device, "backend", "") != performance.BACKEND_CUDA or getattr(device, "memory_bytes", 0) <= 0:
            return False
        return not devices.is_rocm_build()
    except Exception:  # noqa: BLE001
        return False


def apply_batches(settings, protection: Protection) -> list:
    """Safe mode runs one chunk at a time: the job's copy of the settings gets batch sizes of one.
    Returns the keys it changed."""
    changed = []
    if protection.level != LEVEL_SAFE:
        return changed
    for key in ("batch_size", "mdx_batch_size"):
        try:
            if str(getattr(settings, key, c.DEF_OPT)) != str(c.DEF_OPT):
                settings[key] = c.DEF_OPT
                changed.append(key)
        except Exception as e:  # noqa: BLE001
            log.debug("safe mode could not set %s: %s", key, e)
    return changed


# --- the memory guard -------------------------------------------------------------------------------
def _cuda_index(settings) -> int | None:
    """The index of the CUDA device the run computes on, None when it is not a CUDA run."""
    from uvr6.inference import device as devices

    choice = devices.select_device(bool(getattr(settings, "is_gpu_conversion", False)),
                                   getattr(settings, "device_set", c.DEFAULT),
                                   bool(getattr(settings, "is_use_directml", False)))
    if choice.backend != devices.CUDA:
        return None
    text = str(choice.device)
    return int(text.split(":")[-1]) if ":" in text else 0


def memory_cap(total: int, free: int, reserved: int) -> tuple[int, float]:
    """(bytes, fraction of the card) a run may hold: what UVR's allocator already has plus what is
    free now, less a margin for what torch does not count (the libraries' own workspaces)."""
    margin = max(MEMORY_MARGIN_MIN, int(total * MEMORY_MARGIN_SHARE))
    cap = max(0, int(reserved) + int(free) - margin)
    fraction = min(1.0, max(MEMORY_FRACTION_MIN, cap / total)) if total > 0 else 1.0
    return int(fraction * total), fraction


def limit_memory(settings, protection: Protection) -> int:
    """Put the memory guard on the run's CUDA device. Returns the bytes allowed (0: no guard)."""
    if not protection.guards_memory:
        return 0
    try:
        import torch

        index = _cuda_index(settings)
        if index is None:
            return 0
        free, total = (int(v) for v in torch.cuda.mem_get_info(index))
        cap, fraction = memory_cap(total, free, int(torch.cuda.memory_reserved(index)))
        torch.cuda.set_per_process_memory_fraction(fraction, index)
        _capped[index] = fraction
        _capped_bytes[index] = int(cap)
        _lift["allowed"] = bool(getattr(protection, "liftable", False))
        _lift["again"] = (settings, protection)         # for restore_memory, after a lift
        _lift["lifted"] = False
        protection.memory_cap_bytes = cap
        return cap
    except Exception as e:  # noqa: BLE001 (a card that will not say: the run goes on unguarded)
        log.debug("the GPU memory guard could not be set: %s", e)
        return 0


def cap_bytes(index: int | None = None) -> int:
    """The bytes the memory guard allows on a CUDA device right now (0: no guard on it). For what torch's
    own limit does not reach: an ONNX Runtime session's memory."""
    if not _capped:
        return 0
    return int(_capped_bytes.get(0 if index is None else int(index), 0)) if (0 if index is None else int(index)) in _capped else 0


def lift_memory() -> bool:
    """The last step before an out of memory error: the guard Auto put on comes off, so the driver may lend
    system memory after all (slower, and the run finishes). False when there is no guard to lift or it is
    one the user or an unfinished run asked for (GPU Safe Mode), which stays."""
    if not _capped or not _lift.get("allowed"):
        return False
    again = _lift.get("again")
    release_memory()
    if again is not None:
        _lift["again"], _lift["lifted"] = again, True
    return True


def can_lift() -> bool:
    """A guard is on and it is one that may come off again (Auto's, not GPU Safe Mode's)."""
    return bool(_capped) and bool(_lift.get("allowed"))


def restore_memory() -> bool:
    """A guard lifted for one model's run goes back on when that run is over (performance.oom_fallback): the
    next model or file of the job steps down inside it again instead of borrowing memory at its full batch.
    False when no guard was lifted."""
    if not _lift.get("lifted"):
        return False
    again = _lift.get("again")
    _lift["lifted"] = False
    if again is None:
        return False
    return limit_memory(*again) > 0


def release_memory() -> None:
    """Take the memory guard off again (the end of the run, however it ended)."""
    _lift["allowed"] = False
    _lift.pop("again", None)
    _lift.pop("lifted", None)
    _capped_bytes.clear()
    if not _capped:
        return
    try:
        import torch

        for index in list(_capped):
            try:
                torch.cuda.set_per_process_memory_fraction(1.0, index)
            except Exception as e:  # noqa: BLE001
                log.debug("the GPU memory guard could not be lifted on device %s: %s", index, e)
            _capped.pop(index, None)
    except Exception as e:  # noqa: BLE001
        log.debug("the GPU memory guard could not be lifted: %s", e)
        _capped.clear()


# --- the rest between chunks ------------------------------------------------------------------------
class Rest:
    """A pause after each piece of work, a share of the time the piece took. ``pause`` is called
    wherever a backend checks for Stop, which is once per chunk or batch."""

    def __init__(self, share: float = REST_SHARE, longest: float = REST_MAX, clock=time.perf_counter, sleep=time.sleep):
        self.share = max(0.0, float(share))
        self.longest = float(longest)
        self._clock = clock
        self._sleep = sleep
        self._last = clock()
        self.rested = 0.0           # seconds paused so far
        self.pauses = 0

    def pause(self) -> float:
        now = self._clock()
        busy = now - self._last
        wait = 0.0
        if self.share > 0 and busy >= REST_FLOOR:
            wait = min(self.longest, busy * self.share)
            self._sleep(wait)
            self.rested += wait
            self.pauses += 1
        self._last = self._clock()
        return wait


__all__ = ["MODE_AUTO", "MODE_ON", "MODE_OFF", "MODES", "LEVEL_NONE", "LEVEL_GUARD", "LEVEL_SAFE", "Protection", "Rest",
           "begin_run", "end_run", "collect_unfinished", "recorded_trouble", "clear_trouble", "mode_of", "decide",
           "apply_batches", "memory_cap", "limit_memory", "release_memory", "lift_memory", "restore_memory", "can_lift", "cap_bytes", "REST_SHARE", "REST_MAX", "RECORD_NAME",
           "MARKER_PREFIX"]
