"""The one stem cache: each song separated once into its stems, and kept.

AutoMashup, Stem-aware
Rubber Band and the stem analysis all read this cache, so a song is separated by a stem model only once,
whoever asks first.

Memory first. The Stem-aware design writes no stem files, so stems are kept in memory for
the session (the most recently used songs, up to MEMORY_CAP_BYTES). Keeping them on disk is not
enabled: the disk layer is behind ``DISK`` (off). With it on:

Where:  <user data folder>/stem_cache/<key>/
Format: <stem>.wav for every stem the model makes (32 bit float, the rate UVR writes, never clipped) and
        meta.json (source name, content hash, model id, recipe, sample rate, created, last_used, stems).
        An entry is written to a temporary folder and renamed into place, so a half written one never
        counts. <key>/derived/<model>/<stem>.wav holds stems made from one of these (DrumSep on the
        drums), <key>/features/<name>.json what an analysis found. Both go with their entry.
Size:   DISK_CAP_BYTES (2 GB), the least recently used entries removed after every write. A lock file
        guards writers across processes; one older than LOCK_STALE_S whose process is gone is taken over.

Key: the first 32 hex characters of sha256(the file's content sha256, the model's id, RECIPE), so a
renamed or moved song keeps its stems, another model gets its own, and the separation settings, pinned in
``separate`` (RECIPE), are part of it.

Qt free. The separation runs in process through ``run_separation`` with UVR's own device and chunk
settings; ``progress`` (0 to 1, the main bar) and ``check`` (raises to stop, the run's Stop) pass through.
It writes its stems to a temporary folder outside the user's output folder and reads them back at once.
``configure`` is called once with the application's paths, registry and metadata.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FOUR_STEMS = ("vocals", "drums", "bass", "other")
DISK = False                            # stems on disk: off, stems are kept in memory
DISK_CAP_BYTES = 2 * 1024 ** 3
MEMORY_CAP_BYTES = 1536 * 1024 ** 2      # the songs of a mashup fit, the oldest go first
LOCK_STALE_S = 300
FOLDER_NAME = "stem_cache"
DERIVED = "derived"
FEATURES = "features"
# what a separation is made with, pinned in ``separate`` and part of the key (a change here is a new key)
RECIPE = "uvr6-defaults-1:all-stems:float32"
# the 4 stem models it may choose by itself, best first, by a part of their file or model name
PREFERRED = ("htdemucs", "htdemucs_ft", "hdemucs_mmi", "scnet_huge_4stem", "scnet", "4stem")

_LOCK = threading.RLock()
_ENV: dict = {}
_HASHES: dict = {}                      # (path, size, mtime) -> content sha256, for this session
_MEMORY: "OrderedDict[str, dict]" = OrderedDict()   # key -> {"stems", "rate", "derived", "features", "bytes"}


@dataclass(frozen=True)
class StemModel:
    """A stem model as the cache knows it."""
    arch: str                   # uvr6.constants.DEMUCS_ARCH_TYPE or MDX_ARCH_TYPE
    name: str                   # the name the separation settings take (its display name)
    model_id: str               # file name and size: what the cache is keyed by


# what of the user's settings a stem separation follows: which graphics card, GPU Safe Mode, and a
# memory profile. The separation's own settings (segment, overlap, shifts) stay UVR's defaults,
# so the stems never change with the user's choices.
DEVICE_KEYS = ("device_set", "is_use_directml", "gpu_safe_mode")
# Conservative Memory is NOT followed: performance.apply gives it a smaller chunk for
# MDX23C, Roformer and SCNet models, which changes the stems' samples, and the cache's key does not know the
# profile, so the disk would serve whichever was made first
FOLLOWED_PROFILES = ("Auto (Recommended)",)


def configure(paths, registry, metadata, disk: bool | None = None, cap_bytes: int | None = None,
              settings=None, model_cache=None) -> None:
    """The application's paths, model registry and metadata (called once by the main window), its
    settings (read at each separation, for the device keys) and its one model cache: a separation
    here then displaces the network the last job kept instead of loading a second one beside it."""
    with _LOCK:
        _ENV.update(paths=paths, registry=registry, metadata=metadata)
        if settings is not None:
            _ENV["settings"] = settings
        if model_cache is not None:
            _ENV["model_cache"] = model_cache
        if disk is not None:
            _ENV["disk"] = bool(disk)
        if cap_bytes is not None:
            _ENV["cap"] = int(cap_bytes)


def disk_enabled() -> bool:
    return bool(_ENV.get("disk", DISK)) and _ENV.get("paths") is not None


def folder() -> Path | None:
    paths = _ENV.get("paths")
    return None if paths is None else Path(paths.user_data_dir) / FOLDER_NAME


def cap_bytes() -> int:
    return int(_ENV.get("cap", DISK_CAP_BYTES))


# ------------------------------------------------------------------ the model
def model_of(arch: str, model) -> StemModel:
    """A registry's model as the cache knows it (the model a caller chose, Stem-aware's Settings Guide
    choice for one)."""
    path = Path(getattr(model, "path", "") or "")
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    return StemModel(arch=arch, name=str(model.display_name), model_id=f"{path.name}:{size}")


def find_model(registry=None) -> StemModel | None:
    """The shared default: the installed 4 stem model to separate with, or None when there is none."""
    from uvr6 import constants as c

    registry = registry if registry is not None else _ENV.get("registry")
    if registry is None:
        return None
    found: list = []
    for arch in (c.DEMUCS_ARCH_TYPE, c.MDX_ARCH_TYPE):
        try:
            models = registry.models(arch)
        except Exception:  # noqa: BLE001 (a registry that cannot list counts as no model)
            continue
        for m in models:
            text = f"{getattr(m, 'model_name', '')} {getattr(m, 'basename', '')} {getattr(m, 'display_name', '')}".lower()
            if "drumsep" in text:
                continue
            # a whole word first (htdemucs is not htdemucs_ft), then a part of a name (scnet_huge_4stem)
            rank = next((i for i, part in enumerate(PREFERRED)
                         if re.search(rf"(?<![a-z0-9_]){re.escape(part)}(?![a-z0-9_])", text)), None)
            if rank is None:
                rank = next((len(PREFERRED) + i for i, part in enumerate(PREFERRED) if part in text), None)
            if rank is None:
                continue
            if arch == c.MDX_ARCH_TYPE and "4stem" not in text and "4_stem" not in text:
                continue
            found.append((rank, model_of(arch, m)))
    found.sort(key=lambda item: item[0])
    return found[0][1] if found else None


# ------------------------------------------------------------------ keys
def content_hash(path: str) -> str:
    """The sha256 of the file's bytes (kept for the session while its size and time stay)."""
    st = os.stat(path)
    mark = (os.path.normcase(os.path.abspath(path)), st.st_size, st.st_mtime_ns)
    known = _HASHES.get(mark)
    if known:
        return known
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    value = digest.hexdigest()
    _HASHES[mark] = value
    return value


def key_of(path: str, model: StemModel) -> str:
    return hashlib.sha256(f"{content_hash(path)}|{model.model_id}|{RECIPE}".encode("utf-8")).hexdigest()[:32]


# ------------------------------------------------------------------ the memory layer
def _nbytes(stems: dict) -> int:
    return int(sum(np.asarray(v).nbytes for v in stems.values()))


def _remember(key: str, stems: dict, rate: int) -> dict:
    with _LOCK:
        held = _MEMORY.get(key) or {"derived": {}, "features": {}}
        held.update(stems=stems, rate=int(rate), bytes=_nbytes(stems))
        _MEMORY[key] = held
        _MEMORY.move_to_end(key)
        total = sum(e["bytes"] for e in _MEMORY.values())
        while len(_MEMORY) > 1 and total > MEMORY_CAP_BYTES:
            _old, gone = _MEMORY.popitem(last=False)
            total -= gone["bytes"]
    return held


def _held(key: str) -> dict | None:
    with _LOCK:
        held = _MEMORY.get(key)
        if held is not None:
            _MEMORY.move_to_end(key)
        return held


def forget_memory() -> None:
    with _LOCK:
        _MEMORY.clear()


# ------------------------------------------------------------------ the disk layer (behind DISK)
def _entry(key: str) -> Path | None:
    base = folder()
    return None if base is None else base / key


def _complete(entry: Path) -> dict | None:
    try:
        meta = json.loads((entry / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    stems = meta.get("stems") or []
    if not stems or not all((entry / f"{stem}.wav").is_file() for stem in stems):
        return None
    return meta


def _read_folder(folder_: Path, names) -> tuple[dict, int]:
    import soundfile as sf

    out, rate = {}, 0
    for stem in names:
        data, rate = sf.read(str(folder_ / f"{stem}.wav"), dtype="float32", always_2d=True)
        out[stem] = data
    return out, int(rate)


def _write_folder(folder_: Path, stems: dict, rate: int) -> None:
    import soundfile as sf

    for stem, data in stems.items():
        sf.write(str(folder_ / f"{_safe(stem)}.wav"), np.asarray(data, dtype=np.float32), int(rate), subtype="FLOAT")


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(name))[:80]


def _disk_lookup(key: str) -> dict | None:
    entry = _entry(key)
    if entry is None or not entry.is_dir():
        return None
    meta = _complete(entry)
    if meta is None:
        return None
    meta["last_used"] = time.time()
    try:
        (entry / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    except OSError:
        pass
    stems, rate = _read_folder(entry, meta["stems"])
    return _remember(key, stems, rate)


def _disk_store(key: str, path: str, model: StemModel, stems: dict, rate: int) -> None:
    base = folder()
    base.mkdir(parents=True, exist_ok=True)
    final = base / key
    with _LOCK, _FileLock(base):
        if _complete(final) is not None:
            return
        work = Path(tempfile.mkdtemp(prefix=f".{key}_", dir=str(base)))
        try:
            _write_folder(work, stems, rate)
            now = time.time()
            meta = {"source": os.path.basename(path), "content_sha256": content_hash(path), "model": model.model_id,
                    "model_name": model.name, "recipe": RECIPE, "sample_rate": int(rate), "created": now,
                    "last_used": now, "stems": [_safe(s) for s in stems]}
            (work / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
            if final.exists():
                shutil.rmtree(final, ignore_errors=True)
            os.replace(work, final)
        finally:
            if work.exists():
                shutil.rmtree(work, ignore_errors=True)
        _trim_locked(cap_bytes())


# ------------------------------------------------------------------ the API
def lookup(path: str, model: StemModel) -> tuple[dict, int] | None:
    """The stems of ``path`` made by ``model`` ({stem: (frames, channels) float32}, sample rate), or None."""
    key = key_of(path, model)
    held = _held(key)
    if held is None and disk_enabled():
        held = _disk_lookup(key)
    return None if held is None else (held["stems"], held["rate"])


def store(path: str, model: StemModel, stems: dict, sample_rate: int) -> tuple[dict, int]:
    """Keep the stems of ``path`` (in memory, and on disk when that is on)."""
    stems = {str(k): np.ascontiguousarray(v, dtype=np.float32) for k, v in stems.items()}
    key = key_of(path, model)
    _remember(key, stems, sample_rate)
    if disk_enabled():
        _disk_store(key, path, model, stems, sample_rate)
    return stems, int(sample_rate)


def separate(path: str, model: StemModel, check=None, progress=None, gpu: bool = True) -> tuple[dict, int]:
    """The stems of ``path``: kept ones, or made once now with ``model`` and kept. Every stem the model
    makes, by its name in lower case. ``check()`` raises to stop, ``progress`` takes 0 to 1."""
    found = lookup(path, model)
    if found is not None:
        if progress is not None:
            progress(1.0)
        return found
    stems, rate = _run_model(path, model, check, progress, gpu)
    return store(path, model, stems, rate)


def entry_key(path: str, model: StemModel) -> str | None:
    """The key of kept stems of ``path`` (for derived stems and features), or None when none are kept."""
    return key_of(path, model) if lookup(path, model) is not None else None


def store_derived(key: str, model_id: str, stems: dict, sample_rate: int) -> None:
    """Keep stems made from this entry's stems (DrumSep from its drums), with the entry."""
    held = _held(key)
    if held is None:
        raise KeyError(key)
    stems = {str(k): np.ascontiguousarray(v, dtype=np.float32) for k, v in stems.items()}
    held["derived"][model_id] = (stems, int(sample_rate))
    held["bytes"] += _nbytes(stems)
    entry = _entry(key) if disk_enabled() else None
    if entry is not None and entry.is_dir():
        target = entry / DERIVED / _safe(model_id)
        work = Path(tempfile.mkdtemp(prefix=".derived_", dir=str(entry)))
        try:
            _write_folder(work, stems, sample_rate)
            (work / "meta.json").write_text(json.dumps({"model": model_id, "sample_rate": int(sample_rate),
                                                        "stems": [_safe(s) for s in stems]}), encoding="utf-8")
            target.parent.mkdir(exist_ok=True)
            with _LOCK:
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)
                os.replace(work, target)
        finally:
            if work.exists():
                shutil.rmtree(work, ignore_errors=True)


def lookup_derived(key: str, model_id: str) -> tuple[dict, int] | None:
    held = _held(key)
    if held is not None and model_id in held["derived"]:
        return held["derived"][model_id]
    entry = _entry(key) if disk_enabled() else None
    if entry is None:
        return None
    folder_ = entry / DERIVED / _safe(model_id)
    try:
        meta = json.loads((folder_ / "meta.json").read_text(encoding="utf-8"))
        found = _read_folder(folder_, meta["stems"])
    except (OSError, ValueError, KeyError, RuntimeError):
        return None
    if held is not None:
        held["derived"][model_id] = found
    return found


def put_features(key: str, name: str, data, version: int) -> None:
    """What an analysis found for this entry (JSON data), with its version."""
    held = _held(key)
    if held is None:
        raise KeyError(key)
    held["features"][name] = (int(version), data)
    entry = _entry(key) if disk_enabled() else None
    if entry is not None and entry.is_dir():
        target = entry / FEATURES / f"{_safe(name)}.json"
        target.parent.mkdir(exist_ok=True)
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps({"version": int(version), "data": data}), encoding="utf-8")
        os.replace(temp, target)


def get_features(key: str, name: str, version: int):
    """The data kept by put_features, or None when there is none or it has another version."""
    held = _held(key)
    if held is not None and name in held["features"]:
        kept_version, data = held["features"][name]
        return data if kept_version == int(version) else None
    entry = _entry(key) if disk_enabled() else None
    if entry is None:
        return None
    try:
        kept = json.loads((entry / FEATURES / f"{_safe(name)}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return kept.get("data") if kept.get("version") == int(version) else None


def without(stems: dict, *names: str) -> np.ndarray:
    """The sum of every stem but ``names`` (AutoMashup's song without its drums: vocals, bass, other,
    and guitar and piano from a 6 stem model)."""
    # a combined stem ("instrumental", "no vocals") would bring the left out stems back
    kept = [v for k, v in stems.items() if k not in names and k != "instrumental" and not k.startswith("no ")]
    n = min(len(v) for v in kept)
    return np.ascontiguousarray(sum(v[:n] for v in kept), dtype=np.float32)


# ------------------------------------------------------------------ size and cleanup
def _size(entry: Path) -> int:
    total = 0
    for f in entry.rglob("*"):
        try:
            if f.is_file():
                total += f.stat().st_size
        except OSError:
            pass
    return total


def disk_size() -> int:
    """What the disk layer holds now, in bytes (for a Settings line)."""
    base = folder()
    return _size(base) if base is not None and base.is_dir() else 0


def trim(limit: int | None = None) -> int:
    """Remove the least recently used disk entries until under the cap. Returns how many went."""
    base = folder()
    if base is None or not base.is_dir():
        return 0
    with _LOCK, _FileLock(base):
        return _trim_locked(cap_bytes() if limit is None else int(limit))


def _trim_locked(limit: int) -> int:
    base = folder()
    removed = 0
    entries = []
    for entry in base.iterdir():
        if not entry.is_dir():
            continue
        if entry.name.startswith("."):
            if time.time() - entry.stat().st_mtime > 3600:      # left by a run that was cut off
                shutil.rmtree(entry, ignore_errors=True)
            continue
        meta = _complete(entry)
        if meta is None:
            shutil.rmtree(entry, ignore_errors=True)
            removed += 1
            continue
        entries.append((float(meta.get("last_used", 0.0)), _size(entry), entry))
    total = sum(size for _used, size, _e in entries)
    for _used, size, entry in sorted(entries, key=lambda item: item[0]):
        if total <= limit:
            break
        shutil.rmtree(entry, ignore_errors=True)
        total -= size
        removed += 1
    return removed


def clear() -> None:
    """Empty the cache, memory and disk (the Settings button, once disk storage is on)."""
    forget_memory()
    base = folder()
    if base is not None and base.is_dir():
        with _LOCK:
            shutil.rmtree(base, ignore_errors=True)


# ------------------------------------------------------------------ the writers' lock (across processes)
def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))   # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        alive = bool(ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        ctypes.windll.kernel32.CloseHandle(handle)
        return alive
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class _FileLock:
    """``<cache>/.lock``: held while an entry is written or the cache trimmed. A lock left by a writer
    that crashed (older than LOCK_STALE_S, its process gone) is taken over."""

    def __init__(self, base: Path, wait_s: float = 600.0) -> None:
        self.path = base / ".lock"
        self.wait_s = wait_s

    def __enter__(self):
        end = time.time() + self.wait_s
        while True:
            try:
                fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.getpid()} {time.time()}".encode("ascii"))
                os.close(fd)
                return self
            except FileExistsError:
                if self._stale():
                    try:
                        os.remove(self.path)
                    except OSError:
                        pass
                    continue
                if time.time() > end:
                    raise TimeoutError("The stem cache is busy.")
                time.sleep(0.2)

    def _stale(self) -> bool:
        try:
            pid_text, _, when = self.path.read_text(encoding="ascii").partition(" ")
            age = time.time() - float(when)
            pid = int(pid_text)
        except (OSError, ValueError):
            try:
                age = time.time() - self.path.stat().st_mtime
            except OSError:
                return False
            pid = -1
        return age > LOCK_STALE_S and not _pid_alive(pid)

    def __exit__(self, *_exc) -> None:
        try:
            os.remove(self.path)
        except OSError:
            pass


# ------------------------------------------------------------------ separating
def _run_model(path: str, model: StemModel, check, progress, gpu: bool) -> tuple[dict, int]:
    """One separation with UVR's own defaults (RECIPE): every stem the model makes, float32."""
    import re

    import soundfile as sf

    from uvr6 import constants as c
    from uvr6.inference.job import SeparationJob
    from uvr6.inference.pipeline import run_separation
    from uvr6.inference.progress import CancelledError, ProgressReporter
    from uvr6.settings.schema import Settings

    paths, registry, metadata = _ENV.get("paths"), _ENV.get("registry"), _ENV.get("metadata")
    if paths is None or registry is None or metadata is None:
        raise RuntimeError("The stem cache was not configured.")

    class _Reporter(ProgressReporter):
        def on_progress(self, value: float) -> None:
            if check is not None:
                check()
            if progress is not None:
                progress(min(max(float(value) / 100.0, 0.0), 1.0))

        def check_cancelled(self) -> None:
            if check is not None:
                check()
            super().check_cancelled()

    class _OuterStop:
        """The tool's Stop as this run's cancel token, so the stop hook sees it between layers."""

        @property
        def is_cancelled(self) -> bool:
            try:
                check()
            except CancelledError:
                return True
            return False

        def check(self) -> None:
            check()

    work = Path(tempfile.mkdtemp(prefix="uvr_stems_"))      # never the user's output folder
    try:
        s = Settings()                                      # UVR's defaults: segment, overlap, shifts (RECIPE)
        s.export_path = str(work)
        s.save_format = c.WAV
        s.wav_type_set = "32-bit Float"
        s.is_normalization = False
        s.is_gpu_conversion = bool(gpu)
        s.is_save_to_input_path = False
        s.is_create_model_folder = False
        s.is_add_model_name = False
        s.model_sample_mode = False
        s.is_testing_audio = False
        s.is_primary_stem_only = False
        s.is_secondary_stem_only = False
        user = _ENV.get("settings")
        user = user() if callable(user) else user
        if user is not None:
            for name in DEVICE_KEYS:
                if hasattr(user, name):
                    setattr(s, name, getattr(user, name))
            if getattr(user, "performance_profile", None) in FOLLOWED_PROFILES:
                s.performance_profile = user.performance_profile
        if model.arch == c.DEMUCS_ARCH_TYPE:
            s.demucs_model = model.name
            s.demucs_stems = c.ALL_STEMS
            method = c.DEMUCS_ARCH_TYPE
        else:
            s.mdx_net_model = model.name
            s.mdx_stems = c.ALL_STEMS
            method = c.MDX_ARCH_TYPE
        job = SeparationJob(settings=s, input_paths=[str(path)], process_method=method, keep_alternates=False)
        reporter = _Reporter()
        if check is not None:
            reporter.cancel_token = _OuterStop()
        result = run_separation(job, paths, registry, metadata, reporter, model_cache=_ENV.get("model_cache"))
        if result.cancelled:
            raise CancelledError()
        if result.error is not None:
            if isinstance(result.error, CancelledError):
                raise result.error
            raise RuntimeError(str(result.error)) from result.error
        samples, rate = {}, 0
        for file in sorted(work.rglob("*.wav")):
            found = re.search(r"\(([^()]+)\)\.wav$", file.name, re.I)
            if not found:
                continue
            data, rate = sf.read(str(file), dtype="float32", always_2d=True)
            samples[found.group(1).strip().lower()] = data
        if not samples:
            raise RuntimeError("The model gave no stems.")
        n = min(len(x) for x in samples.values())
        return {k: v[:n] for k, v in samples.items()}, int(rate)
    finally:
        shutil.rmtree(work, ignore_errors=True)
