"""Delete installed models from inside UVR: the Delete Models tab of the Installed Models page.

A model goes to the Recycle Bin (the Trash on a Mac or Linux) with the files that belong to it
alone, and is deleted for good only when its drive has no bin and the user says so:

* the model file itself
* its .uvralias file (the alias the user gave it), unless another installed model of the same kind
  answers to the same name (two files with one stem, such as foo.pth and foo.bin)
* the .th files a Demucs v3 or v4 yaml names, unless another installed yaml names the same file

Never a file another model can share: the configs (mdx_c_configs and the other config folders),
the saved model settings (kept by the model's hash, so a twin shares them and a model downloaded
again finds its settings), the model data tables.

A file with another hard link (Bring Over from UVR5 links a model on the same drive instead of
copying it) only loses UVR6's name for it: the other name keeps the file, and no space comes back.

Where the system keeps no Recycle Bin (a USB stick, a network drive, a drive set to delete at once,
a file larger than the bin may hold), Windows would delete the file for good, and Qt still answers
that it went to the bin. So such a file is never handed over (NO_BIN), and a move only counts when
Qt names the file's new place in the bin. A file that is gone without one is reported as deleted
for good. The models that stayed for want of a bin can then be deleted for good
(``remove_for_good``), after a question of their own.

After a deletion, every setting that picked a deleted model goes back to its empty choice (Choose
Model for a page's picker, No Model Selected for a secondary, pre process or vocal splitter model)
and its ensemble weight is dropped. Saved presets and saved ensembles keep their names, as they
do when a model file is removed by hand.

Nothing here needs a window: the Installed Models page plans, asks, then calls ``delete`` off the
window's thread.
"""
from __future__ import annotations

import logging
import os
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from uvr6 import constants as c

log = logging.getLogger(__name__)

WEIGHTS_KEY = "ensemble_model_weights"

# what became of one file handed to the bin
MOVED = "moved"      # it is in the bin, and Qt named its place there
STAYED = "stayed"    # it is where it was: the move was refused
NO_BIN = "no_bin"    # it is where it was: never handed over, its drive has no bin that can take it
GONE = "gone"        # it is gone, and no bin took it: deleted for good, unasked
REMOVED = "removed"  # it is gone for good, as the user asked (remove_for_good)


@dataclass
class DeletePlan:
    """One model and what deleting it means."""

    model: object                                  # the registry's ModelFile
    files: list[Path] = field(default_factory=list)  # what goes to the Recycle Bin, the model file first
    size: int = 0                                  # the bytes that come back (files with no other link)
    shared: bool = False                           # the model file has another link (kept elsewhere)
    parts: list[Path] = field(default_factory=list)  # every Demucs part its yaml names, its own or not


@dataclass
class DeleteResult:
    deleted: list = field(default_factory=list)    # the ModelFiles whose file left the models folder
    failed: list = field(default_factory=list)     # (ModelFile, path that could not be moved)
    freed: int = 0                                 # bytes of the files that left (no other link)
    left_behind: list = field(default_factory=list)  # files of a deleted model that stayed in the folder
    lost: list = field(default_factory=list)       # files that left the folder but not into a bin
    no_bin: list = field(default_factory=list)     # DeletePlans kept whole: their drive has no bin


# --- what goes with a model --------------------------------------------------------------------------
def _links(path: Path) -> int:
    try:
        return os.stat(path).st_nlink
    except OSError:
        return 1


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _key(path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def _same(a: Path, b: Path) -> bool:
    return _key(a) == _key(b)


def _demucs_parts(path: Path) -> list[Path]:
    """The .th files a Demucs v3 or v4 yaml names, that exist beside it."""
    if path.suffix.lower() != c.YAML:
        return []
    from uvr6.models.installer import demucs_companions

    try:
        return [Path(p) for p in demucs_companions(str(path)) if Path(p).is_file()]
    except Exception as e:  # noqa: BLE001 (an unreadable yaml takes nothing with it)
        log.warning("could not read the parts of %s: %s", path, e)
        return []


def demucs_parts_map(registry) -> dict[str, list[Path]]:
    """Every installed Demucs yaml's parts, each yaml read once: its path key -> its parts."""
    try:
        yamls = list(registry.models(c.DEMUCS_ARCH_TYPE))
    except Exception:  # noqa: BLE001
        return {}
    return {_key(m.path): _demucs_parts(Path(m.path)) for m in yamls}


def _others(registry, model, leaving: set[str]) -> list:
    """The installed models of ``model``'s kind that stay."""
    try:
        return [o for o in registry.models(model.arch) if _key(o.path) not in leaving]
    except Exception:  # noqa: BLE001
        return []


def answered_by_others(registry, model, leaving: Iterable) -> bool:
    """Another installed model of the same kind that stays answers to ``model``'s name (two files
    with one stem, foo.pth and foo.bin): a choice of that name still finds a model."""
    keys = {_key(m.path) for m in leaving}
    return any(o.display_name == model.display_name for o in _others(registry, model, keys))


def _alias_file(registry, model, leaving: set[str]) -> Path | None:
    if model.arch == c.DEMUCS_ARCH_TYPE:
        return None
    try:
        path = registry.alias_file(model.arch, model.model_name)
    except (ValueError, AttributeError):
        return None
    if not path.is_file():
        return None
    # a twin that stays (foo.bin beside foo.pth) is listed under the same alias: it keeps it
    if any(o.model_name == model.model_name for o in _others(registry, model, leaving)):
        return None
    return path


def plan(registry, models: Iterable, parts_map: dict | None = None) -> list[DeletePlan]:
    """What deleting ``models`` (registry ModelFiles) takes, model by model. A Demucs part another
    installed yaml that stays still names is left where it is. ``parts_map`` is a
    ``demucs_parts_map`` already read (each yaml is read once per refresh, not once per row)."""
    models = list(models)
    if parts_map is None:
        parts_map = demucs_parts_map(registry)
    leaving = {_key(m.path) for m in models}
    kept_parts = [part for key, parts in parts_map.items() if key not in leaving for part in parts]
    plans: list[DeletePlan] = []
    taken: list[Path] = []       # a part two leaving yamls share is listed once, with the first
    for model in models:
        path = Path(model.path)
        own = parts_map.get(_key(path)) if path.suffix.lower() == c.YAML else []
        if own is None:
            own = _demucs_parts(path)
        files = [path]
        for part in own:
            if not any(_same(part, kept) for kept in kept_parts) and not any(_same(part, t) for t in taken):
                files.append(part)
                taken.append(part)
        alias = _alias_file(registry, model, leaving)
        if alias is not None:
            files.append(alias)
        size = sum(_size(f) for f in files if f.suffix != c.ALIAS_EXT and _links(f) <= 1)
        plans.append(DeletePlan(model, files, size, shared=_links(path) > 1, parts=list(own)))
    return plans


def total_size(plans: Iterable[DeletePlan]) -> int:
    return sum(p.size for p in plans)


# --- the Recycle Bin -----------------------------------------------------------------------------------
def bin_takes(path: Path, size: int | None = None) -> bool:
    """Whether the system's bin can take ``path``. On Windows a file goes to the Recycle Bin only on
    a fixed drive whose bin is not set to delete at once, and only when it is no larger than the bin
    may hold: anywhere else Windows deletes it for good. Elsewhere Qt refuses by itself when it can't
    make a trash, so the answer is yes."""
    if sys.platform != "win32":
        return True
    try:
        return _windows_bin_takes(Path(path), _size(Path(path)) if size is None else size)
    except Exception as e:  # noqa: BLE001 (a question that can't be answered stops nothing; Qt still decides)
        log.debug("could not ask about the Recycle Bin of %s: %s", path, e)
        return True


def _windows_bin_takes(path: Path, size: int) -> bool:
    import ctypes
    import winreg

    full = os.path.abspath(str(path))
    if full.startswith("\\\\?\\") and not full.startswith("\\\\?\\UNC\\"):
        full = full[4:]
    if full.startswith("\\\\"):
        return False                       # a network share (\\server\share)
    drive = os.path.splitdrive(full)[0]
    if not drive:
        return True
    root = drive + "\\"
    kernel = ctypes.windll.kernel32
    # 2 removable (a USB stick, a memory card), 4 network, 5 CD or DVD, 6 RAM disk: no Recycle Bin
    if kernel.GetDriveTypeW(ctypes.c_wchar_p(root)) in (2, 4, 5, 6):
        return False
    name = ctypes.create_unicode_buffer(64)
    if not kernel.GetVolumeNameForVolumeMountPointW(ctypes.c_wchar_p(root), name, 64):
        return True
    volume = name.value
    guid = volume[volume.find("{"):volume.find("}") + 1]
    if not guid:
        return True
    try:
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                             "Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\BitBucket\\Volume\\" + guid)
    except OSError:
        return True                        # the drive keeps Windows' own defaults: a bin
    with key:
        def value(entry):
            try:
                return winreg.QueryValueEx(key, entry)[0]
            except OSError:
                return None

        if value("NukeOnDelete") == 1:
            return False                   # "Don't move files to the Recycle Bin" on this drive
        capacity = value("MaxCapacity")    # in MB
        if isinstance(capacity, int) and capacity > 0 and size > capacity * 1024 * 1024:
            return False                   # too large for this drive's bin
    return True


def move_to_trash(path: Path) -> str:
    """Qt's own move to the Recycle Bin (Windows), the Trash (macOS, through the Finder's service) or
    the freedesktop trash (Linux). MOVED only when the file left and Qt named its place in the bin."""
    from PySide6.QtCore import QFile

    path = Path(path)
    if not bin_takes(path):
        log.info("not handed to the Recycle Bin, its drive has none that can take it: %s", path)
        return NO_BIN
    # QFile.moveToTrash(name) answers a plain True and never the place (Windows and macOS), so every model
    # was said to be gone for good. The file itself is asked: its name becomes the place in the bin, and stays
    # the old one, or empty, when there is none
    file = QFile(str(path))
    ok = bool(file.moveToTrash())
    where = file.fileName()
    if path.exists():
        return STAYED
    if ok and where and Path(where) != path:
        return MOVED
    log.warning("%s left the models folder without a place in the Recycle Bin (Qt answered %s)", path, ok)
    return GONE


def remove_for_good(path: Path) -> str:
    """Deletes ``path`` for good, for a model whose drive has no bin, once the user said so. A read
    only file is made writable first (Windows refuses to delete it otherwise). REMOVED, or STAYED
    when the file is still there."""
    path = Path(path)
    try:
        os.remove(path)
    except PermissionError:
        try:
            import stat

            os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
            os.remove(path)
        except OSError as e:
            log.warning("could not delete %s for good: %s", path, e)
    except FileNotFoundError:
        pass
    except OSError as e:
        log.warning("could not delete %s for good: %s", path, e)
    return STAYED if path.exists() else REMOVED


def _outcome(trash: Callable, path: Path) -> str:
    """What became of ``path``. A stand in that answers True or False is read as moved, or as stayed
    when the file is still there."""
    try:
        answer = trash(path)
    except Exception as e:  # noqa: BLE001 (any refusal is a file that stays)
        log.warning("could not move %s to the Recycle Bin: %s", path, e)
        answer = False
    if answer in (MOVED, STAYED, NO_BIN, GONE, REMOVED):
        return answer
    if answer:
        return MOVED
    return STAYED if Path(path).exists() else GONE


def delete(plans: Iterable[DeletePlan], trash: Callable[[Path], object] | None = None) -> DeleteResult:
    """Send each plan's files to the Recycle Bin. Every model file goes first: a model whose file
    could not be moved keeps its other files (it is still installed), and so does any Demucs part
    it names that another plan listed. Then the other files of the models that went. A file that
    could not be moved after its model went is reported in ``left_behind``. A model whose drive has
    no bin is kept whole and listed in ``no_bin``, for the question about deleting it for good
    (``delete(result.no_bin, trash=remove_for_good)``)."""
    trash = trash or move_to_trash
    plans = [p for p in plans if p.files]
    sizes = {_key(f): (_size(f) if f.suffix != c.ALIAS_EXT and _links(f) <= 1 else 0) for p in plans for f in p.files}
    result = DeleteResult()
    went: list[DeletePlan] = []
    stayed: list[DeletePlan] = []
    for p in plans:
        first = p.files[0]
        outcome = _outcome(trash, first)
        if outcome == NO_BIN:
            result.no_bin.append(p)
            stayed.append(p)
            continue
        if outcome == STAYED:
            result.failed.append((p.model, first))
            stayed.append(p)
            continue
        if outcome == GONE:
            result.lost.append(first)
        result.deleted.append(p.model)
        result.freed += sizes.get(_key(first), 0)
        went.append(p)
    still_needed = [part for p in stayed for part in p.parts]
    for p in went:
        for extra in p.files[1:]:
            if any(_same(extra, needed) for needed in still_needed):
                continue                   # a part a model that stayed still names stays with it
            outcome = _outcome(trash, extra)
            if outcome in (STAYED, NO_BIN):
                result.left_behind.append(extra)
                continue
            if outcome == GONE:
                result.lost.append(extra)
            result.freed += sizes.get(_key(extra), 0)
    return result


# --- what picked a deleted model ---------------------------------------------------------------------
def picked_in(settings, model) -> list[str]:
    """The settings keys that pick ``model`` now (its page's picker, a secondary, pre process or
    vocal splitter choice)."""
    from uvr6.models.installer import MODEL_KEYS_BY_ARCH, TAG_KEYS, _get

    keys = [key for key in MODEL_KEYS_BY_ARCH.get(model.arch, ()) if _get(settings, key) == model.display_name]
    tag = model_tag(model)
    keys += [key for key in TAG_KEYS if _get(settings, key) == tag]
    return keys


def model_tag(model) -> str:
    """The "<arch>: <display>" tag the Ensemble list and the secondary choices use."""
    return f"{model.arch}{c.ENSEMBLE_PARTITION}{model.display_name}"


def forget_in_settings(settings, models: Iterable) -> int:
    """Every setting that picked one of ``models`` goes back to its empty choice, and their ensemble
    weights go. Returns how many settings changed. Leave out a model whose name another installed
    model still answers to (``answered_by_others``): that choice still finds a model."""
    from uvr6.models.installer import MODEL_KEYS_BY_ARCH, _get, _set

    changed = 0
    tags = set()
    for model in models:
        tags.add(model_tag(model))
        for key in picked_in(settings, model):
            empty = c.CHOOSE_MODEL if key in MODEL_KEYS_BY_ARCH.get(model.arch, ()) else c.NO_MODEL
            _set(settings, key, empty)
            changed += 1
    weights = _get(settings, WEIGHTS_KEY)
    if isinstance(weights, dict) and any(tag in weights for tag in tags):
        _set(settings, WEIGHTS_KEY, {tag: n for tag, n in weights.items() if tag not in tags})
        changed += 1
    return changed


def forget_in_cache(model_cache, paths: Iterable[Path]) -> bool:
    """The loaded network of a model about to be deleted is let go first (a loader that kept its file
    open would make Windows refuse the move), and a different model installed later under the same
    name must never reuse it: the cache keeps networks by file path. Returns True when the cache was
    released."""
    if model_cache is None:
        return False
    names = {_key(p) for p in paths}
    try:
        keys = list(model_cache.keys()) + list(model_cache.parked())
    except Exception:  # noqa: BLE001
        return False

    def holds(key) -> bool:
        parts = key if isinstance(key, tuple) else (key,)
        for part in parts:
            if isinstance(part, (str, os.PathLike)):
                try:
                    if _key(part) in names:
                        return True
                except (TypeError, ValueError):
                    continue
        return False

    if any(holds(key) for key in keys):
        model_cache.release()
        return True
    return False


def forget_hashes(registry, paths: Iterable[Path]) -> None:
    """The hash cache drops the deleted files (a new file at the same path is hashed afresh)."""
    cache = getattr(registry, "hash_cache", None)
    if cache is None:
        return
    for p in paths:
        cache.forget(Path(p))
    try:
        cache.save()
    except Exception:  # noqa: BLE001
        pass


__all__ = ["DeletePlan", "DeleteResult", "MOVED", "STAYED", "NO_BIN", "GONE", "REMOVED", "plan", "demucs_parts_map",
           "total_size", "bin_takes", "move_to_trash", "remove_for_good", "delete", "picked_in", "model_tag", "answered_by_others",
           "forget_in_settings", "forget_in_cache", "forget_hashes"]
