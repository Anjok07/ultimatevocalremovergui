"""Bring Over from UVR5: the models, settings and saved settings and ensembles of a UVR5 install.

UVR6 installs in a folder of its own, beside UVR5, so nothing of UVR5 reaches it on its own. This module finds a UVR5 install,
says what it holds that UVR6 does not have yet, and brings it over. The window is
``uvr6.ui.dialogs.uvr5_import``.

The rules:
- UVR5 is never changed. Nothing in its folder is written, moved, renamed or deleted, so UVR5
  keeps working exactly as before.
- Nothing already in UVR6 is replaced. A model, a model's settings file or a saved setting of the
  same name in UVR6 stays as it is, and UVR5's copy is skipped.
- UVR5's shared model tables (model_data.json, model_name_mapper.json) stay behind: UVR6 bundles
  newer ones and an old table would be laid over them. The user's own settings of a model come over.
- A model file on the same drive is hard linked: the one file on disk is seen in both folders, it
  takes no extra space and is there at once. Uninstalling UVR5 later leaves UVR6's copy whole. A
  link that cannot be made (another drive, a file system without links) becomes a plain copy.
  Small files (the model tables, the settings files of models) are always copied, never linked,
  since UVR5 rewrites some of them in place.
- Every file is written under a temporary name and renamed only once complete, so a stopped
  transfer never leaves half a model behind.
- The settings are UVR5's processing choices (models, options, output format, output folder). The
  window's look (theme, font, text size, language) and the input list stay UVR6's.
"""
from __future__ import annotations

import logging
import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from uvr6.constants import IS_MACOS, IS_WINDOWS

log = logging.getLogger(__name__)

APP_NAME = "Ultimate Vocal Remover"
MODEL_FOLDERS = ("VR_Models", "MDX_Net_Models", "Demucs_Models", "Apollo_Models")
LINK_MIN_BYTES = 1024 * 1024                 # smaller files are copied (tables, a model's settings)
COPIED_SUFFIXES = {".json", ".yaml", ".yml", ".txt", ".csv", ".md"}
SKIPPED_NAMES = {"desktop.ini", "thumbs.db", ".ds_store"}
SKIPPED_SUFFIXES = {".tmp", ".part", ".partial", ".crdownload", ".pyc"}
SKIPPED_DIRS = {"__pycache__"}
# UVR5's copies of the shared model tables. UVR6 bundles newer ones, and a table in the models folder is laid
# over the bundled one key by key (uvr6.models.metadata), so an old UVR5 table could bring back a value UVR6
# has since corrected and change a model's output. They stay behind; the user's own per model settings files
# (<hash>.json), aliases and configs come over
SHARED_TABLES = {"model_data.json", "model_name_mapper.json"}
CHUNK = 4 * 1024 * 1024
TEMP_SUFFIX = ".uvr6import"
MARKER_NAME = "uvr5_import_asked.txt"      # in the user data folder once the question was asked


# ------------------------------------------------------------------ finding UVR5
def _registry_locations() -> list[Path]:
    """InstallLocation of every UVR5 the Windows uninstall lists know (UVR5 installed per user,
    some older versions for everyone). UVR6's own entry is left out."""
    if not IS_WINDOWS:
        return []
    try:
        import winreg
    except ImportError:
        return []
    found: list[Path] = []
    roots = ((winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Uninstall"),
             (winreg.HKEY_LOCAL_MACHINE, r"Software\Microsoft\Windows\CurrentVersion\Uninstall"),
             (winreg.HKEY_LOCAL_MACHINE, r"Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"))
    for hive, path in roots:
        try:
            key = winreg.OpenKey(hive, path)
        except OSError:
            continue
        with key:
            index = 0
            while True:
                try:
                    name = winreg.EnumKey(key, index)
                except OSError:
                    break
                index += 1
                try:
                    with winreg.OpenKey(key, name) as sub:
                        display = str(winreg.QueryValueEx(sub, "DisplayName")[0] or "")
                        if not display.startswith(APP_NAME) or display.startswith(APP_NAME + " 6"):
                            continue
                        location = str(winreg.QueryValueEx(sub, "InstallLocation")[0] or "")
                except OSError:
                    continue
                if location:
                    found.append(Path(location))
    return found


BUNDLE_FOLDERS = ("MacOS", "Resources", "Frameworks")      # where a Mac app can hold UVR5's things


def _holds(folder: Path) -> tuple[bool, bool]:
    """What a folder of a Mac UVR5 app holds of the things brought over: its settings file, its models."""
    try:
        return ((folder / "data.pkl").is_file(), any((folder / "models" / name).is_dir() for name in MODEL_FOLDERS))
    except OSError:
        return (False, False)


def _bundle_folders(contents: Path) -> list[Path]:
    """The folders of a Mac app's Contents to look in, the most likely first.

    On a Mac the one that holds UVR5's settings file comes first. A UVR5 built with a newer PyInstaller keeps
    its models in Contents/Resources and writes data.pkl in Contents/Frameworks, where ``models`` and the saved
    settings are links to the other folder: only from Frameworks is everything seen, and the first folder found
    is the one the window uses. (Looked at in the UVR5 in /Applications on 14 December 2026: from Resources the
    models were found and no settings, from Frameworks the models and all 88 settings.) An older build has
    everything in Contents/MacOS, and a UVR5 that never ran has no settings file anywhere: for both the order
    is the plain one. Anywhere but on a Mac the order is the plain one too."""
    folders = [contents / sub for sub in BUNDLE_FOLDERS]
    if IS_MACOS:
        folders.sort(key=_holds, reverse=True)          # a stable sort: equals keep the plain order
    return folders


def _mac_app_folders() -> list[Path]:
    return [Path("/Applications"), Path.home() / "Applications"]


def _usual_locations() -> list[Path]:
    places: list[Path] = []
    if IS_WINDOWS:
        local = os.environ.get("LOCALAPPDATA")
        if local:
            places.append(Path(local) / "Programs" / APP_NAME)
        for env in ("ProgramFiles", "ProgramFiles(x86)"):
            root = os.environ.get(env)
            if root:
                places.append(Path(root) / APP_NAME)
    elif IS_MACOS:
        for apps in _mac_app_folders():
            places += _bundle_folders(apps / f"{APP_NAME}.app" / "Contents")
    return places


def is_uvr5_folder(folder: Path) -> bool:
    """A folder with UVR5's layout: a models folder with one of its model folders, or its settings
    file, or its saved settings folder."""
    try:
        folder = Path(folder)
        if not folder.is_dir():
            return False
        if any((folder / "models" / name).is_dir() for name in MODEL_FOLDERS):
            return True
        return (folder / "data.pkl").is_file() or (folder / "gui_data" / "saved_settings").is_dir()
    except OSError:
        return False


def resolve_folder(chosen: Path) -> Path | None:
    """The UVR5 folder for what the user picked: the folder itself, its parent when the models
    folder or gui_data was picked, or inside a Mac app bundle. None when it is not UVR5."""
    chosen = Path(chosen)
    candidates = [chosen]
    if chosen.name.lower() in ("models", "gui_data"):
        candidates.append(chosen.parent)
    if chosen.suffix.lower() == ".app":
        candidates += _bundle_folders(chosen / "Contents")
    for candidate in candidates:
        if is_uvr5_folder(candidate):
            return candidate
    return None


def _same(a: Path, b: Path) -> bool:
    try:
        return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))
    except OSError:
        return False


def find_uvr5(own_base: Path | None = None) -> list[Path]:
    """Every UVR5 install found, the most likely first, UVR6's own folder never among them."""
    seen: list[Path] = []
    for place in _registry_locations() + _usual_locations():
        folder = resolve_folder(place) if place.exists() else None
        if folder is None:
            continue
        if own_base is not None and _same(folder, own_base):
            continue
        if any(_same(folder, s) for s in seen):
            continue
        seen.append(folder)
    return seen


# ------------------------------------------------------------------ what it holds
@dataclass
class FileMove:
    source: Path
    target: Path
    size: int


@dataclass
class Survey:
    folder: Path
    models: list[FileMove] = field(default_factory=list)    # model files and their settings files
    model_count: int = 0                                     # the model files among them (not tables)
    models_already: int = 0                                  # files UVR6 has already
    settings: dict | None = None                             # UVR5's settings, ready to apply
    settings_problem: str = ""
    presets: list[FileMove] = field(default_factory=list)    # saved settings and ensembles
    presets_already: int = 0

    @property
    def model_bytes(self) -> int:
        return sum(m.size for m in self.models)

    @property
    def has_anything(self) -> bool:
        return bool(self.models or self.settings or self.presets)


MODEL_SUFFIXES = {".pth", ".ckpt", ".onnx", ".th", ".pt", ".safetensors", ".bin", ".chpt"}


def _skipped(path: Path) -> bool:
    name = path.name.lower()
    return name in SKIPPED_NAMES or path.suffix.lower() in SKIPPED_SUFFIXES or name.endswith(TEMP_SUFFIX)


def _walk_files(root: Path):
    for here, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIPPED_DIRS and not d.startswith(".")]
        for name in files:
            path = Path(here) / name
            if not _skipped(path) and name.lower() not in SHARED_TABLES:
                yield path


def survey(folder: Path, paths) -> Survey:
    """What ``folder`` (a UVR5 install) holds that UVR6 (``paths``, an AppPaths) does not."""
    folder = Path(folder)
    result = Survey(folder)
    source_models = folder / "models"
    if source_models.is_dir() and not _same(source_models, paths.models_dir):
        for source in _walk_files(source_models):
            relative = source.relative_to(source_models)
            target = Path(paths.models_dir) / relative
            if target.exists():
                result.models_already += 1
                continue
            try:
                size = source.stat().st_size
            except OSError:
                continue
            result.models.append(FileMove(source, target, size))
            if source.suffix.lower() in MODEL_SUFFIXES:
                result.model_count += 1
    pickle_path = folder / "data.pkl"
    if pickle_path.is_file():
        try:
            result.settings = read_settings(pickle_path)
        except Exception as e:  # noqa: BLE001 (a damaged data.pkl only means no settings to bring)
            result.settings_problem = str(e)[:200]
            log.warning("UVR5 settings in %s could not be read: %s", pickle_path, e)
    for sub, target_dir in (("saved_settings", paths.saved_settings_dir), ("saved_ensembles", paths.saved_ensembles_dir)):
        source_dir = folder / "gui_data" / sub
        if not source_dir.is_dir():
            continue
        for source in sorted(source_dir.glob("*.json")):
            target = Path(target_dir) / source.name
            if target.exists():
                result.presets_already += 1
                continue
            try:
                result.presets.append(FileMove(source, target, source.stat().st_size))
            except OSError:
                continue
    return result


# ------------------------------------------------------------------ settings
def settings_keys() -> set[str]:
    """The keys brought over: UVR5's processing choices. The window's look, the input lists and the
    session state are UVR6's own."""
    from uvr6.settings import schema as s

    keys = set(s.VR_KEYS) | set(s.DEMUCS_KEYS) | set(s.MDX_KEYS) | set(s.GENERAL_KEYS) | set(s.SHARED_KEYS)
    keys -= set(s.SESSION_ONLY_KEYS)
    keys -= set(s.UI_KEYS)
    keys -= {"help_hints_var", "is_task_complete", "user_code"}
    keys |= {"export_path", "chosen_process_method"}
    return keys


def read_settings(pickle_path: Path) -> dict:
    """UVR5's data.pkl read safely (plain values only) and brought up to UVR6's keys, limited to what
    is brought over, every number inside its control's range."""
    from uvr6.settings.store import clamped_for_log, load_legacy_pickle, migrate_values, usable_values

    data = migrate_values(load_legacy_pickle(Path(pickle_path)))
    data, _dropped = usable_values(data)
    keys = settings_keys()
    from uvr6 import constants as c

    # a model box UVR5 left empty ("Choose Model") never empties the one UVR6 has chosen
    picked = {k: clamped_for_log(k, v, "UVR5 settings") for k, v in data.items()
              if k in keys and v not in (c.CHOOSE_MODEL, c.NO_MODEL)}
    folder = picked.get("export_path")
    if not (isinstance(folder, str) and folder and os.path.isdir(folder)):
        picked.pop("export_path", None)          # an output folder that is gone is not brought over
    return picked


def apply_settings(settings, values: dict) -> int:
    """Put UVR5's values into UVR6's settings. Returns how many changed."""
    changed = 0
    for key, value in values.items():
        try:
            if settings.get(key) != value:
                settings[key] = value
                changed += 1
        except (KeyError, AttributeError, TypeError, ValueError) as e:
            log.info("UVR5 setting %s not brought over: %s", key, e)
    return changed


# ------------------------------------------------------------------ bringing it over
class Stopped(Exception):
    """The user pressed Stop."""


@dataclass
class Outcome:
    models_done: int = 0
    models_linked: int = 0
    presets_done: int = 0
    settings_changed: int = 0
    failed: list[str] = field(default_factory=list)
    stopped: bool = False


def _copy(source: Path, temp: Path, stop: Callable[[], bool], advance: Callable[[int], None]) -> None:
    with open(source, "rb") as r, open(temp, "wb") as w:
        while True:
            if stop():
                raise Stopped()
            chunk = r.read(CHUNK)
            if not chunk:
                break
            w.write(chunk)
            advance(len(chunk))
    try:
        shutil.copystat(source, temp)
    except OSError:
        pass


def bring_file(move: FileMove, stop: Callable[[], bool] = lambda: False,
               advance: Callable[[int], None] = lambda n: None, link: bool = True) -> bool:
    """One file, never over an existing one. Returns True when it was linked rather than copied."""
    target = move.target
    if target.exists():
        advance(move.size)
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + TEMP_SUFFIX)
    if temp.exists():
        temp.unlink()
    linked = False
    try:
        if link and move.size >= LINK_MIN_BYTES and move.source.suffix.lower() not in COPIED_SUFFIXES:
            try:
                os.link(move.source, temp)
                linked = True
                advance(move.size)
            except (OSError, NotImplementedError, AttributeError):
                linked = False
        if not linked:
            _copy(move.source, temp, stop, advance)
        if target.exists():                     # appeared meanwhile: UVR6's own copy wins
            temp.unlink()
            return False
        os.replace(temp, target)
        return linked
    except BaseException:
        try:
            if temp.exists():
                temp.unlink()
        except OSError:
            pass
        raise


def bring_over(found: Survey, models: bool, presets: bool, stop: Callable[[], bool] = lambda: False,
               progress: Callable[[int, int, str], None] = lambda done, total, name: None) -> Outcome:
    """The files of ``found`` that were chosen (settings are applied by the caller, on the GUI
    thread). ``progress`` gets bytes done, bytes in all and the file's name."""
    outcome = Outcome()
    moves = (list(found.models) if models else []) + (list(found.presets) if presets else [])
    total = sum(m.size for m in moves) or 1
    done = 0

    def advance(n: int) -> None:
        nonlocal done
        done += n
        progress(min(done, total), total, current)

    current = ""
    for move in moves:
        if stop():
            outcome.stopped = True
            break
        current = move.source.name
        progress(done, total, current)
        before = done
        try:
            linked = bring_file(move, stop, advance)
        except Stopped:
            outcome.stopped = True
            break
        except OSError as e:
            log.warning("could not bring %s over: %s", move.source, e)
            outcome.failed.append(f"{move.source.name}: {e.strerror or e}")
            done = before + move.size
            continue
        done = before + move.size
        if move in found.presets:
            outcome.presets_done += 1
        else:
            outcome.models_done += 1
            outcome.models_linked += int(linked)
    progress(min(done, total), total, "")
    return outcome


# ------------------------------------------------------------------ asked once
def marker_path(paths) -> Path:
    return Path(paths.user_data_dir) / MARKER_NAME


_asked_here: set[str] = set()       # this session: folders whose marker could not be written


def second_marker_path(paths) -> Path:
    """Where the answer is noted when the user data folder cannot be written: a small file of the
    user's own local folder, named after the user data folder so two folders never share one."""
    import hashlib

    full = os.path.normcase(os.path.abspath(str(paths.user_data_dir)))
    name = "uvr5_import_asked_" + hashlib.sha1(full.encode("utf-8", "surrogatepass")).hexdigest()[:16] + ".txt"
    if IS_WINDOWS and os.environ.get("LOCALAPPDATA"):
        base = Path(os.environ["LOCALAPPDATA"])
    elif IS_MACOS:
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    return base / "UVR6" / name


def was_asked(paths) -> bool:
    try:
        if marker_path(paths).exists():
            return True
        if str(second_marker_path(paths)) in _asked_here:
            return True
        return second_marker_path(paths).exists()
    except (OSError, RuntimeError, ValueError):
        return False


def mark_asked(paths, answer: str) -> None:
    try:
        path = marker_path(paths)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"UVR6 asked once whether to bring things over from UVR5. Answer: {answer}\n", encoding="utf-8")
    except OSError as e:
        log.warning("could not note that the UVR5 question was asked: %s", e)
        # asked once all the same: remembered for this session, and in a second place for the next start
        try:
            second = second_marker_path(paths)
            _asked_here.add(str(second))
            second.parent.mkdir(parents=True, exist_ok=True)
            second.write_text(f"UVR6 asked once whether to bring things over from UVR5. Answer: {answer}\n", encoding="utf-8")
        except (OSError, RuntimeError, ValueError) as e2:
            log.warning("the second place could not be written either: %s", e2)


def human_size(size: int) -> str:
    value = float(size)
    for unit in ("bytes", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.0f} {unit}" if unit in ("bytes", "KB", "MB") else f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} bytes"


__all__ = ["find_uvr5", "is_uvr5_folder", "resolve_folder", "survey", "Survey", "FileMove", "bring_over",
           "bring_file", "Outcome", "read_settings", "apply_settings", "settings_keys", "was_asked", "mark_asked",
           "marker_path", "human_size", "Stopped"]
