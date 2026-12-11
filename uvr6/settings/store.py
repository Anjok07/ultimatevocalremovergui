"""Load and save settings.

UVR6 stores settings as JSON in the user data folder. On first run it
migrates UVR5's data.pkl if one sits in the application folder, then
leaves the pickle alone (UVR5 keeps working from it).
"""
from __future__ import annotations

import io
import json
import logging
import math
import os
import pickle
import shutil
import tempfile
from pathlib import Path
from typing import Any

from uvr6.paths import AppPaths
from uvr6.settings.schema import DEFAULT_DATA, SETTINGS_VERSION, Settings, clamp_choice, clamp_number, clamp_text_number

log = logging.getLogger(__name__)


class _SettingsUnpickler(pickle.Unpickler):
    """data.pkl only ever held plain Python values. Refuse anything else."""

    SAFE = {("builtins", n) for n in ("dict", "list", "tuple", "set", "str", "int", "float", "bool", "NoneType")}

    def find_class(self, module: str, name: str):
        if (module, name) in self.SAFE:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"data.pkl contains unexpected object {module}.{name}")


def load_legacy_pickle(path: Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        data = _SettingsUnpickler(f).load()
    if not isinstance(data, dict):
        raise ValueError("data.pkl is not a settings dictionary")
    # Tuples (input_paths) become lists so the JSON round trip is lossless.
    return json.loads(json.dumps(data, default=list))


def migrate_audio_tool_inputs(data: dict[str, Any]) -> dict[str, Any]:
    """The Audio Tools have their own input list. A settings file from before that list
    has no such key: it starts as the files of input_paths that still exist, in the same order, once.
    A file that already has the key (even empty, the user may have cleared it) is left alone, and
    input_paths is never touched."""
    if "audio_tool_inputs" in data:
        return data
    paths = data.get("input_paths")
    if not isinstance(paths, (list, tuple)):
        return data
    kept = [p for p in paths if isinstance(p, str) and os.path.isfile(p)]
    if kept:
        data = dict(data)
        data["audio_tool_inputs"] = kept
    return data


def migrate_input_split(data: dict[str, Any]) -> dict[str, Any]:
    """The Audio Tools' list is split by kind. A settings file from before the split has no manual_ensemble_inputs:
    once, the shared list is copied into it, and into AutoMashup's songs when it has none (the first file
    the main song), so nobody loses files. The shared list stays for the single-file tools. A file that
    has the key (even empty, the user may have cleared it) is left alone."""
    if "manual_ensemble_inputs" in data:
        return data
    shared = data.get("audio_tool_inputs")
    if not isinstance(shared, (list, tuple)):
        return data
    files = [p for p in shared if isinstance(p, str) and p]
    if not files:
        return data
    data = dict(data)
    data["manual_ensemble_inputs"] = list(files)
    if not data.get("automashup_tracks"):
        songs = [p for p in files if os.path.isfile(p)]
        if songs:
            data["automashup_tracks"] = [{"path": p, "main": i == 0} for i, p in enumerate(songs)]
    return data


def migrate_remix_drums(data: dict[str, Any]) -> dict[str, Any]:
    """AutoMashup's Remix Drums was On or Off (a bool) in older builds, then three choices: On,
    Main drums, Off. A file that stored the bool keeps what it meant."""
    value = data.get("automashup_remix_drums")
    if isinstance(value, bool):
        data = dict(data)
        data["automashup_remix_drums"] = "On" if value else "Off"
    return data


def migrate_values(data: dict[str, Any]) -> dict[str, Any]:
    """Keys a file from an older build implies. The Align Inputs settings of UVR5 map onto the
    alignment engine's keys when those are missing (a file that has them is left alone)."""
    from uvr6.tools.align import legacy_align_values

    data = dict(data)
    data.update(legacy_align_values(data))
    # the one shared set of Rubber Band options of an older build: copied once into
    # each tool's own keys (the tools never share these settings)
    from uvr6.settings.schema import migrate_shared_rubberband

    data = migrate_shared_rubberband(data)
    data = migrate_audio_tool_inputs(data)
    data = migrate_input_split(data)
    data = migrate_remix_drums(data)
    # AutoMashup's Fine Tuning numbers were plain numbers in older builds. They are now
    # "Automatic" or the text of the number the user set: a number at what was the default is
    # Automatic (nobody chose it), any other one is kept as the user's own.
    from uvr6.settings.schema import AUTOMASHUP_AUTOMATIC, AUTOMATIC, TEXT_NUMBER_RANGES, _box_text

    for key, (start, low, high, _step) in AUTOMASHUP_AUTOMATIC.items():
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if value != value or abs(float(value) - start) < 1e-9:
            data[key] = AUTOMATIC
        else:
            data[key] = _box_text(min(max(float(value), low), high), TEXT_NUMBER_RANGES[key][2])
    return data


NUMBER_LIMIT = 2 ** 31      # what a 32 bit control holds: no setting of the application comes near it


def _holdable(number) -> bool:
    """A finite number a control can be given (not NaN, not infinite, inside 32 bits)."""
    try:
        return math.isfinite(number) and abs(number) < NUMBER_LIMIT
    except (OverflowError, TypeError, ValueError):
        return False


def _fits(value: Any, default: Any) -> bool:
    """Whether ``value`` is of a kind the setting whose default is ``default`` can hold. The check
    is about the kind only (a table where a number belongs, nothing where a list belongs): a
    number or a text that the setting can hold is never judged here, so every file the
    application wrote itself, and every UVR5 file, passes whole. The one judgement of size is a
    number no control of the application can hold at all (``_holdable``): a spin box given one
    raises."""
    if default is None:
        return True
    if isinstance(default, bool):
        return isinstance(value, (bool, int)) and not isinstance(value, float)
    if isinstance(default, (int, float)):
        if isinstance(value, (int, float)):
            return _holdable(value)
        if isinstance(value, str):
            try:
                return _holdable(float(value))
            except ValueError:
                return False
        return False
    if isinstance(default, str):
        if isinstance(value, bool):
            return False
        return isinstance(value, str) or (isinstance(value, (int, float)) and _holdable(value))
    if isinstance(default, (list, tuple)):
        return isinstance(value, (list, tuple))
    if isinstance(default, dict):
        return isinstance(value, dict)
    return True


def _texts(items) -> bool:
    return all(isinstance(item, str) for item in items)


# the list settings whose items the window reads as they are: an item of another kind (a number,
# a nested list) would stop the window from being built, so the whole list is then
# judged unusable like any other value of the wrong kind
_ITEMS_FIT = {
    "input_paths": _texts,
    "audio_tool_inputs": _texts,
    "manual_ensemble_inputs": _texts,
    "DualBatch_inputPaths": lambda items: all(isinstance(pair, (list, tuple)) and _texts(pair) for pair in items),
}


def usable_values(data: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """``data`` without the values its settings cannot hold, and the names of those settings
    (they keep their defaults). Keys this build does not know are passed on untouched."""
    usable: dict[str, Any] = {}
    dropped: list[str] = []
    # Remix Drums' old bool (a file or preset from an older build) becomes its choice before the
    # kinds are checked, or it would be dropped and an Off would come back On
    data = migrate_remix_drums(data)
    for key, value in data.items():
        if key in DEFAULT_DATA and (not _fits(value, DEFAULT_DATA[key]) or (key in _ITEMS_FIT and not _ITEMS_FIT[key](value))):
            dropped.append(str(key))
            continue
        usable[key] = clamped_for_log(key, value, "settings.json")
    return usable, dropped


def clamped_for_log(key: str, value: Any, source: str) -> Any:
    """``value`` brought into its control's range (``schema.clamp_number``) or to one
    of its box's choices (``schema.clamp_choice``), with one line in the log when it
    moved, so a value the user never chose can be traced. No dialog."""
    clamped, changed = clamp_number(key, value)
    if not changed:
        clamped, changed = clamp_choice(key, value)
    if not changed:
        clamped, changed = clamp_text_number(key, value)      # the spin boxes that store text
    if changed:
        log.warning("%s: %s was %r, outside what its control allows, so %r is used", source, key, value, clamped)
    return clamped


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name, dir=path.parent)
    try:
        with io.open(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class SettingsStore:
    def __init__(self, paths: AppPaths):
        self.paths = paths

    @property
    def path(self) -> Path:
        return self.paths.settings_file

    def load(self) -> Settings:
        """Settings from settings.json, migrated from data.pkl, or defaults."""
        if self.path.is_file():
            # A settings file of any shape never stops the application. One that cannot be read, or
            # that holds something other than a table of settings, counts as no file (defaults), and
            # a value of a kind its setting cannot hold falls back to that setting's default. Either
            # way the file is copied to settings.json.bad first: the next save writes over
            # settings.json, and what the user had is then still there to look at.
            try:
                # utf-8-sig: a file saved by an editor that puts a byte order mark first (older Notepad)
                # reads like any other
                with open(self.path, "r", encoding="utf-8-sig") as f:
                    data = json.load(f)
                if not isinstance(data, dict):
                    raise ValueError(f"a {type(data).__name__} where the table of settings was expected")
                data, dropped = usable_values(data)
                settings = Settings(migrate_values(data))
            except Exception as e:  # noqa: BLE001 (a file cut short, of the wrong shape, nested past what the parser takes)
                kept = self._keep_bad_copy()
                log.warning("settings.json unreadable (%s: %s), starting from defaults%s", type(e).__name__, str(e)[:200],
                            f". The file was kept as {kept.name}" if kept else "")
                return Settings()
            if dropped:
                kept = self._keep_bad_copy()
                log.warning("settings.json holds %d value(s) of the wrong kind (%s), their defaults are used%s",
                            len(dropped), ", ".join(sorted(dropped)[:8]), f". The file was kept as {kept.name}" if kept else "")
            return settings

        legacy = self.paths.legacy_settings_pickle
        if legacy.is_file():
            try:
                data = load_legacy_pickle(legacy)
                migrated = migrate_values(data)
                # a UVR5 box that took typed numbers can hold one past UVR6's control
                settings = Settings({k: clamped_for_log(k, v, "UVR5 settings") for k, v in migrated.items()})
                self.save(settings)
                log.info("migrated UVR5 settings from %s", legacy)
                return settings
            except Exception as e:
                log.warning("could not migrate %s (%s), starting from defaults", legacy, e)

        return Settings()

    @property
    def bad_copy_path(self) -> Path:
        return self.path.with_name(self.path.name + ".bad")

    def _keep_bad_copy(self) -> Path | None:
        """Copy a settings file that could not be used beside itself (settings.json.bad, the last
        one only). Returns where it is, or None when it could not be copied."""
        try:
            shutil.copyfile(self.path, self.bad_copy_path)
            return self.bad_copy_path
        except OSError as e:
            log.warning("the unusable settings.json could not be kept as a copy: %s", e)
            return None

    def save(self, settings: Settings) -> None:
        data = {"settings_version": SETTINGS_VERSION, **settings.to_dict()}
        _atomic_write_text(self.path, json.dumps(data, indent=4))
