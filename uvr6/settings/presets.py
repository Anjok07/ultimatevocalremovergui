"""Saved settings presets and saved ensembles.

File formats are UVR5's:

    saved_settings/<Name_With_Underscores>.json   the preset dict (Settings.preset_dict())
    saved_ensembles/<Name_With_Underscores>.json  {"ensemble_main_stem", "ensemble_type", "selected_models"}

Display names swap underscores back to spaces, as UVR5 did. On first run
the presets UVR5 kept under gui_data/ are copied into the user data folder.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import natsort

from uvr6 import constants as c
from uvr6.paths import AppPaths
from uvr6.settings.schema import (
    DEFAULT_DATA, DEMUCS_KEYS, GENERAL_KEYS, MDX_KEYS, SHARED_KEYS, VR_KEYS, Settings,
)
from uvr6.settings.store import _atomic_write_text, clamped_for_log, usable_values

log = logging.getLogger(__name__)


class PresetError(ValueError):
    """A saved settings file that cannot be read (cut short, hand edited, not a table of settings)."""


def apply_preset(settings: Settings, preset: dict[str, Any], process_method: str | None = None,
                 is_default_reset: bool = False) -> None:
    """UVR5 load_saved_settings: copy preset values into settings, limited
    to the keys for the active process method unless this is a full reset.
    Ensemble Mode always loads everything."""
    from uvr6.settings.schema import migrate_shared_rubberband

    preset = migrate_shared_rubberband(preset)     # a preset with the older shared Rubber Band keys
    loaded = {**DEFAULT_DATA, **preset}
    if any(k not in preset for k in DEFAULT_DATA):
        loaded["batch_size"] = c.DEF_OPT
        loaded["is_mdx_c_seg_def"] = True

    is_default_reset = is_default_reset or process_method == c.ENSEMBLE_MODE
    groups: list[tuple[str, ...]] = []
    if process_method == c.VR_ARCH_PM or is_default_reset:
        groups.append(VR_KEYS)
    if process_method == c.DEMUCS_ARCH_TYPE or is_default_reset:
        groups.append(DEMUCS_KEYS)
    if process_method == c.MDX_ARCH_TYPE or is_default_reset:
        groups.append(MDX_KEYS)
    if is_default_reset:
        groups.append(GENERAL_KEYS)
        settings.DualBatch_inputPaths = []
    groups.append(SHARED_KEYS)

    for group in groups:
        for key in group:
            if key in loaded:
                # a number past its control's range comes in at the nearest bound
                settings[key] = clamped_for_log(key, loaded[key], "preset")


def _display_name(path: Path) -> str:
    return path.stem.replace("_", " ")


def _remove_file(path: Path) -> bool:
    """Remove a saved file after the user's Yes. The read only flag of a file (Windows file
    Properties) is cleared first, as Explorer does after its own question. A file that still
    cannot go (in use) is logged and stays."""
    if not path.is_file():
        return False
    try:
        if not os.access(path, os.W_OK):
            os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        path.unlink()
        return True
    except OSError as e:
        log.warning("could not remove %s: %s", path, e)
        return False


def _rewrite(path: Path, data) -> bool:
    """Write a saved file again for a model rename. A file that cannot be written (read only, in
    use) is logged and left as it is, so the rename goes on with the files after it."""
    try:
        _atomic_write_text(path, json.dumps(data, indent=4))
        return True
    except OSError as e:
        log.warning("could not write %s for a model rename: %s", path, e)
        return False


def _file_name(display_name: str) -> str:
    return display_name.replace(" ", "_") + ".json"


@dataclass
class SavedEnsemble:
    name: str
    ensemble_main_stem: str
    ensemble_type: str
    selected_models: list[str] = field(default_factory=list)
    # how many times a model counts in an average (model -> a whole number above 1), written only
    # when a model counts more than once: an ensemble without weights keeps UVR5's file format
    model_weights: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = {
            "ensemble_main_stem": self.ensemble_main_stem,
            "ensemble_type": self.ensemble_type,
            "selected_models": list(self.selected_models),
        }
        weights = {m: n for m, n in _clean_weights(self.model_weights).items() if m in self.selected_models}
        if weights:
            out["model_weights"] = weights
        return out


def _clean_weights(table) -> dict[str, int]:
    from uvr6.audio.ensemble_algorithms import clean_weights

    return clean_weights(table)


class PresetStore:
    def __init__(self, paths: AppPaths):
        self.paths = paths
        self.settings_dir = paths.saved_settings_dir
        self.ensembles_dir = paths.saved_ensembles_dir

    # --- first run migration ------------------------------------------------
    def migrate_legacy(self) -> int:
        """Copy UVR5's gui_data presets that are not already present. Returns the count copied."""
        copied = 0
        for src_dir, dst_dir in ((self.paths.legacy_saved_settings_dir, self.settings_dir),
                                 (self.paths.legacy_saved_ensembles_dir, self.ensembles_dir)):
            if not src_dir.is_dir():
                continue
            dst_dir.mkdir(parents=True, exist_ok=True)
            for src in src_dir.glob("*.json"):
                dst = dst_dir / src.name
                if not dst.exists():
                    try:
                        shutil.copy2(src, dst)
                        copied += 1
                    except OSError as e:
                        log.warning("could not copy preset %s: %s", src, e)
        return copied

    # --- saved settings ---------------------------------------------------------
    def list_settings(self) -> list[str]:
        if not self.settings_dir.is_dir():
            return []
        return natsort.natsorted(_display_name(p) for p in self.settings_dir.glob("*.json"))

    def load_settings(self, name: str) -> dict[str, Any] | None:
        """The preset's values (None when there is no such file). A file that cannot be read raises
        PresetError, and a value of a kind its setting cannot hold is left out (the setting then
        takes its default, as at the start with settings.json)."""
        path = self.settings_dir / _file_name(name)
        if not path.is_file():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError, RecursionError) as e:
            raise PresetError(f"{path.name} could not be read: {e}") from e
        if not isinstance(data, dict):
            raise PresetError(f"{path.name} holds a {type(data).__name__}, not a table of settings")
        data, dropped = usable_values(data)
        if dropped:
            log.warning("preset %s: %d value(s) of the wrong kind left out (%s)", path.name, len(dropped),
                        ", ".join(sorted(dropped)[:8]))
        return data

    def save_settings(self, name: str, settings: Settings) -> Path:
        path = self.settings_dir / _file_name(name)
        # written whole or not at all: a crash in the middle never leaves a preset cut short
        _atomic_write_text(path, json.dumps(settings.preset_dict(), indent=4))
        return path

    def delete_settings(self, name: str) -> bool:
        return _remove_file(self.settings_dir / _file_name(name))

    # --- saved ensembles --------------------------------------------------------
    def list_ensembles(self) -> list[str]:
        if not self.ensembles_dir.is_dir():
            return []
        return natsort.natsorted(_display_name(p) for p in self.ensembles_dir.glob("*.json"))

    def load_ensemble(self, name: str) -> SavedEnsemble | None:
        path = self.ensembles_dir / _file_name(name)
        if not path.is_file():
            return None
        # a file cut short, or holding something other than a table, is read as no saved ensemble,
        # and the log says why
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError, RecursionError) as e:
            log.warning("saved ensemble %s could not be read: %s", path.name, e)
            return None
        if not isinstance(data, dict):
            log.warning("saved ensemble %s holds a %s, not an ensemble", path.name, type(data).__name__)
            return None
        models = data.get("selected_models", [])
        return SavedEnsemble(
            name=name,
            ensemble_main_stem=str(data.get("ensemble_main_stem", c.CHOOSE_STEM_PAIR)),
            ensemble_type=str(data.get("ensemble_type", c.MAX_MIN)),
            selected_models=[m for m in models if isinstance(m, str)] if isinstance(models, list) else [],
            model_weights=_clean_weights(data.get("model_weights")),
        )

    def save_ensemble(self, ensemble: SavedEnsemble) -> Path:
        path = self.ensembles_dir / _file_name(ensemble.name)
        _atomic_write_text(path, json.dumps(ensemble.to_dict(), indent=4))
        return path

    def delete_ensemble(self, name: str) -> bool:
        return _remove_file(self.ensembles_dir / _file_name(name))

    def rename_model_in_presets(self, arch: str, old_display: str, new_display: str) -> int:
        """A model's alias changed: every saved settings file that names it by the old display name
        (the main picker's key, or an "<arch>: <name>" tag of a secondary model, the pre process
        model or the vocal splitter) names it by the new one. Returns how many files changed."""
        from uvr6.models.installer import rename_in_settings

        changed = 0
        for path in self.settings_dir.glob("*.json"):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            if rename_in_settings(data, arch, old_display, new_display) and _rewrite(path, data):
                changed += 1
        return changed

    def rename_model_in_ensembles(self, old_model: str, new_model: str) -> int:
        """UVR5 update_ensemble_model_alias: keep saved ensembles valid when a model alias changes."""
        changed = 0
        for path in self.ensembles_dir.glob("*.json"):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue    # not an ensemble (a file holding a list): skipped
            models = data.get("selected_models")
            if isinstance(models, list) and old_model in models:
                data["selected_models"] = [new_model if m == old_model else m for m in models]
                weights = data.get("model_weights")
                if isinstance(weights, dict) and old_model in weights:
                    weights[new_model] = weights.pop(old_model)     # the model keeps its weight under its new name
                if _rewrite(path, data):    # whole or not at all, as a save
                    changed += 1
        return changed
