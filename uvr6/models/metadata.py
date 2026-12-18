"""Model metadata: what a model file is and how to run it.

UVR5 kept, per architecture folder, a model_data/ directory with:

    model_data.json          bundled hash -> parameters table (refreshed online)
    <hash>.json              per model override written when the user defines
                             or edits a model ("Edit Model Config", "Install Model")
    mdx_c_configs/<x>.yaml   configs for MDX23C, Roformer, SCNet and Bandit models

Lookup order is the override file, then the bundled table. When neither
knows the hash the caller decides what to do (UVR5 opened a dialog).

Record shapes (keys are UVR5's):

    VR:      vr_model_param, primary_stem, [nout, nout_lstm, is_karaoke, is_bv_model, is_bv_model_rebalanced]
    MDX:     compensate, mdx_dim_f_set, mdx_dim_t_set, mdx_n_fft_scale_set, primary_stem, [is_karaoke, ...]
    MDXC:    config_yaml, model_type, is_roformer, [is_karaoke]
    Apollo:  config_yaml
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import yaml
from ml_collections import ConfigDict

from uvr6 import constants as c
from uvr6.paths import AppPaths
from uvr6.translate import tr_noop

# the libyaml loader where PyYAML was built with it (about ten times the pure Python one on a
# model's config): it loads the same documents
_SAFE_YAML = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


class ConfigLoader(_SAFE_YAML):
    """The loader of every model config: yaml's safe loader plus the one Python tag the configs
    use, ``!!python/tuple`` (MSST writes its tuples that way). A config comes with a model from
    a stranger. PyYAML's full loader also resolves ``!!python/name:`` to any object of the
    running program (a function, a class), and a config has no use for that. Every bundled
    config loads to the same values with either loader."""


def _yaml_tuple(loader, node):
    return tuple(loader.construct_sequence(node))


ConfigLoader.add_constructor("tag:yaml.org,2002:python/tuple", _yaml_tuple)
_YAML_LOADER = ConfigLoader

log = logging.getLogger(__name__)

# UVR5 hard codes these for one legacy model whose hash never made the table.
WOOD_INST_MODEL_HASH = "0ec76fd9e65f81d8b4fbd13af4826ed8"
WOOD_INST_PARAMS = {"vr_model_param": "4band_v3", "primary_stem": "Woodwinds"}

TABLE_FILES = ("model_data.json", "model_name_mapper.json")

# the keys the model check reads without a default (inference/model_data.py)
VR_PARAM_KEYS = ("vr_model_param", "primary_stem")
MDX_PARAM_KEYS = ("compensate", "mdx_dim_f_set", "mdx_dim_t_set", "mdx_n_fft_scale_set", "primary_stem")


def params_complete(arch: str, params: dict) -> bool:
    """Whether a model's settings have every key the model check needs: an MDX-C model (a
    ``config_yaml``) reads its own yaml, every other MDX-Net model the five classic keys."""
    if arch == c.VR_ARCH_TYPE:
        return all(key in params for key in VR_PARAM_KEYS)
    if arch == c.MDX_ARCH_TYPE:
        return "config_yaml" in params or all(key in params for key in MDX_PARAM_KEYS)
    return True


def _load_json(path: Path, default):
    """The content of a json file, ``default`` for one that cannot be read. These files are read
    at every start (a table refreshed from the network, a settings file of a model), so no
    content of theirs may stop the application: a file nested a hundred thousand lists deep
    raises RecursionError, which is not a ValueError, so every exception is caught."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default
    except Exception as e:  # noqa: BLE001 (unreadable whatever the reason: the default is used)
        log.warning("%s could not be read (%s), it is ignored", Path(path).name, type(e).__name__)
        return default


def _overlay_tables(bundled: dict, refreshed: dict) -> dict:
    """The bundled table with the models folder's table laid over it, key by key per hash.

    The refreshed table is UVR5's online one. It knows nothing of the keys UVR6 added to a
    bundled entry (a Bandit v2 hash carries "sample_rate": 48000), so replacing a whole entry
    would take those away at the first online refresh. A refreshed value still wins
    for every key it carries, and a hash only one table knows is taken as it is."""
    merged = hash_entries(bundled, "a bundled model table")
    for model_hash, entry in hash_entries(refreshed, "the model table of the models folder").items():
        base = merged.get(model_hash)
        merged[model_hash] = {**base, **entry} if isinstance(base, dict) else entry
    return merged


def hash_entries(table, where: str = "a model table") -> dict:
    """The usable entries of a hash table: a text key and an object of settings. A table from the
    network is written into the models folder and read at every start, so an entry of another
    shape (a number, a list, a text) is skipped here with a warning, never passed on to a lookup."""
    if not isinstance(table, dict):
        if table:
            log.warning("%s is not a table, it is ignored", where)
        return {}
    kept = {key: value for key, value in table.items() if isinstance(key, str) and isinstance(value, dict)}
    if len(kept) != len(table):
        log.warning("%s: %d entries of the wrong shape were skipped", where, len(table) - len(kept))
    return kept


def has_markup(text) -> bool:
    """Whether a name holds what Qt could read as markup (an angle bracket), or a control
    character. Qt decides by the look of a text whether a label or a tooltip shows it as rich
    text, and rich text may name a picture on a network share. No model is named that way."""
    text = str(text or "")
    return "<" in text or ">" in text or any(ord(ch) < 32 for ch in text)


def name_entries(table, where: str = "a name mapper") -> dict:
    """The usable entries of a name mapper: text to text, and a display name without markup (the
    table is refreshed from the network and the name is shown all over the window)."""
    if not isinstance(table, dict):
        return {}
    kept = {key: value for key, value in table.items()
            if isinstance(key, str) and isinstance(value, str) and not has_markup(value)}
    if len(kept) != len(table):
        log.warning("%s: %d entries that are not plain text were skipped", where, len(table) - len(kept))
    return kept


def config_file_name(name) -> str:
    """The bare file name of a config a table or a settings file names. The name is data (a table
    refreshed from the network, a json in the models folder), so it never carries a folder: a
    value such as ``../../x.yaml`` or ``C:/x.yaml`` would make UVR read a file outside its config
    folders. Every config UVR ships or installs is named by its file name alone."""
    text = str(name or "").replace("\\", "/")
    return text.rsplit("/", 1)[-1].rsplit(":", 1)[-1]


# --- the numbers a config may ask for ----------------------------------------------------------------
# A config comes with a model from a stranger and its numbers size the network that is built from
# it: one with ``num_channels: 1000000000`` would ask for all the memory of the machine before any
# weight is read. The limits are far above every config UVR ships, by the kind of number its
# name says:
#
#   lengths in samples and rates (chunk_size, sample_rate, fs, sr)   largest real 960,000   limit 16,000,000
#   and the overlap or segment of a chunk (overlap_size, segment_size: at most a chunk long)
#   sizes of the spectrum (n_fft, hop, win, dim_f, dim_t, freq ...)   largest real 12,288    limit 131,072
#   and filter lengths in samples (SubRoformer's bandpass_filter_len and upsample_filter_len,
#   48,000 and 12,000 by default)
#   everything else (widths, depths, counts of layers and heads)      largest real 1,024     limit 8,192
#
# and a list holds at most 1,024 values (largest real 63) nested at most 16 deep (largest real 5).
# The sections that only steer training (their step counts and patience run to 1e24) size nothing
# and are not looked at. The limits stop absurd numbers. They are not a promise that a config
# inside them fits the memory of this machine.
CONFIG_RATE_LIMIT = 16_000_000
CONFIG_SPECTRUM_LIMIT = 131_072
CONFIG_SIZE_LIMIT = 8_192
CONFIG_LIST_LIMIT = 1_024
CONFIG_DEPTH_LIMIT = 16
_TRAINING_SECTIONS = ("training", "augmentations", "loss_multistft", "optimizer", "scheduler", "loss")
_SPECTRUM_WORDS = ("fft", "win", "hop", "freq", "bin", "rope", "position", "period", "dim_f", "dim_t", "scale", "stop",
                   "start", "end", "crop", "hl", "lpf", "band", "filter_len")


def config_number_limit(key: str) -> int:
    """The largest value a config may give the number named ``key``."""
    key = str(key).lower()
    if key.startswith("num_"):
        return CONFIG_SIZE_LIMIT                    # a count, whatever else its name holds (num_scales)
    if "chunk" in key or "rate" in key or key in ("fs", "sr"):
        return CONFIG_RATE_LIMIT
    if any(word in key for word in _SPECTRUM_WORDS):
        return CONFIG_SPECTRUM_LIMIT
    if "overlap" in key or "segment" in key:
        # a length in samples like a chunk's: overlap_size once got a width's limit and its config was
        # refused (num_overlap, a count, stays one above)
        return CONFIG_RATE_LIMIT
    return CONFIG_SIZE_LIMIT


CONFIG_VALUE_LIMIT = 200_000          # values looked at in one config, far past any real model's


def config_problem(data) -> str:
    """Why a model's config is not used, "" when its numbers are those of a model: see the limits
    above. ``data`` is the config as the yaml (or MedleyVox's json) loaded.

    A yaml alias makes one list or table appear in many places as the same object, so a small file
    of nested aliases could make the walk exponential. Each shared list or table is looked at
    once, and a walk past CONFIG_VALUE_LIMIT values stops."""
    seen: set[int] = set()
    budget = [CONFIG_VALUE_LIMIT]

    def look(value, key: str, depth: int) -> str:
        if depth > CONFIG_DEPTH_LIMIT:
            # these also go to the log: English here, the Install Model window translates the fixed one
            return tr_noop("The config is nested deeper than any model's config.")
        budget[0] -= 1
        if budget[0] < 0:
            return tr_noop("The config holds far more values than any model's config.")
        if hasattr(value, "items") or isinstance(value, (list, tuple)):
            if id(value) in seen:
                return ""
            seen.add(id(value))
        if hasattr(value, "items"):
            for name, inner in value.items():
                why = look(inner, str(name), depth + 1)
                if why:
                    return why
            return ""
        if isinstance(value, (list, tuple)):
            if len(value) > CONFIG_LIST_LIMIT:
                return f"The config gives {key} {len(value):,} values, far more than any model UVR runs (at most {CONFIG_LIST_LIMIT:,})."
            for inner in value:
                why = look(inner, key, depth + 1)
                if why:
                    return why
            return ""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return ""
        limit = config_number_limit(key)
        if value != value or abs(value) > limit:      # value != value: not a number
            shown = f"{value:,}" if isinstance(value, int) and abs(value) < 10 ** 15 else f"{float(value):.3g}"
            return f"The config asks for {key} = {shown}, far beyond any model UVR runs (at most {limit:,})."
        return ""

    if not hasattr(data, "items"):
        return ""
    for section, content in data.items():
        if str(section) in _TRAINING_SECTIONS:
            continue
        why = look(content, str(section), 1)
        if why:
            return why
    return ""


def config_file_problem(path: str | os.PathLike) -> str:
    """``config_problem`` of a config file ("" for one that cannot be read: its reader says so)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return config_problem(yaml.load(f, Loader=_YAML_LOADER))
    except Exception:  # noqa: BLE001
        return ""


def load_yaml_config(path: str | os.PathLike, is_get_dict: bool = False, is_mdx: bool = False):
    """UVR5 get_yaml_data: a ConfigDict (or plain dict) or None when unreadable.
    With is_mdx the config must carry the keys the MDXC loop needs."""
    path = Path(path)
    config = None
    try:
        if path.is_file():
            with open(path, "r", encoding="utf-8") as f:
                raw = yaml.load(f, Loader=_YAML_LOADER)
            problem = config_problem(raw)
            if problem:
                # numbers no model has: the config is not handed on to build a network from
                log.warning("config %s is not used: %s", path.name, problem)
                return None
            from uvr6.models import msrkit

            config = ConfigDict(msrkit.translate_if_msrkit(raw))     # an MSRKit yaml (xlance) as MSST's schema
            if is_get_dict:
                config = dict(config)
        if is_mdx and config is not None:
            try:
                config.audio.chunk_size
                config.training.instruments
                config.training.target_instrument
            except Exception as e:
                log.warning("config %s is missing required keys: %s", path, e)
                config = None
    except Exception as e:
        log.warning("could not read yaml %s: %s", path, e)
    return config


class MetadataTables:
    """Hash tables and per model overrides for every architecture folder."""

    def __init__(self, paths: AppPaths):
        self.paths = paths
        self.vr_table: dict[str, dict] = {}
        self.mdx_table: dict[str, dict] = {}
        self.reload()

    def reload(self) -> None:
        # bundled tables first, then whatever the models folder carries (newer, user refreshed),
        # laid over them key by key so a refresh never removes what only the bundled entry knows
        self.vr_table = _overlay_tables(_load_json(self.paths.bundled_vr_hash_json, {}),
                                        _load_json(self.paths.vr_hash_json, {}))
        self.mdx_table = _overlay_tables(_load_json(self.paths.bundled_mdx_hash_json, {}),
                                         _load_json(self.paths.mdx_hash_json, {}))
        # the MedleyVox table has no UVR5 ancestor and no online refresh: bundled only
        self.medleyvox_table = hash_entries(_load_json(self.paths.bundled_medleyvox_hash_json, {}))
        self.historical_denoiser_table = hash_entries(_load_json(self.paths.bundled_historical_denoiser_hash_json, {}))
        self.audiosr_table = hash_entries(_load_json(self.paths.bundled_audiosr_hash_json, {}))
        self.universr_table = hash_entries(_load_json(self.paths.bundled_universr_hash_json, {}))
        self.apollo_table = hash_entries(_load_json(self.paths.bundled_apollo_hash_json, {}))

    def _hash_dir(self, arch: str) -> Path:
        if arch == c.VR_ARCH_TYPE:
            return self.paths.vr_hash_dir
        if arch == c.MDX_ARCH_TYPE:
            return self.paths.mdx_hash_dir
        if arch == c.APOLLO_TYPE:
            return self.paths.apollo_hash_dir
        if arch == c.MEDLEYVOX_TYPE:
            return self.paths.medleyvox_hash_dir
        if arch == c.UNIVERSR_TYPE:
            return self.paths.universr_hash_dir
        if arch == c.AUDIOSR_TYPE:
            return self.paths.audiosr_hash_dir
        if arch == c.HISTORICAL_DENOISER_TYPE:
            return self.paths.historical_denoiser_hash_dir
        if arch == c.MIDI_TYPE:
            # the transcription models: no bundled table, the record an install
            # writes names the network and the sizes read from the weights
            return self.paths.midi_hash_dir
        raise ValueError(f"no metadata folder for {arch}")

    def medleyvox_config_path(self, name: str) -> Path:
        """A MedleyVox model's json (the repository's ``{target}.json``) in its configs folder."""
        return self.paths.medleyvox_config_dir / config_file_name(name)

    def universr_config_path(self, name: str) -> Path:
        """A UniverSR model's yaml (the repository's ``config.yaml``) in its configs folder."""
        return self.paths.universr_config_dir / config_file_name(name)

    def _table(self, arch: str) -> dict[str, dict]:
        if arch == c.VR_ARCH_TYPE:
            return self.vr_table
        if arch == c.MDX_ARCH_TYPE:
            return self.mdx_table
        if arch == c.MEDLEYVOX_TYPE:
            return self.medleyvox_table
        if arch == c.HISTORICAL_DENOISER_TYPE:
            return self.historical_denoiser_table
        if arch == c.AUDIOSR_TYPE:
            return self.audiosr_table
        if arch == c.UNIVERSR_TYPE:
            return self.universr_table
        if arch == c.APOLLO_TYPE:
            return self.apollo_table
        return {}

    def override_path(self, arch: str, model_hash: str) -> Path:
        return self._hash_dir(arch) / f"{model_hash}.json"

    def lookup(self, arch: str, model_hash: str | None) -> dict[str, Any] | None:
        """Override file first, then the bundled table. None when unknown."""
        if not model_hash:
            return None
        if arch == c.VR_ARCH_TYPE and model_hash == WOOD_INST_MODEL_HASH:
            return dict(WOOD_INST_PARAMS)
        table_entry = self._table_entry(arch, model_hash)
        override = self.override_path(arch, model_hash)
        if override.is_file():
            data = _load_json(override, None)
            if isinstance(data, dict):
                if params_complete(arch, data):
                    return data
                # an override missing keys (hand written, {"primary_stem": "Vocals"}) would raise a
                # KeyError in the model check: the table fills what it lacks, and with no table
                # entry the model is unknown, so its setup is offered
                if table_entry is not None and params_complete(arch, {**table_entry, **data}):
                    return {**table_entry, **data}
                return table_entry
        return table_entry

    def _table_entry(self, arch: str, model_hash: str) -> dict[str, Any] | None:
        table = self._table(arch)
        if model_hash in table:
            return dict(table[model_hash])
        # UVR5 matched with "hash in key", which also catches the odd multi hash key.
        for key, params in table.items():
            if model_hash in key:
                return dict(params)
        return None

    def has_override(self, arch: str, model_hash: str) -> bool:
        return self.override_path(arch, model_hash).is_file()

    def save_override(self, arch: str, model_hash: str, params: dict[str, Any]) -> Path:
        path = self.override_path(arch, model_hash)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(params, f, indent=4)
        return path

    def clear_overrides(self, arch: str) -> int:
        """UVR5 "Clear Auto-Set Cache": delete every per model json in the folder."""
        folder = self._hash_dir(arch)
        removed = 0
        if not folder.is_dir():
            return 0
        for name in os.listdir(folder):
            path = folder / name
            if name in TABLE_FILES or path.is_dir():
                continue
            if name.endswith(c.JSON):
                try:
                    path.unlink()
                    removed += 1
                except OSError as e:
                    log.warning("could not remove %s: %s", path, e)
        return removed

    def update_tables(self, vr_table: dict | None = None, mdx_table: dict | None = None,
                      mdx_name_mapper: dict | None = None, demucs_name_mapper: dict | None = None) -> None:
        """Write refreshed tables to disk (UVR5 download_model_settings).

        Only the entries of the right shape are written (``hash_entries``, ``name_entries``), and a
        table with none is not written at all, so a wrong file on the server never replaces a good
        one in the models folder."""
        writes = [
            (vr_table, self.paths.vr_hash_json, hash_entries),
            (mdx_table, self.paths.mdx_hash_json, hash_entries),
            (mdx_name_mapper, self.paths.mdx_name_mapper_json, name_entries),
            (demucs_name_mapper, self.paths.demucs_name_mapper_json, name_entries),
        ]
        for data, path, usable in writes:
            if data is None:
                continue
            received = len(data) if isinstance(data, dict) else 0
            data = usable(data, f"the refreshed {path.name}")
            if not data and received:
                log.warning("the refreshed %s has no usable entry, the copy in the models folder is kept", path.name)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
        self.reload()

    # --- MDXC and Apollo yaml configs ------------------------------------------------
    def mdx_c_config_path(self, config_yaml: str) -> Path:
        """The models folder copy wins, the bundled copy is the fallback."""
        config_yaml = config_file_name(config_yaml)
        local = self.paths.mdx_c_config_dir / config_yaml
        if local.is_file():
            return local
        bundled = self.paths.bundled_mdx_c_config_dir / config_yaml
        return bundled if bundled.is_file() else local

    def apollo_config_path(self, config_yaml: str) -> Path:
        """The models folder copy wins, the bundled copy is the fallback."""
        config_yaml = config_file_name(config_yaml)
        local = self.paths.apollo_config_dir / config_yaml
        if local.is_file():
            return local
        bundled = self.paths.bundled_apollo_config_dir / config_yaml
        return bundled if bundled.is_file() else local

    def list_mdx_c_configs(self) -> list[str]:
        names = set()
        for folder in (self.paths.bundled_mdx_c_config_dir, self.paths.mdx_c_config_dir):
            if folder.is_dir():
                names.update(n for n in os.listdir(folder) if n.endswith(c.YAML))
        return sorted(names)
