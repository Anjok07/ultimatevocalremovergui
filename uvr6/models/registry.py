"""Model discovery, naming and identity.

Everything here mirrors UVR5 so an existing models folder works unchanged:

* Folders: VR_Models (.pth), MDX_Net_Models (.onnx, .ckpt), Demucs_Models
  (.ckpt, .gz, .th) plus Demucs_Models/v3_v4_repo (.yaml), Apollo_Models
  (.bin, .ckpt).
* model_name (UVR5's "file_name"): the file stem, except MDX .ckpt files
  and Apollo files which keep their extension. Settings and presets store
  the display name, which is model_name run through the name mapper and
  the user's .uvralias files.
* Ensemble tags are "<arch>: <display name>".
* Identity is md5 of the last 10,000 KiB of the file (whole file when
  smaller). The registry caches hashes by path, size and mtime on disk so
  a restart does not rehash every model.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import natsort

from uvr6 import constants as c
from uvr6.paths import AppPaths

log = logging.getLogger(__name__)

HASH_TAIL_BYTES = 10000 * 1024


def uvr_model_hash(path: str | os.PathLike) -> str | None:
    """UVR5 get_model_hash: md5 of the last 10,000 KiB, or the whole file."""
    path = Path(path)
    if not path.is_file():
        return None
    try:
        with open(path, "rb") as f:
            try:
                f.seek(-HASH_TAIL_BYTES, 2)
            except OSError:
                f.seek(0)
            return hashlib.md5(f.read()).hexdigest()
    except OSError:
        return None


ARCH_FOLDERS = {
    c.VR_ARCH_TYPE: "vr",
    c.MDX_ARCH_TYPE: "mdx",
    c.DEMUCS_ARCH_TYPE: "demucs",
    c.APOLLO_TYPE: "apollo",
    c.MEDLEYVOX_TYPE: "medleyvox",
    c.UNIVERSR_TYPE: "universr",
    c.HISTORICAL_DENOISER_TYPE: "historical_denoiser",
    c.AUDIOSR_TYPE: "audiosr",
    c.MIDI_TYPE: "midi",
}

# the transcription models: MuScriptor is published as a safetensors file and kept as one
MIDI_EXTS = (".safetensors",)


@dataclass(frozen=True)
class ModelFile:
    arch: str
    path: Path
    model_name: str
    display_name: str

    @property
    def ensemble_tag(self) -> str:
        return f"{self.arch}{c.ENSEMBLE_PARTITION}{self.display_name}"

    @property
    def basename(self) -> str:
        """UVR5 model_basename: file name without extension."""
        return self.path.stem if self.path.suffix != ".gz" else Path(self.path.stem).stem

    @property
    def exists(self) -> bool:
        return self.path.is_file()


def _load_json(path: Path, default):
    """The content of a json file, ``default`` for one that cannot be read. The registry is built
    at every start, so no content of the hash cache, a name mapper or the alias history may stop
    it (a file nested a hundred thousand lists deep raises RecursionError, not ValueError)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default
    except Exception as e:  # noqa: BLE001 (unreadable whatever the reason: the default is used)
        log.warning("%s could not be read (%s), it is ignored", Path(path).name, type(e).__name__)
        return default


def _text_pairs(mapper, where: str) -> dict:
    """The text to text pairs of a name mapper. The copy in the models folder is refreshed from
    the network and the registry is built at every start of the application, so a value of
    another type (a list, an object) is skipped and never raises."""
    if not isinstance(mapper, dict):
        if mapper:
            log.warning("%s is not a name table, it is ignored", where)
        return {}
    from uvr6.models.metadata import has_markup

    # a display name with an angle bracket would be read as markup by a label or a tooltip: skipped
    kept = {key: value for key, value in mapper.items()
            if isinstance(key, str) and isinstance(value, str) and not has_markup(value)}
    if len(kept) != len(mapper):
        log.warning("%s: %d entries that are not plain text were skipped", where, len(mapper) - len(kept))
    return kept


def _merge_mapper(local: dict, bundled: dict) -> dict:
    merged = _text_pairs(local, "the name mapper of the models folder")
    for key, value in _text_pairs(bundled, "the bundled name mapper").items():
        merged.setdefault(key, value)
    return merged


class HashCache:
    """path -> (size, mtime_ns, hash), persisted as JSON."""

    def __init__(self, file: Path):
        self.file = file
        self._lock = threading.Lock()
        self._entries: dict[str, list] = {}
        data = _load_json(file, {})
        if isinstance(data, dict):
            self._entries = {k: v for k, v in data.items() if isinstance(v, list) and len(v) == 3}
        self._dirty = False

    def peek(self, path: Path) -> str | None:
        """The cached hash of a file that is unchanged, or None: nothing is hashed here."""
        try:
            st = path.stat()
        except OSError:
            return None
        with self._lock:
            entry = self._entries.get(str(path))
            if entry and entry[0] == st.st_size and entry[1] == st.st_mtime_ns:
                return entry[2]
        return None

    def get(self, path: Path) -> str | None:
        try:
            st = path.stat()
        except OSError:
            return None
        key = str(path)
        with self._lock:
            entry = self._entries.get(key)
            if entry and entry[0] == st.st_size and entry[1] == st.st_mtime_ns:
                return entry[2]
        digest = uvr_model_hash(path)
        if digest:
            with self._lock:
                self._entries[key] = [st.st_size, st.st_mtime_ns, digest]
                self._dirty = True
        return digest

    def forget(self, path: Path) -> None:
        with self._lock:
            if self._entries.pop(str(path), None) is not None:
                self._dirty = True

    def save(self) -> None:
        with self._lock:
            if not self._dirty:
                return
            try:
                self.file.parent.mkdir(parents=True, exist_ok=True)
                with open(self.file, "w", encoding="utf-8") as f:
                    json.dump(self._entries, f)
                self._dirty = False
            except OSError as e:
                log.warning("could not write hash cache: %s", e)


class ModelRegistry:
    def __init__(self, paths: AppPaths):
        self.paths = paths
        self.hash_cache = HashCache(paths.hash_cache_file)
        self._lock = threading.RLock()
        self._models: dict[str, list[ModelFile]] = {arch: [] for arch in ARCH_FOLDERS}
        self.mdx_name_mapper: dict[str, str] = {}
        self.demucs_name_mapper: dict[str, str] = {}
        self.mdx_display_map: dict[str, str] = {}
        self.vr_display_map: dict[str, str] = {}
        self.apollo_display_map: dict[str, str] = {}
        self.user_aliases: dict[str, dict[str, str]] = {}     # arch -> model_name -> the user's own alias
        # former aliases (user data): "<arch>|<model_name>" -> [old display names], so a saved reference
        # to a name a model no longer shows still finds the model
        self._history: dict[str, list[str]] = {}
        self._load_history()
        self.reload_name_mappers()
        self.refresh()

    # --- name mappers and aliases -----------------------------------------------
    def reload_name_mappers(self) -> None:
        # The models folder copy keeps priority (UVR5 refreshed it from GitHub and Demucs
        # matching is first match wins), bundled entries fill in anything it lacks.
        self.mdx_name_mapper = _merge_mapper(_load_json(self.paths.mdx_name_mapper_json, {}),
                                             _load_json(self.paths.bundled_mdx_name_mapper_json, {}))
        self.demucs_name_mapper = _merge_mapper(_load_json(self.paths.demucs_name_mapper_json, {}),
                                                _load_json(self.paths.bundled_demucs_name_mapper_json, {}))
        self.mdx_display_map = self._load_alias_data(self.paths.mdx_alias_dir, c.REG_SAVE_INPUT,
                                                     ref_mapper=self.mdx_name_mapper, strip_ext=True)
        self.vr_display_map = self._load_alias_data(self.paths.vr_alias_dir, c.REG_SAVE_INPUT, strip_ext=True)
        self.apollo_display_map = self._load_alias_data(self.paths.apollo_alias_dir, c.REG_APOLLO_SAVE_INPUT,
                                                        strip_ext=False)
        self.medleyvox_display_map = self._load_alias_data(self.paths.medleyvox_alias_dir, c.REG_SAVE_INPUT, strip_ext=True)
        self.universr_display_map = self._load_alias_data(self.paths.universr_alias_dir, c.REG_SAVE_INPUT, strip_ext=True)
        self.audiosr_display_map = self._load_alias_data(self.paths.audiosr_alias_dir, c.REG_SAVE_INPUT, strip_ext=True)
        self.denoiser_display_map = self._load_alias_data(self.paths.historical_denoiser_alias_dir, c.REG_SAVE_INPUT, strip_ext=True)
        self.midi_display_map = self._load_alias_data(self.paths.midi_alias_dir, c.REG_SAVE_INPUT, strip_ext=True)
        self.user_aliases = {
            c.MDX_ARCH_TYPE: self._load_alias_data(self.paths.mdx_alias_dir, c.REG_SAVE_INPUT, strip_ext=True),
            c.VR_ARCH_TYPE: self._load_alias_data(self.paths.vr_alias_dir, c.REG_SAVE_INPUT, strip_ext=True),
            c.APOLLO_TYPE: self._load_alias_data(self.paths.apollo_alias_dir, c.REG_APOLLO_SAVE_INPUT, strip_ext=False),
            c.MEDLEYVOX_TYPE: self._load_alias_data(self.paths.medleyvox_alias_dir, c.REG_SAVE_INPUT, strip_ext=True),
            c.UNIVERSR_TYPE: self._load_alias_data(self.paths.universr_alias_dir, c.REG_SAVE_INPUT, strip_ext=True),
            c.AUDIOSR_TYPE: self._load_alias_data(self.paths.audiosr_alias_dir, c.REG_SAVE_INPUT, strip_ext=True),
            c.HISTORICAL_DENOISER_TYPE: self._load_alias_data(self.paths.historical_denoiser_alias_dir, c.REG_SAVE_INPUT,
                                                              strip_ext=True),
            c.MIDI_TYPE: self._load_alias_data(self.paths.midi_alias_dir, c.REG_SAVE_INPUT, strip_ext=True),
        }

    # --- the user's aliases ------------------------------------------------------------------
    def user_alias(self, arch: str, model_name: str) -> str:
        """The alias the user gave a model ("" when it shows its own or the bundled mapper's name)."""
        return self.user_aliases.get(arch, {}).get(model_name, "")

    def is_user_alias(self, arch: str, model_name: str) -> bool:
        return bool(self.user_alias(arch, model_name))

    def alias_file(self, arch: str, model_name: str) -> Path:
        """Where the model's .uvralias file lives (UVR5 naming: <file name><.onnx unless ckpt><.uvralias>)."""
        if arch == c.MDX_ARCH_TYPE:
            folder = self.paths.mdx_alias_dir
            file_name = f"{model_name}{c.ALIAS_EXT}" if model_name.endswith(c.CKPT) else f"{model_name}{c.ONNX}{c.ALIAS_EXT}"
        elif arch == c.VR_ARCH_TYPE:
            folder = self.paths.vr_alias_dir
            file_name = f"{model_name}{c.PTH}{c.ALIAS_EXT}"
        elif arch == c.APOLLO_TYPE:
            folder = self.paths.apollo_alias_dir
            file_name = f"{model_name}{c.ALIAS_EXT}"
        elif arch == c.MEDLEYVOX_TYPE:
            folder = self.paths.medleyvox_alias_dir
            file_name = f"{model_name}{c.PTH}{c.ALIAS_EXT}"
        elif arch == c.UNIVERSR_TYPE:
            folder = self.paths.universr_alias_dir
            file_name = f"{model_name}{c.ALIAS_EXT}"
        elif arch == c.AUDIOSR_TYPE:
            folder = self.paths.audiosr_alias_dir
            file_name = f"{model_name}{c.ALIAS_EXT}"
        elif arch == c.HISTORICAL_DENOISER_TYPE:
            folder = self.paths.historical_denoiser_alias_dir
            file_name = f"{model_name}{c.ALIAS_EXT}"
        elif arch == c.MIDI_TYPE:
            folder = self.paths.midi_alias_dir
            file_name = f"{model_name}{c.ALIAS_EXT}"
        else:
            raise ValueError("Demucs models cannot be aliased")
        return folder / file_name

    def remove_alias(self, arch: str, model_name: str) -> bool:
        """Delete the model's .uvralias file (the model shows its own name again). The former alias
        is remembered so a saved reference to it still resolves."""
        path = self.alias_file(arch, model_name)
        former = self.user_alias(arch, model_name)
        if not path.is_file():
            return False
        path.unlink()
        if former:
            self._remember(arch, model_name, former)
        self.reload_name_mappers()
        self.refresh()
        return True

    # --- former aliases -----------------------------------------------------------------------
    @property
    def history_file(self) -> Path:
        return self.paths.user_data_dir / "model_alias_history.json"

    def _load_history(self) -> None:
        data = _load_json(self.history_file, {})
        if isinstance(data, dict):
            self._history = {str(k): [str(x) for x in v] for k, v in data.items() if isinstance(v, list)}

    def _remember(self, arch: str, model_name: str, former: str) -> None:
        key = f"{arch}|{model_name}"
        names = self._history.setdefault(key, [])
        if former not in names:
            names.append(former)
        try:
            self.history_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.history_file, "w", encoding="utf-8") as f:
                json.dump(self._history, f, indent=2)
        except OSError as e:
            log.warning("could not write the alias history: %s", e)

    def former_aliases(self, arch: str, model_name: str) -> list[str]:
        return list(self._history.get(f"{arch}|{model_name}", []))

    @staticmethod
    def _load_alias_data(alias_dir: Path, pattern: str, ref_mapper: dict | None = None,
                         strip_ext: bool = True) -> dict[str, str]:
        """UVR5 load_user_alias_data: user aliases overlay the bundled mapper,
        duplicate display names are dropped (first wins). A mapper name that equals one of the
        user's aliases gives way to the alias: refreshed tables that name another model the way
        the user named theirs never take the name from them, so a saved reference to the alias
        keeps pointing at the user's model."""
        alias_dict: dict[str, str] = {}
        if alias_dir.is_dir():
            for name in sorted(os.listdir(alias_dir)):
                if not name.endswith(c.ALIAS_EXT):
                    continue
                model = name[: -len(c.ALIAS_EXT)]
                if strip_ext:
                    model = model.replace(c.ONNX, "").replace(c.PTH, "")
                try:
                    with open(alias_dir / name, "r", encoding="utf-8") as f:
                        alias = f.read().strip()
                except OSError:
                    continue
                if re.fullmatch(pattern, alias):
                    alias_dict[model] = alias
        aliases = set(alias_dict.values())
        final = {**{k: v for k, v in (ref_mapper or {}).items() if k not in alias_dict and v not in aliases}, **alias_dict}
        seen: set[str] = set()
        out: dict[str, str] = {}
        for key, value in final.items():
            if value not in seen:
                out[key] = value
                seen.add(value)
        return out

    def set_alias(self, arch: str, model_name: str, alias: str) -> None:
        """Write a .uvralias file (UVR5 naming: <file name><.onnx unless ckpt><.uvralias>)."""
        if arch == c.MDX_ARCH_TYPE:
            folder = self.paths.mdx_alias_dir
            file_name = f"{model_name}{c.ALIAS_EXT}" if model_name.endswith(c.CKPT) else f"{model_name}{c.ONNX}{c.ALIAS_EXT}"
        elif arch == c.VR_ARCH_TYPE:
            folder = self.paths.vr_alias_dir
            file_name = f"{model_name}{c.PTH}{c.ALIAS_EXT}"
        elif arch == c.APOLLO_TYPE:
            folder = self.paths.apollo_alias_dir
            file_name = f"{model_name}{c.ALIAS_EXT}"
        elif arch == c.MEDLEYVOX_TYPE:
            folder = self.paths.medleyvox_alias_dir
            file_name = f"{model_name}{c.PTH}{c.ALIAS_EXT}"
        elif arch == c.UNIVERSR_TYPE:
            folder = self.paths.universr_alias_dir
            file_name = f"{model_name}{c.ALIAS_EXT}"
        elif arch == c.AUDIOSR_TYPE:
            folder = self.paths.audiosr_alias_dir
            file_name = f"{model_name}{c.ALIAS_EXT}"
        elif arch == c.HISTORICAL_DENOISER_TYPE:
            folder = self.paths.historical_denoiser_alias_dir
            file_name = f"{model_name}{c.ALIAS_EXT}"
        elif arch == c.MIDI_TYPE:
            folder = self.paths.midi_alias_dir
            file_name = f"{model_name}{c.ALIAS_EXT}"
        else:
            raise ValueError("Demucs models cannot be aliased")
        former = self.user_alias(arch, model_name)
        if not former:
            current = self.find(arch, model_name)
            former = current.display_name if current is not None and current.display_name != model_name else ""
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / file_name, "w", encoding="utf-8") as f:
            f.write(alias)
        if former and former != alias:
            self._remember(arch, model_name, former)
        self.reload_name_mappers()
        self.refresh()

    # --- discovery ------------------------------------------------------------------
    @staticmethod
    def _files(directory: Path, exts: tuple[str, ...]) -> list[str]:
        if not directory.is_dir():
            return []
        return [x for x in os.listdir(directory) if x.endswith(exts) and (directory / x).is_file()]

    def refresh(self) -> bool:
        """Rescan the model folders. Returns True when the model set changed."""
        p = self.paths
        found: dict[str, list[ModelFile]] = {arch: [] for arch in ARCH_FOLDERS}

        for name in self._files(p.vr_models_dir, (c.PTH,)):
            model_name = os.path.splitext(name)[0]
            display = self.vr_display_map.get(model_name, model_name)
            found[c.VR_ARCH_TYPE].append(ModelFile(c.VR_ARCH_TYPE, p.vr_models_dir / name, model_name, display))

        for name in self._files(p.mdx_models_dir, (c.ONNX, c.CKPT)):
            model_name = name if name.endswith(c.CKPT) else os.path.splitext(name)[0]
            display = self.mdx_display_map.get(model_name, model_name)
            found[c.MDX_ARCH_TYPE].append(ModelFile(c.MDX_ARCH_TYPE, p.mdx_models_dir / name, model_name, display))

        for name in self._files(p.demucs_models_dir, (c.CKPT, ".gz", c.TH_EXT)):
            model_name = os.path.splitext(name)[0]
            found[c.DEMUCS_ARCH_TYPE].append(ModelFile(c.DEMUCS_ARCH_TYPE, p.demucs_models_dir / name, model_name,
                                                       self._demucs_display(model_name)))
        for name in self._files(p.demucs_newer_repo_dir, (c.YAML,)):
            model_name = os.path.splitext(name)[0]
            found[c.DEMUCS_ARCH_TYPE].append(ModelFile(c.DEMUCS_ARCH_TYPE, p.demucs_newer_repo_dir / name, model_name,
                                                       self._demucs_display(model_name)))

        for name in self._files(p.apollo_models_dir, (c.BIN_EXT, c.CKPT)):
            display = self.apollo_display_map.get(name, name)
            found[c.APOLLO_TYPE].append(ModelFile(c.APOLLO_TYPE, p.apollo_models_dir / name, name, display))

        for name in self._files(p.medleyvox_models_dir, (c.PTH,)):
            model_name = os.path.splitext(name)[0]
            display = self.medleyvox_display_map.get(model_name, model_name)
            found[c.MEDLEYVOX_TYPE].append(ModelFile(c.MEDLEYVOX_TYPE, p.medleyvox_models_dir / name, model_name, display))

        # UniverSR: a training checkpoint (.pth) or a clean state dict (.bin), listed by its stem
        for name in self._files(p.universr_models_dir, (c.PTH, c.BIN_EXT)):
            model_name = os.path.splitext(name)[0]
            display = self.universr_display_map.get(model_name, model_name)
            found[c.UNIVERSR_TYPE].append(ModelFile(c.UNIVERSR_TYPE, p.universr_models_dir / name, model_name, display))

        # AudioSR: the published pytorch_model.bin (or a .ckpt copy of it), listed by its stem
        for name in self._files(p.audiosr_models_dir, (c.BIN_EXT, c.CKPT)):
            model_name = os.path.splitext(name)[0]
            display = self.audiosr_display_map.get(model_name, model_name)
            found[c.AUDIOSR_TYPE].append(ModelFile(c.AUDIOSR_TYPE, p.audiosr_models_dir / name, model_name, display))

        # the historical denoiser: the author's release asset has no extension, UVR keeps it as .pt (or .pth)
        for name in self._files(p.historical_denoiser_models_dir, (c.PT_EXT, c.PTH)):
            model_name = os.path.splitext(name)[0]
            display = self.denoiser_display_map.get(model_name, model_name)
            found[c.HISTORICAL_DENOISER_TYPE].append(
                ModelFile(c.HISTORICAL_DENOISER_TYPE, p.historical_denoiser_models_dir / name, model_name, display))

        # the transcription models: a MuScriptor .safetensors file, listed by its stem
        for name in self._files(p.midi_models_dir, MIDI_EXTS):
            model_name = os.path.splitext(name)[0]
            display = self.midi_display_map.get(model_name, model_name)
            found[c.MIDI_TYPE].append(ModelFile(c.MIDI_TYPE, p.midi_models_dir / name, model_name, display))

        for arch in found:
            found[arch] = natsort.natsorted(found[arch], key=lambda m: m.display_name)

        with self._lock:
            changed = found != self._models
            self._models = found
        return changed

    def _demucs_display(self, model_name: str) -> str:
        # UVR5 matches Demucs names by substring, first mapper entry wins.
        for file_name, display in self.demucs_name_mapper.items():
            if model_name in file_name:
                return display
        return model_name

    # --- queries ------------------------------------------------------------------
    def models(self, arch: str) -> list[ModelFile]:
        with self._lock:
            return list(self._models.get(arch, []))

    def display_names(self, arch: str) -> list[str]:
        return [m.display_name for m in self.models(arch)]

    def ensemble_tags(self, archs: Iterable[str] = (c.VR_ARCH_TYPE, c.MDX_ARCH_TYPE, c.DEMUCS_ARCH_TYPE)) -> list[str]:
        tags: list[str] = []
        for arch in archs:
            tags.extend(m.ensemble_tag for m in self.models(arch))
        return tags

    def find(self, arch: str, name: str) -> ModelFile | None:
        """Look a model up by display name, then by model_name, then by basename, then by a name
        it used to show (a former alias): a saved reference survives an alias change."""
        for m in self.models(arch):
            if m.display_name == name:
                return m
        for m in self.models(arch):
            if m.model_name == name or m.basename == name:
                return m
        if self._history:
            for m in self.models(arch):
                if name in self._history.get(f"{arch}|{m.model_name}", ()):
                    return m
        return None

    @staticmethod
    def split_ensemble_tag(tag: str) -> tuple[str, str]:
        arch, _, name = tag.partition(c.ENSEMBLE_PARTITION)
        return arch, name

    def find_by_tag(self, tag: str) -> ModelFile | None:
        arch, name = self.split_ensemble_tag(tag)
        return self.find(arch, name)

    # --- path resolution (UVR5 ModelData.get_*_model_path, works for missing files too) ---
    def resolve_path(self, arch: str, name: str) -> Path:
        p = self.paths
        if arch == c.DEMUCS_ARCH_TYPE:
            # a listed Demucs model is where the scan found it (a single file v3/v4 package lives in
            # Demucs_Models, not in the repo folder its version tag would suggest)
            found = self.find(arch, name)
            if found is not None:
                return found.path
        if arch == c.VR_ARCH_TYPE:
            for file_name, display in self.vr_display_map.items():
                if name == display:
                    return p.vr_models_dir / f"{file_name}{c.PTH}"
            return p.vr_models_dir / f"{name}{c.PTH}"
        if arch == c.MDX_ARCH_TYPE:
            ext = "" if name.endswith(c.CKPT) else c.ONNX
            for file_name, display in self.mdx_display_map.items():
                if name == display:
                    if file_name.endswith(c.CKPT):
                        ext = ""
                    return p.mdx_models_dir / f"{file_name}{ext}"
            return p.mdx_models_dir / f"{name}{ext}"
        if arch == c.APOLLO_TYPE:
            for file_name, display in self.apollo_display_map.items():
                if name == display:
                    return p.apollo_models_dir / file_name
            return p.apollo_models_dir / name
        if arch == c.MEDLEYVOX_TYPE:
            for file_name, display in self.medleyvox_display_map.items():
                if name == display:
                    return p.medleyvox_models_dir / f"{file_name}{c.PTH}"
            return p.medleyvox_models_dir / f"{name}{c.PTH}"
        if arch == c.UNIVERSR_TYPE:
            stem = next((file_name for file_name, display in self.universr_display_map.items() if name == display), name)
            for ext in (c.PTH, c.BIN_EXT):
                if (p.universr_models_dir / f"{stem}{ext}").is_file():
                    return p.universr_models_dir / f"{stem}{ext}"
            return p.universr_models_dir / f"{stem}{c.PTH}"
        if arch == c.AUDIOSR_TYPE:
            stem = next((file_name for file_name, display in self.audiosr_display_map.items() if name == display), name)
            for ext in (c.BIN_EXT, c.CKPT):
                if (p.audiosr_models_dir / f"{stem}{ext}").is_file():
                    return p.audiosr_models_dir / f"{stem}{ext}"
            return p.audiosr_models_dir / f"{stem}{c.BIN_EXT}"
        if arch == c.HISTORICAL_DENOISER_TYPE:
            stem = next((file_name for file_name, display in self.denoiser_display_map.items() if name == display), name)
            for ext in (c.PT_EXT, c.PTH):
                if (p.historical_denoiser_models_dir / f"{stem}{ext}").is_file():
                    return p.historical_denoiser_models_dir / f"{stem}{ext}"
            return p.historical_denoiser_models_dir / f"{stem}{c.PT_EXT}"
        if arch == c.MIDI_TYPE:
            stem = next((file_name for file_name, display in self.midi_display_map.items() if name == display), name)
            return p.midi_models_dir / f"{stem}{MIDI_EXTS[0]}"
        if arch == c.DEMUCS_ARCH_TYPE:
            version = self.demucs_version_from_name(name)
            folder = p.demucs_newer_repo_dir if version in (c.DEMUCS_V3, c.DEMUCS_V4) else p.demucs_models_dir
            for file_name, display in self.demucs_name_mapper.items():
                if name == display:
                    return folder / file_name
            return p.demucs_newer_repo_dir / f"{name}{c.YAML}"
        raise ValueError(f"unknown architecture {arch}")

    @staticmethod
    def demucs_version_from_name(name: str) -> str:
        version = c.DEMUCS_V4
        for key, tag in c.DEMUCS_VERSION_MAPPER.items():
            if tag in name:
                version = key
        return version

    # --- identity --------------------------------------------------------------------
    def hash_of(self, path: str | os.PathLike) -> str | None:
        return self.hash_cache.get(Path(path))

    def cached_hash(self, path: str | os.PathLike) -> str | None:
        """The hash when the cache already has it (never computed on the spot)."""
        return self.hash_cache.peek(Path(path))

    def save_cache(self) -> None:
        self.hash_cache.save()
