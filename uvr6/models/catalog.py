"""The model catalog: what can be downloaded and where it goes.

UVR5 fetched download_checks.json from GitHub at startup and built the
Download Center lists from it (online_data_refresh, download_list_fill,
download_model_select). This module keeps that data format and the model
folder layout, and adds an offline path: the last fetched copy is cached
in the user data folder and a snapshot ships with the package, so the
catalog always opens.

Catalog shape (download_checks.json):

    current_version*         patch strings per platform
    vr_download_list         {"VR Arch Single Model v5: 1_HP-UVR": "1_HP-UVR.pth"}
    mdx_download_list        {"MDX-Net Model: ...": "file.onnx"}
    mdx23c_download_list     {"MDX23C Model: ...": {"file.ckpt": "config.yaml"}}
    other_network_list       {"Roformer Model: ...": {"file.ckpt": url, "config.yaml": url}}
    other_network_list_new   same shape as other_network_list
    demucs_download_list     {"Demucs v4: htdemucs": {"file.th": url, "htdemucs.yaml": url}}
    apollo_download_list     {"Apollo: ...": {"file.ckpt": url, "config.yaml": url}}  (optional)
    medleyvox_download_list  {"MedleyVox Model: ...": {"file.pth": url, "file.json": url}}  (UVR6)
    historical_denoiser_download_list  {"Historical Denoiser Model: ...": {"file.pt": url}}  (UVR6)
    universr_download_list   {"UniverSR Model: ...": {"file.bin": url, "file.yaml": url}}  (UVR6)
    audiosr_download_list    {"AudioSR Model: ...": {"file.bin": url}}  (UVR6)

Plain file names are fetched from NORMAL_REPO, config names without a URL
from MDX23_CONFIG_CHECKS. The MDX list is mdx_download_list updated with
mdx23c_download_list, other_network_list and other_network_list_new,
later keys winning. roformer_download_list and mdx23_download_list are
unused by UVR5 and ignored here too. Anything VIP is skipped: every model
is free in UVR6, there is no code and no entitlement.

UVR6 keeps its own additions in download_checks_uvr6.json
(the same shape), the verified community models. Whatever source the catalog comes from (online, cache, bundled),
that list is merged over it, so the models stay listed when the online
list is refreshed. A VR entry may name its URL ({"file.pth": url}) like
the other lists. Their hash entries ship in the model tables, so a
downloaded file is known at once. Files on Google Drive download through
the confirmation page (uvr6.models.download).
"""
from __future__ import annotations

import http.client
import json
import logging
import os
import re
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Protocol, runtime_checkable

from uvr6 import constants as c
from uvr6.models.download import USER_AGENT, file_has_content
from uvr6.paths import AppPaths
from uvr6.translate import tr

log = logging.getLogger(__name__)

MODEL_KIND = "model"
CONFIG_KIND = "config"
PACK_KIND = "pack"                      # a signed network pack the model needs, into the packs folder
PACK_SUFFIX = ".uvrpack"
CONFIG_EXTENSIONS = (".yaml", ".yml")

CATALOG_CACHE_FILE = "catalog_cache.json"
BUNDLED_CATALOG_FILE = "download_checks.json"
UVR6_CATALOG_FILE = "download_checks_uvr6.json"         # UVR6's own additions, merged over every source
MANUAL_DOWNLOAD_FILE = "model_manual_download.json"

VR_LIST_KEY = "vr_download_list"
MDX_LIST_KEYS = ("mdx_download_list", "mdx23c_download_list", "other_network_list", "other_network_list_new")
DEMUCS_LIST_KEY = "demucs_download_list"
APOLLO_LIST_KEY = "apollo_download_list"
MEDLEYVOX_LIST_KEY = "medleyvox_download_list"
HISTORICAL_DENOISER_LIST_KEY = "historical_denoiser_download_list"
UNIVERSR_LIST_KEY = "universr_download_list"
AUDIOSR_LIST_KEY = "audiosr_download_list"
IGNORED_LIST_KEYS = ("roformer_download_list", "mdx23_download_list")

# The four tables UVR5 download_model_settings refreshed, keyed by the
# MetadataTables.update_tables argument they feed.
MODEL_TABLE_LINKS = {
    "vr_table": c.VR_MODEL_DATA_LINK,
    "mdx_table": c.MDX_MODEL_DATA_LINK,
    "mdx_name_mapper": c.MDX_MODEL_NAME_DATA_LINK,
    "demucs_name_mapper": c.DEMUCS_MODEL_NAME_DATA_LINK,
}

# "vip" as a word: matches "MDX-Net Model VIP: x" and "mdx_download_vip_list",
# not "Viperx".
_VIP_RE = re.compile(r"(?<![a-z0-9])vip(?![a-z0-9])", re.IGNORECASE)

_DEMUCS_FAMILY_RE = re.compile(r"^demucs\s*(v\d+)", re.IGNORECASE)
_FAMILY_RULES: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"^vr\s*arch", re.IGNORECASE), "VR Arch"),
    (re.compile(r"^mdx-net", re.IGNORECASE), "MDX-Net"),
    (re.compile(r"^mdx23c?\b", re.IGNORECASE), "MDX23C"),
    (re.compile(r"roformer", re.IGNORECASE), "Roformer"),
    (re.compile(r"^scnet", re.IGNORECASE), "SCNet"),
    (re.compile(r"^bandit\s*(v2|2)\b", re.IGNORECASE), "Bandit v2"),
    (re.compile(r"^bandit", re.IGNORECASE), "Bandit"),
    (re.compile(r"^apollo", re.IGNORECASE), "Apollo"),
    (re.compile(r"^medleyvox", re.IGNORECASE), "MedleyVox"),
    (re.compile(r"^historical\s*denoiser", re.IGNORECASE), "Historical Denoiser"),
    (re.compile(r"^universr", re.IGNORECASE), "UniverSR"),
    (re.compile(r"^audiosr", re.IGNORECASE), "AudioSR"),
)
_FAMILY_NOISE_RE = re.compile(r"\b(single\s+)?models?(\s+v\d+)?\b|\bvip\b", re.IGNORECASE)


class CatalogError(Exception):
    """The catalog could not be fetched or read. str(error) is fit for the window."""


def is_vip(text: str) -> bool:
    return bool(_VIP_RE.search(text or ""))


def family_label(name: str, arch: str) -> str:
    """A short family label from the text before the first colon, best effort."""
    prefix, sep, _ = name.partition(":")
    prefix = prefix.strip() if sep else ""
    if not prefix:
        return arch
    demucs = _DEMUCS_FAMILY_RE.match(prefix)
    if demucs:
        return f"Demucs {demucs.group(1).lower()}"
    for pattern, label in _FAMILY_RULES:
        if pattern.search(prefix):
            return label
    cleaned = " ".join(_FAMILY_NOISE_RE.sub(" ", prefix).split())
    return cleaned or arch


# ---------------------------------------------------------------- data classes
@dataclass(frozen=True)
class CatalogFile:
    """One file of a catalog entry.

    kind is "model" for anything that lives in a model folder (checkpoints,
    Demucs .th weights and the Demucs .yaml bag definitions) and "config"
    for the yaml files that go into a configs folder (mdx_c_configs,
    Apollo model_configs). folder is the AppPaths property the file goes
    under, so dest_for() can re-root it for another AppPaths.
    """

    url: str
    dest: Path
    kind: str = MODEL_KIND
    folder: str = ""
    expected_size: int | None = None
    checksum: tuple[str, str] | None = None

    @property
    def name(self) -> str:
        return Path(self.dest).name

    def dest_for(self, paths: AppPaths | None) -> Path:
        if paths is None or not self.folder:
            return Path(self.dest)
        return Path(getattr(paths, self.folder)) / self.name

    def exists(self, paths: AppPaths | None = None) -> bool:
        # an empty file (a copy cut short, a sync program's stand in) is not the model: it must
        # not count as installed, or it could never be downloaded again
        return file_has_content(self.dest_for(paths))


MODEL_INFO_KEY = "model_info"          # publisher metadata by entry name
INFO_FIELDS = ("author", "source", "license", "license_url")
NO_LICENSE = ""                         # the publisher declared none: shown as such, never assumed


@dataclass
class CatalogEntry:
    """One selectable line of the Download Center."""

    arch: str
    name: str
    family: str
    files: list[CatalogFile]
    key: str = ""
    info: dict = field(default_factory=dict)     # author, source, license, license_url (any may be missing)
    meta: object = None                          # the model catalog's ModelMeta for this entry (uvr6.models.model_catalog)

    def __post_init__(self) -> None:
        if not self.key:
            self.key = f"{self.arch}|{self.name}"
        if self.meta is None:
            from uvr6.models.model_catalog import ModelMeta

            self.meta = ModelMeta()

    # --- what the model catalog adds (every text "" when the catalog has nothing: never a guess) ---
    @property
    def model_id(self) -> str:
        """The stable identity of the model in the model catalog, "" for an entry it does not know."""
        return self.meta.id

    @property
    def model_type(self) -> str:
        """What the model is for ("Vocals", "Instrumental", "Multi-Stem" ...), "" when not recorded."""
        return self.meta.model_type

    @property
    def network_name(self) -> str:
        """The network as the catalog names it, "" when it leaves that to the family rules."""
        return self.meta.network

    @property
    def repository(self) -> str:
        """Whose model this is, as a place: ``owner/repository``, "Original UVR", or "" when unknown.
        The catalog's own statement first, else read from the address of the model file. A file in
        UVR's own repository is "Original UVR" only when the model carries UVR in its name: other
        people's models live there too, and those read "" (shown as N/A) unless the catalog names
        where they come from."""
        if self.meta.repository:
            return self.meta.repository
        from uvr6.models.model_catalog import ORIGINAL_UVR, is_uvr_named, repository_of

        primary = self.primary_file
        url = primary.url if primary is not None else ""
        if url.startswith(c.NORMAL_REPO):
            names = (self.name, getattr(self, "display_name", ""), primary.name if primary is not None else "")
            return ORIGINAL_UVR if is_uvr_named(*names) else ""
        return repository_of(url)

    @property
    def repository_url(self) -> str:
        if self.meta.repository_url:
            return self.meta.repository_url
        from uvr6.models.model_catalog import ORIGINAL_UVR

        found = self.repository
        if not found or found == ORIGINAL_UVR:
            return "https://github.com/TRvlvr/model_repo" if found == ORIGINAL_UVR else ""
        primary = self.primary_file
        host = "https://huggingface.co/" if primary is not None and "huggingface.co" in primary.url else "https://github.com/"
        return host + found

    @property
    def license_declared(self) -> bool | None:
        """True: a licence is named. False: it is recorded that the publisher declared none. None:
        nothing is recorded. The Download Center shows "Not specified" for the last two and says
        which it is in View Details. Never read as permission."""
        if self.license_name:
            return True
        if self.meta.license_declared is False or "license" in self.info:
            return False
        return None

    @property
    def author(self) -> str:
        return self.meta.author or str(self.info.get("author") or "").strip()

    @property
    def source_url(self) -> str:
        return self.meta.source_url or str(self.info.get("source") or "").strip()

    @property
    def license_name(self) -> str:
        """The licence the publisher declared, "" when none (the Download Center says so)."""
        return self.meta.license_name or str(self.info.get("license") or "").strip()

    @property
    def license_url(self) -> str:
        return self.meta.license_url or str(self.info.get("license_url") or "").strip()

    @property
    def has_info(self) -> bool:
        return bool(self.author or self.source_url or self.license_name or self.license_url)

    @property
    def gated(self) -> bool:
        """True for a model whose publisher asks every user to sign in and accept terms first
        (the model catalog's ``gated``). It has no file to download: the user gets it from its page
        and brings it in with Install Model."""
        return bool(getattr(self.meta, "gated", False))

    @property
    def display_name(self) -> str:
        """The text after the first colon ("UVR-MDX-NET Inst HQ 1"), the whole name without one."""
        _, sep, rest = self.name.partition(":")
        return rest.strip() if sep and rest.strip() else self.name.strip()

    @property
    def model_files(self) -> list[CatalogFile]:
        return [f for f in self.files if f.kind == MODEL_KIND]

    @property
    def config_files(self) -> list[CatalogFile]:
        return [f for f in self.files if f.kind == CONFIG_KIND]

    @property
    def primary_file(self) -> CatalogFile | None:
        """The main model file: the first non yaml model file, else the first file."""
        for f in self.model_files:
            if not f.name.lower().endswith(CONFIG_EXTENSIONS):
                return f
        return self.files[0] if self.files else None

    @property
    def folders(self) -> list[Path]:
        """Every folder the files go to, in order, without duplicates."""
        seen: list[Path] = []
        for f in self.files:
            parent = Path(f.dest).parent
            if parent not in seen:
                seen.append(parent)
        return seen

    def is_installed(self, paths: AppPaths | None = None) -> bool:
        """True when every model file exists. Config files do not count. A model behind a sign-in
        is installed under the name Install Model gives it, or under any other name when a file
        of its exact size is in its folder (a browser that saved it as "model (1).safetensors")."""
        models = self.model_files
        if self.gated and models:
            return models[0].exists(paths) or _same_size_in_folder(models[0], paths)
        return bool(models) and all(f.exists(paths) for f in models)

    def missing_files(self, paths: AppPaths | None = None) -> list[CatalogFile]:
        """Every file (model and config) not present on disk."""
        return [f for f in self.files if not f.exists(paths)]


def _same_size_in_folder(model_file: CatalogFile, paths: AppPaths | None) -> bool:
    """Whether the folder of ``model_file`` holds a file of its extension and of exactly its
    expected size (one listing and a size per file of that kind, nothing is read)."""
    size = model_file.expected_size
    if not size:
        return False
    target = model_file.dest_for(paths)
    suffix = target.suffix.lower()
    try:
        with os.scandir(target.parent) as found:
            for item in found:
                if item.name.lower().endswith(suffix) and item.is_file() and item.stat().st_size == size:
                    return True
    except OSError:
        return False
    return False


@dataclass
class Catalog:
    entries: list[CatalogEntry] = field(default_factory=list)
    versions: dict[str, str] = field(default_factory=dict)
    fetched_at: float | None = None
    source: str = ""

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self):
        return iter(self.entries)

    @property
    def current_version(self) -> str:
        """The patch string for this platform, as UVR5 online_data_refresh picked it."""
        if c.IS_MACOS:
            key = "current_version_mac"
        elif c.IS_LINUX:
            key = "current_version_linux"
        else:
            key = "current_version"
        return self.versions.get(key) or self.versions.get("current_version", "")

    def archs(self) -> list[str]:
        out: list[str] = []
        for entry in self.entries:
            if entry.arch not in out:
                out.append(entry.arch)
        return out

    def families(self, arch: str | None = None) -> list[str]:
        out: list[str] = []
        for entry in self.entries_for(arch) if arch else self.entries:
            if entry.family not in out:
                out.append(entry.family)
        return out

    def entries_for(self, arch: str) -> list[CatalogEntry]:
        return [e for e in self.entries if e.arch == arch]

    def installed(self, arch: str | None = None, paths: AppPaths | None = None) -> list[CatalogEntry]:
        pool = self.entries_for(arch) if arch else self.entries
        return [e for e in pool if e.is_installed(paths)]

    def not_installed(self, arch: str | None = None, paths: AppPaths | None = None) -> list[CatalogEntry]:
        """What UVR5 listed in the Download Center: entries with a model file missing."""
        pool = self.entries_for(arch) if arch else self.entries
        return [e for e in pool if not e.is_installed(paths)]

    def find(self, key: str) -> CatalogEntry | None:
        for entry in self.entries:
            if entry.key == key:
                return entry
        return None

    def find_by_name(self, name: str, arch: str | None = None) -> CatalogEntry | None:
        for entry in self.entries:
            if entry.name == name and (arch is None or entry.arch == arch):
                return entry
        return None


# ---------------------------------------------------------------- parsing
# what Windows reads as a device whatever the extension ("CON.pth" opens the console)
_RESERVED_NAMES = frozenset({"con", "prn", "aux", "nul"} | {f"com{n}" for n in range(1, 10)} | {f"lpt{n}" for n in range(1, 10)})
_NAME_FORBIDDEN = re.compile(r'[:*?"<>|\x00-\x1f]')
# the files a download list may place: model weights and the configs that go with them
DOWNLOAD_EXTENSIONS = (".pth", ".ckpt", ".chpt", ".onnx", ".th", ".gz", ".bin", ".pt", ".safetensors", ".yaml", ".yml", ".json",
                       PACK_SUFFIX)


def _safe_name(value) -> str:
    """A bare file name, "" for anything that is not one: catalog data is remote, a file it names
    stays inside the model folders. A path is cut down to its last part. A name with a colon is
    refused (a drive prefix such as ``C:x.dll`` leaves the folder when it is joined to a path on
    another drive, and ``x.pth:y`` is an alternate data stream of ``x.pth``), and so are the
    characters Windows forbids in a name, its device names, and a name ending in a dot or a space
    (Windows drops those, so the file would land under another name)."""
    text = str(value).strip().replace("\\", "/")
    name = text.rsplit("/", 1)[-1].strip()
    if name in ("", ".", "..") or len(name) > 200 or _NAME_FORBIDDEN.search(name) or name.endswith("."):
        return ""
    if name.split(".", 1)[0].strip().lower() in _RESERVED_NAMES:
        return ""
    return name


# Hugging Face alone, for a transfer that must stay on it (a model card install and the
# unsigned packs of Developer Mode): the hosts and every subdomain on a dot boundary (large
# files are served from us.aws.cdn.hf.co, small ones from huggingface.co).
HUGGING_FACE_HOSTS = ("huggingface.co", "hf.co")


def is_hugging_face_host(host: str) -> bool:
    """Whether ``host`` is Hugging Face's (``HUGGING_FACE_HOSTS`` or a subdomain of one)."""
    from uvr6.models.download import host_matches

    return host_matches(host, HUGGING_FACE_HOSTS)


def download_hosts() -> tuple[str, ...]:
    """The hosts a download list may point at: the model catalog's own list
    (``model_catalog.DOWNLOAD_HOSTS``) and Google Drive, which UVR6's list uses."""
    from uvr6.models import model_catalog as MC
    from uvr6.models.download import GOOGLE_DRIVE_HOSTS

    return tuple(MC.DOWNLOAD_HOSTS) + tuple(GOOGLE_DRIVE_HOSTS)


def check_download_url(url) -> str:
    """"" when a download list may fetch from ``url``, else why not: the rules of
    ``model_catalog.check_url`` (a plain https address, no user name) and a host of ``download_hosts``."""
    from uvr6.models import model_catalog as MC

    if not isinstance(url, str) or not url:
        return "the address is missing"
    why = MC.check_url(url)
    if why:
        return why
    from uvr6.models.download import address_shape_problem

    shape = address_shape_problem(url)       # a backslash or an odd host (evil.com\.github.com)
    if shape:
        return shape
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    if not any(host == allowed or host.endswith("." + allowed) for allowed in download_hosts()):
        return f"downloads from {host} are not accepted"
    return ""


def check_download_name(name) -> str:
    """"" when ``name`` is a file a download list may place, else why not."""
    if not isinstance(name, str) or _safe_name(name) != name.strip() or not name.strip():
        return "the name is not a plain file name"
    if not name.strip().lower().endswith(DOWNLOAD_EXTENSIONS):
        return "the file is not a model or a config (by its extension)"
    return ""


_LIST_KEYS_SUFFIX = "_list"
# every list the parser reads, by name: the suffix alone does not find them all
# (``other_network_list_new`` does not end in it). The suffix is honoured too, so a list of a
# later version is checked before a parser for it exists.
DOWNLOAD_LIST_KEYS = frozenset((VR_LIST_KEY, *MDX_LIST_KEYS, DEMUCS_LIST_KEY, APOLLO_LIST_KEY, MEDLEYVOX_LIST_KEY,
                                HISTORICAL_DENOISER_LIST_KEY, UNIVERSR_LIST_KEY, AUDIOSR_LIST_KEY, *IGNORED_LIST_KEYS))


def _is_download_list(key) -> bool:
    return isinstance(key, str) and (key in DOWNLOAD_LIST_KEYS or key.endswith(_LIST_KEYS_SUFFIX))


def sanitize_download_checks(data: dict) -> tuple[dict, list[str]]:
    """The download lists of a document that came from the network (or from the copy of one kept
    in the user data folder), with every entry left out that names a file or an address UVR does
    not accept, and why each was left out.

    The lists are UVR5's format, which itself allows any scheme (http, ftp, file), any host, any
    file name and extension. An entry is kept when every address in it passes
    ``check_download_url`` and every file name passes ``check_download_name``. A plain file name
    (fetched from UVR's own repository) only has to be a name. Everything that is not a download
    list (the version strings, ``model_info``) is passed on unchanged. ``data`` is not modified."""
    problems: list[str] = []
    if not isinstance(data, dict):
        return {}, ["the document is not a JSON object"]
    clean: dict = {}
    for key, value in data.items():
        if not (_is_download_list(key) and isinstance(value, dict)):
            clean[key] = value
            continue
        kept: dict = {}
        for name, entry in value.items():
            why = _entry_problem(entry)
            if why:
                problems.append(f"{key}: {str(name)[:80]}: {why}")
            else:
                kept[name] = entry
        clean[key] = kept
    return clean, problems


def _entry_problem(entry) -> str:
    """Why one value of a download list is not accepted, "" when it is."""
    if isinstance(entry, str):
        return "" if not entry or check_download_name(entry) == "" else check_download_name(entry)
    if not isinstance(entry, dict):
        return ""                               # not a download at all: the parser skips it
    for file_name, target in entry.items():
        why = check_download_name(file_name)
        if why:
            return f"{str(file_name)[:60]}: {why}"
        target = str(target).strip()
        if _is_url(target) or ":" in target:
            why = check_download_url(target)
        else:
            why = check_download_name(target) if target else ""     # {checkpoint: its config's name}
        if why:
            return f"{str(file_name)[:60]}: {why}"
    return ""


def _is_url(value: str) -> bool:
    return "://" in value


def _has_markup(text) -> bool:
    """Whether a short text of a list holds what Qt could read as markup, or control characters."""
    text = str(text or "")
    return "<" in text or ">" in text or any(ord(ch) < 32 for ch in text)


# the short texts of a catalog model the Download Center shows in its table cells and their tooltips
_CELL_FIELDS = (("name",), ("network",), ("model_type",), ("author",), ("contributor",), ("tier",),
                ("maintainer", "repository"), ("license", "name"))


def _cells_have_markup(model: dict) -> bool:
    for keys in _CELL_FIELDS:
        value = model
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        if isinstance(value, str) and _has_markup(value):
            return True
    return any(isinstance(v, str) and _has_markup(v) for v in (model.get("categories") or []) if isinstance(model.get("categories"), list))


def _absolute(value: str, base: str) -> str:
    """value as is when it is a URL, else base + the quoted file name."""
    value = str(value).strip()
    if _is_url(value):
        return value
    return base + urllib.parse.quote(_safe_name(value))


def _is_config_name(name: str) -> bool:
    return name.lower().endswith(CONFIG_EXTENSIONS)


def _items(obj) -> list[tuple[str, object]]:
    """The items of a list dict. UVR5 shipped empty VIP lists as [], which have none."""
    if isinstance(obj, dict):
        return [(str(k), v) for k, v in obj.items()]
    return []


def _model_file(paths: AppPaths, folder: str, name: str, url: str) -> CatalogFile:
    return CatalogFile(url=url, dest=Path(getattr(paths, folder)) / name, kind=MODEL_KIND, folder=folder)


def _config_file(paths: AppPaths, folder: str, name: str, url: str) -> CatalogFile:
    return CatalogFile(url=url, dest=Path(getattr(paths, folder)) / name, kind=CONFIG_KIND, folder=folder)


def _vr_entry(name: str, value, paths: AppPaths) -> CatalogEntry | None:
    """A VR value is a file name from the repo, or {"file.pth": url}."""
    if isinstance(value, dict):
        files = []
        for file_name, url in value.items():
            file_name = _safe_name(file_name)
            if file_name and not _is_config_name(file_name):
                files.append(_model_file(paths, "vr_models_dir", file_name, _absolute(str(url), c.NORMAL_REPO)))
        if not files:
            return None
        return CatalogEntry(c.VR_ARCH_TYPE, name, family_label(name, c.VR_ARCH_TYPE), files)
    if not isinstance(value, str):
        return None
    file_name = _safe_name(value)
    if not file_name:
        return None
    files = [_model_file(paths, "vr_models_dir", file_name, _absolute(value, c.NORMAL_REPO))]
    return CatalogEntry(c.VR_ARCH_TYPE, name, family_label(name, c.VR_ARCH_TYPE), files)


def _is_json_name(name: str) -> bool:
    return name.lower().endswith(".json")


def _split_files(value, paths: AppPaths, model_folder: str, config_folder: str,
                 is_config=_is_config_name) -> list[CatalogFile]:
    """The MDX, Apollo value shapes: a file name, {ckpt: yaml} or {name: url, ...}. ``is_config``
    tells a config file name from a model's (a yaml, or MedleyVox's json)."""
    files: list[CatalogFile] = []
    if isinstance(value, str):
        file_name = _safe_name(value)
        if file_name:
            files.append(_model_file(paths, model_folder, file_name, _absolute(value, c.NORMAL_REPO)))
        return files
    if not isinstance(value, dict):
        return files
    items = [(str(k), str(v)) for k, v in value.items()]
    if len(items) == 1 and not _is_url(items[0][1]):
        # {ckpt_name: yaml_name}: the checkpoint from the repo, the config from the config folder
        ckpt_name, config_name = _safe_name(items[0][0]), _safe_name(items[0][1])
        if ckpt_name:
            files.append(_model_file(paths, model_folder, ckpt_name, _absolute(ckpt_name, c.NORMAL_REPO)))
        if config_name:
            files.append(_config_file(paths, config_folder, config_name, _absolute(config_name, c.MDX23_CONFIG_CHECKS)))
        return files
    for file_name, url in items:
        file_name = _safe_name(file_name)
        if not file_name:
            continue
        if file_name.lower().endswith(PACK_SUFFIX):
            # the network pack the model needs: it is fetched with the model, checked before anything
            # of the entry is put in place (uvr6.models.download), and goes to the packs folder
            files.append(CatalogFile(url=_absolute(url, c.NORMAL_REPO), dest=Path(paths.packs_dir) / file_name,
                                     kind=PACK_KIND, folder="packs_dir"))
            continue
        if is_config(file_name):
            files.append(_config_file(paths, config_folder, file_name, _absolute(url, c.MDX23_CONFIG_CHECKS)))
        else:
            files.append(_model_file(paths, model_folder, file_name, _absolute(url, c.NORMAL_REPO)))
    return files


def _mdx_entry(name: str, value, paths: AppPaths) -> CatalogEntry | None:
    files = _split_files(value, paths, "mdx_models_dir", "mdx_c_config_dir")
    if not any(f.kind == MODEL_KIND for f in files):
        return None
    return CatalogEntry(c.MDX_ARCH_TYPE, name, family_label(name, c.MDX_ARCH_TYPE), files)


def _demucs_entry(name: str, value, paths: AppPaths) -> CatalogEntry | None:
    if not isinstance(value, dict):
        return None
    newer = any(tag in name for tag in c.DEMUCS_NEWER_ARCH_TYPES)
    folder = "demucs_newer_repo_dir" if newer else "demucs_models_dir"
    files: list[CatalogFile] = []
    for file_name, url in value.items():
        file_name = _safe_name(file_name)
        if file_name:
            files.append(_model_file(paths, folder, file_name, _absolute(str(url), c.NORMAL_REPO)))
    if not files:
        return None
    return CatalogEntry(c.DEMUCS_ARCH_TYPE, name, family_label(name, c.DEMUCS_ARCH_TYPE), files)


def _apollo_entry(name: str, value, paths: AppPaths) -> CatalogEntry | None:
    files = _split_files(value, paths, "apollo_models_dir", "apollo_config_dir")
    if not any(f.kind == MODEL_KIND for f in files):
        return None
    return CatalogEntry(c.APOLLO_TYPE, name, family_label(name, c.APOLLO_TYPE), files)


def _medleyvox_entry(name: str, value, paths: AppPaths) -> CatalogEntry | None:
    """A MedleyVox model: the .pth into the MedleyVox folder, its json config into model_configs."""
    files = _split_files(value, paths, "medleyvox_models_dir", "medleyvox_config_dir", is_config=_is_json_name)
    if not any(f.kind == MODEL_KIND for f in files):
        return None
    return CatalogEntry(c.MEDLEYVOX_TYPE, name, family_label(name, c.MEDLEYVOX_TYPE), files)


def _historical_denoiser_entry(name: str, value, paths: AppPaths) -> CatalogEntry | None:
    """A historical denoiser checkpoint: the one file into its own folder (no config)."""
    files = _split_files(value, paths, "historical_denoiser_models_dir", "historical_denoiser_models_dir",
                         is_config=lambda _name: False)
    if not any(f.kind == MODEL_KIND for f in files):
        return None
    return CatalogEntry(c.HISTORICAL_DENOISER_TYPE, name, family_label(name, c.HISTORICAL_DENOISER_TYPE), files)


def _audiosr_entry(name: str, value, paths: AppPaths) -> CatalogEntry | None:
    """An AudioSR checkpoint: one .bin into the AudioSR folder, no config file."""
    files = _split_files(value, paths, "audiosr_models_dir", "audiosr_models_dir")
    if not any(f.kind == MODEL_KIND for f in files):
        return None
    return CatalogEntry(c.AUDIOSR_TYPE, name, family_label(name, c.AUDIOSR_TYPE), files)


def _universr_entry(name: str, value, paths: AppPaths) -> CatalogEntry | None:
    """A UniverSR model: the weights into the UniverSR folder, the repository's yaml into model_configs."""
    files = _split_files(value, paths, "universr_models_dir", "universr_config_dir")
    if not any(f.kind == MODEL_KIND for f in files):
        return None
    return CatalogEntry(c.UNIVERSR_TYPE, name, family_label(name, c.UNIVERSR_TYPE), files)


def parse_download_checks(data: dict, paths: AppPaths) -> Catalog:
    """Build a Catalog from download_checks.json data. Pure: no I/O."""
    if not isinstance(data, dict):
        raise CatalogError("The model catalog is not a JSON object")
    versions = {k: str(v) for k, v in data.items() if k.startswith("current_version") and isinstance(v, str)}
    entries: dict[str, CatalogEntry] = {}

    def add(entry: CatalogEntry | None) -> None:
        if entry is None:
            return
        if _has_markup(entry.name):
            # a model's name is shown all over the window, and Qt reads text that looks like
            # markup as rich text in labels and tooltips. No model is named with angle brackets.
            log.warning("model list: an entry whose name holds markup characters was left out")
            return
        entries[entry.key] = entry

    for name, value in _items(data.get(VR_LIST_KEY)):
        if not is_vip(name):
            add(_vr_entry(name, value, paths))

    mdx_list: dict[str, object] = {}
    for key in MDX_LIST_KEYS:
        if is_vip(key):
            continue
        for name, value in _items(data.get(key)):
            mdx_list[name] = value
    for name, value in mdx_list.items():
        if not is_vip(name):
            add(_mdx_entry(name, value, paths))

    for name, value in _items(data.get(DEMUCS_LIST_KEY)):
        if not is_vip(name):
            add(_demucs_entry(name, value, paths))

    for name, value in _items(data.get(APOLLO_LIST_KEY)):
        if not is_vip(name):
            add(_apollo_entry(name, value, paths))

    for name, value in _items(data.get(MEDLEYVOX_LIST_KEY)):
        if not is_vip(name):
            add(_medleyvox_entry(name, value, paths))

    for name, value in _items(data.get(AUDIOSR_LIST_KEY)):
        if not is_vip(name):
            add(_audiosr_entry(name, value, paths))

    for name, value in _items(data.get(HISTORICAL_DENOISER_LIST_KEY)):
        if not is_vip(name):
            add(_historical_denoiser_entry(name, value, paths))

    for name, value in _items(data.get(UNIVERSR_LIST_KEY)):
        if not is_vip(name):
            add(_universr_entry(name, value, paths))

    # publisher metadata, by the entry's name: only the known fields, every value a string
    infos = data.get(MODEL_INFO_KEY)
    if isinstance(infos, dict):
        for entry in entries.values():
            raw = infos.get(entry.name)
            if isinstance(raw, dict):
                entry.info = {k: str(raw[k]).strip() for k in INFO_FIELDS if raw.get(k) is not None}

    return Catalog(entries=list(entries.values()), versions=versions)


# ---------------------------------------------------------------- sources
@runtime_checkable
class CatalogSource(Protocol):
    name: str

    def fetch(self) -> dict: ...


FETCH_JSON_LIMIT = 8 * 1024 * 1024


def _no_duplicates(pairs):
    found = {}
    for key, value in pairs:
        if key in found:
            raise ValueError(f"the key {key!r} appears twice")
        found[key] = value
    return found


def _no_special_numbers(name):
    raise ValueError(f"{name} is not a number JSON allows")


def strict_json(text: str):
    """JSON as the standard writes it: a key twice (Python's json keeps the later one) and NaN or Infinity
    (Python's json takes both) are refused."""
    return json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_special_numbers)


def fetch_json(url: str, timeout: float = 15.0, headers: dict[str, str] | None = None) -> dict:
    """GET a JSON object. Raises CatalogError with a short message on failure."""
    request_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        request_headers.update(headers)
    request = urllib.request.Request(url, headers=request_headers)
    host = urllib.parse.urlsplit(url).hostname or url
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            # a list is a few hundred kilobytes: anything past the ceiling is refused, not read on
            # without end
            raw = response.read(FETCH_JSON_LIMIT + 1)
            if len(raw) > FETCH_JSON_LIMIT:
                raise CatalogError(f"{host} returned more data than a model list holds")
    except urllib.error.HTTPError as e:
        raise CatalogError(f"{host} answered with HTTP {e.code} for {url.rsplit('/', 1)[-1]}") from e
    except urllib.error.URLError as e:
        raise CatalogError(f"Could not reach {host}: {e.reason}") from e
    except (OSError, ValueError, http.client.HTTPException) as e:
        raise CatalogError(f"Could not reach {host}: {e}") from e
    try:
        data = strict_json(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise CatalogError(f"{host} returned data that is not JSON: {e}") from e
    if not isinstance(data, dict):
        raise CatalogError(f"{host} returned JSON that is not an object")
    return data


class HttpCatalogSource:
    """download_checks.json from GitHub, like UVR5 online_data_refresh."""

    name = "online"
    is_remote = True

    def __init__(self, url: str = c.DOWNLOAD_CHECKS, timeout: float = 15.0,
                 headers: dict[str, str] | None = None) -> None:
        self.url = url
        self.timeout = timeout
        self.headers = headers

    def fetch(self) -> dict:
        return fetch_json(self.url, self.timeout, self.headers)

    def fetch_model_catalog(self, url: str) -> dict:
        """The published model catalog (uvr6.models.model_catalog), with this source's settings."""
        return fetch_json(url, self.timeout, self.headers)


class BundledCatalogSource:
    """The snapshot shipped in uvr6/data."""

    name = "bundled"
    is_remote = False

    def __init__(self, path: str | os.PathLike) -> None:
        self.path = Path(path)

    def fetch(self) -> dict:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
            raise CatalogError(f"Could not read the bundled catalog {self.path.name}: {e}") from e
        if not isinstance(data, dict):
            raise CatalogError(f"The bundled catalog {self.path.name} is not a JSON object")
        return data


class CachedCatalogSource:
    """The last catalog fetched online, kept in the user data folder.

    File shape: {"fetched_at": <epoch seconds>, "data": <download_checks.json>}.
    """

    name = "cache"
    is_remote = False

    def __init__(self, path: str | os.PathLike) -> None:
        self.path = Path(path)

    def _read(self) -> dict:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except (OSError, ValueError) as e:
            raise CatalogError(f"No cached catalog: {e}") from e
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict):
            raise CatalogError("The cached catalog is unreadable")
        return payload

    @property
    def fetched_at(self) -> float | None:
        try:
            value = self._read().get("fetched_at")
        except CatalogError:
            return None
        return float(value) if isinstance(value, (int, float)) else None

    def age_seconds(self, now: float | None = None) -> float | None:
        fetched_at = self.fetched_at
        if fetched_at is None:
            return None
        return max(0.0, (time.time() if now is None else now) - fetched_at)

    def is_fresh(self, max_age_seconds: float, now: float | None = None) -> bool:
        age = self.age_seconds(now)
        return age is not None and age <= max_age_seconds

    def fetch(self) -> dict:
        return self._read()["data"]

    def store(self, data: dict, fetched_at: float | None = None) -> None:
        """Write atomically so a crash never leaves a half written cache."""
        payload = {"fetched_at": time.time() if fetched_at is None else fetched_at, "data": data}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=self.path.name, suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            os.replace(temp_name, self.path)
        except BaseException:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise

    def clear(self) -> None:
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass


def catalog_cache_file(paths: AppPaths) -> Path:
    return paths.user_data_dir / CATALOG_CACHE_FILE


def bundled_catalog_file(paths: AppPaths) -> Path:
    return paths.bundled_data_dir / BUNDLED_CATALOG_FILE


def uvr6_catalog_file(paths: AppPaths) -> Path:
    return paths.bundled_data_dir / UVR6_CATALOG_FILE


def uvr6_catalog_data(paths: AppPaths) -> dict:
    """UVR6's own additions to the catalog ({} when the file is missing or unreadable)."""
    path = uvr6_catalog_file(paths)
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        log.warning("could not read %s: %s", path.name, e)
        return {}
    return data if isinstance(data, dict) else {}


MOVED_DOWNLOADS_FILE = "download_moves.json"   # {old address: new address} for files their author moved


def moved_downloads(paths: AppPaths) -> dict:
    """The download addresses UVR6 knows have moved ({} when the file is missing or unreadable). A
    UVR5 list entry keeps working after its author moves the file, whatever source the list came
    from."""
    try:
        with open(paths.bundled_data_dir / MOVED_DOWNLOADS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(old): str(new) for old, new in data.items() if str(new).startswith("https://")}


def apply_moved_downloads(catalog: Catalog, moves: dict) -> Catalog:
    from dataclasses import replace

    if moves:
        for entry in catalog.entries:
            entry.files = [replace(f, url=moves[f.url]) if f.url in moves else f for f in entry.files]
    return catalog


def merge_catalog_data(base: dict, extra: dict) -> dict:
    """``base`` with the lists of ``extra`` merged in: entries of a list dict are added (an entry
    of the same name is replaced), any other key of ``extra`` is left out. Neither input changes."""
    merged = dict(base)
    for key, value in extra.items():
        if not isinstance(value, dict):
            continue
        current = merged.get(key)
        combined = dict(current) if isinstance(current, dict) else {}
        combined.update(value)
        merged[key] = combined
    return merged


def apply_model_catalog(catalog: Catalog, models: list) -> Catalog:
    """Join the model catalog's entries to the download entries, by architecture and name (an
    entry's identity). A download a catalog model carries itself gets that
    model's size and checksum for the check after the download."""
    from dataclasses import replace

    from uvr6.models import model_catalog as MC

    index = MC.index_by_entry(models)
    for entry in catalog.entries:
        model = index.get((entry.arch, entry.name)) or index.get(("", entry.name))
        if model is None:
            continue
        if _cells_have_markup(model):
            log.warning("model catalog: %s holds markup characters in a short text, its description is not used", model.get("id"))
            continue
        entry.meta = MC.ModelMeta(model)
        checks = MC.file_checks(model)
        if checks:
            entry.files = [replace(f, expected_size=checks[f.name][0], checksum=checks[f.name][1]) if f.name in checks else f
                           for f in entry.files]
    return catalog


# the folder a model behind a sign-in is installed into, by the model catalog's ``gated.arch``
GATED_FOLDERS = {c.MIDI_TYPE: "midi_models_dir", c.MDX_ARCH_TYPE: "mdx_models_dir"}


def gated_entries(models: list, paths: AppPaths) -> list[CatalogEntry]:
    """The Download Center's entries of the models behind a sign-in (the model catalog's
    ``gated``). Each has its one model file where Install Model puts it, with no web address:
    nothing can download it, and ``is_downloadable`` says so."""
    from uvr6.models import model_catalog as MC

    out = []
    for model in MC.gated_models(models):
        meta = MC.ModelMeta(model)
        folder = GATED_FOLDERS.get(meta.gated_arch)
        name = MC.entry_name(model)
        file_name = _safe_name(meta.gated_installs_as) if meta.gated_installs_as else ""
        if not folder or not file_name or _has_markup(name) or _cells_have_markup(model):
            log.warning("model catalog: %s is behind a sign-in but cannot be listed", model.get("id"))
            continue
        target = Path(getattr(paths, folder)) / file_name
        files = [CatalogFile(url="", dest=target, kind=MODEL_KIND, folder=folder, expected_size=meta.gated_size)]
        out.append(CatalogEntry(meta.gated_arch, name, family_label(name, meta.gated_arch), files, meta=meta))
    return out


_gated_cache: dict = {}
_gated_lock = threading.Lock()


def gated_offline(paths: AppPaths, arch: str | None = None) -> list[CatalogEntry]:
    """The models behind a sign-in the model catalog lists, read without going online (the bundled
    catalog under the last published copy), for the model lists of the tools. Read once per pair
    of files (a newer published copy is read again). ``arch`` keeps one model folder's."""
    from uvr6.models import model_catalog as MC

    def stamp(path):
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return None

    key = (str(MC.bundled_file(paths)), stamp(MC.bundled_file(paths)), str(MC.cache_file(paths)), stamp(MC.cache_file(paths)))
    with _gated_lock:
        models = _gated_cache.get(key)
        if models is None:
            models = MC.gated_models(MC.load_models(paths, use_remote=False)[0])
            _gated_cache.clear()
            _gated_cache[key] = models
    return [entry for entry in gated_entries(models, paths) if arch is None or entry.arch == arch]


def build_catalog(data: dict, paths: AppPaths, models: list | None = None) -> Catalog:
    """The catalog of one source: its download lists, UVR6's additions, the downloads the model
    catalog carries itself, the models behind a sign-in it lists, then the model catalog's metadata
    on every entry it knows."""
    from uvr6.models import model_catalog as MC

    if models is None:
        models = MC.load_models(paths, use_remote=False)[0]
    merged = merge_catalog_data(merge_catalog_data(data, uvr6_catalog_data(paths)), MC.download_lists(models))
    catalog = apply_moved_downloads(parse_download_checks(merged, paths), moved_downloads(paths))
    known = {entry.key for entry in catalog.entries}
    catalog.entries += [entry for entry in gated_entries(models, paths) if entry.key not in known]
    return apply_model_catalog(catalog, models)


def default_catalog_sources(paths: AppPaths, timeout: float = 15.0) -> list:
    """Online, then the last online copy, then the bundled snapshot."""
    return [
        HttpCatalogSource(timeout=timeout),
        CachedCatalogSource(catalog_cache_file(paths)),
        BundledCatalogSource(bundled_catalog_file(paths)),
    ]


def load_catalog(paths: AppPaths, sources: Iterable | None = None,
                 prefer_cache_seconds: float | None = 3600) -> tuple[Catalog, str]:
    """Load the catalog from the first source that works.

    A cached copy younger than prefer_cache_seconds is used without going
    online (None or 0 always tries the sources first). Otherwise the sources
    are tried in order, by default online, then the cache at any age, then
    the bundled snapshot. A successful online fetch refreshes the cache.
    Returns the catalog and the name of the source it came from. Raises
    CatalogError only when every source failed.
    """
    from uvr6.models import model_catalog as MC

    cache = CachedCatalogSource(catalog_cache_file(paths))
    source_list = list(default_catalog_sources(paths) if sources is None else sources)
    errors: list[str] = []
    # the model catalog as it is without going online (bundled, under the last published copy)
    offline_models = MC.load_models(paths, use_remote=False)[0]

    if prefer_cache_seconds and cache.is_fresh(prefer_cache_seconds):
        try:
            catalog = build_catalog(_accepted(cache.fetch(), cache.name), paths, offline_models)
            catalog.fetched_at = cache.fetched_at
            catalog.source = cache.name
            return catalog, cache.name
        except CatalogError as e:
            errors.append(f"{cache.name}: {e}")

    for source in source_list:
        name = getattr(source, "name", type(source).__name__)
        try:
            data = source.fetch()
            models = offline_models
            fetch = getattr(source, "fetch_model_catalog", None)
            if getattr(source, "is_remote", False) and fetch is not None:
                # the download lists came from the network, so the published model catalog is asked
                # for too (the same thread, the same kind of request). Any trouble with it falls back
                # to the last good copy and then to the bundled one, and never fails the download
                # lists. A source without ``fetch_model_catalog`` is never asked.
                models, _where, problems = MC.load_models(paths, fetch=fetch)
                for text in problems[:20]:
                    log.info("published model catalog: %s", text)
            # what came over the network, now or at an earlier start, is checked entry by entry.
            # The copy bundled with the application is UVR's own and is read as it is.
            from_network = getattr(source, "is_remote", False) or isinstance(source, CachedCatalogSource)
            catalog = build_catalog(_accepted(data, name) if from_network else data, paths, models)
        except Exception as e:  # any source failure moves on to the next one
            log.info("catalog source %s failed: %s", name, e)
            errors.append(f"{name}: {e}")
            continue
        if getattr(source, "is_remote", False):
            catalog.fetched_at = time.time()
            try:
                cache.store(data, catalog.fetched_at)
            except OSError as e:
                log.warning("could not write the catalog cache: %s", e)
            else:
                # the cache is a new file now, so the longest listed name is asked for again at the
                # Choose Model list's next open: read here, on this worker, not at that click
                # (``longest_listed_name`` reads the cache and the bundled list only, never this way)
                try:
                    longest_listed_name(paths)
                except Exception:  # noqa: BLE001 - never a reason to fail the catalog that just loaded
                    log.debug("the longest listed model name was not read after the fetch", exc_info=True)
        else:
            fetched = getattr(source, "fetched_at", None)
            catalog.fetched_at = fetched if isinstance(fetched, (int, float)) else None
        catalog.source = name
        return catalog, name

    raise CatalogError("No model catalog is available. " + " ".join(errors))


def _accepted(data: dict, source_name: str) -> dict:
    """``sanitize_download_checks`` with what it left out written to the log."""
    clean, problems = sanitize_download_checks(data)
    for text in problems[:20]:
        log.warning("model list (%s): left out %s", source_name, text)
    if len(problems) > 20:
        log.warning("model list (%s): %d more entries left out", source_name, len(problems) - 20)
    return clean


_longest_names: dict = {}
_longest_lock = threading.Lock()


def longest_listed_name(paths: AppPaths) -> str:
    """The longest model name the Download Center lists, as it shows it (``display_name``), read
    without going online: the last list it fetched, else the list bundled with the application.
    "" when neither can be read. The Choose Model list takes its name allowance from it
    (twice that length is the character limit). Read once per list (a newer fetched
    list is read again)."""
    cache_file = catalog_cache_file(paths)
    try:
        stamp = cache_file.stat().st_mtime_ns
    except OSError:
        stamp = None
    key = (str(paths.bundled_data_dir), str(cache_file) if stamp is not None else "", stamp)
    if key in _longest_names:
        return _longest_names[key]
    # one reader at a time: a second caller (the Choose Model list opening while the read ahead of
    # ``read_longest_listed_name_ahead`` is still at it) waits for that answer instead of reading the
    # whole catalog again beside it
    with _longest_lock:
        if key not in _longest_names:
            try:
                sources = [CachedCatalogSource(cache_file), BundledCatalogSource(bundled_catalog_file(paths))]
                catalog, _source = load_catalog(paths, sources=sources, prefer_cache_seconds=None)
                name = max((entry.display_name for entry in catalog.entries), key=len, default="")
            except Exception as e:  # noqa: BLE001 - no list to read: the model list then has no allowance of its own
                log.info("the longest listed model name could not be read: %s", e)
                name = ""
            _longest_names[key] = name
        return _longest_names[key]


def read_longest_listed_name_ahead(paths: AppPaths, wait: bool = False) -> "threading.Thread":
    """Read ``longest_listed_name`` on a thread of its own, so the Choose Model list's first open
    does not read the whole catalog on the window's thread.

    The read costs tens of milliseconds on slow hardware. The Separation panel starts it while
    the window is being built, behind the splash. ``wait``: join the thread before returning."""
    def work() -> None:
        try:
            longest_listed_name(paths)
        except Exception:  # noqa: BLE001 - reading ahead is never needed: the first open then reads it
            log.debug("the longest listed model name was not read ahead", exc_info=True)

    thread = threading.Thread(target=work, name="uvr6-longest-model-name", daemon=True)
    thread.start()
    if wait:
        thread.join()
    return thread


# ---------------------------------------------------------------- model tables
def refresh_model_tables(paths: AppPaths, metadata, timeout: float = 15.0,
                         fetch: Callable[[str], dict] | None = None) -> dict:
    """UVR5 download_model_settings: fetch the four tables and write them into the models folder.

    Each table is fetched on its own, the ones that arrive are written
    through metadata.update_tables (which reloads them), the ones that
    fail are reported. Returns {"ok": bool, "updated": {name: path},
    "errors": {name: message}}. Never raises for network trouble.
    """
    fetch = fetch or (lambda url: fetch_json(url, timeout))
    table_paths = {
        "vr_table": paths.vr_hash_json,
        "mdx_table": paths.mdx_hash_json,
        "mdx_name_mapper": paths.mdx_name_mapper_json,
        "demucs_name_mapper": paths.demucs_name_mapper_json,
    }
    tables: dict[str, dict] = {}
    errors: dict[str, str] = {}
    for name, url in MODEL_TABLE_LINKS.items():
        try:
            data = fetch(url)
        except Exception as e:
            errors[name] = str(e) or type(e).__name__
            continue
        if not isinstance(data, dict):
            errors[name] = f"{url.rsplit('/', 1)[-1]} is not a JSON object"
            continue
        tables[name] = data
    updated: dict[str, Path] = {}
    if tables:
        try:
            metadata.update_tables(**tables)
            updated = {name: table_paths[name] for name in tables}
        except OSError as e:
            errors["write"] = f"Could not write the model tables: {e.strerror or e}"
    try:
        registered = register_catalog_installs(paths, metadata)
    except Exception as e:  # noqa: BLE001 (never fails a refresh)
        log.info("model catalog settings were not registered: %s", e)
        registered = []
    return {"ok": not errors, "updated": updated, "errors": errors, "registered": registered}


def register_catalog_installs(paths: AppPaths, metadata, models: list | None = None) -> list[str]:
    """Give the models the catalog published with their own download the settings it states for
    them (``install.hash`` and ``install.params``), so a model that is newer than this UVR loads
    after its download like one of the bundled tables.

    A settings file is written only for a model whose file is on disk, whose hash the tables do
    not know yet, and whose stated hash is the hash of that file. The values are plain data
    (validated when the catalog was read): they select a network and its config, nothing more.
    Returns the ids that were registered."""
    from uvr6.models import model_catalog as MC
    from uvr6.models.registry import uvr_model_hash

    if models is None:
        models = MC.load_models(paths, use_remote=False)[0]
    done: list[str] = []
    wanted = [m for m in models if isinstance(m.get("download"), dict) and isinstance(m.get("install"), dict)
              and m["install"].get("hash") and isinstance(m["install"].get("params"), dict)]
    if not wanted:
        return done
    entries = {e.name: e for e in build_catalog({}, paths, wanted).entries}
    for model in wanted:
        entry = entries.get(MC.entry_name(model))
        primary = entry.primary_file if entry is not None else None
        if primary is None or not primary.exists(paths):
            continue
        arch, stated = entry.arch, model["install"]["hash"]
        if metadata.lookup(arch, stated) is not None or uvr_model_hash(primary.dest_for(paths)) != stated:
            continue
        params = dict(model["install"]["params"])
        if model["install"].get("config"):
            params.setdefault("config_yaml", model["install"]["config"])
        for key, value in (model.get("capabilities") or {}).items():
            params.setdefault(key, value)
        metadata.save_override(arch, stated, params)
        done.append(model["id"])
    return done


# ---------------------------------------------------------------- manual downloads
def manual_download_file(paths: AppPaths) -> Path:
    return paths.bundled_data_dir / MANUAL_DOWNLOAD_FILE


def load_manual_download_list(paths: AppPaths, catalog: Catalog | None = None) -> list[CatalogEntry]:
    """The entries of the "Try Manual Download" dialog.

    UVR5 showed the online lists when online and its saved copy
    (model_manual_download.json, the same shape as download_checks.json)
    otherwise. Pass the live catalog to use its entries, or leave it out to
    read the bundled copy. Each entry keeps its name verbatim and carries
    the link of every file and the folder it goes to (CatalogFile.url and
    CatalogFile.dest).
    """
    if catalog is not None:
        return list(catalog.entries)
    path = manual_download_file(paths)
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        # shown in the Manual Downloads window only (never logged): translated here
        raise CatalogError(tr("Could not read the manual download list {name}: {error}").format(name=path.name, error=e)) from e
    return parse_download_checks(data, paths).entries
