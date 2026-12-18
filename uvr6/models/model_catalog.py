"""The model catalog: what the Download Center knows about a model beyond its download.

The download lists (``download_checks.json``, UVR5's format, and UVR6's additions) say which files
a model is and where they come from. This catalog says what the model is: its network, what it is
for, who made it, which repository publishes it, its licence, a short description for the hover
preview and a long one for View Details, and optionally the download itself for a model the lists
do not carry yet. It is one JSON document:

    {
      "schema": "uvr6-model-catalog",
      "version": 1,
      "updated": "2026-11-11",
      "models": [ { "id": "...", ... } ]
    }

One document is bundled with the application (``uvr6/data/model_catalog.json``), one is fetched
from the catalog repository when the Download Center refreshes, and the last good remote copy is
kept in the user data folder. The remote document is merged over the bundled one model by model,
by ``id``, so a model's text can be changed and a model can be added without a new version of
UVR. A remote document that cannot be read, or a model in it that does not pass ``validate_model``,
is left out and the bundled or cached data is used: remote text is data, never instructions.

A model is joined to its download entry by ``match`` (the architecture and the entry's name in
the download lists, which is what the Download Center identifies an entry by), so
ticks, installed state, favorites and aliases are untouched. ``id`` is the stable identity:
a later rename of the display name keeps it.

A model whose publisher asks every user to sign in and accept terms first (MuScriptor on Hugging
Face, 13 December 2026) carries ``gated`` instead: the page the user downloads it from, the file
to download there, its size and the name Install Model gives it. The Download Center lists it and
says how to get it, and never fetches it: such an entry can have no ``download`` and no ``match``.

Nothing here runs on the GUI thread on its own and nothing here touches inference.
"""
from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

from uvr6 import constants as c
from uvr6.translate import tr_noop

log =logging.getLogger(__name__)

SCHEMA = "uvr6-model-catalog"
VERSION = 1
BUNDLED_FILE = "model_catalog.json"
CACHE_FILE = "model_catalog_cache.json"
# the published catalog: one file in the repository UVR already reads its download lists from
REMOTE_URL = "https://raw.githubusercontent.com/TRvlvr/application_data/main/filelists/uvr6_model_catalog.json"

NOT_SPECIFIED = "Not specified"          # a licence nobody declared: never "free", never "public domain"
ORIGINAL_UVR = tr_noop("Original UVR")   # a model published in UVR's own model repository (a value: translated where shown)
NOT_AVAILABLE = "N/A"

# the hosts a catalog may point a DOWNLOAD at. A link to read (a source page, a licence) may be
# any https page: it is only ever opened in the user's browser, on their click.
DOWNLOAD_HOSTS = ("huggingface.co", "github.com", "raw.githubusercontent.com", "objects.githubusercontent.com",
                  "dl.fbaipublicfiles.com", "zenodo.org")

MODEL_TYPES = ("Vocals", "Instrumental", "Karaoke", "Multi-Stem", "Dereverb", "Denoise", "De-echo", "Restoration",
               "Upscale", "Specialty", "Drums", "Bass", "Guitar", "Piano", "Strings", "Wind", "Crowd", "Cinematic",
               "Lead and Backing Vocals", "Keys", "Synthesizer", "Percussion", "Orchestra", "MIDI", "Other")
FILE_KINDS = ("model", "config")
ARCHS = (c.VR_ARCH_TYPE, c.MDX_ARCH_TYPE, c.DEMUCS_ARCH_TYPE, "Apollo", "MedleyVox", "AudioSR", "Historical Denoiser", "UniverSR")
# the model folders a model behind a sign-in may name (``gated``): the user brings its file in with
# Install Model, which puts it there. Nothing here is ever fetched. The MDX-Net folder holds DeFormer
# (Meta's twelve stem models, behind a sign-in on Hugging Face since December 2026)
GATED_ARCHS = (c.MIDI_TYPE, c.MDX_ARCH_TYPE)

_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{1,95}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_UVR_HASH = re.compile(r"^[0-9a-f]{32}$")
_FILE_NAME = re.compile(r"^[^\\/:*?\"<>|\x00-\x1f]{1,200}$")
_LIMITS = {"name": 160, "network": 60, "model_type": 40, "author": 120, "contributor": 120, "tier": 80,
           "short": 400, "best_for": 240, "details": 6000, "workflow": 3000, "technical": 3000, "item": 400,
           "url": 600, "repository": 140, "license": 80}


class ModelCatalogError(Exception):
    """The document as a whole cannot be used (not JSON, not this schema, a newer major version)."""


# ---------------------------------------------------------------------------------------- checks
def check_url(value, download: bool = False) -> str:
    """"" when ``value`` is an acceptable link, else why not. Empty is acceptable (no link)."""
    if value in (None, ""):
        return ""
    if not isinstance(value, str) or len(value) > _LIMITS["url"] or any(ch.isspace() for ch in value):
        return "the link is not a plain address"
    try:
        parts = urlsplit(value)
    except ValueError:
        return "the link is not a readable address"
    if parts.scheme != "https":
        return "the link must start with https://"
    if not parts.hostname or parts.username or parts.password:
        return "the link must be a plain https address without a user name"
    if download:
        host = parts.hostname.lower()
        if not any(host == allowed or host.endswith("." + allowed) for allowed in DOWNLOAD_HOSTS):
            return f"downloads from {host} are not accepted (accepted: {', '.join(DOWNLOAD_HOSTS)})"
    return ""


def is_uvr_named(*names: str) -> bool:
    """Whether a model carries UVR in its name. Only those are shown as "Original UVR":
    UVR's repository also holds models of other people, put there to be easy to get,
    and living there does not make them UVR's. Such a model names the repository it comes from when
    the catalog records one, and N/A when it does not."""
    return any("uvr" in str(name or "").lower() for name in names)


def repository_of(url: str) -> str:
    """``owner/repository`` of a Hugging Face or GitHub address, "" for anything else."""
    try:
        parts = urlsplit(url or "")
    except ValueError:
        return ""
    host = (parts.hostname or "").lower()
    segments = [s for s in parts.path.split("/") if s]
    if host in ("huggingface.co", "www.huggingface.co"):
        if segments[:1] in (["datasets"], ["spaces"]):
            segments = segments[1:]
        return "/".join(segments[:2]) if len(segments) >= 2 else ""
    if host in ("github.com", "www.github.com", "raw.githubusercontent.com"):
        return "/".join(segments[:2]) if len(segments) >= 2 else ""
    return ""


def _text(model: dict, key: str, limit: str, problems: list, where: str, required: bool = False) -> None:
    value = model.get(key)
    if value in (None, ""):
        if required:
            problems.append(f"{where}{key} is missing")
        return
    if not isinstance(value, str):
        problems.append(f"{where}{key} must be text")
    elif len(value) > _LIMITS[limit]:
        problems.append(f"{where}{key} is longer than {_LIMITS[limit]} characters")


def _text_list(owner: dict, key: str, problems: list, where: str, maximum: int = 12) -> None:
    value = owner.get(key)
    if value in (None, []):
        return
    if not isinstance(value, list) or len(value) > maximum or not all(isinstance(v, str) and 0 < len(v) <= _LIMITS["item"] for v in value):
        problems.append(f"{where}{key} must be a list of at most {maximum} short lines")


def validate_model(model) -> list[str]:
    """Every problem of one model entry, as plain sentences. An empty list means it can be used."""
    if not isinstance(model, dict):
        return ["the entry is not an object"]
    problems: list[str] = []
    model_id = model.get("id")
    if not isinstance(model_id, str) or not _ID.match(model_id):
        problems.append("id must be 2 to 96 characters of a to z, 0 to 9, dot, dash and underscore, starting with a letter or digit")
    for key, limit in (("name", "name"), ("network", "network"), ("model_type", "model_type"), ("author", "author"),
                       ("contributor", "contributor"), ("tier", "tier")):
        _text(model, key, limit, problems, "")
    for key in ("source_url", "model_url"):
        why = check_url(model.get(key))
        if why:
            problems.append(f"{key}: {why}")
    match = model.get("match")
    if match is not None:
        if not isinstance(match, dict) or not isinstance(match.get("name"), str) or not match.get("name"):
            problems.append("match must name the entry of the download lists (match.name)")
        elif match.get("arch") not in (None, "") and match.get("arch") not in ARCHS:
            problems.append(f"match.arch must be one of {', '.join(ARCHS)}")
    maintainer = model.get("maintainer")
    if maintainer is not None:
        if not isinstance(maintainer, dict):
            problems.append("maintainer must be an object (repository, url)")
        else:
            _text(maintainer, "repository", "repository", problems, "maintainer.")
            why = check_url(maintainer.get("url"))
            if why:
                problems.append(f"maintainer.url: {why}")
    licence = model.get("license")
    if licence is not None:
        if not isinstance(licence, dict):
            problems.append("license must be an object (name, url)")
        else:
            _text(licence, "name", "license", problems, "license.")
            why = check_url(licence.get("url"))
            if why:
                problems.append(f"license.url: {why}")
    description = model.get("description")
    if description is not None:
        if not isinstance(description, dict):
            problems.append("description must be an object")
        else:
            for key in ("short", "best_for", "details", "workflow", "technical"):
                _text(description, key, key, problems, "description.")
            for key in ("strengths", "limitations"):
                _text_list(description, key, problems, "description.")
    _text_list(model, "categories", problems, "", maximum=8)
    download = model.get("download")
    if download is not None:
        problems += _validate_download(download)
        if not isinstance(model.get("name"), str) or not model.get("name"):
            problems.append("a model with its own download needs a name")
    install = model.get("install")
    if install is not None:
        if not isinstance(install, dict):
            problems.append("install must be an object (hash, config, params)")
        else:
            if install.get("hash") not in (None, "") and not (isinstance(install["hash"], str) and _UVR_HASH.match(install["hash"])):
                problems.append("install.hash must be the 32 character UVR hash of the model file")
            if install.get("config") not in (None, "") and not (isinstance(install["config"], str) and _FILE_NAME.match(install["config"])):
                problems.append("install.config must be a file name")
            if install.get("params") is not None and not _plain(install["params"]):
                problems.append("install.params must hold plain values only (text, numbers, true or false, lists, objects)")
    if model.get("capabilities") is not None and not (isinstance(model["capabilities"], dict) and _plain(model["capabilities"])):
        problems.append("capabilities must be an object of plain values")
    recommended = model.get("recommended")
    if recommended is not None and not (isinstance(recommended, int) and not isinstance(recommended, bool) and 0 < recommended < 1000):
        problems.append("recommended must be a whole number from 1 (the top of the list)")
    gated = model.get("gated")
    if gated is not None:
        problems += _validate_gated(gated)
        if download is not None or match is not None:
            # UVR never fetches a model whose publisher asks for a sign-in: such an entry has no file to download
            problems.append("a model behind a sign-in (gated) can have no download and no match")
        if not isinstance(model.get("name"), str) or not model.get("name"):
            problems.append("a model behind a sign-in needs a name")
    if match is None and download is None and gated is None:
        problems.append("the entry needs match (a model of the download lists), download (its own files) "
                        "or gated (a model the user downloads from its page)")
    return problems


def _validate_gated(gated) -> list[str]:
    """The problems of a ``gated`` block: the folder, the page the user signs in on, the file they
    download there, its size and the name Install Model gives it."""
    if not isinstance(gated, dict):
        return ["gated must be an object (arch, page, file, size, installs_as)"]
    problems = []
    if gated.get("arch") not in GATED_ARCHS:
        problems.append(f"gated.arch must be one of {', '.join(GATED_ARCHS)}")
    page = gated.get("page")
    if not page:
        problems.append("gated.page is missing (the page the user downloads the model from)")
    else:
        why = check_url(page)
        if why:
            problems.append(f"gated.page: {why}")
    for key in ("file", "installs_as"):
        name = gated.get(key)
        if not isinstance(name, str) or not _FILE_NAME.match(name) or name in (".", ".."):
            problems.append(f"gated.{key} must be a plain file name")
        elif _download_name_problem(name):
            problems.append(f"gated.{key}: {_download_name_problem(name)}")
    size = gated.get("size")
    if size is not None and not (isinstance(size, int) and not isinstance(size, bool) and size > 0):
        problems.append("gated.size must be a whole number of bytes")
    return problems


def _plain(value, depth: int = 0) -> bool:
    if depth > 6:
        return False
    if value is None or isinstance(value, (bool, int, float)):
        return True
    if isinstance(value, str):
        return len(value) <= 2000
    if isinstance(value, list):
        return len(value) <= 256 and all(_plain(v, depth + 1) for v in value)
    if isinstance(value, dict):
        return len(value) <= 256 and all(isinstance(k, str) and len(k) <= 120 and _plain(v, depth + 1) for k, v in value.items())
    return False


def _download_name_problem(name: str) -> str:
    from uvr6.models.catalog import check_download_name      # catalog imports this module: at call time

    return check_download_name(name)


def _validate_download(download) -> list[str]:
    if not isinstance(download, dict):
        return ["download must be an object (arch, files)"]
    problems = []
    if download.get("arch") not in ARCHS:
        problems.append(f"download.arch must be one of {', '.join(ARCHS)}")
    files = download.get("files")
    if not isinstance(files, list) or not files or len(files) > 16:
        return problems + ["download.files must list 1 to 16 files"]
    seen = set()
    for n, item in enumerate(files, 1):
        where = f"download.files[{n}]: "
        if not isinstance(item, dict):
            problems.append(where + "not an object")
            continue
        name = item.get("name")
        if not isinstance(name, str) or not _FILE_NAME.match(name) or name in (".", ".."):
            problems.append(where + "name must be a plain file name")
        elif _download_name_problem(name):
            # the rule of the download lists: a model or a config by its extension, no device name.
            # Anyone can publish a file on the accepted hosts, and "setup.exe" is not a model
            problems.append(where + _download_name_problem(name))
        elif name.lower() in seen:
            problems.append(where + f"{name} is listed twice")
        else:
            seen.add(name.lower())
        url = item.get("url")
        if not url:
            problems.append(where + "url is missing")
        else:
            why = check_url(url, download=True)
            if why:
                problems.append(where + why)
        if item.get("kind", "model") not in FILE_KINDS:
            problems.append(where + "kind must be model or config")
        if item.get("sha256") not in (None, "") and not (isinstance(item["sha256"], str) and _SHA256.match(item["sha256"])):
            problems.append(where + "sha256 must be 64 lower case hex characters")
        if item.get("size") is not None and not (isinstance(item["size"], int) and not isinstance(item["size"], bool) and item["size"] > 0):
            problems.append(where + "size must be a whole number of bytes")
    return problems


def validate_document(document) -> tuple[list[dict], list[str]]:
    """(the models that can be used, every problem found). Raises ``ModelCatalogError`` when the
    document itself is not a catalog UVR can read."""
    if not isinstance(document, dict):
        raise ModelCatalogError("The model catalog is not a JSON object.")
    if document.get("schema") != SCHEMA:
        raise ModelCatalogError(f'The file is not a UVR6 model catalog (its "schema" is not "{SCHEMA}").')
    version = document.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise ModelCatalogError('The model catalog has no "version" number.')
    if version > VERSION:
        raise ModelCatalogError(f"The model catalog is version {version}. This UVR reads version {VERSION}.")
    models = document.get("models")
    if not isinstance(models, list):
        raise ModelCatalogError('The model catalog has no "models" list.')
    good: list[dict] = []
    problems: list[str] = []
    ids: set[str] = set()
    matches: set[tuple] = set()
    for n, model in enumerate(models, 1):
        label = model.get("id") if isinstance(model, dict) and isinstance(model.get("id"), str) else f"entry {n}"
        found = validate_model(model)
        if not found and model["id"] in ids:
            found = ["the id is used by an earlier entry"]
        match = model.get("match") if isinstance(model, dict) and isinstance(model.get("match"), dict) else None
        key = (match.get("arch") or "", match.get("name")) if match else None
        if not found and key is not None and key in matches:
            found = ["an earlier entry already describes this model of the download lists"]
        if found:
            problems += [f"{label}: {text}" for text in found]
            continue
        ids.add(model["id"])
        if key is not None:
            matches.add(key)
        good.append(model)
    return good, problems


# ---------------------------------------------------------------------------------------- files
def new_document(models: list | None = None) -> dict:
    return {"schema": SCHEMA, "version": VERSION, "updated": time.strftime("%Y-%m-%d"), "models": list(models or [])}


def dumps(document: dict) -> str:
    """The document as the text that is saved and published: two space indents, keys in the order
    they were written, plain UTF-8, one final line break."""
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def read_file(path: str | os.PathLike) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def bundled_file(paths) -> Path:
    return paths.bundled_data_dir / BUNDLED_FILE


def cache_file(paths) -> Path:
    return paths.user_data_dir / CACHE_FILE


def load_bundled(paths) -> list[dict]:
    try:
        models, problems = validate_document(read_file(bundled_file(paths)))
    except (OSError, ValueError, ModelCatalogError) as e:
        log.warning("the bundled model catalog could not be read: %s", e)
        return []
    for text in problems:
        log.warning("bundled model catalog: %s", text)
    return models


def load_cached(paths) -> tuple[list[dict], float | None]:
    """The last good remote copy and when it was fetched, ([], None) when there is none."""
    try:
        wrapper = read_file(cache_file(paths))
        models, _problems = validate_document(wrapper["data"])
        return models, float(wrapper.get("fetched_at") or 0) or None
    except (OSError, ValueError, KeyError, TypeError, ModelCatalogError):
        return [], None


def store_cache(paths, document: dict) -> None:
    target = cache_file(paths)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(target.parent), prefix=".model_catalog", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"fetched_at": time.time(), "data": document}, f)
        os.replace(tmp, target)
    except OSError as e:
        log.info("the model catalog cache was not written: %s", e)


def merge_models(base: list[dict], over: list[dict]) -> list[dict]:
    """``base`` with the models of ``over`` laid on top, by id. A model of ``over`` replaces the one
    with its id whole (its position stays), a new one is added at the end. Neither list changes."""
    merged = {m["id"]: m for m in base}
    for model in over:
        merged[model["id"]] = model
    return list(merged.values())


def load_models(paths, fetch=None, use_remote: bool = True) -> tuple[list[dict], str, list[str]]:
    """(the models to use, where the top layer came from, the problems of the remote document).

    The bundled catalog is always the base. Over it goes the published catalog (``fetch(url)`` returns
    its JSON: the Download Center passes its own fetcher and calls this on its worker thread), or,
    when that cannot be fetched or read, the last good copy of it. The source is "online", "cache"
    or "bundled"."""
    base = load_bundled(paths)
    problems: list[str] = []
    if use_remote and fetch is not None:
        try:
            document = fetch(REMOTE_URL)
            remote, problems = validate_document(document)
            store_cache(paths, document)
            return merge_models(base, remote), "online", problems
        except Exception as e:  # noqa: BLE001 (offline, a 404, bad JSON, a newer schema: the fallback below)
            log.info("the published model catalog was not used: %s", e)
            problems = [str(e) or type(e).__name__]
    cached, _when = load_cached(paths)
    if cached:
        return merge_models(base, cached), "cache", problems
    return base, "bundled", problems


# ---------------------------------------------------------------------------------------- one model
class ModelMeta:
    """One catalog model, read only, with every text a str ("" when the catalog has none)."""

    __slots__ = ("data",)

    def __init__(self, data: dict | None = None):
        self.data = data if isinstance(data, dict) else {}

    def _s(self, *keys) -> str:
        value = self.data
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        return value.strip() if isinstance(value, str) else ""

    def _l(self, *keys) -> list[str]:
        value = self.data
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        return [v.strip() for v in value if isinstance(v, str) and v.strip()] if isinstance(value, list) else []

    def __bool__(self) -> bool:
        return bool(self.data)

    id = property(lambda self: self._s("id"))
    name = property(lambda self: self._s("name"))
    network = property(lambda self: self._s("network"))
    model_type = property(lambda self: self._s("model_type"))
    author = property(lambda self: self._s("author"))
    contributor = property(lambda self: self._s("contributor"))
    tier = property(lambda self: self._s("tier"))
    source_url = property(lambda self: self._s("source_url"))
    model_url = property(lambda self: self._s("model_url"))
    repository = property(lambda self: self._s("maintainer", "repository"))
    repository_url = property(lambda self: self._s("maintainer", "url"))
    license_name = property(lambda self: self._s("license", "name"))
    license_url = property(lambda self: self._s("license", "url"))
    short = property(lambda self: self._s("description", "short"))
    best_for = property(lambda self: self._s("description", "best_for"))
    details = property(lambda self: self._s("description", "details"))
    workflow = property(lambda self: self._s("description", "workflow"))
    technical = property(lambda self: self._s("description", "technical"))
    strengths = property(lambda self: self._l("description", "strengths"))
    limitations = property(lambda self: self._l("description", "limitations"))
    categories = property(lambda self: self._l("categories"))

    @property
    def license_declared(self) -> bool | None:
        """True: a licence is named. False: the catalog records that the publisher declared none.
        None: the catalog says nothing about the licence."""
        if self.license_name:
            return True
        return False if isinstance(self.data.get("license"), dict) else None

    @property
    def has_description(self) -> bool:
        return bool(self.short or self.best_for or self.details or self.workflow or self.strengths or self.limitations)

    @property
    def capabilities(self) -> dict:
        value = self.data.get("capabilities")
        return dict(value) if isinstance(value, dict) else {}

    @property
    def recommended(self) -> int | None:
        """The model's place among the models the Download Center shows first (1 is the top), None
        for every other model."""
        value = self.data.get("recommended")
        return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None

    # --- a model behind a sign-in (``gated``): "" or None when the catalog has no such block ---
    @property
    def gated(self) -> bool:
        """True for a model whose publisher asks every user to sign in and accept terms: UVR lists
        it and says how to get it, and never downloads it."""
        return isinstance(self.data.get("gated"), dict)

    gated_arch = property(lambda self: self._s("gated", "arch"))
    gated_page = property(lambda self: self._s("gated", "page"))
    gated_file = property(lambda self: self._s("gated", "file"))
    gated_installs_as = property(lambda self: self._s("gated", "installs_as"))

    @property
    def gated_size(self) -> int | None:
        value = self.data.get("gated", {}).get("size") if self.gated else None
        return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def download_lists(models: list[dict]) -> dict:
    """The download of every model that carries its own, in the shape of the download lists
    (``{list key: {entry name: {file name: url}}}``), so the one parser of the Download Center
    builds their entries with the folders and the rules it applies to every other model."""
    keys = {c.VR_ARCH_TYPE: "vr_download_list", c.MDX_ARCH_TYPE: "other_network_list_new", c.DEMUCS_ARCH_TYPE: "demucs_download_list",
            "Apollo": "apollo_download_list", "MedleyVox": "medleyvox_download_list", "AudioSR": "audiosr_download_list",
            "Historical Denoiser": "historical_denoiser_download_list", "UniverSR": "universr_download_list"}
    lists: dict = {}
    for model in models:
        download = model.get("download")
        if not isinstance(download, dict):
            continue
        name = entry_name(model)
        lists.setdefault(keys[download["arch"]], {})[name] = {item["name"]: item["url"] for item in download["files"]}
    return lists


def gated_models(models: list[dict]) -> list[dict]:
    """The models behind a sign-in (``gated``), in catalog order."""
    return [model for model in models if isinstance(model.get("gated"), dict)]


def entry_name(model: dict) -> str:
    """The name a model has in the download lists: ``match.name``, or its own name for a model
    that carries its download (or sits behind a sign-in)."""
    match = model.get("match")
    if isinstance(match, dict) and match.get("name"):
        return match["name"]
    return str(model.get("name") or model.get("id") or "")


def index_by_entry(models: list[dict]) -> dict:
    """``{(arch or "", entry name): model}`` for joining catalog models to download entries."""
    index: dict = {}
    for model in models:
        match = model.get("match") if isinstance(model.get("match"), dict) else {}
        arch = match.get("arch") or (model.get("download") or {}).get("arch") or (model.get("gated") or {}).get("arch") or ""
        index[(arch, entry_name(model))] = model
        index.setdefault(("", entry_name(model)), model)
    return index


def file_checks(model: dict) -> dict:
    """``{file name: (expected size or None, ("sha256", hex) or None)}`` of a model's own download."""
    checks = {}
    download = model.get("download")
    for item in (download.get("files") if isinstance(download, dict) else None) or []:
        checksum = ("sha256", item["sha256"]) if item.get("sha256") else None
        checks[item["name"]] = (item.get("size"), checksum)
    return checks
