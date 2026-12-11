"""The model catalog as the editor holds it: one document, edited through plain methods, no Qt.

``uvr6.models.model_catalog`` is the schema and the only authority on what a valid entry is. This
module adds what an editor needs around it: opening and saving a file, adding, copying, removing
and moving models, reading and writing every field by a dotted path ("description.best_for"),
the checks the schema cannot make (two models with one id, an id that changed since the file was
opened), and the strings the Download Center will show for a model.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path

from uvr6 import constants as c
from uvr6.models import model_catalog as MC
from uvr6.models import use_cases as U

ROOT = Path(__file__).resolve().parents[2]
BUNDLED_CATALOG = ROOT / "uvr6" / "data" / MC.BUNDLED_FILE
BUNDLED_CONFIGS = ROOT / "uvr6" / "data" / "mdx_c_configs"
CURATED_FILE = ROOT / "tools" / "catalog" / "curated_instrumental_descriptions.json"
EXPORT_NAME = MC.REMOTE_URL.rsplit("/", 1)[-1]

# the short architecture names the ids of the bundled catalog start with
ARCH_SHORT = {c.VR_ARCH_TYPE: "vr", c.MDX_ARCH_TYPE: "mdx", c.DEMUCS_ARCH_TYPE: "demucs", "Apollo": "apollo",
              "MedleyVox": "medleyvox", "AudioSR": "audiosr", "Historical Denoiser": "denoiser", "UniverSR": "universr"}
MODEL_EXTENSIONS = (".ckpt", ".pth", ".onnx", ".th", ".pt", ".bin", ".safetensors", ".yaml", ".yml", ".gz", ".json")

LIST_FIELDS = ("categories", "description.strengths", "description.limitations")
FILE_KEYS = ("name", "url", "kind", "sha256", "size")

# the three things a catalog can say about a licence
LICENSE_UNKNOWN = "unknown"        # no "license" key: nothing is recorded
LICENSE_NONE = "none"              # {"name": "", "url": ""}: the publisher declared no licence
LICENSE_NAMED = "named"            # a licence is named

# the two schema sentences the editor replaces with its own, which name the other model
_SCHEMA_DUPLICATES = ("the id is used by an earlier entry", "an earlier entry already describes this model of the download lists")


@dataclass(frozen=True)
class Problem:
    """One problem of one model. A warning does not stop UVR from reading the entry."""

    index: int          # the position of the model in the document
    label: str          # its id, or "entry 7" when it has none
    text: str
    warning: bool = False

    def sentence(self) -> str:
        return f"{self.label}: {'Warning: ' if self.warning else ''}{self.text}"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def publish_target() -> tuple[str, str, str]:
    """(repository, branch, path in the repository) the published catalog is fetched from, read
    from ``REMOTE_URL``: https://raw.githubusercontent.com/<owner>/<repository>/<branch>/<path>."""
    segments = [s for s in MC.REMOTE_URL.split("://", 1)[-1].split("/") if s][1:]
    return "/".join(segments[:2]), segments[2] if len(segments) > 2 else "", "/".join(segments[3:])


def file_sha256(path, progress=None, cancelled=None) -> tuple[str, int] | None:
    """(sha256, size in bytes) of a file on disk, read in pieces so a file of several gigabytes
    does not fill the memory. ``progress(done, total)`` is called as it goes. None when
    ``cancelled()`` turned true on the way."""
    total = os.path.getsize(path)
    digest = hashlib.sha256()
    done = 0
    with open(path, "rb") as f:
        while True:
            if cancelled is not None and cancelled():
                return None
            block = f.read(4 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
            done += len(block)
            if progress is not None:
                progress(done, total)
    return digest.hexdigest(), done


# ------------------------------------------------------------------------------ the download lists
_download_catalog = None


def bundled_download_catalog():
    """The entries of the download lists bundled with UVR (UVR5's list and UVR6's additions), read
    once, with the parser the Download Center uses."""
    global _download_catalog
    if _download_catalog is None:
        from uvr6.models import catalog as cat
        from uvr6.paths import AppPaths

        paths = AppPaths()
        data = MC.read_file(cat.bundled_catalog_file(paths))
        merged = cat.merge_catalog_data(data, cat.uvr6_catalog_data(paths))
        _download_catalog = cat.parse_download_checks(merged, paths)
    return _download_catalog


def download_entries() -> list[tuple[str, str]]:
    """(architecture, name) of every entry of the bundled download lists: what ``match`` may name."""
    return [(entry.arch, entry.name) for entry in bundled_download_catalog().entries]


_download_names: set | None = None


def in_download_lists(arch: str, name: str) -> bool:
    """Whether the bundled download lists have this entry ("" for the architecture: under any)."""
    global _download_names
    if _download_names is None:
        entries = download_entries()
        _download_names = set(entries) | {("", entry_name) for _arch, entry_name in entries}
    return (arch, name) in _download_names


# ------------------------------------------------------------------------------ curated descriptions
def curated_descriptions(path=None) -> list[dict]:
    """The curated descriptions of ``tools/catalog/curated_instrumental_descriptions.json``. One
    with an empty ``entry_name`` is waiting for its model to be added to the catalog."""
    data = MC.read_file(path or CURATED_FILE)
    items = data.get("descriptions") if isinstance(data, dict) else None
    return [item for item in items or [] if isinstance(item, dict) and isinstance(item.get("description"), dict)]


def curated_label(item: dict) -> str:
    waiting = "" if item.get("entry_name") else "  (waiting for its model)"
    return f"{item.get('label') or 'No label'}{waiting}"


# ------------------------------------------------------------------------------ the document
class CatalogDocument:
    """One model catalog document and what was done to it since it was opened."""

    def __init__(self) -> None:
        self.document: dict = MC.new_document()
        self.path: Path | None = None
        self.dirty = False
        self.notes: list[str] = []          # what open() had to leave out, for the window to show once
        self._original_ids: dict[int, tuple[dict, str]] = {}

    # --- the file -----------------------------------------------------------------------------
    @property
    def models(self) -> list[dict]:
        return self.document["models"]

    def new(self) -> None:
        self.document = MC.new_document()
        self.path = None
        self.dirty = False
        self.notes = []
        self._original_ids = {}

    def open(self, path) -> None:
        """Read a catalog file. Raises ``ModelCatalogError`` with a plain sentence when the file
        cannot be read, is not JSON, or is not a model catalog. The document in hand stays as it
        was when that happens."""
        path = Path(path)
        try:
            text = path.read_text(encoding="utf-8-sig")
        except OSError as e:
            raise MC.ModelCatalogError(f"The file could not be read: {e.strerror or e}.") from e
        except UnicodeDecodeError as e:
            raise MC.ModelCatalogError("The file is not UTF-8 text, so it is not a model catalog.") from e
        self.open_text(text)
        self.path = path

    def open_text(self, text: str) -> None:
        try:
            document = json.loads(text)
        except ValueError as e:
            where = f" (line {e.lineno}, column {e.colno})" if isinstance(e, json.JSONDecodeError) else ""
            raise MC.ModelCatalogError(f"The file is not valid JSON{where}, so it is not a model catalog.") from e
        MC.validate_document(document)          # raises for anything that is not a catalog
        notes = []
        kept = []
        for n, model in enumerate(document["models"], 1):
            if isinstance(model, dict):
                kept.append(model)
            else:
                notes.append(f"Entry {n} is not an object and was left out.")
        document["models"] = kept
        self.document = document
        self.path = None
        self.dirty = bool(notes)
        self.notes = notes
        self._original_ids = {id(m): (m, m["id"]) for m in kept if isinstance(m.get("id"), str) and m["id"]}

    def export_text(self) -> str:
        """The exact text that is saved and published."""
        return MC.dumps(self.document)

    def _write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".catalog", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(self.export_text().encode("utf-8"))
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def save(self, path=None) -> Path:
        """Write the document (a whole new file put in place of the old one, UTF-8, LF line ends)
        and remember it as the file being edited."""
        target = Path(path) if path else self.path
        if target is None:
            raise ValueError("save needs a path the first time")
        self._write(target)
        self.path = target
        self.dirty = False
        return target

    def export(self, folder) -> Path:
        """Write the file to upload, under the name UVR fetches it by, into ``folder``. The file
        being edited and the unsaved changes flag stay as they are."""
        target = Path(folder) / EXPORT_NAME
        self._write(target)
        return target

    def _changed(self) -> None:
        self.dirty = True
        self.document["updated"] = time.strftime("%Y-%m-%d")

    # --- the list of models -------------------------------------------------------------------
    def ids(self, skip: dict | None = None) -> set[str]:
        return {m.get("id") for m in self.models if m is not skip and isinstance(m.get("id"), str)}

    def unique_id(self, base: str, skip: dict | None = None) -> str:
        taken = self.ids(skip)
        candidate, n = base, 1
        while candidate in taken:
            n += 1
            candidate = f"{base}.{n}"
        return candidate

    def suggest_id(self, arch: str, file_or_name: str, skip: dict | None = None) -> str:
        """An id in the form of the bundled catalog ("mdx.inst-v1e"): the short architecture, a dot,
        the file name without its extension (or the name after its first colon) in lower case with
        dashes. Never one another model of the document has (``skip`` is the model it is for)."""
        text = str(file_or_name or "").strip()
        if ":" in text and not text.lower().startswith("http"):
            text = text.split(":", 1)[1].strip() or text
        text = text.replace("\\", "/").rsplit("/", 1)[-1]
        while text.lower().endswith(MODEL_EXTENSIONS):
            text = text[: text.rfind(".")]
        short = ARCH_SHORT.get(arch) or slug(arch)
        stem = slug(text) or "model"
        base = (f"{short}.{stem}" if short else stem)[:90].rstrip("-.")
        return self.unique_id(base, skip)

    def add_model(self) -> dict:
        """A new, empty model at the end. It has an id and nothing else, so its problems say what
        it still needs."""
        model = {"id": self.unique_id("new-model")}
        self.models.append(model)
        self._changed()
        return model

    def duplicate(self, index: int) -> dict:
        """A copy of a model right under it, with an id of its own."""
        source = self.models[index]
        model = copy.deepcopy(source)
        base = str(source.get("id") or "model")[:88]
        model["id"] = self.unique_id(f"{base}-copy")
        self.models.insert(index + 1, model)
        self._changed()
        return model

    def remove(self, index: int) -> dict:
        model = self.models.pop(index)
        self._changed()
        return model

    def move(self, index: int, delta: int) -> int:
        """Move a model up (-1) or down (+1). Returns where it is now."""
        target = index + delta
        if not 0 <= target < len(self.models) or target == index:
            return index
        self.models.insert(target, self.models.pop(index))
        self._changed()
        return target

    def index_of(self, model: dict) -> int:
        for n, candidate in enumerate(self.models):
            if candidate is model:
                return n
        return -1

    def original_id(self, model: dict) -> str:
        """The id the model had when the file was opened, "" for a model added since."""
        found = self._original_ids.get(id(model))
        return found[1] if found is not None and found[0] is model else ""

    # --- the fields ---------------------------------------------------------------------------
    def get(self, model: dict, path: str):
        """The value at a dotted path ("id", "match.name", "description.best_for"). A text field
        that is not set reads "", a list field []."""
        value = model
        for key in path.split("."):
            value = value.get(key) if isinstance(value, dict) else None
        if path in LIST_FIELDS:
            return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []
        return "" if value is None else value

    def set(self, model: dict, path: str, value) -> bool:
        """Write a text or list field. An empty value takes the key out, and a group (match,
        maintainer, description, install) left empty goes with it, so the saved
        file carries no empty shells. A licence name or link goes through ``set_license``: an
        empty licence is a statement only ``set_license_state`` makes. Returns whether anything
        changed."""
        if path in LIST_FIELDS:
            value = [line.strip() for line in value if isinstance(line, str) and line.strip()]
        elif isinstance(value, str):
            value = value.strip()
        if path == "license.name":
            return self.set_license(model, value, str(self.get(model, "license.url")))
        if path == "license.url":
            return self.set_license(model, str(self.get(model, "license.name")), value)
        before = copy.deepcopy(model)
        keys = path.split(".")
        if len(keys) == 1:
            if value in ("", []) and keys[0] != "id":
                model.pop(keys[0], None)
            else:
                model[keys[0]] = value
        else:
            group, key = keys
            owner = model.get(group)
            if not isinstance(owner, dict):
                owner = {}
            if value in ("", []):
                owner.pop(key, None)
            else:
                owner[key] = value
            if owner:
                model[group] = owner
            else:
                model.pop(group, None)
        if model == before:
            return False
        self._changed()
        return True

    def license_state(self, model: dict) -> str:
        declared = MC.ModelMeta(model).license_declared
        return LICENSE_NAMED if declared else (LICENSE_NONE if declared is False else LICENSE_UNKNOWN)

    def set_license_state(self, model: dict, state: str) -> bool:
        """``LICENSE_NONE`` records that the publisher declared no licence (an empty name and
        link). ``LICENSE_UNKNOWN`` takes the licence out: nothing is recorded."""
        before = copy.deepcopy(model.get("license"))
        if state == LICENSE_NONE:
            model["license"] = {"name": "", "url": ""}
        elif state == LICENSE_UNKNOWN:
            model.pop("license", None)
        if model.get("license") == before:
            return False
        self._changed()
        return True

    def set_license(self, model: dict, name: str, url: str) -> bool:
        """A named licence and its link. Both empty takes the licence out (nothing recorded)."""
        name, url = name.strip(), url.strip()
        before = copy.deepcopy(model.get("license"))
        if name or url:
            model["license"] = {"name": name, "url": url}
        else:
            model.pop("license", None)
        if model.get("license") == before:
            return False
        self._changed()
        return True

    def get_json(self, model: dict, path: str) -> str:
        """``install.params`` or ``capabilities`` as the JSON text the form shows ("" when not set)."""
        value = self.get(model, path)
        return "" if value in ("", None) else json.dumps(value, indent=2, ensure_ascii=False)

    def set_json(self, model: dict, path: str, text: str) -> str:
        """Write ``install.params`` or ``capabilities`` from JSON text. Returns "" when it was
        taken (empty text takes the key out), else why not: the document is then left alone."""
        text = text.strip()
        if not text:
            value = ""
        else:
            try:
                value = json.loads(text)
            except ValueError as e:
                where = f" (line {e.lineno}, column {e.colno})" if isinstance(e, json.JSONDecodeError) else ""
                return f"This is not valid JSON{where}."
            if not isinstance(value, dict):
                return 'This must be a JSON object: it starts with { and ends with }.'
        self.set(model, path, value)
        return ""

    # --- the download files -------------------------------------------------------------------
    def files(self, model: dict) -> list[dict]:
        download = model.get("download")
        files = download.get("files") if isinstance(download, dict) else None
        return [f for f in files if isinstance(f, dict)] if isinstance(files, list) else []

    def _download(self, model: dict) -> dict:
        download = model.get("download")
        if not isinstance(download, dict):
            download = {"arch": "", "files": []}
            model["download"] = download
        if not isinstance(download.get("files"), list):
            download["files"] = []
        download["files"][:] = [f for f in download["files"] if isinstance(f, dict)]
        return download

    def set_download_arch(self, model: dict, arch: str) -> bool:
        arch = arch.strip()
        download = model.get("download")
        if not isinstance(download, dict):
            if not arch:
                return False
            download = self._download(model)
        if download.get("arch") == arch:
            return False
        download["arch"] = arch
        if not arch and not download.get("files"):
            model.pop("download", None)
        self._changed()
        return True

    def add_file(self, model: dict, name: str = "", url: str = "", kind: str = "model") -> dict:
        item = {"name": name, "url": url, "kind": kind}
        self._download(model)["files"].append(item)
        self._changed()
        return item

    def remove_file(self, model: dict, row: int) -> None:
        download = self._download(model)
        del download["files"][row]
        if not download["files"] and not download.get("arch"):
            model.pop("download", None)
        self._changed()

    def set_file(self, model: dict, row: int, key: str, value) -> bool:
        """Write one cell of a download file. An empty sha256 or size takes the key out. A size
        that is not a whole number is kept as typed, so the problems panel can say so."""
        item = self._download(model)["files"][row]
        if isinstance(value, str):
            value = value.strip()
        if key == "sha256" and isinstance(value, str):
            value = value.lower()
        if key == "size" and isinstance(value, str) and value.replace(",", "").replace(" ", "").isdigit():
            value = int(value.replace(",", "").replace(" ", ""))
        before = dict(item)
        if key in ("sha256", "size") and value in ("", None):
            item.pop(key, None)
        else:
            item[key] = value
        if item == before:
            return False
        self._changed()
        return True

    # --- help with filling in -----------------------------------------------------------------
    def fill_from_url(self, model: dict) -> bool:
        """Fill the maintainer (the repository and its page) from the address of the model's
        first download file, or its model link, or its source link. Only what the address itself
        says: an author and a licence are never guessed. False when no address names a
        Hugging Face or GitHub repository."""
        urls = [f.get("url") for f in self.files(model) if f.get("kind", "model") == "model"]
        urls += [f.get("url") for f in self.files(model)] + [model.get("model_url"), model.get("source_url")]
        for url in urls:
            if not isinstance(url, str) or MC.check_url(url):
                continue
            repository = MC.repository_of(url)
            if not repository:
                continue
            site = "https://huggingface.co/" if "huggingface.co" in url.split("/")[2].lower() else "https://github.com/"
            changed = self.set(model, "maintainer.repository", repository)
            changed = self.set(model, "maintainer.url", site + repository) or changed
            return True
        return False

    def apply_description(self, model: dict, item: dict) -> None:
        """Lay one curated description over a model: its description (the parts that have text),
        its tier and its model type, the "instrumental" category when the model has none, and the
        author the curated file names when the model has none. What ``apply_curated.py`` does."""
        description = {k: v for k, v in item["description"].items() if v}
        model["description"] = copy.deepcopy(description)
        for key in ("tier", "model_type"):
            if isinstance(item.get(key), str) and item[key]:
                model[key] = item[key]
        if not model.get("categories"):
            model["categories"] = [U.INSTRUMENTAL]
        if not model.get("author") and isinstance(item.get("author"), str) and item["author"]:
            model["author"] = item["author"]
        self._changed()

    # --- the problems -------------------------------------------------------------------------
    @staticmethod
    def label_of(model: dict, index: int) -> str:
        return model["id"] if isinstance(model.get("id"), str) and model["id"] else f"entry {index + 1}"

    def problems(self) -> list[Problem]:
        """Every problem of the document, in the order of its models: what ``validate_document``
        says (UVR leaves such an entry out), then the editor's own checks."""
        models = self.models
        found: list[list[Problem]] = [[] for _ in models]
        good, texts = MC.validate_document(self.document)
        good_ids = {id(m) for m in good}
        position = 0
        for n, model in enumerate(models):
            if id(model) in good_ids:
                continue
            # validate_document gives a refused model every sentence of validate_model, or the one
            # sentence of its own duplicate check
            count = len(MC.validate_model(model)) or 1
            prefix = f"{self.label_of(model, n)}: "
            for text in texts[position:position + count]:
                text = text[len(prefix):] if text.startswith(prefix) else text
                if text not in _SCHEMA_DUPLICATES:
                    found[n].append(Problem(n, self.label_of(model, n), text))
            position += count

        by_id: dict[str, list[int]] = {}
        by_match: dict[tuple, list[int]] = {}
        for n, model in enumerate(models):
            if isinstance(model.get("id"), str) and model["id"]:
                by_id.setdefault(model["id"], []).append(n)
            match = model.get("match")
            if isinstance(match, dict) and isinstance(match.get("name"), str) and match["name"]:
                by_match.setdefault((match.get("arch") or "", match["name"]), []).append(n)

        for n, model in enumerate(models):
            label = self.label_of(model, n)

            def add(text: str, warning: bool = False) -> None:
                found[n].append(Problem(n, label, text, warning))

            same = [i for i in by_id.get(model.get("id") if isinstance(model.get("id"), str) else "", []) if i != n]
            if same:
                add(f'the id "{model["id"]}" is also the id of model {", ".join(str(i + 1) for i in same)} in the list: every id must be used once')
            match = model.get("match")
            if isinstance(match, dict) and isinstance(match.get("name"), str) and match["name"]:
                same = [i for i in by_match[(match.get("arch") or "", match["name"])] if i != n]
                if same:
                    others = ", ".join(self.label_of(models[i], i) for i in same)
                    add(f'"{match["name"]}" of the download lists is also described by {others}: one model, one entry')
                if not isinstance(model.get("download"), dict) and not in_download_lists(match.get("arch") or "", match["name"]):
                    add(f'the download lists bundled with UVR have no {match.get("arch") or "model"} entry named "{match["name"]}": '
                        "choose it with Choose..., or give the model its own download", warning=True)
            files = self.files(model)
            if files and not any(f.get("kind", "model") == "model" for f in files):
                add("the download lists a config file but no model file")
            description = model.get("description")
            if isinstance(description, dict) and description.get("workflow") and not description.get("best_for"):
                add("the description has a workflow but no Best for line, which is what the Download Center shows first", warning=True)
            licence = model.get("license")
            if isinstance(licence, dict) and licence.get("url") and not licence.get("name"):
                add("the licence has a link but no name, so it reads as: the publisher declared no licence", warning=True)
            categories = model.get("categories")
            if isinstance(categories, list):
                unknown = [v for v in categories if isinstance(v, str) and v not in U.USE_CASES]
                if unknown:
                    add(f"UVR does not know the category {', '.join(unknown)} (it knows {', '.join(U.USE_CASES)})", warning=True)
            install = model.get("install")
            if isinstance(install, dict) and isinstance(install.get("config"), str) and install["config"] and files:
                listed = install["config"].lower() in [str(f.get("name") or "").lower() for f in files]
                if not listed and not (BUNDLED_CONFIGS / Path(install["config"]).name).is_file():
                    add(f'install.config names {install["config"]}, which is neither one of the download files nor a config '
                        "bundled with UVR (uvr6/data/mdx_c_configs)", warning=True)
            original = self.original_id(model)
            if original and model.get("id") != original:
                add(f'the id was "{original}" when the file was opened. Changing a published id breaks the link to what users '
                    f'already have: change it back to "{original}" unless this model was never published', warning=True)
        return [problem for group in found for problem in group]

    def problems_of(self, model: dict, problems: list[Problem] | None = None) -> list[Problem]:
        index = self.index_of(model)
        return [p for p in (self.problems() if problems is None else problems) if p.index == index]

    # --- what the Download Center will show -----------------------------------------------------
    def download_center_entry(self, model: dict):
        """The ``CatalogEntry`` the Download Center would hold for this model: its own download
        through the parser of the download lists, or the entry of the bundled download lists it
        matches, with the model laid over it by ``apply_model_catalog`` as the application does."""
        from uvr6.models import catalog as cat
        from uvr6.paths import AppPaths

        entry = None
        try:
            if isinstance(model.get("download"), dict):
                parsed = cat.parse_download_checks(MC.download_lists([model]), AppPaths())
                entry = parsed.entries[0] if parsed.entries else None
            if entry is None and isinstance(model.get("match"), dict):
                match = model["match"]
                found = bundled_download_catalog().find_by_name(str(match.get("name") or ""), match.get("arch") or None)
                entry = replace(found) if found is not None else None
            if entry is not None:
                cat.apply_model_catalog(cat.Catalog(entries=[entry]), [model])
                entry.meta = MC.ModelMeta(model)
        except Exception:  # noqa: BLE001 (a half typed entry: the plain entry below still previews its texts)
            entry = None
        if entry is None:
            download = model.get("download") if isinstance(model.get("download"), dict) else {}
            match = model.get("match") if isinstance(model.get("match"), dict) else {}
            arch = str(match.get("arch") or download.get("arch") or "")
            name = MC.entry_name(model)
            entry = cat.CatalogEntry(arch=arch, name=name, family=cat.family_label(name, arch), files=[], meta=MC.ModelMeta(model))
        return entry

    def download_center_preview(self, model: dict) -> dict:
        """The strings of the model's row in the Download Center: ``model`` (the entry's name after
        its first colon), ``network`` (the catalog's, else the family
        the application works out), ``model_type`` (empty when none is recorded) and ``maintainer`` ("N/A" when there is none),
        ``license`` ("N/A" when no licence is named, the table's red tag)
        and ``hover`` (the Best for line and the short description). ``in_lists`` says whether a
        ``match`` was found in the bundled download lists."""
        from uvr6.models import families as F

        entry = self.download_center_entry(model)
        network = entry.network_name
        if not network and entry.arch:
            try:
                network = F.catalog_family(entry).name
            except Exception:  # noqa: BLE001
                network = ""
        lines = []
        if entry.meta.best_for:
            lines.append(f"Best for: {entry.meta.best_for}")
        if entry.meta.short:
            lines.append(entry.meta.short)
        in_lists = True
        match = model.get("match")
        if isinstance(match, dict) and not isinstance(model.get("download"), dict):
            in_lists = in_download_lists(str(match.get("arch") or ""), str(match.get("name") or ""))
        return {
            "model": entry.display_name,
            "network": network or MC.NOT_AVAILABLE,
            "model_type": entry.model_type,              # the table leaves the cell empty when none is recorded
            "maintainer": entry.repository or MC.NOT_AVAILABLE,
            "license": entry.license_name or MC.NOT_AVAILABLE,       # the table's red N/A tag
            "hover": "\n".join(lines),
            "in_lists": in_lists,
        }
