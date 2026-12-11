"""Model use cases: what a model is meant to help produce.

An architecture (``uvr6.models.families``) says what a model technically
is: VR, MDX-Net, a Roformer, Demucs. A use case says what it is for:
vocals, an instrumental, a karaoke track, the stems of a band, a cleanup
(reverb, echo, noise, crowd), a restoration. The two are kept apart, a
model may have more than one use case, and a model whose purpose is not
known has none: nothing here reads a file name for words like "vocal" or
"inst". The one source of truth is the curated table shipped with UVR,
``uvr6/data/model_use_cases.json`` (a user's own copy in the user data
folder adds to it), with the catalog's own metadata as the second word:
the hash tables say ``primary_stem`` and ``is_karaoke`` for the models
they know, a model's yaml config says how many stems it makes, and an
Apollo model restores by definition. The Separation picker, the Ensemble
list, the Download Center, the tooltips and the help all ask this module,
so a model reads the same everywhere.

The keys are internal and never translated; the labels shown to the user
go through the translation system where they are shown.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Mapping
from pathlib import Path

from uvr6 import constants as c
from uvr6.translate import tr_noop

log =logging.getLogger(__name__)

VOCAL = "vocal"
INSTRUMENTAL = "instrumental"
KARAOKE = "karaoke"
FULL_BAND = "full_band"
CLEANUP = "cleanup"
RESTORE = "restore"
USE_CASES = (VOCAL, INSTRUMENTAL, KARAOKE, FULL_BAND, CLEANUP, RESTORE)

# the user facing labels (translated where they are shown): what a model is Best For. The keys are
# the internal names and never change (a table, a preset, a favorite refers to them). A label may
# differ from its key (FULL_BAND reads "Multi-Stem", CLEANUP reads "Specialty").
LABELS = {
    VOCAL: "Vocals",
    INSTRUMENTAL: "Instrumental",
    KARAOKE: "Karaoke",
    FULL_BAND: "Multi-Stem",
    CLEANUP: "Specialty",
    RESTORE: "Restoration",
}
DESCRIPTIONS = {
    VOCAL: "Best for pulling the vocals out of a song.",
    INSTRUMENTAL: "Best for a clean instrumental with the vocals taken out.",
    KARAOKE: "Takes the lead vocal out and keeps the backing vocals with the music.",
    FULL_BAND: "Separates several stems at once: drums, bass, other, and more for some models.",
    CLEANUP: "A special job: reverb, echo, noise or crowd taken out of a track or a stem.",
    RESTORE: "Restores a damaged or band limited track.",
}
ALL_USE_CASES = ""          # the filter value that shows every model
ALL_LABEL = "All Purposes"  # what that filter is called in the picker's menu (it says what "all" is)

BUNDLED_FILE = "model_use_cases.json"
USER_FILE = "model_use_cases.json"

# the curated metadata the hash tables carry: a primary stem names what the model is for
_PRIMARY_STEM_USE = {
    "vocals": VOCAL,
    "instrumental": INSTRUMENTAL,
    "drums": FULL_BAND,
    "bass": FULL_BAND,
    "other": FULL_BAND,
    "guitar": FULL_BAND,
    "piano": FULL_BAND,
    "no reverb": CLEANUP,
    "reverb": CLEANUP,
    "no echo": CLEANUP,
    "echo": CLEANUP,
    "noise": CLEANUP,
    "no noise": CLEANUP,
    "no crowd": CLEANUP,
    "crowd": CLEANUP,
    "dry": CLEANUP,
}


def _norm(name: str) -> str:
    """A key as the table is looked up: the file name without its folder, case folded."""
    return os.path.basename(str(name or "")).strip().lower()


def _stem_key(name: str) -> str:
    """The same without an extension, with underscores and dashes read as spaces, so a display
    name ("Kim Vocal 2") matches its file name ("Kim_Vocal_2.onnx"). This is matching one name of
    a model to another name of the same model, not reading a purpose into it."""
    base = _norm(name)
    root, ext = os.path.splitext(base)
    if ext not in (".pth", ".onnx", ".ckpt", ".th", ".yaml", ".yml", ".gz"):
        root = base
    return " ".join(root.replace("_", " ").replace("-", " ").split())


class UseCaseTable:
    """The curated table, loaded once, asked many times (safe from any thread)."""

    def __init__(self, bundled: str | os.PathLike | None = None, user: str | os.PathLike | None = None):
        self._bundled = Path(bundled) if bundled else Path(__file__).resolve().parent.parent / "data" / BUNDLED_FILE
        self._user = Path(user) if user else None
        self._lock = threading.Lock()
        self._by_name: dict[str, tuple[str, ...]] = {}
        self._by_stem: dict[str, tuple[str, ...]] = {}
        self.loaded = False

    # --- the table --------------------------------------------------------------------------------
    def _load(self) -> None:
        with self._lock:
            if self.loaded:
                return
            for path in (self._bundled, self._user):
                if path is None or not path.is_file():
                    continue
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as e:
                    log.warning("could not read the model use cases in %s: %s", path, e)
                    continue
                models = data.get("models", {}) if isinstance(data, Mapping) else {}
                for name, uses in models.items():
                    cleaned = tuple(u for u in (str(x).strip().lower() for x in (uses or [])) if u in USE_CASES)
                    self._by_name[_norm(name)] = cleaned
                    self._by_stem[_stem_key(name)] = cleaned
            self.loaded = True

    def reload(self) -> None:
        with self._lock:
            self.loaded = False
            self._by_name.clear()
            self._by_stem.clear()
        self._load()

    def lookup(self, *names: str) -> tuple[str, ...] | None:
        """The curated use cases for the first of ``names`` the table knows, None when it knows none
        of them (an empty tuple is a model the table lists as having no use case on purpose)."""
        self._load()
        for name in names:
            if not name:
                continue
            found = self._by_name.get(_norm(name))
            if found is None:
                found = self._by_stem.get(_stem_key(name))
            if found is not None:
                return found
        return None

    # --- the answer -------------------------------------------------------------------------------
    def for_model(self, arch: str, names: tuple[str, ...] | list[str], record: Mapping | None = None,
                  config_model: Mapping | None = None, config_training: Mapping | None = None) -> tuple[str, ...]:
        """The use cases of one model: the curated table first, then what the catalog's own
        metadata says (``record`` is the hash table's entry, ``config_training`` the yaml's training
        section), then nothing. Never a guess from the name."""
        found = self.lookup(*names)
        if found is not None:
            return found
        return derive_use_cases(arch, record, config_model, config_training)


def derive_use_cases(arch: str, record: Mapping | None = None, config_model: Mapping | None = None,
                     config_training: Mapping | None = None) -> tuple[str, ...]:
    """What the curated metadata of a model says about its purpose, without the table:
    ``is_karaoke`` and ``primary_stem`` from the hash tables, the stems of a yaml config, the
    Apollo architecture. An empty tuple when it says nothing."""
    if arch == c.APOLLO_TYPE:
        return (RESTORE,)
    uses: list[str] = []
    if isinstance(record, Mapping):
        if record.get("is_karaoke"):
            uses.append(KARAOKE)
        primary = str(record.get("primary_stem") or "").strip().lower()
        use = _PRIMARY_STEM_USE.get(primary)
        if use and use not in uses and not (use in (VOCAL, INSTRUMENTAL) and KARAOKE in uses):
            uses.append(use)
    if not uses and isinstance(config_training, Mapping):
        instruments = config_training.get("instruments")
        target = str(config_training.get("target_instrument") or "").strip().lower()
        if isinstance(instruments, (list, tuple)) and len(instruments) >= 3:
            uses.append(FULL_BAND)
        elif target in ("vocals", "vocal"):
            uses.append(VOCAL)
        elif target in ("other", "instrumental", "instrum", "inst"):
            uses.append(INSTRUMENTAL)
    return tuple(uses)


def label(use_case: str) -> str:
    """The untranslated label of a use case key ('' for an unknown key)."""
    return LABELS.get(use_case, "")


def labels(use_cases, translate=None) -> list[str]:
    """The labels of some use cases, in the canonical order, through ``translate`` when given."""
    ordered = [u for u in USE_CASES if u in set(use_cases)]
    return [translate(LABELS[u]) if translate else LABELS[u] for u in ordered]


def describe(use_cases, translate=None) -> str:
    """One short line for a tooltip: 'Best for: Vocals, Instrumental' ('' when unclassified)."""
    names = labels(use_cases, translate)
    if not names:
        return ""
    head = translate(tr_noop("Best for")) if translate else "Best for"
    return f"{head}: {', '.join(names)}"


def matches(use_cases, wanted: str) -> bool:
    """Whether a model with ``use_cases`` belongs under the filter ``wanted`` ('' is every model)."""
    return not wanted or wanted in tuple(use_cases)


_default: UseCaseTable | None = None


def table(user_data_dir: str | os.PathLike | None = None) -> UseCaseTable:
    """The process wide table (the bundled file, plus the user's own copy when a user folder is given)."""
    global _default
    if _default is None:
        user = Path(user_data_dir) / USER_FILE if user_data_dir else None
        _default = UseCaseTable(user=user)
    return _default


__all__ = ["VOCAL", "INSTRUMENTAL", "KARAOKE", "FULL_BAND", "CLEANUP", "RESTORE", "USE_CASES", "LABELS",
           "DESCRIPTIONS", "ALL_USE_CASES", "ALL_LABEL", "UseCaseTable", "derive_use_cases", "label", "labels", "describe",
           "matches", "table"]
