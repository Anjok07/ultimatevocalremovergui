"""The model card, ``uvr.json``: the strict reader of the file a model developer puts beside a model
so UVR6 can install it from a Hugging Face link.

The format is ``Model_Cards/UVR_JSON_SPEC.md``, version 1. In short: a small closed JSON object that
lists the files of one or more models (bare names, sizes, SHA-256), the network of each model and
the few settings the Manual tab stores. Nothing in a card is ever run, evaluated, imported or shown
as markup. Every key UVR does not know, every wrong type, every number out of range and every name
that is not a plain file name refuses the whole card with one plain sentence (``CardRefused``).

The card is a claim, not a proof. This module only judges the text. The files are checked against
the card after the download, and read by the installer's own inspection, by the code that fetches
them (not here).

No Qt, no torch, no network here. The network names, the variant names, the VR parameter files and
the stem list come from UVR6's own tables (``uvr_tables``), read when a card is parsed. A caller
that has no UVR6 tree (the standalone builder) hands its own ``Tables`` to ``parse_card``.

These rules are built in:

* ``name`` and ``author`` may not say "official", "verified" or the UVR author's handle, in any case and with
  lookalike tricks. "UVR" is allowed.
* a card may set a sample rate for a config driven model, within 8,000 to 192,000.
* only the config driven networks install from a card. Every network of the spec
  is still read and checked. ``INSTALLABLE_GROUPS`` is the one place that decides.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from uvr6.translate import tr, tr_noop

CARD_NAME = "uvr.json"
VERSION = 1

# --- the limits of version 1. They never rise within it ----------------------------------------------
MAX_CARD_BYTES = 65_536
MAX_DEPTH = 5
MAX_NUMBER_CHARS = 20
MAX_MODELS = 16
MAX_FILES = 10
MAX_STEMS = 16
MAX_COMPANIONS = 8
MIN_MODEL_BYTES = 1_024
MAX_MODEL_BYTES = 8 * 1024 ** 3           # 8 GiB, a model or a companion file
MAX_CONFIG_BYTES = 256 * 1024             # 256 KiB, a config (and a Demucs bag's yaml)
MAX_TOTAL_BYTES = 16 * 1024 ** 3          # 16 GiB, all files of one model
MIN_SAMPLE_RATE = 8_000
MAX_SAMPLE_RATE = 192_000
DEFAULT_SAMPLE_RATE = 44_100
MAX_LINK_CHARS = 300
MAX_COMBINING_RUN = 3                     # marks in a row on one letter (Vietnamese and Thai need two)

TEXT_LIMITS = {"name": 80, "author": 80, "license": 60, "made_with": 60}

TOP_KEYS = ("uvr_json", "made_with", "models")
TOP_REQUIRED = ("uvr_json", "models")
MODEL_KEYS = ("id", "name", "author", "license", "network", "variant", "settings", "stems", "sample_rate",
              "files", "links", "requires_pack")
MODEL_REQUIRED = ("id", "name", "author", "license", "network", "settings", "files")
FILE_KEYS = ("name", "role", "size", "sha256")
LINK_KEYS = ("model_page", "source", "license")
ROLES = ("model", "config", "companion")

LINK_HOSTS = ("huggingface.co", "github.com", "arxiv.org", "zenodo.org", "creativecommons.org", "opensource.org",
              "spdx.org", "choosealicense.com")

MODEL_ID = re.compile(r"[a-z0-9][a-z0-9._-]{1,63}")
VARIANT_NAME = re.compile(r"[a-z][a-z0-9_]{1,47}")
PACK_ID = re.compile(r"[a-z][a-z0-9_]{1,39}")                   # the pack loader's id (packs.manifest.PACK_ID)
NETWORK_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ()._+\-]{0,47}")  # the pack loader's kind name
STEM_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,39}")
CUSTOM_STEM = re.compile(r"(No )?[a-zA-Z]+( [a-zA-Z]+){0,2}")    # UVR5's REG_INPUT_STEM_NAME
VR_PARAM_NAME = re.compile(r"[A-Za-z0-9_]{1,48}")
SHA256_TEXT = re.compile(r"[0-9a-f]{64}")
FILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._() -]{0,119}")
INT_TEXT = re.compile(r"-?(0|[1-9][0-9]*)")
FLOAT_TEXT = re.compile(r"-?(0|[1-9][0-9]*)\.[0-9]+")
SETTING_KEY = re.compile(r"[a-z][a-z0-9_]{0,47}")
LINK_HOST_TEXT = re.compile(r"[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?(\.[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?)+")

# Windows device names (catalog._safe_name's list): "con.ckpt" opens the console, not a file
DEVICE_NAMES = frozenset({"con", "prn", "aux", "nul"} | {f"com{n}" for n in range(1, 10)}
                         | {f"lpt{n}" for n in range(1, 10)})
# endings UVR's own code gives its working files: a card file may never be mistaken for one
WORKING_SUFFIXES = (".part", ".uvr6-installing", ".uvralias", ".uvrpack")

# --- the networks: how UVR groups them, and which groups install from a card today --------------------
GROUP_VR = "vr"
GROUP_VR6 = "vr6"
GROUP_MDX = "mdx"
GROUP_CONFIG = "config"                   # the yaml driven networks: MDX23C, the Roformers, SCNet, Bandit, community kinds
GROUP_DEMUCS = "demucs"
GROUP_APOLLO = "apollo"
GROUP_MANUAL = "manual_only"              # the Audio Tools models (MedleyVox, UniverSR, ...): not in card version 1

# The one place that decides what installs from a card (the config driven
# networks). Every group is still read and checked.
INSTALLABLE_GROUPS = frozenset({GROUP_CONFIG})

# one plain sentence for a model that is fine but does not install from a card yet
LATER_REASONS = {
    GROUP_VR: tr_noop("VR and MDX-Net cards come in the next UVR update. Use the Manual tab for now."),
    GROUP_VR6: tr_noop("VR and MDX-Net cards come in the next UVR update. Use the Manual tab for now."),
    GROUP_MDX: tr_noop("VR and MDX-Net cards come in the next UVR update. Use the Manual tab for now."),
    GROUP_DEMUCS: tr_noop("Demucs and Apollo cards come in the next UVR update. Use the Manual tab for now."),
    GROUP_APOLLO: tr_noop("Demucs and Apollo cards come in the next UVR update. Use the Manual tab for now."),
}

MODEL_EXTENSIONS = {
    GROUP_VR: (".pth",),
    GROUP_VR6: (".pth",),
    GROUP_CONFIG: (".ckpt", ".chpt", ".pth", ".safetensors"),
    GROUP_DEMUCS: (".yaml", ".th", ".gz", ".ckpt"),
    GROUP_APOLLO: (".ckpt", ".bin"),
}
MDX_EXTENSIONS = {"MDX-Net": (".onnx",), "MDX-Net (checkpoint)": (".ckpt",)}
CONFIG_EXTENSIONS = (".yaml", ".yml")
COMPANION_EXTENSIONS = (".th",)
# a network this UVR does not know: only what some network of version 1 could list
ANY_MODEL_EXTENSIONS = (".pth", ".onnx", ".ckpt", ".chpt", ".safetensors", ".yaml", ".th", ".gz", ".bin")
ANY_CONFIG_EXTENSIONS = (".yaml", ".yml", ".json")

# the settings each group takes (spec 6.2 to 6.5). Anything else is a mismatch.
FLAG_KEYS = ("is_karaoke", "is_bv_model", "is_bv_model_rebalanced")
SETTING_KEYS = {
    GROUP_VR: (("vr_model_param", "primary_stem"), ("nout", "nout_lstm") + FLAG_KEYS),
    GROUP_VR6: (("primary_stem", "vr6_hop_length", "vr6_sample_rate"), FLAG_KEYS),
    GROUP_MDX: (("compensate", "mdx_dim_f_set", "mdx_dim_t_set", "mdx_n_fft_scale_set", "primary_stem"), FLAG_KEYS),
    GROUP_CONFIG: ((), ("is_karaoke",)),
    GROUP_DEMUCS: ((), ()),
    GROUP_APOLLO: ((), ()),
}
BALANCE_VALUES = (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)     # constants.BALANCE_VALUES

# One plain sentence per reason a card is refused. Translated where it is shown (tr_noop marks it).
REASONS = {
    "too_big": tr_noop("The model card is far larger than a card is, so UVR did not read it."),
    "not_text": tr_noop("The model card is not plain text."),
    "not_json": tr_noop("The model card is not written the way UVR expects."),
    "duplicate_key": tr_noop("The model card says the same thing twice in two ways, so UVR did not use it."),
    "bad_number": tr_noop("The model card holds a number UVR does not accept."),
    "too_deep": tr_noop("The model card is not in the form UVR knows."),
    "newer_card": tr_noop("This model card was made for a newer UVR. Update UVR, or use the Manual tab."),
    "unknown_key": tr_noop("The model card holds something UVR does not know, so UVR did not use it."),
    "missing_key": tr_noop("The model card is missing something every card needs."),
    "wrong_type": tr_noop("The model card is not in the form UVR knows."),
    "out_of_range": tr_noop("The model card gives a setting a value no model has."),
    "bad_text": tr_noop("The model card holds text with characters UVR does not accept in a name."),
    "reserved_word": tr_noop("The model card's name or author uses a word a community card can't use, "
                             "such as official or verified."),
    "bad_file_name": tr_noop("The model card lists a file with a name UVR does not accept."),
    "bad_extension": tr_noop("The model card lists a file that is not a model or a config."),
    "too_many_files": tr_noop("The model card lists more files than a model has."),
    "file_too_big": tr_noop("The model card lists a file far larger than any model UVR runs."),
    "total_too_big": tr_noop("The model is far larger than any model UVR runs."),
    "bad_hash": tr_noop("The model card gives a checksum that is not a SHA-256."),
    "bad_roles": tr_noop("The model card does not list the files this kind of model needs."),
    "bad_link": tr_noop("The model card holds a link UVR does not accept."),
    "bad_pack_name": tr_noop("The model card names a network pack in a way UVR does not accept."),
    "settings_mismatch": tr_noop("The model card's settings are not the ones this kind of model takes."),
}

# For one model of a card that is otherwise fine: the other models stay installable.
MODEL_REASONS = {
    "unknown_network": tr_noop("This model uses a network this UVR does not have. Update UVR and try again."),
    "needs_pack": tr_noop("This model needs a network pack."),
    "manual_only": tr_noop("This kind of model installs from the Manual tab."),
}

# After the download, from the files themselves (for the code that fetches and installs).
INSTALL_REASONS = {
    "file_changed": tr_noop("A file is not the one the model card lists, so UVR did not install it. "
                            "The page may have changed. Try again."),
    "card_disagrees": tr_noop("The model card and the model do not agree, so UVR did not install it."),
}


class CardRefused(Exception):
    """A card UVR will not use. ``reason`` is the one line for the user (English, translate it where
    it is shown, or read ``message``), ``code`` the short stable name of the reason (for
    the log), ``detail`` what exactly was found, for the log only (escaped, never card text as is)."""

    def __init__(self, code: str, detail: str = ""):
        self.code = code if code in REASONS else "wrong_type"
        self.reason = REASONS[self.code]
        self.detail = detail
        super().__init__(self.reason)

    @property
    def message(self) -> str:
        return tr(self.reason)


# ==================================================================================================
# UVR6's own tables
# ==================================================================================================
@dataclass(frozen=True)
class Tables:
    """What a card is checked against. ``groups``: network name -> group. ``community``: the
    networks that may name a variant. ``variants``: variant name -> its network. ``vr_params``: the
    VR parameter files UVR ships. ``stems``: UVR's stem list."""

    groups: dict
    community: frozenset
    variants: dict
    vr_params: frozenset
    stems: tuple


def vr_params_dir() -> Path:
    """The folder of the VR parameter files this UVR ships (``AppPaths.vr_modelparams_dir``)."""
    return Path(__file__).resolve().parent.parent / "archs" / "vr_network" / "modelparams"


def uvr_tables() -> Tables:
    """The tables of the running UVR6, read when asked: the installer's kinds (``installer.KINDS``),
    the community kinds and variants (``inference.variants``), the shipped VR parameter files (the
    list the Model Settings window offers) and the stem list (``constants.STEM_SET_MENU``)."""
    from uvr6 import constants as c
    from uvr6.inference import variants as V
    from uvr6.models import installer as I

    community = frozenset(V.community_kinds())
    groups = {}
    for kind, spec in I.KINDS.items():
        if kind == I.KIND_VR:
            groups[kind] = GROUP_VR
        elif kind == I.KIND_VR6:
            groups[kind] = GROUP_VR6
        elif kind in (I.KIND_MDX_NET, I.KIND_MDX_NET_CKPT):
            groups[kind] = GROUP_MDX
        elif spec.config == I.CONFIG_MDX_C:
            groups[kind] = GROUP_CONFIG
        elif kind == I.KIND_DEMUCS:
            groups[kind] = GROUP_DEMUCS
        elif kind == I.KIND_APOLLO:
            groups[kind] = GROUP_APOLLO
        else:
            groups[kind] = GROUP_MANUAL
    for kind in community:
        groups.setdefault(kind, GROUP_CONFIG)       # a pack's kind the installer has not listed yet
    variants = {v.name: v.install_kind for v in V.catalog() if not v.legacy}
    vr_params = frozenset(p.stem for p in vr_params_dir().glob("*.json"))
    return Tables(groups=groups, community=community, variants=variants, vr_params=vr_params,
                  stems=tuple(c.STEM_SET_MENU))


# ==================================================================================================
# the result
# ==================================================================================================
@dataclass(frozen=True)
class CardFile:
    name: str
    role: str                     # "model", "config" or "companion"
    size: int                     # bytes, as the card states it (checked after the download)
    sha256: str                   # lower case hexadecimal, as the card states it

    @property
    def extension(self) -> str:
        return _extension(self.name)


@dataclass(frozen=True)
class CardModel:
    id: str
    name: str
    author: str
    license: str
    network: str
    variant: str | None
    settings: dict
    stems: tuple
    sample_rate: int              # 44,100 when the card leaves it out
    sample_rate_given: bool
    files: tuple
    links: dict
    requires_pack: str | None
    group: str | None             # GROUP_*, None for a network this UVR does not have
    problem: str | None = None    # a MODEL_REASONS code: this model alone cannot be installed

    @property
    def model_file(self) -> CardFile:
        return next(f for f in self.files if f.role == "model")

    @property
    def config_file(self) -> CardFile | None:
        return next((f for f in self.files if f.role == "config"), None)

    @property
    def companions(self) -> tuple:
        return tuple(f for f in self.files if f.role == "companion")

    @property
    def total_size(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def installable_now(self) -> bool:
        """Whether this UVR installs the model from its card today."""
        return self.problem is None and self.group in INSTALLABLE_GROUPS

    @property
    def reason(self) -> str:
        """"" when the model installs from its card, else the one sentence why not (English)."""
        if self.problem is not None:
            return MODEL_REASONS[self.problem]
        if self.group not in INSTALLABLE_GROUPS:
            return LATER_REASONS.get(self.group, MODEL_REASONS["manual_only"])
        return ""

    @property
    def message(self) -> str:
        return tr(self.reason) if self.reason else ""


@dataclass(frozen=True)
class Card:
    version: int
    made_with: str
    models: tuple
    sha256: str = field(default="")       # of the card's bytes, for the log

    def model(self, model_id: str) -> CardModel | None:
        return next((m for m in self.models if m.id == model_id), None)

    def model_for_file(self, file_name: str) -> CardModel | None:
        """The one model whose model file is ``file_name`` (a link that named a file), else None."""
        low = str(file_name).lower()
        found = [m for m in self.models if m.model_file.name.lower() == low]
        return found[0] if len(found) == 1 else None


# ==================================================================================================
# reading the bytes
# ==================================================================================================
def _show(value, limit: int = 60) -> str:
    """A value for the log: escaped to ASCII and cut short, so card text can never forge a line."""
    text = ascii(value)
    return text if len(text) <= limit else text[:limit] + "..."


def _pairs(pairs: list) -> dict:
    data = {}
    for key, value in pairs:
        if key in data:
            raise CardRefused("duplicate_key", f"the key {_show(key)} is given twice in one object")
        data[key] = value
    return data


def _constant(text: str):
    raise CardRefused("bad_number", f"{text} is not a number a card may hold")


def _int(text: str) -> int:
    if len(text) > MAX_NUMBER_CHARS or not INT_TEXT.fullmatch(text) or text == "-0":
        raise CardRefused("bad_number", f"the number {_show(text)} is not written as a plain whole number")
    return int(text)


def _float(text: str) -> float:
    if len(text) > MAX_NUMBER_CHARS or not FLOAT_TEXT.fullmatch(text):
        raise CardRefused("bad_number", f"the number {_show(text)} has an exponent or is too long")
    value = float(text)
    if value == 0 and text.startswith("-"):
        raise CardRefused("bad_number", f"the number {_show(text)} is a negative zero")
    return value


def _check_depth(text: str) -> None:
    """Refuse nesting deeper than MAX_DEPTH before the JSON reader recurses into it."""
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
            if depth > MAX_DEPTH:
                raise CardRefused("too_deep", f"the card nests deeper than {MAX_DEPTH} levels")
        elif ch in "]}":
            depth -= 1


def read_json(raw) -> dict:
    """The card's bytes as a JSON object, by the reading rules of spec section 2."""
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise CardRefused("not_text", f"the card arrived as {type(raw).__name__}, not as bytes")
    if len(raw) > MAX_CARD_BYTES:
        raise CardRefused("too_big", f"the card is {len(raw)} bytes, a card is at most {MAX_CARD_BYTES}")
    raw = bytes(raw)
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]                               # one byte order mark is accepted and dropped
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as e:
        raise CardRefused("not_text", f"the card is not UTF-8 (byte {e.start})") from None
    _check_depth(text)
    try:
        data = json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant, parse_int=_int,
                          parse_float=_float)
    except RecursionError:
        raise CardRefused("too_deep", "the card nests too deep to read") from None
    except ValueError as e:
        raise CardRefused("not_json", f"the card is not strict JSON ({type(e).__name__})") from None
    if not isinstance(data, dict):
        raise CardRefused("not_json", "the top of the card is not one JSON object")
    return data


# ==================================================================================================
# the checks on one value
# ==================================================================================================
def _is_int(value) -> bool:
    return type(value) is int                       # true is not 1, 1.0 is not 1


def _is_number(value) -> bool:
    return type(value) in (int, float)


def _keys(data: dict, allowed: tuple, required: tuple, where: str) -> None:
    unknown = [k for k in data if k not in allowed]
    if unknown:
        raise CardRefused("unknown_key", f"{where} holds the key {_show(unknown[0])}")
    missing = [k for k in required if k not in data]
    if missing:
        raise CardRefused("missing_key", f"{where} has no {missing[0]!r}")


def _whole(value, low: int, high: int, what: str, too_big: str = "out_of_range") -> int:
    if not _is_int(value):
        raise CardRefused("wrong_type", f"{what} is not a whole number")
    if value > high:
        raise CardRefused(too_big, f"{what} is {value}, at most {high}")
    if value < low:
        raise CardRefused("out_of_range", f"{what} is {value}, at least {low}")
    return value


def _flag(value, what: str) -> bool:
    if type(value) is not bool:
        raise CardRefused("wrong_type", f"{what} is not true or false")
    return value


# --- display text (spec section 8) ------------------------------------------------------------------
_REFUSED_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp", "Co", "Cs", "Cn"})
# letters and marks that show nothing: the Hangul fillers, the braille blank, the grapheme joiner,
# the variation selectors. Each can make two names look the same
_INVISIBLE = frozenset({0x115F, 0x1160, 0x3164, 0xFFA0, 0x2800, 0x034F} | set(range(0xFE00, 0xFE10))
                       | set(range(0xE0100, 0xE01F0)))


def _script(ch: str) -> str:
    words = unicodedata.name(ch, "").split()
    for script in ("LATIN", "CYRILLIC", "GREEK"):
        if script in words:
            return script
    return ""


def text_problem(text) -> str:
    """"" when ``text`` is display text by the rules of spec section 8 (without the length), else
    what is wrong (English, for the log)."""
    if not isinstance(text, str):
        return "not text"
    if not text:
        return "empty"
    if not unicodedata.is_normalized("NFC", text):
        return "not in normalization form NFC"
    scripts = set()
    marks = 0
    previous = ""
    for ch in text:
        category = unicodedata.category(ch)
        if category in _REFUSED_CATEGORIES:
            return f"the character U+{ord(ch):04X} ({category}) is not allowed"
        if ord(ch) in _INVISIBLE:
            return f"the invisible character U+{ord(ch):04X} is not allowed"
        if ch.isspace() and ch != " ":
            return f"the white space U+{ord(ch):04X} is not a plain space"
        if ch in "<>&":
            return "it holds < > or &"
        if category in ("Mn", "Me"):
            marks += 1
            if marks > MAX_COMBINING_RUN or previous in ("", " "):
                return "it holds combining marks on nothing or too many on one letter"
        else:
            marks = 0
        if category.startswith("L"):
            script = _script(ch)
            if script:
                scripts.add(script)
        previous = ch
    if text != text.strip(" ") or "  " in text:
        return "it starts or ends with a space, or has two in a row"
    if "LATIN" in scripts and scripts & {"CYRILLIC", "GREEK"}:
        return "it mixes Latin letters with Cyrillic or Greek ones"
    return ""


def _text(value, key: str, where: str) -> str:
    problem = text_problem(value)
    if problem == "not text":
        raise CardRefused("wrong_type", f"{where}: {key} is not text")
    if problem:
        raise CardRefused("bad_text", f"{where}: {key} {_show(value)}: {problem}")
    limit = TEXT_LIMITS[key]
    if len(value) > limit:
        raise CardRefused("bad_text", f"{where}: {key} is {len(value)} characters, at most {limit}")
    return value


# --- words a community card may not use --------------------------------------------------------------
RESERVED_WORDS = ("official", "verified", "anjok")    # "anjok" covers the handle Anjok07 in any spelling
# letters and digits that pass for the Latin letters of those words. Folded before the search, with
# case, width and accents gone, so "0FFICIAL", "Οfficial" (a Greek O), "ｖｅｒｉｆｉｅｄ" and "Anj0k07" all
# meet the same word. i and l are folded together (I, l, 1 and | look alike)
_LOOKALIKES = str.maketrans({
    "0": "o", "1": "l", "i": "l", "|": "l", "!": "l", "3": "e", "4": "a", "@": "a", "5": "s", "$": "s",
    "7": "t", "ı": "l", "ɩ": "l",
    # Cyrillic
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
    "і": "l", "ј": "j", "ѕ": "s", "ԁ": "d", "к": "k", "м": "m", "т": "t",
    "в": "b", "н": "h", "є": "e", "ґ": "r", "ф": "f", "ї": "l", "ӏ": "l",
    # Greek
    "ο": "o", "α": "a", "ε": "e", "ι": "l", "κ": "k", "ν": "v", "ρ": "p",
    "τ": "t", "υ": "u", "χ": "x", "ϲ": "c", "δ": "d", "ϝ": "f",
})


def skeleton(text: str) -> str:
    """``text`` folded for the reserved word search: case, width and accents gone, lookalikes made
    one letter, everything but ASCII letters and digits dropped (so spaces and dots cannot split a
    word)."""
    folded = unicodedata.normalize("NFKD", str(text).casefold())
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch)).translate(_LOOKALIKES)
    return "".join(ch for ch in folded if ch.isascii() and ch.isalnum())


_RESERVED_SKELETONS = tuple(skeleton(word) for word in RESERVED_WORDS)


def reserved_word(text: str) -> str:
    """The reserved word ``text`` uses, or ""."""
    folded = skeleton(text)
    for word, word_skeleton in zip(RESERVED_WORDS, _RESERVED_SKELETONS):
        if word_skeleton in folded:
            return word
    return ""


# --- file names (spec section 5) ----------------------------------------------------------------------
def _extension(name: str) -> str:
    name = str(name)
    return name[name.rfind("."):].lower() if "." in name else ""


def plain_name_problem(name) -> str:
    """"" when ``name`` is a plain ASCII name that is safe as one part of a path and of an address on
    Windows, macOS and Linux, else what is wrong. The base of the card's file name rule, also used
    for the folders of a Hugging Face link."""
    if not isinstance(name, str):
        return "not text"
    if not FILE_NAME.fullmatch(name):
        return "not plain ASCII letters, digits, dot, underscore, hyphen, round brackets and spaces"
    if ".." in name:
        return "it holds two dots in a row"
    if "  " in name:
        return "it holds two spaces in a row"
    if name.endswith((".", " ")):
        return "it ends with a dot or a space"
    if name.split(".", 1)[0].strip().lower() in DEVICE_NAMES:
        return "it is a Windows device name"
    return ""


def file_name_problem(name) -> str:
    """"" when ``name`` may be the name of a file a card lists (the extension is checked apart)."""
    problem = plain_name_problem(name)
    if problem:
        return problem
    low = name.lower()
    if low == CARD_NAME:
        return "it is the card's own name"
    if low.endswith(WORKING_SUFFIXES):
        return "it ends like one of UVR's working files"
    return ""


# --- links (spec section 7) -----------------------------------------------------------------------
def link_problem(value) -> str:
    """"" when ``value`` is a link a card may show, else what is wrong."""
    if not isinstance(value, str):
        return "not text"
    if not value or len(value) > MAX_LINK_CHARS:
        return f"empty or longer than {MAX_LINK_CHARS} characters"
    if not value.isascii() or any(not ("\x21" <= ch <= "\x7e") for ch in value):
        return "it holds a character outside printable ASCII or a space"
    if "\\" in value:
        return "it holds a backslash"
    from uvr6.models.model_catalog import check_url

    problem = check_url(value)
    if problem:
        return problem
    try:
        parts = urlsplit(value)
    except ValueError:
        return "not a readable address"
    netloc = parts.netloc.lower()
    if parts.fragment or "#" in value:
        return "it has a fragment"
    if not LINK_HOST_TEXT.fullmatch(netloc):
        return "the host is not a plain name (a port, a user name or an odd character)"
    if not any(netloc == host or netloc.endswith("." + host) for host in LINK_HOSTS):
        return f"the host {netloc} is not one a card may link to"
    return ""


# --- stems ------------------------------------------------------------------------------------------
def primary_stem_problem(stem, tables: Tables) -> str:
    if not isinstance(stem, str):
        return "not text"
    if stem in tables.stems:
        return ""
    if len(stem) <= 40 and CUSTOM_STEM.fullmatch(stem):
        return ""
    return "not a stem of UVR's list nor a custom name by UVR5's rule"


def secondary_stem(stem: str) -> str:
    """The stem UVR pairs with ``stem`` (``constants.secondary_stem``)."""
    from uvr6 import constants as c

    return c.secondary_stem(stem)


# ==================================================================================================
# one model
# ==================================================================================================
def _settings(settings: dict, group: str, network: str, where: str, tables: Tables) -> dict:
    required, optional = SETTING_KEYS[group]
    for key in settings:
        if key not in required and key not in optional:
            raise CardRefused("settings_mismatch", f"{where}: {network} takes no setting {_show(key)}")
    for key in required:
        if key not in settings:
            raise CardRefused("settings_mismatch", f"{where}: {network} needs the setting {key!r}")
    out = {}
    for key in ("is_karaoke", "is_bv_model"):
        if key in settings:
            out[key] = _flag(settings[key], f"{where}: {key}")
    if "is_bv_model_rebalanced" in settings:
        value = settings["is_bv_model_rebalanced"]
        if not _is_number(value):
            raise CardRefused("wrong_type", f"{where}: is_bv_model_rebalanced is not a number")
        if not any(value == allowed for allowed in BALANCE_VALUES):
            raise CardRefused("out_of_range", f"{where}: is_bv_model_rebalanced is {value}")
        out["is_bv_model_rebalanced"] = float(value)
    if "primary_stem" in settings:
        stem = settings["primary_stem"]
        if not isinstance(stem, str):
            raise CardRefused("wrong_type", f"{where}: primary_stem is not text")
        problem = primary_stem_problem(stem, tables)
        if problem:
            raise CardRefused("out_of_range", f"{where}: primary_stem {_show(stem)}: {problem}")
        out["primary_stem"] = stem
    if group == GROUP_VR:
        param = settings["vr_model_param"]
        if not isinstance(param, str):
            raise CardRefused("wrong_type", f"{where}: vr_model_param is not text")
        if not VR_PARAM_NAME.fullmatch(param) or param not in tables.vr_params:
            raise CardRefused("out_of_range", f"{where}: vr_model_param {_show(param)} is not a parameter file UVR ships")
        out["vr_model_param"] = param
        if ("nout" in settings) != ("nout_lstm" in settings):
            raise CardRefused("settings_mismatch", f"{where}: nout and nout_lstm come together or not at all")
        if "nout" in settings:
            out["nout"] = _whole(settings["nout"], 1, 512, f"{where}: nout")
            out["nout_lstm"] = _whole(settings["nout_lstm"], 1, 1024, f"{where}: nout_lstm")
    elif group == GROUP_VR6:
        out["vr6_hop_length"] = _whole(settings["vr6_hop_length"], 1, 131_072, f"{where}: vr6_hop_length")
        out["vr6_sample_rate"] = _whole(settings["vr6_sample_rate"], MIN_SAMPLE_RATE, MAX_SAMPLE_RATE,
                                        f"{where}: vr6_sample_rate")
    elif group == GROUP_MDX:
        compensate = settings["compensate"]
        if not _is_number(compensate):
            raise CardRefused("wrong_type", f"{where}: compensate is not a number")
        if not 0.001 <= compensate <= 100:
            raise CardRefused("out_of_range", f"{where}: compensate is {compensate}")
        out["compensate"] = float(compensate)
        out["mdx_dim_f_set"] = _whole(settings["mdx_dim_f_set"], 32, 16_384, f"{where}: mdx_dim_f_set")
        out["mdx_dim_t_set"] = _whole(settings["mdx_dim_t_set"], 1, 16, f"{where}: mdx_dim_t_set")
        out["mdx_n_fft_scale_set"] = _whole(settings["mdx_n_fft_scale_set"], 256, 65_536, f"{where}: mdx_n_fft_scale_set")
    return out


def _unknown_settings(settings: dict, where: str) -> dict:
    """The settings of a network this UVR does not know: only their shape can be checked. They are
    kept as plain values and never used."""
    out = {}
    for key, value in settings.items():
        if not SETTING_KEY.fullmatch(key):
            raise CardRefused("settings_mismatch", f"{where}: the setting {_show(key)} is not a plain name")
        if type(value) not in (bool, int, float, str) or (isinstance(value, str) and len(value) > 200):
            raise CardRefused("wrong_type", f"{where}: the setting {key} is not a short plain value")
        out[key] = value
    return out


def _files(items, group: str | None, network: str, where: str) -> tuple:
    if not isinstance(items, list):
        raise CardRefused("wrong_type", f"{where}: files is not a list")
    if not items:
        raise CardRefused("bad_roles", f"{where}: files is empty")
    if len(items) > MAX_FILES:
        raise CardRefused("too_many_files", f"{where} lists {len(items)} files, at most {MAX_FILES}")
    files = []
    seen = set()
    for n, item in enumerate(items, 1):
        at = f"{where}, file {n}"
        if not isinstance(item, dict):
            raise CardRefused("wrong_type", f"{at} is not an object")
        _keys(item, FILE_KEYS, FILE_KEYS, at)
        name, role, size, digest = item["name"], item["role"], item["size"], item["sha256"]
        if not isinstance(name, str):
            raise CardRefused("wrong_type", f"{at}: name is not text")
        problem = file_name_problem(name)
        if problem:
            raise CardRefused("bad_file_name", f"{at}: {_show(name)}: {problem}")
        if name.lower() in seen:
            raise CardRefused("bad_file_name", f"{at}: {_show(name)} is listed twice (without regard to case)")
        seen.add(name.lower())
        if not isinstance(role, str):
            raise CardRefused("wrong_type", f"{at}: role is not text")
        if role not in ROLES:
            raise CardRefused("bad_roles", f"{at}: the role {_show(role)} is not model, config or companion")
        small = role == "config" or (role == "model" and group == GROUP_DEMUCS and _extension(name) == ".yaml")
        if small:
            _whole(size, 1, MAX_CONFIG_BYTES, f"{at}: size", too_big="file_too_big")
        else:
            _whole(size, MIN_MODEL_BYTES, MAX_MODEL_BYTES, f"{at}: size", too_big="file_too_big")
        if not isinstance(digest, str):
            raise CardRefused("wrong_type", f"{at}: sha256 is not text")
        if not SHA256_TEXT.fullmatch(digest):
            raise CardRefused("bad_hash", f"{at}: sha256 is not 64 lower case hexadecimal characters")
        files.append(CardFile(name=name, role=role, size=size, sha256=digest))
    total = sum(f.size for f in files)
    if total > MAX_TOTAL_BYTES:
        raise CardRefused("total_too_big", f"{where}: the files add up to {total} bytes, at most {MAX_TOTAL_BYTES}")
    _roles(files, group, network, where)
    return tuple(files)


def _roles(files: list, group: str | None, network: str, where: str) -> None:
    """Exactly the files the network needs, each with an extension of its role (spec 6.1)."""
    models = [f for f in files if f.role == "model"]
    configs = [f for f in files if f.role == "config"]
    companions = [f for f in files if f.role == "companion"]
    if len(models) != 1:
        raise CardRefused("bad_roles", f"{where} lists {len(models)} model files, a model has exactly one")
    model = models[0]
    if group is None or group == GROUP_MANUAL:
        # a network this UVR does not know: nothing but what some network could list
        _extensions(model, ANY_MODEL_EXTENSIONS, where)
        for f in configs:
            _extensions(f, ANY_CONFIG_EXTENSIONS, where)
        for f in companions:
            _extensions(f, COMPANION_EXTENSIONS, where)
        if len(configs) > 1 or len(companions) > MAX_COMPANIONS:
            raise CardRefused("bad_roles", f"{where} lists more configs or companions than a model has")
        return
    allowed = MDX_EXTENSIONS[network] if group == GROUP_MDX else MODEL_EXTENSIONS[group]
    _extensions(model, allowed, where)
    needs_config = group in (GROUP_CONFIG, GROUP_APOLLO)
    if len(configs) != (1 if needs_config else 0):
        raise CardRefused("bad_roles", f"{where}: {network} needs {'one config' if needs_config else 'no config'}, "
                                       f"the card lists {len(configs)}")
    for f in configs:
        _extensions(f, CONFIG_EXTENSIONS, where)
    bag = group == GROUP_DEMUCS and model.extension == ".yaml"
    if bag:
        if not 1 <= len(companions) <= MAX_COMPANIONS:
            raise CardRefused("bad_roles", f"{where}: a Demucs bag needs 1 to {MAX_COMPANIONS} .th files, "
                                           f"the card lists {len(companions)}")
        for f in companions:
            _extensions(f, COMPANION_EXTENSIONS, where)
    elif companions:
        raise CardRefused("bad_roles", f"{where}: {network} takes no companion files")


def _extensions(f: CardFile, allowed: tuple, where: str) -> None:
    if f.extension not in allowed:
        raise CardRefused("bad_extension", f"{where}: {_show(f.name)} is not a {' or '.join(allowed)} file "
                                           f"for the role {f.role}")


def _stems(value, where: str) -> tuple:
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_STEMS:
        raise CardRefused("wrong_type", f"{where}: stems is not a list of 1 to {MAX_STEMS} names")
    seen = set()
    for stem in value:
        if not isinstance(stem, str):
            raise CardRefused("wrong_type", f"{where}: a stem is not text")
        if not STEM_NAME.fullmatch(stem) or "  " in stem or stem.endswith(" "):
            raise CardRefused("bad_text", f"{where}: the stem {_show(stem)} is not a plain stem name")
        if stem.lower() in seen:
            raise CardRefused("duplicate_key", f"{where}: the stem {_show(stem)} is listed twice")
        seen.add(stem.lower())
    return tuple(value)


def _links(value, where: str) -> dict:
    if not isinstance(value, dict):
        raise CardRefused("wrong_type", f"{where}: links is not an object")
    _keys(value, LINK_KEYS, (), f"{where}, links")
    out = {}
    for key, link in value.items():
        problem = link_problem(link)
        if problem == "not text":
            raise CardRefused("wrong_type", f"{where}: the link {key} is not text")
        if problem:
            raise CardRefused("bad_link", f"{where}: the link {key} {_show(link)}: {problem}")
        out[key] = link
    return out


def _model(data, n: int, tables: Tables) -> CardModel:
    where = f"model {n}"
    if not isinstance(data, dict):
        raise CardRefused("wrong_type", f"{where} is not an object")
    _keys(data, MODEL_KEYS, MODEL_REQUIRED, where)

    model_id = data["id"]
    if not isinstance(model_id, str):
        raise CardRefused("wrong_type", f"{where}: id is not text")
    if not MODEL_ID.fullmatch(model_id):
        raise CardRefused("bad_text", f"{where}: the id {_show(model_id)} is not lower case letters, digits, . _ and -")
    where = f"model {n} ({model_id})"
    name = _text(data["name"], "name", where)
    author = _text(data["author"], "author", where)
    licence = _text(data["license"], "license", where)
    for key, value in (("name", name), ("author", author)):
        word = reserved_word(value)
        if word:
            raise CardRefused("reserved_word", f"{where}: the {key} {_show(value)} uses the word {word!r}")

    network = data["network"]
    if not isinstance(network, str):
        raise CardRefused("wrong_type", f"{where}: network is not text")
    if not NETWORK_NAME.fullmatch(network) or network != network.strip() or "  " in network:
        raise CardRefused("bad_text", f"{where}: the network {_show(network)} is not a plain name")
    group = tables.groups.get(network)

    pack = data.get("requires_pack")
    if pack is not None:
        if not isinstance(pack, str) or not PACK_ID.fullmatch(pack):
            raise CardRefused("bad_pack_name", f"{where}: requires_pack {_show(pack)} is not a pack id")

    problem = None
    if group is None:
        problem = "needs_pack" if pack else "unknown_network"
    elif group == GROUP_MANUAL:
        problem = "manual_only"

    variant = data.get("variant")
    if variant is not None:
        if not isinstance(variant, str):
            raise CardRefused("wrong_type", f"{where}: variant is not text")
        if not VARIANT_NAME.fullmatch(variant):
            raise CardRefused("bad_text", f"{where}: the variant {_show(variant)} is not a registry name")
        if group is not None and network not in tables.community:
            raise CardRefused("settings_mismatch", f"{where}: {network} is a stock network and has no variant name")
        if group is not None:
            known_kind = tables.variants.get(variant)
            if known_kind is None:
                problem = problem or "unknown_network"     # a newer UVR built this model with a network this one lacks
            elif known_kind != network:
                raise CardRefused("settings_mismatch", f"{where}: the variant {variant} builds {known_kind}, not {network}")

    settings = data["settings"]
    if not isinstance(settings, dict):
        raise CardRefused("wrong_type", f"{where}: settings is not an object")
    # a pack's network is a config driven one (packs provide yaml models): checked as one
    check_as = group if group not in (None, GROUP_MANUAL) else (GROUP_CONFIG if pack and group is None else None)
    if check_as is not None:
        settings = _settings(settings, check_as, network, where, tables)
    else:
        settings = _unknown_settings(settings, where)

    files = _files(data["files"], check_as if group is None else group, network, where)

    if group == GROUP_APOLLO:
        if "stems" in data:
            raise CardRefused("unknown_key", f"{where}: an Apollo card leaves stems out")
        stems = ()
    elif "stems" not in data:
        raise CardRefused("missing_key", f"{where} has no 'stems'")
    else:
        stems = _stems(data["stems"], where)
    if group in (GROUP_VR, GROUP_VR6, GROUP_MDX):
        if len(stems) > 2:
            raise CardRefused("settings_mismatch", f"{where}: {network} has one or two stems")
        primary = settings["primary_stem"]
        if stems[0] != primary:
            raise CardRefused("settings_mismatch", f"{where}: the first stem must be the primary stem {_show(primary)}")
        if len(stems) == 2 and stems[1] != secondary_stem(primary):
            raise CardRefused("settings_mismatch", f"{where}: the second stem of {_show(primary)} is "
                                                   f"{_show(secondary_stem(primary))}")

    given = "sample_rate" in data
    rate = DEFAULT_SAMPLE_RATE
    if given:
        rate = _whole(data["sample_rate"], MIN_SAMPLE_RATE, MAX_SAMPLE_RATE, f"{where}: sample_rate")
    if group == GROUP_VR6:
        if given and rate != settings["vr6_sample_rate"]:
            raise CardRefused("settings_mismatch", f"{where}: sample_rate {rate} differs from vr6_sample_rate")
        rate = settings["vr6_sample_rate"]
    elif group not in (GROUP_CONFIG, None, GROUP_MANUAL) and rate != DEFAULT_SAMPLE_RATE:
        raise CardRefused("out_of_range", f"{where}: {network} runs at {DEFAULT_SAMPLE_RATE} Hz, the card says {rate}")

    links = _links(data["links"], where) if "links" in data else {}

    return CardModel(id=model_id, name=name, author=author, license=licence, network=network, variant=variant,
                     settings=settings, stems=stems, sample_rate=rate, sample_rate_given=given, files=files,
                     links=links, requires_pack=pack, group=group, problem=problem)


# ==================================================================================================
# the card
# ==================================================================================================
def parse_card(raw: bytes, tables: Tables | None = None) -> Card:
    """Read and judge a card's bytes. Raises CardRefused with the reason. ``tables`` defaults to the
    running UVR6's own (``uvr_tables``)."""
    data = read_json(raw)
    # the version first: a newer card is refused as newer, whatever else it holds
    if "uvr_json" not in data:
        raise CardRefused("missing_key", "the card has no 'uvr_json'")
    version = data["uvr_json"]
    if not _is_int(version) or version < 1:
        raise CardRefused("wrong_type", f"uvr_json is {_show(version)}, a whole number of 1 or more")
    if version > VERSION:
        raise CardRefused("newer_card", f"the card is version {version}, this UVR reads version {VERSION}")
    _keys(data, TOP_KEYS, TOP_REQUIRED, "the card")
    made_with = _text(data["made_with"], "made_with", "the card") if "made_with" in data else ""
    items = data["models"]
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_MODELS:
        raise CardRefused("wrong_type", f"models is not a list of 1 to {MAX_MODELS} models")
    if tables is None:
        tables = uvr_tables()
    models = []
    ids = set()
    for n, item in enumerate(items, 1):
        model = _model(item, n, tables)
        if model.id in ids:
            raise CardRefused("duplicate_key", f"the model id {model.id} is used twice")
        ids.add(model.id)
        models.append(model)
    # a name may come again in another model only for the very same file (a shared config)
    by_name = {}
    for model in models:
        for f in model.files:
            other = by_name.setdefault(f.name.lower(), f)
            if other is not f and (other.name, other.size, other.sha256) != (f.name, f.size, f.sha256):
                raise CardRefused("bad_file_name", f"{_show(f.name)} names two different files in this card")
    return Card(version=version, made_with=made_with, models=tuple(models), sha256=hashlib.sha256(bytes(raw)).hexdigest())


# ==================================================================================================
# what the installer gets
# ==================================================================================================
def vr6_param_name(window: int, hop: int, rate: int, params_dir: Path | None = None) -> str:
    """The v5 style parameter file recorded beside a v6 model's own settings: the one band file
    matching the rate, window and hop when there is one, else the first one matching the window,
    else the Model Settings window's default. The same choice as ``ModelConfigDialog._vr6_param_name``
    (which needs a window to run), done without Qt."""
    folder = params_dir if params_dir is not None else vr_params_dir()
    by_window = []
    for p in sorted(folder.glob("1band_*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            band = data["band"]["1"] if "1" in data["band"] else data["band"][1]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if int(band.get("n_fft", 0)) != window:
            continue
        if int(data.get("sr", 0)) == rate and int(band.get("hl", 0)) == hop:
            return p.stem
        by_window.append(p.stem)
    if by_window:
        return by_window[0]
    return "4band_v3"          # the window's combo shows 4band_v3 for a new model and falls back to it


def card_params(model: CardModel, config_name: str | None = None, vr6_window: int | None = None) -> dict | None:
    """The settings ``installer.install`` gets for this model, the same dict the Manual tab builds
    for the same files. None when the install builds none itself (Demucs) or the network is one
    this UVR cannot install from a card.

    ``config_name`` is the name the config has in UVR's folder after the install (the installer may
    number it), the card's name by default. ``vr6_window`` is the window UVR read from a VR v6
    model's weights, which the parameter file depends on.

    The caller passes None in place of this dict when UVR's own tables know the model by its hash
    (spec section 6). For a config driven model with a sample rate
    other than 44,100 the caller must first check that the config states no other rate (spec 6.7)."""
    from uvr6 import constants as c
    from uvr6.models import installer as I

    if model.problem is not None or model.group in (None, GROUP_MANUAL):
        return None
    flags = {key: model.settings[key] for key in FLAG_KEYS if key in model.settings}
    if model.group == GROUP_CONFIG:
        config = config_name or model.config_file.name
        I.kind_needs_config(model.network)          # registers a community kind the installer read late
        params = I.spec_of(c.MDX_ARCH_TYPE).default_params(model.network, config)
        if params is None:
            return None
        params = dict(params)
        params[c.IS_KARAOKEE] = bool(flags.get("is_karaoke", False))
        if model.sample_rate != DEFAULT_SAMPLE_RATE:
            params["sample_rate"] = model.sample_rate     # a card may set the sample rate of a config driven model
        return params
    if model.group == GROUP_APOLLO:
        config = config_name or model.config_file.name
        return dict(I.spec_of(c.APOLLO_TYPE).default_params(model.network, config))
    if model.group == GROUP_DEMUCS:
        return None
    common = {
        c.IS_KARAOKEE: bool(flags.get("is_karaoke", False)),
        c.IS_BV_MODEL: bool(flags.get("is_bv_model", False)),
        c.IS_BV_MODEL_REBAL: float(flags.get("is_bv_model_rebalanced", 0)),
    }
    s = model.settings
    if model.group == GROUP_VR:
        params = {"vr_model_param": s["vr_model_param"], "primary_stem": s["primary_stem"]}
        if "nout" in s:
            params["nout"] = int(s["nout"])
            params["nout_lstm"] = int(s["nout_lstm"])
        return {**params, **common}
    if model.group == GROUP_VR6:
        if not vr6_window:
            raise ValueError("a VR v6 model's parameter file depends on the window read from its weights")
        hop, rate = s["vr6_hop_length"], s["vr6_sample_rate"]
        if hop > vr6_window:
            raise ValueError(f"the hop length {hop} is larger than the window {vr6_window}")
        return {"vr_model_param": vr6_param_name(vr6_window, hop, rate), "primary_stem": s["primary_stem"],
                "vr_version": 6, "vr6_hop_length": hop, "vr6_sample_rate": rate, **common}
    if model.group == GROUP_MDX:
        return {"compensate": float(s["compensate"]), "mdx_dim_f_set": int(s["mdx_dim_f_set"]),
                "mdx_dim_t_set": int(s["mdx_dim_t_set"]), "mdx_n_fft_scale_set": int(s["mdx_n_fft_scale_set"]),
                "primary_stem": s["primary_stem"], **common}
    return None


__all__ = ["CARD_NAME", "VERSION", "MAX_CARD_BYTES", "MAX_DEPTH", "MAX_MODELS", "MAX_FILES", "MAX_TOTAL_BYTES",
           "INSTALLABLE_GROUPS", "LATER_REASONS", "REASONS", "MODEL_REASONS", "INSTALL_REASONS", "RESERVED_WORDS",
           "GROUP_VR", "GROUP_VR6", "GROUP_MDX", "GROUP_CONFIG", "GROUP_DEMUCS", "GROUP_APOLLO", "GROUP_MANUAL",
           "CardRefused", "Tables", "CardFile", "CardModel", "Card", "uvr_tables", "vr_params_dir", "read_json",
           "parse_card", "card_params", "vr6_param_name", "text_problem", "reserved_word", "skeleton",
           "plain_name_problem", "file_name_problem", "link_problem", "primary_stem_problem"]
