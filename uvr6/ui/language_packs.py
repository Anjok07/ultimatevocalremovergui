"""Language packs: a translation made outside of UVR, checked and kept by UVR itself.

A pack comes in as a Qt Linguist text file (.ts). Nothing in it is trusted:

``check_file``     reads a file and returns a ``Pack``, or raises ``PackRefused`` with a reason for the user.
                   Only texts UVR really has are kept, and each translation has to carry the same
                   placeholders and tags as its English and no link of its own (``problem``). One that fails
                   is left out, so that text stays English.
``install``        writes the checked texts as JSON to ``<user data>/languages/<code>.json``. The file that
                   came in is never copied.
``load``           reads a pack back and checks every text again: the JSON may have been changed since.
``installed``      the codes of the installed packs, from the file names alone.

In the settings a pack is "pack:<code>" (``setting_of``), so a Spanish pack never stands in for UVR's own
"es". ``uvr6.ui.i18n`` installs the translator and puts the packs in the Language list.

A compiled .qm is refused whatever it is called: Qt reads it without any of these checks.
"""
from __future__ import annotations

import json
import logging
import os
import re
import stat
import struct
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from xml.parsers import expat

from PySide6.QtCore import QLocale, QTranslator

from uvr6.ui import i18n
from uvr6.ui.i18n import tr_noop

log = logging.getLogger(__name__)

MAX_FILE_BYTES = 8 * 1024 * 1024    # UVR's own .ts files are under 1.5 MB
MAX_DEPTH = 8                       # TS, context, message, translation, numerusform, lengthvariant
JSON_FORMAT = 1
MAX_LOG_LINES = 100

NOT_TS = tr_noop("UVR can only check language files that are Qt Linguist text files (.ts), and this isn't one. "
                 "There's no way to check a compiled file (.qm). Please ask its maker for the .ts file.")
UNREADABLE = tr_noop("UVR can't use this file. It's damaged, too large, not saved as UTF-8, or holds something a "
                     "language file never needs.")
NO_LANGUAGE = tr_noop("This file doesn't say which language it's for. Its maker has to set that at the top of the "
                      "file, for example language=\"de\" for German.")
TOO_FEW = tr_noop("This file can't be installed yet. UVR needs at least half of its {total} texts, and only {good} "
                  "of them are translated and passed the check. Translated, but didn't pass: {failed}")


class PackRefused(Exception):
    """Why a language file isn't taken. The message is English for the log, ``shown`` is for the user.
    Nothing the file says is ever repeated in it."""

    def __init__(self, text: str, detail: str = "", **fields):
        super().__init__(text.format(**fields) + (f" [{detail}]" if detail else ""))
        self.text = text
        self.fields = fields

    def shown(self) -> str:
        return i18n.own_words(self.text).format(**self.fields)


@dataclass
class Pack:
    """A language file that passed the check."""

    code: str
    texts: dict[str, str] = field(repr=False)       # English -> translation
    total: int = 0                                  # the texts UVR has
    failed: int = 0                                 # translated, but left out by the check

    @property
    def percent(self) -> int:
        """The share of UVR's texts it translates, rounded down: 100 means all of them."""
        return 100 * len(self.texts) // self.total if self.total else 0


# ------------------------------------------------------------------ the language code and its file
_CODE = re.compile(r"([A-Za-z]{2,3})(?:[_-]([A-Za-z]{4}))?(?:[_-]([A-Za-z]{2}|[0-9]{3}))?")
_RESERVED = frozenset(("con", "prn", "aux", "nul"))     # Windows opens a device under these names


def language_code(text) -> str:
    """The code UVR uses for a language attribute ("de", "es_MX", "zh_Hant_TW"), "" for anything else. A
    region that is the usual one of its language is dropped, as Qt Linguist writes de_DE for plain German."""
    found = _CODE.fullmatch(text) if isinstance(text, str) else None
    if found is None:
        return ""
    language, script, region = found.group(1).lower(), found.group(2), found.group(3)
    if language in _RESERVED:
        return ""
    code = "_".join(part for part in (language, script and script.title(), region and region.upper()) if part)
    return language if code == QLocale(language).name() else code


def _is_code(code: str) -> bool:
    """Whether ``code`` is written the way UVR writes one, so a file name or a setting may hold it."""
    return bool(code) and language_code(code) in (code, base_code(code))


def base_code(code: str) -> str:
    """The language without its script and region ("pt" for "pt_PT")."""
    return code.split("_")[0]


def qt_words_code(code: str) -> str:
    """The code of the shipped catalog with Qt's own words (Yes, No, Cancel) that goes with a pack: the one of
    its language, unless the pack is in another script (Traditional Chinese beside UVR's Simplified)."""
    base = base_code(code)
    return base if QLocale(code).script() == QLocale(base).script() else code


def setting_of(code: str) -> str:
    return i18n.PACK_PREFIX + code


def code_of(setting) -> str:
    """The pack's code in a ui_language value, "" when it doesn't name a pack."""
    setting = str(setting or "")
    if not setting.startswith(i18n.PACK_PREFIX):
        return ""
    code = setting[len(i18n.PACK_PREFIX):]
    return code if _is_code(code) else ""


def language_name(code: str) -> str:
    """The language's own name for a pack's code, from UVR's table or Qt's, never from the file."""
    name = i18n.language_name(code)
    if "_" in code and QLocale(code).nativeLanguageName() == QLocale(base_code(code)).nativeLanguageName():
        region = QLocale(code).nativeTerritoryName()
        name = f"{name} ({region})" if region else name
    return name


INSTALLED_NAME = tr_noop("{0} (installed)")


def display_name(code: str) -> str:
    """How a pack reads in the Language list: "Deutsch (installed)". The mark is in UVR's own words, so a pack
    can't pass for a language UVR ships."""
    return i18n.own_words(INSTALLED_NAME).format(language_name(code))


_packs_dir: Path | None = None


def set_packs_dir(path) -> None:
    """Where the packs are. Everything that shows a language calls this with ``paths.languages_dir`` at its
    start (the window, the command line, the child process, the splash)."""
    global _packs_dir
    _packs_dir = Path(path) if path else None


def packs_dir() -> Path:
    if _packs_dir is not None:
        return _packs_dir
    from uvr6.paths import AppPaths

    return AppPaths().languages_dir


def _file_of(code: str) -> Path:
    """A pack's file, named by its checked code and nothing else."""
    if not _is_code(code):
        raise ValueError("not a language code")
    return packs_dir() / f"{code}.json"


def installed() -> list[str]:
    """The codes of the installed packs. Only the folder is listed, no file is read."""
    found = []
    try:
        with os.scandir(packs_dir()) as entries:
            for entry in entries:
                code, ext = os.path.splitext(entry.name)
                if ext == ".json" and _is_code(code) and entry.is_file(follow_symlinks=False):
                    found.append(code)
    except OSError:
        pass                # no folder: nothing was ever installed
    return sorted(found)


# ------------------------------------------------------------------ reading a .ts file
def _read_bytes(path) -> bytes:
    """A plain file of at most MAX_FILE_BYTES. The size is asked before anything is read."""
    if not stat.S_ISREG(os.stat(path).st_mode):     # a device or a pipe would never end
        raise PackRefused(UNREADABLE, "not a plain file")
    with open(path, "rb") as f:
        if os.fstat(f.fileno()).st_size > MAX_FILE_BYTES:
            raise PackRefused(UNREADABLE, "too large")
        data = f.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise PackRefused(UNREADABLE, "too large")
    return data


class _Reader:
    """The messages of a .ts file. A DTD is refused before its first line is read, so there is no entity to
    expand and nothing to fetch."""

    def __init__(self) -> None:
        self.language = ""
        self.rows: list[tuple[str, str]] = []       # (English, translation), as the file orders them
        self._path: list[str] = []
        self._parts: dict[str, list[str]] = {}
        self._usable = False
        self._parser = p = expat.ParserCreate("utf-8")
        p.buffer_text = True
        p.XmlDeclHandler = self._declaration
        p.StartDoctypeDeclHandler = self._doctype
        p.EntityDeclHandler = p.ExternalEntityRefHandler = p.SkippedEntityHandler = self._entity
        p.StartElementHandler = self._start
        p.EndElementHandler = self._end
        p.CharacterDataHandler = self._text

    def read(self, data: bytes) -> None:
        try:
            self._parser.Parse(data, True)
        except expat.ExpatError as e:
            raise PackRefused(UNREADABLE, str(e)) from None

    def _declaration(self, _version, encoding, _standalone) -> None:
        if encoding and encoding.lower() not in ("utf-8", "utf8"):
            raise PackRefused(UNREADABLE, "another encoding")

    def _doctype(self, name, system_id, public_id, has_internal_subset) -> None:
        if name != "TS":
            raise PackRefused(NOT_TS, "another document type")
        if system_id or public_id or has_internal_subset:
            raise PackRefused(UNREADABLE, "a DTD")

    def _entity(self, *_args) -> None:
        raise PackRefused(UNREADABLE, "an entity")

    def _start(self, name, attributes) -> None:
        if not self._path:
            if name != "TS":
                raise PackRefused(NOT_TS, "another root element")
            self.language = attributes.get("language", "")
        if len(self._path) >= MAX_DEPTH:
            raise PackRefused(UNREADABLE, "nested too deep")
        if self._path == ["TS", "context"] and name == "message":
            self._parts, self._usable = {}, True
        elif self._path == ["TS", "context", "message"] and name in ("source", "translation"):
            if name in self._parts or attributes.get("type") in ("obsolete", "vanished"):
                self._usable = False
            self._parts[name] = []
        elif len(self._path) > 3 and self._path[3] in ("source", "translation"):
            self._usable = False        # plural forms and coded bytes: UVR has no text with either
        self._path.append(name)

    def _text(self, text) -> None:
        if len(self._path) == 4 and self._path[3] in self._parts:
            self._parts[self._path[3]].append(text)

    def _end(self, _name) -> None:
        self._path.pop()
        if len(self._path) == 2 and self._usable:
            self._usable = False
            source, text = ("".join(self._parts.get(part, ())) for part in ("source", "translation"))
            self.rows.append((source, text))


def read_ts(data: bytes) -> tuple[str, list[tuple[str, str]]]:
    """(language attribute, [(English, translation)]) of a .ts file, or PackRefused."""
    # a compiled .qm starts with "<" too, but never with the rest of a tag
    if not re.match(rb"\s*<[?!A-Za-z]", data.removeprefix(b"\xef\xbb\xbf")):
        # UTF-16 text starts with a byte order mark: the words about UTF-8 help there
        raise PackRefused(UNREADABLE if data[:2] in (b"\xff\xfe", b"\xfe\xff") else NOT_TS, "not XML")
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        raise PackRefused(UNREADABLE, "not UTF-8") from None
    reader = _Reader()
    reader.read(data)
    return reader.language, reader.rows


_template: tuple[tuple, frozenset[str]] | None = None


def template_texts() -> frozenset[str]:
    """Every English text UVR has, from its own template."""
    global _template
    path = Path(i18n.TEMPLATE_TS)
    info = path.stat()
    key = (str(path), info.st_mtime_ns, info.st_size)
    if _template is None or _template[0] != key:
        _template = key, frozenset(source for source, _text in read_ts(path.read_bytes())[1])
    return _template[1]


# ------------------------------------------------------------------ the check of one text
# str.format reads these: a text may not bring one the English lacks ("{0.__class__}")
_BRACES = re.compile(r"\{\{|\}\}|\{[^{}]*\}|[{}]")
_PERCENT = re.compile(r"%(?:L?[0-9]{1,2}|[A-Za-z]|\([A-Za-z0-9_]*\)[A-Za-z])")
_TAG = re.compile(r"<[^<>]*>?")             # one that never closes counts: Qt reads a tag up to the end of the text
_ENTITY = re.compile(r"&[^\s&;]{1,32};")    # "&lt;a" is how a tag is hidden
# written joiners and direction marks that Arabic, Persian, Thai and the Indian scripts need
_JOINERS = "\u200b\u200c\u200d\u200e\u200f\u061c\u2060"
_LOOKS_EMPTY = frozenset("\u115f\u1160\u2800\u3164\uffa0")
_REFUSED_KINDS = frozenset(("Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"))
MAX_MARKS = 4       # accents stacked on one letter
_kind = lru_cache(maxsize=8192)(unicodedata.category)

_URL_CHARS = r"[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%\\]*"
_LINK = re.compile(
    r"(?:[a-z][a-z0-9+.\-]{0,20}:[/\\]{2}|(?<![:/])//(?=[\w\[])|www\.|\\\\[a-z0-9]|[0-9]{1,3}(?:\.[0-9]{1,3}){3}|"
    r"(?<![a-z0-9])(?:(?:https?|ftp|mailto|javascript|vbscript|data|file|tel|sms|smb|ms-[a-z\-]{2,30}):(?=\S)|[a-z]:[/\\](?=\S)))"
    + _URL_CHARS, re.IGNORECASE)
_REST = re.compile(_URL_CHARS)
_DOMAIN = re.compile(
    r"(?<=[^\W_])\.(?:com|net|org|info|biz|name|mobi|io|ai|gg|app|dev|xyz|top|site|online|website|space|shop|store|link|"
    r"click|club|live|pro|page|cloud|download|zip|mov|fun|icu|vip|work|world|today|tech|wiki|blog|chat|"
    r"ac|at|au|be|br|by|ca|cc|cf|ch|cl|cn|co|cz|de|dk|es|eu|fi|fm|fr|ga|gl|gq|gr|hk|hu|id|ie|il|im|in|ir|is|it|jp|"
    r"kr|kz|la|li|lt|lv|ly|me|ml|mx|my|nl|no|nu|nz|ph|pl|pt|pw|ro|rs|ru|se|sg|sh|si|sk|so|st|su|th|tk|to|tr|tv|tw|ua|"
    r"uk|us|uz|vn|ws|za|рф|бел|укр|сайт|онлайн)(?![\w\-])", re.IGNORECASE)
_END_OF_LINK = ".,:;!?)]'\""
_MAY_LINK = re.compile(r"[.:]\S|\\|//")    # most texts have none of these, and are done
# Cyrillic and Greek letters that look like Latin ones: "evil.сom" reads as an address, so it counts as one
_LOOKALIKES = str.maketrans("авеіјкмнорстухѕԁӏαεικνορτυχ",
                            "abeijkmhopctyxsdlaeikvoptux")


def _links(text: str) -> set[str]:
    """Every web address, mail address and file path in a text, however its letters are written."""
    plain = text
    if not text.isascii():
        plain = unicodedata.normalize("NFKC", text).replace("\u3002", ".")       # this full stop works in an address too
        for ch in _JOINERS:
            plain = plain.replace(ch, "")
    if not _MAY_LINK.search(plain):
        return set()
    found = [m.group(0) for m in _LINK.finditer(plain)]
    plain = _LINK.sub(" ", plain)
    for written in (plain,) if plain.isascii() else (plain, plain.lower().translate(_LOOKALIKES)):
        for m in _DOMAIN.finditer(written):
            start, end = m.start(), m.end()
            while start and not written[start - 1].isspace() and m.start() - start < 80:
                if not (written[start - 1].isascii() and (written[start - 1].isalnum() or written[start - 1] in "-.@_")):
                    break
                start -= 1
            found.append(written[start:end] + _REST.match(written, end).group(0))
    return {link.rstrip(_END_OF_LINK).lower() for link in found}


def _characters(source: str, text: str) -> str:
    kinds = {ch: _kind(ch) for ch in set(text) - set(source) - {"\n"}}
    if any(kind in _REFUSED_KINDS and ch not in _JOINERS for ch, kind in kinds.items()):
        return "a control character"
    if not any(ch.isprintable() and not ch.isspace() and ch not in _LOOKS_EMPTY for ch in text):
        return "nothing to see"
    if any(kind in ("Mn", "Me") for kind in kinds.values()):
        run = 0
        for ch in text:
            run = run + 1 if _kind(ch) in ("Mn", "Me") else 0
            if run > MAX_MARKS:
                return "stacked accents"
    return ""


def _same(pattern: re.Pattern, source: str, text: str) -> bool:
    """Whether both texts hold the same pieces, each as often, in whatever order."""
    ours, theirs = pattern.findall(source), pattern.findall(text)
    return ours == theirs or Counter(ours) == Counter(theirs)


def problem(source: str, text) -> str:
    """Why ``text`` may not stand in for the English ``source``, "" when it may. The same English always
    gives the same answer, so a stored pack can be checked again."""
    if not isinstance(text, str) or not text:
        return "no text"
    if len(text) > 2 * len(source) + 24:        # the longest in UVR's own languages is 2 * len(source) + 12
        return "too long"
    wrong = _characters(source, text)
    if wrong:
        return wrong
    if text.count("\n") > source.count("\n"):
        return "more line breaks"
    if not _same(_BRACES, source, text) or not _same(_PERCENT, source, text):
        return "other placeholders"
    if text != source and not {"{", "}"}.isdisjoint(_BRACES.findall(source)):
        return "other placeholders"         # a lone brace: what str.format makes of it depends on the words around it
    if not _same(_TAG, source, text):
        return "other tags"
    if not _same(_ENTITY, source, text):
        return "other entities"
    if "<" in text:
        from PySide6 import QtGui

        if QtGui.Qt.mightBeRichText(text) and not QtGui.Qt.mightBeRichText(source):
            return "rich text"
    links = _links(text)
    if links and not links <= _links(source):
        return "a link"
    return ""


def _fitted(source: str, text: str) -> str:
    """The translation between the spaces and line breaks its English starts and ends with. Editors lose
    them, and the console needs them."""
    core = text.strip()
    if not core:
        return ""
    return source[:len(source) - len(source.lstrip())] + core + source[len(source.rstrip()):]


# ------------------------------------------------------------------ taking a file in
def check_data(data: bytes) -> Pack:
    """The pack in the bytes of a .ts file, or PackRefused."""
    language, rows = read_ts(data)
    code = language_code(language)
    if not code:
        raise PackRefused(NO_LANGUAGE)
    english = template_texts()
    texts: dict[str, str] = {}
    failed: dict[str, str] = {}
    for source, text in rows:
        if source not in english or source in texts:        # a text twice: the first good one counts
            continue
        text = _fitted(source, text)
        if not text:
            continue
        wrong = problem(source, text)
        if wrong:
            failed[source] = wrong
        else:
            texts[source] = text
            failed.pop(source, None)
    for source, wrong in list(failed.items())[:MAX_LOG_LINES]:      # for the one who fixes the file
        log.info("language file: left in English (%s): %r", wrong, source[:80])
    if 2 * len(texts) < len(english) or not texts:
        raise PackRefused(TOO_FEW, total=len(english), good=len(texts), failed=len(failed))
    return Pack(code, texts, len(english), len(failed))


def check_file(path) -> Pack:
    """The pack in a .ts file. PackRefused when it isn't good, OSError when it can't be opened."""
    return check_data(_read_bytes(path))


def install(pack: Pack) -> str:
    """Keep a checked pack, over an older one of the same language. Returns its ui_language value."""
    from uvr6.settings.store import _atomic_write_text

    content = {"format": JSON_FORMAT, "language": pack.code, "texts": pack.texts}
    _atomic_write_text(_file_of(pack.code), json.dumps(content, ensure_ascii=False, indent=0))
    log.info("language pack %s installed: %d of %d texts, %d left out", pack.code, len(pack.texts), pack.total, pack.failed)
    return setting_of(pack.code)


def remove(code: str) -> None:
    _file_of(code).unlink(missing_ok=True)
    log.info("language pack %s removed", code)


def load(code: str, only=None) -> dict[str, str]:
    """The texts of an installed pack, every one checked again, or PackRefused. A text that no longer passes
    stays English, and a file in which most of them fail isn't a pack any more. ``only`` names the few English
    texts a caller shows (the splash), so it needn't wait for the rest."""
    try:
        content = json.loads(_read_bytes(_file_of(code)).decode("utf-8"))
        if content["format"] != JSON_FORMAT or content["language"] != code:
            raise ValueError("another format or language")
        english = template_texts() if only is None else frozenset(only)     # a text an update dropped isn't asked for
        stored = {source: text for source, text in content["texts"].items() if source in english}
        texts = {source: text for source, text in stored.items() if not problem(source, text)}
    except PackRefused:
        raise
    except OSError as e:
        raise PackRefused(UNREADABLE, f"{type(e).__name__}: {e.strerror}") from None    # no folder names in the log
    except Exception as e:  # noqa: BLE001 (a changed file may hold anything, and UVR starts whatever it is)
        raise PackRefused(UNREADABLE, f"{type(e).__name__}: {str(e)[:200]}") from None
    if not texts or 2 * len(texts) < len(stored):
        raise PackRefused(UNREADABLE, f"{len(texts)} of {len(stored)} texts are good")
    if len(texts) < len(stored):
        log.warning("language pack %s was changed: %d texts no longer pass the check and stay in English", code,
                    len(stored) - len(texts))
    return texts


# ------------------------------------------------------------------ the warning before a pack is installed
NOTICE_FILE = Path(__file__).resolve().parent.parent / "data" / "language_notice.json"
NOTICE_PARTS = ("title", "text", "install", "cancel")
RIGHT_TO_LEFT = ("ar", "he", "fa")


def _notice_code(tag: str) -> str:
    """The name language_notice.json has for a system language ("zh_Hant" for zh-TW, "nb" for nn-NO)."""
    parts = tag.replace("_", "-").lower().split("-")
    if parts[0] == "zh":
        traditional = "hant" in parts or ("hans" not in parts and not {"tw", "hk", "mo"}.isdisjoint(parts))
        return "zh_Hant" if traditional else "zh"
    return "nb" if parts[0] in ("no", "nn") else parts[0]


def notice_language(known, system=None) -> str:
    """The language of the warning, one of ``known``: the first of the system's languages it has, else the
    shipped one UVR is using, else English. Whatever UVR is set to, the user should be able to read it."""
    system = QLocale.system().uiLanguages() if system is None else system
    wanted = [_notice_code(tag) for tag in system]
    if i18n.current_choice() == i18n.current_language():        # a pack is never asked, not even for its language
        wanted.append(_notice_code(i18n.current_language()))
    return next((code for code in wanted if code in known), i18n.DEFAULT_LANGUAGE)


def notice(system=None) -> tuple[str, dict[str, str]]:
    """(language, its title, text, install and cancel). The words come from UVR's own file and not through
    tr: no pack can reword the warning about itself. Raises when the file can't be read, and then nothing is
    installed."""
    texts = json.loads(NOTICE_FILE.read_text(encoding="utf-8"))
    language = notice_language(texts, system)
    return language, {part: texts[language][part] for part in NOTICE_PARTS}


# ------------------------------------------------------------------ the translator
def _hash(data: bytes) -> int:
    """The ELF hash Qt files a message under."""
    h = 0
    for byte in data:
        h = (h << 4) + byte
        high = h & 0xF0000000
        if high:
            h ^= high >> 24 | high
    return h or 1


def compiled(texts: dict[str, str]) -> bytes:
    """``texts`` in the form Qt looks them up in (.qm), in memory."""
    places, messages = [], bytearray()
    context = i18n.CONTEXT.encode("utf-8")
    end = struct.pack(">BI", 7, len(context)) + context + b"\x01"
    for source, text in texts.items():
        key, value = source.encode("utf-8"), text.encode("utf-16-be")
        places.append((_hash(key), len(messages)))
        messages += struct.pack(">BI", 3, len(value)) + value + struct.pack(">BI", 6, len(key)) + key + end
    hashes = b"".join(struct.pack(">II", *place) for place in sorted(places))
    return (i18n._QM_MAGIC + struct.pack(">BI", i18n._QM_HASHES_TAG, len(hashes)) + hashes
            + struct.pack(">BI", 0x69, len(messages)) + bytes(messages))


class PackTranslator(QTranslator):
    """A translator over a dict of checked texts. A text it lacks is left to the next translator, which is
    how it stays English.

    Not a ``translate`` written in Python: Qt holds a lock while it asks one, and a worker thread inside it
    at the moment the language changes would leave the window waiting for good."""

    def __init__(self, texts: dict[str, str], parent=None):
        super().__init__(parent)
        self._image = compiled(texts)       # Qt reads these bytes for as long as the translator lives
        self.load(self._image)


# ------------------------------------------------------------------ the template for translators
TEMPLATE_NOTE = """<!--
UVR language template

1. Open this file in Qt Linguist, or in a text editor that saves UTF-8 text.
2. Set the language in the line under this note, for example language="de" for German or language="es_MX"
   for Mexican Spanish.
3. Write each translation between <translation> and </translation>, and delete type="unfinished".
   A text you leave empty stays in English. UVR takes a file once half of the texts are translated.
4. Keep everything in braces exactly as it is, like {0} or {name}, and every tag in angle brackets.
   In a text editor, write &amp; for & and &lt; for <.
   Don't add links, tags or line breaks the English doesn't have: UVR leaves such a text in English.
5. In UVR, open the Settings Guide, General page, More Languages, Install Language...
-->
"""


def template_for_translators() -> str:
    """UVR's template with a note on how to fill it in, and an empty language to set."""
    text = Path(i18n.TEMPLATE_TS).read_text(encoding="utf-8")
    start = text.index("<TS ")
    end = text.index(">", start)
    return f'{text[:start]}{TEMPLATE_NOTE}{text[start:end]} language=""{text[end:]}'


__all__ = ["Pack", "PackRefused", "PackTranslator", "check_data", "check_file", "code_of", "display_name", "install",
           "installed", "language_code", "load", "packs_dir", "problem", "remove", "set_packs_dir", "setting_of",
           "template_for_translators"]
