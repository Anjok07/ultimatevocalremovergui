"""Translation support for the UI, including switching languages while it runs.

Every piece of visible text goes through ``tr`` so a QTranslator can
replace it. The English text is the source string and the key, so the
catalog in ``uvr6/ui/strings.py`` stays readable and no numeric ids are
needed. Setting keys, model names, architecture ids and the option values
that are written to settings files (``"Max Spec/Min Spec"``, ``"Vocals"``)
are never passed through ``tr``: they are compatibility values, not prose.

    from uvr6.ui.i18n import tr
    label = QLabel(tr(S.CHOOSE_MODEL_HELP))

``install_translator`` loads ``uvr6/ui/translations/uvr6_<lang>.qm`` for
the chosen language and installs it on the application. Call it before
the window is built. ``available_languages`` lists what is shipped, and
``language_choices`` adds the language packs the user installed
(``uvr6.ui.language_packs``).

Live switching: a widget whose text must follow the language registers
how to redo it with ``bind`` (any callable) or ``bind_text`` (a setter and
the source string). ``retranslate_all`` runs every registered callable
again after a new translator is installed, so the main window, the
Settings Guide, the Download Center, the Help window and the Finished
Results player update in place. Entries die with their widget. The
``PseudoTranslator`` lengthens every string, to check that longer
translations do not break the layout and that switching at runtime
reaches every window.
"""
from __future__ import annotations

import logging
import weakref
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QLocale, QObject, QTranslator
from PySide6.QtGui import QGuiApplication

log = logging.getLogger(__name__)

CONTEXT = "UVR"
TRANSLATIONS_DIR = Path(__file__).resolve().parent / "translations"
# every string of the application (tools/i18n/extract_strings.py writes it): what a translation is measured against
TEMPLATE_TS = Path(__file__).resolve().parent / "translations" / "uvr6_template.ts"
SYSTEM_LANGUAGE = "system"
DEFAULT_LANGUAGE = "en"
PACK_PREFIX = "pack:"       # the ui_language of an installed language pack is "pack:<code>" (uvr6.ui.language_packs)
# A translation is offered, and followed from the system language, only when it covers nearly all of
# the strings: a partial one gives a window that is half English.
MIN_COMPLETENESS = 0.9

_installed: list[QTranslator] = []
_current_language: str = DEFAULT_LANGUAGE
_own_catalog: tuple[str, QTranslator | None] | None = None      # own_words' shipped catalog, not installed
_current_pack: str = ""     # the ui_language of the pack in use, "" for English and the shipped languages
_QM_MAGIC = bytes.fromhex("3cb86418caef9c95cd211cbf60a1bddd")
_QM_HASHES_TAG = 0x42
_counts: dict[tuple, int] = {}


def _cached_count(path: Path, count) -> int:
    """``count(data)`` of a file, kept until the file changes. 0 when it cannot be read."""
    try:
        stat = path.stat()
    except OSError:
        return 0
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key not in _counts:
        try:
            _counts[key] = count(path.read_bytes())
        except OSError:
            _counts[key] = 0
    return _counts[key]


def _qm_messages(data: bytes) -> int:
    """The number of translated messages in a compiled .qm catalog (its hash table holds one entry
    of 8 bytes per message)."""
    if not data.startswith(_QM_MAGIC):
        return 0
    pos = len(_QM_MAGIC)
    while pos + 5 <= len(data):
        tag = data[pos]
        length = int.from_bytes(data[pos + 1:pos + 5], "big")
        if tag == _QM_HASHES_TAG:
            return length // 8
        pos += 5 + length
    return 0


def translation_completeness(qm: Path) -> float:
    """The share of the application's strings a compiled translation covers, from 0 to 1. 1 when
    the template is not there to compare with (the catalog is then taken as it is)."""
    total = _cached_count(Path(TEMPLATE_TS), lambda data: data.count(b"<message"))
    if total <= 0:
        return 1.0
    return min(1.0, _cached_count(Path(qm), _qm_messages) / total)


def tr(text: str, context: str = CONTEXT, n: int = -1) -> str:
    """Translate ``text`` (the English source string). Safe before a QCoreApplication exists."""
    if not text:
        return text
    if QCoreApplication.instance() is None:
        return text
    return QCoreApplication.translate(context, text, None, n)


def tr_noop(text: str) -> str:
    """Mark ``text`` as a source string without translating it here: it is translated later, where it
    is shown (tools/i18n/extract_strings.py collects it)."""
    return text


def available_languages() -> dict[str, str]:
    """language code -> display name for every shipped .qm that covers nearly all strings
    (``MIN_COMPLETENESS``), plus English."""
    found = {DEFAULT_LANGUAGE: "English"}
    directory = Path(TRANSLATIONS_DIR)
    if directory.is_dir():
        for qm in sorted(directory.glob("uvr6_*.qm")):
            code = qm.stem[len("uvr6_"):]
            if translation_completeness(qm) < MIN_COMPLETENESS:
                log.debug("translation %s left out: it covers %.0f%% of the strings", code,
                          100 * translation_completeness(qm))
                continue
            found[code] = language_name(code)
    return found


def language_choices() -> dict[str, str]:
    """ui_language value -> display name for the Language list: the shipped languages, then the
    installed packs under values of their own."""
    from uvr6.ui import language_packs

    found = available_languages()
    for code in language_packs.installed():
        found[language_packs.setting_of(code)] = language_packs.display_name(code)
    return found


# The name each shipped language has in its own tongue. Qt's own name for "es" is "español de
# España": a plain name reads better, and the Spanish is for every Spanish speaker,
# not only Spain.
LANGUAGE_NAMES = {"en": "English", "es": "Español", "fr": "Français", "de": "Deutsch", "it": "Italiano",
                  "pt": "Português", "ja": "日本語", "ko": "한국어", "zh": "简体中文", "ru": "Русский"}


def language_name(code: str) -> str:
    """The language's own name for a code ('es' gives 'Español')."""
    if code in LANGUAGE_NAMES:
        return LANGUAGE_NAMES[code]
    name = QLocale(code).nativeLanguageName()
    return (name[:1].upper() + name[1:]) if name else code


def resolve_language(setting: str) -> str:
    """Map the ui_language setting to a language code ('system' follows the OS)."""
    if setting and setting != SYSTEM_LANGUAGE:
        return setting
    name = QLocale.system().name()  # e.g. "pt_BR"
    languages = available_languages()
    if name in languages:
        return name
    short = name.split("_")[0]
    return short if short in languages else DEFAULT_LANGUAGE


def current_language() -> str:
    """The language code in effect ('en' when no translator is installed). A language pack gives the
    plain code of its language."""
    return _current_language


def current_choice() -> str:
    """The ui_language value in effect: ``current_language``, or "pack:<code>" for a language pack."""
    return _current_pack or _current_language


def own_words(text: str) -> str:
    """``tr`` without the language pack in use: the shipped translation of the pack's language, else English.
    For what the user has to be able to trust while a pack is in use, like the question that removes it."""
    global _own_catalog
    if not _current_pack:
        return tr(text)
    from uvr6.ui import language_packs

    code = language_packs.qt_words_code(language_packs.code_of(_current_pack))
    if _own_catalog is None or _own_catalog[0] != code:
        catalog = QTranslator()
        if code not in available_languages() or not catalog.load(str(Path(TRANSLATIONS_DIR) / f"uvr6_{code}.qm")):
            catalog = None
        _own_catalog = code, catalog
    catalog = _own_catalog[1]
    return (catalog.translate(CONTEXT, text) if catalog is not None else "") or text


def install_translator(app: QCoreApplication, language: str) -> bool:
    """Install the translator for ``language`` (a code or 'system'). Returns True when one loaded.

    Does not retranslate existing windows: call ``retranslate_all`` after it
    (``switch_language`` does both)."""
    global _current_language
    remove_translators(app)
    if str(language).startswith(PACK_PREFIX):
        return install_pack(app, str(language))
    code = resolve_language(language)
    _current_language = DEFAULT_LANGUAGE
    if isinstance(app, QGuiApplication):        # UVR_CLI has no window and needs no fonts
        from uvr6.ui import theme

        theme.prefer_japanese(code == "ja")
    if code == DEFAULT_LANGUAGE:
        return False
    qm = Path(TRANSLATIONS_DIR) / f"uvr6_{code}.qm"
    if code not in available_languages():
        # not shipped, or too incomplete to be offered (a language saved before it was dropped)
        log.warning("no complete translation for %s (%s)", code, qm)
        return False
    translator = QTranslator(app)
    if not qm.is_file() or not translator.load(str(qm)):
        log.warning("no translation for %s (%s)", code, qm)
        return False
    _add_translator(app, translator, code)
    _current_language = code
    return True


def install_pack(app: QCoreApplication, setting: str, only=None) -> bool:
    """``install_translator`` for a language pack. A pack that was removed, or that no longer passes the
    check, means English. ``only``: the few English texts this process shows (the splash)."""
    global _current_language, _current_pack
    from uvr6.ui import language_packs

    code = language_packs.code_of(setting)
    translator = None
    try:
        translator = language_packs.PackTranslator(language_packs.load(code, only))
    except language_packs.PackRefused as e:
        log.warning("the language pack %s can't be used, UVR is in English: %s", code or "?", e)
    language = language_packs.base_code(code) if translator is not None else DEFAULT_LANGUAGE
    if isinstance(app, QGuiApplication):
        from uvr6.ui import theme

        theme.prefer_japanese(language == "ja")
    if translator is None:
        return False
    _add_translator(app, translator, language_packs.qt_words_code(code))
    _current_language, _current_pack = language, setting
    return True


def _add_translator(app: QCoreApplication, translator: QTranslator, code: str) -> None:
    """Install a loaded translator, and Qt's own words for ``code`` where UVR ships them."""
    # Qt's own words (Yes, No, OK, Cancel, Save, Close, the menu of a text field) come from Qt's own
    # catalog, shipped beside ours: without it they stay English in every language.
    # First in, so our own catalog is asked first.
    qt_qm = Path(TRANSLATIONS_DIR) / f"qtbase_{code}.qm"
    qt_words = QTranslator(app)
    if qt_qm.is_file() and qt_words.load(str(qt_qm)):
        app.installTranslator(qt_words)
        _installed.append(qt_words)
    else:
        log.warning("Qt's own words stay English for %s (%s)", code, qt_qm)
    app.installTranslator(translator)
    _installed.append(translator)


def switch_language(app: QCoreApplication, language: str) -> bool:
    """Install the translator for ``language`` and retranslate every open window."""
    loaded = install_translator(app, language)
    retranslate_all()
    return loaded


def remove_translators(app: QCoreApplication) -> None:
    global _current_language, _current_pack
    for translator in _installed:
        app.removeTranslator(translator)
    _installed.clear()
    _current_language, _current_pack = DEFAULT_LANGUAGE, ""


# ------------------------------------------------------------------ live retranslation
class _Registry:
    """Callables to run again after the language changed, grouped by the QObject they serve."""

    def __init__(self) -> None:
        self._entries: dict[int, tuple[weakref.ReferenceType, list[tuple[Callable[[], None], str | None]]]] = {}

    def bind(self, owner: QObject, fn: Callable[[], None], tag: str | None = None) -> None:
        key = id(owner)
        entry = self._entries.get(key)
        if entry is None or entry[0]() is None:
            try:
                ref = weakref.ref(owner)
            except TypeError:
                ref = lambda: owner  # noqa: E731  (not weak referenceable, keep it)
            self._entries[key] = (ref, [])
            try:
                owner.destroyed.connect(lambda *_a, k=key: self._entries.pop(k, None))
            except (AttributeError, RuntimeError):
                pass
        self._entries[key][1].append((fn, tag))

    def retranslate_all(self, tag: str | None = None) -> None:
        """Run every binding again, or only the ones registered under ``tag``."""
        for key, (ref, fns) in list(self._entries.items()):
            owner = ref()
            if owner is None:
                self._entries.pop(key, None)
                continue
            for fn, fn_tag in list(fns):
                if tag is not None and fn_tag != tag:
                    continue
                try:
                    fn()
                except RuntimeError:
                    # the C++ object is gone, drop the owner
                    self._entries.pop(key, None)
                    break

    def count(self) -> int:
        return sum(len(fns) for _ref, fns in self._entries.values())

    def clear(self) -> None:
        self._entries.clear()


_registry = _Registry()


def bind(owner: QObject, fn: Callable[[], None], tag: str | None = None) -> None:
    """Run ``fn`` now and again after every language change, for as long as ``owner`` lives."""
    fn()
    _registry.bind(owner, fn, tag)


def bind_text(widget: QObject, source: str, setter: str | Callable[[str], None] = "setText",
              transform: Callable[[str], str] | None = None) -> None:
    """Set a widget's text to tr(source) now and after every language change.

    ``setter`` is a method name on the widget (setText, setToolTip, setWindowTitle,
    setPlaceholderText) or a callable. ``transform`` post processes the translated text
    (str.title, theme.heading_text ...)."""
    if not source:
        return
    call = getattr(widget, setter) if isinstance(setter, str) else setter

    def apply() -> None:
        text = tr(source)
        call(transform(text) if transform else text)

    bind(widget, apply)


HEADING_TAG = "heading"
_headings_follow_theme = False


def bind_heading(widget: QObject, source: str, setter: str | Callable[[str], None] = "setText") -> None:
    """A heading (a group title, a section label) in the case of the theme: set now, after every
    language change and after every theme change (``theme.heading_text`` decides the case)."""
    global _headings_follow_theme
    from uvr6.ui import theme

    if not source:
        return
    call = getattr(widget, setter) if isinstance(setter, str) else setter

    def apply() -> None:
        call(theme.heading_text(tr(source)))

    bind(widget, apply, HEADING_TAG)
    if not _headings_follow_theme:
        _headings_follow_theme = True
        theme.notifier.changed.connect(refresh_headings)


def refresh_headings() -> None:
    """Set every heading again (the theme changed its case)."""
    _registry.retranslate_all(HEADING_TAG)


def retranslate_all() -> None:
    """Re-run every registered text binding (after install_translator)."""
    _registry.retranslate_all()


def binding_count() -> int:
    return _registry.count()


class PseudoTranslator(QTranslator):
    """Returns a lengthened, bracketed version of every string: [Ţĥé šţŕíñĝ ~~~].

    Used to check layouts with longer text. Install with app.installTranslator(PseudoTranslator(app)).
    """

    MAP = str.maketrans("aeiouyAEIOUY", "àéíóúýÀÉÍÓÚÝ")

    def __init__(self, parent=None, growth: float = 0.35):
        super().__init__(parent)
        self.growth = growth

    def isEmpty(self) -> bool:  # noqa: N802 (Qt name)
        return False

    def translate(self, context: str, source: str, disambiguation: str | None = None, n: int = -1) -> str:  # noqa: N802
        if not source:
            return source
        extra = "~" * max(1, int(len(source) * self.growth))
        return f"[{source.translate(self.MAP)} {extra}]"


def install_pseudo_translator(app: QCoreApplication, growth: float = 0.35) -> PseudoTranslator:
    global _current_language
    remove_translators(app)
    translator = PseudoTranslator(app, growth)
    app.installTranslator(translator)
    _installed.append(translator)
    _current_language = "pseudo"
    return translator
