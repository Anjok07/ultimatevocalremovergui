"""The Help window (UVR5 "Information Guide", menu_help).

A sidebar on the left, a scrollable page on the right, like the Settings
Guide. The Guide page holds every section of ``uvr6.ui.help_content`` one
under the other, and the sidebar lists the sections under "Guide" so a
click jumps to one. The search box above the sidebar filters the Guide to
the matching entries. Credits, Resources, License and Additional
Information are the four tabs UVR5 had.

Every page is one rich text document in a QTextBrowser, not a tree of
widgets, so the whole window holds a few dozen QObjects and is cheap to
build and to restyle. A search is one rebuild with the matching entries
only, and a theme or scale change rebuilds the document with the new
colors and sizes, because the stylesheet's label rules do not reach
inside a document: the colors and point sizes come from the theme
tokens.

Entries whose option lives in the Settings Guide carry an "Open in
Settings" link that emits ``open_settings_requested(page)``. The Models
section carries "Open Download Center", which emits
``open_download_center_requested``. Web links open in the browser.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass
from urllib.parse import quote

from PySide6.QtCore import QRectF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QColor, QDesktopServices, QFont, QIcon, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QShortcut, QTextCursor,
    QTextDocument, QTextOption,
)
from PySide6.QtWidgets import (
    QApplication, QFrame, QHBoxLayout, QListWidget, QListWidgetItem, QStackedWidget, QTextBrowser, QVBoxLayout, QWidget,
)

from uvr6.ui import help_content, theme
from uvr6.ui import strings as S
from uvr6.ui.help_content import CreditGroup, HelpEntry, HelpSection, Resource
from uvr6.ui.i18n import tr, tr_noop
from uvr6.ui.widgets.common import SearchField, pixmap

# Page names double as the sidebar labels (through tr) and as the keys show_page takes.
PAGE_GUIDE = tr_noop("Guide")
PAGE_CREDITS = S.CREDITS_TEXT
PAGE_RESOURCES = S.RESOURCES_TEXT
PAGE_LICENSE = S.LICENSE_TEXT_TITLE
PAGE_BULLETIN = S.ADDITIONAL_INFORMATION_TEXT
PAGES = [PAGE_GUIDE, PAGE_CREDITS, PAGE_RESOURCES, PAGE_LICENSE, PAGE_BULLETIN]

NAV_PAGE = "page"
NAV_SECTION = "section"
KIND_ROLE = Qt.UserRole
VALUE_ROLE = Qt.UserRole + 1
# The sidebar's width and the page's margins are the rules every secondary surface shares
# (uvr6.ui.windows): the page's top margin is the document margin (Qt drops the top margin of a
# document's first block), the side margin is the document margin plus the body's own.
SEARCH_DEBOUNCE_MS = 150   # the Guide is rebuilt once the typing pauses, not per keystroke
TAB_STOP_SETTLE_MS = 40     # a resize's tab stops follow once the width has stood for this long
PLACE_SETTLE_MS = 80        # the reader's place is read once a scroll has paused for this long
PARAGRAPH_GAP = 12          # the room above a Guide entry's second and later paragraphs, a blank line, before the UI scale
_URL_RE = re.compile(r"https?://[^\s<>\"']+")

# The links of the Guide document: an "Open in Settings" link is uvr:settings/<page>, the
# Download Center link is uvr:download-center. Web links keep their http(s) URL.
LINK_SCHEME = "uvr"
SETTINGS_LINK_PATH = "settings/"
DOWNLOAD_CENTER_LINK_PATH = "download-center"
# Every section heading and every entry carries an anchor for scrollToAnchor. An entry's anchor
# is its help topic key. Four section keys are also topic keys (download_center, output_stems ...),
# so the section anchors take a prefix no topic key has.
SECTION_ANCHOR_PREFIX = "section-"
CREDITS_PICTURE = "credits.png"  # the default picture, and the document's own name for whichever picture it shows
CREDITS_PICTURE_WIDTH = 173     # logical pixels at the normal text size
CREDITS_PICTURE_RADIUS = 8      # its rounded corners, the same unit
# Each theme's own colouring of the credits picture (files in img/credits, 880 pixels square). A theme
# not listed shows the default picture, whose cyan is the one UVR Dark, UVR Ultra Dark, UVR Classic,
# UVR Obsidian and UVR Graphite use. Every light theme is listed, so a light page never shows the
# dark picture.
CREDITS_PICTURES: dict[str, str] = {
    theme.UVR_MIDNIGHT.name: "credits/midnight.jpg",
    theme.UVR_TEAL.name: "credits/teal.jpg",
    theme.UVR_EMERALD.name: "credits/emerald.jpg",
    theme.UVR_VIOLET.name: "credits/violet.jpg",
    theme.UVR_COBALT.name: "credits/cobalt.jpg",
    theme.UVR_AMBER.name: "credits/amber.jpg",
    theme.UVR_LIGHT.name: "credits/light.jpg",
    theme.UVR_ULTRA_LIGHT.name: "credits/light.jpg",
    theme.UVR_CLASSIC_LIGHT.name: "credits/light.jpg",
    theme.UVR_OBSIDIAN_LIGHT.name: "credits/light.jpg",
    theme.UVR_SILVER.name: "credits/light.jpg",
    theme.UVR_PEARL.name: "credits/pearl.jpg",
    theme.UVR_SEAFOAM.name: "credits/seafoam.jpg",
    theme.UVR_EMERALD_LIGHT.name: "credits/emerald_light.jpg",
    theme.UVR_LAVENDER.name: "credits/lavender.jpg",
    theme.UVR_COBALT_LIGHT.name: "credits/cobalt_light.jpg",
    theme.UVR_AMBER_LIGHT.name: "credits/amber_light.jpg",
}


def credits_picture(theme_name: str) -> str:
    """The picture file (under img) the Credits page shows in ``theme_name``."""
    return CREDITS_PICTURES.get(theme_name, CREDITS_PICTURE)


def open_url(url: str) -> None:
    QDesktopServices.openUrl(QUrl(url))


def linkify(text: str) -> str:
    """Plain text to rich text with clickable URLs (UVR5 auto_hyperlink), in the current theme's accent."""
    accent = theme.current().accent
    parts = []
    last = 0
    for match in _URL_RE.finditer(text):
        url = match.group(0).rstrip(".,;:!?)")
        end = match.start() + len(url)
        parts.append(html.escape(text[last:match.start()]))
        parts.append(f'<a href="{html.escape(url)}" style="color: {accent}">{html.escape(url)}</a>')
        last = end
    parts.append(html.escape(text[last:]))
    return '<div style="white-space: pre-wrap">' + "".join(parts) + "</div>"


# ------------------------------------------------------------------ the documents
def section_anchor(key: str) -> str:
    """The anchor of a section heading in the Guide document."""
    return SECTION_ANCHOR_PREFIX + key


def entry_anchor(section_key: str, entry: HelpEntry) -> str:
    """The anchor of an entry: its help topic key, or a slug of its title for an entry without one."""
    if entry.key:
        return entry.key
    slug = re.sub(r"[^a-z0-9]+", "-", entry.title.casefold()).strip("-")
    return f"entry-{section_key}-{slug}"


def settings_link(page: str) -> str:
    """The href of an "Open in Settings" link (the page key, never translated)."""
    return f"{LINK_SCHEME}:{SETTINGS_LINK_PATH}{quote(page)}"


def download_center_link() -> str:
    return f"{LINK_SCHEME}:{DOWNLOAD_CENTER_LINK_PATH}"


@dataclass(frozen=True)
class GuideEntry:
    """Where an entry sits in the Guide: its section, the entry itself and its anchor."""

    section_key: str
    entry: HelpEntry
    anchor: str


def document_stylesheet() -> str:
    """The pages' CSS from the theme tokens: the colors, fonts and point sizes the stylesheet gives
    the equivalent labels (the TITLE, the GROUP HEADING for the section headings, the SUPPORTING
    text, the LINK) and the spacing in scaled pixels. Rebuilt on every theme or scale change.

    The rule between entries is an hr, which Qt draws in its background color (an hr takes no
    other color) inside a block one pixel of font tall, so the line is one pixel thick.
    The anchor and gap blocks are the same tiny blocks: a jump to a section or an
    entry puts its block at the top of the viewport, so an anchor sits a little above its heading
    or rule and the jump leaves some room above it. The margins add up to this rhythm:
    text to rule 12, rule to title 9, title to text 4, text to the next heading 34."""
    t = theme.current()
    label = theme.label_font_family()
    px = theme.pixel
    # the GROUP HEADING of the stylesheet: SemiBold with a touch of tracking in mixed case, UVR5's
    # capitals at their own weight and letter spacing in UVR Classic (no rule under it in a document)
    heading_weight = t.section_weight if t.uppercase_headings else max(t.section_weight, 600)
    tracking = "1px" if t.uppercase_headings else "0.3px"
    title_tracking = "1px" if t.uppercase_headings else "0.2px"
    # capital headings drawn by the text's format, the words kept: a screen reader
    # and a search of the guide read words, as with the labels' font (uvr6.ui.caps_headings)
    caps = " text-transform: uppercase;" if t.uppercase_headings else ""
    group_look = (f"color: {t.heading}; font-family: '{label}'; font-size: {t.section_pt}pt;"
                  f" font-weight: {heading_weight}; letter-spacing: {tracking};{caps}")
    # the Credits' group headings: the same look, a size above the names they stand over
    credit_group_look = group_look.replace(f"font-size: {t.section_pt}pt;", f"font-size: {t.base_pt + 2:g}pt;")
    return (
        f"p {{ margin-top: 0px; margin-bottom: 0px; color: {t.text}; }}\n"
        f"a {{ color: {t.accent}; text-decoration: none; }}\n"
        f"p.title {{ color: {t.text}; font-family: '{label}'; font-size: {t.title_pt}pt;"
        f" font-weight: {max(t.section_weight, 500)}; letter-spacing: {title_tracking}; }}\n"
        f"p.status {{ color: {t.text_dim}; font-size: {t.small_pt}pt; margin-top: {t.panel_gap}px; }}\n"
        f"p.gap {{ font-size: 1px; margin-top: {px(16)}px; }}\n"
        f"p.gap-first {{ font-size: 1px; margin-top: {px(3)}px; }}\n"
        f"p.heading {{ color: {t.heading}; font-family: '{label}'; font-size: {t.section_pt}pt;"
        f" font-weight: {heading_weight}; letter-spacing: {tracking}; margin-top: {px(16)}px; white-space: pre-wrap;{caps} }}\n"
        f"p.intro {{ color: {t.text_dim}; font-size: {t.small_pt}pt; margin-top: {px(6)}px; }}\n"
        f"p.anchor {{ font-size: 1px; margin-top: 1px; }}\n"
        f"div.rule {{ font-size: 1px; }}\n"
        f"hr {{ background-color: {t.border_soft}; margin-top: {px(8)}px; margin-bottom: 0px; }}\n"
        f"hr.first {{ margin-top: {px(6)}px; }}\n"
        f"hr.wide {{ margin-top: {px(18)}px; }}\n"
        # An entry's title stands out from its text by its size as well as its weight, so the
        # guide is easy to scan.
        f"p.entry {{ color: {t.text}; font-size: {t.base_pt + 1.5:g}pt; font-weight: 600;"
        f" margin-top: {px(10)}px; white-space: pre-wrap; }}\n"
        f"a.action {{ font-size: {t.base_pt}pt; font-weight: 400; }}\n"
        f"p.text {{ margin-top: {px(4)}px; white-space: pre-wrap; }}\n"
        # a paragraph after another paragraph or a list starts a new thought: a blank line's room
        # above it, so an entry never reads as one block
        f"p.text-next {{ margin-top: {px(PARAGRAPH_GAP)}px; white-space: pre-wrap; }}\n"
        # the lists of an entry (a "- " or "1. " line of its text): one indent, the items a touch apart
        f"ul, ol {{ margin-top: {px(2)}px; margin-bottom: 0px; margin-left: 0px; -qt-list-indent: 1; }}\n"
        f"li {{ color: {t.text}; margin-top: {px(3)}px; margin-bottom: 0px; }}\n"
        # the small pages: a credit's name, its message, a resource's link and its address
        f"p.picture {{ margin-top: {px(12)}px; }}\n"
        f"p.group {{ {group_look} margin-top: {px(20)}px; }}\n"
        # the Credits page's first heading, the one above the picture: the picture's own gap below the title
        # the Credits page reads in four steps: a group's heading, a person's name, the line under it,
        # and the closing note, each smaller or softer than the one before
        f"p.group-top {{ {credit_group_look} margin-top: {px(12)}px; }}\n"
        f"p.credit-group {{ {credit_group_look} margin-top: {px(36)}px; margin-bottom: {px(2)}px; }}\n"
        f"a.credit {{ color: {t.heading}; }}\n"
        f"p.item {{ color: {t.heading}; margin-top: {px(8)}px; margin-left: {px(CREDITS_SIDE)}px;"
        f" margin-right: {px(CREDITS_SIDE)}px; }}\n"
        f"p.item-first {{ color: {t.heading}; margin-top: {px(22)}px; margin-left: {px(CREDITS_SIDE)}px;"
        f" margin-right: {px(CREDITS_SIDE)}px; }}\n"
        # the Credits' names and lines keep a narrower column, so a long one wraps
        f"p.name {{ color: {t.heading}; font-weight: 600; margin-top: {px(16)}px; margin-left: {px(CREDITS_SIDE)}px;"
        f" margin-right: {px(CREDITS_SIDE)}px; }}\n"
        f"p.name-core {{ color: {t.heading}; font-weight: 600; margin-top: {px(12)}px; }}\n"
        f"p.message {{ color: {t.text_dim}; margin-top: {px(4)}px; margin-left: {px(CREDITS_SIDE)}px;"
        f" margin-right: {px(CREDITS_SIDE)}px; }}\n"
        # the Credits page's last line, the one that points to the License page
        f"p.note {{ color: {t.text_dim}; font-size: {t.small_pt}pt; margin-top: {px(36)}px; margin-left: {px(CREDITS_SIDE)}px;"
        f" margin-right: {px(CREDITS_SIDE)}px; }}\n"
        f"p.link {{ margin-top: {px(19)}px; }}\n"
        f"p.description {{ margin-top: {px(17)}px; white-space: pre-wrap; }}\n"
        f"p.address {{ color: {t.text_dim}; font-size: {t.small_pt}pt; margin-top: {px(12)}px; }}\n"
        f"p.address-more {{ color: {t.text_dim}; font-size: {t.small_pt}pt; margin-top: {px(4)}px; }}\n"
        f"p.body {{ margin-top: {t.panel_gap}px; white-space: pre-wrap; }}\n"
    )


def page_html(title: str, body: str) -> str:
    from uvr6.ui.windows import surface_margins

    side, top = surface_margins()
    margin = max(0, side - top)      # the document margin is the top margin: the body adds the rest at the sides
    return (f"<html><body style='margin-left: {margin}px; margin-right: {margin}px'>"
            f"<p class='title'>{html.escape(title)}</p>{body}</body></html>")


def _rule_html(kind: str = "") -> str:
    """A one pixel rule in the theme's soft border color (``kind`` picks the margin above it). The
    div sets the tiny font the hr's block takes its height from, the hr takes the margin: Qt
    honors neither on the other element."""
    return f"<div class='rule'><hr class='{kind}'/></div>"


def _anchor_html(anchor: str, kind: str = "anchor") -> str:
    return f"<p class='{kind}'><a name='{html.escape(anchor)}'></a>&nbsp;</p>"


# room on each side of the Credits' names and lines (scaled with the text)
CREDITS_SIDE = 100


def _link_html(href: str, text: str, tooltip: str = "", css_class: str = "", whole: bool = False) -> str:
    """A link. ``whole`` keeps its words together: a link set against the right edge of a title
    then moves to the next line whole when the two do not fit on one, instead of breaking inside."""
    attributes = f"href='{html.escape(href)}'"
    if tooltip:
        attributes += f" title='{html.escape(tooltip)}'"
    if css_class:
        attributes += f" class='{css_class}'"
    label = html.escape(text)
    if whole:
        label = label.replace(" ", "&nbsp;")
    return f"<a {attributes}>{label}</a>"


def text_html(text: str) -> str:
    """An entry's text as blocks: a paragraph per line, the "- " lines as a bulleted list and the
    numbered lines as a numbered one (``help_content.text_blocks``). Real lists, so the items hang
    under their bullets and a screen reader says where a list starts and how long it is.

    The first paragraph sits under the entry's title. Every later paragraph is set a blank line
    apart (``p.text-next``), while a list stays close to the line that leads into it."""
    parts = []
    for kind, lines in help_content.text_blocks(text):
        if kind == help_content.BLOCK_PARAGRAPH:
            parts.append(f"<p class='{'text-next' if parts else 'text'}'>{html.escape(lines[0])}</p>")
        else:
            items = "".join(f"<li>{html.escape(line)}</li>" for line in lines)
            parts.append(f"<{kind}>{items}</{kind}>")
    return "".join(parts)


BULLET_GAP_STRETCH = 250


def widen_bullet_gaps(document) -> None:
    """Qt draws a list's bullet one space before the item's
    words, about 3 px, which reads as no gap at all. Qt takes that space from the list line's own
    character format, which no word uses, so that format alone gets a wide font stretch: the gap grows
    to about half a letter at any text size (it is the font's own space, so it follows the Windows
    text factor and the Text Size). The bullet keeps its size and height, the words and their wrapped
    lines keep their place, and the lists stay real lists for screen readers.

    Bullet lists only: a numbered list draws its number in that same
    format, so the stretch would distort the number. Numbers keep their own width and gap."""
    from PySide6.QtGui import QTextCharFormat, QTextListFormat

    bullets = (QTextListFormat.Style.ListDisc, QTextListFormat.Style.ListCircle, QTextListFormat.Style.ListSquare)
    stretch = QTextCharFormat()
    stretch.setFontStretch(BULLET_GAP_STRETCH)
    cursor = QTextCursor(document)
    cursor.beginEditBlock()
    block = document.begin()
    while block.isValid():
        text_list = block.textList()
        if text_list is not None and text_list.format().style() in bullets:
            cursor.setPosition(block.position())
            cursor.mergeBlockCharFormat(stretch)
        block = block.next()
    cursor.endEditBlock()


def entry_html(section_key: str, entry: HelpEntry, first: bool) -> str:
    """One entry: its anchor and the rule above it, the bold title with the "Open in Settings" link
    set against the right edge (after a tab, see _DocumentPage.apply_tab_stops) when the option
    lives in the Settings Guide, then the text."""
    title = html.escape(entry.title)
    if entry.settings_page:
        link = _link_html(settings_link(entry.settings_page), f"{tr('Open in Settings')}: {tr(entry.settings_page)}",
                          tr("Opens the Settings Guide on the page with this option"), "action", whole=True)
        title = f"{title}\t{link}"
    return (_anchor_html(entry_anchor(section_key, entry)) + _rule_html("first" if first else "")
            + f"<p class='entry'>{title}</p>{text_html(entry.text)}")


def section_html(section: HelpSection, entries: list[HelpEntry], first: bool) -> str:
    """A section: its anchor, the heading (with the Download Center link on the Download Center
    section), the intro and the entries given (the ones a search kept)."""
    heading = html.escape(theme.heading_text(section.title))
    if section.key == help_content.SECTION_DOWNLOADS:
        heading += "\t" + _link_html(download_center_link(), tr("Open Download Center"), tr("Opens the Download Center"), "action",
                                     whole=True)
    parts = [_anchor_html(section_anchor(section.key), "gap-first" if first else "gap"),
             f"<p class='heading'>{heading}</p>", f"<p class='intro'>{html.escape(section.intro)}</p>"]
    for index, entry in enumerate(entries):
        parts.append(entry_html(section.key, entry, first=index == 0))
    return "".join(parts)


def guide_html(sections: list[HelpSection], keep: set[tuple[str, str]] | None, status: str = "") -> str:
    """The whole Guide as one document: the title, the search status when there is one, then
    every section that still has entries after the filter (``keep`` holds the (section key,
    entry title) pairs to show, None shows everything)."""
    parts = []
    if status:
        parts.append(f"<p class='status'>{html.escape(status)}</p>")
    first = True
    for section in sections:
        entries = [e for e in section.entries if keep is None or (section.key, e.title) in keep]
        if not entries:
            continue
        parts.append(section_html(section, entries, first))
        first = False
    return page_html(tr("Guide"), "".join(parts))


class _PageBrowser(QTextBrowser):
    """A QTextBrowser that says when its width changed, so the right tab stops of its page follow."""

    width_changed = Signal()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if event.oldSize().width() != event.size().width():
            self.width_changed.emit()


class _DocumentPage(QWidget):
    """A page that is one rich text document: a title, then what ``body_html`` composes.

    The document is rebuilt on a theme or scale change (``rescale``), since its colors and sizes
    are written into it. Web links open in the browser, a subclass routes its own links."""

    def __init__(self, title: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.title = title
        self._pending_anchor: str | None = None
        self._jump_value = -1  # where the last jump left the scroll bar (see _on_width_settled)
        # the reader's place (see _rebuild_in_place): the block at the top of the view and the share
        # of it scrolled past, noted whenever the page scrolls, and the place a Text Size change
        # is holding until the window's width has settled
        self._reading: tuple | None = None
        self._composing = False
        self._held_place: tuple | None = None
        self._held_value = -1
        self._stale = False  # a theme or scale change reached the page while it was hidden
        self.rebuilds = 0   # how many times the document was composed
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.browser = _PageBrowser()
        self.browser.setFrameShape(QFrame.NoFrame)
        self.browser.setAccessibleName(title)
        self.browser.setOpenLinks(False)            # the links are ours: anchorClicked routes them
        self.browser.setOpenExternalLinks(False)
        self.browser.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.browser.anchorClicked.connect(self._on_anchor_clicked)
        self._place_timer = QTimer(self)
        self._place_timer.setSingleShot(True)
        self._place_timer.setInterval(PLACE_SETTLE_MS)
        self._place_timer.timeout.connect(self._note_place)
        self.browser.verticalScrollBar().valueChanged.connect(self._on_scrolled)
        # the wheel, the keys and a drag of the bar (never a value set by code): the reader moved
        self.browser.verticalScrollBar().actionTriggered.connect(self._on_reader_scrolled)
        # a live resize sends a width per frame: the tab stops (a walk over every block) follow once
        # the width has settled for a moment
        self._tab_timer = QTimer(self)
        self._tab_timer.setSingleShot(True)
        self._tab_timer.setInterval(TAB_STOP_SETTLE_MS)
        self._tab_timer.timeout.connect(self._on_width_settled)
        self.browser.width_changed.connect(self._tab_timer.start)
        document = self.browser.document()
        document.setUndoRedoEnabled(False)  # the tab stops are set through a cursor: no undo history for them
        outer.addWidget(self.browser)
        self._scroll_timer = QTimer(self)
        self._scroll_timer.setSingleShot(True)
        self._scroll_timer.setInterval(0)
        self._scroll_timer.timeout.connect(self._scroll_to_pending)
        theme.notifier.changed.connect(self.rescale)

    def body_html(self) -> str:
        """The page under its title. A subclass composes it from its content."""
        return ""

    def document_html(self) -> str:
        """The whole document: the title, then the body."""
        return page_html(self.title, self.body_html())

    def rebuild(self) -> None:
        """Compose the document for the current theme and scale: one setHtml."""
        from uvr6.ui.windows import surface_margins

        t = theme.current()
        font = QFont(theme.main_font_family())
        font.setPointSizeF(t.base_pt)
        # the application's own way of drawing letters (no hinting on Windows): with a font's
        # default hinting the guide's words run together at the largest Text Sizes
        font.setHintingPreference(QApplication.font().hintingPreference())
        # the window's letter spacing, so the guide reads as the rest and keeps its
        # line breaks, and so its scroll place, through a theme change
        font.setLetterSpacing(QFont.PercentageSpacing, t.letter_spacing)
        document = self.browser.document()
        composing, self._composing = self._composing, True
        try:
            document.setDefaultFont(font)
            document.setDocumentMargin(surface_margins()[1])
            document.setDefaultStyleSheet(document_stylesheet())
            self.browser.setHtml(self.document_html())
            widen_bullet_gaps(document)
            self.apply_tab_stops()
        finally:
            self._composing = composing
        self._stale = False
        self._reading = None        # a new document opens at its top
        self._held_place = None
        self.rebuilds += 1

    def apply_tab_stops(self) -> None:
        """A right aligned tab stop near the page's right edge on every block with a tab, so a
        title's link sits against the right edge (inset by a button's padding, which also
        leaves the glyphs room at a fractional font size: a stop at the exact edge wraps the
        link's last word). A document has no stretch between two texts, so a tab stop takes
        its place. It follows the width."""
        from uvr6.ui.windows import surface_margins

        width = self.browser.viewport().width() - 2 * surface_margins()[0] - theme.pixel(4)
        if width <= 0:
            return
        document = self.browser.document()
        cursor = QTextCursor(document)
        cursor.beginEditBlock()
        block = document.begin()
        while block.isValid():
            if "\t" in block.text():
                fmt = block.blockFormat()
                fmt.setTabPositions([QTextOption.Tab(width, QTextOption.RightTab)])
                cursor.setPosition(block.position())
                cursor.setBlockFormat(fmt)
            block = block.next()
        cursor.endEditBlock()

    def rescale(self) -> None:
        """A theme or scale change: the same document with the new colors and sizes, kept at the
        same scroll position. A page that is not on screen rebuilds when it is next shown, so a
        switch composes only the document in view."""
        if not self.isVisible():
            self._stale = True
            return
        self._rebuild_in_place()

    def _rebuild_in_place(self) -> None:
        """The same document at the new sizes, with the reader where they were. The scroll bar's
        number is kept, which is the same place while the sizes are the same (a theme change).
        After a Text Size change the same number is other text. So the reader's
        place is the block at the top of the view, and how far into it: a jump the reader has not
        scrolled away from is made again, any other place is found again by its block.

        The place is the one noted after the page last scrolled (``_note_place``), not one read
        here: the new stylesheet has laid the old document out in the new font by now, under the
        same number."""
        bar = self.browser.verticalScrollBar()
        value = bar.value()
        at_jump = self._pending_anchor is not None and value == self._jump_value
        place = None if at_jump or value <= 0 else self._reading
        self._composing = True
        try:
            self.rebuild()
            bar.setValue(value)
            if at_jump:
                self._scroll_to_pending()
            elif place is not None:
                self._go_to_place(place)
        finally:
            self._composing = False
        self._place_timer.stop()
        self._reading = place if place is not None else self._place()
        # the window may still take the new Text Size's width: once more when it has settled
        self._held_place, self._held_value = place, bar.value()

    def _on_scrolled(self, *_args) -> None:
        """The page scrolled: the place is read once the scrolling has paused (a walk over the
        blocks, and the Guide has thousands, so not at every step of a scroll)."""
        if not self._composing:
            self._place_timer.start()
            bar = self.browser.verticalScrollBar()
            if bar.value() < bar.maximum():
                self._held_place = None     # a jump, or the reader (a number pushed up to a shorter
                                            # document's end is the layout's doing, and still held)

    def _on_reader_scrolled(self, *_args) -> None:
        self._held_place = None     # the place is the reader's from here on

    def _note_place(self) -> None:
        self._reading = self._place()

    def _place(self) -> tuple[int, float] | None:
        """The block at the top of the view and the share of it that is scrolled past (None at
        the top of the page, which stays the top)."""
        value = self.browser.verticalScrollBar().value()
        if value <= 0:
            return None
        document = self.browser.document()
        layout = document.documentLayout()
        block = document.begin()
        while block.isValid():
            rect = layout.blockBoundingRect(block)
            if rect.bottom() > value:
                return block.blockNumber(), max(0.0, value - rect.top()) / max(1.0, rect.height())
            block = block.next()
        return None

    def _go_to_place(self, place: tuple[int, float]) -> None:
        number, share = place
        document = self.browser.document()
        block = document.findBlockByNumber(number)
        if not block.isValid():
            return
        rect = document.documentLayout().blockBoundingRect(block)
        self.browser.verticalScrollBar().setValue(round(rect.top() + share * rect.height()))

    def ensure_fresh(self) -> None:
        """The document for the current theme and scale, composed now if a change reached the page
        while it was hidden."""
        if self._stale:
            self._rebuild_in_place()

    def showEvent(self, event) -> None:  # noqa: N802
        self.ensure_fresh()
        super().showEvent(event)

    def plain_text(self) -> str:
        self.ensure_fresh()
        return self.browser.toPlainText()

    def links(self) -> list[str]:
        """Every link's href, in page order."""
        found = []
        block = self.browser.document().begin()
        while block.isValid():
            it = block.begin()
            while not it.atEnd():
                href = it.fragment().charFormat().anchorHref()
                if href and href not in found:
                    found.append(href)
                it += 1
            block = block.next()
        return found

    # ------------------------------------------------------------------ scrolling
    def scroll_to_top(self) -> None:
        self._pending_anchor = None
        self._held_place = None
        self.browser.verticalScrollBar().setValue(0)

    def scroll_to_anchor(self, anchor: str) -> None:
        """Put the block carrying ``anchor`` at the top of the viewport."""
        self._pending_anchor = anchor
        self._held_place = None
        self._scroll_to_pending()
        # The layout is only right once the page has been shown at its size, so once more then.
        self._scroll_timer.start()

    def _scroll_to_pending(self) -> None:
        if self._pending_anchor is not None:
            self.browser.scrollToAnchor(self._pending_anchor)
            self._jump_value = self.browser.verticalScrollBar().value()

    def _on_width_settled(self) -> None:
        """The tab stops for the settled width. A title whose link wrapped at the old stop takes one
        line again, so the text above a jump moves: a jump the reader has not scrolled away from is
        made again (F1 on a window that was just opened lands on its topic, not below it)."""
        self.apply_tab_stops()
        bar = self.browser.verticalScrollBar()
        if self._pending_anchor is not None and bar.value() == self._jump_value:
            self._scroll_to_pending()
        elif self._held_place is not None:
            # held since a Text Size change and not scrolled by the reader since. The number may
            # have moved all the same: a wider window makes the document shorter, and a place near
            # its end was pushed up to the new end
            place = self._held_place
            self._composing = True
            try:
                self._go_to_place(place)
            finally:
                self._composing = False
            self._reading, self._held_value = place, bar.value()
        else:
            self._reading = self._place()   # the new width moved the text under the same number

    # ------------------------------------------------------------------ links
    def _on_anchor_clicked(self, url: QUrl) -> None:
        if url.scheme() in ("http", "https"):
            open_url(url.toString())


class _GuidePage(_DocumentPage):
    """The Guide as one document: every section a heading with an anchor, every entry a rule, a
    bold title (with its "Open in Settings" link) and its text, with an anchor. A search rebuilds
    the document with the matching entries only."""

    settings_requested = Signal(str)
    download_center_requested = Signal()

    def __init__(self, sections: list[HelpSection], parent: QWidget | None = None):
        super().__init__(tr("Guide"), parent)
        self.sections = sections
        self.entries: dict[tuple[str, str], GuideEntry] = {}
        self.topics: dict[str, GuideEntry] = {}
        for section in sections:
            for entry in section.entries:
                ref = GuideEntry(section.key, entry, entry_anchor(section.key, entry))
                self.entries[(section.key, entry.title)] = ref
                if entry.key:
                    self.topics.setdefault(entry.key, ref)
        self._query = ""
        self._status = ""
        self._shown: list[tuple[str, str]] = list(self.entries)
        self._shown_sections: set[str] = {key for key, _title in self._shown}
        self.rebuild()

    def document_html(self) -> str:
        """The Guide for the current query: the status line and the matching entries only."""
        keep = None
        status = ""
        if self._query:
            found = help_content.search(self._query, self.sections)
            keep = {(section.key, entry.title) for section, entry in found}
            count = len(keep)
            if count == 1:
                status = tr("1 matching entry for \"{0}\"").format(self._query)
            elif count:
                status = tr("{0} matching entries for \"{1}\"").format(count, self._query)
            else:
                status = tr("Nothing in the guide matches \"{0}\"").format(self._query)
        self._status = status
        self._shown = [key for key in self.entries if keep is None or key in keep]
        self._shown_sections = {section_key for section_key, _title in self._shown}
        return guide_html(self.sections, keep, status)

    def apply_filter(self, query: str) -> int:
        """Filter the entries to ``query``. An empty query shows everything. Returns the match count."""
        query = query.strip()
        self._query = query
        self.rebuild()
        if query:
            self.scroll_to_top()
        return len(self._shown)

    def query(self) -> str:
        return self._query

    def status_text(self) -> str:
        """The search status shown under the title ("" when nothing is being searched)."""
        return self._status

    def visible_entries(self) -> list[tuple[str, str]]:
        """(section key, entry title) of every entry currently shown, in page order."""
        return list(self._shown)

    def section_is_shown(self, key: str) -> bool:
        return key in self._shown_sections

    def find_topic(self, key: str) -> GuideEntry | None:
        """The entry of a help topic key (``uvr6.ui.help_topics``), or None."""
        return self.topics.get(key)

    def find_entry(self, section_key: str, entry_title: str) -> GuideEntry | None:
        ref = self.entries.get((section_key, entry_title))
        if ref is None:
            wanted = entry_title.casefold()
            for (key, title), candidate in self.entries.items():
                if key == section_key and title.casefold() == wanted:
                    return candidate
        return ref

    def scroll_to_section(self, key: str) -> None:
        self.scroll_to_anchor(section_anchor(key))

    def scroll_to_entry(self, ref: GuideEntry) -> None:
        self.scroll_to_anchor(ref.anchor)

    def _on_anchor_clicked(self, url: QUrl) -> None:
        if url.scheme() != LINK_SCHEME:
            super()._on_anchor_clicked(url)
            return
        path = url.path()
        if path == DOWNLOAD_CENTER_LINK_PATH:
            self.download_center_requested.emit()
        elif path.startswith(SETTINGS_LINK_PATH):
            self.settings_requested.emit(path[len(SETTINGS_LINK_PATH):])


def framed_picture(picture: QPixmap, side: int, radius: float, edge: str) -> QPixmap:
    """The picture at ``side`` device pixels with rounded, transparent corners and a one pixel line
    of the theme's border colour around it, the frame of a button."""
    scaled = picture.scaled(side, side, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
    framed = QPixmap(side, side)
    framed.fill(Qt.transparent)
    painter = QPainter(framed)
    painter.setRenderHint(QPainter.Antialiasing, True)
    shape = QPainterPath()
    shape.addRoundedRect(QRectF(0.5, 0.5, side - 1, side - 1), radius, radius)
    painter.setClipPath(shape)
    painter.drawPixmap(0, 0, scaled)
    painter.setClipping(False)
    painter.setPen(QPen(QColor(edge), 1))
    painter.setBrush(Qt.NoBrush)
    painter.drawPath(shape)
    painter.end()
    return framed


class _CreditsPage(_DocumentPage):
    """UVR5's Credits tab, centered: the first group's heading, the picture in the theme's colours
    (``CREDITS_PICTURES``) and that group's names under it, then every other group with its names and
    their messages."""

    def __init__(self, groups: list[CreditGroup], parent: QWidget | None = None):
        super().__init__(tr(S.CREDITS_TEXT), parent)
        self.groups = groups
        # the file shown and its picture: only the current theme's is held, a theme change reads its own
        self._picture: tuple[str, QPixmap] = ("", QPixmap())
        self.rebuild()

    @property
    def picture_name(self) -> str:
        """The file the page shows now ("" when none could be read)."""
        return self._picture[0] if not self._picture[1].isNull() else ""

    def picture(self) -> QPixmap:
        """The current theme's picture, or the default one when its file is missing or unreadable."""
        name = credits_picture(theme.current_name())
        if self._picture[0] != name or self._picture[1].isNull():
            loaded = pixmap(name)
            if loaded.isNull() and name != CREDITS_PICTURE:
                name, loaded = CREDITS_PICTURE, pixmap(CREDITS_PICTURE)
            self._picture = (name, loaded)
        return self._picture[1]

    def body_html(self) -> str:
        picture_html = ""
        picture = self.picture()
        if not picture.isNull():
            # scaled once, to the screen's own pixels: a picture the document stretched for a
            # 125% or 150% display would be soft
            ratio = float(self.browser.devicePixelRatioF()) or 1.0
            width = theme.pixel(CREDITS_PICTURE_WIDTH)
            scaled = framed_picture(picture, max(1, round(width * ratio)),
                                    theme.pixel(CREDITS_PICTURE_RADIUS) * ratio, theme.current().border)
            scaled.setDevicePixelRatio(ratio)
            self.browser.document().addResource(QTextDocument.ImageResource, QUrl(CREDITS_PICTURE), scaled)
            picture_html = f"<p class='picture' align='center'><img src='{CREDITS_PICTURE}' width='{width}' height='{width}'/></p>"
        parts = []
        for index, group in enumerate(self.groups):
            core = index == 0
            # the core developer's heading stands above the picture, the name right under it
            parts.append(f"<p class='{'group-top' if core else 'credit-group'}' align='center'>{html.escape(theme.heading_text(group.title))}</p>")
            if core and picture_html:
                parts.append(picture_html)
            previous = ""
            for credit in group.credits:
                # a person with a line under it is a name, a network and its authors one line of a list
                kind = "name" if credit.message else "item"
                if kind == "item" and previous == "name":
                    kind = "item-first"     # a list after a person's line starts a step lower, so it reads as its own
                previous = "name" if credit.message else "item"
                if credit.url:
                    parts.append(f"<p class='{'name-core' if core else kind}' align='center'>{_link_html(credit.url, credit.name, credit.url, 'credit')}</p>")
                else:
                    parts.append(f"<p class='{'name-core' if core else kind}' align='center'>{html.escape(credit.name)}</p>")
                if credit.message:
                    parts.append(f"<p class='message' align='center'>{html.escape(credit.message)}</p>")
            if group.note:
                parts.append(f"<p class='note' align='center'>{html.escape(group.note)}</p>")
        return "".join(parts)


class _ResourcesPage(_DocumentPage):
    """UVR5's Resources tab: a link, what it is for and its address, one under the other."""

    def __init__(self, items: list[Resource], parent: QWidget | None = None):
        super().__init__(tr(S.RESOURCES_TEXT), parent)
        self.items = items
        self.rebuild()

    def body_html(self) -> str:
        parts = []
        for index, resource in enumerate(self.items):
            parts.append(_rule_html("first" if index == 0 else "wide"))
            parts.append(f"<p class='link'>{_link_html(resource.url, resource.title, resource.url)}</p>")
            parts.append(f"<p class='description'>{html.escape(resource.description)}</p>")
            parts.append(f"<p class='address'>{html.escape(resource.url)}</p>")
            for url in resource.more_urls:
                parts.append(f"<p class='address-more'>{html.escape(url)}</p>")
        return "".join(parts)


class _LicensePage(_DocumentPage):
    """The license of UVR, then what UVR is built on: every library, program and network with its
    authors, its own license and a link to its page. The UVR license covers the
    UVR code only, and the page says so before anything else."""

    def __init__(self, text: str, third_party: dict | None = None, parent: QWidget | None = None):
        super().__init__(tr(S.UVR_LIS_INFO_TEXT), parent)
        self.text = text
        self.third_party = third_party or {}
        self.rebuild()

    def _entries_html(self, heading: str, rows: list) -> list[str]:
        if not rows:
            return []
        parts = [f"<p class='group'>{html.escape(theme.heading_text(heading))}</p>"]
        for row in rows:
            name = str(row.get("name") or "")
            version = str(row.get("version") or "")
            shown = f"{name} {version}".strip()
            url = str(row.get("url") or "")
            parts.append(f"<p class='link'>{_link_html(url, shown, url) if url.startswith('https://') else html.escape(shown)}</p>")
            facts = []
            if row.get("author"):
                facts.append(tr(S.THIRD_PARTY_BY).format(str(row["author"]).rstrip(".")))
            facts.append(tr(S.THIRD_PARTY_LICENSE).format(row.get("license") or tr("N/A")))
            parts.append(f"<p class='address'>{html.escape('. '.join(facts))}</p>")
            if row.get("note"):
                parts.append(f"<p class='address'>{html.escape(str(row['note']))}</p>")
        return parts

    def body_html(self) -> str:
        parts = [f"<p class='body'>{html.escape(self.text)}</p>"]
        data = self.third_party
        if any(data.get(key) for key in ("libraries", "programs", "networks")):
            parts.append(_rule_html("wide"))
            parts.append(f"<p class='group'>{html.escape(theme.heading_text(tr(S.THIRD_PARTY_HEADING)))}</p>")
            parts.append(f"<p class='description'>{html.escape(tr(S.THIRD_PARTY_INTRO))}</p>")
            parts.append(f"<p class='description'>{html.escape(tr(S.THIRD_PARTY_MODELS))}</p>")
            parts += self._entries_html(tr(S.THIRD_PARTY_PROGRAMS), data.get("programs") or [])
            parts += self._entries_html(tr(S.THIRD_PARTY_NETWORKS), data.get("networks") or [])
            parts += self._entries_html(tr(S.THIRD_PARTY_LIBRARIES), data.get("libraries") or [])
        return "".join(parts)


class _BulletinPage(_DocumentPage):
    """UVR5 showed the online bulletin here, with its URLs made clickable."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(tr(S.ADDITIONAL_INFORMATION_TEXT), parent)
        self._raw = ""
        self.rebuild()

    def set_text(self, text: str) -> None:
        self._raw = text
        self.rebuild()

    def body_html(self) -> str:
        # linkify escapes the text and wraps it in a pre-wrap div, with the links in the accent
        return f"<p class='body'>{linkify(self._raw.strip() or tr(S.NOT_AVAILABLE_OFFLINE_TEXT))}</p>"


class HelpWindow(QWidget):
    """The Help Guide. One instance per main window, reused."""

    open_settings_requested = Signal(str)
    open_download_center_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle(tr("Help Guide"))
        self._apply_window_icon()
        self._bulletin_text = ""
        self._current_topic: str | None = None
        self.root = QHBoxLayout(self)
        self.root.setContentsMargins(0, 0, 0, 0)
        self.root.setSpacing(0)
        self.container: QWidget | None = None
        # Typing in the search box rebuilds the Guide once the typing pauses, not per keystroke.
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(SEARCH_DEBOUNCE_MS)
        self._search_timer.timeout.connect(self._apply_search_now)
        self._build()
        from uvr6.ui.dialogs.window_fit import TextSizeFit

        # the window's size follows the Text Size the way the Settings Guide's does, growing and
        # shrinking with it
        self._fit = TextSizeFit(self, 920, 640, 760, 560)
        theme.notifier.changed.connect(self.rescale)
        self.rescale()
        # Escape clears a search first, then closes the window, as the dialogs close on it
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self._on_escape)
        # the Find key of the system (Ctrl+F) puts the keyboard in the search box, as it does in
        # every window with one
        QShortcut(QKeySequence(QKeySequence.Find), self, activated=self._focus_search)

    def _apply_window_icon(self) -> None:
        """The window icon of the current theme (the black mark in the title bar, the theme's tile
        where the system shows it large): cached per theme, so this is one call."""
        from uvr6.ui import icons

        icon = icons.window_icon()
        if not icon.isNull():
            self.setWindowIcon(icon)

    def _on_escape(self) -> None:
        if self.search_box.text():
            self.search_box.clear()
            self._apply_search_now()
            return
        self.close()

    def _focus_search(self) -> None:
        self.search_box.setFocus(Qt.ShortcutFocusReason)
        self.search_box.selectAll()

    def retranslate(self) -> None:
        """The guide text is composed at build time, so a language change rebuilds the content
        in place and returns to the page that was open, and to the section of the Guide that was
        chosen."""
        page = self.current_page()
        current = self.nav.currentItem()
        section = current.data(VALUE_ROLE) if current is not None and current.data(KIND_ROLE) == NAV_SECTION else None
        query = self.search_box.text()
        self.setWindowTitle(tr("Help Guide"))
        self._build()
        self.rescale()
        if query:
            self.search(query)
        row = self._nav_rows.get((NAV_SECTION, section)) if section else None
        if row is not None and not self.nav.item(row).isHidden():
            self._select_nav(NAV_SECTION, section)
        else:
            self._select_nav(NAV_PAGE, page)

    def rescale(self) -> None:
        """Sidebar width (the rule the Settings Guide's sidebar follows), nav indent and the search
        box margins follow the UI scale. Every row is one height: the section rows are set apart by
        their indent alone."""
        t = theme.current()
        from uvr6.ui.windows import sidebar_width

        self._apply_window_icon()
        self._fit.rescale()
        self.nav.setIconSize(QSize(theme.pixel(12), theme.pixel(12)))
        self.sidebar.setFixedWidth(sidebar_width(self.nav))
        self.search_layout.setContentsMargins(t.panel_gap, t.row_gap, t.panel_gap, t.label_gap)

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        old = self.container
        if old is not None:
            self.root.removeWidget(old)
            old.setParent(None)
            old.deleteLater()
        self._search_timer.stop()
        self.sections = help_content.guide_sections()
        self._nav_rows = {}
        self.container = QWidget()
        root = QHBoxLayout(self.container)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.root.addWidget(self.container)

        # The sidebar frame carries the column's right border (the "sidebar" role of the
        # stylesheet) so the search box and the nav list sit inside one column.
        sidebar = QFrame()
        sidebar.setProperty("role", "sidebar")
        self.sidebar = sidebar
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(0)
        self.search_box = SearchField(tr_noop("Search the guide"))
        self.search_box.setToolTip(tr("Filters the Guide to the entries whose title or text contains every word"))
        self.search_box.textChanged.connect(lambda _text: self._search_timer.start())
        search_row = QWidget()
        self.search_layout = QHBoxLayout(search_row)
        self.search_layout.addWidget(self.search_box)
        side.addWidget(search_row)
        self.nav = QListWidget()
        self.nav.setProperty("role", "nav")
        self.nav.setFocusPolicy(Qt.TabFocus)
        self.nav.setAccessibleName(tr("Help pages"))
        self.nav.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        # one row height, the Settings Guide's: the indented rows carry an icon, whose decoration
        # would make them two pixels taller than the page rows
        self.nav.setUniformItemSizes(True)
        side.addWidget(self.nav, 1)
        root.addWidget(sidebar)

        self.stack = QStackedWidget()
        root.addWidget(self.stack, 1)

        self.guide = _GuidePage(self.sections)
        self.guide.settings_requested.connect(self.open_settings_requested)
        self.guide.download_center_requested.connect(self.open_download_center_requested)
        self.credits = _CreditsPage(help_content.credits())
        self.resources = _ResourcesPage(help_content.resources())
        self.license = _LicensePage(help_content.license_text(), help_content.third_party())
        self.bulletin = _BulletinPage()
        self.bulletin.set_text(self._bulletin_text)
        self.pages: dict[str, QWidget] = {
            PAGE_GUIDE: self.guide, PAGE_CREDITS: self.credits, PAGE_RESOURCES: self.resources,
            PAGE_LICENSE: self.license, PAGE_BULLETIN: self.bulletin,
        }
        for page in self.pages.values():
            self.stack.addWidget(page)

        self._add_nav_item(NAV_PAGE, PAGE_GUIDE, tr(PAGE_GUIDE))
        # Section rows sit under Guide: a transparent icon indents them.
        indent = QPixmap(12, 12)
        indent.fill(Qt.transparent)
        for section in self.sections:
            item = self._add_nav_item(NAV_SECTION, section.key, section.title)
            item.setIcon(QIcon(indent))
        for name in (PAGE_CREDITS, PAGE_RESOURCES, PAGE_LICENSE, PAGE_BULLETIN):
            self._add_nav_item(NAV_PAGE, name, tr(name))
        self.nav.currentRowChanged.connect(self._on_nav_row)
        self.nav.setCurrentRow(0)

    def _add_nav_item(self, kind: str, value: str, text: str) -> QListWidgetItem:
        item = QListWidgetItem(text)
        item.setData(KIND_ROLE, kind)
        item.setData(VALUE_ROLE, value)
        self._nav_rows[(kind, value)] = self.nav.count()
        self.nav.addItem(item)
        return item

    # ------------------------------------------------------------------ navigation
    def _on_nav_row(self, row: int) -> None:
        item = self.nav.item(row)
        if item is None:
            return
        # a soft cross-fade from the page shown now, a section jump of the Guide included
        # (the same fade as the Settings Guide's pages)
        from uvr6.ui import page_fade

        page_fade.switch(self.stack, lambda: self._show_nav_row(item))

    def _show_nav_row(self, item) -> None:
        kind, value = item.data(KIND_ROLE), item.data(VALUE_ROLE)
        if kind == NAV_PAGE:
            self.stack.setCurrentWidget(self.pages[value])
            if value == PAGE_GUIDE:
                self.guide.scroll_to_top()
        else:
            self.stack.setCurrentWidget(self.guide)
            if self.guide.section_is_shown(value):
                self.guide.scroll_to_section(value)

    def _select_nav(self, kind: str, value: str) -> bool:
        row = self._nav_rows.get((kind, value))
        if row is None:
            return False
        if self.nav.currentRow() == row:
            self._on_nav_row(row)
        else:
            self.nav.setCurrentRow(row)
        return True

    def _present(self) -> None:
        if self.isMinimized():
            self.setWindowState((self.windowState() & ~Qt.WindowMinimized) | Qt.WindowActive)
        self.show()
        self.raise_()
        self.activateWindow()

    def current_page(self) -> str:
        for name, page in self.pages.items():
            if self.stack.currentWidget() is page:
                return name
        return PAGE_GUIDE

    def show_page(self, name: str) -> None:
        """Open the window on one of PAGES."""
        if name in PAGES:
            self._select_nav(NAV_PAGE, name)
        self._present()

    def show_section(self, key: str) -> None:
        """Open the window on a Guide section (a help_content.SECTION_* key)."""
        if not self._select_nav(NAV_SECTION, key):
            self._select_nav(NAV_PAGE, PAGE_GUIDE)
        self._present()

    def show_entry(self, section_key: str, entry_title: str) -> None:
        """Deep link from a widget's help: open the Guide scrolled to one entry."""
        self.search_box.clear()
        self._apply_search_now()   # the whole Guide, now, not after the typing pause
        if not self._select_nav(NAV_SECTION, section_key):
            self._select_nav(NAV_PAGE, PAGE_GUIDE)
        ref = self.guide.find_entry(section_key, entry_title)
        self._current_topic = ref.entry.key or None if ref is not None else None
        if ref is not None:
            self.guide.scroll_to_entry(ref)
        self._present()

    def show_topic(self, key: str) -> bool:
        """The detailed level of a help topic (F1 on a control): the Guide scrolled to its entry.
        Returns False, and opens the Guide at the top, when the registry has no such topic."""
        ref = self.guide.find_topic(key)
        if ref is None:
            self.show_page(PAGE_GUIDE)
            return False
        self.show_entry(ref.section_key, ref.entry.title)
        return True

    def current_topic(self) -> str | None:
        """The topic key of the entry the Guide was last scrolled to by ``show_topic``/``show_entry``."""
        return self._current_topic

    # ------------------------------------------------------------------ content
    def search(self, query: str) -> None:
        """Filter the Guide to ``query`` (the same as typing in the search box, applied at once)."""
        self.search_box.setText(query)
        self._apply_search_now()

    def set_bulletin(self, text: str) -> None:
        """The Additional Information page: the online bulletin, or the offline note."""
        self._bulletin_text = text or ""
        self.bulletin.set_text(self._bulletin_text)

    def _apply_search_now(self) -> None:
        """Rebuild the Guide for the search box's text (after the typing pause, or at once)."""
        self._search_timer.stop()
        query = self.search_box.text().strip()
        if query == self.guide.query():
            return
        self.guide.apply_filter(query)
        searching = bool(query)
        for section in self.sections:
            row = self._nav_rows[(NAV_SECTION, section.key)]
            matches = not searching or self.guide.section_is_shown(section.key)
            self.nav.item(row).setHidden(not matches)
        if not searching:
            # the whole Guide again: back at the section the sidebar still shows as chosen, so the
            # page and the selected row agree
            current = self.nav.currentItem()
            if (current is not None and current.data(KIND_ROLE) == NAV_SECTION
                    and self.stack.currentWidget() is self.guide):
                self.guide.scroll_to_section(current.data(VALUE_ROLE))
            return
        # Results show on the Guide page. Keep a section row selected while it still has matches.
        current = self.nav.currentItem()
        on_guide = current is not None and not current.isHidden() and (
            current.data(KIND_ROLE) == NAV_SECTION or current.data(VALUE_ROLE) == PAGE_GUIDE)
        if on_guide:
            self.stack.setCurrentWidget(self.guide)
            self.guide.scroll_to_top()
        else:
            self._select_nav(NAV_PAGE, PAGE_GUIDE)
