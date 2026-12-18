"""The quiet line at the bottom of the console. For a few seconds after the start: the graphics card UVR
found, in the right corner. While a run is on: the time it still needs, in the middle ("Time remaining: about
1:25", and "Estimating..." until it is known). One thing at a time, and both fade in and out.

The console keeps a strip free for it under its text, so no line of the console ever runs into it. A console
with room for only a few lines keeps them all, and the line is not drawn then: it never covers the console's text.
Screen readers still have it (the accessible name). It follows the console's size, the text size, the font, the theme and the language. Where a name is
wider than the console it ends in "...", and it takes no clicks, no focus and no text selection.

The window hands it the seconds once a second (uvr6.inference.time_left). It repaints only when the text
changes, every five seconds at most.
"""
from __future__ import annotations

import math
import re

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, Qt, QTimer, QVariantAnimation
from PySide6.QtGui import QColor, QFont, QFontMetrics, QFontMetricsF, QImage, QPainter, QPalette
from PySide6.QtWidgets import QWidget

from uvr6.inference.time_left import clock_text
from uvr6.ui import state_fade, theme
from uvr6.ui.i18n import tr, tr_noop

FADE_MS = 135
SHARE = 0.9         # its text beside the console's
CARD_MS = 7_000     # how long the card stands there. A run that starts sooner takes it away
# The corner's line when UVR found no graphics card it can use. The long reason used to be a console
# line: it belongs where the card's name stands, short and gone again in CARD_MS.
NO_CARD_TEXT = tr_noop("No GPU found")
TIME_SIDE = Qt.AlignHCenter     # the time left stands under the percent. Qt.AlignRight: in the corner
FEW_ROWS = 4        # a console with less room than this many lines and the strip keeps no strip
BUBBLE_SPACE = 3    # above and below the bubble, at scale 1.0
BUBBLE_PAD = 0.2    # inside the bubble, above and below the words, of the line height
BUBBLE_SIDE = 0.56  # inside the bubble, left and right of the words, of the line height (about 1.5x the room above:
                    # a pill's round ends curve in, so this looks even to the eye)
INK_EDGE = 127      # of 255: a row of the words counts as drawn from half its ink on (the faint antialiasing edge does not)
BUBBLE_TINT = 0.09  # how far the bubble leans from the console's colour toward the words' colour


def _mix(a: QColor, b: QColor, share: float) -> QColor:
    return QColor(round(a.red() + (b.red() - a.red()) * share), round(a.green() + (b.green() - a.green()) * share),
                  round(a.blue() + (b.blue() - a.blue()) * share))


MAKERS = ("NVIDIA", "AMD", "ATI", "Intel", "Microsoft")
# words at the end of a card's name that say nothing about which card it is
FILLER = re.compile(r"\s+(?:with\s+max-q\s+design|max-q|founders\s+edition|laptop\s+gpu|laptop|notebook|"
                    r"gpu|graphics|series|generation|\(notebook\))\s*$", re.IGNORECASE)


def short_card_name(name: str) -> str:
    """A card's name the way people say it: "NVIDIA GeForce RTX 4070 Ti SUPER Laptop GPU" -> "GeForce RTX 4070
    Ti SUPER". The maker and the filler at the end go, the model and its Ti, SUPER, XT or XTX stay (they are other
    cards). A name that would be left with one word keeps what it had."""
    text = " ".join(str(name or "").split())
    while True:
        shorter = FILLER.sub("", text)
        if shorter == text or " " not in shorter.strip():
            break
        text = shorter
    words = text.split(" ")
    if len(words) > 2 and words[0] in MAKERS:
        words = words[1:]
    return " ".join(words)


class ConsoleCorner(QWidget):
    def __init__(self, console):
        super().__init__(console)
        self.console = console
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setFocusPolicy(Qt.NoFocus)
        self._card = ("", "")       # (untranslated text, name) of the graphics card
        self._card_timer = QTimer(self)
        self._card_timer.setSingleShot(True)
        self._card_timer.setInterval(CARD_MS)
        self._card_timer.timeout.connect(self.end_card)
        self._time = ""             # the time left on show, "" while there is none
        self._seconds = None
        self._text = ""             # what is shown now
        self._timing = False        # whether that is the time left
        self._before = ""           # what it fades over
        self._before_timing = False
        self._level = 1.0           # 0 the text before, 1 the text now
        self._waiting = False       # a line set while the window was not on the screen yet
        self._ink_seen = {}         # the drawn height of the last text measured (_ink)
        self._fade = QVariantAnimation(self)
        self._fade.setDuration(FADE_MS)
        self._fade.valueChanged.connect(self._set_level)
        console.installEventFilter(self)
        console.viewport().installEventFilter(self)
        theme.notifier.changed.connect(self.place)
        self.place()

    # --- what the window calls ------------------------------------------------------------------
    def set_card(self, text: str, name: str = "") -> None:
        """The graphics card, for CARD_MS. ``text`` is untranslated ("GPU found: {0}.")."""
        self._card = (str(text or ""), str(name or ""))
        self._card_timer.stop()
        if self.isVisible():
            self._card_timer.start()    # else from when the window is on the screen (showEvent)
        self._show_text()

    def end_card(self) -> None:
        """Its time is over, or a run starts. It stays away until UVR starts again or another card is picked."""
        self._card_timer.stop()
        self._card = ("", "")
        self._show_text()

    def card(self) -> str:
        """The card's line as it stands in a corner: without the full stop of a sentence."""
        text, name = self._card
        return tr(text).format(short_card_name(name)).rstrip(" .。") if text else ""

    def set_seconds(self, seconds: int | None) -> None:
        """Show this much time (0: it is still being worked out), or none (None)."""
        self._seconds = seconds
        if seconds is None:
            self._time = ""
        elif seconds <= 0:
            self._time = tr("Time remaining: Estimating...")
        else:
            self._time = tr("Time remaining: about {0}").format(clock_text(seconds))
        self._show_text()

    def clear(self) -> None:
        """The run has ended or was stopped."""
        self.set_seconds(None)

    def text(self) -> str:
        """The time left on show, "" while there is none."""
        return self._time

    def shown(self) -> str:
        """The whole line on show, the card or the time left."""
        return self._text

    def retranslate(self) -> None:
        self.set_seconds(self._seconds)

    # --- the fade ---------------------------------------------------------------------------------
    def _show_text(self) -> None:
        text = self._time or self.card()
        if text == self._text:
            return
        counting = self._timing and bool(self._time)
        self._before, self._text = self._text, text
        self._before_timing, self._timing = self._timing, bool(self._time)
        self.setAccessibleName(text)
        self._fade.stop()
        if counting or not state_fade.active():
            self._set_level(1.0)        # the time counts on in place, only a change of subject fades
            return
        if not self.isVisible():
            # the window is not on the screen yet (the splash): it fades in once it is, and the card's
            # seconds count from then
            self._before = ""
            self._set_level(0.0 if text else 1.0)
            self._waiting = bool(text)
            return
        self._fade.setStartValue(0.0)
        self._fade.setEndValue(1.0)
        self._fade.start()

    def _set_level(self, level) -> None:
        self._level = float(level)
        self.update()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self._card[0] and not self._card_timer.isActive():
            self._card_timer.start()
        if self._waiting:
            self._waiting = False
            self._fade.stop()
            self._fade.setStartValue(0.0)
            self._fade.setEndValue(1.0)
            self._fade.start()

    # --- where it stands ------------------------------------------------------------------------
    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() in (QEvent.Resize, QEvent.FontChange, QEvent.StyleChange):
            self.place()
        return False

    def text_font(self) -> QFont:
        font = QFont(self.console.font())
        if font.pointSizeF() > 0:
            font.setPointSizeF(font.pointSizeF() * SHARE)
        else:
            font.setPixelSize(max(1, round(font.pixelSize() * SHARE)))
        return font

    def line_height(self) -> int:
        return QFontMetrics(self.text_font()).height()

    def bubble_height(self) -> int:
        line = self.line_height()
        return line + 2 * round(line * BUBBLE_PAD)

    def place(self) -> None:
        """Under the console's text, as wide as it, so a scroll bar never lies on it."""
        console = self.console
        line = self.bubble_height()
        space = theme.pixel(BUBBLE_SPACE)
        strip = line + 2 * space
        inside = console.contentsRect()
        if inside.height() < console.fontMetrics().lineSpacing() * FEW_ROWS + strip:
            strip = 0
        console.keep_strip(strip)
        view = console.viewport().geometry()
        bottom = view.bottom() + 1 + (strip - space if strip else 0)
        self.setGeometry(QRect(view.left(), bottom - line, view.width(), line))
        self.raise_()

    def ink(self) -> QColor:
        """The faded grey of the percent on the busy Start button."""
        return QColor(theme.current().text_faint)

    def fitted(self, line: str) -> str:
        """The card's line as it fits the console: whole where it can be. Too wide, the maker's name goes first
        ("GPU found: GeForce RTX 4070 Ti SUPER Laptop GPU"), then whole words from the end with "..." after the
        last one kept. Never a word cut in two, and "" only where not even the first word of the name fits."""
        metrics = QFontMetrics(self.text_font())
        room = self.width() - 2 * (round(self.line_height() * BUBBLE_SIDE) + self.side())
        fits = lambda text: metrics.horizontalAdvance(text) <= room  # noqa: E731
        if fits(line):
            return line
        words = [w for w in line.split(" ") if w]
        lean = [w for w in words if w not in MAKERS] or words
        if fits(" ".join(lean)):
            return " ".join(lean)
        if len(lean) < 2:
            # a language that writes without spaces: cut at the room left, with "..."
            cut = metrics.elidedText(line, Qt.ElideRight, max(0, room))
            return cut if len(cut.rstrip("….")) >= max(1, len(line) // 2) else ""
        _text, name = self._card
        named = len([w for w in short_card_name(name).split(" ") if w and w not in MAKERS])
        least = len(lean) - named + 1 if 0 < named < len(lean) else 2
        for keep in range(len(lean) - 1, max(1, least) - 1, -1):
            text = " ".join(lean[:keep]).rstrip(",:;") + "…"
            if fits(text):
                return text
        return ""

    def _ink(self, text: str, ratio: float) -> tuple[int, int]:
        """Where the drawn words begin, in device pixels from their baseline (negative: above it), and how many
        rows they take, as the font really draws them. Measured once per text, font and screen."""
        key = (text, self.text_font().toString(), ratio)
        if self._ink_seen.get("key") != key:
            metrics = QFontMetricsF(self.text_font())
            high = int((metrics.height() + 4) * ratio)
            canvas = QImage(max(1, int((metrics.horizontalAdvance(text) + 4) * ratio)), high, QImage.Format_ARGB32_Premultiplied)
            canvas.setDevicePixelRatio(ratio)
            canvas.fill(0)
            baseline = round((metrics.ascent() + 2) * ratio)
            painter = QPainter(canvas)
            painter.setFont(self.text_font())
            painter.setPen(QColor(0, 0, 0))
            painter.drawText(QPointF(1, baseline / ratio), text)
            painter.end()
            alpha = canvas.convertToFormat(QImage.Format_Alpha8)
            raw = alpha.constBits().tobytes()
            line = alpha.bytesPerLine()
            inked = [y for y in range(high) if max(raw[y * line:y * line + alpha.width()]) > INK_EDGE]
            found = (inked[0] - baseline, inked[-1] - inked[0] + 1) if inked else (-round(metrics.capHeight() * ratio),
                                                                                round(metrics.capHeight() * ratio))
            self._ink_seen = {"key": key, "found": found}
        return self._ink_seen["found"]

    def side(self) -> int:
        """The console's own text margin, so the line ends as far from the right as the text starts from the left."""
        return round(self.console.document().documentMargin())

    def painted(self, text: str) -> str:
        room = self.width() - 2 * (round(self.line_height() * BUBBLE_SIDE) + self.side())
        return QFontMetrics(self.text_font()).elidedText(text, Qt.ElideRight, max(0, room))

    def drawn(self) -> bool:
        """Whether the line is on the screen: only where the console keeps its strip for it."""
        return bool(self._text) and bool(self.console.strip())

    def _plan(self) -> list:
        """What to draw: (level, bubble, its colour, the words' colour, where the words start, the words) for the
        line on show and the one it fades over. A card name that does not fit whole is left out, never cut."""
        plan = []
        metrics = QFontMetrics(self.text_font())
        base = self.console.palette().color(QPalette.ColorRole.Base)
        fill = _mix(base, QColor(theme.current().console_text), BUBBLE_TINT)
        ink = self.ink()
        pad = round(self.line_height() * BUBBLE_SIDE)
        # on the screen's own pixels: at 125 % and 150 % a widget's edge can fall between two of them
        ratio = self.devicePixelRatioF()
        offset = self.mapTo(self.window(), QPoint(0, 0)).y() * ratio
        first = math.ceil(offset - 1e-6)
        height = math.floor(offset + self.height() * ratio + 1e-6) - first
        for text, level, timing in ((self._before, 1.0 - self._level, self._before_timing),
                                    (self._text, self._level, self._timing)):
            if not text or level <= 0.0:
                continue
            shown = self.painted(text) if timing else self.fitted(text)
            if not shown:
                continue
            wide = metrics.horizontalAdvance(shown) + 2 * pad
            left = (self.width() - wide) // 2 if timing and TIME_SIDE == Qt.AlignHCenter else self.width() - self.side() - wide
            left = max(0, min(left, self.width() - wide))
            ink_top, ink_rows = self._ink(shown, ratio)
            rows = height - (height - ink_rows) % 2     # one pixel less where needed, so above and below are the same
            above = (rows - ink_rows) // 2
            if rows <= 0 or above < 0:
                continue
            # the drawn words (the top of the capitals to the foot of a g) stand in the middle of the bubble,
            # with as many device pixels above as below at every size
            plan.append((min(1.0, level), QRectF(left, (first - offset) / ratio, wide, rows / ratio), fill, ink,
                         QPointF(left + pad, (first + above - ink_top - offset) / ratio), shown))
        return plan

    def paintEvent(self, _event) -> None:  # noqa: N802
        if not self.console.strip():
            return                  # no room under the text: the line never covers a line of the console
        try:
            plan = self._plan()
        except Exception:  # noqa: BLE001
            return                  # anything odd: the line is not drawn at all, never half of it
        if not plan:
            return
        painter = QPainter(self)
        try:
            painter.setFont(self.text_font())
            painter.setRenderHint(QPainter.Antialiasing, True)
            for level, shape, fill, ink, start, text in plan:
                painter.setOpacity(level)
                painter.setPen(Qt.NoPen)
                painter.setBrush(fill)
                painter.drawRoundedRect(shape, shape.height() / 2, shape.height() / 2)
                painter.setPen(ink)
                painter.drawText(start, text)
        finally:
            painter.end()


__all__ = ["ConsoleCorner"]
