"""A time as an editable dropdown: the In and Out fields of the range editor.

UVR6 offers every number as an editable dropdown (``NumberCombo``), and a
time is a number of seconds written as a clock. ``TimeCombo`` shows
01:17.800 (minutes, seconds and milliseconds, the hours in front on a
track of an hour or more) and takes a time typed the ways people write
one: 1:17.8, 77.8, 1:02:03, 1m17s, 90s, with a comma or a point before
the decimals. Its list holds round times across the part of the waveform
on screen, so a zoomed waveform gives a finer list. Up and Down move
along the list, Enter takes the typed time and keeps the window open,
Escape while typing goes back to the time the field had.

A time past the end of the track stops at the end, and a short note says
so. Anything that can never be a time (letters other than h, m and s, a
minus sign, a fourth part) cannot be typed. No Qt is needed to read a
time: ``parse_time`` and ``time_shape`` are plain functions.
"""
from __future__ import annotations

import math
import re

from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QFontMetricsF, QValidator
from PySide6.QtWidgets import QStyle, QStyleOptionComboBox, QToolTip, QWidget

from uvr6.ui import theme
from uvr6.ui.i18n import tr
from uvr6.ui.widgets.numeric import NumberCombo

DECIMALS = 3                # milliseconds
TEXT_MARGIN = 6             # what Qt's line edit keeps around its text (two margins and the cursor)
SAFETY = 4                  # room for a platform that draws the digits a little wider (at scale 1.0)
MOST_ROWS = 12              # the list holds about this many round times
ROUND_STEPS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0,
               900.0, 1800.0, 3600.0, 7200.0, 18000.0, 36000.0)

_NUMBER = r"(?:\d+(?:[.,]\d{0,3})?|[.,]\d{1,3})"
_CLOCK = re.compile(r"(?:(\d+):)?(?:(\d+):)?" + "(" + _NUMBER + ")")
_UNITS = re.compile(r"(?:(" + _NUMBER + r")h)?(?:(" + _NUMBER + r")m(?:in)?)?(?:(" + _NUMBER + r")s?)?")
# what may stand while a time is being typed (a part still missing)
_CLOCK_SO_FAR = re.compile(r"\d*(?::\d*){0,2}(?:[.,]\d{0,3})?")
_UNITS_SO_FAR = re.compile(r"(?:\d+(?:[.,]\d{0,3})?h)?(?:\d+(?:[.,]\d{0,3})?m(?:i|in)?)?(?:\d*(?:[.,]\d{0,3})?s?)?")


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "")).lower()


def parse_time(text: str) -> float | None:
    """The seconds a typed time names, None for anything that is not a whole time. "1:17.8" and "77.8"
    are 77.8, "1:02:03" is 3723, "1m17s" is 77, "90s" is 90, a comma works as the decimal point."""
    t = _compact(text)
    if not t:
        return None
    if any(unit in t for unit in "hms"):
        found = _UNITS.fullmatch(t)
        if found is None or not any(found.groups()):
            return None
        hours, minutes, seconds = (float(g.replace(",", ".")) if g else 0.0 for g in found.groups())
        return hours * 3600.0 + minutes * 60.0 + seconds
    found = _CLOCK.fullmatch(t)
    if found is None:
        return None
    first, second, last = found.groups()
    seconds = float(last.replace(",", "."))
    if second is not None:                  # h:m:s
        return int(first) * 3600.0 + int(second) * 60.0 + seconds
    if first is not None:                   # m:s
        return int(first) * 60.0 + seconds
    return seconds


def time_shape(text: str) -> str:
    """"ok" for a whole time, "partial" for the start of one ("1:", "1m3", ""), "bad" for what can never
    become one."""
    t = _compact(text)
    if parse_time(t) is not None:
        return "ok"
    if not t or _CLOCK_SO_FAR.fullmatch(t) or _UNITS_SO_FAR.fullmatch(t):
        return "partial"
    return "bad"


def clock_text(seconds: float, hours: bool = False) -> str:
    """00:42.300, or 0:00:42.300 with ``hours`` (a track of an hour or more shows its hours on every time)."""
    millis = int(round(max(0.0, float(seconds)) * 1000.0))
    whole, ms = divmod(millis, 1000)
    hour, rest = divmod(whole, 3600)
    minute, second = divmod(rest, 60)
    if hours or hour:
        return f"{hour}:{minute:02d}:{second:02d}.{ms:03d}"
    return f"{minute:02d}:{second:02d}.{ms:03d}"


def round_times(start: float, end: float, most: int = MOST_ROWS) -> tuple[float, ...]:
    """Round times from ``start`` to ``end`` (every 15 seconds on a few minutes, every 10 minutes on two
    hours, every tenth of a second on a second), about ``most`` of them."""
    start, end = max(0.0, float(start)), float(end)
    span = end - start
    if span <= 0:
        return ()
    step = next((s for s in ROUND_STEPS if span / s <= most), ROUND_STEPS[-1])
    first = math.ceil(start / step - 1e-9)
    times = []
    index = first
    while index * step <= end + 1e-9:
        times.append(round(index * step, DECIMALS))
        index += 1
    return tuple(times)


class TimeCombo(NumberCombo):
    """An editable dropdown for a time in seconds (see the module's notes). It answers like a NumberCombo:
    ``value``, ``setValue``, ``valueChanged``, ``set_presets``, ``commit``."""

    _hours = False

    def __init__(self, parent: QWidget | None = None):
        super().__init__(0.0, 0.0, (), decimals=DECIMALS, parent=parent)
        self._past_end = False
        self.lineEdit().setAlignment(Qt.AlignLeft | Qt.AlignVCenter)

    # --- the track ------------------------------------------------------------------------------
    def set_maximum(self, seconds: float) -> None:
        """The track's length: the latest time the field takes. The value stays inside it."""
        seconds = round(max(0.0, float(seconds)), DECIMALS)
        hours = seconds >= 3600.0
        if seconds == self._maximum and hours == self._hours:
            return
        self._maximum = seconds
        refit = hours != self._hours
        self._hours = hours
        if self._value > self._maximum:
            blocked = self.blockSignals(True)
            try:
                self._apply(self._maximum)
            finally:
                self.blockSignals(blocked)
        self._render()
        if refit:
            self.fit()

    # --- the clock ------------------------------------------------------------------------------
    def textFromValue(self, value) -> str:  # noqa: N802
        return clock_text(value, self._hours)

    def number_text(self, value) -> str:
        return clock_text(value, self._hours)

    def valueFromText(self, text: str):  # noqa: N802
        seconds = parse_time(text)
        return None if seconds is None else round(seconds, DECIMALS)

    def validate(self, text: str, pos: int):
        typed = text.strip()
        if not typed:
            return QValidator.Intermediate, text, pos
        if typed == self.textFromValue(self._value):
            return QValidator.Acceptable, text, pos
        shape = time_shape(typed)
        if shape == "bad":
            return QValidator.Invalid, text, pos
        if shape == "partial":
            return QValidator.Intermediate, text, pos
        if self.valueFromText(typed) > self._maximum:
            return QValidator.Intermediate, text, pos     # past the end: it stops at the end when taken
        return QValidator.Acceptable, text, pos

    def _committed(self, text: str):
        """The typed time held inside the track, or the time the field had when nothing is a time."""
        seconds = self.valueFromText(text)
        if seconds is None:
            return self._value
        if text.strip() == self.textFromValue(self._value):
            return self._value
        return min(self._maximum, max(self._minimum, seconds))

    def fixup(self, text: str) -> str:
        seconds = self.valueFromText(text)
        if seconds is not None and seconds > self._maximum + 0.0005:
            self._past_end = True       # the note follows when the time is taken
        return super().fixup(text)

    def commit(self) -> None:
        seconds = self.valueFromText(self.lineEdit().text())
        past = self._past_end or (seconds is not None and seconds > self._maximum + 0.0005)
        self._past_end = False
        super().commit()
        # the note only when the time really stopped at the end (the editor may have moved it further,
        # with a note of its own)
        if past and self._maximum > 0 and abs(self._value - self._maximum) < 0.0005:
            self.show_note(tr("The track ends at {0}.").format(self.textFromValue(self._maximum)))

    def show_note(self, text: str) -> None:
        """A short note under the field (a typed time that had to move)."""
        if text and self.isVisible():
            QToolTip.showText(self.mapToGlobal(QPoint(0, self.height())), text, self)

    # --- the list --------------------------------------------------------------------------------
    def set_times(self, times) -> None:
        """The round times the list offers (the value stays)."""
        times = tuple(round(float(t), DECIMALS) for t in times)
        if tuple(self.presets()) != times:
            self.set_presets(times)

    # --- keys --------------------------------------------------------------------------------------
    def _typing(self) -> bool:
        return not self.view().isVisible() and self.text() != self.textFromValue(self._value)

    def event(self, event) -> bool:
        # Escape while typing goes back to the time the field had: the window's own Escape (which closes
        # it) waits for the next press
        if event.type() == QEvent.ShortcutOverride and event.key() == Qt.Key_Escape and self._typing():
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and not self.view().isVisible():
            # Enter takes the time and the window stays open (Done is a click of its own)
            self.commit()
            self.lineEdit().selectAll()
            event.accept()
            return
        super().keyPressEvent(event)

    # --- the size ------------------------------------------------------------------------------------
    def fit(self) -> None:
        """As wide as the longest time it can show with its widest digits, measured with its own font, so a
        time is never cut at any text size or on any system."""
        self.ensurePolished()
        metrics = QFontMetricsF(self.font())
        widest = max("0123456789", key=metrics.horizontalAdvance)
        template = ("0:00:00.000" if self._hours else "00:00.000").replace("0", widest)
        text = math.ceil(metrics.horizontalAdvance(template))
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        field = self.style().subControlRect(QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxEditField, self)
        width = self.width() - field.width() + text + TEXT_MARGIN + theme.pixel(SAFETY)
        if width != self.width() or self.minimumWidth() != width:
            self.setFixedWidth(width)

    def changeEvent(self, event) -> None:  # noqa: N802
        super().changeEvent(event)
        if event.type() in (QEvent.FontChange, QEvent.StyleChange):
            self.fit()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.fit()


__all__ = ["TimeCombo", "parse_time", "time_shape", "clock_text", "round_times"]
