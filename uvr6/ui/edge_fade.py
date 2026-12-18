"""A soft edge where a scrolling page goes on past what the window shows.

A page of the Settings Guide that is taller than its window used to end in a hard cut, through the
middle of a row. Here the last rows dissolve into the page's own colour at the bottom while more rows
wait below, and at the top once the page has been scrolled. An edge with nothing hidden behind it has no
fade at all, and the fade grows with the first pixels scrolled, so it never pops in or out.

The strips are see-through to the mouse and the keyboard, hold no text for a screen reader, and stop
short of the scroll bar. Skin only: no size, place or layout changes. UVR6_EDGE_FADE=off turns it off.
"""
from __future__ import annotations

import os

from PySide6.QtCore import QEvent, QObject, QRect, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter
from PySide6.QtWidgets import QAbstractScrollArea, QWidget

from uvr6.ui import theme

HEIGHT = 30         # the strip at scale 1.0
DEEPEST = 0.94      # how much of the page's colour covers the very edge
_STOPS = ((0.0, 0.0), (0.35, 0.16), (0.7, 0.58), (1.0, 1.0))    # an eased ramp: no visible start line


def enabled() -> bool:
    return os.environ.get("UVR6_EDGE_FADE", "").strip().lower() != "off"


class _Strip(QWidget):
    def __init__(self, parent: QWidget, at_bottom: bool):
        super().__init__(parent)
        self.at_bottom = at_bottom
        self.strength = 0.0
        self.colour = QColor(0, 0, 0)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setFocusPolicy(Qt.NoFocus)
        self.hide()

    def paintEvent(self, event) -> None:  # noqa: N802
        if self.strength <= 0.0:
            return
        gradient = QLinearGradient(0.0, 0.0, 0.0, float(self.height()))
        for where, share in _STOPS:
            colour = QColor(self.colour)
            colour.setAlphaF(min(1.0, share * DEEPEST * self.strength))
            gradient.setColorAt(where if self.at_bottom else 1.0 - where, colour)
        painter = QPainter(self)
        painter.fillRect(self.rect(), gradient)
        painter.end()


class EdgeFade(QObject):
    """The two strips of one scroll area. ``colour`` gives the colour of the page behind the rows."""

    def __init__(self, area: QAbstractScrollArea, colour=None):
        super().__init__(area)
        self.area = area
        self._colour = colour or (lambda: theme.current().bg)
        self.top = _Strip(area, at_bottom=False)
        self.bottom = _Strip(area, at_bottom=True)
        bar = area.verticalScrollBar()
        bar.valueChanged.connect(self.place)
        bar.rangeChanged.connect(self.place)
        area.viewport().installEventFilter(self)
        area.installEventFilter(self)
        self.place()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() in (QEvent.Resize, QEvent.Show, QEvent.StyleChange, QEvent.PaletteChange):
            self.place()
        return False

    def place(self, *_args) -> None:
        if not enabled():
            self.top.hide()
            self.bottom.hide()
            return
        bar = self.area.verticalScrollBar()
        view = self.area.viewport().geometry()
        height = min(theme.pixel(HEIGHT), max(0, view.height() // 3))
        colour = QColor(self._colour())
        above, below = bar.value() - bar.minimum(), bar.maximum() - bar.value()
        for strip, hidden, y in ((self.top, above, view.top()), (self.bottom, below, view.bottom() + 1 - height)):
            strength = 0.0 if height <= 0 else max(0.0, min(1.0, hidden / height))
            rect = QRect(view.left(), y, view.width(), height)
            if strip.geometry() != rect:
                strip.setGeometry(rect)
            if strength != strip.strength or colour != strip.colour:
                strip.strength, strip.colour = strength, colour
                strip.update()
            strip.setVisible(strength > 0.0)
            if strength > 0.0:
                strip.raise_()


def attach(area: QAbstractScrollArea, colour=None) -> EdgeFade:
    return EdgeFade(area, colour)
