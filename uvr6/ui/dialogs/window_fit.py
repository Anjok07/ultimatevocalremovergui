"""The size of a secondary window across Text Size changes.

The Settings Guide and the Help Guide open at a design size for the current Text Size. Two rules,
the ones the main window follows:

- A window that still has the size UVR gave it takes the new Text Size's design size (for the
  Settings Guide: at its old size the Download Center would cut its filters).
- A window the user sized keeps that size. A larger Text Size may force it to grow (its minimum
  grows with the text), and the size from before the growth comes back once the text allows it.
  A size the user picks while it is grown replaces it.

The size is read before anything changes it. Raising the minimum for the new Text Size can grow
the window (at Huge the minimum is taller than the design size), and a size read after that would
count as the user's.

A window that stood whole on its screen stays whole on it: the growth goes right and down, so a
window near the screen's edge is moved back inside.
"""
from __future__ import annotations

from PySide6.QtCore import QSize
from PySide6.QtWidgets import QWidget

from uvr6.ui import theme
from uvr6.ui.windows import available_geometry, fit_minimum, fit_size


class TextSizeFit:
    """Sizes ``window`` for the current Text Size and keeps the size right when it changes.

    ``width`` and ``height`` are the design size, ``least_width`` and ``least_height`` the design
    minimum, all at Text Size Normal. ``rescale`` is called on every theme or Text Size change,
    ``raise_minimum`` when the content needs a wider minimum than the design's."""

    def __init__(self, window: QWidget, width: int, height: int, least_width: int, least_height: int):
        self.window = window
        self.design = (width, height)
        self.least = (least_width, least_height)
        self._kept: QSize | None = None          # the user's size from before a larger Text Size grew the window
        fit_minimum(window, theme.pixel(least_width), theme.pixel(least_height))
        fit_size(window, theme.pixel(width), theme.pixel(height))
        self._given = QSize(window.size())       # the size UVR gave the window for the Text Size below
        self._left = QSize(window.size())        # the size this object last left the window at
        self._scale = theme.pixel(1000)

    def is_users(self) -> bool:
        """Whether the window has a size the user gave it (not the one UVR did)."""
        return self.window.size() != self._given

    def _resting(self) -> bool:
        window = self.window
        return window.isMaximized() or window.isFullScreen()

    def _inside(self) -> bool:
        window = self.window
        return window.isVisible() and not self._resting() and available_geometry(window).contains(window.frameGeometry())

    def _stay_inside(self) -> None:
        """Move the window the least that puts all of it back on its screen."""
        window = self.window
        area, frame = available_geometry(window), window.frameGeometry()
        x = max(area.left(), min(frame.x(), area.right() + 1 - frame.width()))
        y = max(area.top(), min(frame.y(), area.bottom() + 1 - frame.height()))
        if (x, y) != (frame.x(), frame.y()):
            window.move(x, y)

    def rescale(self) -> None:
        window = self.window
        was = QSize(window.size())               # before the new minimum can grow it
        inside = self._inside()
        fit_minimum(window, theme.pixel(self.least[0]), theme.pixel(self.least[1]))
        if self._scale == theme.pixel(1000) or self._resting():
            return                               # a theme change, or a maximized window (sized when it is next changed)
        self._scale = theme.pixel(1000)
        if was == self._given:
            fit_size(window, theme.pixel(self.design[0]), theme.pixel(self.design[1]))
            self._given = QSize(window.size())
            self._kept = None
        else:
            self._settle(was)
        self._left = QSize(window.size())
        if inside:
            self._stay_inside()

    def raise_minimum(self, width: int, height: int | None = None) -> None:
        """The content needs ``width`` at least (a translation, a large Text Size), and ``height``
        when one is given (Finished Results with Practice open). A window UVR sized keeps counting
        as UVR's when this grows it."""
        window = self.window
        if height is None:
            height = window.minimumHeight()
        if width == window.minimumWidth() and height == window.minimumHeight():
            return
        was = QSize(window.size())
        ours = was == self._given
        inside = self._inside()
        fit_minimum(window, width, height)
        if self._resting():
            return
        if ours:
            self._given = QSize(window.size())
        else:
            self._settle(was)
        self._left = QSize(window.size())
        if inside:
            self._stay_inside()

    def _settle(self, was: QSize) -> None:
        """The user's window: remember the size a larger Text Size took from it, and give it back
        as soon as the minimum allows."""
        window = self.window
        if was != self._left:
            self._kept = None                    # the user sized it since: that size is the one to keep
        if self._kept is None and (window.width() > was.width() or window.height() > was.height()):
            self._kept = was
        if self._kept is None:
            return
        wanted = self._kept.expandedTo(window.minimumSize())
        if wanted != window.size():
            window.resize(wanted)
        if window.size() == self._kept:
            self._kept = None


__all__ = ["TextSizeFit"]
