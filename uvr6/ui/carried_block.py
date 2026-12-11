"""The rows under a sliding Advanced Controls drawer, carried as one picture.

While the drawer slides, everything under it moves with it: the row of the Start button, the grip and
the console, whose top edge comes down while its foot stays. Painting each of those widgets again on
every frame takes a whole frame on slower hardware, so the slide would stutter there.

Nothing in that block changes during the motion: it only moves, and the console is cut shorter or
longer at its foot. So the block is drawn once, into a picture taken from the window itself, and for
the length of the motion one widget lies over the block and paints that picture where the block is
on this frame: the rows as they were, moved by whole screen pixels, the console's foot (its frame's
lower edge) where it always is, and, when the console grows, its empty ground between the two. The
widgets underneath are laid out on every frame as usual (the window's arithmetic sees no
difference), Qt simply does not paint what lies wholly under an opaque widget.
When the drawer settles the picture goes away and the widgets are painted once, as themselves.

The picture is taken from the window's own corner on, so every pixel of it is the pixel the window
shows (at 125 % a control starts part way into a screen pixel, and a picture taken of the control
alone would be drawn a fraction of a pixel off). At a fractional display scale the block moves by
whole screen pixels where the widgets themselves were drawn at fractions: under half a screen pixel
of difference, for the frames of the motion only.

It is not used, and the widgets paint themselves, when the picture could be wrong: while a
job runs or the console's text changes, when the console's text does not fit without a scroll bar at
its shortest, when the options pane itself scrolls, inside the emergency scroll, during a fade of the
whole page. A resize, another theme or another workflow ends it at once.

UVR6_CARRIED_BLOCK=off turns it off.
"""
from __future__ import annotations

import math
import os

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QWidget

_EPS = 1e-6
GUARD_MS = 500          # no frame for this long: the motion is over, whatever happened to its last signal
HAND_BACK_MS = 48       # after the drawer settled: the widgets paint themselves again three ticks later, not on its last frame


def enabled() -> bool:
    return os.environ.get("UVR6_CARRIED_BLOCK", "").strip().lower() != "off"


class CarriedBlock(QWidget):
    """The picture of the block, lying over it while the drawer moves (see the module text)."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)             # what lies under it is not painted
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)    # the pointer still reaches the controls
        self.setFocusPolicy(Qt.NoFocus)
        self.hide()
        self._picture = None
        self._window: QWidget | None = None
        self._top_widget: QWidget | None = None
        self._splitter: QWidget | None = None
        self._ratio = 1.0
        self._origin_row = 0        # the picture's first row, counted in the window's screen pixel rows
        self._block_row = 0         # the block's first row when the picture was taken
        self._fixed_row = 0         # from this row down nothing moves (the console's foot)
        self._top0 = 0              # the block's top when the picture was taken, in the window's pixels
        self._bottom0 = 0
        self._width0 = 0
        self._shift_rows = 0
        self._ground = QColor(Qt.black)
        self.uses = 0               # how many motions were carried
        self._guard = QTimer(self)
        self._guard.setSingleShot(True)
        self._guard.setInterval(GUARD_MS)
        self._guard.timeout.connect(self.drop)

    def active(self) -> bool:
        return self._picture is not None

    def begin(self, window: QWidget, top_widget: QWidget, splitter: QWidget, console, ground: QColor) -> bool:
        """Take the picture of the block as it stands: from ``top_widget`` (the Start button's row)
        down to the foot of ``splitter``. False when it cannot be taken."""
        self.drop()
        ratio = float(window.devicePixelRatioF())
        if ratio <= 0:
            return False
        top = top_widget.mapTo(window, QPoint(0, 0)).y()
        bottom = splitter.mapTo(window, QPoint(0, 0)).y() + splitter.height()
        if bottom - top < 8 or window.width() < 8:
            return False
        # the picture starts on a whole screen pixel row of the window, at or over the block's top
        start = top
        while start > 0 and abs(start * ratio - round(start * ratio)) > _EPS:
            start -= 1
        height = min(window.height(), bottom + 2) - start
        picture = window.grab(QRect(0, start, window.width(), height))
        if picture.isNull() or abs(picture.devicePixelRatio() - ratio) > _EPS:
            return False
        # where the block is now that the window was laid out for the picture
        top = top_widget.mapTo(window, QPoint(0, 0)).y()
        bottom = splitter.mapTo(window, QPoint(0, 0)).y() + splitter.height()
        view = console.viewport()
        foot = console.mapTo(window, QPoint(0, 0)).y() + view.geometry().bottom() + 1     # the text ends here
        self._ratio = ratio
        self._origin_row = int(round(start * ratio))
        self._block_row = int(math.floor(top * ratio + _EPS))
        self._fixed_row = int(math.floor(foot * ratio + _EPS))
        if not self._origin_row <= self._block_row < self._fixed_row - 1 < self._origin_row + picture.height():
            return False
        self._picture = picture
        self._window, self._top_widget, self._splitter = window, top_widget, splitter
        self._top0, self._bottom0, self._width0 = top, bottom, window.width()
        self._shift_rows = 0
        self._ground = QColor(ground)
        self.uses += 1
        return True

    def sync(self) -> bool:
        """The block moved (a frame of the drawer): lie over it where it is now. False, and gone, when
        the window is no longer the one the picture was taken of."""
        if self._picture is None:
            return False
        window, top_widget, splitter = self._window, self._top_widget, self._splitter
        body = self.parentWidget()
        try:
            top = top_widget.mapTo(window, QPoint(0, 0)).y()
            corner = splitter.mapTo(window, QPoint(0, 0))
            bottom = corner.y() + splitter.height()
            if (bottom != self._bottom0 or window.width() != self._width0
                    or abs(float(window.devicePixelRatioF()) - self._ratio) > _EPS or bottom - top < 4):
                self.drop()
                return False
            place = splitter.mapTo(body, QPoint(0, 0))
            top_in_body = top_widget.mapTo(body, QPoint(0, 0)).y()
        except RuntimeError:
            self.drop()
            return False
        self._shift_rows = int(round((top - self._top0) * self._ratio))
        self.setGeometry(place.x(), top_in_body, splitter.width(), place.y() + splitter.height() - top_in_body)
        if not self.isVisible():
            self.show()
        self.raise_()
        self.update()
        self._guard.start()
        return True

    def drop(self) -> None:
        """The motion is over (or the picture no longer holds): the widgets paint themselves again."""
        self._guard.stop()
        if self._picture is None and not self.isVisible():
            return
        self._picture = None
        self.hide()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), self._ground)
        picture = self._picture
        if picture is None or self._window is None:
            painter.end()
            return
        ratio = self._ratio
        try:
            corner = self.mapTo(self._window, QPoint(0, 0))
        except RuntimeError:
            painter.end()
            return
        left, top = corner.x() * ratio, corner.y() * ratio      # this widget's corner in the window's screen pixels
        origin, shift, fixed = self._origin_row, self._shift_rows, self._fixed_row
        wide = picture.width()
        end = origin + picture.height()

        def rows(first: int, last: int, at: int) -> None:
            """The picture's rows first..last (the window's screen pixel rows) drawn from row ``at`` on,
            on whole screen pixels (the source is counted in the picture's own pixels)."""
            if last > first:
                painter.drawPixmap(QPointF(-left / ratio, (at - top) / ratio), picture,
                                   QRectF(0.0, float(first - origin), float(wide), float(last - first)))

        # the rows, moved with the drawer: up to the console's foot, where its text is cut
        rows(self._block_row, fixed - max(0, shift), self._block_row + shift)
        if shift < 0:
            # the console grew: its empty ground (the row over its foot, its frame's sides included)
            painter.drawPixmap(QRectF(-left / ratio, (fixed + shift - top) / ratio, wide / ratio, -shift / ratio), picture,
                               QRectF(0.0, float(fixed - 1 - origin), float(wide), 1.0))
        rows(fixed, end, fixed)         # the console's foot, where it always is
        painter.end()


__all__ = ["CarriedBlock", "enabled", "GUARD_MS", "HAND_BACK_MS"]
