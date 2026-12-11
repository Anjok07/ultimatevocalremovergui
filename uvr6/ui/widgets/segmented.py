"""SegmentedControl: one choice out of a few, shown as segments inside one frame.

    [ Separation | Ensemble | Audio Tools ]      [ WAV | FLAC | MP3 ]

The container owns the frame: it paints the rounded border, the raised
surface and the hairline separators between segments. Each segment is a
flat checkable button without a border of its own, inset by a couple of
pixels. The container also paints the chosen surface, snapped to whole
device pixels (the theme's
accent_dim fill with an accent outline) inside that inset. Nothing
overlaps, no margin is negative and no segment can obscure the frame or a
neighbour's edge. The separators next to the chosen segment are not drawn,
so its surface reads as one shape.

Every segment has the same width (the widest label plus the padding), so
each label is centered in its segment and the control looks the same
whatever is chosen. The whole control is one control height tall like the
inputs around it (``tall=True`` adds a little height for the primary
workflow selector). Keys stay what the code stores (``c.WAV``,
``"Separation"``), the labels are what the user reads, ``set_labels``
re-labels the segments when the language changes, and the left and right
arrow keys move the choice.
"""
from __future__ import annotations

import math
from collections.abc import Iterable

from PySide6.QtCore import QEasingCurve, QPoint, QRectF, QSize, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QSizePolicy, QWidget

from uvr6.ui import pixel_snap, rest_look, theme

INSET = 2        # pixels between the frame and a segment at scale 1.0 (the selected surface is inset by this)
SEPARATOR = 3    # pixels between two segments at scale 1.0, the separator line sits in the middle


def inset() -> int:
    """The frame inset at the current UI scale."""
    return theme.pixel(INSET)


def separator() -> int:
    """The room between two segments at the current UI scale."""
    return theme.pixel(SEPARATOR)


class _Segment(QPushButton):
    """One segment: a flat checkable button whose arrow keys move the choice."""

    def __init__(self, text: str, control: "SegmentedControl"):
        super().__init__(text, control)
        self.control = control
        self.setCheckable(True)
        self.setProperty("role", "segment")
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key_Left, Qt.Key_Right):
            self.control.step(1 if event.key() == Qt.Key_Right else -1)
            event.accept()
            return
        super().keyPressEvent(event)

    # the container paints the chosen surface, so it repaints when the hover or the focus moves
    def enterEvent(self, event) -> None:  # noqa: N802
        super().enterEvent(event)
        self.control.update()

    def leaveEvent(self, event) -> None:  # noqa: N802
        super().leaveEvent(event)
        self.control.update()

    def focusInEvent(self, event) -> None:  # noqa: N802
        super().focusInEvent(event)
        self.control.update()

    def focusOutEvent(self, event) -> None:  # noqa: N802
        super().focusOutEvent(event)
        self.control.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.control.segment_size()

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return self.sizeHint()


class SegmentedControl(QWidget):
    changed = Signal(str)   # the key of the newly chosen segment (user or programmatic change)

    def __init__(self, options: Iterable[tuple[str, str]], tall: bool = False, min_segment: int = 0,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.tall = tall
        self.min_segment = min_segment     # minimum segment width at scale 1.0 (0: from the labels)
        self._keys: list[str] = []
        self._buttons: dict[str, _Segment] = {}
        self._current: str | None = None
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(inset(), inset(), inset(), inset())
        self._layout.setSpacing(separator())
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.setAttribute(Qt.WA_StyledBackground, False)
        self.set_options(options)
        theme.notifier.changed.connect(self.rescale)

    # --- building -----------------------------------------------------------------------
    def set_options(self, options: Iterable[tuple[str, str]]) -> None:
        for button in self._buttons.values():
            self._layout.removeWidget(button)
            button.deleteLater()
        self._buttons.clear()
        self._keys = []
        for key, label in options:
            button = _Segment(label, self)
            button.clicked.connect(lambda _checked=False, k=key: self._on_clicked(k))
            self._layout.addWidget(button)
            self._buttons[key] = button
            self._keys.append(key)
        if self._keys and self._current not in self._keys:
            self.set_current(self._keys[0], emit=False)
        self._rove_focus()
        self.rescale()

    def _rove_focus(self) -> None:
        """One Tab stop for the control: the chosen segment takes the focus from the keyboard, the
        others only from a click, and the arrow keys move between them."""
        for key, button in self._buttons.items():
            button.setFocusPolicy(Qt.StrongFocus if key == self._current else Qt.ClickFocus)

    def set_labels(self, labels: dict[str, str]) -> None:
        """Relabel segments by key (runtime language change)."""
        for key, text in labels.items():
            if key in self._buttons:
                self._buttons[key].setText(text)
        self.rescale()

    def rescale(self) -> None:
        self._layout.setContentsMargins(inset(), inset(), inset(), inset())
        self._layout.setSpacing(separator())
        for button in self._buttons.values():
            button.updateGeometry()
        self.updateGeometry()
        self.update()

    # --- geometry: every segment is the widest one -----------------------------------------
    def segment_size(self) -> QSize:
        pad = theme.pixel(26 if self.tall else 14)
        widest = 0
        for button in self._buttons.values():
            widest = max(widest, button.fontMetrics().horizontalAdvance(button.text()))
        width = max(widest + 2 * pad, theme.pixel(self.min_segment))
        height = self.control_height() - 2 * inset()
        return QSize(width, height)

    def control_height(self) -> int:
        t = theme.current()
        return t.control_height + (theme.pixel(4) if self.tall else 0)

    def sizeHint(self) -> QSize:  # noqa: N802
        seg = self.segment_size()
        count = max(1, len(self._keys))
        return QSize(count * seg.width() + (count - 1) * separator() + 2 * inset(), self.control_height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return self.sizeHint()

    # --- state ----------------------------------------------------------------------------
    def keys(self) -> list[str]:
        return list(self._keys)

    def button(self, key: str) -> QPushButton:
        return self._buttons[key]

    def current(self) -> str | None:
        return self._current

    def set_current(self, key: str, emit: bool = True) -> None:
        if key not in self._buttons:
            return
        changed = key != self._current
        if changed:
            self._fade_to(key)
            # the press and release fades (state_fade) lay a picture of a segment's old look over it for up
            # to 180 ms, which would hide the chosen look's own fade below. The choice changing ends
            # them, so the chosen look's fade (_fade_to) is what shows, from the first refresh
            from uvr6.ui import state_fade

            for button in self._buttons.values():
                state_fade.finish(button)
        self._current = key
        focused = any(button.hasFocus() for button in self._buttons.values())
        for k, button in self._buttons.items():
            if button.isChecked() != (k == key):
                button.setChecked(k == key)
        self._rove_focus()
        if focused and not self._buttons[key].hasFocus():
            self._buttons[key].setFocus()   # the focus ring stays on the chosen segment
        self.update()
        if changed and emit:
            self.changed.emit(key)

    def _on_clicked(self, key: str) -> None:
        # a click on the chosen segment keeps it chosen (the group is exclusive by hand)
        self.set_current(key, emit=True)

    def set_segment_enabled(self, key: str, enabled: bool) -> None:
        if key in self._buttons:
            self._buttons[key].setEnabled(enabled)

    def step(self, delta: int) -> None:
        """Move the choice one segment left (-1) or right (+1), skipping disabled ones."""
        if self._current not in self._keys:
            return
        index = self._keys.index(self._current) + delta
        while 0 <= index < len(self._keys):
            key = self._keys[index]
            if self._buttons[key].isEnabled():
                self.set_current(key)
                self._buttons[key].setFocus()
                return
            index += delta

    # --- painting: the frame and the separators belong to the container -----------------------
    def chosen_colors(self, t=None) -> tuple[str, str] | None:
        """The chosen segment's (surface, edge), None when nothing chosen is enabled. A light theme's
        chosen segment is solid accent (brighter under the mouse), a dark theme's is its segment_bg
        with its segment_border (the accent_bright edge under the mouse or with the focus)."""
        t = t or theme.current()
        button = self._buttons.get(self._current)
        if button is None or not button.isChecked() or not button.isEnabled():
            return None
        hot = button.underMouse()
        if not t.is_dark:
            colour = t.accent_bright if hot else t.accent
            return colour, colour
        edge = t.accent_bright if (hot or rest_look.focus_shown(button)) else t.resolved("segment_border")
        return t.resolved("segment_bg"), edge

    def _grid(self, painter: QPainter | None = None) -> tuple[float, float, float]:
        """The display scale and the control's own top left on the device grid, as (d, ox, oy). While
        painting they are the painter's own (``pixel_snap.grid_of``: right on the screen, in a grab
        and in a picture of another scale), otherwise the window's scale and the control's place in
        its window, which is the same thing on the screen."""
        grid = pixel_snap.grid_of(painter) if painter is not None else None
        if grid is not None:
            return grid.sx, grid.dx, grid.dy
        d = self.devicePixelRatioF() or 1.0
        origin = self.mapTo(self.window(), QPoint(0, 0))
        return d, origin.x() * d, origin.y() * d

    def frame_device(self, painter: QPainter | None = None) -> tuple[float, float, int, int, int, int, int, int] | None:
        """The frame on the window's device grid: (ox, oy, left, top, right, bottom, line, gap), with
        the control's own top left (ox, oy, possibly fractional), the frame's outer edges in whole
        device pixels inside the control, the frame line's width and the gap between the line and the
        chosen surface, both whole device pixels. A frame drawn on half pixels (a
        display scale of 125 %) would give gaps of different widths above and beside the chosen
        segment. Snapped, the gap is the same count of pixels on every side."""
        if self.width() <= 0 or self.height() <= 0:
            return None
        d, ox, oy = self._grid(painter)
        left, top = math.ceil(ox - 1e-6), math.ceil(oy - 1e-6)
        right, bottom = math.floor(ox + self.width() * d + 1e-6), math.floor(oy + self.height() * d + 1e-6)
        line = pixel_snap.device_pixels(1, d)
        gap = max(1, math.floor(inset() * d - line + 0.5))
        return ox, oy, left, top, right, bottom, line, gap

    # the chosen look cross-fades from the old segment to the new one, each in its own place.
    # Nothing moves: the old segment's surface fades out while the new one's fades
    # in, over the mode change's fade (page_fade.MODE_MS). A quick second click starts from the levels on
    # the screen then. Instant when the fades are off (Reduce Motion, the offscreen platform) or hidden.
    _fade = None
    _levels: "dict | None" = None       # per segment key, how much of its chosen look shows (None: at rest)
    _from: "dict | None" = None

    def _fade_to(self, key: str) -> None:
        from uvr6.ui import page_fade, state_fade

        now = self.levels()
        if self._fade is not None:
            self._fade.stop()
        if not self.isVisible() or not state_fade.active():
            self._levels = self._from = None
            return
        if self._fade is None:
            self._fade = QVariantAnimation(self)
            # OutCubic, so the first refresh after the click already shows a clear part of the change
            # (InOutSine starts too slowly for that)
            self._fade.setEasingCurve(QEasingCurve.OutCubic)
            self._fade.setStartValue(0.0)
            self._fade.setEndValue(1.0)
            self._fade.valueChanged.connect(self._fade_step)
            self._fade.finished.connect(self._fade_done)
        self._fade.setDuration(page_fade.MODE_MS)
        self._from = now
        self._target = key
        self._levels = dict(now)
        self._fade.start()
        # one refresh in already, as the page fades start (state_fade's quick start): the click's own repaint
        # shows a clear part of the change, not the old look for a frame
        self._fade.setCurrentTime(min(16, page_fade.MODE_MS))

    def _fade_step(self, value) -> None:
        k = float(value or 0.0)
        start = self._from or {}
        self._levels = {key: start.get(key, 0.0) + ((1.0 if key == self._target else 0.0) - start.get(key, 0.0)) * k
                        for key in self._keys}
        self.update()

    def _fade_done(self) -> None:
        self._levels = self._from = None
        self.update()

    def fading(self) -> bool:
        return self._fade is not None and self._fade.state() == QVariantAnimation.Running

    def levels(self) -> dict:
        """How much of its chosen look each segment shows now (1 for the chosen one at rest)."""
        if self._levels is not None and self.fading():
            return dict(self._levels)
        return {key: (1.0 if key == self._current else 0.0) for key in self._keys}

    def chosen_rect(self, painter: QPainter | None = None, key: "str | None" = None) -> QRectF | None:
        """Where the chosen surface is painted, in the control's own coordinates: ``gap`` device pixels
        inside the frame line above, below and at the control's two ends (the first segment's left,
        the last one's right), and on whole device pixels between two segments, so every gap around
        it is the same exact count of device pixels (``frame_device``)."""
        key = self._current if key is None else key
        button = self._buttons.get(key)
        grid = self.frame_device(painter)
        if button is None or grid is None:
            return None
        d = self._grid(painter)[0]
        ox, oy, left, top, right, bottom, line, gap = grid
        g = button.geometry()
        inner = line + gap
        x0 = left + inner if key == self._keys[0] else round(ox + g.left() * d)
        x1 = right - inner if key == self._keys[-1] else round(ox + (g.left() + g.width()) * d)
        y0, y1 = top + inner, bottom - inner
        return QRectF((x0 - ox) / d, (y0 - oy) / d, (x1 - x0) / d, (y1 - y0) / d)

    def _frame_rect(self, painter: QPainter | None = None) -> tuple[QRectF, float] | None:
        """The frame's outer rectangle in the control's coordinates and its line width (logical)."""
        grid = self.frame_device(painter)
        if grid is None:
            return None
        d = self._grid(painter)[0]
        ox, oy, left, top, right, bottom, line, _gap = grid
        return QRectF((left - ox) / d, (top - oy) / d, (right - left) / d, (bottom - top) / d), line / d

    def _paint_chosen(self, p: QPainter, t) -> None:
        if not self.fading():
            self._paint_chosen_at(p, t, self.chosen_colors(t), self.chosen_rect(p))
            return
        # mid fade: each segment's chosen look at its own level, in its own place
        rest = (t.accent, t.accent) if not t.is_dark else (t.resolved("segment_bg"), t.resolved("segment_border"))
        for key, level in self.levels().items():
            button = self._buttons.get(key)
            if level <= 0.004 or button is None or not button.isEnabled():
                continue
            colors = self.chosen_colors(t) if key == self._current else rest
            p.save()
            p.setOpacity(min(1.0, level))
            self._paint_chosen_at(p, t, colors or rest, self.chosen_rect(p, key))
            p.restore()

    def _paint_chosen_at(self, p: QPainter, t, colors, rect) -> None:
        if colors is None or rect is None or rect.height() <= 0 or rect.width() <= 0:
            return
        surface, edge = colors
        d = self._grid(p)[0]
        frame = self._frame_rect(p)
        # the chosen surface has the buttons' own radius
        # (smooth, round edges), and the frame around it the radius plus the gap,
        # so the two curves stay concentric (paintEvent)
        radius = float(t.radius)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(edge))
        p.drawRoundedRect(rect, radius, radius)
        if edge != surface:
            line = pixel_snap.device_pixels(1, d) / d      # a one pixel edge, whole device pixels
            p.setBrush(QColor(surface))
            p.drawRoundedRect(rect.adjusted(line, line, -line, -line), max(0.0, radius - line), max(0.0, radius - line))

    def paintEvent(self, event) -> None:
        t = theme.current()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        chosen, outer_now = self.chosen_rect(p), self._frame_rect(p)
        reach = (chosen.top() - outer_now[0].top()) if chosen is not None and outer_now is not None else 0.0
        radius = float(t.radius) + max(0.0, reach)       # concentric with the chosen surface's corner
        # the frame as two fills on whole device pixels (the line, then the surface inside it), so
        # its line is the same width on every side at any display scale
        outer = self._frame_rect(p)
        if outer is not None:
            frame, line = outer
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(t.border))
            p.drawRoundedRect(frame, radius, radius)
            p.setBrush(QColor(t.bg_raised))
            p.drawRoundedRect(frame.adjusted(line, line, -line, -line), max(0.0, radius - line), max(0.0, radius - line))
        self._paint_chosen(p, t)
        # a hairline between two segments, never beside the chosen one (its surface is one shape): whole
        # device columns of its one colour at any display scale (pixel_snap.vline), where an antialiased
        # pen on a half pixel would smear it over two or three columns at 125 %
        hairline = QColor(t.border_soft)
        buttons = [self._buttons[k] for k in self._keys]
        top, bottom = inset() + theme.pixel(4), self.height() - inset() - theme.pixel(4)
        lit = {key for key, level in self.levels().items() if level > 0.004} if self.fading() else set()
        for (lk, left), (rk, right) in zip(zip(self._keys, buttons), zip(self._keys[1:], buttons[1:])):
            if left.isChecked() or right.isChecked() or lk in lit or rk in lit:
                continue                # never beside a segment whose chosen look still shows
            x = (left.geometry().right() + 1 + right.geometry().left()) / 2.0
            pixel_snap.vline(p, x, top, bottom, hairline, centered=True)
        p.end()


__all__ = ["SegmentedControl", "INSET", "SEPARATOR", "inset", "separator"]
