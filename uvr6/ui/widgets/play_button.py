"""PlayButton: a square media transport button whose glyph morphs between Play and Pause.

The button is a plain icon button for the stylesheet (role "icon", the
same square as every other icon button) and paints its own glyph: a
triangle when idle, two bars when playing. ``set_playing`` animates
between the two in about 180 ms. The triangle is drawn as two halves that
straighten into the pause bars, so the shape never pops. The ink follows
the theme's icon tokens (normal, hover, disabled) and the animation is
restrained: no bounce, no glow, one short ease.

The main window uses it to open the Finished Results player (always the
Play glyph) and the player uses it as its transport control.
"""
from __future__ import annotations

from PySide6.QtCore import Property, QAbstractAnimation, QEasingCurve, QPointF, QRectF, Qt, QVariantAnimation
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QPushButton, QStyle, QStyleOptionButton, QStylePainter, QWidget

from uvr6.ui import rest_look, theme

MORPH_MS = 180


class PlayButton(QPushButton):
    def __init__(self, tooltip: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self.setProperty("role", "icon")
        self.setCursor(Qt.PointingHandCursor)
        if tooltip:
            self.setToolTip(tooltip)
        self._playing = False
        self._progress = 0.0   # 0 = play triangle, 1 = pause bars
        self._hover = False
        self._animation = QVariantAnimation(self)
        self._animation.setDuration(MORPH_MS)
        self._animation.setEasingCurve(QEasingCurve.InOutCubic)
        self._animation.valueChanged.connect(self._set_progress)
        theme.notifier.changed.connect(self.rescale)
        self.rescale()

    # --- state --------------------------------------------------------------------------
    def is_playing(self) -> bool:
        return self._playing

    def set_playing(self, playing: bool, animate: bool = True) -> None:
        playing = bool(playing)
        if playing == self._playing and (self._progress == float(playing) or self._animation.state() == QAbstractAnimation.Running):
            return
        self._playing = playing
        self._animation.stop()
        target = 1.0 if playing else 0.0
        if not animate or not self.isVisible():
            self._set_progress(target)
            return
        self._animation.setStartValue(self._progress)
        self._animation.setEndValue(target)
        self._animation.start()

    def _set_progress(self, value: float) -> None:
        self._progress = float(value)
        self.update()

    def _get_progress(self) -> float:
        return self._progress

    progress = Property(float, _get_progress, _set_progress)

    def rescale(self) -> None:
        from uvr6.ui import icons

        self.setIconSize(icons.icon_size())   # the same artwork size as every icon button
        self.updateGeometry()
        self.update()

    def side(self) -> int:
        return theme.current().icon_button

    def sizeHint(self):  # noqa: N802
        from PySide6.QtCore import QSize

        side = self.side()
        return QSize(side, side)

    def minimumSizeHint(self):  # noqa: N802
        return self.sizeHint()

    def enterEvent(self, event) -> None:
        self._hover = True
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = False
        super().leaveEvent(event)

    # --- painting -----------------------------------------------------------------------
    def ink(self) -> QColor:
        t = theme.current()
        if not self.isEnabled():
            return QColor(t.icon_disabled)
        if self._hover or rest_look.focus_shown(self):     # the focus look is the keyboard's (rest_look)
            return QColor(t.icon_hover)
        return QColor(t.icon)

    def paintEvent(self, event) -> None:
        # the stylesheet draws the frame (background, border, hover and pressed surfaces)
        painter = QStylePainter(self)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        option.text = ""
        option.icon = QIcon()
        painter.drawControl(QStyle.CE_PushButton, option)
        painter.end()

        size = theme.current().icon_size
        rect = self.contentsRect()
        cx, cy = rect.center().x() + 0.5, rect.center().y() + 0.5
        half = size / 2.0
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(self.ink(), max(1.0, size * 0.08), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.setBrush(self.ink())
        for path in self._glyph_paths(cx, cy, half, self._progress):
            p.drawPath(path)
        p.end()

    @staticmethod
    def _glyph_paths(cx: float, cy: float, half: float, k: float) -> list[QPainterPath]:
        """The two shapes that make the glyph at morph position ``k`` (0 play, 1 pause).

        At 0 the halves are the left and right parts of a triangle pointing right.
        At 1 they are two upright bars. Every corner moves on a straight line."""
        k = max(0.0, min(1.0, k))
        # the same optical size as the stop, play and pause files of the icon set (a 24 unit grid
        # where the glyphs span 12 to 14 units), the triangle a touch right of center so it reads as centered
        tri_left = cx - half * 0.50
        tri_right = cx + half * 0.62
        tri_top = cy - half * 0.60
        tri_bottom = cy + half * 0.60
        mid_x = (tri_left + tri_right) / 2.0
        # the pause bars
        bar_w = half * 0.40
        gap = half * 0.24
        bar_top = cy - half * 0.60
        bar_bottom = cy + half * 0.60
        left_bar = (cx - gap / 2.0 - bar_w, cx - gap / 2.0)
        right_bar = (cx + gap / 2.0, cx + gap / 2.0 + bar_w)

        def mix(a: float, b: float) -> float:
            return a + (b - a) * k

        # left half of the triangle: a quad (left top, mid upper, mid lower, left bottom)
        left = [
            QPointF(mix(tri_left, left_bar[0]), mix(tri_top, bar_top)),
            QPointF(mix(mid_x, left_bar[1]), mix((tri_top + cy) / 2.0, bar_top)),
            QPointF(mix(mid_x, left_bar[1]), mix((tri_bottom + cy) / 2.0, bar_bottom)),
            QPointF(mix(tri_left, left_bar[0]), mix(tri_bottom, bar_bottom)),
        ]
        # right half: from the middle to the tip
        right = [
            QPointF(mix(mid_x, right_bar[0]), mix((tri_top + cy) / 2.0, bar_top)),
            QPointF(mix(tri_right, right_bar[1]), mix(cy, bar_top)),
            QPointF(mix(tri_right, right_bar[1]), mix(cy, bar_bottom)),
            QPointF(mix(mid_x, right_bar[0]), mix((tri_bottom + cy) / 2.0, bar_bottom)),
        ]
        paths = []
        for points in (left, right):
            path = QPainterPath(points[0])
            for point in points[1:]:
                path.lineTo(point)
            path.closeSubpath()
            paths.append(path)
        return paths


def glyph_bounds(cx: float, cy: float, half: float, k: float) -> QRectF:
    """The bounding box of the glyph at morph position k."""
    rect = QRectF()
    for path in PlayButton._glyph_paths(cx, cy, half, k):
        rect = rect.united(path.boundingRect())
    return rect


__all__ = ["PlayButton", "glyph_bounds", "MORPH_MS"]
