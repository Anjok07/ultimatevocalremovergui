"""Check boxes and radio buttons perfectly round at every display scale (125 % among them).

At a scale that is not a whole number Qt draws the stylesheet's 16 px box with its 1 px rounded edge
1.25 screen pixels wide, starting wherever it falls: one side reads heavier than the other and the
small corners step. Here each indicator is drawn by the stylesheet itself, every state as it says
(hover, checked, the check mark, focus, disabled), at four times the size where its edges are exact,
then averaged down to the screen's own pixels and set on the window's pixel grid. The same box and the
same check mark, with every edge and corner evenly smoothed on all four sides.

Nothing changes at a whole scale (100 %, 200 %, a Retina Mac), where Qt's own drawing is exact, and
UVR6_SMOOTH_EDGES=off turns it off. The bordered boxes (buttons, fields, dropdowns, lists) are evened
by uvr6/ui/crisp_edges.py, the same idea for their frames.
"""
from __future__ import annotations

import math
import os
import weakref

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QRectF, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication, QCheckBox, QRadioButton, QStyle, QStyleOptionButton, QWidget

SUPER = 4           # the indicator is drawn at this many pixels per screen pixel before it is averaged
_EPS = 1e-6


def enabled() -> bool:
    return os.environ.get("UVR6_SMOOTH_EDGES", "").strip().lower() != "off"


def fractional(ratio: float) -> bool:
    return abs(ratio - round(ratio)) > 1e-3


def _kind(widget) -> tuple | None:
    if isinstance(widget, QRadioButton):
        return QStyle.SE_RadioButtonIndicator, QStyle.PE_IndicatorRadioButton
    if isinstance(widget, QCheckBox):
        return QStyle.SE_CheckBoxIndicator, QStyle.PE_IndicatorCheckBox
    return None


def indicator_rect(widget: QWidget) -> tuple[QRect, QStyleOptionButton] | None:
    kind = _kind(widget)
    if kind is None:
        return None
    option = QStyleOptionButton()
    widget.initStyleOption(option)
    rect = widget.style().subElementRect(kind[0], option, widget)
    if rect.width() < 4 or rect.height() < 4:
        return None
    return rect, option


def on_grid(widget: QWidget, rect: QRect, ratio: float) -> tuple[QRectF, int, int]:
    """``rect`` moved onto whole screen pixels of the window: its place in the widget's coordinates and
    its size in screen pixels (the nearest whole count to its own)."""
    top = widget.window()
    origin = widget.mapTo(top, QPoint(0, 0)) if widget is not top else QPoint(0, 0)
    # toward the inside of the widget, never out of it: a box standing between two screen pixels (a
    # widget at x 402 starts at screen pixel 502.5 at 125 %) rounded to the left would leave its own
    # widget, and the part outside, its left edge, would be cut away.
    # The whole pixel inside is under one away
    x = math.ceil((origin.x() + rect.x()) * ratio - _EPS)
    y = math.ceil((origin.y() + rect.y()) * ratio - _EPS)
    w, h = max(1, round(rect.width() * ratio)), max(1, round(rect.height() * ratio))
    return QRectF(x / ratio - origin.x(), y / ratio - origin.y(), w / ratio, h / ratio), w, h


def smooth_picture(widget: QWidget, rect: QRect, option: QStyleOptionButton, w: int, h: int) -> QImage | None:
    """The indicator as the stylesheet draws it, at SUPER times, averaged down to ``w`` by ``h`` screen pixels."""
    kind = _kind(widget)
    big = QImage(rect.width() * SUPER, rect.height() * SUPER, QImage.Format_ARGB32_Premultiplied)
    if big.isNull() or kind is None:
        return None
    big.setDevicePixelRatio(SUPER)
    big.fill(Qt.transparent)
    painter = QPainter(big)
    if not painter.isActive():
        return None
    try:
        painter.translate(-rect.x(), -rect.y())
        option.rect = rect
        widget.style().drawPrimitive(kind[1], option, painter, widget)
    finally:
        painter.end()
    big.setDevicePixelRatio(1.0)
    small = big.scaled(w, h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    return small


# The smooth picture is drawn once per check box and state and kept,
# so a paint does not draw it again.
_pictures: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()     # widget -> {state key: QImage}
_MAX_PER_WIDGET = 24


def clear_cache() -> None:
    _pictures.clear()


def _state_key(widget: QWidget, rect: QRect, option: QStyleOptionButton, w: int, h: int) -> tuple:
    state = option.state
    names = widget.dynamicPropertyNames()
    from uvr6.ui import crisp_edges

    props = tuple(p for p in (crisp_edges._property(widget, bytes(n.data())) for n in names) if p is not None) if names else ()
    return rect.width(), rect.height(), w, h, int(getattr(state, "value", state)), props


def picture_of(widget: QWidget, rect: QRect, option: QStyleOptionButton, w: int, h: int) -> "QImage | None":
    """The smooth indicator for the state the box is in now, drawn once per state."""
    key = _state_key(widget, rect, option, w, h)
    try:
        known = _pictures.get(widget)
        if known is None:
            known = _pictures[widget] = {}
    except TypeError:
        return smooth_picture(widget, rect, option, w, h)
    picture = known.get(key)
    if picture is None:
        picture = smooth_picture(widget, rect, option, w, h)
        if picture is None:
            return None
        if len(known) >= _MAX_PER_WIDGET:
            known.clear()
        known[key] = picture
    return picture


_PAINT = QEvent.Paint
_STYLE = QEvent.StyleChange


class _Smooth(QObject):
    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        kind = event.type()
        if kind != _PAINT:
            if kind == _STYLE:
                try:
                    _pictures.pop(obj, None)
                except TypeError:
                    pass
            return False
        if not isinstance(obj, (QCheckBox, QRadioButton)):
            return False
        try:
            ratio = obj.devicePixelRatioF()
            if not fractional(ratio):
                return False
            found = indicator_rect(obj)
            if found is None:
                return False
            rect, option = found
            target, w, h = on_grid(obj, rect, ratio)
            picture = picture_of(obj, rect, option, w, h)
            if picture is None:
                return False
            # the widget paints itself (its text and focus), then its indicator is painted over smooth
            type(obj).paintEvent(obj, event)
            painter = QPainter(obj)
            if not painter.isActive():
                return True
            painter.setCompositionMode(QPainter.CompositionMode_Source)
            painter.setClipRect(QRectF(rect).united(target).adjusted(-1, -1, 1, 1))
            painter.fillRect(QRectF(rect).united(target).adjusted(-1, -1, 1, 1), _ground(obj))
            painter.setCompositionMode(QPainter.CompositionMode_SourceOver)
            if picture.devicePixelRatio() != ratio:
                picture.setDevicePixelRatio(ratio)
            painter.drawImage(target.topLeft(), picture)
            painter.end()
            return True
        except RuntimeError:
            return False


def _ground(widget: QWidget):
    from uvr6.ui import crisp_edges

    return crisp_edges._ground(widget)


_smooth: _Smooth | None = None


def install(app: QApplication | None = None) -> _Smooth | None:
    global _smooth
    app = app or QApplication.instance()
    if app is None or not enabled():
        return None
    if _smooth is None:
        _smooth = _Smooth(app)
        from uvr6.ui import event_hub

        event_hub.install(_smooth, (_PAINT, _STYLE), app)
        from uvr6.ui import theme

        theme.lift_during_restyle(_smooth)      # off while the theme restyles, as crisp_edges
        theme.notifier.changed.connect(clear_cache)
    return _smooth
