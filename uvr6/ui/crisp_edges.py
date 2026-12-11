"""Even edges on buttons, fields and dropdowns at a screen scale that is not a whole number.

At 125 % a control's 1 px edge is 1.25 screen pixels wide and starts wherever its position falls,
often on half a screen pixel. Qt blends such an edge over the pixels it touches, so one side of a
button, a field, a bordered list or a tree comes out as a pale pixel and the opposite side as a
solid one: each side of each control reads at its own weight, as if it had a shadow.

This module redraws the outer band of every bordered control after its own paint, on whole screen
pixels of its window: the frame's four sides start and end on the window's pixel grid (as the
workflow switch does, ``segmented.frame_device``), the edge is a whole number
of screen pixels (1 at 125 %, 2 at 150 % and 175 %), and the rounded corners keep the theme's
radius. The colours are never guessed: the control is first drawn once at a whole scale into a
small picture, where every edge is exact, and the edge colour, the edge width, the fill and which
corners are square (a box with its list open) are read from it. So every state the stylesheet knows
(hover, focus, pressed, an open list, a wrong value, High contrast outlines) comes out as the
stylesheet says, only on whole pixels. The picture is drawn through the style with the
control's own options, never by painting the control again (that breaks Qt's painting). The text inside is never touched.

Nothing happens at a whole scale (100 %, 200 %, a Retina Mac): Qt's own edges are exact there.
UVR6_CRISP_EDGES=off turns it off.
"""
from __future__ import annotations

import math
import os
import weakref

from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPixmap, QRegion
from PySide6.QtWidgets import (QAbstractItemView, QAbstractSpinBox, QApplication, QComboBox, QFrame, QLineEdit, QPlainTextEdit,
                               QPushButton, QStyle, QStyleOptionButton, QStyleOptionComboBox, QStyleOptionFrame,
                               QStyleOptionSpinBox, QTextEdit, QWidget)

# scroll areas with a frame of their own: lists and trees, and the console and the log boxes
# (their top and bottom lines spread over two pixels at 125 %, the left one crisp)
_FRAMED = (QAbstractItemView, QPlainTextEdit, QTextEdit)
# a band picture is kept only for a control up to this many screen pixels (a button, a field, a
# dropdown). A list or the console is as large as the window lets it be, and a picture for every size
# it passes through while the window is dragged would add up to hundreds of megabytes: those are drawn
# straight onto the control, which they need only when their frame repaints.
_MAX_BAND_PIXELS = 60_000

# button roles with no frame of four sides: a link, the drawer bar (a top edge only), the
# workflow switch (it draws its own exact frame)
_SKIP_ROLES = ("link", "disclosure", "segment")
_EPS = 1e-6


def enabled() -> bool:
    return os.environ.get("UVR6_CRISP_EDGES", "").strip().lower() != "off"


def fractional(ratio: float) -> bool:
    return abs(ratio - round(ratio)) > 1e-3


def _wanted(widget: QWidget) -> bool:
    if isinstance(widget, QPushButton):
        if widget.isFlat():
            return False
        return widget.property("role") not in _SKIP_ROLES
    if isinstance(widget, QLineEdit):
        parent = widget.parentWidget()
        return not isinstance(parent, (QComboBox, QAbstractSpinBox))     # the box draws the frame
    if isinstance(widget, _FRAMED):
        # a list or tree with its own frame (the Inputs window's list),
        # never an open dropdown list (popup_motion's frame)
        return widget.window().windowType() != Qt.Popup and widget.frameShape() != widget.Shape.NoFrame
    return isinstance(widget, (QComboBox, QAbstractSpinBox))


class Look:
    """What the control's own paint shows at a whole scale: edge colour and width, the fill (None
    where the page shows through) and which corners are square."""

    __slots__ = ("edge", "width", "fill", "square", "top", "bottom")

    def __init__(self, edge: QColor, width: int, fill: "QColor | None", square: tuple,
                 top: "QColor | None" = None, bottom: "QColor | None" = None):
        self.edge, self.width, self.fill, self.square = edge, width, fill, square
        # an open box or button: its edge on its list's side is the faint grey line (theme._open_edge_rules)
        self.top, self.bottom = top, bottom


def _same(a: QColor, b: QColor, tol: int = 2) -> bool:
    return (abs(a.red() - b.red()) <= tol and abs(a.green() - b.green()) <= tol
            and abs(a.blue() - b.blue()) <= tol and abs(a.alpha() - b.alpha()) <= tol)


def read_look(widget: QWidget, picture: QImage) -> "Look | None":
    """The look read from ``picture``, the control drawn at scale 1 on a transparent ground. None
    when it has no edge on all four sides (nothing to even out)."""
    w, h = picture.width(), picture.height()
    if w < 8 or h < 8:
        return None
    my, mx = h // 2, w // 2
    edge = picture.pixelColor(0, my)
    if edge.alpha() < 250:
        return None
    if not _same(picture.pixelColor(w - 1, my), edge):
        return None
    # the top or the bottom may differ: an open box's edge on its list's side
    top, bottom = picture.pixelColor(mx, 0), picture.pixelColor(mx, h - 1)
    if top.alpha() < 250 or bottom.alpha() < 250:
        return None
    top = None if _same(top, edge) else top
    bottom = None if _same(bottom, edge) else bottom
    if top is not None and bottom is not None:
        return None
    width = 2 if _same(picture.pixelColor(1, my), edge) and _same(picture.pixelColor(w - 2, my), edge) else 1
    fill = picture.pixelColor(width + 1, my)
    if fill.alpha() < 250:
        fill = None
    square = tuple(picture.pixelColor(x, y).alpha() >= 250 for x, y in ((0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)))
    return Look(edge, width, fill, square, top, bottom)


def device_frame(widget: QWidget, ratio: float) -> "QRectF | None":
    """The control's frame on whole screen pixels of its window, in the control's own coordinates."""
    top = widget.window()
    try:
        origin = widget.mapTo(top, QPoint(0, 0)) if widget is not top else QPoint(0, 0)
    except RuntimeError:
        return None
    ox, oy = origin.x() * ratio, origin.y() * ratio
    left, top_ = math.ceil(ox - _EPS), math.ceil(oy - _EPS)
    right = math.floor(ox + widget.width() * ratio + _EPS)
    bottom = math.floor(oy + widget.height() * ratio + _EPS)
    if right - left < 4 or bottom - top_ < 4:
        return None
    return QRectF((left - ox) / ratio, (top_ - oy) / ratio, (right - left) / ratio, (bottom - top_) / ratio)


def _rounded(rect: QRectF, radius: float, square: tuple) -> QPainterPath:
    """A rounded rectangle whose corners in ``square`` (top left, top right, bottom right, bottom
    left) are square."""
    path = QPainterPath()
    r = max(0.0, min(radius, rect.width() / 2, rect.height() / 2))
    x0, y0, x1, y1 = rect.left(), rect.top(), rect.right(), rect.bottom()
    tl, tr, br, bl = (0.0 if s else r for s in square)
    path.moveTo(x0 + tl, y0)
    path.lineTo(x1 - tr, y0)
    if tr:
        path.arcTo(QRectF(x1 - 2 * tr, y0, 2 * tr, 2 * tr), 90, -90)
    path.lineTo(x1, y1 - br)
    if br:
        path.arcTo(QRectF(x1 - 2 * br, y1 - 2 * br, 2 * br, 2 * br), 0, -90)
    path.lineTo(x0 + bl, y1)
    if bl:
        path.arcTo(QRectF(x0, y1 - 2 * bl, 2 * bl, 2 * bl), 270, -90)
    path.lineTo(x0, y0 + tl)
    if tl:
        path.arcTo(QRectF(x0, y0, 2 * tl, 2 * tl), 180, -90)
    path.closeSubpath()
    return path


def _draw_band(painter: QPainter, width: int, height: int, frame: QRectF, look: Look, ratio: float,
               ground: QColor, radius: float) -> None:
    """The outer band of a control of ``width`` by ``height`` in the painter's coordinates: the ground,
    the edge on whole screen pixels and the fill inside it. The inside (text, arrow, caret) is left."""
    line = max(1, round(look.width * ratio)) / ratio            # whole screen pixels
    keep = max(radius, look.width) + 2
    whole = QRegion(0, 0, width, height)
    band = whole.subtracted(QRegion(int(keep), int(keep), max(0, width - 2 * int(keep)), max(0, height - 2 * int(keep))))
    painter.setClipRegion(band, Qt.IntersectClip)
    painter.fillRect(0, 0, width, height, ground)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setPen(Qt.NoPen)
    painter.fillPath(_rounded(frame, radius, look.square), look.edge)
    inside = frame.adjusted(line, line, -line, -line)
    painter.fillPath(_rounded(inside, max(0.0, radius - line), look.square), look.fill or ground)
    for colour, y in ((look.top, frame.top()), (look.bottom, frame.bottom() - line)):
        if colour is not None:
            # between the side edges, on whole screen pixels, as the open list's seam runs on below it
            painter.save()
            painter.setClipPath(_rounded(frame, radius, look.square), Qt.IntersectClip)
            painter.fillRect(QRectF(frame.left() + line, y, frame.width() - 2 * line, line), colour)
            painter.restore()


def paint_edges(widget: QWidget, look: Look, ratio: float, ground: QColor) -> None:
    """Redraw the outer band of ``widget`` (already painted by its own paintEvent) on whole pixels."""
    from uvr6.ui import theme

    frame = device_frame(widget, ratio)
    if frame is None:
        return
    painter = QPainter(widget)
    if not painter.isActive():
        return
    _draw_band(painter, widget.width(), widget.height(), frame, look, ratio, ground, float(theme.current().radius))
    painter.end()


# ---------------------------------------------------------------------------------------- the caches
# Reading a look and building the band costs about 0.5 ms (the control drawn through the stylesheet
# into a new picture, two paths built and filled), and a hover fade repaints a control a dozen times,
# a page fade every control seven times. So the look is read once per control and state, and the
# finished band is one picture per look, size and place on the pixel grid, drawn with one blit.
_looks: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()      # widget -> {state key: Look or None}
_bands: dict = {}                                                       # (look, size, phase, ground) -> QPixmap
_MAX_LOOKS_PER_WIDGET = 32
_MAX_BANDS = 300


def clear_caches() -> None:
    """After a theme, text size or stylesheet change: every look is read again."""
    _looks.clear()
    _bands.clear()


def _number(value) -> int:
    try:
        return int(getattr(value, "value", value))
    except (TypeError, ValueError):
        return hash(str(value))


def _option(widget: QWidget):
    """The control's own style option and what to draw with it, or None for a kind not handled."""
    try:
        if isinstance(widget, QPushButton):
            option, kind = QStyleOptionButton(), "button"
        elif isinstance(widget, QComboBox):
            option, kind = QStyleOptionComboBox(), "combo"
        elif isinstance(widget, QLineEdit):
            option, kind = QStyleOptionFrame(), "field"
        elif isinstance(widget, QAbstractSpinBox):
            option, kind = QStyleOptionSpinBox(), "spin"
        elif isinstance(widget, _FRAMED):
            option, kind = QStyleOptionFrame(), "view"
        else:
            return None
        widget.initStyleOption(option)
    except (AttributeError, TypeError):     # a control whose options Python cannot reach
        return None
    return kind, option


def _property(widget: QWidget, name: bytes) -> "tuple | None":
    """A dynamic property as (name, value) for a state key, None for one that says nothing about the
    look. Qt's and PySide's own (``_q_...``, ``_PySide...``) are left out: one cannot be read from
    Python at all (reading it raises), and another holds a font whose text carries a new memory
    address at every read, so no key would ever match. A value that is not a plain one counts by
    its type."""
    if name.startswith(b"_q_") or name.startswith(b"_PySide") or name.startswith(b"_caps"):
        return None
    try:
        value = widget.property(name.decode())
    except Exception:  # noqa: BLE001
        return name, "?"
    if value is None or isinstance(value, (str, int, float, bool)):
        return name, value
    return name, type(value).__name__


def _state_key(widget: QWidget, option) -> tuple:
    """Everything the stylesheet can tell apart on this control: its size, the style's state bits
    (enabled, hover, focus, pressed, on, open), the option's own switches and its dynamic properties
    (role, popup_side, a wrong value and the like)."""
    extras = tuple(_number(getattr(option, name)) for name in ("features", "editable", "frame", "activeSubControls")
                   if hasattr(option, name))
    names = widget.dynamicPropertyNames()
    props = tuple(p for p in (_property(widget, bytes(n.data())) for n in names) if p is not None) if names else ()
    return widget.width(), widget.height(), _number(option.state), extras, props


def _sample(widget: QWidget, kind: str, option) -> "QImage | None":
    w, h = widget.width(), widget.height()
    if w < 8 or h < 8:
        return None
    picture = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
    if picture.isNull():
        return None
    picture.setDevicePixelRatio(1.0)
    picture.fill(Qt.transparent)
    style = widget.style()
    painter = QPainter(picture)
    if not painter.isActive():
        return None
    try:
        if kind == "button":
            style.drawControl(QStyle.CE_PushButtonBevel, option, painter, widget)
        elif kind == "combo":
            style.drawComplexControl(QStyle.CC_ComboBox, option, painter, widget)
        elif kind == "field":
            style.drawPrimitive(QStyle.PE_PanelLineEdit, option, painter, widget)
        elif kind == "spin":
            style.drawComplexControl(QStyle.CC_SpinBox, option, painter, widget)
        elif kind == "view":
            style.drawPrimitive(QStyle.PE_Widget, option, painter, widget)    # the list's own fill
            style.drawPrimitive(QStyle.PE_Frame, option, painter, widget)     # the stylesheet's border
        else:
            return None
    except (AttributeError, TypeError):
        return None
    finally:
        painter.end()
    return picture


def sample(widget: QWidget) -> "QImage | None":
    """The control's frame and fill as its style draws them at scale 1, on a transparent ground.
    Drawn through the style with the control's own options, never through its paint event (a
    widget drawn again from inside its own paint breaks Qt's painting)."""
    found = _option(widget)
    return _sample(widget, *found) if found is not None else None


def look_of(widget: QWidget) -> "Look | None":
    """The control's look in the state it is in now, read once per state and kept."""
    found = _option(widget)
    if found is None:
        return None
    kind, option = found
    key = _state_key(widget, option)
    try:
        known = _looks.get(widget)
        if known is None:
            known = _looks[widget] = {}
    except TypeError:                       # a widget that cannot be kept weakly: read it every time
        picture = _sample(widget, kind, option)
        return read_look(widget, picture) if picture is not None else None
    if key in known:
        return known[key]
    picture = _sample(widget, kind, option)
    look = read_look(widget, picture) if picture is not None else None
    if look is not None and kind == "view" and look.fill is not None and _same(look.edge, look.fill):
        look = None         # a box without a frame (the Help page): nothing to even out, its text is left alone
    if len(known) >= _MAX_LOOKS_PER_WIDGET:
        known.clear()
    known[key] = look
    return look


def _phase(widget: QWidget, ratio: float) -> "tuple[float, float] | None":
    """How far the control's corner lies past a whole screen pixel of its window, in screen pixels."""
    top = widget.window()
    try:
        origin = widget.mapTo(top, QPoint(0, 0)) if widget is not top else QPoint(0, 0)
    except RuntimeError:
        return None
    ox, oy = origin.x() * ratio, origin.y() * ratio
    return round(ox - math.floor(ox + _EPS), 4), round(oy - math.floor(oy + _EPS), 4)


def band_picture(width: int, height: int, look: Look, ratio: float, phase: tuple, ground: QColor, radius: float):
    """The finished band of a control of this size, look and place on the pixel grid, as a picture whose
    own pixels are the screen's (kept: one per look, size, phase and ground). None when too small."""
    fill = look.fill.rgba() if look.fill is not None else None
    ends = tuple(c.rgba() if c is not None else None for c in (look.top, look.bottom))
    key = (look.edge.rgba(), look.width, fill, look.square, ends, width, height, ratio, phase, ground.rgba(), radius)
    picture = _bands.get(key)
    if picture is not None:
        return picture
    fx, fy = phase
    left, top_ = math.ceil(fx - _EPS), math.ceil(fy - _EPS)
    right = math.floor(fx + width * ratio + _EPS)
    bottom = math.floor(fy + height * ratio + _EPS)
    if right - left < 4 or bottom - top_ < 4:
        return None
    frame = QRectF((left - fx) / ratio, (top_ - fy) / ratio, (right - left) / ratio, (bottom - top_) / ratio)
    picture = QPixmap(math.ceil(fx + width * ratio), math.ceil(fy + height * ratio))
    if picture.isNull():
        return None
    picture.setDevicePixelRatio(ratio)
    picture.fill(Qt.transparent)
    painter = QPainter(picture)
    if not painter.isActive():
        return None
    painter.translate(fx / ratio, fy / ratio)       # the control's corner, where it lies on the grid
    _draw_band(painter, width, height, frame, look, ratio, ground, radius)
    painter.end()
    if len(_bands) >= _MAX_BANDS:
        _bands.clear()
    _bands[key] = picture
    return picture


def _ground(widget: QWidget) -> QColor:
    """The colour the control sits on: its parent's background."""
    parent = widget.parentWidget()
    if parent is None:
        from uvr6.ui import theme

        return QColor(theme.current().bg)
    return parent.palette().color(parent.backgroundRole())


_PAINT = QEvent.Paint
_STYLE = QEvent.StyleChange


class _Even(QObject):
    """Paints the even edges after each bordered control's own paint (see the module text)."""

    def eventFilter(self, obj, event):  # noqa: N802
        kind = event.type()
        if kind != _PAINT:
            if kind == _STYLE:              # its stylesheet changed: its looks are read again
                try:
                    _looks.pop(obj, None)
                except TypeError:
                    pass
            return False
        try:
            if not isinstance(obj, QWidget) or not _wanted(obj):
                return False
            ratio = obj.devicePixelRatioF()
            if not fractional(ratio):
                return False
            look = look_of(obj)
            if look is None:
                return False
            phase = _phase(obj, ratio)
            if phase is None:
                return False
            from uvr6.ui import theme

            radius = float(theme.current().radius)
            large = obj.width() * obj.height() * ratio * ratio > _MAX_BAND_PIXELS
            picture = None
            if not large:
                picture = band_picture(obj.width(), obj.height(), look, ratio, phase, _ground(obj), radius)
                if picture is None:
                    return False
            if isinstance(obj, _FRAMED):
                # a list's own paintEvent paints its rows on the viewport, which this event (the
                # frame's) may not do: "QPainter::begin: Paint device returned engine == 0" on every
                # repaint. Only the frame is painted here.
                QFrame.paintEvent(obj, event)
            else:
                type(obj).paintEvent(obj, event)
            if large:
                paint_edges(obj, look, ratio, _ground(obj))
                return True
            painter = QPainter(obj)
            if painter.isActive():
                # the picture's pixels are the screen's: set back by the phase it lands on whole pixels
                painter.drawPixmap(QPointF(-phase[0] / ratio, -phase[1] / ratio), picture)
                painter.end()
            return True
        except RuntimeError:            # a widget on its way out
            return False


_even: "_Even | None" = None


def install(app: "QApplication | None" = None) -> "_Even | None":
    global _even
    app = app or QApplication.instance()
    if app is None or not enabled():
        return None
    if _even is None:
        _even = _Even(app)
        from uvr6.ui import event_hub

        event_hub.install(_even, (_PAINT, _STYLE), app)
        from uvr6.ui import theme

        theme.lift_during_restyle(_even)
        theme.notifier.changed.connect(clear_caches)
    return _even


__all__ = ["enabled", "fractional", "read_look", "device_frame", "paint_edges", "install", "Look", "look_of",
           "band_picture", "clear_caches"]
