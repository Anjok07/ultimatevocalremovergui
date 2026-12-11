"""Whole device pixels for everything UVR paints itself, at any display scale.

Windows offers 125 %, 150 % and 175 % display scaling. One logical pixel is then 1.25, 1.5 or 1.75
device pixels, and a widget rarely starts on a whole device pixel inside its window. Anything
painted on logical pixel numbers alone lands part way into a device pixel: a one pixel line is
smeared over two, an inset comes out a device pixel wider on one side than on the other, and a
fill stops short of the last device row so the colour under it shows as a thin line.
The painting has to account for these cases and adjust.

Everything here asks the painter itself where the device pixels are (``QPainter.deviceTransform``:
the display scale and the widget's place in its window together), so it is right on the screen,
in ``QWidget.grab`` and when a widget is rendered into a picture of another scale. At a whole scale
with a widget on whole pixels every function returns what it was given.

    grid = pixel_snap.grid_of(painter)        # None under a rotation or a shear: nothing is snapped
    pixel_snap.snap_rect(painter, rect)       # every edge on the nearest whole device pixel
    pixel_snap.inset_rect(painter, rect, 2)   # the same whole count of device pixels in on each side
    pixel_snap.line_width(painter, 1)         # a logical width that is a whole count of device pixels
    pixel_snap.hline(painter, x0, x1, y, colour)   # a crisp line, the same weight wherever it sits
    pixel_snap.vline(painter, x, y0, y1, colour)
    pixel_snap.frame(painter, rect, colour)   # four such lines, one weight on all four sides
    pixel_snap.stroke_rect(painter, rect)     # (rect, pen width) for an outline drawn with a pen
    pixel_snap.cover(painter, rect, brush)    # a fill that reaches every device pixel the rect touches
"""
from __future__ import annotations

import math

from PySide6.QtCore import QRect, QRectF
from PySide6.QtGui import QBrush, QColor, QPainter

EPSILON = 1e-6


class Grid:
    """Where the device pixels are for one painter: ``sx`` and ``sy`` device pixels per logical
    pixel, and ``dx``, ``dy`` the device position of the painter's origin (a fraction when the
    widget starts part way into a device pixel)."""

    __slots__ = ("sx", "sy", "dx", "dy")

    def __init__(self, sx: float, sy: float, dx: float, dy: float):
        self.sx, self.sy, self.dx, self.dy = float(sx), float(sy), float(dx), float(dy)

    # logical to device and back
    def to_dx(self, x: float) -> float:
        return self.dx + x * self.sx

    def to_dy(self, y: float) -> float:
        return self.dy + y * self.sy

    def from_dx(self, column: float) -> float:
        return (column - self.dx) / self.sx

    def from_dy(self, row: float) -> float:
        return (row - self.dy) / self.sy

    def whole(self) -> bool:
        """A whole scale with the origin on a whole device pixel: logical numbers are already crisp."""
        return all(abs(v - round(v)) < EPSILON for v in (self.sx, self.sy, self.dx, self.dy))

    def columns(self, logical: float = 1.0) -> int:
        """``logical`` pixels as a whole count of device columns, never less than one."""
        return device_pixels(logical, self.sx)

    def rows(self, logical: float = 1.0) -> int:
        return device_pixels(logical, self.sy)


def device_pixels(logical: float, scale: float) -> int:
    """A logical length as a whole count of device pixels at ``scale``: the nearest count (a half
    goes up), never less than one. 1 pixel is 1 device pixel at 125 %, 2 at 150 %, 175 % and 200 %."""
    return max(1, int(math.floor(logical * scale + 0.5 + EPSILON)))


def _nearest(value: float) -> int:
    """The nearest whole number, a half going up (Python's round sends 2.5 to 2)."""
    return int(math.floor(value + 0.5 + EPSILON))


def grid_of(painter: QPainter) -> Grid | None:
    """The device grid ``painter`` draws on, or None when it is rotated or sheared (or not active):
    then nothing can be snapped and every function here leaves its input alone."""
    try:
        if painter is None or not painter.isActive():
            return None
        transform = painter.deviceTransform()
        # a plain scale and shift only (the numbers themselves are asked: Qt's transformation type
        # is an enum that Python cannot order, and nothing called from a paintEvent may raise)
        if any(abs(v) > 1e-9 for v in (transform.m12(), transform.m21(), transform.m13(), transform.m23())):
            return None
        if abs(transform.m33() - 1.0) > 1e-9:
            return None
        sx, sy = transform.m11(), transform.m22()
        if sx <= 0 or sy <= 0:
            return None
        return Grid(sx, sy, transform.dx(), transform.dy())
    except Exception:  # noqa: BLE001  painting goes on unsnapped rather than fail
        return None


def grid_for(scale: float, origin_x: float = 0.0, origin_y: float = 0.0) -> Grid:
    """The grid of a widget at logical (origin_x, origin_y) in a window shown at ``scale``, for
    geometry worked out before a painter exists."""
    scale = float(scale) or 1.0
    return Grid(scale, scale, origin_x * scale, origin_y * scale)


def _as_rectf(rect) -> QRectF:
    return QRectF(rect) if isinstance(rect, QRect) else QRectF(rect)


def snap_x(grid: Grid | None, x: float) -> float:
    """``x`` moved to the nearest whole device column."""
    return x if grid is None else grid.from_dx(_nearest(grid.to_dx(x)))


def snap_y(grid: Grid | None, y: float) -> float:
    return y if grid is None else grid.from_dy(_nearest(grid.to_dy(y)))


def snap_rect_on(grid: Grid | None, rect) -> QRectF:
    """``rect`` with each edge on the nearest whole device pixel. A rect that had a width or a height
    keeps at least one device pixel of it."""
    rect = _as_rectf(rect)
    if grid is None:
        return rect
    x0, x1 = _nearest(grid.to_dx(rect.left())), _nearest(grid.to_dx(rect.left() + rect.width()))
    y0, y1 = _nearest(grid.to_dy(rect.top())), _nearest(grid.to_dy(rect.top() + rect.height()))
    if rect.width() > 0 and x1 <= x0:
        x1 = x0 + 1
    if rect.height() > 0 and y1 <= y0:
        y1 = y0 + 1
    return QRectF(grid.from_dx(x0), grid.from_dy(y0), (x1 - x0) / grid.sx, (y1 - y0) / grid.sy)


def snap_rect(painter: QPainter, rect) -> QRectF:
    return snap_rect_on(grid_of(painter), rect)


def cover_rect_on(grid: Grid | None, rect) -> QRectF:
    """``rect`` grown to every device pixel it touches (its left and top down, its right and bottom
    up): what a fill has to cover so that no part covered row or column shows what is under it."""
    rect = _as_rectf(rect)
    if grid is None:
        return rect
    x0 = math.floor(grid.to_dx(rect.left()) + EPSILON)
    x1 = math.ceil(grid.to_dx(rect.left() + rect.width()) - EPSILON)
    y0 = math.floor(grid.to_dy(rect.top()) + EPSILON)
    y1 = math.ceil(grid.to_dy(rect.top() + rect.height()) - EPSILON)
    return QRectF(grid.from_dx(x0), grid.from_dy(y0), (x1 - x0) / grid.sx, (y1 - y0) / grid.sy)


def inset_rect_on(grid: Grid | None, rect, inset: float) -> QRectF:
    """``rect`` snapped, then moved in by ``inset`` logical pixels as one whole count of device
    pixels, the same on all four sides."""
    outer = snap_rect_on(grid, rect)
    if grid is None:
        return outer.adjusted(inset, inset, -inset, -inset)
    ix, iy = grid.columns(inset) / grid.sx, grid.rows(inset) / grid.sy
    return outer.adjusted(ix, iy, -ix, -iy)


def inset_rect(painter: QPainter, rect, inset: float) -> QRectF:
    return inset_rect_on(grid_of(painter), rect, inset)


def line_width(painter: QPainter, logical: float = 1.0) -> float:
    """A logical width that is a whole count of device pixels on ``painter`` (1 stays 1 device
    pixel at 125 %, becomes 2 at 150 % and above)."""
    grid = grid_of(painter)
    return logical if grid is None else grid.columns(logical) / grid.sx


def _fill(painter: QPainter, rect: QRectF, brush) -> None:
    if rect.width() <= 0 or rect.height() <= 0:
        return
    painter.save()
    painter.setRenderHint(QPainter.Antialiasing, False)
    painter.fillRect(rect, brush if isinstance(brush, QBrush) else QColor(brush))
    painter.restore()


def hline(painter: QPainter, x0: float, x1: float, y: float, color, width: float = 1.0) -> QRectF:
    """A horizontal line from x0 to x1 whose top is at ``y``: whole device rows, the same count
    wherever the widget sits, its ends on whole device columns. Returns the rect it filled."""
    grid = grid_of(painter)
    if grid is None:
        rect = QRectF(x0, y, x1 - x0, width)
    else:
        top = _nearest(grid.to_dy(y))
        left, right = _nearest(grid.to_dx(x0)), _nearest(grid.to_dx(x1))
        rect = QRectF(grid.from_dx(left), grid.from_dy(top), (right - left) / grid.sx, grid.rows(width) / grid.sy)
    _fill(painter, rect, color)
    return rect


def vline(painter: QPainter, x: float, y0: float, y1: float, color, width: float = 1.0, centered: bool = False) -> QRectF:
    """A vertical line from y0 to y1 whose left is at ``x`` (``centered``: whose middle is at x):
    whole device columns, the same count wherever the widget sits. Returns the rect it filled."""
    grid = grid_of(painter)
    if grid is None:
        rect = QRectF(x - (width / 2.0 if centered else 0.0), y0, width, y1 - y0)
    else:
        count = grid.columns(width)
        left = _nearest(grid.to_dx(x) - (count / 2.0 if centered else 0.0))
        top, bottom = _nearest(grid.to_dy(y0)), _nearest(grid.to_dy(y1))
        rect = QRectF(grid.from_dx(left), grid.from_dy(top), count / grid.sx, (bottom - top) / grid.sy)
    _fill(painter, rect, color)
    return rect


def frame(painter: QPainter, rect, color, width: float = 1.0) -> QRectF:
    """A square cornered frame just inside ``rect``: four lines of one weight on all four sides, on
    whole device pixels. Returns the snapped outer rect."""
    grid = grid_of(painter)
    outer = snap_rect_on(grid, rect)
    if grid is None:
        wx = wy = width
    else:
        wx, wy = grid.columns(width) / grid.sx, grid.rows(width) / grid.sy
    if outer.width() <= 2 * wx or outer.height() <= 2 * wy:
        _fill(painter, outer, color)
        return outer
    _fill(painter, QRectF(outer.left(), outer.top(), outer.width(), wy), color)
    _fill(painter, QRectF(outer.left(), outer.bottom() - wy, outer.width(), wy), color)
    _fill(painter, QRectF(outer.left(), outer.top() + wy, wx, outer.height() - 2 * wy), color)
    _fill(painter, QRectF(outer.right() - wx, outer.top() + wy, wx, outer.height() - 2 * wy), color)
    return outer


def stroke_rect(painter: QPainter, rect, width: float = 1.0) -> tuple[QRectF, float]:
    """For an outline drawn with a pen (a rounded focus frame): the rect to stroke and the pen
    width, so the stroke lies just inside ``rect`` on whole device pixels with one weight on all
    four sides. At a whole scale this is ``rect.adjusted(0.5, 0.5, -0.5, -0.5)`` and ``width``."""
    grid = grid_of(painter)
    outer = snap_rect_on(grid, rect)
    pen = width if grid is None else grid.columns(width) / grid.sx
    half = pen / 2.0
    return outer.adjusted(half, half, -half, -half), pen


def cover(painter: QPainter, rect, brush) -> QRectF:
    """Fill ``rect`` so that every device pixel it touches takes the whole colour (not antialiased,
    grown to whole device pixels, the painter's clip cuts what is past the widget). For a
    background or a fade that must leave nothing of what is under it in a part covered last row."""
    rect = cover_rect_on(grid_of(painter), rect)
    _fill(painter, rect, brush)
    return rect


__all__ = ["Grid", "grid_of", "grid_for", "device_pixels", "snap_x", "snap_y", "snap_rect", "snap_rect_on",
           "cover_rect_on", "inset_rect", "inset_rect_on", "line_width", "hline", "vline", "frame", "stroke_rect",
           "cover", "EPSILON"]
