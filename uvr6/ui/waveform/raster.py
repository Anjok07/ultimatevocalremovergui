"""The waveform envelope drawn straight into pixels.

Qt can draw the envelope as one outline, filled and stroked with a 1 pixel antialiased pen. That outline
has two points per screen column and jumps up and down at every one, and the pen's stroke of it costs 30
to 70 ms a picture at 125 percent and up to 276 ms at 150 percent on a fast PC: every resize and every
theme change of a window full of waveforms paid it, and a zoomed waveform draws a new picture for every
step of a zoom, every wheel notch and every move of the strip. Here the same shape is built per pixel
column with numpy in a few milliseconds: the area between the top and bottom lines, widened by half the
pen on every side, with soft edges where a line crosses a pixel. Every waveform view draws its envelope
here (WaveformView._raster).

A see-through color (a dimmed or disabled waveform) looks the way Qt drew it too: Qt fills the shape
and strokes its edge on top, so where the pen lies over the fill the color is laid twice and the edge
reads a little stronger than the inside."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage

SUBSAMPLES = 2      # points looked at across each pixel column, for its soft side edges


def _line_at(xs: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    return np.interp(xs, vx, vy)


def _window_extreme(points: np.ndarray, reach: float, vx: np.ndarray, vy: np.ndarray, step: float, lowest: bool) -> np.ndarray:
    """The lowest (or highest) value of the line through (vx, vy) within ``reach`` of every x in ``points``:
    the ends of each window and the corners inside it (corners are ``step`` apart, so at most a few)."""
    pick = np.minimum if lowest else np.maximum
    best = pick(_line_at(points - reach, vx, vy), _line_at(points + reach, vx, vy))
    count = vx.shape[0]
    first = np.ceil((points - reach) / step - 1e-9).astype(np.int64)
    for k in range(int(np.ceil(2.0 * reach / step)) + 1):
        index = first + k
        inside = (index >= 0) & (index < count)
        index = np.clip(index, 0, count - 1)
        inside &= vx[index] <= points + reach + 1e-9
        best = np.where(inside, pick(best, vy[index]), best)
    return best


def _rows_between(lo: np.ndarray, hi: np.ndarray, empty: np.ndarray, rows: np.ndarray, hd: int) -> np.ndarray:
    """How much of every pixel row [r, r + 1] lies between ``lo`` and ``hi`` (one pair per column), nothing in
    the columns marked ``empty``."""
    lo = np.where(empty, hd + 1.0, lo).astype(np.float32)[None, :]
    hi = np.where(empty, -1.0, hi).astype(np.float32)[None, :]
    part = np.minimum(hi, rows + 1.0)
    part -= np.maximum(lo, rows)
    np.clip(part, 0.0, 1.0, out=part)
    return part


def coverage(mins: np.ndarray, maxs: np.ndarray, span: float, width: float, height: float, dpr: float,
             pen: float = 1.0, overlap: bool = False):
    """How much of every pixel the envelope covers, 0 to 1, as rows by columns of the picture
    ``width`` by ``height`` (in points) at ``dpr``. ``mins`` and ``maxs`` run from -1 to 1 across
    ``span`` points from the left, the way WaveformView lays them out (on a shared timeline a shorter
    track covers only its own part of the width).

    With ``overlap`` it returns a pair: that, and how much of every pixel lies inside the shape and
    under the pen along its edge at once (where Qt's stroke lands on its own fill)."""
    wd, hd = max(1, int(width * dpr)), max(1, int(height * dpr))
    columns = int(mins.shape[0])
    mid = height / 2.0
    half = max(1.0, mid - 1.0)
    step = span * dpr / float(max(1, columns))
    vx = np.arange(columns, dtype=np.float64) * step
    top = (mid - np.asarray(maxs, dtype=np.float64) * half) * dpr
    bottom = (mid - np.asarray(mins, dtype=np.float64) * half) * dpr
    reach = pen * dpr / 2.0
    last = vx[-1] if columns else 0.0
    rows = np.arange(hd, dtype=np.float32)[:, None]
    total = np.zeros((hd, wd), dtype=np.float32)
    both = np.zeros((hd, wd), dtype=np.float32) if overlap else None
    for sub in range(SUBSAMPLES):
        xs = np.arange(wd, dtype=np.float64) + (sub + 0.5) / SUBSAMPLES
        # the shape and the pen around it: nothing past the outline's right end (the last corner) but the pen
        lo = _window_extreme(xs, reach, vx, top, step, True) - reach
        hi = _window_extreme(xs, reach, vx, bottom, step, False) + reach
        total += _rows_between(lo, hi, xs > last + reach, rows, hd)
        if both is not None:
            # the fill alone, between the lines themselves ...
            both += _rows_between(_line_at(xs, vx, top), _line_at(xs, vx, bottom), xs > last, rows, hd)
            # ... less its deep inside, farther than the pen's reach from every edge (the ends are edges too)
            deep_lo = _window_extreme(xs, reach, vx, top, step, False) + reach
            deep_hi = _window_extreme(xs, reach, vx, bottom, step, True) - reach
            both -= _rows_between(deep_lo, deep_hi, (xs < reach) | (xs > last - reach), rows, hd)
    total *= 1.0 / SUBSAMPLES
    if both is None:
        return total
    both *= 1.0 / SUBSAMPLES
    np.clip(both, 0.0, 1.0, out=both)
    return total, both


def _levels(level: np.ndarray) -> np.ndarray:
    """0 to 1 as the 256 steps of a pixel's alpha."""
    np.clip(level, 0.0, 1.0, out=level)
    level *= np.float32(255.0)
    level += np.float32(0.5)
    return level.astype(np.uint8)


def _table(color: QColor) -> np.ndarray:
    """The premultiplied pixel of ``color``'s red, green and blue at every alpha from 0 to 255."""
    alpha = np.arange(256, dtype=np.uint32)

    def channel(value: int) -> np.ndarray:
        return (alpha * np.uint32(value) + np.uint32(127)) // np.uint32(255)

    return (alpha << np.uint32(24)) | (channel(color.red()) << np.uint32(16)) \
        | (channel(color.green()) << np.uint32(8)) | channel(color.blue())


def _picture(steps: np.ndarray, color: QColor, dpr: float) -> QImage:
    hd, wd = steps.shape
    pixels = _table(color)[steps]
    image = QImage(pixels.view(np.uint8).data, wd, hd, wd * 4, QImage.Format_ARGB32_Premultiplied).copy()
    image.setDevicePixelRatio(dpr)
    return image


def tinted(cover: np.ndarray, color: QColor, dpr: float) -> QImage:
    """``cover`` painted in ``color`` as a premultiplied picture."""
    return _picture(_levels(cover * np.float32(color.alphaF())), color, dpr)


def envelope_images(mins, maxs, span: float, width: float, height: float, dpr: float, colors) -> list[QImage]:
    """The envelope once in each of ``colors``, the look of Qt's antialiased outline filled and stroked
    with a 1 pixel pen."""
    colors = [QColor(color) for color in colors]
    if int(width * dpr) < 1 or int(height * dpr) < 1 or len(mins) == 0:
        blank = QImage(max(1, int(width * dpr)), max(1, int(height * dpr)), QImage.Format_ARGB32_Premultiplied)
        blank.fill(Qt.transparent)
        blank.setDevicePixelRatio(dpr)
        return [QImage(blank) for _ in colors]
    see_through = any(color.alpha() < 255 for color in colors)
    both = None
    if see_through:
        cover, both = coverage(mins, maxs, span, width, height, dpr, overlap=True)
    else:
        cover = coverage(mins, maxs, span, width, height, dpr)
    steps: dict[int, np.ndarray] = {}      # by alpha: the played and the unplayed color share theirs
    images = []
    for color in colors:
        alpha = color.alpha()
        if alpha not in steps:
            a = np.float32(color.alphaF())
            level = cover * a
            if both is not None and alpha < 255:
                # laid twice where the pen lies on the fill: a + a (1 - a) there
                level += both * (a * (np.float32(1.0) - a))
            steps[alpha] = _levels(level)
        images.append(_picture(steps[alpha], color, dpr))
    return images


__all__ = ["coverage", "tinted", "envelope_images"]
