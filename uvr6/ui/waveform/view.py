"""WaveformView and RangeWaveformView: a track as a picture you can point at.

WaveformView draws a peak envelope (``Peaks``) on the theme's sunken
surface: the part before the playhead in the accent, the rest dim, a thin
center line, the playhead as a bright line, and a faint line under the
mouse. The envelope is rasterized once per size, peaks and theme into two
images (played and unplayed) so a playhead moving thirty times a second
costs two clipped blits and a line. A click seeks, a drag scrubs: the view
emits ``scrubbed`` with every movement (the window moves every playhead at
once and throttles the audio seek) and ``seek_requested`` once on release
with the exact position. Left and Right step by five seconds, with Shift
by thirty, Home and End go to the ends.

RangeWaveformView adds In and Out handles with the chosen range shaded in
and the rest shaded out, drags the handles (never closer than a tenth of
a second), and keeps a click on the body as a plain seek so Set In and
Set Out can use the playhead. It is a processing range selector and
nothing more: no cuts, no fades, nothing written.

Everything is in seconds. Pixels map to seconds through the view's width
and the track's duration, which a view knows before its peaks arrive, so
a playhead can move over an empty frame while the analysis runs.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from uvr6.ui import theme
from uvr6.ui.i18n import tr
from uvr6.ui.waveform.peaks import Peaks

STEP_SECONDS = 5.0          # Left and Right
BIG_STEP_SECONDS = 30.0     # with Shift
MIN_RANGE_SECONDS = 0.1     # In and Out never closer than this
HANDLE_GRAB = 7             # pixels either side of a handle that grab it (at scale 1.0)


def format_clock(seconds: float, millis: bool = True) -> str:
    """00:42.300 (``millis``) or 0:42, for labels and ranges."""
    seconds = max(0.0, float(seconds))
    if millis:
        whole = int(seconds)
        ms = int(round((seconds - whole) * 1000))
        if ms == 1000:
            whole, ms = whole + 1, 0
        hours, rest = divmod(whole, 3600)
        minutes, secs = divmod(rest, 60)
        if hours:
            return f"{hours}:{minutes:02d}:{secs:02d}.{ms:03d}"
        return f"{minutes:02d}:{secs:02d}.{ms:03d}"
    total = int(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def format_range(start: float, end: float) -> str:
    """00:42.300 → 01:17.800"""
    return f"{format_clock(start)} → {format_clock(end)}"


class WaveformView(QWidget):
    """A peak envelope with a playhead. Click to seek, drag to scrub."""

    seek_requested = Signal(float)     # an exact position: a click, a drag's release, a key
    scrubbed = Signal(float)           # every movement of a drag (and the press that starts it)
    scrub_started = Signal()
    scrub_finished = Signal(float)

    BASE_HEIGHT = 56

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._peaks: Peaks | None = None
        self._duration = 0.0
        self._fixed = False         # the duration is a shared timeline's, not the peaks' own
        self._position = 0.0
        self._hover: float | None = None
        self._scrubbing = False
        self._layers: tuple = (None, None, None)    # key, played image, unplayed image
        self._name = ""
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        # not opaque: the rounded frame shows the window behind its corners
        theme.notifier.changed.connect(self.rescale)
        self.rescale()

    # ------------------------------------------------------------------ content
    def set_peaks(self, peaks: Peaks | None) -> None:
        self._peaks = peaks
        if peaks is not None and peaks.duration > 0 and not self._fixed:
            self._duration = float(peaks.duration)
        self._layers = (None, None, None)
        self.update()

    def peaks(self) -> Peaks | None:
        return self._peaks

    def set_duration(self, seconds: float, fixed: bool = False) -> None:
        """The length of the timeline, for a playhead before the peaks arrive. ``fixed`` keeps it
        when the peaks come: a view on a shared timeline (the stems of Finished Results) whose
        track may be shorter than the timeline draws its envelope over its own part only."""
        self._duration = max(0.0, float(seconds))
        self._fixed = bool(fixed) and self._duration > 0
        self._layers = (None, None, None)
        self.update()

    def duration(self) -> float:
        return self._duration

    def set_name(self, name: str) -> None:
        self._name = name or ""
        self.setAccessibleName(name or tr("Waveform"))

    def set_position(self, seconds: float) -> None:
        seconds = self._clamp(seconds)
        if seconds != self._position:
            old_x = int(round(self.x_of(self._position)))
            self._position = seconds
            new_x = int(round(self.x_of(seconds)))
            if old_x != new_x:
                # only the strip the playhead crossed: a tick that stays on the same pixel column
                # (nine in ten on a long track) repaints nothing
                low, high = min(old_x, new_x), max(old_x, new_x)
                self.update(low - 4, 0, high - low + 9, self.height())

    def position(self) -> float:
        return self._position

    def is_scrubbing(self) -> bool:
        return self._scrubbing

    def rescale(self) -> None:
        self.setMinimumHeight(theme.pixel(36))
        self.setFixedHeight(theme.pixel(self.BASE_HEIGHT))
        self._layers = (None, None, None)
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(theme.pixel(400), theme.pixel(self.BASE_HEIGHT))

    # ------------------------------------------------------------------ geometry
    def _clamp(self, seconds: float) -> float:
        return float(min(max(float(seconds), 0.0), self._duration))

    def inner_rect(self) -> QRect:
        """Where the timeline lives: inside the frame."""
        return self.rect().adjusted(1, 1, -1, -1)

    def x_of(self, seconds: float) -> float:
        inner = self.inner_rect()
        if self._duration <= 0 or inner.width() <= 1:
            return float(inner.left())
        return inner.left() + (self._clamp(seconds) / self._duration) * (inner.width() - 1)

    def seconds_at(self, x: float) -> float:
        inner = self.inner_rect()
        if self._duration <= 0 or inner.width() <= 1:
            return 0.0
        fraction = (float(x) - inner.left()) / float(inner.width() - 1)
        return self._clamp(fraction * self._duration)

    # ------------------------------------------------------------------ mouse and keys
    def _body_press(self, seconds: float) -> None:
        self._scrubbing = True
        self._position = seconds
        self.scrub_started.emit()
        self.scrubbed.emit(seconds)
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self.isEnabled() and self._duration > 0:
            self._body_press(self.seconds_at(event.position().x()))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._scrubbing:
            seconds = self.seconds_at(event.position().x())
            self._position = seconds
            self.scrubbed.emit(seconds)
            self.update()
            event.accept()
            return
        hover = self.seconds_at(event.position().x()) if self._duration > 0 else None
        if hover != self._hover:
            self._hover = hover
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._scrubbing:
            self._scrubbing = False
            seconds = self.seconds_at(event.position().x())
            self._position = seconds
            self.scrub_finished.emit(seconds)
            self.seek_requested.emit(seconds)
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        if self._hover is not None:
            self._hover = None
            self.update()
        super().leaveEvent(event)

    def keyPressEvent(self, event) -> None:
        if self._duration <= 0 or not self.isEnabled():
            super().keyPressEvent(event)
            return
        step = BIG_STEP_SECONDS if event.modifiers() & Qt.ShiftModifier else STEP_SECONDS
        key = event.key()
        if key == Qt.Key_Left:
            target = self._position - step
        elif key == Qt.Key_Right:
            target = self._position + step
        elif key == Qt.Key_Home:
            target = 0.0
        elif key == Qt.Key_End:
            target = self._duration
        else:
            super().keyPressEvent(event)
            return
        target = self._clamp(target)
        self._position = target
        self.seek_requested.emit(target)
        self.update()
        event.accept()

    # ------------------------------------------------------------------ painting
    def _colors(self) -> dict:
        t = theme.current()
        return {
            "bg": QColor(t.bg_sunken), "frame": QColor(t.border_soft), "center": QColor(t.border),
            "played": QColor(t.resolved("waveform_played")), "unplayed": QColor(t.resolved("waveform")),
            "playhead": QColor(t.resolved("playhead")), "hover": QColor(t.text_faint), "focus": QColor(t.accent),
        }

    def _envelope_images(self, colors: dict) -> tuple[QImage | None, QImage | None]:
        """The envelope in the played and the unplayed color, rasterized once per size, peaks and theme."""
        inner = self.inner_rect()
        peaks = self._peaks
        key = (inner.width(), inner.height(), self.devicePixelRatioF(), id(peaks), colors["played"].rgba(),
               colors["unplayed"].rgba(), self._duration if self._fixed else 0.0)
        if self._layers[0] == key:
            return self._layers[1], self._layers[2]
        if peaks is None or peaks.bins == 0 or inner.width() < 2 or inner.height() < 2:
            self._layers = (key, None, None)
            return None, None
        dpr = self.devicePixelRatioF()
        width = inner.width()
        # on a shared timeline a track shorter than the timeline covers only its own part of the
        # width, from the left, so every second sits at the same x on every row
        span = float(width)
        if self._fixed and self._duration > 0 and peaks.duration > 0:
            span = width * min(1.0, peaks.duration / self._duration)
        mins, maxs = peaks.envelope(max(1, int(span * dpr)))
        columns = mins.shape[0]
        mid = inner.height() / 2.0
        half = max(1.0, mid - 1.0)
        path = QPainterPath()
        step = span / float(columns)
        path.moveTo(0.0, mid)
        for i in range(columns):
            path.lineTo(i * step, mid - float(maxs[i]) * half)
        for i in range(columns - 1, -1, -1):
            path.lineTo(i * step, mid - float(mins[i]) * half)
        path.closeSubpath()
        images = []
        for color in (colors["played"], colors["unplayed"]):
            image = QImage(int(width * dpr), int(inner.height() * dpr), QImage.Format_ARGB32_Premultiplied)
            image.setDevicePixelRatio(dpr)
            image.fill(Qt.transparent)
            p = QPainter(image)
            p.setRenderHint(QPainter.Antialiasing, True)
            p.setPen(QPen(color, 1.0))
            p.setBrush(color)
            p.drawPath(path)
            p.end()
            images.append(image)
        self._layers = (key, images[0], images[1])
        return images[0], images[1]

    def _corner(self) -> float:
        """The radius of the buttons and fields (no sharp corners)."""
        from uvr6.ui import theme

        return float(theme.current().radius)

    def paint_frame(self, p: QPainter, colors: dict) -> None:
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(colors["frame"], 1.0))
        p.setBrush(colors["bg"])
        r = self._corner()
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), r, r)
        p.restore()

    def paint_envelope(self, p: QPainter, colors: dict, playhead_x: float | None) -> None:
        inner = self.inner_rect()
        played, unplayed = self._envelope_images(colors)
        mid = inner.top() + inner.height() / 2.0
        p.setPen(QPen(colors["center"], 1.0))
        p.drawLine(QPointF(inner.left(), mid), QPointF(inner.right(), mid))
        if unplayed is None:
            return
        p.drawImage(QPointF(inner.left(), inner.top()), unplayed)
        if played is not None and playhead_x is not None and playhead_x > inner.left():
            p.save()
            p.setClipRect(QRectF(inner.left(), inner.top(), playhead_x - inner.left(), inner.height()))
            p.drawImage(QPointF(inner.left(), inner.top()), played)
            p.restore()

    def paint_markers(self, p: QPainter, colors: dict) -> None:
        inner = self.inner_rect()
        if self._hover is not None and not self._scrubbing:
            x = round(self.x_of(self._hover)) + 0.5
            p.setPen(QPen(colors["hover"], 1.0))
            p.drawLine(QPointF(x, inner.top()), QPointF(x, inner.bottom() + 1))
        if self._duration > 0:
            x = round(self.x_of(self._position)) + 0.5
            p.setPen(QPen(colors["playhead"], 1.0))
            p.drawLine(QPointF(x, inner.top()), QPointF(x, inner.bottom() + 1))
        if self.hasFocus():
            p.save()
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(QPen(colors["focus"], 1.0))
            p.setBrush(Qt.NoBrush)
            r = self._corner()
            p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), r, r)
            p.restore()

    def paintEvent(self, event) -> None:
        colors = self._colors()
        if not self.isEnabled():
            for name in ("played", "unplayed", "playhead", "center"):
                colors[name].setAlpha(90)
        p = QPainter(self)
        self.paint_frame(p, colors)
        playhead_x = self.x_of(self._position) if self._duration > 0 else None
        self.paint_envelope(p, colors, playhead_x)
        self.paint_markers(p, colors)
        p.end()

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.EnabledChange:
            self.update()
        super().changeEvent(event)


class RangeWaveformView(WaveformView):
    """A WaveformView with In and Out handles: the processing range of one track."""

    range_changed = Signal(float, float)        # while a handle is dragged, and when it is set
    range_drag_finished = Signal(float, float)  # the handle was released

    BASE_HEIGHT = 72

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._range: tuple[float, float] | None = None
        self._dragging: str | None = None    # "in" or "out"

    # ------------------------------------------------------------------ the range
    def range(self) -> tuple[float, float] | None:
        return self._range

    def has_range(self) -> bool:
        return self._range is not None

    def set_range(self, start: float | None, end: float | None = None, emit: bool = True) -> None:
        """Set the range (None clears it: the full track). Clamped to the track and at least
        MIN_RANGE_SECONDS long; a range that covers the whole track is the full track. A range
        set before the track's length is known waits for it."""
        if start is not None and end is not None and self._duration <= 0:
            self._range = (float(start), float(end))   # clamped once the duration arrives
            self.update()
            return
        if start is None or end is None:
            changed = self._range is not None
            self._range = None
        else:
            start = self._clamp(start)
            end = self._clamp(end)
            if end - start < MIN_RANGE_SECONDS:
                if end >= self._duration:
                    start = max(0.0, self._duration - MIN_RANGE_SECONDS)
                else:
                    end = min(self._duration, start + MIN_RANGE_SECONDS)
            new = (start, end)
            if start <= 0.0 and end >= self._duration:
                new = None
            changed = new != self._range
            self._range = new
        self.update()
        if changed and emit:
            if self._range is None:
                self.range_changed.emit(0.0, self._duration)
            else:
                self.range_changed.emit(*self._range)

    def set_in(self, seconds: float | None = None) -> None:
        """The In point at ``seconds`` (the playhead when None), keeping the Out point."""
        seconds = self._position if seconds is None else seconds
        end = self._range[1] if self._range else self._duration
        self.set_range(seconds, max(end, seconds + MIN_RANGE_SECONDS))

    def set_out(self, seconds: float | None = None) -> None:
        seconds = self._position if seconds is None else seconds
        start = self._range[0] if self._range else 0.0
        self.set_range(min(start, seconds - MIN_RANGE_SECONDS), seconds)

    def effective_range(self) -> tuple[float, float]:
        return self._range if self._range is not None else (0.0, self._duration)

    def set_duration(self, seconds: float, fixed: bool = False) -> None:
        super().set_duration(seconds, fixed)
        if self._range is not None:
            self.set_range(*self._range, emit=False)

    def set_peaks(self, peaks: Peaks | None) -> None:
        super().set_peaks(peaks)
        if self._range is not None:
            self.set_range(*self._range, emit=False)

    # ------------------------------------------------------------------ handles
    def _grab(self) -> int:
        return theme.pixel(HANDLE_GRAB)

    def handle_at(self, x: float) -> str | None:
        """Which handle is under ``x`` ("in", "out" or None); the nearer one when both are close."""
        if self._range is None:
            return None
        start_x, end_x = self.x_of(self._range[0]), self.x_of(self._range[1])
        grab = self._grab()
        near_in, near_out = abs(x - start_x) <= grab, abs(x - end_x) <= grab
        if near_in and near_out:
            return "in" if abs(x - start_x) <= abs(x - end_x) else "out"
        if near_in:
            return "in"
        if near_out:
            return "out"
        return None

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self.isEnabled() and self._duration > 0:
            handle = self.handle_at(event.position().x())
            if handle is not None:
                self._dragging = handle
                self.setCursor(Qt.SizeHorCursor)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging is not None:
            seconds = self.seconds_at(event.position().x())
            start, end = self.effective_range()
            if self._dragging == "in":
                self.set_range(min(seconds, end - MIN_RANGE_SECONDS), end)
            else:
                self.set_range(start, max(seconds, start + MIN_RANGE_SECONDS))
            event.accept()
            return
        if not self.is_scrubbing():
            over = self.handle_at(event.position().x())
            self.setCursor(Qt.SizeHorCursor if over else Qt.PointingHandCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._dragging is not None:
            self._dragging = None
            self.setCursor(Qt.PointingHandCursor)
            start, end = self.effective_range()
            self.range_drag_finished.emit(start, end)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    # ------------------------------------------------------------------ painting
    def paintEvent(self, event) -> None:
        colors = self._colors()
        t = theme.current()
        if not self.isEnabled():
            for name in ("played", "unplayed", "playhead", "center"):
                colors[name].setAlpha(90)
        p = QPainter(self)
        self.paint_frame(p, colors)
        inner = self.inner_rect()
        if self._range is not None:
            # the chosen part reads in the accent, the rest stays dim: the envelope is drawn as "played"
            # inside the range and shaded outside it
            start_x, end_x = self.x_of(self._range[0]), self.x_of(self._range[1])
            self.paint_envelope(p, colors, None)
            p.save()
            p.setClipRect(QRectF(start_x, inner.top(), max(0.0, end_x - start_x), inner.height()))
            played, _unplayed = self._envelope_images(colors)
            if played is not None:
                p.drawImage(QPointF(inner.left(), inner.top()), played)
            p.restore()
            shade = QColor(t.bg)
            shade.setAlpha(120)
            p.fillRect(QRectF(inner.left(), inner.top(), max(0.0, start_x - inner.left()), inner.height()), shade)
            p.fillRect(QRectF(end_x, inner.top(), max(0.0, inner.right() + 1 - end_x), inner.height()), shade)
            handle = QColor(t.accent_bright)
            p.setPen(QPen(handle, 2.0))
            for x in (start_x, end_x):
                xx = round(x) + 0.5 if x < inner.right() else inner.right() - 0.5
                p.drawLine(QPointF(xx, inner.top()), QPointF(xx, inner.bottom() + 1))
            p.setPen(Qt.NoPen)
            p.setBrush(handle)
            grip_w, grip_h = theme.pixel(6), theme.pixel(14)
            p.drawRoundedRect(QRectF(start_x - grip_w, inner.top() + 2, grip_w, grip_h), 2, 2)
            p.drawRoundedRect(QRectF(end_x, inner.top() + 2, grip_w, grip_h), 2, 2)
        else:
            self.paint_envelope(p, colors, None)
        self.paint_markers(p, colors)
        p.end()


__all__ = ["WaveformView", "RangeWaveformView", "format_clock", "format_range", "STEP_SECONDS", "BIG_STEP_SECONDS",
           "MIN_RANGE_SECONDS"]
