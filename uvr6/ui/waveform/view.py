"""WaveformView and RangeWaveformView: a track as a picture you can point at.

WaveformView draws a peak envelope (``Peaks``) on the theme's sunken
surface: the part before the playhead in the accent, the rest dim, a thin
center line, the playhead as a bright line, and a faint line under the
mouse. The envelope is rasterized once per size, peaks and theme into two
images (played and unplayed) so a playhead moving thirty times a second
costs two clipped blits and a line. The images are built with numpy
(raster.py), which keeps a resize or a theme change cheap at any display
scale. A click seeks, a drag scrubs: the view
emits ``scrubbed`` with every movement (the window moves every playhead at
once and throttles the audio seek) and ``seek_requested`` once on release
with the exact position. Left and Right step by five seconds, with Shift
by thirty, Home and End go to the ends.

RangeWaveformView adds In and Out handles with the chosen range shaded in
and the rest shaded out, drags the handles (never closer than a tenth of
a second), and keeps a click on the body as a plain seek so Set In and
Set Out can use the playhead. It is a processing range selector and
nothing more: no cuts, no fades, nothing written. It also zooms, so a
long input can be set finely: a part of the track across the whole width, Ctrl and the wheel around the pointer, the wheel
to scroll, a thin scroll strip along the bottom while zoomed, and finer
peaks of the part on screen read off the GUI thread by its editor.

Everything is in seconds. Pixels map to seconds through the view's width
and the track's duration, which a view knows before its peaks arrive, so
a playhead can move over an empty frame while the analysis runs.
"""
from __future__ import annotations

import time

from PySide6.QtCore import (QAbstractAnimation, QEasingCurve, QEvent, QPointF, QRect, QRectF, QSize, Qt, QTimer,
                            QVariantAnimation, Signal)
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from uvr6.ui import theme
from uvr6.ui.i18n import tr
from uvr6.ui.waveform import raster
from uvr6.ui.waveform.peaks import Peaks

STEP_SECONDS = 5.0          # Left and Right
BIG_STEP_SECONDS = 30.0     # with Shift
MIN_RANGE_SECONDS = 0.1     # In and Out never closer than this
HANDLE_GRAB = 7             # pixels either side of a handle that grab it (at scale 1.0)

# zoom (the range view): Ctrl and the wheel, Zoom In and Zoom Out, the scroll strip
MIN_VIEW_SECONDS = 0.2      # a range waveform zooms in until this much of the track fills it
ZOOM_STEP = 2.0             # Zoom In and Zoom Out, + and - on the waveform
WHEEL_ZOOM = 1.5            # Ctrl and one notch of the mouse wheel
WHEEL_SCROLL = 0.15         # one notch of the wheel moves a zoomed waveform by this share of what is on screen
ZOOM_MS = 140               # a zoom or a page turn glides this long (at once with Reduce Motion)
SLOW_FRAME_MS = 40          # a glide frame that took longer than this ends the glide at once
DETAIL_WAIT_MS = 120        # finer peaks are asked for once the part on screen has rested this long
DETAIL_MARGIN = 0.5         # ... with this share of it on either side, so a small scroll keeps them
DETAIL_SLACK = 1.5          # finer peaks whose bins are up to this many columns wide are fine enough
REVEAL_MARGIN = 0.05        # a time this close to an edge counts as off screen when it is revealed
PAGE_EDGE = 0.02            # playing, the page turns when the playhead is this close to the right edge ...
PAGE_LEAD = 0.05            # ... and the new page starts this share of a page before the playhead
EDGE_TICK_MS = 16           # a drag past an edge scrolls a frame at a time
EDGE_ZONE_PX = 8            # it starts this close to the edge, so a window against the screen's edge scrolls too
EDGE_FULL_PX = 80           # ... at full pace this far past the edge (at scale 1.0)
EDGE_LEAST = 0.004          # the share of the part on screen one frame scrolls, just past the edge
EDGE_MOST = 0.03            # ... and at full pace
STRIP_HEIGHT = 5            # the scroll strip of a zoomed waveform (at scale 1.0)
STRIP_PAD = 4               # its room to the frame
STRIP_REACH = 4             # how far above it a press still takes it
STRIP_LEAST_THUMB = 14      # its thumb is never shorter
STRIP_FADE_LEVEL = 0.5      # it fades in while the zoom goes from 1x to 1.5x (out on the way back)
STRIP_BAND_ALPHA = 200
STRIP_TRACK_ALPHA = 70
STRIP_RANGE_ALPHA = 200
STRIP_THUMB_ALPHA = 140
STRIP_THUMB_ACTIVE = 210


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

    def _drag_seconds(self, x: float) -> float:
        """The time a drag at ``x`` points at (a zoomed range view keeps it on screen)."""
        return self.seconds_at(x)

    def _scrub_to(self, seconds: float) -> None:
        self._position = seconds
        self.scrubbed.emit(seconds)
        self.update()

    def _dragged(self, x: float) -> None:
        """A drag moved to ``x`` (a zoomed range view scrolls when it goes past an edge)."""

    def _drag_ended(self) -> None:
        """The mouse let go of a drag."""

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self.isEnabled() and self._duration > 0:
            self._body_press(self.seconds_at(event.position().x()))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._scrubbing:
            self._scrub_to(self._drag_seconds(event.position().x()))
            self._dragged(event.position().x())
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
            self._drag_ended()
            seconds = self._drag_seconds(event.position().x())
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
        images = self._raster(mins, maxs, span, colors)
        self._layers = (key, images[0], images[1])
        return images[0], images[1]

    def _raster(self, mins, maxs, span: float, colors: dict) -> tuple[QImage, QImage]:
        """The envelope ``mins`` and ``maxs`` drawn across ``span`` pixels of the inside, once in the played
        and once in the unplayed color. Straight into pixels (raster.py): the look of Qt's antialiased
        outline, filled and stroked, which cost 30 to 70 ms a picture at 125 percent and up to 276 ms at
        150 percent, paid by every waveform of a window on every resize and theme change."""
        inner = self.inner_rect()
        played, unplayed = raster.envelope_images(mins, maxs, span, float(inner.width()), float(inner.height()),
                                                  self.devicePixelRatioF(), (colors["played"], colors["unplayed"]))
        return played, unplayed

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
        self.paint_lines(p, colors)
        self.paint_focus(p, colors)

    def paint_lines(self, p: QPainter, colors: dict) -> None:
        """The line under the mouse and the playhead."""
        inner = self.inner_rect()
        if self._hover is not None and not self._scrubbing:
            x = round(self.x_of(self._hover)) + 0.5
            p.setPen(QPen(colors["hover"], 1.0))
            p.drawLine(QPointF(x, inner.top()), QPointF(x, inner.bottom() + 1))
        if self._duration > 0:
            x = round(self.x_of(self._position)) + 0.5
            p.setPen(QPen(colors["playhead"], 1.0))
            p.drawLine(QPointF(x, inner.top()), QPointF(x, inner.bottom() + 1))

    def paint_focus(self, p: QPainter, colors: dict) -> None:
        """The keyboard focus edge."""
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
    """A WaveformView with In and Out handles: the processing range of one track.

    It zooms. ``set_view`` shows a part of the track across the whole width (None: the whole track) and
    ``zoom_by`` keeps one time where it is on screen while the part grows or shrinks: Zoom In and Zoom
    Out keep the range (``zoom_anchor``), Ctrl and the mouse wheel (or a pinch on a trackpad) keep the
    time under the pointer. The wheel and a sideways swipe scroll a zoomed waveform, and a thin strip
    along its bottom shows where the part on screen sits in the whole track (drag it, or click it to go
    there). A change of the part glides for ZOOM_MS (at once with Reduce Motion), and a glide whose
    frames come late goes straight to its end, so zooming never stutters. A handle or the playhead
    dragged past the edge of a zoomed waveform scrolls it. Finer peaks of the part on screen come in
    through ``set_detail`` (``detail_wanted`` says which part, the editor reads it off the GUI thread)."""

    range_changed = Signal(float, float)        # while a handle is dragged, and when it is set
    range_drag_finished = Signal(float, float)  # the handle was released
    view_changed = Signal(float, float)         # the part of the track on screen, at every step of a glide
    zoom_changed = Signal(bool)                 # zoomed in (True), or the whole track again (False)
    detail_wanted = Signal(float, float, int)   # finer peaks of this part (start, end, bins) would sharpen it

    BASE_HEIGHT = 72

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._range: tuple[float, float] | None = None
        self._dragging: str | None = None    # "in" or "out"
        self._view: tuple[float, float] | None = None      # the part on screen, None: the whole track
        self._detail = None                  # WindowPeaks of the part on screen and around it
        self._glide = None                   # the QVariantAnimation of a zoom or a scroll
        self._glide_from: tuple[float, float] | None = None
        self._glide_to: tuple[float, float] | None = None
        self._strip_grab: float | None = None    # seconds from the start of the part on screen to the pointer
        self._strip_hover = False
        self._drag_x = 0.0
        self._edge_timer = QTimer(self)
        self._edge_timer.setInterval(EDGE_TICK_MS)
        self._edge_timer.timeout.connect(self._edge_tick)
        self._detail_timer = QTimer(self)
        self._detail_timer.setSingleShot(True)
        self._detail_timer.setInterval(DETAIL_WAIT_MS)
        self._detail_timer.timeout.connect(self._ask_detail)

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
        self._refit_view()

    def set_peaks(self, peaks: Peaks | None) -> None:
        super().set_peaks(peaks)
        if self._range is not None:
            self.set_range(*self._range, emit=False)
        self._refit_view()
        if self.is_zoomed():
            self._detail_timer.start()       # the peaks came after the zoom: finer ones may help

    # ------------------------------------------------------------------ the part on screen (zoom)
    def view_window(self) -> tuple[float, float]:
        """The part of the track on screen, (start, end) in seconds: the whole track when not zoomed."""
        if self._view is None or self._duration <= 0:
            return 0.0, self._duration
        return self._view

    def is_zoomed(self) -> bool:
        return self._view is not None and self._duration > 0

    def zoom_level(self) -> float:
        """How many times the whole track the waveform shows now (1.0: the whole track)."""
        start, end = self.view_window()
        return self._duration / (end - start) if end > start else 1.0

    def can_zoom_in(self) -> bool:
        start, end = self._target_window()
        return self._duration > MIN_VIEW_SECONDS and end - start > MIN_VIEW_SECONDS + 1e-6

    def _target_window(self) -> tuple[float, float]:
        """Where a glide in progress is headed, else the part on screen."""
        if self._glide_running():
            return self._glide_to if self._glide_to is not None else (0.0, self._duration)
        return self.view_window()

    def _glide_running(self) -> bool:
        return self._glide is not None and self._glide.state() == QAbstractAnimation.Running

    def _fit_view(self, start: float, end: float) -> tuple[float, float] | None:
        """``start`` to ``end`` held inside the track and at least MIN_VIEW_SECONDS long, None when that is
        the whole track."""
        d = self._duration
        if d <= 0:
            return None
        span = min(d, max(min(MIN_VIEW_SECONDS, d), float(end) - float(start)))
        if span >= d - 1e-6:
            return None
        start = min(max(0.0, float(start)), d - span)
        return (start, start + span)

    def _refit_view(self) -> None:
        """The track's length changed (it became known): the part on screen stays inside it."""
        if self._view is not None:
            self._stop_glide()
            self._apply_view(self._fit_view(*self._view))

    def set_view(self, start: float | None, end: float | None = None, animate: bool = True) -> None:
        """Show ``start`` to ``end`` seconds across the waveform (held inside the track and at least
        MIN_VIEW_SECONDS long), or the whole track for None. ``animate`` glides there."""
        target = None if start is None or end is None else self._fit_view(start, end)
        if animate and self._can_glide():
            goal = target if target is not None else (0.0, self._duration)
            here = self.view_window()
            if abs(here[0] - goal[0]) > 1e-6 or abs(here[1] - goal[1]) > 1e-6:
                self._start_glide(here, target)
                return
        self._stop_glide()
        self._apply_view(target)

    def show_whole(self, animate: bool = True) -> None:
        """The whole track again (the range stays as it is)."""
        self.set_view(None, animate=animate)

    def reset_view(self) -> None:
        """Another track: the whole of it, no finer peaks, no glide."""
        self._stop_glide()
        self._detail = None
        self._detail_timer.stop()
        self._apply_view(None)
        self._layers = (None, None, None)
        self.update()

    def set_detail(self, detail) -> None:
        """Finer peaks of a part of the track (WindowPeaks), for the zoomed picture."""
        self._detail = detail
        self._layers = (None, None, None)
        self.update()

    def detail(self):
        return self._detail

    def zoom_anchor(self) -> float:
        """The time Zoom In and Zoom Out keep in place: the middle of the range when it is on screen, else
        the playhead when it is on screen, else the middle of the part on screen."""
        start, end = self._target_window()
        if self._range is not None:
            middle = (self._range[0] + self._range[1]) / 2.0
            if start <= middle <= end:
                return middle
        if start <= self._position <= end:
            return self._position
        return (start + end) / 2.0

    def zoom_by(self, factor: float, anchor: float | None = None, anchor_x: float | None = None,
                animate: bool = True) -> None:
        """Show ``factor`` times less of the track (more for a factor under 1). The time ``anchor`` (the
        zoom anchor by default), or the time under the pixel ``anchor_x``, stays where it is on screen."""
        d = self._duration
        if d <= 0 or not factor or factor <= 0:
            return
        start, end = self._target_window()
        span = end - start
        new_span = min(d, max(min(MIN_VIEW_SECONDS, d), span / float(factor)))
        if anchor_x is not None:
            inner = self.inner_rect()
            fraction = min(1.0, max(0.0, (float(anchor_x) - inner.left()) / float(max(1, inner.width() - 1))))
            here_start, here_end = self.view_window()
            anchor = here_start + fraction * (here_end - here_start)
        else:
            anchor = self.zoom_anchor() if anchor is None else min(max(0.0, float(anchor)), d)
            fraction = min(1.0, max(0.0, (anchor - start) / span)) if span > 0 else 0.5
        begin = anchor - fraction * new_span
        self.set_view(begin, begin + new_span, animate)

    def zoom_in(self, anchor: float | None = None) -> None:
        self.zoom_by(ZOOM_STEP, anchor)

    def zoom_out(self, anchor: float | None = None) -> None:
        self.zoom_by(1.0 / ZOOM_STEP, anchor)

    def scroll_by(self, seconds: float, animate: bool = True) -> None:
        """Move a zoomed waveform ``seconds`` along the track (back for a negative count)."""
        if not self.is_zoomed():
            return
        start, end = self._target_window()
        self.set_view(start + seconds, end + seconds, animate)

    def reveal(self, seconds: float, animate: bool = True) -> None:
        """Scroll a zoomed waveform so ``seconds`` is in the middle, when it is not on screen already."""
        if not self.is_zoomed():
            return
        start, end = self._target_window()
        span = end - start
        margin = span * REVEAL_MARGIN
        if start + margin <= seconds <= end - margin:
            return
        self.set_view(seconds - span / 2.0, seconds + span / 2.0, animate)

    def follow(self, before: float, now: float) -> None:
        """The playhead moved from ``before`` to ``now`` while playing: a zoomed waveform that showed it turns
        the page when it runs off the right edge or jumps back, so it stays in sight. A user who scrolled
        away is left where they are."""
        if not self.is_zoomed():
            return
        start, end = self._target_window()
        span = end - start
        if not start - 1e-6 <= before <= end + 1e-6:
            return
        if start <= now <= end - span * PAGE_EDGE:
            return
        begin = now - span * PAGE_LEAD
        self.set_view(begin, begin + span, True)

    def _can_glide(self) -> bool:
        if not self.isVisible():
            return False
        from uvr6.ui import state_fade

        return state_fade.active()

    def _start_glide(self, here: tuple[float, float], target: tuple[float, float] | None) -> None:
        if self._glide is None:
            self._glide = QVariantAnimation(self)
            self._glide.setStartValue(0.0)
            self._glide.setEndValue(1.0)
            # OutSine: it moves from the first frame (a click is answered at once) and settles gently
            self._glide.setEasingCurve(QEasingCurve.OutSine)
            self._glide.valueChanged.connect(self._on_glide)
            self._glide.finished.connect(self._end_glide)
        self._glide.stop()
        self._glide_from, self._glide_to = here, target
        self._glide.setDuration(ZOOM_MS)
        self._glide.start()

    def _on_glide(self, value) -> None:
        if self._glide_from is None:
            return
        t = float(value)
        s0, e0 = self._glide_from
        s1, e1 = self._glide_to if self._glide_to is not None else (0.0, self._duration)
        self._apply_view((s0 + (s1 - s0) * t, e0 + (e1 - e0) * t))

    def _end_glide(self) -> None:
        if self._glide_from is None:
            return
        target = self._glide_to
        self._glide_from = self._glide_to = None
        self._apply_view(target)

    def _finish_glide(self) -> None:
        """A late frame: the glide jumps to where it was going."""
        if self._glide_running():
            self._glide.stop()
            self._end_glide()

    def _stop_glide(self) -> None:
        if self._glide_running():
            self._glide.stop()
        self._glide_from = self._glide_to = None

    def _apply_view(self, view: tuple[float, float] | None) -> None:
        if view == self._view:
            return
        was = self.is_zoomed()
        self._view = view
        self._hover = None          # the time under a resting pointer is another one now
        self._layers = (None, None, None)
        self.update()
        start, end = self.view_window()
        self.view_changed.emit(start, end)
        if self.is_zoomed() != was:
            self.zoom_changed.emit(self.is_zoomed())
        if view is None:
            self._detail_timer.stop()
        else:
            self._detail_timer.start()

    # ------------------------------------------------------------------ finer peaks of the part on screen
    def _ask_detail(self) -> None:
        if not self.is_zoomed() or self._peaks is None or self._peaks.bins == 0 or self._glide_running():
            return
        inner = self.inner_rect()
        columns = max(1, int(inner.width() * self.devicePixelRatioF()))
        start, end = self._view
        span = end - start
        need = span / columns            # the seconds one column of the picture stands for
        if self._duration / float(self._peaks.bins) <= need:
            return                       # the track's own peaks are fine enough here
        detail = self._detail
        if detail is not None and detail.covers(start, end) and detail.bin_seconds() <= need * DETAIL_SLACK:
            return
        begin = max(0.0, start - span * DETAIL_MARGIN)
        finish = min(self._duration, end + span * DETAIL_MARGIN)
        self.detail_wanted.emit(begin, finish, max(1, int(round((finish - begin) / need))))

    def _envelope_images(self, colors: dict) -> tuple[QImage | None, QImage | None]:
        # a zoomed waveform draws a new picture for every step of a zoom, every wheel notch and strip move,
        # which the numpy envelope (WaveformView._raster) keeps to a few milliseconds
        if self._view is None:
            return super()._envelope_images(colors)
        inner = self.inner_rect()
        dpr = self.devicePixelRatioF()
        start, end = self._view
        source, offset = self._peaks, 0.0
        detail = self._detail
        if (detail is not None and source is not None and source.bins and detail.covers(start, end)
                and detail.bin_seconds() < self._duration / float(source.bins)):
            source, offset = detail.peaks, detail.start
        key = ("view", inner.width(), inner.height(), dpr, id(source), start, end, colors["played"].rgba(),
               colors["unplayed"].rgba())
        if self._layers[0] == key:
            return self._layers[1], self._layers[2]
        if source is None or source.bins == 0 or inner.width() < 2 or inner.height() < 2:
            self._layers = (key, None, None)
            return None, None
        mins, maxs = source.window_envelope(start - offset, end - offset, max(1, int(inner.width() * dpr)))
        images = self._raster(mins, maxs, float(inner.width()), colors)
        self._layers = (key, images[0], images[1])
        return images[0], images[1]

    # ------------------------------------------------------------------ geometry
    def x_of(self, seconds: float) -> float:
        """The x of a time on screen (outside the inside for a time off screen on a zoomed waveform)."""
        inner = self.inner_rect()
        start, end = self.view_window()
        if self._duration <= 0 or inner.width() <= 1 or end <= start:
            return float(inner.left())
        return inner.left() + ((self._clamp(seconds) - start) / (end - start)) * (inner.width() - 1)

    def seconds_at(self, x: float) -> float:
        inner = self.inner_rect()
        start, end = self.view_window()
        if self._duration <= 0 or inner.width() <= 1 or end <= start:
            return 0.0
        fraction = (float(x) - inner.left()) / float(inner.width() - 1)
        return self._clamp(start + fraction * (end - start))

    def _drag_seconds(self, x: float) -> float:
        seconds = self.seconds_at(x)
        if self.is_zoomed():
            start, end = self.view_window()
            seconds = min(max(seconds, start), end)       # past the edge: the edge, while the view scrolls
        return seconds

    # ------------------------------------------------------------------ the scroll strip
    def strip_rect(self) -> QRectF:
        """The thin bar along the bottom of a zoomed waveform: the whole track, end to end."""
        inner = self.inner_rect()
        pad = float(max(2, theme.pixel(STRIP_PAD)))
        height = float(max(3, theme.pixel(STRIP_HEIGHT)))
        return QRectF(inner.left() + pad, inner.bottom() + 1 - pad - height, max(1.0, inner.width() - 2 * pad), height)

    def strip_opacity(self) -> float:
        """The strip fades in as the waveform zooms in and out as it goes back to the whole track."""
        if not self.is_zoomed():
            return 0.0
        return max(0.0, min(1.0, (self.zoom_level() - 1.0) / STRIP_FADE_LEVEL))

    def thumb_rect(self) -> QRectF:
        """The part of the strip that stands for the part on screen."""
        r = self.strip_rect()
        start, end = self.view_window()
        d = self._duration or 1.0
        x0, x1 = r.left() + start / d * r.width(), r.left() + end / d * r.width()
        least = float(theme.pixel(STRIP_LEAST_THUMB))
        if x1 - x0 < least:
            middle = (x0 + x1) / 2.0
            x0 = min(max(r.left(), middle - least / 2.0), r.right() - least)
            x1 = x0 + least
        return QRectF(x0, r.top(), x1 - x0, r.height())

    def in_strip(self, y: float) -> bool:
        return self.strip_opacity() >= 0.5 and y >= self.strip_rect().top() - theme.pixel(STRIP_REACH)

    def _strip_seconds_at(self, x: float) -> float:
        r = self.strip_rect()
        return min(max((float(x) - r.left()) / r.width(), 0.0), 1.0) * self._duration

    def _press_strip(self, x: float) -> None:
        start, end = self.view_window()
        thumb = self.thumb_rect()
        if thumb.left() <= x <= thumb.right():
            self._strip_grab = min(max(self._strip_seconds_at(x) - start, 0.0), end - start)
        else:
            # a click beside the thumb: the part on screen goes there, the drag goes on from the middle
            span = end - start
            seconds = self._strip_seconds_at(x)
            self._strip_grab = span / 2.0
            self.set_view(seconds - span / 2.0, seconds + span / 2.0, True)
        self.update()

    def _drag_strip(self, x: float) -> None:
        start, end = self._target_window()
        begin = self._strip_seconds_at(x) - self._strip_grab
        self._stop_glide()
        self._apply_view(self._fit_view(begin, begin + (end - start)))

    def paint_strip(self, p: QPainter) -> None:
        opacity = self.strip_opacity()
        if opacity <= 0.0:
            return
        t = theme.current()
        r = self.strip_rect()
        radius = r.height() / 2.0
        pad = float(max(2, theme.pixel(STRIP_PAD)))
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        p.setOpacity(opacity)
        p.setPen(Qt.NoPen)
        band = QColor(t.bg_sunken)
        band.setAlpha(STRIP_BAND_ALPHA)
        p.setBrush(band)
        p.drawRoundedRect(r.adjusted(-pad, -pad, pad, pad), radius + pad, radius + pad)
        track = QColor(t.text_faint)
        track.setAlpha(STRIP_TRACK_ALPHA)
        p.setBrush(track)
        p.drawRoundedRect(r, radius, radius)
        d = self._duration
        if self._range is not None and d > 0:
            x0, x1 = r.left() + self._range[0] / d * r.width(), r.left() + self._range[1] / d * r.width()
            if x1 - x0 < 2.0:
                x0, x1 = (x0 + x1) / 2.0 - 1.0, (x0 + x1) / 2.0 + 1.0
            accent = QColor(t.accent_bright)
            accent.setAlpha(STRIP_RANGE_ALPHA)
            p.setBrush(accent)
            p.drawRoundedRect(QRectF(x0, r.top(), x1 - x0, r.height()), radius, radius)
        thumb = QColor(t.text)
        thumb.setAlpha(STRIP_THUMB_ACTIVE if (self._strip_hover or self._strip_grab is not None) else STRIP_THUMB_ALPHA)
        p.setBrush(thumb)
        p.drawRoundedRect(self.thumb_rect(), radius, radius)
        p.restore()

    # ------------------------------------------------------------------ handles
    def _grab(self) -> int:
        return theme.pixel(HANDLE_GRAB)

    def handle_at(self, x: float) -> str | None:
        """Which handle is under ``x`` ("in", "out" or None); the nearer one when both are close."""
        if self._range is None:
            return None
        start_x, end_x = self.x_of(self._range[0]), self.x_of(self._range[1])
        grab = self._grab()
        # a handle off screen on a zoomed waveform is never grabbed at the edge (it is not drawn there)
        start, end = self.view_window()
        near_in = start - 1e-9 <= self._range[0] <= end + 1e-9 and abs(x - start_x) <= grab
        near_out = start - 1e-9 <= self._range[1] <= end + 1e-9 and abs(x - end_x) <= grab
        if near_in and near_out:
            return "in" if abs(x - start_x) <= abs(x - end_x) else "out"
        if near_in:
            return "in"
        if near_out:
            return "out"
        return None

    def _drag_handle_to(self, seconds: float) -> None:
        start, end = self.effective_range()
        if self._dragging == "in":
            self.set_range(min(seconds, end - MIN_RANGE_SECONDS), end)
        else:
            self.set_range(start, max(seconds, start + MIN_RANGE_SECONDS))

    def _edge_over(self, x: float) -> float:
        """How far ``x`` is into the edge zone of a zoomed waveform (negative on the left, 0 away from it)."""
        inner = self.inner_rect()
        zone = float(theme.pixel(EDGE_ZONE_PX))
        if x > inner.right() - zone:
            return x - (inner.right() - zone)
        if x < inner.left() + zone:
            return x - (inner.left() + zone)
        return 0.0

    def _dragged(self, x: float) -> None:
        """A drag to the edge of a zoomed waveform scrolls it, faster the further the pointer goes."""
        self._drag_x = float(x)
        if self.is_zoomed() and self._edge_over(x):
            if not self._edge_timer.isActive():
                self._edge_timer.start()
        else:
            self._edge_timer.stop()

    def _drag_ended(self) -> None:
        self._edge_timer.stop()

    def _edge_tick(self) -> None:
        x = self._drag_x
        busy = self._dragging is not None or self.is_scrubbing()
        over = self._edge_over(x)
        if not busy or not self.is_zoomed() or not over:
            self._edge_timer.stop()
            return
        start, end = self.view_window()
        pace = min(1.0, abs(over) / float(max(1, theme.pixel(EDGE_FULL_PX))))
        step = (end - start) * (EDGE_LEAST + (EDGE_MOST - EDGE_LEAST) * pace)
        step = step if over > 0 else -step
        self._stop_glide()
        self._apply_view(self._fit_view(start + step, end + step))
        seconds = self._drag_seconds(x)
        if self._dragging is not None:
            self._drag_handle_to(seconds)
        else:
            self._scrub_to(seconds)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self.isEnabled() and self._duration > 0:
            x = event.position().x()
            if self.in_strip(event.position().y()):
                self._press_strip(x)
                event.accept()
                return
            handle = self.handle_at(x)
            if handle is not None:
                self._dragging = handle
                self._drag_x = x
                self.setCursor(Qt.SizeHorCursor)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        x = event.position().x()
        if self._strip_grab is not None:
            self._drag_strip(x)
            event.accept()
            return
        if self._dragging is not None:
            self._drag_handle_to(self._drag_seconds(x))
            self._dragged(x)
            event.accept()
            return
        if not self.is_scrubbing():
            on_strip = self.in_strip(event.position().y())
            if on_strip != self._strip_hover:
                self._strip_hover = on_strip
                self.update()
            if on_strip:
                self.setCursor(Qt.ArrowCursor)
                if self._hover is not None:
                    self._hover = None
                    self.update()
                event.accept()
                return
            over = self.handle_at(x)
            self.setCursor(Qt.SizeHorCursor if over else Qt.PointingHandCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._strip_grab is not None:
            self._strip_grab = None
            self.update()
            event.accept()
            return
        if event.button() == Qt.LeftButton and self._dragging is not None:
            self._dragging = None
            self._edge_timer.stop()
            self.setCursor(Qt.PointingHandCursor)
            start, end = self.effective_range()
            self.range_drag_finished.emit(start, end)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        if self._strip_hover:
            self._strip_hover = False
            self.update()
        super().leaveEvent(event)

    def wheelEvent(self, event) -> None:
        """Ctrl and the wheel zoom around the pointer, the wheel (or a sideways swipe) scrolls a zoomed
        waveform. Over a waveform that is not zoomed the plain wheel goes to the window, as before."""
        if not self.isEnabled() or self._duration <= 0:
            super().wheelEvent(event)
            return
        delta = event.angleDelta()
        glide = event.pixelDelta().isNull()      # a trackpad sends many small steps: they follow at once
        if event.modifiers() & Qt.ControlModifier:
            if delta.y():
                self.zoom_by(WHEEL_ZOOM ** (delta.y() / 120.0), anchor_x=event.position().x(), animate=glide)
            event.accept()
            return
        if not self.is_zoomed():
            event.ignore()
            return
        amount = delta.x() if delta.x() else delta.y()
        if amount:
            start, end = self._target_window()
            self.scroll_by(-amount / 120.0 * (end - start) * WHEEL_SCROLL, animate=glide)
        event.accept()

    def event(self, event) -> bool:
        # a pinch on a Mac trackpad zooms around the fingers
        if (event.type() == QEvent.NativeGesture and self.isEnabled() and self._duration > 0
                and event.gestureType() == Qt.ZoomNativeGesture):
            factor = 1.0 + float(event.value())
            if factor > 0.05:
                self.zoom_by(factor, anchor_x=event.position().x(), animate=False)
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if self._duration > 0 and self.isEnabled():
            plain = not event.modifiers() & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier)
            if plain and key in (Qt.Key_Plus, Qt.Key_Equal):
                self.zoom_in()
                event.accept()
                return
            if plain and key in (Qt.Key_Minus, Qt.Key_Underscore):
                self.zoom_out()
                event.accept()
                return
            if key == Qt.Key_0 and event.modifiers() & Qt.ControlModifier:
                self.show_whole()       # the editor's Ctrl+0, also when the key reaches the waveform itself
                event.accept()
                return
            if self.is_zoomed() and key in (Qt.Key_Left, Qt.Key_Right):
                # a step that suits what is on screen, and the playhead stays in sight
                start, end = self._target_window()
                span = end - start
                if event.modifiers() & Qt.ShiftModifier:
                    step = min(BIG_STEP_SECONDS, span / 2.0)
                else:
                    step = min(STEP_SECONDS, span / 10.0)
                target = self._clamp(self._position + (step if key == Qt.Key_Right else -step))
                self._position = target
                self.seek_requested.emit(target)
                self.reveal(target)
                self.update()
                event.accept()
                return
        super().keyPressEvent(event)
        if self.is_zoomed() and key in (Qt.Key_Home, Qt.Key_End):
            self.reveal(self._position)

    # ------------------------------------------------------------------ painting
    def paintEvent(self, event) -> None:
        started = time.perf_counter() if self._glide_running() else None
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
            # inside the range and shaded outside it (a zoomed waveform shows the part of it on screen)
            start_x, end_x = self.x_of(self._range[0]), self.x_of(self._range[1])
            left, right = float(inner.left()), float(inner.right() + 1)
            self.paint_envelope(p, colors, None)
            low, high = max(start_x, left), min(end_x, right)
            if high > low:
                p.save()
                p.setClipRect(QRectF(low, inner.top(), high - low, inner.height()))
                played, _unplayed = self._envelope_images(colors)
                if played is not None:
                    p.drawImage(QPointF(inner.left(), inner.top()), played)
                p.restore()
            shade = QColor(t.bg)
            shade.setAlpha(120)
            if start_x > left:
                p.fillRect(QRectF(left, inner.top(), min(start_x, right) - left, inner.height()), shade)
            if end_x < right:
                p.fillRect(QRectF(max(end_x, left), inner.top(), right - max(end_x, left), inner.height()), shade)
            handle = QColor(t.accent_bright)
            shown = [(x, side) for x, side in ((start_x, "in"), (end_x, "out")) if left - 0.5 <= x <= right + 0.5]
            p.setPen(QPen(handle, 2.0))
            for x, _side in shown:
                xx = round(x) + 0.5 if x < inner.right() else inner.right() - 0.5
                p.drawLine(QPointF(xx, inner.top()), QPointF(xx, inner.bottom() + 1))
            p.setPen(Qt.NoPen)
            p.setBrush(handle)
            grip_w, grip_h = theme.pixel(6), theme.pixel(14)
            for x, side in shown:
                p.drawRoundedRect(QRectF(x - grip_w if side == "in" else x, inner.top() + 2, grip_w, grip_h), 2, 2)
        else:
            self.paint_envelope(p, colors, None)
        if self.is_zoomed():
            # a time off screen never draws its line on the frame
            p.save()
            p.setClipRect(QRectF(inner.left(), 0, inner.width(), self.height()))
            self.paint_lines(p, colors)
            p.restore()
            self.paint_strip(p)
        else:
            self.paint_lines(p, colors)
        self.paint_focus(p, colors)
        p.end()
        if started is not None and (time.perf_counter() - started) * 1000.0 > SLOW_FRAME_MS:
            QTimer.singleShot(0, self._finish_glide)      # never a stutter: a late glide goes to its end


__all__ = ["WaveformView", "RangeWaveformView", "format_clock", "format_range", "STEP_SECONDS", "BIG_STEP_SECONDS",
           "MIN_RANGE_SECONDS", "MIN_VIEW_SECONDS", "ZOOM_STEP"]
