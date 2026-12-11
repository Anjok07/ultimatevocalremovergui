"""A progress bar whose fill moves with momentum: one smooth motion, never a jump and a stop
for every report.

The bar's value is the real progress at once (``value()``, the text, the screen reader and every caller
read it unchanged). Only the drawn fill moves on its own:

* Between reports it keeps going at the pace the run has shown (the reports' own rate, averaged), so a
  run that reports once a second, or once every few seconds on a slow card, reads as one motion.
* It may run ahead of the real value by one report's step at most, never more than LEAD_MAX of the
  range, and it slows smoothly as it nears that limit: a late report is a gentle slowdown, never a
  dead stop, and a long silence (a model loading) a crawl that settles.
* Behind the real value it catches up within CATCH_S, its speed eased, never a jump.
* Never backwards: a real value under the last one (a new run's 0, a failed run's 0) snaps.
* Reduce Motion, a hidden bar, a busy bar (no range) or the offscreen platform: plain jumps.
* Cheap by rule (it must never cause stutter): one shared timer for every bar, which stops the moment
  no bar moves, and each tick only repaints the bars that move (the style draws the fill as for any
  bar, from an option with a finer scale). No picture grab, no layout.
"""
from __future__ import annotations

import time

from PySide6.QtCore import QObject, QTimer, Qt
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QApplication, QProgressBar, QStyle, QStyleOptionProgressBar

GLIDE_MS = 320          # behind the real value, the fill reaches it within this
CATCH_S = GLIDE_MS / 1000
SMOOTH_S = 0.12         # the fill's speed follows the wanted speed with this time constant (no jerks)
LEAD_MAX = 0.03         # the most the fill runs ahead of the real value, a share of the range
RATE_KEEP = 0.6         # how much of the earlier pace each report keeps (the rest is the newest step's)
TICK_MS = 16            # a frame at 60 Hz
FINE = 1000             # the drawn fill's steps per unit of the bar's range


def _ease_out(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 1.0 - (1.0 - t) ** 3


def _reduce_motion() -> bool:
    try:
        from uvr6.ui import popup_motion

        return bool(popup_motion._reduce_motion())
    except Exception:  # noqa: BLE001
        return False


def _glides(bar: "GlideProgressBar") -> bool:
    app = QApplication.instance()
    if app is None or app.platformName() == "offscreen" or not GlideProgressBar.enabled:
        return False
    return bar.isVisible() and bar.maximum() > bar.minimum() and not _reduce_motion()


class _Clock(QObject):
    """The one timer every gliding bar shares."""

    def __init__(self) -> None:
        super().__init__()
        self.bars: set = set()
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.setInterval(TICK_MS)
        self.timer.timeout.connect(self._tick)

    def add(self, bar) -> None:
        self.bars.add(bar)
        if not self.timer.isActive():
            self.timer.start()

    def discard(self, bar) -> None:
        self.bars.discard(bar)
        if not self.bars:
            self.timer.stop()

    def _tick(self) -> None:
        now = time.perf_counter()
        for bar in list(self.bars):
            try:
                if not bar._advance(now):
                    self.bars.discard(bar)
            except RuntimeError:            # the bar was deleted
                self.bars.discard(bar)
        if not self.bars:
            self.timer.stop()


_clock: _Clock | None = None


def _the_clock() -> _Clock:
    global _clock
    if _clock is None:
        _clock = _Clock()
    return _clock


class GlideProgressBar(QProgressBar):
    """A QProgressBar whose drawn fill glides (see the module's notes). Use it as a QProgressBar."""

    enabled = True          # False turns the gliding off for every bar (plain jumps)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._shown = float(self.value())       # where the fill is drawn, in the bar's own units
        self._target = self._shown              # the real progress, finer than the whole number value
        self._speed = 0.0                       # the fill's speed now, units per second
        self._rate = None                       # the run's pace from its reports, units per second
        self._step = 0.0                        # a report's usual step, units
        self._report = None                     # (time, value) of the last report
        self._deadline = 0.0                    # by when the fill reaches a real value ahead of it
        self._tick = 0.0
        self._precise = None
        self.valueChanged.connect(self._on_value)

    # --- what is drawn ----------------------------------------------------------------------------
    def shown_value(self) -> float:
        """Where the fill stands now (the value itself when nothing glides)."""
        return self._shown

    def is_gliding(self) -> bool:
        return _clock is not None and self in _clock.bars

    def set_progress(self, value: float) -> None:
        """The real progress with its fraction (a run's 42.7 percent): the value is the whole number,
        the fill moves toward the fraction, so a slow run moves between whole percents too."""
        value = float(min(max(value, self.minimum()), self.maximum()))
        if int(value) != self.value():
            self._precise = value
            self.setValue(int(value))           # _on_value retargets, with the fraction
        else:
            self._retarget(value)

    def _on_value(self, value: int) -> None:
        precise, self._precise = self._precise, None
        self._retarget(precise if precise is not None and int(precise) == value else float(value))

    def _retarget(self, target: float) -> None:
        now = time.perf_counter()
        last = self._report[1] if self._report is not None else self._target
        if target < last - 1e-9 or not _glides(self):
            # the run went back (a new run, a failed one), or nothing glides: the plain jump
            self._snap(target)
            self._report = (now, target)
            self._paced = False             # the time since a reset is no pace of the run
            return
        if self._report is not None and target > last:
            elapsed = now - self._report[0]
            if elapsed > 1e-3 and getattr(self, "_paced", True):
                # a step that came quickly is spread over CATCH_S at least: one sudden big report
                # never makes the fill sprint
                pace, step = (target - last) / max(elapsed, CATCH_S), target - last
                self._rate = pace if self._rate is None else RATE_KEEP * self._rate + (1 - RATE_KEEP) * pace
                self._step = step if not self._step else RATE_KEEP * self._step + (1 - RATE_KEEP) * step
        self._paced = True
        self._report = (now, target)
        self._target = target
        if target > self._shown:
            self._deadline = now + CATCH_S
        if not self.is_gliding():
            self._tick = now
        _the_clock().add(self)

    def _snap(self, target: float) -> None:
        self._shown = self._target = target
        self._speed = 0.0
        self._rate, self._step = None, 0.0
        if _clock is not None:
            _clock.discard(self)
        self.update()

    def _lead(self) -> float:
        """How far ahead of the real value the fill may run: one report's step, at most LEAD_MAX."""
        if not self._rate or self._target >= self.maximum():
            return 0.0
        return min(self._step, LEAD_MAX * (self.maximum() - self.minimum()))

    def _advance(self, now: float) -> bool:
        """One frame: move the fill and repaint. False once it has come to rest."""
        if not self.isVisible():
            self._snap(float(self.value()))
            return False
        dt = min(max(now - self._tick, 0.0), 0.1)
        self._tick = now
        span = float(max(self.maximum() - self.minimum(), 1))
        lead = self._lead()
        limit = min(self._target + lead, float(self.maximum()))
        gap = self._target - self._shown
        if gap > 0:
            left = self._deadline - now
            if left <= 0:
                self._shown = self._target              # the deadline: there, whatever the curve did
                self._speed = max(self._speed, self._rate or 0.0)
            else:
                wanted = max(self._rate or 0.0, gap / left)
                self._speed += (wanted - self._speed) * min(1.0, dt / (SMOOTH_S / 2))
                self._shown = min(self._shown + max(self._speed, 0.0) * dt, max(limit, self._target))
        else:
            room = limit - self._shown
            wanted = (self._rate or 0.0) * room / lead if lead > 0 and room > 0 else 0.0
            self._speed += (wanted - self._speed) * min(1.0, dt / SMOOTH_S)
            self._shown = min(self._shown + max(self._speed, 0.0) * dt, max(limit, self._shown))
        self.update()
        # at rest when it has reached the real value and what is left of the lead is under a pixel
        return not (self._shown >= self._target and limit - self._shown < span / 2000)

    def setRange(self, minimum: int, maximum: int) -> None:  # noqa: N802
        super().setRange(minimum, maximum)
        self._snap(float(self.value()))

    def hideEvent(self, event) -> None:  # noqa: N802
        self._snap(float(self.value()))
        super().hideEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        if self.maximum() <= self.minimum() or self._shown == float(self.value()):
            super().paintEvent(event)
            return
        option = QStyleOptionProgressBar()
        self.initStyleOption(option)            # the text and every flag from the real value
        option.minimum = self.minimum() * FINE
        option.maximum = self.maximum() * FINE
        option.progress = int(round(self._shown * FINE))
        painter = QPainter(self)
        self.style().drawControl(QStyle.CE_ProgressBar, option, painter, self)
        painter.end()
