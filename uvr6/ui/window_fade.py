"""A new window fades in, quick and subtle, like the page fade (the Settings Guide, the Help Guide, the Download
Center, the console window, Manual Ensemble, Batch Dual Processing, Range, About and the like).

One filter on the application: a top level window (a Window or a Dialog, never a popup, a tooltip or a
menu, which have their own motion in popup_motion) is made transparent as it is shown and its opacity
rises to full over WINDOW_MS. Qt sends the show event before the system shows the window, so the window
never flashes at full opacity first. Only the opacity changes: the window comes to the front, takes the
focus and is modal exactly as before (a window opened with exec() on the Mac included), and a window
hidden mid fade is left opaque for its next show. The main window itself is not faded (the start up has
its own splash). Fade-in only. Off with Reduce Motion, on the offscreen platform and with UVR6_STATE_FADE=off
(state_fade.active)."""
from __future__ import annotations

import sys
import time

from PySide6.QtCore import QEasingCurve, QEvent, QObject, Qt, QTimer, QVariantAnimation
from PySide6.QtWidgets import QApplication, QMainWindow, QWidget

from uvr6.ui import state_fade

WINDOW_MS = 110     # quick and subtle
# macOS: never an invisible window. A window is shown at opacity 0 and its fade brings it up. Were the fade
# ever not to run (on a Mac Qt's animation clock stood still while the banner drew nothing), a plain timer, which needs no animation clock, makes the window whole SHOWN_BY_MS after its show,
# well after every fade has ended. Windows makes no such timer.
SHOWN_GUARD = sys.platform == "darwin"
SHOWN_BY_MS = 500
_KINDS = (Qt.Window, Qt.Dialog, Qt.Sheet)


class _WindowFader(QObject):
    def __init__(self, app: QApplication):
        super().__init__(app)
        self.motions: dict[int, QVariantAnimation] = {}
        self.last_step: dict[int, float] = {}
        self.started = 0
        self.guards: dict[int, QTimer] = {}     # macOS (SHOWN_GUARD): window id -> its timer
        self.guarded = 0                        # how many windows the timer had to make whole (for diagnosis)

    @staticmethod
    def wants(obj) -> bool:
        if not isinstance(obj, QWidget) or not obj.isWindow() or isinstance(obj, QMainWindow):
            return False
        if obj.windowType() not in _KINDS or obj.property("window_fade") is False:
            return False
        if "Splash" in type(obj).__name__:
            return False            # the start up splash has its own fade
        from uvr6.ui import popup_motion

        if id(obj) in getattr(popup_motion, "_motions", {}):
            return False            # a window popup_motion fades already
        return state_fade.active() and not state_fade.resting() and not state_fade._busy()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        kind = event.type()
        if kind == QEvent.Show and self.wants(obj):
            self._begin(obj)
        elif kind in (QEvent.Hide, QEvent.Close) and id(obj) in self.motions:
            self._end(obj)
        return False

    def _begin(self, window: QWidget) -> None:
        motion = self.motions.get(id(window))
        if motion is None:
            motion = QVariantAnimation(self)
            motion.setEasingCurve(QEasingCurve.InOutSine)
            motion.valueChanged.connect(lambda v, w=window: self._step(w, float(v)))
            motion.finished.connect(lambda w=window: self._end(w))
            window.destroyed.connect(lambda *_a, key=id(window): self._forget(key))
            self.motions[id(window)] = motion
        motion.stop()
        motion.setDuration(WINDOW_MS)
        motion.setStartValue(0.0)
        motion.setEndValue(1.0)
        _set_opacity(window, 0.0)
        self.started += 1
        self.last_step[id(window)] = time.perf_counter()
        motion.start()
        if SHOWN_GUARD:
            self._guard(window)

    def _guard(self, window: QWidget) -> None:
        """macOS (SHOWN_GUARD): look again SHOWN_BY_MS from now, one timer a window."""
        timer = self.guards.get(id(window))
        if timer is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(lambda w=window: self._shown_by_now(w))
            self.guards[id(window)] = timer
        timer.start(SHOWN_BY_MS)

    def _shown_by_now(self, window: QWidget) -> None:
        """A window that is shown and still see-through is made whole, and the fades rest for a moment."""
        try:
            if not window.isVisible() or window.windowOpacity() >= 1.0:
                return
        except RuntimeError:
            return
        self.guarded += 1
        state_fade._rest("late_ticks")
        self._end(window)

    def _step(self, window: QWidget, value: float) -> None:
        """One frame of the fade, or its end when the window could not keep up (state_fade's budget:
        a fade never stalls a frame, it ends on its true look, full opacity)."""
        now = time.perf_counter()
        last = self.last_step.get(id(window), now)
        self.last_step[id(window)] = now
        if (now - last) * 1000.0 > state_fade._budget(state_fade.FRAME_BUDGET_MS):
            state_fade._rest("late_ticks")
            self._end(window)
            return
        _set_opacity(window, value)

    def _end(self, window: QWidget) -> None:
        motion = self.motions.get(id(window))
        if motion is not None and motion.state() == QVariantAnimation.Running:
            motion.stop()
        _set_opacity(window, 1.0)

    def _forget(self, key: int) -> None:
        motion = self.motions.pop(key, None)
        if motion is not None:
            motion.stop()
            motion.deleteLater()
        timer = self.guards.pop(key, None)
        if timer is not None:
            timer.stop()
            timer.deleteLater()

    def fading(self, window: QWidget) -> bool:
        motion = self.motions.get(id(window))
        return motion is not None and motion.state() == QVariantAnimation.Running


def _set_opacity(window: QWidget, value: float) -> None:
    try:
        window.setWindowOpacity(max(0.0, min(1.0, value)))
    except RuntimeError:
        pass


_fader: _WindowFader | None = None


def install() -> _WindowFader | None:
    """Fade every new window in, once for the application."""
    global _fader
    app = QApplication.instance()
    if app is None:
        return None
    if _fader is None:
        _fader = _WindowFader(app)
        from uvr6.ui import event_hub

        event_hub.install(_fader, (QEvent.Show, QEvent.Hide, QEvent.Close), app)
    return _fader


def fading(window: QWidget) -> bool:
    """Whether ``window`` is fading in now."""
    return _fader is not None and _fader.fading(window)


__all__ = ["WINDOW_MS", "install", "fading"]
