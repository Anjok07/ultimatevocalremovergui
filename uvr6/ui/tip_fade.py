"""The help hints fade in and out.

Qt's own tooltip fade (UI_FadeTooltip) has no visible effect on Windows, so the hint window fades itself:

- in: the hint comes up invisible and its window's opacity rises over TIP_IN_MS. Its clock starts at
  the first frame after it is shown, not at the show (a new window's first appearance takes some 60 ms
  on Windows, which would swallow the first third of the fade, popup_motion._Motion does the same);
- out: a hint that hides leaves a picture of itself in a small window of the same kind, at the same
  place, whose opacity falls to nothing over TIP_OUT_MS. It takes no input and no focus, and a new hint
  ends it at once, so two hints never stand over each other.

Under the no stutter rule (state_fade's budget): nothing fades while the fades rest, while a run is on,
under Reduce Motion, on the offscreen platform or with UVR6_STATE_FADE=off. One timer, a picture of a hint
(a few hundred pixels), no layout. Skin only: the hint's size, place and words are Qt's own."""
from __future__ import annotations

import time

from PySide6.QtCore import QObject, QEvent, QRect, Qt, QTimer
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QApplication, QWidget

TIP_IN_MS = 120         # short: a hint is help, it should not keep the user waiting
TIP_OUT_MS = 110
_TICK_MS = 12


def _ease(t: float) -> float:
    import math

    t = min(1.0, max(0.0, t))
    return 0.5 - 0.5 * math.cos(math.pi * t)


def _is_tip(obj) -> bool:
    try:
        return isinstance(obj, QWidget) and obj.isWindow() and obj.windowType() == Qt.ToolTip \
            and obj.objectName() != _Ghost.NAME
    except RuntimeError:
        return False


def _may_fade() -> bool:
    from uvr6.ui import state_fade

    try:
        if not state_fade.active() or state_fade.resting(cheap=True):
            return False
        return not state_fade._busy()
    except Exception:  # noqa: BLE001 (a check that fails means no fade, never an error)
        return False


class _Ghost(QWidget):
    """A hint's last look, fading out where it was."""

    NAME = "tip_fade_ghost"

    def __init__(self):
        super().__init__(None, Qt.ToolTip | Qt.FramelessWindowHint | Qt.WindowTransparentForInput
                         | Qt.WindowDoesNotAcceptFocus | Qt.NoDropShadowWindowHint)
        self.setObjectName(self.NAME)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.NoFocus)
        self.picture = None

    def paintEvent(self, event) -> None:  # noqa: N802
        if self.picture is None:
            return
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self.picture)
        painter.end()


class _TipFader(QObject):
    def __init__(self, app: QApplication):
        super().__init__(app)
        self.timer = QTimer(self)
        self.timer.setInterval(_TICK_MS)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.showing = None                 # the hint fading in
        self.in_start: float | None = None  # its clock, from its first frame
        self.ghost: _Ghost | None = None
        self.out_start = 0.0
        self.out_from = 1.0
        self.started = 0                    # fades begun

    # --- in ---
    def _fade_in(self, tip: QWidget) -> None:
        self._end_ghost()
        self.showing = tip
        self.in_start = None
        tip.setWindowOpacity(0.0)
        self.started += 1
        self.timer.start()

    def _end_in(self) -> None:
        tip, self.showing = self.showing, None
        if tip is not None:
            try:
                tip.setWindowOpacity(1.0)
            except RuntimeError:
                pass

    # --- out ---
    def _fade_out(self, tip: QWidget) -> None:
        try:
            opacity = tip.windowOpacity()
            geometry = QRect(tip.geometry())
            picture = tip.grab()
        except RuntimeError:
            return
        if picture.isNull() or geometry.isEmpty() or opacity <= 0.02:
            return
        if self.ghost is None:
            self.ghost = _Ghost()
        ghost = self.ghost
        ghost.picture = picture
        ghost.setGeometry(geometry)
        ghost.setWindowOpacity(opacity)
        ghost.show()
        ghost.update()
        self.out_start = time.perf_counter()
        self.out_from = opacity
        self.started += 1
        self.timer.start()

    def _end_ghost(self) -> None:
        ghost = self.ghost
        if ghost is not None and ghost.isVisible():
            ghost.hide()
            ghost.picture = None

    def tick(self) -> None:
        now = time.perf_counter()
        tip = self.showing
        if tip is not None:
            try:
                if not tip.isVisible():
                    self.showing = None
                else:
                    if self.in_start is None:
                        self.in_start = now     # its first frame on the screen: the clock starts here
                    t = (now - self.in_start) * 1000.0 / TIP_IN_MS
                    if t >= 1.0:
                        self._end_in()
                    else:
                        tip.setWindowOpacity(max(0.0, _ease(t)))
            except RuntimeError:
                self.showing = None
        ghost = self.ghost
        if ghost is not None and ghost.isVisible():
            t = (now - self.out_start) * 1000.0 / TIP_OUT_MS
            if t >= 1.0:
                self._end_ghost()
            else:
                ghost.setWindowOpacity(self.out_from * (1.0 - _ease(t)))
        if self.showing is None and (self.ghost is None or not self.ghost.isVisible()):
            self.timer.stop()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        kind = event.type()
        if kind not in (QEvent.Show, QEvent.Hide):
            return False
        if not _is_tip(obj):
            return False
        if kind == QEvent.Show:
            if _may_fade():
                self._fade_in(obj)
            else:
                self._end_ghost()
                obj.setWindowOpacity(1.0)
        else:
            if self.showing is obj:
                self.showing = None
            if _may_fade():
                self._fade_out(obj)
            try:
                obj.setWindowOpacity(1.0)       # its next show starts from its own look
            except RuntimeError:
                pass
        return False


_fader: _TipFader | None = None


def install() -> "_TipFader | None":
    """Start fading the help hints, once. Qt's own tooltip effects are turned off (they would run
    under this fade, and have no visible effect on Windows)."""
    global _fader
    app = QApplication.instance()
    if app is None:
        return None
    if _fader is None:
        QApplication.setEffectEnabled(Qt.UIEffect.UI_FadeTooltip, False)
        QApplication.setEffectEnabled(Qt.UIEffect.UI_AnimateTooltip, False)
        _fader = _TipFader(app)
        from uvr6.ui import event_hub

        event_hub.install(_fader, (QEvent.Show, QEvent.Hide), app)
    return _fader


__all__ = ["TIP_IN_MS", "TIP_OUT_MS", "install"]
