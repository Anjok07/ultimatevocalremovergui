"""A help hint shows only once the pointer rests on a control.

Qt shows a tooltip after the pointer rests 700 ms, and then, for two seconds after any tooltip appeared,
shows the next one 20 ms after the pointer stops anywhere. In UVR6 nearly every control has a hint of
several lines, so a pointer passing over the window was followed by hint after hint, each one covering
the controls next to it (a user's recording of 14 December 2026: "the text reappears almost instantly
the second you hover over something").

Here every hint waits until the pointer has been still for ``REST_MS``, each time, wherever it is.
Qt's own tooltip event is held back until then (and sent again when the time comes, so every control
shows its own hint as Qt would, an item view's per-row hint included), and a pointer that moves in the
meantime starts the wait over. A hint already up is left alone: Qt keeps it in place while the pointer
stays on its control and hides it when the pointer leaves.

Only the real screen is paced: the offscreen platform of the tests sends its tooltip events at once,
as before, unless a test turns pacing on itself (``install(force=True)``).
"""
from __future__ import annotations

import logging
import time

from PySide6.QtCore import QEvent, QObject, QPoint, Qt, QTimer
from PySide6.QtGui import QCursor, QHelpEvent
from PySide6.QtWidgets import QApplication, QWidget

log = logging.getLogger(__name__)

REST_MS = 1000          # how long the pointer rests on a control before its hint shows


def _alive(widget) -> bool:
    try:
        import shiboken6

        return widget is not None and shiboken6.isValid(widget)
    except Exception:  # noqa: BLE001
        return False


def _may_show(widget: QWidget) -> bool:
    """Qt's own test before it shows a tooltip: the control's window, or a window it belongs to, is
    the active one (or the window always shows tooltips)."""
    w = widget.window()
    if w.testAttribute(Qt.WA_AlwaysShowToolTips):
        return True
    while w is not None:
        if w.isActiveWindow():
            return True
        parent = w.parentWidget()
        w = parent.window() if parent is not None else None
    return False


def _pointer() -> QPoint:
    """Where the pointer is now, on the screen."""
    return QCursor.pos()


class _Pace(QObject):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.rest_ms = REST_MS
        self.moved_at = 0.0             # when the pointer last moved (a real move, no button held)
        self.passing = False            # the held tooltip event is being sent again: let it through
        self.pending = None             # (widget, its point, the screen point, when it was held)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._rested)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        kind = event.type()
        if kind == QEvent.MouseMove:
            if event.spontaneous() and event.buttons() == Qt.NoButton:
                self.moved_at = time.monotonic()
            return False
        if kind != QEvent.ToolTip or self.passing or not isinstance(obj, QWidget):
            return False
        still_ms = (time.monotonic() - self.moved_at) * 1000.0
        if still_ms >= self.rest_ms - 15:
            return False                # rested long enough already (Qt's first wait is 700 ms)
        # held back: the event stays accepted, so Qt hands it to no parent and asks again only
        # after the pointer's next stop
        self.pending = (obj, QPoint(event.pos()), QPoint(event.globalPos()), self.moved_at)
        self.timer.start(max(1, int(self.rest_ms - still_ms)))
        return True

    def _rested(self) -> None:
        pending, self.pending = self.pending, None
        if pending is None:
            return
        widget, pos, global_pos, moved_at = pending
        if self.moved_at != moved_at or not _alive(widget):
            return                      # the pointer moved on: Qt asks again where it stops
        if _pointer() != global_pos or QApplication.mouseButtons() != Qt.NoButton:
            return
        if not widget.isVisible() or not widget.rect().contains(pos) or not _may_show(widget):
            return
        self.passing = True
        try:
            QApplication.sendEvent(widget, QHelpEvent(QEvent.ToolTip, pos, global_pos))
        except Exception:  # noqa: BLE001 (a hint is never worth an error)
            log.debug("a held hint could not be shown", exc_info=True)
        finally:
            self.passing = False


_pace: "_Pace | None" = None


def pace() -> "_Pace | None":
    return _pace


def install(force: bool = False) -> None:
    """Pace the hints of the whole application (once). The offscreen platform is left as Qt makes it
    unless ``force``."""
    global _pace
    app = QApplication.instance()
    if app is None or _pace is not None:
        return
    if app.platformName() == "offscreen" and not force:
        return
    from uvr6.ui import event_hub

    _pace = _Pace(app)
    event_hub.install(_pace, (QEvent.ToolTip, QEvent.MouseMove), app)


def uninstall() -> None:
    global _pace
    if _pace is None:
        return
    from uvr6.ui import event_hub

    event_hub.remove(_pace, QApplication.instance())
    _pace.timer.stop()
    _pace.deleteLater()
    _pace = None


__all__ = ["REST_MS", "install", "pace", "uninstall"]
