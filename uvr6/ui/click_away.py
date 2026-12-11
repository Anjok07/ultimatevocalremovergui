"""A click on an empty part of a window lets go of the focus.

Without this a button stays highlighted after a click elsewhere. The rule:
a click on any empty part of a window (the background, a label, the banner, the padding, never
another control) takes the focus away from whatever field, box or button holds it. What is typed
there is taken first, exactly as Enter or Tab would take it, so nothing typed is lost. The
keyboard is not touched: Tab still moves the focus and the focus edge still shows after Tab.

How "empty" is found, with no list of widgets to keep up to date: Qt hands a mouse press to the
widget under the pointer and, while that widget ignores it, on to its parent, up to the window.
Every control takes its press (a button, a box, a slider, a list, the console, a scroll bar, a
splitter, a drawn control such as the waveform or the ghost dots). A label, a frame, a page and
the banner outside its theme switch let it go. So a press that reaches the window itself was a
press on empty space. The watcher sees it there, before the window does, and lets it go on.

The Mac part. On macOS Qt gives a dropdown that cannot be typed in only the keyboard's focus
(``Qt.TabFocus``, in QComboBox's own code, whatever the style), so a click on it leaves the focus,
and its edge and caret, in the field used before, while on Windows the click moves the focus to
the dropdown. A press on such a dropdown therefore does what Windows does: the typed value is taken and
the focus moves to the dropdown, without its edge (``rest_look``).

Installed with ``rest_look.install`` (``theme.apply_theme``). ``UVR6_CLICK_AWAY=off`` turns it off.
"""
from __future__ import annotations

import os

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QComboBox, QWidget


def enabled() -> bool:
    return os.environ.get("UVR6_CLICK_AWAY", "").strip().lower() != "off"


def commit(widget: QWidget | None) -> None:
    """Take what is typed in ``widget`` (or the box it belongs to) as Enter or Tab would. A line
    edit sends its own editingFinished when the focus leaves it, so it needs nothing here."""
    while widget is not None and not widget.isWindow():
        try:
            if isinstance(widget, QComboBox) and callable(getattr(widget, "commit", None)):
                widget.commit()                     # NumberCombo
                return
            if isinstance(widget, QAbstractSpinBox):
                widget.interpretText()
                return
        except RuntimeError:                        # on its way out
            return
        widget = widget.parentWidget()


def _within(widget: QWidget, ancestor: QWidget) -> bool:
    while widget is not None:
        if widget is ancestor:
            return True
        widget = widget.parentWidget()
    return False


class _ClickAway(QObject):
    """One application wide event filter. It takes no event."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cleared = 0            # how many times the focus was let go
        self._settle_after = False

    def _empty_press(self, window: QWidget) -> None:
        if window.windowType() in (Qt.Popup, Qt.ToolTip) or QApplication.activePopupWidget() is not None:
            return                  # a press outside an open list or menu only shuts it
        focused = QApplication.focusWidget()
        if focused is not None and focused is not window and focused.window() is window:
            commit(focused)
            focused.clearFocus()    # a field's own focus out sends its editingFinished
            self.cleared += 1
        self._settle_after = True   # and once the button is let go, no control is left believing the pointer is on it

    def _press_on_dropdown(self, combo: QComboBox) -> None:
        """A dropdown that takes no click focus (macOS): the click moves the focus to it, as on
        Windows, after the field that had it took what was typed."""
        if combo.isEditable() or combo.focusPolicy() & Qt.ClickFocus or not combo.isEnabled():
            return
        focused = QApplication.focusWidget()
        if focused is None or focused is combo or _within(focused, combo):
            return
        commit(focused)
        combo.setFocus(Qt.MouseFocusReason)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        kind = event.type()
        if kind == QEvent.MouseButtonRelease and self._settle_after:
            self._settle_after = False
            from uvr6.ui import rest_look

            watch = rest_look.watcher()
            if watch is not None:
                watch._settle_soon()
            return False
        if kind != QEvent.MouseButtonPress or not obj.isWidgetType():
            return False
        try:
            if obj.isWindow():
                self._empty_press(obj)
            elif isinstance(obj, QComboBox):
                self._press_on_dropdown(obj)
        except RuntimeError:        # a widget on its way out
            pass
        return False


_watch: _ClickAway | None = None


def install(app: QApplication | None = None) -> "_ClickAway | None":
    global _watch
    app = app or QApplication.instance()
    if app is None or not enabled():
        return None
    if _watch is None:
        _watch = _ClickAway(app)
        from uvr6.ui import event_hub

        event_hub.install(_watch, (QEvent.MouseButtonPress, QEvent.MouseButtonRelease), app)
        from uvr6.ui import theme

        theme.lift_during_restyle(_watch)
    return _watch


def watcher() -> "_ClickAway | None":
    return _watch


__all__ = ["enabled", "commit", "install", "watcher"]
