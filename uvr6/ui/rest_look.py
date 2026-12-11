"""Every clickable control comes back to its resting look.

What leaves a control lit after a click is the focus look, and that is settled here once, for
every button, check box, radio button, slider and option box of every window, instead of widget
by widget:

1. The focus look is for the keyboard. A click gives a control the keyboard focus, and a plain
   ``:focus`` rule would draw it with a bright edge and a tinted fill until something else
   is clicked. The focus itself is left alone (Tab goes on from the clicked control, F1 explains
   it, a number being typed is still committed when a button is clicked). Only the look follows
   the last thing the user touched, as a web browser's focus ring does: after Tab, Shift+Tab, a
   shortcut or a key press on the control the focus edge is drawn, after a click it is not. The
   theme's ``:focus`` rules of these controls are rewritten to a ``keyfocus`` property that the
   watcher below sets and clears (``keys_only``). A number box one clicks into keeps its edge,
   because the caret is there, and text fields keep their own focus look.

2. The hover look needs the pointer. This is a safety net: Qt on Windows tells a control that the
   pointer left when a list or a menu opens, but a control can miss it (macOS after a click
   outside the window). Whenever a list, a menu or a
   window opens or closes, a control that still believes the pointer is on it, and is wrong, is
   told that it left (``settle``).

Installed with the theme (``theme.apply_theme``), so every window has it.
"""
from __future__ import annotations

import os
import re

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QAbstractButton, QAbstractSpinBox, QApplication, QComboBox, QLineEdit, QSlider, QWidget

KEY_FOCUS = "keyfocus"     # "true" while a control holds the focus and the keyboard brought or uses it
_TYPES = ("QPushButton", "QToolButton", "QCheckBox", "QRadioButton", "QComboBox", "QSlider")
_SUBJECT = re.compile(r"\b(" + "|".join(_TYPES) + r")((?:\[[^\]]*\]|::?[A-Za-z-]+)+)(?=\s*[,{])")
_FOCUS = re.compile(r"(?<!:):focus(?![A-Za-z-])")
_KEY_REASONS = (Qt.TabFocusReason, Qt.BacktabFocusReason, Qt.ShortcutFocusReason)
# keys that say nothing about how the user works: the modifiers alone, and Escape, which a mouse
# user presses to shut a list
_QUIET_KEYS = (Qt.Key_Shift, Qt.Key_Control, Qt.Key_Alt, Qt.Key_Meta, Qt.Key_AltGr, Qt.Key_CapsLock, Qt.Key_Escape)
_SETTLE_LATE_MS = 350      # once more after a click, when a drawer's motion has moved what was under the pointer
_WINDOW_KINDS = (Qt.Popup, Qt.Dialog, Qt.Window, Qt.Sheet, Qt.Tool)
_HOVER_KINDS = (QAbstractButton, QComboBox, QSlider, QLineEdit, QAbstractSpinBox)    # what the theme lights under the pointer


def enabled() -> bool:
    """On, unless UVR6_REST_LOOK=off."""
    return os.environ.get("UVR6_REST_LOOK", "").strip().lower() != "off"


def keys_only(sheet: str) -> str:
    """The stylesheet with the focus look of buttons, check boxes, radio buttons, slider handles and
    option boxes tied to the ``keyfocus`` property instead of the bare focus. ``:focus`` becomes
    ``[keyfocus="true"]`` on the same selector: one attribute for one state, so every rule keeps the
    weight it had and the order of the theme's rules decides exactly as before."""
    if not enabled():
        return sheet

    def swap(match) -> str:
        kind, rest = match.group(1), match.group(2)
        if not _FOCUS.search(rest):
            return match.group(0)
        if kind == "QSlider" and "::" not in rest:
            return match.group(0)        # the slider's own frame rule, not a look
        return kind + f'[{KEY_FOCUS}="true"]' + _FOCUS.sub("", rest)

    return _SUBJECT.sub(swap, sheet)


def _is_control(widget) -> bool:
    return isinstance(widget, (QAbstractButton, QComboBox, QSlider))


def _typed_in(widget) -> bool:
    """A box one types in: a click into it shows the focus edge, because the caret is there."""
    return isinstance(widget, QComboBox) and widget.isEditable()


def focus_shown(widget: QWidget) -> bool:
    """Whether ``widget`` holds the focus and shows it (for a control that paints its own look)."""
    try:
        if not widget.hasFocus():
            return False
        return _watch is None or widget.property(KEY_FOCUS) == "true"
    except RuntimeError:
        return False


def _mark(widget: QWidget, shown: bool) -> None:
    current = widget.property(KEY_FOCUS) == "true"
    if current == shown:
        return
    widget.setProperty(KEY_FOCUS, "true" if shown else "false")
    if _is_control(widget):
        style = widget.style()
        style.unpolish(widget)
        style.polish(widget)
    QWidget.update(widget)    # the base method: an item view's update(index) hides it on some PySide6 versions


class _Watch(QObject):
    """One application wide event filter. It changes no event and takes none."""

    KINDS = frozenset((QEvent.FocusIn, QEvent.FocusOut, QEvent.KeyPress, QEvent.MouseButtonPress, QEvent.Enter, QEvent.HoverEnter,
                       QEvent.Hide, QEvent.Show, QEvent.MouseButtonRelease, QEvent.WindowDeactivate))

    def __init__(self, parent=None):
        super().__init__(parent)
        self.last_input = ""            # "keys" or "mouse": what the user touched last
        self._settle_due = False
        self._moved_by_hide = False     # the last focus loss was Qt moving on from a control being hidden
        self._late = QTimer(self)
        self._late.setSingleShot(True)
        self._late.setInterval(_SETTLE_LATE_MS)
        self._late.timeout.connect(self.settle)
        self.settled = 0                # how many stale hovers were taken away
        self._entered = None            # the control the pointer last entered, by Qt's word
        self._enter_check = QTimer(self)
        self._enter_check.setSingleShot(True)
        self._enter_check.setInterval(80)
        self._enter_check.timeout.connect(self._settle_quick)
        # the controls Qt told the pointer entered (by this filter's Enter), the only ones that can be
        # lit by a stale hover: a click's settle checks them, not every widget of every window (a full
        # walk costs about 15 ms a click on slow hardware).
        # The full walk still runs where an Enter may have gone unseen (the late check after a click,
        # another window taking over, a help hint, a window or a list opening or closing)
        self._hovered: dict = {}
        self._settle_full = False

    def _settle_quick(self) -> None:
        self.settle(full=False)

    # --- the focus look -------------------------------------------------------------------------
    def _focus_in(self, widget, reason) -> None:
        moved_by_hide, self._moved_by_hide = self._moved_by_hide, False
        if moved_by_hide:
            # Qt hands the focus on "as by Tab" when the focused control is hidden (a drawer shut
            # with a click on its bar, on macOS): no key was pressed
            shown = self.last_input == "keys"
        elif reason in _KEY_REASONS:
            shown = True
        elif reason == Qt.MouseFocusReason:
            shown = _typed_in(widget)     # a click into a box one types in: the caret is there
        else:       # a popup or a window gave it back, or the program set it: as the user last worked
            shown = self.last_input != "mouse"
        _mark(widget, shown)

    def _key(self, widget, event) -> None:
        if event.key() in _QUIET_KEYS:
            return
        self.last_input = "keys"
        if event.modifiers() & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier):
            return                      # a shortcut of the window, not a key for this control
        if widget is QApplication.focusWidget():
            _mark(widget, True)

    def _press(self) -> None:
        self.last_input = "mouse"
        focused = QApplication.focusWidget()
        if focused is not None and not _typed_in(focused) and focused.property(KEY_FOCUS) == "true":
            _mark(focused, False)

    # --- the hover look -------------------------------------------------------------------------
    def _settle_soon(self, full: bool = True) -> None:
        self._settle_full = self._settle_full or full
        if not self._settle_due:
            self._settle_due = True
            QTimer.singleShot(0, self._settle_due_now)

    def _settle_due_now(self) -> None:
        full, self._settle_full = self._settle_full, False
        self.settle(full=full)

    def settle(self, full: bool = True) -> None:
        """Tell every control that believes the pointer is on it, and is wrong, that it left: the
        pointer is somewhere else, or on a list or a menu that lies over the control. A held button
        nobody holds any more is let go as well. ``full``: every widget is checked, else only those
        this filter saw the pointer enter."""
        self._settle_due = False
        position = QCursor.pos()
        popup = QApplication.activePopupWidget()
        if popup is not None and not popup.isVisible():
            popup = None
        on_popup = popup is not None and popup.rect().contains(popup.mapFromGlobal(position))
        if QApplication.mouseButtons() != Qt.NoButton:
            return                      # a press or a drag is under way: its own release settles it
        entered = self._entered
        self._entered = None            # Qt's word holds for the check its Enter asked for, never longer
        spared = set()
        try:
            while entered is not None:
                spared.add(id(entered))
                entered = entered.parentWidget()
        except RuntimeError:
            pass
        if full:
            self._hovered.clear()
            candidates = QApplication.allWidgets()
        else:
            candidates = list(self._hovered.values())
        for widget in candidates:
            try:
                if not isinstance(widget, _HOVER_KINDS) or not widget.testAttribute(Qt.WA_UnderMouse):
                    self._hovered.pop(id(widget), None)
                    continue
                self._hovered[id(widget)] = widget      # still lit: checked again at the next settle
                if id(widget) in spared and widget.isVisible() and widget.underMouse() \
                        and not (on_popup and not _within(widget, popup)):
                    continue            # the control the pointer last entered (and those holding it), unless a list lies over it
                inside = widget.isVisible() and widget.rect().contains(widget.mapFromGlobal(position))
                if inside and on_popup and not _within(widget, popup):
                    inside = False      # the popup lies between the pointer and the control
                if inside:
                    continue
                QApplication.sendEvent(widget, QEvent(QEvent.Leave))
                if isinstance(widget, QAbstractButton) and widget.isDown():
                    widget.setDown(False)
                if widget.testAttribute(Qt.WA_UnderMouse):
                    # a sent Leave does not clear Qt's own mark, which the theme's hover look reads
                    # (on macOS a control can stay lit under a hint)
                    widget.setAttribute(Qt.WA_UnderMouse, False)
                    style = widget.style()
                    style.unpolish(widget)
                    style.polish(widget)
                QWidget.update(widget)    # the base method: an item view's update(index) hides it on some PySide6 versions
                self._hovered.pop(id(widget), None)
                self.settled += 1
            except RuntimeError:        # deleted meanwhile
                for key, kept in list(self._hovered.items()):
                    if kept is widget:
                        del self._hovered[key]
                continue

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        kind = event.type()
        if kind not in self.KINDS or not obj.isWidgetType():
            return False
        try:
            if kind == QEvent.Enter or kind == QEvent.HoverEnter:
                # the pointer "entered" a control: one it left may not have been told (a list or a menu
                # open over it, or a help hint that appeared on the Mac), so every
                # control is checked against where the pointer really is
                if isinstance(obj, _HOVER_KINDS):
                    self._entered = obj         # Qt just said the pointer is here: never taken away from it
                    self._hovered[id(obj)] = obj
                    # one check per pause of the pointer, not one per control crossed: a sweep over many
                    # controls costs one walk of the widgets every 80 ms at most (no stutter)
                    if QApplication.activePopupWidget() is not None:
                        self._settle_soon()
                    elif not self._enter_check.isActive():
                        self._enter_check.start()
            elif kind == QEvent.WindowDeactivate:
                if obj.isWindow():
                    self._entered = None
                    self._settle_soon()     # another window or app took over: no control here is under the pointer
            elif kind in (QEvent.Show, QEvent.Hide) and obj.isWindow() and obj.windowType() == Qt.ToolTip:
                # a help hint appeared or went: macOS may give the control the pointer left no Leave.
                # Every control is checked against the real pointer, the last entered one too
                self._entered = None
                self._settle_soon()
                self._late.start()
            elif kind == QEvent.FocusIn:
                self._focus_in(obj, event.reason())
            elif kind == QEvent.FocusOut:
                self._moved_by_hide = event.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason) and not obj.isVisible()
                if obj.property(KEY_FOCUS) == "true":
                    _mark(obj, False)
            elif kind == QEvent.MouseButtonRelease:
                # a click that moved or shut something under a still pointer (macOS sends no leave then):
                # the controls the pointer entered at once, every widget once the clicking has paused
                self._settle_soon(full=False)
                self._late.start()
            elif kind == QEvent.KeyPress:
                self._key(obj, event)
            elif kind == QEvent.MouseButtonPress:
                self._press()
            elif obj.isWindow() and obj.windowType() in _WINDOW_KINDS:
                self._settle_soon()     # a list, a menu or a window opened or closed
        except RuntimeError:            # a widget on its way out
            pass
        return False


def _within(widget: QWidget, popup: QWidget) -> bool:
    """``widget`` is the popup or lives in it (or in a popup opened from it)."""
    window = widget.window()
    return window is popup or window.windowType() == Qt.Popup


_watch: _Watch | None = None


def install(app: QApplication | None = None) -> "_Watch | None":
    """Start the watcher on the application, once."""
    global _watch
    app = app or QApplication.instance()
    if app is not None:
        from uvr6.ui import click_away

        click_away.install(app)                 # a click on empty space lets go of the focus (its own switch)
    if app is None or not enabled():
        return None
    if _watch is None:
        _watch = _Watch(app)
        from uvr6.ui import event_hub

        event_hub.install(_watch, _Watch.KINDS, app)
        from uvr6.ui import theme

        theme.lift_during_restyle(_watch)       # no click, key or pointer move happens inside a restyle
    return _watch


def watcher() -> "_Watch | None":
    return _watch


__all__ = ["KEY_FOCUS", "enabled", "keys_only", "focus_shown", "install", "watcher"]
