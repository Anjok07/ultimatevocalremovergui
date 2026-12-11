"""The accessibility layer.

What a screen reader or a keyboard only user needs that Qt's standard widgets do not give by
themselves, in one place and without a widget of its own:

- ``SHORTCUTS``: the keyboard shortcuts of the main actions, one table. The main window makes a
  QShortcut per row, the Help Hint of the control shows the keys, and the Keyboard Shortcuts
  topic of the Help Guide lists them.
- ``announce``: a polite screen reader announcement (``QAccessibleAnnouncementEvent``, Qt 6.8 and
  newer, nothing on an older Qt) for what happens off the focused control: the run's start, its
  quarters, its end, an error, a stop, a Settings Guide status message. A setting switches the
  announcements off (``is_screen_reader_announcements``). The last announcements are kept so a
  bug report can say what was spoken.
- ``EnterActivatesButtons``: Enter on a focused push button clicks it. Qt does that only inside a
  QDialog (and the Settings Guide turns the auto default buttons off on purpose), Windows and
  macOS users and every screen reader expect it everywhere. One application wide filter, push
  buttons and tool buttons only (never a check box, a box or a field), enabled buttons only, and
  never a button that handles Enter itself (``handles_enter_key``, the menu buttons that open
  with the keyboard on their first control). Everything else passes through untouched.
- ``FocusReturn``: when a secondary window of UVR's (the Settings Guide, the Help Guide, the Input
  Manager, the Finished Results) closes, the control that opened it gets the keyboard back, so a
  screen reader user lands where they left instead of on the first control of the window.

The accessible names and descriptions of the controls come from the help registry through
``HoverHint`` (``uvr6.ui.widgets.common``): a control with a help topic describes itself with the
topic's simple text, and names itself with the topic's title when nothing else names it.
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QApplication, QPushButton, QToolButton, QWidget

from uvr6.ui.i18n import tr_noop

log = logging.getLogger(__name__)


# --- the keyboard shortcuts of the main actions ---------------------------------------------------
@dataclass(frozen=True)
class Shortcut:
    keys: str        # the portable key sequence ("Ctrl+Return"): Qt shows Cmd on macOS by itself
    action: str      # what it does, a slug the main window maps to a slot
    title: str       # English, translated where shown
    topic: str = ""  # the help topic of the control it drives, whose Help Hint names the keys


SHORTCUTS: tuple[Shortcut, ...] = (
    Shortcut("F1", "context_help", tr_noop("Help for the focused control"), "help_guide"),
    Shortcut("Ctrl+Return", "start", tr_noop("Start Processing"), "start_processing"),
    Shortcut("Ctrl+.", "stop", tr_noop("Stop Processing"), "stop"),
    Shortcut("Ctrl+O", "select_input", tr_noop("Select Input"), "select_input"),
    Shortcut("Ctrl+Shift+O", "select_output", tr_noop("Select Output"), "select_output"),
    Shortcut("Ctrl+I", "input_manager", tr_noop("Input Manager"), "input_manager"),
    Shortcut("Ctrl+R", "results", tr_noop("Finished Results"), "finished_results"),
    Shortcut("Ctrl+,", "settings", tr_noop("Settings Guide"), "settings_guide"),
    Shortcut("Ctrl+D", "download_center", tr_noop("Download Center"), "download_center"),
    Shortcut("Ctrl+1", "workflow_separation", tr_noop("Separation workflow"), "workflows"),
    Shortcut("Ctrl+2", "workflow_ensemble", tr_noop("Ensemble workflow"), "workflows"),
    Shortcut("Ctrl+3", "workflow_tools", tr_noop("Audio Tools workflow"), "workflows"),
    Shortcut("Ctrl+Shift+A", "advanced", tr_noop("Open or close the Advanced Controls"), "advanced_controls"),
    Shortcut("Ctrl+/", "shortcuts", tr_noop("Keyboard Shortcuts"), "keyboard_shortcuts"),
)


def shortcut_for(action: str) -> Shortcut | None:
    for s in SHORTCUTS:
        if s.action == action:
            return s
    return None


def shortcut_keys(action: str) -> str:
    """The portable key text of an action ("" when it has none)."""
    s = shortcut_for(action)
    return s.keys if s is not None else ""


def native_keys(keys: str) -> str:
    """The keys as the platform writes them (Ctrl+Return here, the command glyph on macOS)."""
    if not keys:
        return ""
    # off the Mac the native text is the portable text put through the translator: with Qt's own catalog
    # loaded Spanish would read "Control+Intro", and the help texts write the keys as
    # they are printed on the keyboard
    import sys

    form = QKeySequence.NativeText if sys.platform == "darwin" else QKeySequence.PortableText
    return QKeySequence(keys).toString(form)


# --- announcements --------------------------------------------------------------------------------
_announcements_enabled = True
_recent: deque = deque(maxlen=32)     # the last announcements asked for (text), spoken or not
_spoken_count = 0


def set_announcements_enabled(enabled: bool) -> None:
    global _announcements_enabled
    _announcements_enabled = bool(enabled)


def announcements_enabled() -> bool:
    return _announcements_enabled


def supports_announcements() -> bool:
    """Whether this Qt has the announcement event (6.8 and newer)."""
    try:
        from PySide6.QtGui import QAccessibleAnnouncementEvent  # noqa: F401
    except ImportError:
        return False
    return True


def announce(widget: QWidget | None, text: str) -> bool:
    """Say ``text`` through the screen reader, politely (no focus move, no system sound), from
    ``widget`` (the window or the control the news is about). Returns True when an event went out.
    Nothing is said with the announcements off, without a widget, or on a Qt before 6.8."""
    global _spoken_count
    text = (text or "").strip()
    if not text or widget is None or not _announcements_enabled:
        return False
    _recent.append(text)
    try:
        from PySide6.QtGui import QAccessible, QAccessibleAnnouncementEvent
    except ImportError:
        return False
    try:
        event = QAccessibleAnnouncementEvent(widget, text)
        QAccessible.updateAccessibility(event)
    except RuntimeError:        # the widget is gone
        return False
    _spoken_count += 1
    log.debug("announced: %s", text)
    return True


def recent_announcements() -> list[str]:
    """The last announcements asked for, oldest first (for a bug report)."""
    return list(_recent)


def spoken_count() -> int:
    return _spoken_count


def clear_announcements() -> None:
    _recent.clear()


# --- Enter on a focused button --------------------------------------------------------------------
class EnterActivatesButtons(QObject):
    """One application wide event filter: Enter or Return on a focused, enabled push button or tool
    button clicks it. Every other key, and every other widget, passes through.

    It also keeps a mouse click from taking the keyboard focus to a button: a button reaches the
    focus with Tab, but a click leaves the focus where it was, so a clicked button never keeps its
    focus frame lit. Windows itself shows a focus cue only once the keyboard is used."""

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() == QEvent.MouseButtonPress:
            try:
                if isinstance(obj, (QPushButton, QToolButton)) and obj.focusPolicy() == Qt.StrongFocus:
                    obj.setFocusPolicy(Qt.TabFocus)
            except RuntimeError:
                pass
            return False
        if event.type() != QEvent.KeyPress:
            return False
        try:
            if event.key() not in (Qt.Key_Return, Qt.Key_Enter) or event.isAutoRepeat():
                return False
            if event.modifiers() & ~Qt.KeypadModifier:
                return False
            if not isinstance(obj, (QPushButton, QToolButton)) or not obj.isEnabled() or not obj.hasFocus():
                return False
            if getattr(obj, "handles_enter_key", False):
                return False        # a button with its own Enter (a menu button opens on the keyboard): its key
            obj.click()
        except RuntimeError:
            return False
        return True


_enter_filter: EnterActivatesButtons | None = None


def install_enter_activation(app: QApplication | None = None) -> EnterActivatesButtons | None:
    """Install the Enter filter on the application, once."""
    global _enter_filter
    app = app or QApplication.instance()
    if app is None:
        return None
    if _enter_filter is None:
        _enter_filter = EnterActivatesButtons(app)
        from uvr6.ui import event_hub

        event_hub.install(_enter_filter, (QEvent.MouseButtonPress, QEvent.KeyPress), app)
        from uvr6.ui import theme

        theme.lift_during_restyle(_enter_filter)     # it acts on key presses only
    return _enter_filter


def enter_activation_installed() -> bool:
    return _enter_filter is not None


# --- the focus comes back to the opener -----------------------------------------------------------
class FocusReturn(QObject):
    """Remembers which control of the main window opened a secondary window, and gives it the
    keyboard back when that window hides, when the main window still holds no other focus."""

    def __init__(self, main: QWidget):
        super().__init__(main)
        self.main = main
        self._origins: dict[int, QWidget] = {}
        self._watched: set[int] = set()
        self.returns = 0           # how many times the focus was given back

    def opening(self, window: QWidget) -> None:
        """Called right before a secondary window is shown: the focused control of the main window
        (if the keyboard is there) is where the focus will come back to."""
        if window is None:
            return
        if id(window) not in self._watched:
            self._watched.add(id(window))
            window.installEventFilter(self)
            window.destroyed.connect(lambda _obj=None, key=id(window): self._forget(key))
        focused = QApplication.focusWidget()
        if focused is not None and focused.window() is self.main and focused is not self.main:
            self._origins[id(window)] = focused

    def _forget(self, key: int) -> None:
        self._origins.pop(key, None)
        self._watched.discard(key)

    def origin_of(self, window: QWidget) -> QWidget | None:
        return self._origins.get(id(window))

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Hide:
            origin = self._origins.pop(id(obj), None)
            if origin is not None:
                QTimer.singleShot(0, lambda: self._restore(origin))
        return False

    def _restore(self, origin: QWidget) -> None:
        try:
            if not origin.isVisible() or not origin.isEnabled():
                return
            active = QApplication.activeWindow()
            if active is not None and active is not self.main:
                return          # another window of UVR's is in front: its focus is its own
            current = self.main.focusWidget()
            if current is not None and current is not origin:
                return          # the user moved on meanwhile
            origin.setFocus(Qt.OtherFocusReason)
            self.returns += 1
        except RuntimeError:
            pass


__all__ = ["Shortcut", "SHORTCUTS", "shortcut_for", "shortcut_keys", "native_keys", "announce",
           "set_announcements_enabled", "announcements_enabled", "supports_announcements", "recent_announcements",
           "spoken_count", "clear_announcements", "EnterActivatesButtons", "install_enter_activation",
           "enter_activation_installed", "FocusReturn"]
