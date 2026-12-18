"""The owned windows follow the main window.

UVR opens its own secondary windows: the Settings Guide (with the Download
Center), the Help window, the Finished Results player, the Input Manager,
the model configuration and installer dialogs, the batch dialogs. With
"Keep UVR windows centered on the main window" on (the default) they open
centered on the main window, move with it when it is dragged, keeping
whatever offset the user gave them, and are kept on a screen: a window the
main window's move would push off the edge is brought back into the
screen's available area. Nothing happens while the main window stands
still, so a window the user drags elsewhere stays where it was put.

Only UVR's own windows are managed: an application event filter picks up
the top level windows whose class lives in uvr6.ui the first time they
show. The file and folder dialogs of the operating system are never
touched (a native dialog is not a QWidget of UVR's, and the Qt fallback
dialog is QFileDialog's, not UVR's).

With follow mode on the owned windows also stay above the main window:
each is a native transient child of the main window (the
platform keeps a transient child above its parent where it can, and
groups them), and when the main window is activated the owned windows are
raised again, queued and with ``raise_`` alone, so the main window keeps
the keyboard focus it was just given. Nothing is made always on top, and a
window the user put somewhere keeps its offset. A drag of the main window
is never fought: a move is only a move, and a raise waits for the drag to
settle (``is_moving``, which the main window's screen change waits on too).

On macOS an owned window is also attached to the main window as a native
child window (``NSWindow addChildWindow:ordered:``):
the window server then moves it with the main window in the same frame,
with no lag behind a drag, and keeps it above the main window whenever the
main window comes to the front. It is not made always on top: another
application's window still covers it, as it covers the main window. The
manager never moves an attached window itself (the system does), and it
detaches the window when it hides or when follow mode is turned off.
Anything the native call cannot do falls back to the portable behaviour.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import logging
import os
import sys
import time

from PySide6.QtCore import QAbstractNativeEventFilter, QEvent, QObject, QPoint, QRect, QSize, Qt, QTimer
from PySide6.QtWidgets import QApplication, QDialog, QMainWindow, QWidget

log = logging.getLogger(__name__)


def _is_cocoa() -> bool:
    """True when Qt draws through macOS itself, the only platform whose windows have an NSWindow behind them."""
    return QApplication.platformName() == "cocoa"


class NativeChildren:
    """macOS child windows through the Objective-C runtime (no extra dependency): ``attach`` makes
    a window move with its parent and stay above it, ``detach`` undoes it. Off macOS, or when the
    runtime cannot be reached, ``available`` is False and every call does nothing."""

    NS_WINDOW_ABOVE = 1

    def __init__(self) -> None:
        self._lib = None
        self.available = False
        if sys.platform != "darwin":
            return
        try:
            lib = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc") or "/usr/lib/libobjc.A.dylib")
            lib.sel_registerName.restype = ctypes.c_void_p
            lib.sel_registerName.argtypes = [ctypes.c_char_p]
            self._lib = lib
            self.available = True
        except Exception as e:  # noqa: BLE001 (any failure means the portable path)
            log.info("native child windows unavailable: %s", e)

    def _send(self, obj: int, selector: bytes, *args, restype=ctypes.c_void_p, argtypes=()):
        # a prototype per call: objc_msgSend must be called with the exact argument types (arm64)
        fn = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(("objc_msgSend", self._lib))
        return fn(obj, self._lib.sel_registerName(selector), *args)

    def _ns_window(self, widget: QWidget) -> int | None:
        # Only Qt's own macOS platform ("cocoa") hands out an NSView. Under "offscreen" or "minimal" winId() is a
        # plain number, and a message sent to it ends the whole process, which no except can catch (the first
        # test run on a Mac, 14 December 2026, stopped here with a segmentation fault).
        if not _is_cocoa():
            return None
        view = int(widget.winId())
        if not view:
            return None
        return self._send(view, b"window") or None

    def attach(self, parent: QWidget, child: QWidget) -> bool:
        if not self.available:
            return False
        try:
            parent_window, child_window = self._ns_window(parent), self._ns_window(child)
            if not parent_window or not child_window or parent_window == child_window:
                return False
            if self._send(child_window, b"parentWindow") != parent_window:
                self._send(parent_window, b"addChildWindow:ordered:", child_window, self.NS_WINDOW_ABOVE,
                           restype=None, argtypes=(ctypes.c_void_p, ctypes.c_long))
            return True
        except Exception as e:  # noqa: BLE001
            log.info("could not attach a child window: %s", e)
            self.available = False
            return False

    def detach(self, parent: QWidget, child: QWidget) -> None:
        if not self.available:
            return
        try:
            parent_window, child_window = self._ns_window(parent), self._ns_window(child)
            if parent_window and child_window and self._send(child_window, b"parentWindow") == parent_window:
                self._send(parent_window, b"removeChildWindow:", child_window, restype=None, argtypes=(ctypes.c_void_p,))
        except Exception as e:  # noqa: BLE001
            log.info("could not detach a child window: %s", e)

MANAGED_PREFIX = "uvr6.ui"
USUAL_SIZE_MS = 250    # a window's own size is read this long after its first show (it has grown into its content)
MOVE_SETTLE_MS = 150   # the main window counts as being dragged until its moves have been quiet this long
NATIVE_FOLLOW_SECONDS = 0.3   # a Qt move this soon after a WM_MOVING was already followed natively

WM_MOVING = 0x0216
SWP_NOSIZE, SWP_NOZORDER, SWP_NOACTIVATE, SWP_NOOWNERZORDER = 0x0001, 0x0004, 0x0010, 0x0200


class _Rect(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


class _Msg(ctypes.Structure):
    _fields_ = [("hwnd", ctypes.c_void_p), ("message", ctypes.c_uint), ("wParam", ctypes.c_size_t),
                ("lParam", ctypes.c_ssize_t), ("time", ctypes.c_ulong), ("pt_x", ctypes.c_long), ("pt_y", ctypes.c_long)]


class WindowsMoveFilter(QAbstractNativeEventFilter):
    """Windows only: sees WM_MOVING for a main window (a user's drag, before each move) and has its
    manager move the owned windows in the same step, so they do not trail behind.
    Every other message passes at the cost of one comparison.

    One filter for the whole application, installed once and kept for its life: each manager adds
    itself as a weak reference and the filter never touches a manager that is gone. A filter per
    manager, removed when the manager goes, can still be called for a manager already deleted,
    which is a hard crash."""

    def __init__(self, manager: "OwnedWindowManager | None" = None):
        super().__init__()
        self._managers: list = []
        if manager is not None:
            self.add(manager)

    def add(self, manager: "OwnedWindowManager") -> None:
        import weakref

        self._managers = [ref for ref in self._managers if ref() is not None]
        self._managers.append(weakref.ref(manager))

    @property
    def manager(self):
        for ref in self._managers:
            alive = ref()
            if alive is not None:
                return alive
        return None

    def nativeEventFilter(self, event_type, message):  # noqa: N802 (Qt name)
        try:
            if event_type != b"windows_generic_MSG" and bytes(event_type) != b"windows_generic_MSG":
                return False, 0
            msg = _Msg.from_address(int(message))
            if msg.message != WM_MOVING or not msg.hwnd:
                return False, 0
            hwnd = int(msg.hwnd)
            for ref in list(self._managers):
                manager = ref()
                if manager is None or not manager.alive():
                    continue
                if hwnd == manager.main_hwnd():
                    manager.native_moving(_Rect.from_address(int(msg.lParam)))
                    break
        except Exception:  # noqa: BLE001 (a move never breaks the event loop)
            pass
        return False, 0


_APP_FILTER: WindowsMoveFilter | None = None


def _app_move_filter(app) -> WindowsMoveFilter:
    """The application's one move filter, installed the first time a manager asks for it. It is taken
    out again when the last manager goes and when the application quits: a Python filter still
    installed while Qt tears the application down makes the process abort at exit."""
    global _APP_FILTER
    if _APP_FILTER is None:
        _APP_FILTER = WindowsMoveFilter()
        app.installNativeEventFilter(_APP_FILTER)
        app.aboutToQuit.connect(_drop_app_move_filter)
        import atexit

        atexit.register(_drop_app_move_filter)
    return _APP_FILTER


def _drop_app_move_filter() -> None:
    global _APP_FILTER
    native_filter, _APP_FILTER = _APP_FILTER, None
    if native_filter is None:
        return
    app = QApplication.instance()
    if app is not None:
        try:
            app.removeNativeEventFilter(native_filter)
        except RuntimeError:
            pass


def _manager_gone(manager) -> None:
    """A manager was destroyed: the filter forgets it, and goes when none is left."""
    manager._dead = True
    native_filter = _APP_FILTER
    if native_filter is None:
        return
    native_filter._managers = [ref for ref in native_filter._managers
                               if ref() is not None and ref() is not manager and not getattr(ref(), "_dead", False)]
    if not native_filter._managers:
        _drop_app_move_filter()

# The room a window may take on its screen: the screen's available geometry, which
# every window of UVR measures itself against. ``set_screen_override`` stands in another screen
# (the offscreen platform has one 800 x 800 screen and no way to change it).
_screen_override: QRect | None = None
SCREEN_MARGIN = 8     # pixels a window keeps clear of the available area's edges on each side


def set_screen_override(rect: QRect | None) -> None:
    """Pretend every screen's available area is ``rect`` (None: the real screens again)."""
    global _screen_override
    _screen_override = QRect(rect) if rect is not None else None


def screen_override() -> QRect | None:
    return QRect(_screen_override) if _screen_override is not None else None


def available_geometry(widget: QWidget | None = None) -> QRect:
    """The available area of the screen ``widget`` is on (the primary screen without one), in
    logical pixels: the desktop less the taskbar, the dock and the menu bar."""
    if _screen_override is not None:
        return QRect(_screen_override)
    screen = None
    if widget is not None:
        try:
            if not widget.isVisible() and widget.parentWidget() is not None:
                # a window that has not been shown yet answers with the primary screen: the screen
                # it will open on is its parent window's (which may be a secondary monitor of
                # another size)
                screen = widget.parentWidget().window().screen()
            else:
                screen = widget.screen()
        except RuntimeError:
            screen = None
    if screen is None:
        app = QApplication.instance()
        screen = app.primaryScreen() if app is not None else None
    if screen is None:
        return QRect(0, 0, 1280, 800)
    return screen.availableGeometry()


def frame_extra(window: QWidget) -> QSize:
    """What the window manager adds around a window (the title bar, the frame), in logical pixels:
    nothing until the window is shown and decorated, which is also when it matters."""
    if not window.isVisible():
        return QSize(0, 0)
    frame, inner = window.frameGeometry(), window.geometry()
    return QSize(max(0, frame.width() - inner.width()), max(0, frame.height() - inner.height()))


def room_for(window: QWidget) -> QSize:
    """The largest size the window itself (without its frame) may have on its screen."""
    area = available_geometry(window)
    extra = frame_extra(window)
    return QSize(max(200, area.width() - extra.width() - 2 * SCREEN_MARGIN),
                 max(200, area.height() - extra.height() - 2 * SCREEN_MARGIN))


def fit_minimum(window: QWidget, width: int, height: int) -> None:
    """A minimum size that never exceeds the screen: a secondary window designed for a desktop
    monitor keeps its minimum there and gives it up on a small notebook screen, where its pages
    scroll instead."""
    room = room_for(window)
    window.setMinimumSize(max(1, min(int(width), room.width())), max(1, min(int(height), room.height())))


def fit_size(window: QWidget, width: int, height: int) -> None:
    """Resize ``window`` to ``width`` x ``height``, or to what its screen has room for."""
    room = room_for(window)
    window.resize(max(1, min(int(width), room.width())), max(1, min(int(height), room.height())))


# The one geometry of every secondary surface: the Settings Guide's pages, the Help
# Guide's pages, the Input Manager, the Track dialog and the Finished Results share the main
# window's side margin and three quarters of it on top, and the two page lists share one width rule.
SIDEBAR_WIDTH = 240     # the least width of a page list, at scale 1.0
SIDEBAR_ROOM = 40       # what a page list adds to its longest row, at scale 1.0


def surface_margins() -> tuple[int, int]:
    """(side, top) in pixels at the current scale: ``margin`` at the sides, ``round(0.75 * margin)``
    on top (and at the bottom, where a surface ends)."""
    from uvr6.ui import theme

    side = theme.current().margin
    return side, int(round(0.75 * side))


_measuring_bar = None


def scroll_bar_width() -> int:
    """The width of a vertical scroll bar under the current stylesheet and scale: what a page
    reserves at its right while its own bar is hidden, so every page ends on one edge."""
    global _measuring_bar
    from PySide6.QtWidgets import QScrollBar

    if _measuring_bar is None:
        _measuring_bar = QScrollBar(Qt.Vertical)
    _measuring_bar.ensurePolished()
    return _measuring_bar.sizeHint().width()


def sidebar_width(nav) -> int:
    """The width of a window's page list: its longest row plus room, never narrower than the
    design width."""
    from uvr6.ui import theme

    return max(theme.pixel(SIDEBAR_WIDTH), nav.sizeHintForColumn(0) + theme.pixel(SIDEBAR_ROOM))


def is_uvr_window(widget: QWidget) -> bool:
    """A top level widget of UVR's own: its class is defined in uvr6.ui, never in Qt."""
    return type(widget).__module__.startswith(MANAGED_PREFIX)


class OwnedWindowManager(QObject):
    """One per main window. ``register`` adds a window by hand, the event filter adds the rest."""

    def __init__(self, main: QWidget, enabled: bool = True, install_later: bool = False):
        super().__init__(main)
        self.main = main
        self._enabled = bool(enabled)
        self._windows: list[QWidget] = []
        self._offsets: dict[int, QPoint] = {}      # a hidden window's last offset from the main window
        self._fresh: set[int] = set()              # windows just shown: a resize while they settle recenters them
        self._usual: dict[int, QSize] = {}         # the size each window opened with, before the user resized it
        self._placing = False                      # our own move in progress (not the user's)
        self._main_pos: QPoint = main.pos()
        # the main window is being dragged while this runs: it restarts on every move of the main
        # window, and a raise asked for meanwhile waits for it
        self._move_timer = QTimer(self)
        self._move_timer.setSingleShot(True)
        self._move_timer.setInterval(MOVE_SETTLE_MS)
        self._move_timer.timeout.connect(self._on_move_settled)
        self._raise_pending = False
        self._raises = 0                           # how many times the owned windows were raised
        self.native = NativeChildren()             # macOS: the system moves an attached window with the main one
        self._attached: set[int] = set()           # windows attached as native children right now
        self._native_followed_at = 0.0             # Windows: when WM_MOVING last moved the owned windows
        self._native_filter: WindowsMoveFilter | None = None
        self._main_hwnd = 0
        self.native_moves = 0                      # how many WM_MOVING steps moved the windows
        app = QApplication.instance()
        self._app_filter = app is not None
        self._installed = False
        if not install_later:
            self.install()

    def install(self) -> None:
        """Start watching. A main window installs the filter once it is built: the
        application wide filter would otherwise see every event of the window's own
        construction, for nothing."""
        if self._installed:
            return
        self._installed = True
        self._main_pos = self.main.pos()
        app = QApplication.instance()
        if sys.platform == "win32" and app is not None and not os.environ.get("UVR6_NO_MOVE_FILTER"):
            # the owned windows move in step with a drag of the main window (WM_MOVING)
            self._native_filter = _app_move_filter(app)
            self._native_filter.add(self)
            self.destroyed.connect(lambda _=None, m=self: _manager_gone(m))
        if self._app_filter and app is not None:
            app.installEventFilter(self)       # one filter sees the main window and every owned one
            from uvr6.ui import theme

            theme.lift_during_restyle(self)    # no window moves, shows or hides inside a restyle
            self.destroyed.connect(lambda _=None, f=self: theme.keep_during_restyle(f))
        else:
            self._app_filter = False
            self.main.installEventFilter(self)

    # --- the setting ---------------------------------------------------------------------------
    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        for window in list(self._windows):
            try:
                if self._enabled and window.isVisible():
                    self._attach(window)
                else:
                    self._detach(window)
            except RuntimeError:
                continue

    def _attach(self, window: QWidget) -> None:
        """A native child of the main window (macOS): moved by the system with it, kept above it."""
        if self._enabled and self.native.attach(self.main, window):
            self._attached.add(id(window))

    def _detach(self, window: QWidget) -> None:
        if id(window) in self._attached:
            self._attached.discard(id(window))
            self.native.detach(self.main, window)

    def is_attached(self, window: QWidget) -> bool:
        """True while ``window`` moves with the main window natively."""
        return id(window) in self._attached

    def is_enabled(self) -> bool:
        return self._enabled

    # --- the windows ---------------------------------------------------------------------------
    def register(self, window: QWidget) -> None:
        """Manage ``window`` (a top level widget of UVR's) from now on."""
        if window is self.main or window in self._windows:
            return
        self._windows.append(window)
        window.destroyed.connect(lambda _obj=None, w=window: self._forget(w))
        if not self._app_filter:
            window.installEventFilter(self)
        self.adopt(window)

    def adopt(self, window: QWidget) -> None:
        """Make ``window`` a native transient child of the main window, once both have their native
        handles (a window has one from its first show). Qt does this itself for a window built with
        the main window as its parent, this covers a parentless dialog of UVR's as well. The
        platform keeps a transient child above its parent where it can (Windows, X11) and groups
        them with the main window (macOS, which also needs the raise on activation)."""
        try:
            main_handle = self.main.windowHandle()
            handle = window.windowHandle()
        except RuntimeError:
            return
        if main_handle is None or handle is None or handle is main_handle:
            return
        if handle.transientParent() is not main_handle:
            handle.setTransientParent(main_handle)

    def is_moving(self) -> bool:
        """True while the main window is being dragged (a move of it was seen within MOVE_SETTLE_MS)."""
        return self._move_timer.isActive()

    def _release_owned_by(self, owner) -> None:
        """``owner`` hid: the windows opened over it stop following it (they stay above the main window)."""
        for other in list(self._windows):
            try:
                if other is not owner and getattr(other, "follow_owner", None) is owner:
                    other.follow_owner = None
            except RuntimeError:
                continue

    def raise_over(self, owner) -> None:
        """``owner`` came to the front: every visible window opened over it goes back above it, after
        this event (AutoMashup over Finished Results). Only ``raise_``: the
        owner keeps the focus it was given. Plain Qt, no native owner, so a window that is closed or
        destroyed later never leaves another pointing at it."""
        for other in list(self._windows):
            try:
                if other is not owner and getattr(other, "follow_owner", None) is owner and other.isVisible():
                    QTimer.singleShot(0, other.raise_)
            except RuntimeError:
                continue

    # --- Windows: in step with a drag ---------------------------------------------------------------
    def alive(self) -> bool:
        """False once this manager or its main window is gone (the move filter skips it then)."""
        if getattr(self, "_dead", False):
            return False
        try:
            self.main.isVisible()
            return True
        except RuntimeError:
            return False

    def main_hwnd(self) -> int:
        if not self._main_hwnd:
            try:
                self._main_hwnd = int(self.main.winId())
            except RuntimeError:
                return 0
        return self._main_hwnd

    def native_moving(self, target) -> None:
        """WM_MOVING: the main window is about to take ``target`` (a RECT in device pixels). Every
        visible owned window moves by the same amount now, in one deferred move, so it travels with
        the main window instead of a step behind it. Fails safe: any error leaves the step to the
        Qt follow and never raises."""
        if not self._enabled or sys.platform != "win32":
            return
        try:
            self._native_move_step(target)
        except Exception:  # noqa: BLE001
            self._native_followed_at = 0.0          # the Qt follow moves them
            log.debug("native move step failed, the Qt follow takes over", exc_info=True)

    def _native_move_step(self, target) -> None:
        user32 = ctypes.windll.user32
        here = _Rect()
        if not user32.GetWindowRect(ctypes.c_void_p(self.main_hwnd()), ctypes.byref(here)):
            return
        dx, dy = target.left - here.left, target.top - here.top
        if not dx and not dy:
            return
        windows = []
        for window in self._windows:
            try:
                if window.isVisible() and not window.isMinimized() and id(window) not in self._attached:
                    windows.append(int(window.winId()))
            except RuntimeError:
                continue
        if not windows:
            return
        user32.BeginDeferWindowPos.restype = ctypes.c_void_p
        user32.DeferWindowPos.restype = ctypes.c_void_p
        user32.DeferWindowPos.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                          ctypes.c_int, ctypes.c_int, ctypes.c_uint]
        deferred = user32.BeginDeferWindowPos(len(windows))
        flags = SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_NOOWNERZORDER
        for hwnd in windows:
            rect = _Rect()
            if not deferred or not user32.GetWindowRect(ctypes.c_void_p(hwnd), ctypes.byref(rect)):
                continue
            deferred = user32.DeferWindowPos(deferred, hwnd, None, rect.left + dx, rect.top + dy, 0, 0, flags)
        if not deferred or not user32.EndDeferWindowPos(ctypes.c_void_p(deferred)):
            return      # nothing was moved: the Qt follow does it
        # marked only once the windows really moved, so a failed step never skips the Qt follow
        self._native_followed_at = time.monotonic()
        self.native_moves += 1

    def _followed_natively(self) -> bool:
        return time.monotonic() - self._native_followed_at < NATIVE_FOLLOW_SECONDS

    def _on_move_settled(self) -> None:
        if self._native_followed_at and self._enabled:
            # the drag moved the windows natively: each is brought back onto a screen, as the Qt
            # follow does on every move
            self._native_followed_at = 0.0
            for window in list(self._windows):
                try:
                    if window.isVisible() and not window.isMinimized() and id(window) not in self._attached:
                        self._place(window, self.keep_on_screen(QRect(window.frameGeometry()), self.main).topLeft())
                except RuntimeError:
                    continue
        if self._raise_pending:
            self._raise_pending = False
            self.raise_owned()

    def raise_owned(self) -> None:
        """Every visible owned window above the main window, queued (after the event that activated
        the main window has been handled) and with ``raise_`` alone: the main window keeps the focus
        it was just given, nothing is activated. Not while the main window is being dragged: then
        once the drag settles."""
        if not self._enabled:
            return
        if self.is_moving():
            self._raise_pending = True
            return
        QTimer.singleShot(0, self._raise_owned_now)

    def _raise_owned_now(self) -> None:
        if not self._enabled:
            return
        try:
            if not self.main.isVisible() or self.main.isMinimized():
                return
        except RuntimeError:
            return
        raised = False
        for window in list(self._windows):
            try:
                if window.isVisible() and not window.isMinimized():
                    window.raise_()
                    raised = True
            except RuntimeError:
                continue
        if raised:
            self._raises += 1

    def raise_count(self) -> int:
        """How many times the owned windows were raised above the main window."""
        return self._raises

    def _forget(self, window: QWidget) -> None:
        if window in self._windows:
            self._windows.remove(window)
        self._offsets.pop(id(window), None)
        self._usual.pop(id(window), None)
        self._attached.discard(id(window))
        # ids are reused once a window is gone: a stale one here would keep a new dialog from being
        # fitted when it is dragged to another monitor
        self._fresh.discard(id(window))
        self.__dict__.get("_screen_watched", set()).discard(id(window))

    def windows(self) -> list[QWidget]:
        return list(self._windows)

    def manages(self, window: QWidget) -> bool:
        return window in self._windows

    @staticmethod
    def should_manage(widget: QWidget) -> bool:
        """A top level window of UVR's own: one of its dialogs, or one of its widgets that was made
        a window of a parent (the Help window, the Finished Results, the Input Manager). A control
        that is top level only because it has no parent yet is not a window, and a Qt dialog (the
        file dialogs) is not UVR's."""
        if not widget.isWindow() or not is_uvr_window(widget):
            return False
        if widget.windowType() not in (Qt.Window, Qt.Dialog, Qt.Tool):
            return False
        if isinstance(widget, (QDialog, QMainWindow)):
            return True
        return widget.parentWidget() is not None

    # --- placement ----------------------------------------------------------------------------
    def center_on_main(self, window: QWidget) -> None:
        """Center ``window`` on the main window, then keep it on the screen."""
        main_rect = self.main.frameGeometry()
        size = window.frameGeometry().size() if window.isVisible() else window.sizeHint()
        if not window.isVisible() and window.size().isValid() and window.size().width() > 0:
            size = window.size()
        top_left = main_rect.center() - QPoint(size.width() // 2, size.height() // 2)
        # never over the main window's title bar: its minimize, maximize and close buttons must
        # always be reachable. A window that centred would reach into the bar starts right below it
        bar_bottom = self.title_bar_bottom()
        if bar_bottom is not None and top_left.y() < bar_bottom:
            top_left.setY(bar_bottom)
        fitted = self.keep_on_screen(QRect(top_left, size), self.main)
        if bar_bottom is not None and fitted.top() < bar_bottom:
            # the screen has no room for all of it below the bar: the window gives up height (its pages
            # scroll) before it covers the bar, down to its own minimum and never below it
            extra = frame_extra(window)
            least = window.minimumHeight() + extra.height()
            room = fitted.bottom() + 1 - bar_bottom
            if room >= least:
                fitted = QRect(fitted.left(), bar_bottom, fitted.width(), room)
        if fitted.size() != size:
            # taller or wider than the screen: the window is shrunk to the screen first (the frame's
            # own margins taken off), and it is never asked to be smaller than its minimum
            extra = frame_extra(window)
            # a size UVR gave stays UVR's when it is shortened here (TextSizeFit): the next Text Size change
            # must still give the window its design size, not treat this one as the user's
            fit = getattr(window, "_fit", None)
            try:
                ours = callable(getattr(fit, "is_users", None)) and not fit.is_users()
            except (RuntimeError, AttributeError):
                ours = False
            window.resize(max(window.minimumWidth(), fitted.width() - extra.width()),
                          max(window.minimumHeight(), fitted.height() - extra.height()))
            if ours:
                fit._given = QSize(window.size())
                fit._left = QSize(window.size())
        self._place(window, fitted.topLeft())

    def title_bar_bottom(self) -> int | None:
        """The y where the main window's own title bar ends, None when it has none to keep free (no frame,
        full screen, minimized)."""
        try:
            if self.main.isMinimized() or self.main.isFullScreen():
                return None
            frame_top, inner_top = self.main.frameGeometry().top(), self.main.geometry().top()
        except RuntimeError:
            return None
        return inner_top if inner_top > frame_top else None

    def recenter_fresh(self) -> None:
        """Every open window still where UVR put it (centred, never moved by the user) centred on the main
        window again: the main window changed size (a Text Size change). The main window grows or
        shrinks from its top left corner, so a window centred on it at its old size would stand off
        its centre. A window the user moved stays where the user put it."""
        for window in list(self._windows):
            try:
                if id(window) in self._fresh and window.isVisible() and not (
                        window.isMinimized() or window.isMaximized() or window.isFullScreen()):
                    self.center_on_main(window)
            except RuntimeError:
                continue

    def _note_usual_size_later(self, window: QWidget) -> None:
        QTimer.singleShot(USUAL_SIZE_MS, lambda w=window: self._note_usual_size(w))

    def _note_usual_size(self, window: QWidget) -> None:
        """Remember the size ``window`` opened with, once, after it has settled."""
        try:
            if window in self._windows and id(window) not in self._usual and window.isVisible() \
                    and not (window.isMaximized() or window.isFullScreen()):
                self._usual[id(window)] = QSize(window.size())
        except RuntimeError:
            pass                        # the window is gone

    def forget_usual_sizes(self) -> None:
        """The interface scale changed: sizes in the old scale's pixels are read again."""
        self._usual.clear()
        for window in self._windows:
            try:
                if window.isVisible():
                    self._note_usual_size_later(window)
            except RuntimeError:
                continue

    def _place(self, window: QWidget, pos: QPoint) -> None:
        self._placing = True
        try:
            window.move(pos)
        finally:
            self._placing = False

    def keep_on_screen(self, rect: QRect, reference: QWidget | None = None) -> QRect:
        """The rect moved the least that puts it inside a screen: the screen it mostly sits on, or
        the reference window's screen when it sits on none."""
        if _screen_override is not None:
            area = QRect(_screen_override)
        else:
            screen = None
            app = QApplication.instance()
            if app is not None:
                screen = app.screenAt(rect.center())
                if screen is None and reference is not None:
                    screen = reference.screen()
                if screen is None:
                    screen = app.primaryScreen()
            if screen is None:
                return rect
            area = screen.availableGeometry()
        moved = QRect(rect)
        # a window taller or wider than the area is shrunk to it first, then kept inside
        if moved.width() > area.width():
            moved.setWidth(area.width())
        if moved.height() > area.height():
            moved.setHeight(area.height())
        if moved.right() > area.right():
            moved.moveRight(area.right())
        if moved.bottom() > area.bottom():
            moved.moveBottom(area.bottom())
        if moved.left() < area.left():
            moved.moveLeft(area.left())
        if moved.top() < area.top():
            moved.moveTop(area.top())
        return moved

    def _follow(self, delta: QPoint) -> None:
        """The main window moved by ``delta``: every visible owned window moves along, and stays on a screen."""
        if self._followed_natively():
            return      # Windows already moved them with this step of the drag (native_moving)
        for window in self._windows:
            if not window.isVisible() or window.isMinimized():
                continue
            if id(window) in self._attached:
                continue        # the system moved it with the main window, in the same frame
            rect = QRect(window.frameGeometry())
            rect.translate(delta)
            self._place(window, self.keep_on_screen(rect, self.main).topLeft())

    def fit_window(self, window: QWidget) -> None:
        """Shrink ``window`` to what its screen has room for, then keep it on that screen: the main
        window moved to a smaller monitor, or the screen's available area changed."""
        if not window.isVisible() or window.isMinimized() or window.isMaximized() or window.isFullScreen():
            return
        room = room_for(window)
        if window.width() > room.width() or window.height() > room.height():
            window.resize(min(window.width(), room.width()), min(window.height(), room.height()))
        self._place(window, self.keep_on_screen(QRect(window.frameGeometry()), self.main).topLeft())

    def fit_all(self) -> None:
        """Every visible owned window, after the main window changed screens."""
        for window in list(self._windows):
            try:
                self.fit_window(window)
            except RuntimeError:
                continue

    # --- events ------------------------------------------------------------------------------------
    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        kind = event.type()
        if obj is self.main:
            if kind == QEvent.Move:
                new_pos = self.main.pos()
                delta = new_pos - self._main_pos
                self._main_pos = new_pos
                if self.main.isVisible():
                    self._move_timer.start()     # a drag in progress, until the moves go quiet
                    if self._enabled and (delta.x() or delta.y()):
                        self._follow(delta)      # only the move: no layout, no fit, per move event
            elif kind == QEvent.Show:
                self._main_pos = self.main.pos()
            elif kind == QEvent.WindowActivate:
                # the main window came to the front (a click on it): the owned windows go back above
                # it, after this event, without taking the focus from it
                if self._enabled and self._windows:
                    self.raise_owned()
            return False
        if isinstance(obj, QWidget) and obj in self._windows:
            if kind == QEvent.Show:
                self.adopt(obj)
                offset = self._offsets.get(id(obj))
                if offset is None:
                    # the first show is centred on the main window whether or not the windows follow
                    # it afterwards: the system's default can put a window on another monitor
                    self._fresh.add(id(obj))
                    self.center_on_main(obj)
                    self._note_usual_size_later(obj)
                elif self._enabled and event.spontaneous():
                    # back from the taskbar: where it was
                    rect = QRect(self.main.pos() + offset, obj.frameGeometry().size())
                    self._place(obj, self.keep_on_screen(rect, self.main).topLeft())
                elif self._enabled:
                    # closed and opened again: centered on the main window at its usual size, not
                    # where and how large it was left
                    usual = self._usual.get(id(obj))
                    if usual is not None and not (obj.isMaximized() or obj.isFullScreen()):
                        usual = usual.expandedTo(obj.minimumSize())
                        if obj.size() != usual:
                            obj.resize(usual)
                    self._fresh.add(id(obj))
                    self.center_on_main(obj)
                if self._enabled:
                    # once it is placed and ordered in: a native child of the main window (macOS)
                    QTimer.singleShot(0, lambda w=obj: self._attach_if_shown(w))
                self._watch_screen(obj)
            elif kind == QEvent.Resize and id(obj) in self._fresh and obj.isVisible():
                self.center_on_main(obj)      # the window grew into its content after showing: still centered
            elif kind == QEvent.Move and not self._placing:
                self._fresh.discard(id(obj))  # the user took it somewhere: it settles there
            elif kind == QEvent.Hide:
                self._fresh.discard(id(obj))
                self._offsets[id(obj)] = obj.pos() - self.main.pos()
                self._detach(obj)
                # a window opened over it stops following it (AutoMashup when Finished Results closes)
                self._release_owned_by(obj)
            elif kind == QEvent.WindowActivate:
                self.raise_over(obj)
            return False
        if kind == QEvent.Show and isinstance(obj, QWidget) and obj not in self._windows and self.should_manage(obj):
            # a window of UVR's showing for the first time: managed from here on, and placed now
            if self._is_owned(obj):
                self.register(obj)
                self._fresh.add(id(obj))
                self.center_on_main(obj)
                self._note_usual_size_later(obj)
                if self._enabled:
                    QTimer.singleShot(0, lambda w=obj: self._attach_if_shown(w))
                self._watch_screen(obj)
        return False

    def _watch_screen(self, window: QWidget) -> None:
        """A window dragged to another monitor on its own is fitted to that monitor (its minimum was
        set for the screen it opened on)."""
        watched = self.__dict__.setdefault("_screen_watched", set())
        handle = window.windowHandle()
        if handle is None or id(window) in watched:
            return
        watched.add(id(window))
        handle.screenChanged.connect(lambda _screen, w=window: self._on_window_screen(w))

    def _on_window_screen(self, window: QWidget) -> None:
        try:
            if not window.isVisible():
                return
            if hasattr(window, "rescale"):
                window.rescale()          # the minimum follows the new screen first
            self.fit_window(window)
        except RuntimeError:
            pass

    def _attach_if_shown(self, window: QWidget) -> None:
        try:
            if window in self._windows and window.isVisible() and not window.isMinimized():
                self._attach(window)
        except RuntimeError:
            pass

    def _is_owned(self, widget: QWidget) -> bool:
        """A window that belongs to this main window: parented to it, directly or through another
        owned window, or a parentless dialog of UVR's (which has no other main window to belong to)."""
        parent = widget.parentWidget()
        while parent is not None:
            if parent is self.main or parent in self._windows:
                return True
            parent = parent.parentWidget()
        return widget.parentWidget() is None and isinstance(widget, QDialog)


def order_tabs(root: QWidget, tolerance: int = 10) -> list[QWidget]:
    """Put the keyboard's Tab order of everything under ``root`` in reading order: row by row from
    the top (controls whose tops are within ``tolerance`` pixels share a row), left to right within
    a row. Qt's own order is the order the controls were made in, which a grid that places its
    controls later, or a drawer filled per model, does not keep. Returns the chain.

    Only visible controls that take Tab are chained, each once: a composite with a focus proxy
    (a combo box or a spin box and its own line edit) counts through the control that owns the
    focus, never twice."""
    from PySide6.QtCore import QPoint

    chain = []
    for widget in root.findChildren(QWidget):
        try:
            if not widget.isVisible() or widget.window() is not root.window():
                continue
            if not (widget.focusPolicy() & Qt.TabFocus) or widget.focusProxy() is not None:
                continue
            if widget.focusPolicy() == Qt.NoFocus:
                continue
            origin = widget.mapTo(root, QPoint(0, 0))
        except RuntimeError:
            continue
        chain.append((origin.y(), origin.x(), widget))
    if len(chain) < 2:
        return [w for _y, _x, w in chain]
    chain.sort(key=lambda item: (item[0], item[1]))
    rows: list[list] = []
    for y, x, widget in chain:
        if rows and abs(rows[-1][0][0] - y) <= tolerance:
            rows[-1].append((y, x, widget))
        else:
            rows.append([(y, x, widget)])
    ordered = [w for row in rows for _y, _x, w in sorted(row, key=lambda item: item[1])]
    for first, second in zip(ordered, ordered[1:]):
        QWidget.setTabOrder(first, second)
    return ordered


def _remove_filter(app, native_filter) -> None:
    try:
        app.removeNativeEventFilter(native_filter)
    except RuntimeError:
        pass


__all__ = ["OwnedWindowManager", "is_uvr_window", "available_geometry", "room_for", "frame_extra", "fit_minimum",
           "order_tabs", "surface_margins", "sidebar_width", "scroll_bar_width", "SIDEBAR_WIDTH", "SIDEBAR_ROOM",
           "fit_size", "set_screen_override", "screen_override", "SCREEN_MARGIN", "MOVE_SETTLE_MS"]
