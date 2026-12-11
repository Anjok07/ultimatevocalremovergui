"""Windows title bars in the theme's colours, so a window looks as good on Windows as
it does on Mac. macOS draws a dark window's title bar dark. Windows draws it light unless the app asks,
so every UVR window asks the Desktop Window Manager for the dark caption, in every theme
(ALWAYS_DARK), and for rounded corners where Windows 11 has them (Windows 10 ignores that).

Only the frame Windows draws changes: nothing inside a window, no size. Every call is guarded: on another
platform, an older Windows or any failure it does nothing.
"""
from __future__ import annotations

import sys

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QApplication, QWidget

DWMWA_USE_IMMERSIVE_DARK_MODE = 20          # Windows 10 20H1 and later, Windows 11
DWMWA_USE_IMMERSIVE_DARK_MODE_OLD = 19      # Windows 10 1809 to 1909
DWMWA_WINDOW_CORNER_PREFERENCE = 33         # Windows 11
DWMWCP_ROUND = 2

_SKIPPED = (Qt.Popup, Qt.ToolTip, Qt.SplashScreen)


# Every window's title bar is dark in every theme, the light family too.
# False gives each theme a title bar of its own lightness.
ALWAYS_DARK = True


def _dark() -> bool:
    if ALWAYS_DARK:
        return True
    try:
        from uvr6.ui import theme

        return bool(theme.current().is_dark)
    except Exception:  # noqa: BLE001
        return True


def style_window(widget: QWidget) -> bool:
    """Ask Windows for the theme's caption and rounded corners on ``widget``'s window. True if it took."""
    if sys.platform != "win32" or widget is None or not widget.isWindow():
        return False
    if widget.windowType() in _SKIPPED or QApplication.platformName() not in ("windows",):
        return False
    try:
        import ctypes
        from ctypes import wintypes

        hwnd = wintypes.HWND(int(widget.winId()))
        dwm = ctypes.windll.dwmapi
        on = ctypes.c_int(1 if _dark() else 0)
        ok = dwm.DwmSetWindowAttribute(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, ctypes.byref(on), ctypes.sizeof(on)) == 0
        if not ok:
            ok = dwm.DwmSetWindowAttribute(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE_OLD, ctypes.byref(on), ctypes.sizeof(on)) == 0
        corner = ctypes.c_int(DWMWCP_ROUND)
        dwm.DwmSetWindowAttribute(hwnd, DWMWA_WINDOW_CORNER_PREFERENCE, ctypes.byref(corner), ctypes.sizeof(corner))
        return ok
    except Exception:  # noqa: BLE001
        return False


# Qt 6.11 sets the caption to the palette's own lightness when it handles
# the application palette change, which is posted after the theme's switch and so after restyle_all
# has asked for dark. The windows ask again when that event reaches them, after Qt's own reset.
_RESTYLE_ON = (QEvent.Show, QEvent.ApplicationPaletteChange)


class _Frames(QObject):
    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        kind = event.type()
        if kind in _RESTYLE_ON and obj.isWidgetType() and obj.isWindow():
            if kind == QEvent.Show or obj.isVisible():     # a hidden window is asked when it shows
                style_window(obj)
        return False


_installed: _Frames | None = None


def restyle_all() -> None:
    """Every open window again (the theme changed between dark and light)."""
    for widget in QApplication.topLevelWidgets():
        if widget.isVisible():
            style_window(widget)


def install() -> None:
    """Once, for the whole application (Windows only)."""
    global _installed
    app = QApplication.instance()
    if app is None or _installed is not None or sys.platform != "win32":
        return
    _installed = _Frames(app)
    from uvr6.ui import event_hub

    event_hub.install(_installed, _RESTYLE_ON, app)
    try:
        from uvr6.ui import theme

        theme.notifier.changed.connect(restyle_all)
    except Exception:  # noqa: BLE001
        pass
