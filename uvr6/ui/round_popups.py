"""No sharp corners on the windows that pop up: the right-click menus and the help hints are rounded.

A menu and a help hint are windows of their own: a rounded border in the stylesheet alone leaves the
window's square corners showing outside the curve (a square of colour on macOS).
So each one gets a transparent window background, the stylesheet paints the rounded box
(``theme.stylesheet``, the radius of the buttons and fields), the system's square drop shadow is turned
off (popup_motion), and on Windows 11 the window manager is asked for its own rounded corners as well.

Lists that hang from their box (popup_motion) are not handled here: their joined edge stays square.
"""
from __future__ import annotations

import sys

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QApplication, QMenu, QWidget


def is_round_popup(widget) -> bool:
    """A right-click or button menu, or a help hint (Qt's QTipLabel)."""
    if not isinstance(widget, QWidget):
        return False
    if isinstance(widget, QMenu):
        return True
    return widget.metaObject().className() == "QTipLabel"


def prepare(widget: QWidget) -> None:
    """Before the window exists: a transparent background. The square system shadow is turned off by
    popup_motion before a menu's first show (its before_show): changing a window's flags here, while
    the menu is being shown, hides and rebuilds it mid-show and loses its place under its button."""
    widget.setAttribute(Qt.WA_TranslucentBackground, True)
    # Windows keeps a window's see-through pixels while its opacity fades only when the window is
    # frameless (Qt then blends per pixel, else the clear corners turn black: the dark corner pixels of
    # the hints and per-click menus). A popup or a hint has no frame to
    # lose. Only while it is still hidden, in one call that keeps its other flags.
    flags = widget.windowFlags()
    if not widget.isVisible() and not flags & Qt.FramelessWindowHint:
        widget.setWindowFlags(flags | Qt.FramelessWindowHint)


def _round_on_windows(widget: QWidget) -> None:
    if sys.platform != "win32" or QApplication.platformName() != "windows":
        return
    try:
        import ctypes
        from ctypes import wintypes

        corner = ctypes.c_int(3)        # DWMWCP_ROUNDSMALL: the small radius Windows 11 gives menus
        ctypes.windll.dwmapi.DwmSetWindowAttribute(wintypes.HWND(int(widget.winId())), 33,
                                                   ctypes.byref(corner), ctypes.sizeof(corner))
    except Exception:  # noqa: BLE001
        pass


CS_DROPSHADOW = 0x00020000
GCL_STYLE = -26


def clear_class_shadow(widget: QWidget) -> bool:
    """Windows only: take the system drop shadow off the window class of ``widget``'s native window
    (Qt's popup and tooltip classes), so every menu and help hint made from then on has none and its
    round corners show no square shadow. No window flag changes (that would hide a menu mid-show). True when
    the class had the shadow and lost it."""
    if sys.platform != "win32" or QApplication.platformName() != "windows":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        user32.GetClassLongPtrW.restype = ctypes.c_size_t
        user32.GetClassLongPtrW.argtypes = (wintypes.HWND, ctypes.c_int)
        user32.SetClassLongPtrW.restype = ctypes.c_size_t
        user32.SetClassLongPtrW.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_size_t)
        hwnd = wintypes.HWND(int(widget.winId()))
        style = user32.GetClassLongPtrW(hwnd, GCL_STYLE)
        if style & CS_DROPSHADOW:
            user32.SetClassLongPtrW(hwnd, GCL_STYLE, style & ~CS_DROPSHADOW)
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _clear_shadows_once() -> None:
    """At start, before any menu or help hint shows: one hidden menu and one hidden hint window make
    Qt register its popup and tooltip window classes, whose shadow is then cleared."""
    from PySide6.QtWidgets import QLabel

    for widget in (QMenu(), QLabel(None, Qt.ToolTip)):
        try:
            clear_class_shadow(widget)
        finally:
            widget.deleteLater()


class _Rounder(QObject):
    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        kind = event.type()
        if kind == QEvent.Polish and is_round_popup(obj):
            prepare(obj)
        elif kind == QEvent.Show and is_round_popup(obj):
            _round_on_windows(obj)
            clear_class_shadow(obj)         # a class made after the start loses its shadow too
        return False


_installed: _Rounder | None = None


def install() -> None:
    """Once, for the whole application."""
    global _installed
    app = QApplication.instance()
    if app is None or _installed is not None:
        return
    _installed = _Rounder(app)
    from uvr6.ui import event_hub

    event_hub.install(_installed, (QEvent.Polish, QEvent.Show), app)
    _clear_shadows_once()
