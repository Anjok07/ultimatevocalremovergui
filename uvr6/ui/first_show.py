"""The main window's first show, whole.

The splash screen must not go away until milliseconds before the main window opens. A window shown plainly
is on the screen for a few tenths of a second before its first picture is whole (an empty frame, then the rows
in pieces), and on a slow computer the splash can be gone before the window has a picture.

On Windows the window is shown cloaked (the desktop composes it but does not show it), drawn whole, and only
then uncloaked: it appears complete in one frame. The splash process counts a cloaked window as not up yet
(uvr6/ui/splash_window.py), and the start says "ready" after the uncloak, so the splash fades over a finished
window. Anywhere else, and with UVR6_SHOW_WHOLE=off, the window is shown plainly.
"""
from __future__ import annotations

import logging
import os
import sys
import time

log = logging.getLogger(__name__)

DWMWA_CLOAK = 13
LIMIT_S = 4.0           # the window is never kept back longer than this, whatever its first picture does
BANNER_WAIT_S = 0.5     # for the graphics card banner's first frame


def wanted() -> bool:
    if sys.platform != "win32" or os.environ.get("UVR6_SHOW_WHOLE", "").strip().lower() == "off":
        return False
    return os.environ.get("QT_QPA_PLATFORM", "").split(":")[0] in ("", "windows")


def cloak(window, on: bool) -> bool:
    """Cloak or uncloak a top level window. False where that cannot be done (the window then shows plainly)."""
    try:
        import ctypes
        from ctypes import wintypes

        hwnd = int(window.winId())
        value = ctypes.c_int(1 if on else 0)
        dwmapi = ctypes.windll.dwmapi
        dwmapi.DwmSetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        dwmapi.DwmSetWindowAttribute.restype = ctypes.c_long
        return dwmapi.DwmSetWindowAttribute(wintypes.HWND(hwnd), DWMWA_CLOAK, ctypes.byref(value), 4) == 0
    except Exception:  # noqa: BLE001 (no cloak is never a reason not to start)
        log.debug("the window could not be cloaked", exc_info=True)
        return False


def show_whole(app, window, limit_s: float = LIMIT_S) -> float:
    """Show ``window`` so that the first thing on the screen is its whole picture. Returns the seconds between
    the show and the picture being whole (0.0 where the window was shown plainly)."""
    if not wanted() or not cloak(window, True):
        window.show()
        return 0.0
    began = time.perf_counter()
    drawn = banner = None
    quiet = None
    try:
        from PySide6.QtCore import QEventLoop, QTimer

        # no key or click is handed out while the window cannot be seen: Ctrl+O in that half second would open a
        # file dialog owned by a cloaked window, as invisible as its owner, and this function would never return.
        # They wait for the event loop proper. And whatever does block in here, the cloak comes off on a timer
        quiet = QEventLoop.ExcludeUserInputEvents
        QTimer.singleShot(int((limit_s + 1.0) * 1000), lambda: cloak(window, False))
    except Exception:  # noqa: BLE001
        log.debug("the first show runs without its two guards", exc_info=True)

    def turn():
        if quiet is None:
            app.processEvents()
        else:
            app.processEvents(quiet)

    try:
        window.show()
        cloak(window, True)             # again, should the show have made the window anew
        # the show's own work (the polish, the layouts, what its show events put off by a turn of the event
        # loop), then the picture, twice: the first picture's layout can ask for a second
        for _ in range(2):
            turn()
            window.repaint()
            if time.perf_counter() - began > limit_s:
                break
        turn()
        drawn = time.perf_counter() - began
        # the banner's lines are drawn by the graphics card on a thread of their own: their first frame
        gpu = getattr(getattr(window, "banner", None), "_gpu", None)
        if gpu is not None:
            end = min(began + limit_s, time.perf_counter() + BANNER_WAIT_S)
            while not getattr(gpu, "_seen_first", True) and time.perf_counter() < end:
                turn()
                time.sleep(0.004)
            banner = bool(getattr(gpu, "_seen_first", True))
    except Exception:  # noqa: BLE001 (the window is shown whatever happened)
        log.exception("the window's first picture could not be drawn before it was shown")
    finally:
        if not cloak(window, False):
            log.warning("the window's cloak did not come off at the first try, the timer takes it off")
    took = time.perf_counter() - began
    log.info("the window was shown whole, %.0f ms after its show (drawn in %.0f ms, the banner's first frame %s)",
             took * 1000, (drawn or 0.0) * 1000, {None: "not waited for", True: "seen", False: "not seen in time"}[banner])
    return took
