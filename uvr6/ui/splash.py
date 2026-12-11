"""The splash screen, and torch loaded behind it.

Importing torch holds Python's lock for about 0.3 s at a time while its C library starts. Done on
a worker after the window shows, it would make the first menu opened in the first
seconds stutter. Torch is loaded behind a splash screen instead, the way UVR5 shows one
while it starts: the window appears once torch is in, and nothing it does later waits on it.

On Windows the splash is a window in a process of its own (``uvr6/ui/splash_window.py``: the logo
over moving waves and a load bar that follows the steps of the start), the same in the installed
build and the dev build. The plain splash screen in this module (``show_splash``, UVR5's: the logo
on the theme's dark banner field, nothing else) is what a start shows where no splash process
runs: macOS, Linux and a start with no screen. Only one of the two ever shows.

A torch that fails to import never stops the start (the device probe reports it), and a
very slow disk cannot keep the splash up forever (``WAIT_LIMIT_S``)."""
from __future__ import annotations

import logging
import threading
import time

log = logging.getLogger(__name__)

SPLASH_SIZE = (384, 245)     # UVR5's splash.bmp, in logical pixels
LOGO_SHARE = 0.78            # the logo's width as a share of the splash's width
WAIT_LIMIT_S = 120.0         # the window shows after this even if torch is still loading


class TorchLoader:
    """Imports torch (with UVR6's own settings for it) on a plain thread, once."""

    def __init__(self) -> None:
        self.error: BaseException | None = None
        self.seconds = 0.0
        self._thread = threading.Thread(target=self._run, name="uvr6-torch-import", daemon=True)

    def start(self) -> "TorchLoader":
        self._thread.start()
        return self

    def _run(self) -> None:
        began = time.perf_counter()
        try:
            from uvr6.inference import device

            device._torch()          # imports torch and applies the AMD build's settings
        except BaseException as e:  # noqa: BLE001 (a broken torch is reported by the device probe)
            self.error = e
        self.seconds = time.perf_counter() - began

    def is_done(self) -> bool:
        return not self._thread.is_alive()

    def wait(self, pump, limit: float = WAIT_LIMIT_S, step: float = 0.02) -> bool:
        """Waits for the import, calling ``pump`` (the event loop's processEvents) between short
        waits so the splash stays drawn. True when torch finished within ``limit`` seconds."""
        end = time.perf_counter() + limit
        while self._thread.is_alive() and time.perf_counter() < end:
            pump()
            self._thread.join(step)
        if self.error is not None:
            log.warning("torch did not load behind the splash screen: %s", self.error)
        elif self.is_done():
            log.info("torch loaded behind the splash screen in %.2f s", self.seconds)
        else:
            log.warning("torch still loading after %.0f s, the window shows anyway", limit)
        return self.is_done()


def field_colour(theme_name: str | None = None) -> str:
    """The banner field of the theme the user chose (the splash shows before the theme is applied).
    An unknown name is the theme the application would fall back to."""
    from uvr6.ui import theme

    chosen = theme.THEMES.get(theme_name or "") or theme.THEMES[theme.DEFAULT_THEME]
    return chosen.banner_bg


def splash_pixmap(dpr: float = 1.0, theme_name: str | None = None):
    """The splash picture: the UVR6 logo centred on the chosen theme's banner field."""
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QColor, QImage, QPainter, QPixmap

    from uvr6.ui import theme

    w, h = SPLASH_SIZE
    pixmap = QPixmap(round(w * dpr), round(h * dpr))
    pixmap.setDevicePixelRatio(dpr)
    pixmap.fill(QColor(field_colour(theme_name)))
    logo = QImage(str(theme.RESOURCES / "img" / "uvr6_logo.png"))
    if not logo.isNull():
        # the logo in the chosen theme's colours, as the banner draws it: on the light family's pale
        # field the white wordmark as drawn would not show
        from uvr6.ui.splash_window import splash_glyph_lift
        from uvr6.ui.widgets.banner import BannerWidget

        chosen = theme.THEMES.get(theme_name or "") or theme.THEMES[theme.DEFAULT_THEME]
        logo = BannerWidget.themed_logo(QPixmap.fromImage(logo), chosen.banner_logo_ink, chosen.banner_subtitle_ink,
                                        chosen.banner_mark_hue, float(chosen.banner_six_lift),
                                        splash_glyph_lift(chosen)).toImage()
        lw = w * LOGO_SHARE
        lh = lw * logo.height() / logo.width()
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.drawImage(QRectF((w - lw) / 2, (h - lh) / 2, lw, lh), logo)
        painter.end()
    return pixmap


def show_splash(app, theme_name: str | None = None):
    """Shows the splash screen centred on the primary screen and returns it (or None if it could
    not be made: a missing splash never stops the start)."""
    try:
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QSplashScreen

        screen = app.primaryScreen()
        dpr = screen.devicePixelRatio() if screen is not None else 1.0
        class Splash(QSplashScreen):
            def mousePressEvent(self, event):
                # Qt hides a splash screen when it is clicked, which makes UVR look as if it
                # had quit. The click is ignored instead.
                event.accept()

        splash = Splash(splash_pixmap(dpr, theme_name), Qt.WindowType.WindowStaysOnTopHint)
        if screen is not None:
            area = screen.availableGeometry()
            splash.move(area.center() - splash.rect().center())
        splash.show()
        app.processEvents()
        return splash
    except Exception as e:  # noqa: BLE001
        log.warning("no splash screen: %s", e)
        return None
