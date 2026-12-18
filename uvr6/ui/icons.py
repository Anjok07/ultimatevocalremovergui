"""UVR's icons: a small vector set, centered and tinted for the current theme.

The artwork lives in ``resources/icons`` as plain SVG silhouettes on a 24
unit grid (2 unit strokes, round joins): folder, wrench, help, stop, play,
pause, clear, copy, download, key, heart, the chevrons, sliders, refresh,
external and the two zoom magnifiers. They are black on transparent and
carry no theme: UVR treats every icon as a mask and fills it with the theme's icon colors, so the same
shapes read on UVR Dark, UVR Classic and UVR Light.

Centering is measured. Each icon is rendered once
at a large reference size to find the visible pixels (the alpha bounds),
and the offset between their center and the canvas center is stored. Every
later render translates by that offset, so what the eye sees sits in the
middle of the button whatever the shape (a wide folder, a tall play
triangle). Raster files, should any be added, go through ``normalize``,
which crops to the visible pixels and centers them on a square canvas.

Pixmaps are rendered at the device pixel ratio so HiDPI screens get sharp
edges. Everything is cached per (name, color, size, ratio); the cache is
cleared when the theme changes. ``themed_icon`` builds a QIcon with the
normal, hover (QIcon.Active) and disabled variants from the theme tokens
(a checked button keeps the normal tint, which reads on the checked
surface of every theme). ``glyph_icon`` draws single character icons the
same way, for the odd place a character is the right artwork.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QIcon, QImage, QLinearGradient, QPainter, QPixmap

from uvr6.ui import theme

IMG_DIR = theme.RESOURCES / "img"
ICON_DIR = theme.RESOURCES / "icons"

# The vector set. Every entry is a silhouette that gets tinted.
VECTOR_ICONS = (
    "folder.svg", "wrench.svg", "help.svg", "stop.svg", "play.svg", "pause.svg", "clear.svg", "copy.svg",
    "download.svg", "key.svg", "heart.svg", "heart_outline.svg", "chevron_down.svg", "chevron_up.svg", "chevron_left.svg",
    "chevron_right.svg", "sliders.svg", "refresh.svg", "external.svg", "star.svg", "star_outline.svg",
    "run_branch.svg", "stop_circle.svg", "stop_square.svg", "more.svg", "stack.svg", "zoom_in.svg", "zoom_out.svg",
)
MONOCHROME = set(VECTOR_ICONS)

# Fraction of the square canvas left clear around raster artwork so shapes of different
# proportions read as the same visual weight. Vector icons carry their own padding.
INSET = 0.08

# Reference raster size used to measure where a vector icon's visible pixels sit.
_REFERENCE_PX = 512


def artwork_path(name: str) -> Path:
    """Where an icon file lives: the vector set first, the images folder second."""
    for folder in (ICON_DIR, IMG_DIR):
        path = folder / name
        if path.is_file():
            return path
    return ICON_DIR / name


def is_vector(name: str) -> bool:
    return name.lower().endswith(".svg")


# ------------------------------------------------------------------ measuring
def alpha_mask(image: QImage):
    """The alpha channel as a (height, width) uint8 numpy array."""
    import numpy as np

    image = image.convertToFormat(QImage.Format_ARGB32)
    width, height, stride = image.width(), image.height(), image.bytesPerLine()
    buffer = np.frombuffer(bytes(image.constBits()), dtype=np.uint8)[: stride * height].reshape(height, stride)
    # ARGB32 is stored BGRA on little endian machines: the alpha byte is the fourth of each pixel
    return buffer[:, : width * 4].reshape(height, width, 4)[:, :, 3].copy()


def alpha_bounds(image: QImage, threshold: int = 0) -> QRect:
    """The bounding box of the visible (alpha > threshold) pixels, or the full image when it has no alpha."""
    if image.isNull():
        return QRect()
    if not image.hasAlphaChannel():
        return image.rect()
    import numpy as np

    alpha = alpha_mask(image) > threshold
    rows = np.flatnonzero(alpha.any(axis=1))
    cols = np.flatnonzero(alpha.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return QRect()
    return QRect(int(cols[0]), int(rows[0]), int(cols[-1] - cols[0] + 1), int(rows[-1] - rows[0] + 1))


def center_offset(image: QImage) -> tuple[float, float]:
    """How far the visible artwork's center sits from the canvas center, in pixels (x, y)."""
    bounds = alpha_bounds(image)
    if bounds.isNull():
        return 0.0, 0.0
    cx = bounds.left() + bounds.width() / 2.0
    cy = bounds.top() + bounds.height() / 2.0
    return cx - image.width() / 2.0, cy - image.height() / 2.0


def normalize(image: QImage, inset: float = INSET) -> QImage:
    """Crop to the visible pixels and center them on a square canvas with a uniform inset."""
    bounds = alpha_bounds(image)
    if bounds.isNull():
        return image
    cropped = image.copy(bounds)
    side = max(cropped.width(), cropped.height())
    canvas_side = int(round(side / (1.0 - 2 * inset)))
    canvas = QImage(canvas_side, canvas_side, QImage.Format_ARGB32_Premultiplied)
    canvas.fill(Qt.transparent)
    painter = QPainter(canvas)
    x = (canvas_side - cropped.width()) / 2.0
    y = (canvas_side - cropped.height()) / 2.0
    painter.drawImage(int(round(x)), int(round(y)), cropped)
    painter.end()
    return canvas


# ------------------------------------------------------------------ vector rendering
def _svg_renderer(name: str):
    from PySide6.QtSvg import QSvgRenderer

    renderer = QSvgRenderer(str(artwork_path(name)))
    return renderer if renderer.isValid() else None


def render_svg(name: str, px: int, shift: tuple[float, float] = (0.0, 0.0)) -> QImage:
    """The icon drawn on a transparent px by px canvas, moved by ``shift`` (fractions of the side)."""
    image = QImage(px, px, QImage.Format_ARGB32_Premultiplied)
    image.fill(Qt.transparent)
    renderer = _svg_renderer(name)
    if renderer is None:
        return image
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setRenderHint(QPainter.SmoothPixmapTransform)
    renderer.render(painter, QRectF(-shift[0] * px, -shift[1] * px, px, px))
    painter.end()
    return image


@lru_cache(maxsize=None)
def vector_shift(name: str) -> tuple[float, float]:
    """The translation (fractions of the side) that centers the icon's visible pixels."""
    reference = render_svg(name, _REFERENCE_PX)
    dx, dy = center_offset(reference)
    return dx / _REFERENCE_PX, dy / _REFERENCE_PX


@lru_cache(maxsize=None)
def normalized_artwork(name: str) -> QImage:
    """The icon at the reference size, centered on its visible pixels (cached).

    Vector icons keep their designed proportions and are only shifted into the
    middle. Raster files are cropped and centered with ``normalize``."""
    if is_vector(name):
        return render_svg(name, _REFERENCE_PX, vector_shift(name))
    path = artwork_path(name)
    image = QImage(str(path)) if path.is_file() else QImage()
    if image.isNull():
        return image
    return normalize(image.convertToFormat(QImage.Format_ARGB32_Premultiplied))


def tint(image: QImage, color: str) -> QImage:
    """Use the image's alpha as a mask and fill it with ``color``."""
    out = QImage(image.size(), QImage.Format_ARGB32_Premultiplied)
    out.fill(Qt.transparent)
    painter = QPainter(out)
    painter.drawImage(0, 0, image)
    painter.setCompositionMode(QPainter.CompositionMode_SourceIn)
    painter.fillRect(out.rect(), QColor(color))
    painter.end()
    return out


def _device_ratio() -> float:
    app = QGuiApplication.instance()
    try:
        return float(app.devicePixelRatio()) if app is not None else 1.0
    except Exception:
        return 1.0


@lru_cache(maxsize=None)
def _rendered(name: str, color: str | None, size: int, ratio: float, drop: float = 0.0) -> QPixmap:
    px = max(1, int(round(size * ratio)))
    if is_vector(name):
        dx, dy = vector_shift(name)
        image = render_svg(name, px, (dx, dy - drop))
        if image.isNull():
            return QPixmap()
    else:
        artwork = normalized_artwork(name)
        if artwork.isNull():
            return QPixmap()
        image = artwork.scaled(px, px, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    if color is not None:
        image = tint(image, color)
    pixmap = QPixmap.fromImage(image)
    pixmap.setDevicePixelRatio(ratio)
    return pixmap


def pixmap(name: str, size: int | None = None, color: str | None = None, tinted: bool | None = None,
           drop: float = 0.0) -> QPixmap:
    """A centered icon pixmap at ``size`` logical pixels, tinted with ``color`` (the
    theme's icon color by default) when the icon is one of the monochrome ones. ``drop``: a vector icon
    drawn that much lower (a fraction of the side, label_drop)."""
    t = theme.current()
    size = size or t.icon_size
    if tinted is None:
        tinted = name in MONOCHROME or is_vector(name)
    fill = (color or t.icon) if tinted else None
    return _rendered(name, fill, int(size), _device_ratio(), round(float(drop), 4) if is_vector(name) else 0.0)


def label_drop(button, limit: float = 0.15) -> float:
    """How far a button's icon has to move down (a fraction of its side, up when below zero) so the middle of
    its visible pixels is level with the middle of the label's first capital. The heart beside Donate sat
    higher than the word, its bottom on the baseline and its top above the capitals. Measured by drawing the
    label the way the button's own style draws it, so the font, the text size and the screen are all in it.
    Held within ``limit``, the free margin of the artwork. 0.0 when it can't be told."""
    try:
        import numpy as np
        from PySide6.QtWidgets import QStyle, QStyleOptionButton

        button.ensurePolished()
        hint = button.sizeHint()
        side = button.iconSize().height()
        ratio = float(button.devicePixelRatioF()) or 1.0
        if hint.isEmpty() or side <= 0 or not button.text() or button.icon().isNull():
            return 0.0
        option = QStyleOptionButton()
        button.initStyleOption(option)
        option.rect = QRect(0, 0, hint.width(), hint.height())
        image = QImage(int(round(hint.width() * ratio)), int(round(hint.height() * ratio)),
                       QImage.Format_ARGB32_Premultiplied)
        image.setDevicePixelRatio(ratio)
        image.fill(Qt.transparent)
        painter = QPainter(image)
        button.style().drawControl(QStyle.CE_PushButtonLabel, option, painter, button)
        painter.end()
        w, h = image.width(), image.height()
        rows = np.frombuffer(image.constBits(), np.uint8, image.bytesPerLine() * h).reshape(h, image.bytesPerLine())
        cover = rows[:, :w * 4].reshape(h, w, 4)[..., 3].astype(float) / 255.0
        columns = cover.max(axis=0) > 0.25
        parts, start = [], None
        for x, on in enumerate(list(columns) + [False]):
            if on and start is None:
                start = x
            elif not on and start is not None:
                parts.append((start, x))
                start = None
        if len(parts) < 2:
            return 0.0

        def middle(a: int, b: int) -> float:
            line = cover[:, a:b].max(axis=1)
            lit = np.nonzero(line > 0.02)[0]
            top, bottom = int(lit[0]), int(lit[-1])
            return (top + 1.0 - float(line[top]) + bottom + float(line[bottom])) / 2.0

        moved = (middle(*parts[1]) - middle(*parts[0])) / (side * ratio)
        return round(max(-limit, min(limit, moved)), 4)
    except Exception:  # noqa: BLE001 (the icon simply stays where the style puts it)
        return 0.0


def themed_icon(name: str, size: int | None = None, tinted: bool | None = None, drop: float = 0.0) -> QIcon:
    """A QIcon with the theme's normal, hover, disabled and checked tints. ``drop``: see pixmap."""
    t = theme.current()
    if tinted is None:
        tinted = name in MONOCHROME or is_vector(name)
    icon = QIcon()
    if not tinted:
        pm = pixmap(name, size, tinted=False, drop=drop)
        if not pm.isNull():
            icon.addPixmap(pm)
        return icon
    # A checked button sits on the accent_dim surface (dark teal on the dark themes, light
    # teal on UVR Light), where the normal icon color reads in both, so the On state keeps it.
    variants = (
        (t.icon, QIcon.Normal, QIcon.Off),
        (t.icon_hover, QIcon.Active, QIcon.Off),
        (t.icon_disabled, QIcon.Disabled, QIcon.Off),
        (t.icon, QIcon.Normal, QIcon.On),
        (t.icon_hover, QIcon.Active, QIcon.On),
        (t.icon_disabled, QIcon.Disabled, QIcon.On),
        (t.icon, QIcon.Selected, QIcon.Off),
        (t.icon, QIcon.Selected, QIcon.On),
    )
    for color, mode, state in variants:
        pm = pixmap(name, size, color=color, tinted=True, drop=drop)
        if not pm.isNull():
            icon.addPixmap(pm, mode, state)
    return icon


@lru_cache(maxsize=None)
def _glyph_pixmap(text: str, color: str, size: int, ratio: float, bold: bool, family: str) -> QPixmap:
    px = max(1, int(round(size * ratio)))
    image = QImage(px, px, QImage.Format_ARGB32_Premultiplied)
    image.fill(Qt.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setRenderHint(QPainter.TextAntialiasing)
    font = QFont(family)
    font.setPixelSize(max(4, int(px * 0.78)))
    font.setBold(bold)
    painter.setFont(font)
    painter.setPen(QColor(color))
    painter.drawText(QRect(0, 0, px, px), Qt.AlignCenter, text)
    painter.end()
    # the glyph is centered like the artwork: by its visible pixels, not its font box, with the same inset
    image = normalize(image, inset=INSET)
    image = image.scaled(px, px, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    canvas = QImage(px, px, QImage.Format_ARGB32_Premultiplied)
    canvas.fill(Qt.transparent)
    painter = QPainter(canvas)
    painter.drawImage((px - image.width()) // 2, (px - image.height()) // 2, image)
    painter.end()
    pixmap_ = QPixmap.fromImage(canvas)
    pixmap_.setDevicePixelRatio(ratio)
    return pixmap_


def glyph_icon(text: str, size: int | None = None, bold: bool = True) -> QIcon:
    """An icon made of one character, in the theme's icon colors (normal, hover, disabled, checked)."""
    t = theme.current()
    size = size or t.icon_size
    family = theme.main_font_family()
    ratio = _device_ratio()
    icon = QIcon()
    for color, mode, state in ((t.icon, QIcon.Normal, QIcon.Off), (t.icon_hover, QIcon.Active, QIcon.Off),
                               (t.icon_disabled, QIcon.Disabled, QIcon.Off), (t.icon, QIcon.Normal, QIcon.On),
                               (t.icon_hover, QIcon.Active, QIcon.On)):
        icon.addPixmap(_glyph_pixmap(text, color, int(size), ratio, bold, family), mode, state)
    return icon


def icon_size() -> QSize:
    """The icon artwork size inside an icon button, at the current scale."""
    s = theme.current().icon_size
    return QSize(s, s)


def clear_cache() -> None:
    """Drop the rendered pixmaps (the theme changed). The centering measurements stay."""
    _rendered.cache_clear()
    _glyph_pixmap.cache_clear()


# ------------------------------------------------------------------ the window icon
# One QIcon, two looks, chosen by size. Windows asks a window for a small icon
# (the title bar: 16 px at 100 percent, 20 at 125, 24 at 150) and a big one (the taskbar: 32 at 100,
# 40 at 125, 48 at 150, larger for Alt+Tab). The small sizes are the UVR mark in black on nothing,
# the same on every theme (the title bar is the system's, not the theme's). The big sizes are a
# rounded square tile in the theme's accent with the mark in white on it, like the application's own
# icon, so the taskbar follows the theme. 32 px is ambiguous: on a 200 percent screen it is the
# title bar's size and gets the tile. The desktop shortcut and the executable keep
# the installer's icon, which is not made here.
WINDOW_ICON_SMALL = (16, 20, 24)
WINDOW_ICON_BIG = (32, 40, 48, 64, 128, 256)
WINDOW_MARK = "uvr6_icon.png"               # black strokes, a dark 6 on a white disc in the centre node
WINDOW_MARK_WHITE = "uvr6_icon_white.png"   # the same drawing with white strokes, for the tile
TILE_RADIUS = 0.22      # the tile's corner radius, as a share of its side
TILE_INSET = 0.03       # the clear rim around the tile, as a share of the pixmap's side
TILE_MARK = 0.76        # the mark's side on the tile, as a share of the tile's
TILE_DARKER = 240       # the foot of the tile's gradient: the accent this much darker (QColor.darker)

_window_icons: dict = {}      # (theme name, dark title bars) -> icon


@lru_cache(maxsize=None)
def _window_mark(name: str) -> QImage:
    path = IMG_DIR / name
    image = QImage(str(path)) if path.is_file() else QImage()
    return image if image.isNull() else image.convertToFormat(QImage.Format_ARGB32_Premultiplied)


def window_tile_colors(theme_name: str | None = None) -> tuple[QColor, QColor]:
    """The tile's gradient for a theme (the current one by default): its accent at the top, a
    darker tone of the same accent at the foot."""
    t = theme.THEMES.get(theme_name) if theme_name else theme.current()
    top = QColor((t or theme.current()).accent)
    return top, top.darker(TILE_DARKER)


def dark_title_bars() -> bool:
    """True when the system draws window title bars dark (its colour scheme is dark). Qt gives
    UVR's windows the system's title bar, so this is not a matter of UVR's theme."""
    app = QGuiApplication.instance()
    try:
        return app is not None and app.styleHints().colorScheme() == Qt.ColorScheme.Dark
    except AttributeError:          # a Qt without the colour scheme hint
        return False


def window_icon_image(px: int, theme_name: str | None = None) -> QImage:
    """One size of the window icon: the black mark on nothing under WINDOW_ICON_BIG's first size,
    the theme's tile with the white mark from there up. A null image when the artwork is missing."""
    px = max(1, int(px))
    if px < WINDOW_ICON_BIG[0]:
        # the title bar's size: the black mark on a light title bar, the white one on a dark title
        # bar, where the black mark could not be seen (the system's colour scheme decides the bar)
        mark = _window_mark(WINDOW_MARK_WHITE if dark_title_bars() else WINDOW_MARK)
        if mark.isNull():
            mark = _window_mark(WINDOW_MARK)
        return mark if mark.isNull() else mark.scaled(px, px, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    mark = _window_mark(WINDOW_MARK_WHITE)
    if mark.isNull():
        # no white mark (a tree without the file): the black mark at this size, never an empty tile
        mark = _window_mark(WINDOW_MARK)
        return mark if mark.isNull() else mark.scaled(px, px, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    image = QImage(px, px, QImage.Format_ARGB32_Premultiplied)
    image.fill(Qt.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setRenderHint(QPainter.SmoothPixmapTransform)
    inset = px * TILE_INSET
    side = px - 2.0 * inset
    top, foot = window_tile_colors(theme_name)
    gradient = QLinearGradient(0.0, inset, 0.0, inset + side)
    gradient.setColorAt(0.0, top)
    gradient.setColorAt(1.0, foot)
    painter.setPen(Qt.NoPen)
    painter.setBrush(gradient)
    painter.drawRoundedRect(QRectF(inset, inset, side, side), side * TILE_RADIUS, side * TILE_RADIUS)
    wanted = max(1, int(round(side * TILE_MARK)))
    scaled = mark.scaled(wanted, wanted, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    painter.drawImage(QPointF((px - scaled.width()) / 2.0, (px - scaled.height()) / 2.0), scaled)
    painter.end()
    return image


def window_icon(theme_name: str | None = None) -> QIcon:
    """The icon of UVR's windows for a theme (the current one by default), built once per theme
    name and kept: a theme change costs one small build the first time and nothing after."""
    name = theme_name or theme.current_name()
    key = (name, dark_title_bars())
    icon = _window_icons.get(key)
    if icon is None:
        icon = QIcon()
        for px in WINDOW_ICON_SMALL + WINDOW_ICON_BIG:
            image = window_icon_image(px, name)
            if not image.isNull():
                icon.addPixmap(QPixmap.fromImage(image))
        _window_icons[key] = icon
    return icon


def apply_window_icon(*windows) -> QIcon:
    """Give the current theme's icon to the application (the default of every window without one of
    its own) and to ``windows``. Called at start and after every theme change."""
    icon = window_icon()
    if icon.isNull():
        return icon
    app = QGuiApplication.instance()
    if app is not None:
        app.setWindowIcon(icon)
    for window in windows:
        if window is not None:
            try:
                window.setWindowIcon(icon)
            except RuntimeError:        # its Qt object is gone
                pass
    return icon
