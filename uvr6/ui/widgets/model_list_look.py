"""UVR5's model list look for the Ensemble's Available Models.

UVR5's list (UVR.py, the ensemble listbox) set its rows one step smaller than the window's text,
never cut a name, and scrolled sideways for a long one, with ttk scrollbars from its dark sv_ttk
theme on both sides: a thin trough, a small arrow at each end and a rounded thumb. This module
gives the list those scrollbars in the theme's own colours, so they match every theme (a dark
track on the dark family, a light one on the light family), and the one smaller text size.

The look is the list's own style sheet (the application's other scrollbars keep theirs), rebuilt
by the list whenever the theme or the text size changes. The arrows are tiny SVG files in the
theme's colours, written once per set of colours into a folder of their own under the temp
folder, as ``theme._write_svgs`` does for the check box.

Sizes, in unscaled pixels (UVR5's sv_ttk images): a 12 pixel trough, a 6 pixel thumb in its
middle, a 12 pixel arrow button at each end with an 8 pixel glyph. At 125 % they land on whole
device pixels (15, 15 and 10), so the arrows stay crisp on Windows' usual scale.
"""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

from PySide6.QtGui import QColor

from uvr6.ui import theme

THICKNESS = 12      # the trough across (UVR5: scroll-vert-trough.png is 12 wide)
THUMB = 6           # the thumb across, centred in the trough (UVR5: 6 of the thumb image's 10 pixels)
BUTTON = 12         # the arrow button along the bar (UVR5: 13, one less lands on whole pixels at 125 %)
GLYPH = 8           # the arrow glyph's square (UVR5: an 8 by 6 triangle)
MIN_THUMB = 20      # the shortest the thumb gets, so it stays easy to grab


def mix(color: str, other: str, amount: float) -> str:
    """``color`` moved ``amount`` (0 to 1) of the way to ``other``."""
    a, b = QColor(color), QColor(other)
    channels = (round(x + (y - x) * amount) for x, y in ((a.red(), b.red()), (a.green(), b.green()), (a.blue(), b.blue())))
    return QColor(*channels).name()


def colors(t: theme.Theme | None = None) -> dict[str, str]:
    """The scrollbars' colours, every one from the theme's tokens.

    The track is the window's own background, a step under the list's raised surface (UVR5's
    trough was its window colour too). The thumb is UVR5's grey leaning to the theme's accent: a
    teal grey on UVR Dark, the theme's own hue on the others. Under the pointer it takes the accent,
    pressed the bright accent. The arrows are the dim text colour, as UVR5's grey glyphs were."""
    t = t or theme.current()
    return {
        "track": t.bg,
        "thumb": mix(t.text_faint, t.accent, 0.35),
        "thumb_hover": t.accent,
        "thumb_pressed": t.accent_bright,
        "arrow": t.text_dim,
        "arrow_off": t.text_faint,
    }


def _triangle(direction: str, fill: str) -> str:
    """A filled triangle in an 8 by 8 box, UVR5's arrow. Its flat side and its tip sit on 1.6 and 6.4,
    which are whole device pixels at 125 % (2 and 8 of 10)."""
    points = {
        "up": "4,1.6 8,6.4 0,6.4",
        "down": "0,1.6 8,1.6 4,6.4",
        "left": "1.6,4 6.4,0 6.4,8",
        "right": "1.6,0 6.4,4 1.6,8",
    }[direction]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {GLYPH} {GLYPH}">'
            f'<polygon points="{points}" fill="{fill}"/></svg>')


def write_arrows(t: theme.Theme | None = None) -> dict[str, str]:
    """The four arrow files in the theme's colours: {direction: posix path}. One folder per set of
    colours, written once and never changed (nothing shared, nothing stale)."""
    c = colors(t)
    files = {f"{d}.svg": _triangle(d, c["arrow"]) for d in ("up", "down", "left", "right")}
    digest = hashlib.sha1("".join(files[n] for n in sorted(files)).encode("utf-8")).hexdigest()[:12]
    folder = Path(tempfile.gettempdir()) / "uvr6_theme" / f"model_list_{digest}"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            path = folder / name
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                path.write_text(text, encoding="utf-8")
    except OSError:
        return {}       # no arrows drawn, the buttons still scroll
    return {name[:-4]: (folder / name).as_posix() for name in files}


def stylesheet(selector: str, t: theme.Theme | None = None) -> str:
    """The style sheet of one list, ``selector`` naming it (``QListWidget#ensembleModels``): its rows
    one step smaller than the window's text, and its two scrollbars."""
    t = t or theme.current()
    c = colors(t)
    arrows = write_arrows(t)
    px = theme.pixel
    bar, thumb, button, glyph = px(THICKNESS), px(THUMB), px(BUTTON), px(GLYPH)
    inset = max(0, (bar - thumb) // 2)
    radius = max(1, thumb // 2)

    def image(direction: str) -> str:
        path = arrows.get(direction)
        return f'image: url("{path}");' if path else ""

    return f"""
    {selector} {{ font-size: {round(t.small_pt * theme.LIST_TEXT, 1)}pt; }}
    {selector} QScrollBar:vertical {{ background: {c['track']}; width: {bar}px; margin: {button}px 0px {button}px 0px; border: none; }}
    {selector} QScrollBar:horizontal {{ background: {c['track']}; height: {bar}px; margin: 0px {button}px 0px {button}px; border: none; }}
    {selector} QScrollBar::handle:vertical {{ background: {c['thumb']}; min-height: {px(MIN_THUMB)}px; margin: 0px {inset}px; border-radius: {radius}px; }}
    {selector} QScrollBar::handle:horizontal {{ background: {c['thumb']}; min-width: {px(MIN_THUMB)}px; margin: {inset}px 0px; border-radius: {radius}px; }}
    {selector} QScrollBar::handle:hover {{ background: {c['thumb_hover']}; }}
    {selector} QScrollBar::handle:pressed {{ background: {c['thumb_pressed']}; }}
    {selector} QScrollBar::add-page, {selector} QScrollBar::sub-page {{ background: none; }}
    {selector} QScrollBar::sub-line:vertical {{ subcontrol-origin: margin; subcontrol-position: top; height: {button}px; width: {bar}px; background: {c['track']}; border: none; }}
    {selector} QScrollBar::add-line:vertical {{ subcontrol-origin: margin; subcontrol-position: bottom; height: {button}px; width: {bar}px; background: {c['track']}; border: none; }}
    {selector} QScrollBar::sub-line:horizontal {{ subcontrol-origin: margin; subcontrol-position: left; width: {button}px; height: {bar}px; background: {c['track']}; border: none; }}
    {selector} QScrollBar::add-line:horizontal {{ subcontrol-origin: margin; subcontrol-position: right; width: {button}px; height: {bar}px; background: {c['track']}; border: none; }}
    {selector} QScrollBar::up-arrow:vertical {{ {image('up')} width: {glyph}px; height: {glyph}px; }}
    {selector} QScrollBar::down-arrow:vertical {{ {image('down')} width: {glyph}px; height: {glyph}px; }}
    {selector} QScrollBar::left-arrow:horizontal {{ {image('left')} width: {glyph}px; height: {glyph}px; }}
    {selector} QScrollBar::right-arrow:horizontal {{ {image('right')} width: {glyph}px; height: {glyph}px; }}
    {selector}::corner {{ background: {c['track']}; border: none; }}
    """


__all__ = ["stylesheet", "colors", "write_arrows", "mix", "THICKNESS", "THUMB", "BUTTON", "GLYPH"]
