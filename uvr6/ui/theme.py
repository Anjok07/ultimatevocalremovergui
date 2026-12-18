"""UVR's look: near black, teal accent, Inter. Nine themes, one set of tokens.

The palette comes from UVR5 (BG_COLOR #0e0e0f, FG_COLOR #13849f) and is
applied as a stylesheet on top of the Fusion style so the window looks the
same on Windows, macOS and Linux.

Everything a widget needs to know about the look is a token on a Theme:
colors (surfaces, borders, accent variants, text, status, icon, banner),
typography (the font families and the point sizes) and the shared sizes
(control height, icon button side, icon artwork size, label gap, row and
column gaps, panel margins). Widgets ask for the current theme through
``current()`` and the stylesheet is generated from the tokens, so a theme
is one more Theme instance in THEMES and nothing in the widgets changes.
Nine ship: six dark themes, UVR Dark (default), UVR Classic (UVR5's greys
and fonts), UVR Midnight (deep navy), UVR Graphite (neutral grey), UVR
Teal (the wave's own green-teal) and UVR Violet (a deep plum page with a
soft lavender accent and lavender to indigo waves, nothing neon, no teal),
and the light family, UVR Light, UVR Pearl and UVR Lavender. Every one is
a complete palette of the same tokens. None is a tint or an inversion of
another.

The light family has a true light masthead (a dark masthead fading into
the light body reads as an inverted photo). The field is a pale tint of the theme, a step lighter than the
page, and it dissolves into the page from under the subtitle. The logo is
redrawn, never inverted: the wordmark and the glyph in a deep shade of the
theme's own colour (never near black, never light enough to wash out), the
gradient 6 as drawn, the subtitle in the theme's accent, the wave lines in
the theme's own gradient at a low opacity. A light body is a light
interface designed as one: an off-white or light neutral page, white or
soft neutral controls and raised surfaces, charcoal or navy text, quiet
borders and one well judged accent. UVR Light is neutral off-white with
the logo's teal as the accent. UVR Pearl is a cool pearl grey with slate
blue accenting. UVR Lavender is a very soft lavender off-white with muted
violet and plum accenting. Never an inverted logo, never a pale negative
banner, never a dark halo on a pale field.

The banner is part of a theme: ``banner_bg`` (the field), ``banner_dot``,
``banner_wave`` (the gradient stops of the wave lines, left to right:
every shipped theme sets its own, ``DESIGN_WAVE`` being the design's teal
to navy, and () still means that gradient for a theme that sets nothing),
``banner_wave_alpha``, ``banner_halo`` and ``banner_halo_alpha`` (a soft
ellipse under the logo, which no shipped theme uses: the alpha is
0 everywhere and the wordmark reads through the readability zone alone),
``banner_zone`` with ``banner_zone_rx``, ``banner_zone_ry`` and
``banner_zone_plateau`` (how much of the lines' opacity stays behind the
wordmark, how far the zone reaches and how much of it is flat before the
feather), ``banner_subtitle_ink`` (the colour of the ULTIMATE VOCAL
REMOVER line of the logo, tuned per theme so it reads on the field) and
``banner_toggle_ink``. Switching the theme swaps the tokens and nothing
else: no window moves and no control changes size.

Focus: every control that takes the keyboard shows it, a ``accent_bright``
frame on inputs, buttons, lists and the disclosure bar, the handle of a
slider and the indicator of a check box, never a colour change alone on
a state that also has a shape. Disabled text (``text_faint``) keeps at
least 3:1 against the control surface on every theme.

Tokens with a default of "" fall back on another token (``primary_bg`` on
``accent_faint``, ``console_bg`` on ``bg_sunken``, the waveform colours on
the accent and the text): a theme sets them when its look wants them
apart, and ``resolved`` reads the final value either way.

Typography: every theme but UVR Classic sets Inter (bundled, OFL) for
every text, with the small section headings in Inter at 500 weight. UVR
Classic keeps UVR5's Montserrat, and sets Questrial (bundled, OFL) where
UVR5 had Century Gothic, a commercial typeface UVR may not hand out, so the
window still looks like the version people know. When a bundled font cannot
be loaded the system font stack takes over (Segoe UI, SF Pro, Noto Sans).
The text of the interface is set in a small set of roles,
each a stylesheet rule: the TITLE of a window or page ("title"), the
GROUP HEADING over a group of controls ("drawer-heading" in the panels,
"group-heading" in the windows, SemiBold with a hairline rule under it),
the FIELD LABEL of one control ("section"), the SUPPORTING line ("hint",
"status", "section-note": small_pt in text_dim, one style for a reading,
a tag or a description), the CONDITION ("condition": the warning colour
while something the user must know holds) and
the LOG field ("log": the fixed pitch font of the Process Log and the
Error Log). Every heading rule reads section_pt, every supporting rule
small_pt, the console alone console_pt.

The UI scale multiplies every size (fonts, paddings, control heights,
indicators, gaps) so larger text comes with larger controls and nothing
clips. ``apply_theme(app, theme_name, scale)`` sets everything and can be
called again at runtime to switch theme or scale: it restyles the
application and then emits ``notifier.changed`` so every open window can
re-measure what it sizes by hand (icons, sidebars, hand drawn widgets).

Sizes live in the stylesheet wherever the stylesheet can express them,
because a stylesheet ``min-height`` wins over ``setMinimumHeight`` after
every restyle. Code that must size a widget by hand uses ``pixel()`` or the
tokens of ``current()`` and re-applies them in a ``rescale()`` slot
connected to ``notifier.changed``.

The module level constants (BG, ACCENT, TEXT ...) are the default theme's
values. They exist for code that needs a color before an application
exists, never for widgets: a widget reads ``current()``.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
from dataclasses import dataclass, fields, replace
from pathlib import Path

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication, QPalette
from PySide6.QtWidgets import QApplication

RESOURCES = Path(__file__).resolve().parent / "resources"

# Plus Jakarta Sans (SIL Open Font License, Tokotype), the interface font,
# at UVR6's own sizes and spacing.
# Inter is bundled as a Font choice.
MAIN_FONT = "Plus Jakarta Sans"
LABEL_FONT = "Plus Jakarta Sans"
CLASSIC_MAIN_FONT = "Montserrat"
# Questrial (SIL Open Font License). UVR5's Century Gothic is a commercial
# Monotype typeface that UVR may not hand out. Questrial is the open typeface
# of the same geometric kind.
CLASSIC_LABEL_FONT = "Questrial"

# Bundled font files: file name -> family name they register as
BUNDLED_FONTS = {
    "Inter-Regular.otf": "Inter",
    "Inter-Medium.otf": "Inter",
    "Inter-SemiBold.otf": "Inter",
    "Inter-Bold.otf": "Inter",
    "PlusJakartaSans.ttf": "Plus Jakarta Sans",      # the variable font: Regular to ExtraBold, real weights
    "Montserrat.ttf": "Montserrat",
    # real Medium and SemiBold faces (from github.com/JulietaUla/Montserrat, the same
    # SIL Open Font License): the console's Medium notes and every 600 heading or button without a
    # weight Qt would otherwise fake
    "Montserrat-Medium.ttf": "Montserrat",
    "Montserrat-SemiBold.ttf": "Montserrat",
    "Questrial-Regular.ttf": "Questrial",
    # the Font choices, all SIL Open Font License, from github.com/google/fonts
    "Quicksand.ttf": "Quicksand",                  # variable: Light to Bold
    "Rajdhani-Regular.ttf": "Rajdhani",
    "Rajdhani-Medium.ttf": "Rajdhani",
    "Rajdhani-SemiBold.ttf": "Rajdhani",
    "Rajdhani-Bold.ttf": "Rajdhani",
    "JosefinSans.ttf": "Josefin Sans",            # variable: Thin to Bold
    "IBMPlexSans.ttf": "IBM Plex Sans",           # variable: Thin to Bold
}

# The Font dropdown below Theme (every one selectable,
# one default). Every theme starts on Plus Jakarta Sans except UVR Classic, which starts on Montserrat
# (the UVR5 look). A font is a skin: it never changes a size, a width or a spacing. The setting
# ``ui_font`` is "" for the theme's own font, or one of these names.
# Inter is on the list too.
FONT_CHOICES = ("Plus Jakarta Sans", "Montserrat", "Quicksand", "Rajdhani", "Josefin Sans", "IBM Plex Sans", "Inter")

# A narrow or short font set larger (Rajdhani, Josefin Sans and IBM
# Plex Sans look small and float inside their boxes otherwise): each picked font's text is multiplied so its
# letters stand about as tall and as wide as Plus Jakarta Sans at the same Text Size. The factor comes
# from the fonts' own metrics at 10 pt against Plus Jakarta Sans: one over the mean of the x-height, cap
# height and width ratios, held where the font would come out more than 5 % wider than Plus Jakarta Sans
# (Josefin Sans' short lower case alone would ask for 1.42). Rajdhani x 0.95 cap 0.86 width 0.84,
# Josefin Sans 0.70 0.94 0.98, IBM Plex Sans 0.96 0.94 0.93, Quicksand 0.94 0.94 1.00. Rajdhani would
# take 1.13 and is held at 1.10: at 1.13 its tall lines make a dropdown 2 px taller than its set height,
# and a font never changes a box. Montserrat
# (wider) and Inter (the same) keep 1.0. Text only, the boxes keep their sizes. A font not listed, and
# every theme's own font, keeps 1.0.
FONT_SIZE_FACTORS = {"Rajdhani": 1.10, "Josefin Sans": 1.07, "IBM Plex Sans": 1.06, "Quicksand": 1.04}

# What the application falls back to when a bundled family is missing, per platform.
SYSTEM_FONT_STACK = (
    ("Segoe UI Variable", "Segoe UI", "Arial") if sys.platform.startswith("win")
    else ("SF Pro Text", "Helvetica Neue", "Helvetica") if sys.platform == "darwin"
    else ("Noto Sans", "DejaVu Sans", "Liberation Sans")
)

# The fonts that draw Chinese and Korean characters, per platform, best first. None of UVR6's fonts has
# them, and on a Windows not set to Chinese, Qt's own choice for Chinese is a Japanese font
# (MS UI Gothic, mixed with SimSun), which draws some characters the Japanese way. The first installed
# one of each stack becomes a substitute of every family UVR6 uses (load_fonts), so letters keep their
# font and only the characters a font lacks come from these. The Chinese font is asked first: it has no
# Korean letters, so those always reach the Korean one.
CJK_FONT_STACK = (
    ("Microsoft YaHei UI", "Microsoft YaHei", "SimHei") if sys.platform.startswith("win")
    else ("PingFang SC", "Hiragino Sans GB", "Heiti SC") if sys.platform == "darwin"
    else ("Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Micro Hei", "Droid Sans Fallback")
)
KOREAN_FONT_STACK = (
    ("Malgun Gothic", "Gulim") if sys.platform.startswith("win")
    else ("Apple SD Gothic Neo", "AppleGothic") if sys.platform == "darwin"
    else ("Noto Sans CJK KR", "Source Han Sans KR", "NanumGothic", "UnDotum")
)
# Japanese shares most of its characters with Chinese and draws many of them differently, so while UVR
# is in Japanese its font is asked before the Chinese one (prefer_japanese).
JAPANESE_FONT_STACK = (
    ("Yu Gothic UI", "Meiryo UI", "Meiryo", "MS UI Gothic") if sys.platform.startswith("win")
    else ("Hiragino Sans", "Hiragino Kaku Gothic ProN", "Hiragino Kaku Gothic Pro") if sys.platform == "darwin"
    else ("Noto Sans CJK JP", "Source Han Sans JP", "IPAexGothic", "TakaoPGothic", "VL Gothic")
)
# The design's own wave gradient, left to right (position, hex): the teal to navy of the UVR6 banner
# artwork. UVR Dark, UVR Classic and the light family set it as their ``banner_wave`` in so many
# words, and the banner falls back on it for a theme whose ``banner_wave`` is ().
DESIGN_WAVE = (
    (0.00, "#006650"),
    (0.20, "#046657"),
    (0.40, "#096660"),
    (0.60, "#0c5a63"),
    (0.80, "#0f2e5d"),
    (1.00, "#110957"),
)


# The console's text a little larger than the controls', as it is in UVR5. UVR5 sets
# its console in FONT_SIZE_4 and its control text in FONT_SIZE_F2 (gui_data/app_size_values.py):
# 14 pt to 11 on macOS, 11 pt to 8 on Windows and Linux. The same ratio over UVR6's 10 pt controls,
# and it scales with the text size setting like every other size.
CONSOLE_RATIO = 11 / 8    # UVR5's Windows ratio, on every platform (below)
# then stepped down, because the full ratio is too large against everything else:
# 11.5 pt, still above the 10 pt controls. UVR5's own Mac ratio (14 to 11) would give
# 10.5 pt, which is too small on a Mac. The console
# stands to the controls as it does on Windows (1.15 to 1), and on a Mac TEXT_FACTOR raises both.
CONSOLE_STEP_DOWN = 2.25
CONSOLE_PT = round(10.0 * CONSOLE_RATIO - CONSOLE_STEP_DOWN, 1)

# Text on a Mac.
# macOS draws a point as one pixel and Windows as 4/3 of one, so the same 10 pt is a quarter smaller
# on a Mac. Every text size (Compact to Huge) is raised there to about halfway to the Windows size,
# a little below it: 10 pt shows as 11.6. Text only: the pixel sizes of boxes, gaps and
# the banner stay as they are, so text that fits on Windows (4/3) fits on a Mac (1.16). UVR5 also gave
# the Mac its own sizes (gui_data/app_size_values.py, 11 pt controls on macOS against 8 on Windows).
MAC_TEXT_FACTOR = 1.16
TEXT_FACTOR = MAC_TEXT_FACTOR if sys.platform == "darwin" else 1.0

# The model lists' rows with their network tags read a little small at the supporting size:
# LIST_TEXT of the supporting size, 9 to 9.5 pt (uvr6/ui/widgets/model_list_look.py).
LIST_TEXT = 9.5 / 9.0

# The small labels over the controls in capitals, as UVR5 set them.
# The labels over the controls and the menu headings only
# (roles "section" and "menu-heading"): the font's capitals, the words unchanged (a screen reader and
# every translation read them unchanged), at 0.82 of the body text (8.2 pt, capitals at more shout),
# weight 600, letter spacing 8 % of the letter size so it follows the Text Size. Group headings, titles,
# buttons, tabs, hints and dropdown values stay mixed case. UVR Classic keeps UVR5's own capitals (its
# weight and 1 px spacing) at 0.8. LABEL_CAPS is the one switch: off (UVR6_LABEL_CAPS=0) the labels are
# mixed case at 9.6 pt.
LABEL_CAPS = os.environ.get("UVR6_LABEL_CAPS", "").strip().lower() not in ("0", "off", "false", "no")
LABEL_CAPS_SIZE = 0.82
# On a Mac the labels over the controls (CHOOSE MODEL, OUTPUT STEMS) stand larger against the rest
# than on Windows, so the Windows labels are set a little larger.
# On the real Windows screen only (set by apply_theme with WINDOWS_TEXT_FACTOR): 7 % larger,
# 0.82 * 1.07 of the body text, 7.1 to 7.6 pt at 125 %.
# It stays under the group heading's size.
LABEL_WINDOWS_LIFT = 1.07
_label_lift = 1.0
LABEL_CAPS_SIZE_CLASSIC = 0.8
LABEL_CAPS_SPACING = 0.08
LABEL_MIXED_SIZE = 0.96


def label_line_height(t: "Theme", family: str) -> int:
    """The least height of a label over a control: a line of the group heading's size (9 pt). The smaller
    capitals alone are 1 to 2 px shorter, and with this least height every row, drawer and window stays
    where a label of the full size puts it. 0 when
    there is no application to measure with."""
    if QApplication.instance() is None:
        return 0
    from PySide6.QtGui import QFontMetricsF

    font = QFont(family)
    font.setPointSizeF(t.section_pt)
    font.setWeight(QFont.Weight(t.section_weight))
    return int(QFontMetricsF(font).height() + 0.999)


def body_line_height(t: "Theme", plain: bool = False) -> int:
    """The height of a line of the body text in a scaled theme's font, as Qt lays it out in a button or a
    box (drawn as the application draws its letters). 0 when there is no application to measure with."""
    app = QApplication.instance()
    if app is None:
        return 0
    from PySide6.QtGui import QFontMetrics, QFontMetricsF

    font = QFont(app.font())
    font.setFamilies(font_families(t.main_font))
    font.setPointSizeF(t.base_pt)
    # the tallest of the three ways Qt measures a line: without hinting (Windows) the whole number of
    # QFontMetrics can be a pixel under the room a button gives its words (Rajdhani at Normal, 16 for 17)
    whole = QFontMetrics(font)
    if plain:                       # a menu's row is made from this number alone
        return whole.height()
    return max(whole.height(), whole.size(0, "Ag").height(), math.ceil(QFontMetricsF(font).height() - 0.01))


def own_line_height(t: "Theme") -> int:
    """The height of a line of the body text in the theme's OWN font at this text size, whatever font is
    picked: the measure the rows of a menu keep in every font. 0 with no application."""
    own = THEMES.get(t.name)
    if own is None or own.main_font == t.main_font:
        return body_line_height(t, plain=True)
    return body_line_height(replace(t, main_font=own.main_font, label_font=own.label_font, size_factor=1.0,
                                    base_pt=round(t.base_pt / (t.size_factor or 1.0), 1)), plain=True)


def label_look(t: "Theme") -> tuple[float, int, str]:
    """The small labels over the controls in a scaled theme: (point size, weight, letter spacing)."""
    if t.uppercase_headings:                                   # UVR Classic, UVR5's capitals
        return round(t.base_pt * LABEL_CAPS_SIZE_CLASSIC, 1), t.section_weight, "1px"
    if not LABEL_CAPS:
        return round(t.base_pt * LABEL_MIXED_SIZE, 1), t.section_weight, "0px"
    size = round(t.base_pt * LABEL_CAPS_SIZE * _label_lift, 1)
    pixels = size * (1.0 if sys.platform == "darwin" else 4.0 / 3.0)
    return size, 600, f"{round(pixels * LABEL_CAPS_SPACING, 2)}px"

# Windows' text the size the Mac shows (on the same monitor the Mac's sizes and relative sizes read
# better, and the Ensemble Algorithm names fit on a Mac and not on Windows). On the same screen
# every role (buttons, tabs, options, Start Processing, the console) is set
# 8 to 15 % wider on Windows in the same boxes: Windows draws a point as 4/3 of a pixel, the Mac with
# MAC_TEXT_FACTOR as 1.16. So on the real Windows screen every text size is multiplied by 1.16 / (4/3)
# = 0.87 and a word is as many pixels on both. Set by apply_theme on the "windows" platform only (the
# offscreen platform keeps 1.0). The boxes keep their sizes.
WINDOWS_TEXT_FACTOR = round(MAC_TEXT_FACTOR * 3 / 4, 2)

# The console's grey, very slightly darker than UVR5's. UVR5's
# own is #898b8e, with two close steps darker, chosen by one key:
#   "0" UVR5's #898b8e     "1" one small step, #828487 (in use)     "2" two small steps, #7b7d80
CONSOLE_GREY_CHOICE = "1"
CONSOLE_GREYS = {"0": "#898b8e", "1": "#828487", "2": "#7b7d80"}
CONSOLE_GREY = CONSOLE_GREYS.get(CONSOLE_GREY_CHOICE, "#898b8e")


@dataclass(frozen=True)
class Theme:
    name: str
    # surfaces
    bg: str
    bg_raised: str
    bg_sunken: str
    card_bg: str
    border: str
    border_soft: str
    # accent: the teal, a stronger variant for emphasis, and two surface tints
    # (accent_dim for selections and checked states, accent_faint for hover and pressed)
    accent: str
    accent_bright: str
    accent_dim: str
    accent_faint: str
    # text
    text: str
    text_dim: str
    text_faint: str
    heading: str            # the small headings over the controls (Choose Model, Output Stems ...)
    accent_text: str        # text and glyphs drawn on an accent filled surface
    selection_text: str     # text inside a selection
    # status
    danger: str
    danger_text: str
    warning: str
    success: str
    # console
    console_text: str
    # icons (monochrome artwork is tinted with these)
    icon: str
    icon_hover: str
    icon_disabled: str
    # banner: the field behind the waves, the faint dots, the halo that keeps the logo
    # readable, the ink the logo's white wordmark and glyph are redrawn in ("" keeps them as drawn, as
    # every dark theme does: the light family redraws them in a deep shade of its own colour) and the
    # ink of the theme switch
    banner_bg: str
    banner_dot: str
    banner_halo: str
    banner_logo_ink: str
    banner_toggle_ink: str
    # the wave gradient, left to right ((position, hex) stops, and () is the design's own teal to navy,
    # DESIGN_WAVE, which every shipped theme names outright), how opaque the lines are, how strong the
    # halo is (0..255: 0 on every shipped theme, the zone alone carries the wordmark)
    # and how much of the lines' opacity stays behind the logo (the readability zone: 1.0 attenuates
    # nothing)
    banner_wave: tuple = ()
    banner_wave_alpha: float = 0.95
    banner_halo_alpha: int = 150
    banner_zone: float = 0.45
    # the readability zone's shape: its reach in logo widths and heights, and how far out
    # the keep stays flat (a share of the reach) before the smoothstep feather to the rim. The feather is
    # about 118 px per side at scale 1.0, and the ellipse recovers fully at the top and bottom rows.
    banner_zone_rx: float = 0.92
    banner_zone_ry: float = 0.90
    banner_zone_plateau: float = 0.40
    # the ink of the subtitle line of the logo (ULTIMATE VOCAL REMOVER): "" keeps the PNG as drawn, a
    # colour is written into that band alone (the wordmark stays as drawn on every theme)
    banner_subtitle_ink: str = ""
    # the hue (degrees, 0 to 360) the logo's coloured marks (the gradient 6 and the glyph's dot) are
    # turned to, their lightness and saturation kept, so the mark sits in the theme's own family on a
    # theme whose accent is not the design's teal. -1 keeps the marks exactly as drawn.
    banner_mark_hue: float = -1.0
    # how much lighter the logo's gradient 6 is drawn (0 to 1: the share of the way from each pixel's
    # colour to white, its hue kept), for a theme whose field swallows the dark end
    # of the 6. On UVR Violet the 6 is washed out by the background otherwise. 0 keeps
    # the 6 exactly as drawn, which every other theme does.
    banner_six_lift: float = 0.0
    # the same lift for the glyph's coloured dot (the small 6 in the middle of the network glyph).
    # On the light masthead the dot sits dark among the deep inked lines and the
    # small 6 does not read otherwise, so the light family draws it lighter. 0 keeps it as drawn.
    banner_glyph_lift: float = 0.0
    # a thin edge in the field's colour around every stroke of the logo, this many logical pixels wide,
    # under the logo and over the waves (BannerWidget.knockout_image): the light
    # masthead's lines make the deep lettering look dirty where they cross it otherwise. 0 draws no edge.
    banner_logo_knockout: float = 0.0
    # the share of the banner's height over which the masthead dissolves into the page at its bottom
    # edge (the light family's pale field melts into its page instead of meeting it on a hard line).
    # 0 on a theme whose field is its page.
    banner_fade: float = 0.0
    # the shape of the halo under the logo: its reach in logo widths and heights, how far
    # out it keeps its full strength (a share of the reach) and the strength it keeps from there to the
    # middle of the fade. Kept for a theme that wants a glow (no shipped theme does).
    banner_halo_rx: float = 0.80
    banner_halo_ry: float = 1.35
    banner_halo_plateau: float = 0.62
    banner_halo_keep: float = 0.88
    banner_halo_under: bool = False   # the halo is part of the field, under the waves
    # optional tokens ("" falls back): the primary button (Start Processing), the console's own
    # field, and the waveform of the Finished Results player
    primary_bg: str = ""        # falls back on accent_faint (a tinted surface); a light theme fills it solid
    primary_text: str = ""      # falls back on text
    primary_hover: str = ""     # falls back on accent_dim
    primary_pressed: str = ""   # falls back on accent
    console_bg: str = ""        # falls back on bg_sunken
    # the console's frame: "" is the soft border; UVR Dark and UVR Classic take UVR5's own, #101012 at
    # 2 px around #0c0c0d with #898b8e notes
    console_frame: str = ""
    console_frame_px: int = 1
    waveform: str = ""          # the unplayed envelope, falls back on text_faint
    waveform_played: str = ""   # the played envelope, falls back on accent
    playhead: str = ""          # falls back on text
    segment_bg: str = ""        # the chosen segment of a segmented control, falls back on accent_dim
    segment_border: str = ""    # its edge, falls back on accent
    # the secondary buttons (Select Input, Select Output, Analyze Both ...): "" keeps each family's
    # look, a transparent key with a text_faint edge on the dark page, a raised key with the field's
    # edge on the light page. In light mode the fields blend too much into
    # these buttons otherwise, so the light family takes the dark family's contrast.
    key_bg: str = ""
    key_edge: str = ""
    # each kind of light control its own look (the file fields must read apart
    # from the dropdowns, and so must the console): the path boxes of the file rows
    # (PathRow, role "path") and the dropdowns. "" keeps the shared field look (bg_raised, border)
    path_bg: str = ""
    path_edge: str = ""
    combo_bg: str = ""
    combo_edge: str = ""
    # the waves of the banner: "lines" (a few slow sine lines, the look of the splash screen, which
    # never repeats visibly) or "field" (a dense cached loop)
    banner_style: str = "lines"
    # typography and sizing at scale 1.0
    main_font: str = MAIN_FONT
    label_font: str = LABEL_FONT
    size_factor: float = 1.0      # the picked font's FONT_SIZE_FACTORS, on every text size
    section_weight: int = 500    # the small headings over the controls
    # UVR5 set its headings in capitals with letter spacing. UVR Classic keeps that; the
    # other themes set them in mixed case (Choose Model) with no tracking, which reads quieter.
    # The capitals are the font's (uvr6.ui.caps_headings), the words stay as written, so a screen
    # reader reads them as words and no translation changes.
    uppercase_headings: bool = False
    # the application font's letter spacing in percent (100: the font as drawn).
    # No shipped theme narrows its letters
    letter_spacing: float = 100.0
    base_pt: float = 10.0
    small_pt: float = 9.0
    section_pt: float = 9.0      # the group headings (the labels over the controls: label_look)
    title_pt: float = 13.0
    console_pt: float = CONSOLE_PT
    radius: int = 4
    control_height: int = 32     # combo boxes, line edits, buttons, and the side of every icon button
    indicator: int = 14          # check box and radio button squares
    icon_size: int = 16          # icon artwork inside an icon button
    label_gap: int = 5           # between a section label and its control
    row_gap: int = 14            # between two rows of the options grid
    column_gap: int = 28         # between the columns of the options grid
    quick_gap: int = 18          # between the boxes of the quick options cluster (GPU, Sample Mode ...)
    block_gap: int = 8           # between the rows of one block (the input and the output path)
    panel_gap: int = 12          # between the stacked blocks of a window
    margin: int = 22             # window side margins
    # three numbers the panels share:
    # the gap between two controls on one row (the action bar, a path row, the model picker and its
    # filter button), the left inset of painted text (the disclosure bar's title, a menu button's
    # face) and the right inset of every chevron (the combo's own, so every chevron ends on one x)
    inline_gap: int = 10
    # the gap between two adjacent buttons on the main window (a little tighter
    # than inline_gap): Settings and Help, the filter button beside the model picker, the action bar
    button_gap: int = 8
    text_inset: int = 10
    chevron_inset: int = 7
    is_dark: bool = True

    SCALED_SIZES = ("radius", "control_height", "indicator", "icon_size", "label_gap", "row_gap", "column_gap", "quick_gap",
                    "block_gap", "panel_gap", "margin", "inline_gap", "button_gap", "text_inset", "chevron_inset")
    SCALED_POINTS = ("base_pt", "small_pt", "section_pt", "title_pt", "console_pt")

    def scaled(self, scale: float) -> "Theme":
        """A copy with every size multiplied (fonts keep one decimal, pixels round)."""
        changes = {name: round(getattr(self, name) * scale * TEXT_FACTOR * self.size_factor, 1)
                   for name in self.SCALED_POINTS}
        changes.update({name: max(1, round(getattr(self, name) * scale)) for name in self.SCALED_SIZES})
        changes["control_height"] = max(24, changes["control_height"])
        changes["indicator"] = max(12, changes["indicator"])
        changes["icon_size"] = max(10, min(changes["icon_size"], changes["control_height"] - 12))
        return replace(self, **changes)

    @property
    def icon_button(self) -> int:
        """Side of a square icon button: the control height, so icon buttons line up with the inputs."""
        return self.control_height

    OPTIONAL_FALLBACKS = {"primary_bg": "accent_faint", "primary_text": "text", "primary_hover": "accent_dim",
                          "primary_pressed": "accent", "console_bg": "bg_sunken", "waveform": "text_faint",
                          "waveform_played": "accent", "playhead": "text",
                          "segment_bg": "accent_dim", "segment_border": "accent",
                          "key_bg": "bg_raised", "key_edge": "text_faint", "console_frame": "border_soft",
                          "path_bg": "bg_raised", "path_edge": "border", "combo_bg": "bg_raised", "combo_edge": "border"}

    # the two inks that may be "" (the logo as drawn): not colours of the palette
    INKS = ("banner_logo_ink", "banner_subtitle_ink")

    def color_names(self) -> list[str]:
        return [f.name for f in fields(self) if f.type == "str" and f.name not in ("name", "main_font", "label_font", "banner_style")
                and f.name not in self.INKS]

    def resolved(self, name: str) -> str:
        """The value of a colour token, an optional one falling back on the token it stands in for."""
        value = getattr(self, name)
        if value:
            return value
        return getattr(self, self.OPTIONAL_FALLBACKS[name])

    def colors(self) -> dict[str, str]:
        """Every colour token resolved (the optional ones included)."""
        return {name: self.resolved(name) if name in self.OPTIONAL_FALLBACKS else getattr(self, name)
                for name in self.color_names()}


UVR_DARK = Theme(
    name="UVR Dark",
    bg="#0e0e0f", bg_raised="#141416", bg_sunken="#0a0a0b", card_bg="#111113",
    border="#26262b", border_soft="#1c1c20",
    accent="#13849f", accent_bright="#1ba6c6", accent_dim="#0d4652", accent_faint="#0f2b32",
    text="#e8e8ea", text_dim="#8f8f96", text_faint="#6b6b74", heading="#13849f",
    accent_text="#0e0e0f", selection_text="#0e0e0f",
    danger="#b04a4a", danger_text="#e08080", warning="#c9a24a", success="#4a9f6a",
    console_text=CONSOLE_GREY, console_bg="#0c0c0d", console_frame="#101012", console_frame_px=2,
    icon="#e8e8ea", icon_hover="#1ba6c6", icon_disabled="#6b6b74",
    banner_bg="#0e0e0f", banner_dot="#1ba6c6", banner_halo="#0e0e0f", banner_logo_ink="", banner_toggle_ink="#dfe8ec",
    banner_wave=DESIGN_WAVE, banner_wave_alpha=0.95, banner_halo_alpha=0, banner_zone=0.35,
    # one blue everywhere, the logo's own #13849f, for
    # the subtitle of the logo, the headings over the controls and the console. The chosen workflow
    # segment is a quiet neutral surface with a light edge instead of a teal fill.
    banner_subtitle_ink="#13849f",
    segment_bg="#0a0a0b", segment_border="#8f8f96",
)

# UVR5's exact greys, fonts and capital headings for people who want the window to look like the version they know.
UVR_CLASSIC = replace(
    UVR_DARK, name="UVR Classic",
    bg="#0e0e0f", bg_raised="#1b1b1e", bg_sunken="#000000", card_bg="#161618",
    border="#2e2e33", border_soft="#232327", console_text=CONSOLE_GREY, heading="#13849f",
    console_bg="#0c0c0d", console_frame="#101012", console_frame_px=2,
    text_faint="#6e6e78", icon_disabled="#6e6e78",
    banner_wave=DESIGN_WAVE, banner_halo_alpha=0, banner_zone=0.35, banner_subtitle_ink="#13849f",
    main_font=CLASSIC_MAIN_FONT, label_font=CLASSIC_LABEL_FONT, section_weight=400, section_pt=8.5,
    uppercase_headings=True,
)

# UVR Midnight: a deep navy from the end of the wave gradient, a clearer teal on it.
UVR_MIDNIGHT = Theme(
    name="UVR Midnight",
    bg="#0b1020", bg_raised="#121a2e", bg_sunken="#070b17", card_bg="#0f1628",
    border="#283553", border_soft="#1b2540",
    accent="#1a9fbe", accent_bright="#3fc0dc", accent_dim="#134a63", accent_faint="#102a3e",
    text="#e6eaf2", text_dim="#98a3b8", text_faint="#6a7590", heading="#6aa6bf",
    accent_text="#0b1020", selection_text="#0b1020",
    danger="#b85050", danger_text="#e88a8a", warning="#d1ad52", success="#55b07a",
    console_text=CONSOLE_GREY,
    icon="#e6eaf2", icon_hover="#3fc0dc", icon_disabled="#6a7590",
    banner_bg="#0b1020", banner_dot="#3fc0dc", banner_halo="#0b1020", banner_logo_ink="", banner_toggle_ink="#dfe8f0",
    banner_wave=((0.00, "#0a7a6e"), (0.30, "#0e7488"), (0.60, "#1c5aa0"), (1.00, "#2f3f9e")),
    banner_wave_alpha=0.95, banner_halo_alpha=0, banner_zone=0.35, banner_subtitle_ink="#6aa6bf",
)

# UVR Graphite: neutral greys, lifted off black, with a cooler steel teal.
UVR_GRAPHITE = Theme(
    name="UVR Graphite",
    bg="#1b1c1f", bg_raised="#26282c", bg_sunken="#141518", card_bg="#222428",
    border="#3a3d43", border_soft="#2e3136",
    accent="#2b9fb6", accent_bright="#49bdd3", accent_dim="#1b4f5a", accent_faint="#1f353b",
    text="#e6e7e9", text_dim="#a1a5ab", text_faint="#737880", heading="#79b3c2",
    accent_text="#1b1c1f", selection_text="#1b1c1f",
    danger="#b45252", danger_text="#e08c8c", warning="#cfab55", success="#5aab78",
    console_text=CONSOLE_GREY,
    icon="#e6e7e9", icon_hover="#49bdd3", icon_disabled="#737880",
    banner_bg="#1b1c1f", banner_dot="#49bdd3", banner_halo="#1b1c1f", banner_logo_ink="", banner_toggle_ink="#e3e8ea",
    banner_wave=((0.00, "#1a8a8a"), (0.35, "#2a8aa6"), (0.70, "#3a6aa6"), (1.00, "#4a5a9a")),
    banner_wave_alpha=0.85, banner_halo_alpha=0, banner_zone=0.40, banner_subtitle_ink="#79b3c2",
)

# UVR Teal: the wave's own green-teal, deep in the field, bright in the accent.
UVR_TEAL = Theme(
    name="UVR Teal",
    bg="#0a1819", bg_raised="#10262a", bg_sunken="#061011", card_bg="#0d2023",
    border="#1f4348", border_soft="#163034",
    accent="#1fb2a4", accent_bright="#4fd3c5", accent_dim="#135650", accent_faint="#0f3a38",
    text="#e3f0ee", text_dim="#93b0ad", text_faint="#5f7d7a", heading="#6fbcb3",
    accent_text="#0a1819", selection_text="#0a1819",
    danger="#b85555", danger_text="#e89090", warning="#cfae55", success="#5fb27c",
    console_text=CONSOLE_GREY,
    icon="#e3f0ee", icon_hover="#4fd3c5", icon_disabled="#5f7d7a",
    banner_bg="#0a1819", banner_dot="#4fd3c5", banner_halo="#0a1819", banner_logo_ink="", banner_toggle_ink="#dcebe8",
    banner_wave=((0.00, "#0a8a6a"), (0.35, "#0f8f84"), (0.70, "#128096"), (1.00, "#145a8a")),
    banner_wave_alpha=0.95, banner_halo_alpha=0, banner_zone=0.32, banner_subtitle_ink="#6fbcb3",
)

# UVR Violet: a deep plum page, a soft lavender
# accent, and waves that read as violet from end to end: soft orchid on the left, violet in the
# middle, royal purple and indigo on the right, no teal anywhere. Quiet and warm, nothing neon: the
# accent is a pastel, the surfaces stay dark.
UVR_VIOLET = Theme(
    name="UVR Violet",
    bg="#121019", bg_raised="#1a1724", bg_sunken="#0c0b11", card_bg="#161320",
    border="#2f2a40", border_soft="#231f31",
    accent="#8b7bd8", accent_bright="#a89bea", accent_dim="#3b3466", accent_faint="#262040",
    text="#ebe8f2", text_dim="#a19cb4", text_faint="#737090", heading="#a897dc",
    accent_text="#121019", selection_text="#121019",
    danger="#b04f5c", danger_text="#e08a94", warning="#cfae58", success="#5fae82",
    console_text=CONSOLE_GREY,
    icon="#ebe8f2", icon_hover="#a89bea", icon_disabled="#737090",
    banner_bg="#121019", banner_dot="#a89bea", banner_halo="#121019", banner_logo_ink="", banner_toggle_ink="#e6e1f2",
    banner_wave=((0.00, "#926fc0"), (0.25, "#7a57b4"), (0.50, "#6443ab"), (0.75, "#4b3a9c"), (1.00, "#36317a")),
    banner_wave_alpha=0.92, banner_halo_alpha=0, banner_zone=0.35, banner_subtitle_ink="#a897dc",
    banner_mark_hue=250.0, banner_six_lift=0.30,
)

# UVR Ultra Dark: UVR Dark on a true black page, for OLED screens and dark rooms. The page and the banner are
# pure black, the controls sit one quiet step above it, the edges are a shade softer than UVR Dark's, and the
# text is a touch below UVR Dark's so nothing glares. The logo's teal stays the accent.
UVR_ULTRA_DARK = replace(
    UVR_DARK, name="UVR Ultra Dark",
    bg="#000000", bg_raised="#0a0a0b", bg_sunken="#000000", card_bg="#060607",
    border="#1e1e22", border_soft="#141417",
    accent_dim="#0b3d48", accent_faint="#09252b",
    text="#dededf", text_dim="#86868d", text_faint="#66666e",
    accent_text="#000000", selection_text="#000000",
    console_bg="#000000", console_frame="#0a0a0b",
    icon="#dededf", icon_disabled="#66666e",
    banner_bg="#000000", banner_halo="#000000", banner_toggle_ink="#d5dee2",
    segment_bg="#000000", segment_border="#86868d",
)

# UVR Amber: a warm near black page with an amber accent, and waves that run from gold through amber to a
# burnt orange, no teal anywhere. Warm and calm, nothing neon: the amber is the colour of a valve's glow.
AMBER_WAVE = ((0.00, "#f5ab3b"), (0.30, "#d98218"), (0.60, "#c06a1e"), (1.00, "#9a4c20"))
UVR_AMBER = Theme(
    name="UVR Amber",
    bg="#0c0a08", bg_raised="#181410", bg_sunken="#070605", card_bg="#120f0c",
    border="#332a1f", border_soft="#241d15",
    accent="#d98218", accent_bright="#f5ab3b", accent_dim="#5e360c", accent_faint="#33200a",
    text="#efeae0", text_dim="#b0a691", text_faint="#7a715f", heading="#d49f5c",
    accent_text="#0c0a08", selection_text="#0c0a08",
    danger="#b8554a", danger_text="#e89080", warning="#e3cf7a", success="#5fae7a",
    console_text=CONSOLE_GREY,
    icon="#efeae0", icon_hover="#f5ab3b", icon_disabled="#7a715f",
    banner_bg="#0c0a08", banner_dot="#f5ab3b", banner_halo="#0c0a08", banner_logo_ink="", banner_toggle_ink="#efe6d6",
    banner_wave=AMBER_WAVE, banner_wave_alpha=0.92, banner_halo_alpha=0, banner_zone=0.35,
    banner_subtitle_ink="#d49f5c", banner_mark_hue=33.0, banner_six_lift=0.30,
)

# The three other themes of the website's design (v6.0.2), each on the design's own colours.
# UVR Obsidian: a cool blue black page with a clear cyan teal, the website's own default look.
OBSIDIAN_WAVE = ((0.00, "#128f8c"), (0.35, "#1c95a8"), (0.70, "#1e7cb8"), (1.00, "#1e64b8"))
UVR_OBSIDIAN = Theme(
    name="UVR Obsidian",
    bg="#090b0d", bg_raised="#121619", bg_sunken="#050709", card_bg="#0d1013",
    border="#272d33", border_soft="#1a1f24",
    accent="#1c95a8", accent_bright="#2ec4d6", accent_dim="#0d3e4a", accent_faint="#0b2a33",
    text="#e8edf1", text_dim="#a2aeb8", text_faint="#697580", heading="#58a6b6",
    accent_text="#090b0d", selection_text="#090b0d",
    danger="#b54f4f", danger_text="#e68888", warning="#cfaa50", success="#52ab76",
    console_text=CONSOLE_GREY,
    icon="#e8edf1", icon_hover="#2ec4d6", icon_disabled="#697580",
    banner_bg="#090b0d", banner_dot="#2ec4d6", banner_halo="#090b0d", banner_logo_ink="", banner_toggle_ink="#dde7ec",
    banner_wave=OBSIDIAN_WAVE, banner_wave_alpha=0.95, banner_halo_alpha=0, banner_zone=0.35,
    banner_subtitle_ink="#58a6b6",
)

# UVR Cobalt: a deep blue black page with a bright cobalt blue, and waves from cyan to royal blue.
COBALT_WAVE = ((0.00, "#22c3ee"), (0.35, "#2f9df6"), (0.70, "#2f7df6"), (1.00, "#2a4fc0"))
UVR_COBALT = Theme(
    name="UVR Cobalt",
    bg="#080b10", bg_raised="#111622", bg_sunken="#05070b", card_bg="#0c1018",
    border="#262e42", border_soft="#19202e",
    accent="#2f7df6", accent_bright="#53b3ff", accent_dim="#143872", accent_faint="#101f3c",
    text="#e8edf6", text_dim="#9eabc0", text_faint="#6a7689", heading="#6ea9e6",
    accent_text="#080b10", selection_text="#080b10",
    danger="#b85050", danger_text="#e88a8a", warning="#d1ad52", success="#55b07a",
    console_text=CONSOLE_GREY,
    icon="#e8edf6", icon_hover="#53b3ff", icon_disabled="#6a7689",
    banner_bg="#080b10", banner_dot="#53b3ff", banner_halo="#080b10", banner_logo_ink="", banner_toggle_ink="#dfe7f2",
    banner_wave=COBALT_WAVE, banner_wave_alpha=0.92, banner_halo_alpha=0, banner_zone=0.35,
    banner_subtitle_ink="#6ea9e6", banner_mark_hue=216.0, banner_six_lift=0.35,
)

# UVR Emerald: a deep green black page with an emerald green, and waves from mint through emerald to sea blue.
EMERALD_WAVE = ((0.00, "#34d399"), (0.35, "#10a370"), (0.70, "#0e9a94"), (1.00, "#0e86c4"))
UVR_EMERALD = Theme(
    name="UVR Emerald",
    bg="#080c0a", bg_raised="#111915", bg_sunken="#050806", card_bg="#0c120f",
    border="#25342d", border_soft="#18231e",
    accent="#10a370", accent_bright="#34d399", accent_dim="#0b4632", accent_faint="#0b2c21",
    text="#e6f0eb", text_dim="#9bb0a6", text_faint="#66796f", heading="#58b896",
    accent_text="#080c0a", selection_text="#080c0a",
    danger="#b85555", danger_text="#e89090", warning="#cfae55", success="#5fb27c",
    console_text=CONSOLE_GREY,
    icon="#e6f0eb", icon_hover="#34d399", icon_disabled="#66796f",
    banner_bg="#080c0a", banner_dot="#34d399", banner_halo="#080c0a", banner_logo_ink="", banner_toggle_ink="#dcebe4",
    banner_wave=EMERALD_WAVE, banner_wave_alpha=0.92, banner_halo_alpha=0, banner_zone=0.35,
    banner_subtitle_ink="#58b896", banner_mark_hue=159.0, banner_six_lift=0.25,
)

# The light family: three light bodies under a true light masthead. Each light theme
# owns its masthead the way the dark themes do: the field is a pale tint of the theme, a step lighter
# than the page; the wordmark and the glyph are redrawn in a deep shade of the theme's own colour (deep
# teal, deep navy, deep plum: never near black, never light enough to wash out); the gradient 6 stays as
# drawn (its hue turned to the theme's family); the subtitle is the theme's accent; the waves
# are the theme's own gradient at about half opacity (dark enough to see them move), and they
# all but vanish behind the logo (a keep of 0.10 over a wider plateau: dark lines of the same hue
# crossing the deep lettering make it look dirty), and a thin edge in the
# field's colour around every stroke of the logo keeps a passing line off the letters. From
# under the subtitle the field dissolves into the page, continuing under the banner to the foot of the
# workflow selector (``banner_fade`` is the most of the banner's own height it may take), never on a
# hard line. The bodies are light interfaces in their own right with a firm contrast: a light neutral
# page a step darker than the white controls, defined borders, near black text, a solid accent Start
# button and a solid accent for the chosen workflow.
_LIGHT_MASTHEAD = dict(
    banner_halo_alpha=0, banner_halo_under=False, banner_zone=0.10, banner_zone_plateau=0.55, banner_fade=0.30,
    banner_glyph_lift=0.45, banner_logo_knockout=3.0,
)
PEARL_WAVE = ((0.00, "#3b93d6"), (0.30, "#3377c4"), (0.60, "#2d5aa8"), (1.00, "#2a3f8c"))

# UVR Light: neutral light grey page, the logo's teal as the accent (darkened to read on white), navy
# in the console. Clean and minimal. Its masthead is a pale teal white, deep teal lettering.
UVR_LIGHT = Theme(
    name="UVR Light",
    bg="#e7eae9", bg_raised="#ffffff", bg_sunken="#dde2e3", card_bg="#f6f7f6",
    border="#a9b3b9", border_soft="#cdd4d8",
    accent="#0b687b", accent_bright="#095667", accent_dim="#bcdbe3", accent_faint="#cbe2e9",
    text="#14191d", text_dim="#434d55", text_faint="#626c74", heading="#1c5d6d",
    accent_text="#ffffff", selection_text="#ffffff",
    danger="#b3433d", danger_text="#9d342f", warning="#7c560c", success="#2b7549",
    console_text="#505457",
    icon="#22292f", icon_hover="#0b687b", icon_disabled="#8a939a",
    primary_bg="#0b687b", primary_text="#ffffff", primary_hover="#095869", primary_pressed="#074855",
    console_bg="#fbfcfb", waveform="#6d7a83", waveform_played="#0b687b", playhead="#14191d",
    banner_bg="#f5f8f8", banner_halo="#f5f8f8", banner_toggle_ink="#1f3d45", banner_logo_ink="#1c4a55",
    banner_wave=DESIGN_WAVE, banner_wave_alpha=0.55, banner_dot="#7fbccb", banner_subtitle_ink="#0b687b",
    is_dark=False, **_LIGHT_MASTHEAD,
)

# UVR Pearl: cool pearl, silver and light blue grey, restrained slate and blue accenting. Sophisticated.
# Its masthead is a pale blue white with deep navy lettering and sky to steel blue waves.
UVR_PEARL = Theme(
    name="UVR Pearl",
    bg="#e3e8ed", bg_raised="#ffffff", bg_sunken="#d8dfe6", card_bg="#f4f6f9",
    border="#a8b4c0", border_soft="#cbd3dc",
    accent="#30609a", accent_bright="#254c7e", accent_dim="#c2d4ea", accent_faint="#cfdcec",
    text="#131b25", text_dim="#3f4b59", text_faint="#5e6a78", heading="#2e4f74",
    accent_text="#ffffff", selection_text="#ffffff",
    danger="#ae413e", danger_text="#99322e", warning="#7b560f", success="#2c744b",
    console_text="#505457",
    icon="#212a35", icon_hover="#30609a", icon_disabled="#848f9b",
    primary_bg="#30609a", primary_text="#ffffff", primary_hover="#295285", primary_pressed="#21436d",
    console_bg="#fafbfd", waveform="#64737f", waveform_played="#30609a", playhead="#131b25",
    banner_bg="#f4f7fb", banner_halo="#f4f7fb", banner_toggle_ink="#1f3552", banner_logo_ink="#1f3a60",
    banner_wave=PEARL_WAVE, banner_wave_alpha=0.55, banner_dot="#93b6df", banner_subtitle_ink="#30609a",
    banner_mark_hue=211.0,
    is_dark=False, **_LIGHT_MASTHEAD,
)

# UVR Lavender: soft lavender grey surfaces, muted violet and plum accenting. Elegant, never childish
# or neon, no pale lavender text anywhere. Its masthead is a pale lavender white, deep plum lettering.
UVR_LAVENDER = Theme(
    name="UVR Lavender",
    bg="#e9e5ee", bg_raised="#ffffff", bg_sunken="#ded8e5", card_bg="#f6f4f9",
    border="#b5abc2", border_soft="#d3cbdc",
    accent="#634799", accent_bright="#4f377f", accent_dim="#d6cbe8", accent_faint="#ddd3ec",
    text="#1b1724", text_dim="#4b4558", text_faint="#686277", heading="#553f80",
    accent_text="#ffffff", selection_text="#ffffff",
    danger="#ad4350", danger_text="#97343f", warning="#7c560c", success="#2d744e",
    console_text="#505457",
    icon="#27222f", icon_hover="#634799", icon_disabled="#8c8697",
    primary_bg="#634799", primary_text="#ffffff", primary_hover="#553c85", primary_pressed="#46316f",
    console_bg="#fcfbfd", waveform="#7a7388", waveform_played="#634799", playhead="#1b1724",
    banner_bg="#f7f4fa", banner_halo="#f7f4fa", banner_toggle_ink="#382a56", banner_logo_ink="#3a2964",
    banner_wave=UVR_VIOLET.banner_wave, banner_wave_alpha=0.55, banner_dot="#bfaee6", banner_subtitle_ink="#634799",
    banner_mark_hue=262.0,
    is_dark=False, **_LIGHT_MASTHEAD,
)

# The light counterparts of the other dark themes (every dark theme has a light one).
# Built like the three above, each in its dark theme's own colours. The names are one
# constant each, so a rename is one line.
CLASSIC_LIGHT_NAME = "UVR Classic Light"
SILVER_NAME = "UVR Silver"
SEAFOAM_NAME = "UVR Seafoam"

# UVR Classic Light: UVR Classic in daylight. UVR5's plain greys with no tint, the logo's teal deepened to
# read on white, and Classic's own Montserrat, Questrial and capital headings. Its masthead is a pale grey
# white with deep teal lettering and the design's own waves, as UVR Classic shares UVR Dark's.
UVR_CLASSIC_LIGHT = Theme(
    name=CLASSIC_LIGHT_NAME,
    bg="#e8e8ea", bg_raised="#ffffff", bg_sunken="#dcdcdf", card_bg="#f5f5f6",
    border="#a8abb1", border_soft="#cfd0d4",
    accent="#0e6a80", accent_bright="#0b586a", accent_dim="#bad8e0", accent_faint="#cae1e8",
    text="#151719", text_dim="#44474c", text_faint="#63666c", heading="#22606f",
    accent_text="#ffffff", selection_text="#ffffff",
    danger="#b3433d", danger_text="#9d342f", warning="#7c560c", success="#2b7549",
    console_text="#505457",
    icon="#222428", icon_hover="#0e6a80", icon_disabled="#8b8e94",
    primary_bg="#0e6a80", primary_text="#ffffff", primary_hover="#0c5a6c", primary_pressed="#094957",
    console_bg="#fbfbfc", waveform="#6e737a", waveform_played="#0e6a80", playhead="#151719",
    banner_bg="#f4f7f8", banner_halo="#f4f7f8", banner_toggle_ink="#22383f", banner_logo_ink="#17414d",
    banner_wave=DESIGN_WAVE, banner_wave_alpha=0.55, banner_dot="#86bccb", banner_subtitle_ink="#0e6a80",
    main_font=CLASSIC_MAIN_FONT, label_font=CLASSIC_LABEL_FONT, section_weight=400, section_pt=8.5,
    uppercase_headings=True,
    is_dark=False, **_LIGHT_MASTHEAD,
)

# UVR Silver: UVR Graphite in daylight. Cool neutral silver greys and Graphite's steel teal, quieter and
# greyer than UVR Light's. Its masthead is a pale steel white with deep steel lettering and Graphite's
# teal to slate blue waves.
UVR_SILVER = Theme(
    name=SILVER_NAME,
    bg="#e4e6e9", bg_raised="#ffffff", bg_sunken="#d8dbe0", card_bg="#f4f5f7",
    border="#a6adb5", border_soft="#cbd0d6",
    accent="#33606f", accent_bright="#2a4f5c", accent_dim="#c5d6dc", accent_faint="#d3e0e5",
    text="#15191d", text_dim="#41484f", text_faint="#61686f", heading="#3a5a66",
    accent_text="#ffffff", selection_text="#ffffff",
    danger="#b3433d", danger_text="#9d342f", warning="#7c560c", success="#286f46",
    console_text="#505457",
    icon="#22282e", icon_hover="#33606f", icon_disabled="#8a9198",
    primary_bg="#33606f", primary_text="#ffffff", primary_hover="#2c5361", primary_pressed="#244551",
    console_bg="#fbfbfc", waveform="#6b747c", waveform_played="#33606f", playhead="#15191d",
    banner_bg="#f5f7f9", banner_halo="#f5f7f9", banner_toggle_ink="#24363e", banner_logo_ink="#22404b",
    banner_wave=UVR_GRAPHITE.banner_wave, banner_wave_alpha=0.55, banner_dot="#9ab8c4", banner_subtitle_ink="#33606f",
    is_dark=False, **_LIGHT_MASTHEAD,
)

# UVR Seafoam: UVR Teal in daylight. Pale sea green greys and Teal's green teal, deepened to read on white,
# greener than UVR Light's blue teal. Its masthead is a pale mint white with deep sea green lettering and
# Teal's own waves.
UVR_SEAFOAM = Theme(
    name=SEAFOAM_NAME,
    bg="#e3ebe8", bg_raised="#ffffff", bg_sunken="#d7e1de", card_bg="#f4f8f6",
    border="#a5b6b1", border_soft="#c9d6d2",
    accent="#0f6e66", accent_bright="#0b5a53", accent_dim="#bfe0da", accent_faint="#cfe7e2",
    text="#131a19", text_dim="#3f4d4a", text_faint="#5e6d6a", heading="#2b6159",
    accent_text="#ffffff", selection_text="#ffffff",
    danger="#b3433d", danger_text="#9d342f", warning="#7c560c", success="#2b7549",
    console_text="#505457",
    icon="#1f2928", icon_hover="#0f6e66", icon_disabled="#82918e",
    primary_bg="#0f6e66", primary_text="#ffffff", primary_hover="#0c5e57", primary_pressed="#0a4d47",
    console_bg="#fbfcfc", waveform="#687a76", waveform_played="#0f6e66", playhead="#131a19",
    banner_bg="#f3f9f7", banner_halo="#f3f9f7", banner_toggle_ink="#1f3c38", banner_logo_ink="#164a44",
    banner_wave=UVR_TEAL.banner_wave, banner_wave_alpha=0.55, banner_dot="#86c8bc", banner_subtitle_ink="#0f6e66",
    is_dark=False, **_LIGHT_MASTHEAD,
)

ULTRA_LIGHT_NAME = "UVR Ultra Light"
AMBER_LIGHT_NAME = "UVR Amber Light"

# UVR Ultra Light: UVR Ultra Dark in daylight, and the brightest of the light family. A near white page under
# pure white controls, the firmest edges and the darkest text of the light themes, and UVR Light's teal.
UVR_ULTRA_LIGHT = replace(
    UVR_LIGHT, name=ULTRA_LIGHT_NAME,
    bg="#f3f4f5", bg_raised="#ffffff", bg_sunken="#e8eaec", card_bg="#fbfbfc",
    border="#9ea6ac", border_soft="#cfd4d8",
    accent="#0a6577", accent_bright="#085363", accent_dim="#bcdbe3", accent_faint="#d3e7ec",
    text="#0b0e10", text_dim="#3b444b", text_faint="#59636a", heading="#1c5d6d",
    icon="#161b1f", icon_hover="#0a6577", icon_disabled="#89929a",
    primary_bg="#0a6577", primary_hover="#085566", primary_pressed="#064552",
    console_bg="#ffffff", waveform="#66737c", waveform_played="#0a6577", playhead="#0b0e10",
    banner_bg="#ffffff", banner_halo="#ffffff", banner_toggle_ink="#1b3840", banner_logo_ink="#17434e",
    banner_dot="#7fbccb", banner_subtitle_ink="#0a6577",
)

# UVR Amber Light: UVR Amber in daylight. A warm off-white page (a restrained tint, as on every light theme) under white controls, and the amber deepened to
# a dark honey so it reads on white (the Start button and the chosen workflow carry white text on it). Its
# masthead is a pale cream with deep brown lettering and Amber's own gold to burnt orange waves.
UVR_AMBER_LIGHT = Theme(
    name=AMBER_LIGHT_NAME,
    bg="#ebe7e2", bg_raised="#ffffff", bg_sunken="#e0dbd3", card_bg="#f8f6f2",
    border="#b6ab97", border_soft="#d5ccbb",
    accent="#8c5200", accent_bright="#744400", accent_dim="#f3d9a8", accent_faint="#ffdbb8",
    text="#1c1810", text_dim="#4c4538", text_faint="#695f4f", heading="#6f4e12",
    accent_text="#ffffff", selection_text="#ffffff",
    danger="#b3433d", danger_text="#9d342f", warning="#7a4a10", success="#2b7549",
    console_text="#505457",
    icon="#29241a", icon_hover="#8c5200", icon_disabled="#928a7a",
    primary_bg="#8c5200", primary_text="#ffffff", primary_hover="#7a4700", primary_pressed="#663b00",
    console_bg="#fdfcf9", waveform="#7c7463", waveform_played="#8c5200", playhead="#1c1810",
    banner_bg="#faf7f0", banner_halo="#faf7f0", banner_toggle_ink="#4a3a1a", banner_logo_ink="#573b0c",
    banner_wave=AMBER_WAVE, banner_wave_alpha=0.55, banner_dot="#e3b864", banner_subtitle_ink="#8c5200",
    banner_mark_hue=35.0,
    is_dark=False, **_LIGHT_MASTHEAD,
)

OBSIDIAN_LIGHT_NAME = "UVR Obsidian Light"
COBALT_LIGHT_NAME = "UVR Cobalt Light"
EMERALD_LIGHT_NAME = "UVR Emerald Light"

# UVR Obsidian Light: UVR Obsidian in daylight, the website design's own light look. A cool blue white page
# under white controls and Obsidian's cyan teal, deepened to read on white.
UVR_OBSIDIAN_LIGHT = Theme(
    name=OBSIDIAN_LIGHT_NAME,
    bg="#eef1f3", bg_raised="#ffffff", bg_sunken="#e2e7ea", card_bg="#f7f9fa",
    border="#a5afb7", border_soft="#cdd4d9",
    accent="#0f6f80", accent_bright="#0b5a68", accent_dim="#bfdde3", accent_faint="#d2e8ec",
    text="#10171e", text_dim="#3f4c57", text_faint="#5f6c77", heading="#1d5f6c",
    accent_text="#ffffff", selection_text="#ffffff",
    danger="#b3433d", danger_text="#9d342f", warning="#7c560c", success="#2b7549",
    console_text="#505457",
    icon="#1c242b", icon_hover="#0f6f80", icon_disabled="#88939c",
    primary_bg="#0f6f80", primary_text="#ffffff", primary_hover="#0c5f6e", primary_pressed="#094e5a",
    console_bg="#fbfcfd", waveform="#67757f", waveform_played="#0f6f80", playhead="#10171e",
    banner_bg="#f6f9fa", banner_halo="#f6f9fa", banner_toggle_ink="#1c3a42", banner_logo_ink="#143d49",
    banner_wave=OBSIDIAN_WAVE, banner_wave_alpha=0.55, banner_dot="#7fc0cc", banner_subtitle_ink="#0f6f80",
    is_dark=False, **_LIGHT_MASTHEAD,
)

# UVR Cobalt Light: UVR Cobalt in daylight. A cool grey white page under white controls and a deep cobalt blue,
# brighter and bluer than UVR Pearl's slate. Its masthead is a pale blue white with deep cobalt lettering.
UVR_COBALT_LIGHT = Theme(
    name=COBALT_LIGHT_NAME,
    bg="#e6e9ed", bg_raised="#ffffff", bg_sunken="#dadee4", card_bg="#f5f6f9",
    border="#a7b0bd", border_soft="#ccd2db",
    accent="#1c5abf", accent_bright="#184ea6", accent_dim="#c3d5f2", accent_faint="#d3e0f6",
    text="#111926", text_dim="#3d4a5c", text_faint="#5c6879", heading="#254f8f",
    accent_text="#ffffff", selection_text="#ffffff",
    danger="#ae413e", danger_text="#99322e", warning="#7b560f", success="#2c744b",
    console_text="#505457",
    icon="#1e2733", icon_hover="#1c5abf", icon_disabled="#858f9c",
    primary_bg="#1c5abf", primary_text="#ffffff", primary_hover="#1a52ad", primary_pressed="#154490",
    console_bg="#fafbfd", waveform="#627080", waveform_played="#1c5abf", playhead="#111926",
    banner_bg="#f4f7fc", banner_halo="#f4f7fc", banner_toggle_ink="#1c335a", banner_logo_ink="#1a3a70",
    banner_wave=COBALT_WAVE, banner_wave_alpha=0.55, banner_dot="#8fb4ec", banner_subtitle_ink="#1c5abf",
    banner_mark_hue=217.0,
    is_dark=False, **_LIGHT_MASTHEAD,
)

# UVR Emerald Light: UVR Emerald in daylight. A pale green white page under white controls and a deep emerald,
# greener than UVR Seafoam's teal. Its masthead is a pale mint white with deep green lettering.
UVR_EMERALD_LIGHT = Theme(
    name=EMERALD_LIGHT_NAME,
    bg="#e9eeeb", bg_raised="#ffffff", bg_sunken="#dce3df", card_bg="#f6f9f7",
    border="#a6b5ad", border_soft="#cbd6d0",
    accent="#0b6b4a", accent_bright="#095a3e", accent_dim="#bfe3d3", accent_faint="#d0ebde",
    text="#111a16", text_dim="#3d4d45", text_faint="#5c6d64", heading="#1f5f47",
    accent_text="#ffffff", selection_text="#ffffff",
    danger="#b3433d", danger_text="#9d342f", warning="#7c560c", success="#2b7549",
    console_text="#505457",
    icon="#1d2823", icon_hover="#0b6b4a", icon_disabled="#84928a",
    primary_bg="#0b6b4a", primary_text="#ffffff", primary_hover="#095c40", primary_pressed="#074c35",
    console_bg="#fbfcfb", waveform="#66786f", waveform_played="#0b6b4a", playhead="#111a16",
    banner_bg="#f3f9f6", banner_halo="#f3f9f6", banner_toggle_ink="#1b3d30", banner_logo_ink="#124a36",
    banner_wave=EMERALD_WAVE, banner_wave_alpha=0.55, banner_dot="#86cdb0", banner_subtitle_ink="#0b6b4a",
    banner_mark_hue=159.0,
    is_dark=False, **_LIGHT_MASTHEAD,
)

# The light family's secondary buttons against its fields (in light mode the fields blend too much
# into these buttons otherwise, so they take the dark family's contrast). Three
# looks, chosen by one letter:
#   "A" the dark family's pattern: the key on the page's own colour with a dark faint-text edge,
#       the fields stay white boxes (in use)
#   "B" a white key with the dark faint-text edge
#   "C" a key tinted with the theme's colour, its edge half accent and half faint text
#   ""  a white key with the fields' edge
LIGHT_KEY_CHOICE = "A"


def _light_keys(t: Theme, choice: str = LIGHT_KEY_CHOICE) -> Theme:
    if choice == "A":
        return replace(t, key_bg=t.bg, key_edge=t.text_faint)
    if choice == "B":
        return replace(t, key_bg=t.bg_raised, key_edge=t.text_faint)
    if choice == "C":
        def mix(c1: str, c2: str, k: float) -> str:     # theme._mix comes later in this module
            a, b = QColor(c1), QColor(c2)
            return QColor(round(a.red() * k + b.red() * (1 - k)), round(a.green() * k + b.green() * (1 - k)),
                          round(a.blue() * k + b.blue() * (1 - k))).name()
        return replace(t, key_bg=mix(t.accent_faint, t.bg_raised, 0.55), key_edge=mix(t.accent, t.text_faint, 0.5))
    return t


def contrast_ratio(a: str, b: str) -> float:
    """WCAG contrast ratio between two colors."""

    def luminance(color: str) -> float:
        c = QColor(color)
        channels = []
        for v in (c.redF(), c.greenF(), c.blueF()):
            channels.append(v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4)
        r, g, bl = channels
        return 0.2126 * r + 0.7152 * g + 0.0722 * bl

    la, lb = luminance(a), luminance(b)
    light, dark = max(la, lb), min(la, lb)
    return (light + 0.05) / (dark + 0.05)


def _mix_early(c1: str, c2: str, k: float) -> str:
    """k of c1 and the rest of c2 (theme._mix comes later in this module)."""
    a, b = QColor(c1), QColor(c2)
    return QColor(round(a.red() * k + b.red() * (1 - k)), round(a.green() * k + b.green() * (1 - k)),
                  round(a.blue() * k + b.blue() * (1 - k))).name()


# The light family's controls, each kind its own look (the file fields and the console must read
# apart from the dropdowns, and Select Input, Select Output and Select Audio must resemble the
# other buttons in the application). Skin only. The looks:
#   ""  the look of option A above
# "3" is in use
#   "1" recessed fields: the path boxes a shade below the page with a firmer edge, the dropdowns and
#       the buttons white keys with the field edge (the app's other buttons), the console a pale card
#   "2" white fields, tinted dropdowns: the path boxes white with a dark edge, the dropdowns a faint
#       tint of the theme's colour, the buttons white keys, the console a pale card
#   "3" tinted fields: the path boxes a faint tint of the theme's colour with a tinted edge, the
#       dropdowns and buttons white keys, the console sunk below the page
LIGHT_KINDS_CHOICE = "3"


def _light_kinds(t: Theme, choice: str = LIGHT_KINDS_CHOICE) -> Theme:
    m = _mix_early
    keys = dict(key_bg=t.bg_raised, key_edge=t.border)          # exactly the app's other bordered buttons
    if choice == "1":
        return replace(t, **keys, path_bg=m(t.bg_sunken, t.bg, 0.7), path_edge=m(t.border, t.text_faint, 0.45),
                       combo_bg=t.bg_raised, combo_edge=t.border,
                       console_bg=m(t.bg_raised, t.bg, 0.6), console_frame=t.border)
    if choice == "2":
        return replace(t, **keys, path_bg=t.bg_raised, path_edge=m(t.border, t.text_faint, 0.4),
                       combo_bg=m(t.accent_faint, t.bg_raised, 0.45), combo_edge=m(t.accent, t.border, 0.3),
                       console_bg=m(t.bg_raised, t.bg, 0.6), console_frame=t.border)
    if choice == "3":
        # the console's notes a little deeper on the deeper console, as far as the light family's
        # contrast table asks (6.9 to 1)
        ink = QColor(t.console_text)
        for _ in range(40):
            if contrast_ratio(ink.name(), t.bg_sunken) >= 6.9:
                break
            h, sat, lightness, a = ink.getHsl()
            ink.setHsl(h, sat, max(0, lightness - 2), a)
        # the path boxes on the console's own colour and edge
        return replace(t, **keys, path_bg=t.bg_sunken, path_edge=t.border,
                       combo_bg=t.bg_raised, combo_edge=t.border,
                       console_bg=t.bg_sunken, console_frame=t.border, console_text=ink.name())
    return t


(UVR_LIGHT, UVR_PEARL, UVR_LAVENDER, UVR_CLASSIC_LIGHT, UVR_SILVER, UVR_SEAFOAM, UVR_ULTRA_LIGHT,
 UVR_AMBER_LIGHT, UVR_OBSIDIAN_LIGHT, UVR_COBALT_LIGHT, UVR_EMERALD_LIGHT) = (
    _light_kinds(_light_keys(t)) for t in (UVR_LIGHT, UVR_PEARL, UVR_LAVENDER, UVR_CLASSIC_LIGHT, UVR_SILVER, UVR_SEAFOAM,
                                           UVR_ULTRA_LIGHT, UVR_AMBER_LIGHT, UVR_OBSIDIAN_LIGHT, UVR_COBALT_LIGHT,
                                           UVR_EMERALD_LIGHT))




def _console_as_field(t: Theme) -> Theme:
    """The dark family's console on the path fields' own fill and edge, so it reads as a
    field and not as the page. UVR5's text colour and size stay, except where a lighter field would
    take the grey under 4.5 to 1 (UVR Graphite, UVR Teal): there it is lifted only that far."""
    text = QColor(t.console_text)
    for _ in range(40):
        if contrast_ratio(text.name(), t.bg_raised) >= 4.5:
            break
        h, sat, lightness, a = text.getHsl()
        text.setHsl(h, sat, min(255, lightness + 2), a)
    return replace(t, console_bg=t.bg_raised, console_frame=t.border, console_frame_px=1, console_text=text.name())


(UVR_DARK, UVR_CLASSIC, UVR_MIDNIGHT, UVR_GRAPHITE, UVR_TEAL, UVR_VIOLET, UVR_ULTRA_DARK, UVR_AMBER, UVR_OBSIDIAN,
 UVR_COBALT, UVR_EMERALD) = (
    _console_as_field(t) for t in (UVR_DARK, UVR_CLASSIC, UVR_MIDNIGHT, UVR_GRAPHITE, UVR_TEAL, UVR_VIOLET,
                                   UVR_ULTRA_DARK, UVR_AMBER, UVR_OBSIDIAN, UVR_COBALT, UVR_EMERALD))

# Labels and console notes. The
# small headings over the controls are a soft tone of each theme's own colour, quieter than the accent
# (the accent should not do two jobs): the full accent is for what is chosen or can be
# used. The console's notes take a quiet tone of the same family. UVR Classic keeps UVR5's own teal
# headings and grey notes. Every surface, border and other grey is exactly as its theme gives it.
# Applied last, over anything the steps above worked out.
LABEL_AND_CONSOLE = {
    "UVR Dark": ("#6d9eac", "#8b9ea5"),
    "UVR Classic": ("#178da9", "#898b8e"),
    "UVR Midnight": ("#7aa7ba", "#8fa3b3"),
    "UVR Graphite": ("#86b0bb", "#9aabb2"),
    "UVR Teal": ("#78b5ad", "#8fb0aa"),
    "UVR Violet": ("#a79cd0", "#a49dbd"),
    "UVR Ultra Dark": ("#6d9eac", "#8b9ea5"),
    "UVR Amber": ("#cfa268", "#aba08b"),
    "UVR Obsidian": ("#6fa3b0", "#8fa1a9"),
    "UVR Cobalt": ("#7aa6d8", "#93a3b8"),
    "UVR Emerald": ("#6bb598", "#93aba0"),
    "UVR Light": ("#2f6470", "#34474d"),
    "UVR Pearl": ("#3d5878", "#374558"),
    "UVR Lavender": ("#5c4c82", "#453d5a"),
    CLASSIC_LIGHT_NAME: ("#22606f", "#3a4448"),
    SILVER_NAME: ("#3a5a66", "#3a464d"),
    SEAFOAM_NAME: ("#2b6159", "#344a46"),
    ULTRA_LIGHT_NAME: ("#2f6470", "#2f4046"),
    AMBER_LIGHT_NAME: ("#6f4e12", "#4a4234"),
    OBSIDIAN_LIGHT_NAME: ("#2c626d", "#33464c"),
    COBALT_LIGHT_NAME: ("#34558a", "#374459"),
    EMERALD_LIGHT_NAME: ("#2a6350", "#34493f"),
}


def _studied(t: "Theme") -> "Theme":
    heading, console = LABEL_AND_CONSOLE[t.name]
    return replace(t, heading=heading, console_text=console)


(UVR_DARK, UVR_CLASSIC, UVR_MIDNIGHT, UVR_GRAPHITE, UVR_TEAL, UVR_VIOLET, UVR_LIGHT, UVR_PEARL, UVR_LAVENDER,
 UVR_CLASSIC_LIGHT, UVR_SILVER, UVR_SEAFOAM, UVR_ULTRA_DARK, UVR_AMBER, UVR_ULTRA_LIGHT, UVR_AMBER_LIGHT,
 UVR_OBSIDIAN, UVR_COBALT, UVR_EMERALD, UVR_OBSIDIAN_LIGHT, UVR_COBALT_LIGHT, UVR_EMERALD_LIGHT) = (
    _studied(t) for t in (UVR_DARK, UVR_CLASSIC, UVR_MIDNIGHT, UVR_GRAPHITE, UVR_TEAL, UVR_VIOLET,
                          UVR_LIGHT, UVR_PEARL, UVR_LAVENDER, UVR_CLASSIC_LIGHT, UVR_SILVER, UVR_SEAFOAM,
                          UVR_ULTRA_DARK, UVR_AMBER, UVR_ULTRA_LIGHT, UVR_AMBER_LIGHT,
                          UVR_OBSIDIAN, UVR_COBALT, UVR_EMERALD, UVR_OBSIDIAN_LIGHT, UVR_COBALT_LIGHT,
                          UVR_EMERALD_LIGHT))

# the dark themes first, then the light family, each light theme in the place of its dark counterpart
THEMES: dict[str, Theme] = {t.name: t for t in (UVR_DARK, UVR_ULTRA_DARK, UVR_OBSIDIAN, UVR_CLASSIC, UVR_MIDNIGHT,
                                                 UVR_GRAPHITE, UVR_TEAL, UVR_VIOLET, UVR_AMBER, UVR_COBALT, UVR_EMERALD,
                                                 UVR_LIGHT, UVR_ULTRA_LIGHT, UVR_OBSIDIAN_LIGHT, UVR_CLASSIC_LIGHT,
                                                 UVR_PEARL, UVR_SILVER, UVR_SEAFOAM, UVR_LAVENDER, UVR_AMBER_LIGHT,
                                                 UVR_COBALT_LIGHT, UVR_EMERALD_LIGHT)}
DEFAULT_THEME = UVR_DARK.name
LIGHT_THEMES: tuple[str, ...] = tuple(t.name for t in THEMES.values() if not t.is_dark)
DARK_THEMES: tuple[str, ...] = tuple(t.name for t in THEMES.values() if t.is_dark)

# Every dark theme has its own light counterpart, and every light theme its dark one
# (from UVR Violet the switch goes to UVR Lavender, and so on). The banner's sun and moon
# goes from a theme to its counterpart and back, whichever way the theme was chosen.
THEME_PAIRS: tuple[tuple[str, str], ...] = (
    (UVR_DARK.name, UVR_LIGHT.name),
    (UVR_ULTRA_DARK.name, UVR_ULTRA_LIGHT.name),
    (UVR_OBSIDIAN.name, UVR_OBSIDIAN_LIGHT.name),
    (UVR_CLASSIC.name, UVR_CLASSIC_LIGHT.name),
    (UVR_MIDNIGHT.name, UVR_PEARL.name),
    (UVR_GRAPHITE.name, UVR_SILVER.name),
    (UVR_TEAL.name, UVR_SEAFOAM.name),
    (UVR_VIOLET.name, UVR_LAVENDER.name),
    (UVR_AMBER.name, UVR_AMBER_LIGHT.name),
    (UVR_COBALT.name, UVR_COBALT_LIGHT.name),
    (UVR_EMERALD.name, UVR_EMERALD_LIGHT.name),
)


def counterpart(name: str) -> str:
    """The theme the sun and moon switch goes to from ``name``: its pair, or UVR Light from a dark theme
    and UVR Dark from a light one when it has none (an unknown name counts as dark)."""
    for dark, light in THEME_PAIRS:
        if name == dark:
            return light
        if name == light:
            return dark
    t = THEMES.get(name)
    return UVR_DARK.name if t is not None and not t.is_dark else UVR_LIGHT.name

# Scale choices offered in the settings: label -> factor
SCALE_OPTIONS: dict[str, float] = {"Compact": 0.9, "Normal": 1.0, "Larger": 1.15, "Extra Large": 1.3, "Huge": 1.5}
DEFAULT_SCALE = 1.0
MAX_SCALE = max(SCALE_OPTIONS.values())

# Default theme colors as plain constants, for code that runs before an application exists.
BG = UVR_DARK.bg
BG_RAISED = UVR_DARK.bg_raised
BG_SUNKEN = UVR_DARK.bg_sunken
BORDER = UVR_DARK.border
BORDER_SOFT = UVR_DARK.border_soft
ACCENT = UVR_DARK.accent
ACCENT_BRIGHT = UVR_DARK.accent_bright
ACCENT_DIM = UVR_DARK.accent_dim
ACCENT_FAINT = UVR_DARK.accent_faint
TEXT = UVR_DARK.text
TEXT_DIM = UVR_DARK.text_dim
TEXT_FAINT = UVR_DARK.text_faint
DANGER = UVR_DARK.danger


class _Notifier(QObject):
    """``changed`` fires after apply_theme restyled the application (theme or scale)."""

    changed = Signal()


notifier = _Notifier()

_fonts_loaded: dict[str, str] = {}
_japanese_first = False         # UVR is in Japanese (prefer_japanese)
_current: Theme = UVR_DARK
_current_scale: float = DEFAULT_SCALE
_strong_outlines: bool = False     # High contrast outlines: the border tokens step up
_scaled: tuple[Theme, float, bool, Theme] | None = None     # (theme, scale, outlines, the copy): made once per change


def current() -> Theme:
    """The theme in use, with the current scale applied to its sizes. The scaled copy is made once
    per theme and scale (a 63 field copy, asked for thousands of times per
    layout pass) and is frozen, so one instance serves every caller. With High contrast outlines on
    the copy draws every control's border in the theme's ``text_faint`` (at
    least 3.3 to 1 against every surface) and the soft border in the usual border, and
    nothing else of the palette changes."""
    global _scaled
    if _scaled is None or _scaled[0] is not _current or _scaled[1] != _current_scale or _scaled[2] != _strong_outlines:
        copy = _current.scaled(_current_scale)
        if _strong_outlines:
            copy = replace(copy, border=copy.text_faint, border_soft=copy.border)
        _scaled = (_current, _current_scale, _strong_outlines, copy)
    return _scaled[3]


def set_strong_outlines(on: bool) -> None:
    """High contrast outlines on or off. The caller re-applies the theme (``apply_theme``) so the
    stylesheet and the hand painted widgets follow: a setting change does that through the window."""
    global _strong_outlines
    _strong_outlines = bool(on)


def strong_outlines() -> bool:
    return _strong_outlines


def metrics() -> Theme:
    """Alias of current(): the scaled sizes (control_height, icon_size, gaps) for hand sized widgets."""
    return current()


def current_name() -> str:
    return _current.name


def current_scale() -> float:
    return _current_scale


def is_dark() -> bool:
    return _current.is_dark


def scale_label(scale: float) -> str:
    for label, value in SCALE_OPTIONS.items():
        if abs(value - scale) < 0.01:
            return label
    return "Normal"


# ------------------------------------------------------------------ heading case
# UVR5 wrote its headings in capitals (CHOOSE MODEL, SELECT SAVED SETTINGS). The strings are
# kept as they were, for the presets, the help and the translators; the themes decide how they
# are set. Words that are names keep their own spelling in mixed case.
_HEADING_WORDS = {
    "MDX-NET": "MDX-Net", "MDX": "MDX", "MDX23C": "MDX23C", "VR": "VR", "UVR": "UVR", "GPU": "GPU", "CPU": "CPU",
    "HZ": "Hz", "KHZ": "kHz", "DB": "dB", "TTA": "TTA", "MP3": "MP3", "WAV": "WAV", "FLAC": "FLAC", "SCNET": "SCNet",
    "BS-ROFORMER": "BS-Roformer", "MEL-BAND": "Mel-Band", "ROFORMER": "Roformer", "DEMUCS": "Demucs",
    "APOLLO": "Apollo", "BANDIT": "Bandit", "FFMPEG": "FFmpeg", "FFT": "FFT", "STFT": "STFT", "AI": "AI", "ID": "ID",
    "URL": "URL", "API": "API", "OK": "OK", "DENOISE": "DeNoise", "DEECHO": "DeEcho", "DEREVERB": "DeReverb",
    "BPM": "BPM", "UNIVERSR": "UniverSR", "MEDLEYVOX": "MedleyVox", "AUDIOSR": "AudioSR", "ODE": "ODE", "DDIM": "DDIM",
    "MIDI": "MIDI", "MUSCRIPTOR": "MuScriptor",
    "DIRECTML": "DirectML", "ONNX": "ONNX", "CUDA": "CUDA", "ROCM": "ROCm",
}
_SMALL_WORDS = {"A", "AN", "AND", "AS", "AT", "BY", "FOR", "IN", "OF", "ON", "OR", "THE", "TO", "WITH"}


def _mixed_word(word: str, first: bool, sentence: bool = False) -> str:
    """One whitespace separated word of a capital heading, in mixed case. ``sentence`` keeps every
    word after the first in small letters (names and units still keep their own spelling)."""
    head = word.lstrip("([\"'")
    lead = word[: len(word) - len(head)]
    core = head.rstrip(")]:\"',.")
    tail = head[len(core):]
    if not core:
        return word
    if core in _HEADING_WORDS:
        return lead + _HEADING_WORDS[core] + tail
    if any(ch.isdigit() for ch in core):
        return word
    if lead.startswith("(") and len(core) == 1:
        return lead + core.lower() + tail      # STEM(S) -> Stem(s)
    if not first and (sentence or core in _SMALL_WORDS):
        return lead + core.lower() + tail
    parts = [p[:1].upper() + p[1:].lower() if p and not (sentence and i) else p.lower() for i, p in enumerate(core.split("-"))]
    return lead + "-".join(parts) + tail


def mixed_case(text: str) -> str:
    """A capital heading (CHOOSE MODEL) in mixed case (Choose Model). Text that is not all capitals
    is already in the case its author (or translator) chose and comes back as it is. Every word
    capitalised is an English habit: in another language the heading is in sentence case, the
    way its translators write their mixed case labels ("Choisir un outil audio", not "Choisir Un
    Outil Audio")."""
    if not text or text != text.upper() or not any(ch.isalpha() for ch in text):
        return text
    if any(ch >= "\u1100" for ch in text if ch.isalpha()):
        return text         # Chinese and Korean have no capitals: "EQ 匹配" is as its translator wrote it
    from uvr6.ui import i18n  # here, not at the top: i18n is loaded after the theme in some tools
    language = i18n.current_language().lower()
    sentence = not (language.startswith("en") or language == "pseudo")  # pseudo stands in for English
    words = text.split(" ")
    return " ".join(_mixed_word(w, i == 0, sentence) for i, w in enumerate(words))


def heading_text(text: str) -> str:
    """A heading's words in mixed case (Choose Model). A theme with capital headings shows them in
    capitals through the label's font (uvr6.ui.caps_headings), never by changing the words: a screen
    reader then reads words, not letters, and every translation stays as its translator wrote it."""
    return mixed_case(text)



def load_fonts() -> None:
    """Register the bundled fonts once. A family whose file is missing or fails to load
    is left to the system (``font_family`` then falls back to the platform stack)."""
    global _fonts_loaded
    if _fonts_loaded:
        return
    loaded: dict[str, str] = {}
    for file_name, family in BUNDLED_FONTS.items():
        path = RESOURCES / "fonts" / file_name
        if not path.is_file():
            continue
        font_id = QFontDatabase.addApplicationFont(str(path))
        families = QFontDatabase.applicationFontFamilies(font_id) if font_id >= 0 else []
        if families and family not in loaded:
            loaded[family] = families[0]
    _fonts_loaded = loaded or {"__none__": ""}
    _substitute_cjk(_text_families())


def _text_families() -> list[str]:
    """Every family UVR6's text is set in: the bundled ones and the platform's."""
    return list(_fonts_loaded.values()) + list(BUNDLED_FONTS.values()) + list(SYSTEM_FONT_STACK) + list(FIXED_PITCH_STACK)


def japanese_family() -> str:
    """The first family of JAPANESE_FONT_STACK that is installed, "" when none is."""
    installed = _installed_families()
    return next((f for f in JAPANESE_FONT_STACK if f in installed), "")


def prefer_japanese(on: bool) -> None:
    """UVR is in Japanese, or no longer (i18n.install_translator). Before the fonts are loaded this is only
    remembered. After it, the substitutes are put in their new order, and Qt is made to forget the fonts it
    has already built, or a text size already in use would keep its old characters until the next start."""
    global _japanese_first
    if on == _japanese_first:
        return
    _japanese_first = on
    if not _fonts_loaded or QGuiApplication.instance() is None or not japanese_family():
        return
    ours = {f.lower() for f in (cjk_family(), korean_family(), japanese_family())}    # Qt gives them back in lower case
    for family in dict.fromkeys(_text_families()):
        if family:
            others = [f for f in QFont.substitutes(family) if f.lower() not in ours]
            QFont.removeSubstitutions(family)
            if others:
                QFont.insertSubstitutions(family, others)
    _substitute_cjk(_text_families())
    path = RESOURCES / "fonts" / "Questrial-Regular.ttf"
    if path.is_file():              # a font that comes and goes empties Qt's store of built fonts
        font_id = QFontDatabase.addApplicationFontFromData(path.read_bytes())
        if font_id >= 0:
            QFontDatabase.removeApplicationFont(font_id)


def cjk_family() -> str:
    """The first family of CJK_FONT_STACK that is installed, "" when none is (or no application exists yet)."""
    installed = _installed_families()
    return next((f for f in CJK_FONT_STACK if f in installed), "")


def korean_family() -> str:
    """The first family of KOREAN_FONT_STACK that is installed, "" when none is."""
    installed = _installed_families()
    return next((f for f in KOREAN_FONT_STACK if f in installed), "")


def _substitute_cjk(families: list[str]) -> None:
    """Chinese and Korean characters in any of ``families`` come from cjk_family() and korean_family(), and
    while UVR is in Japanese its characters come from japanese_family() first.
    A substitute is only asked for the characters a family lacks, so text in every other language looks
    and measures as before."""
    for cjk in ((japanese_family(),) if _japanese_first else ()) + (cjk_family(), korean_family()):
        if not cjk:
            continue
        for family in dict.fromkeys(families):
            if family and family != cjk and cjk.lower() not in (f.lower() for f in QFont.substitutes(family)):
                QFont.insertSubstitution(family, cjk)


def _installed_families() -> set[str]:
    """The font database needs a GUI application; before one exists nothing can be checked."""
    if QGuiApplication.instance() is None:
        return set()
    return set(QFontDatabase.families())


def _available(family: str) -> bool:
    return family in _fonts_loaded or family in _installed_families()


def font_family(wanted: str) -> str:
    """``wanted`` when it is bundled or installed, else the first system family that exists."""
    if _available(wanted) or QGuiApplication.instance() is None:
        return _fonts_loaded.get(wanted, wanted)
    installed = _installed_families()
    for candidate in SYSTEM_FONT_STACK:
        if candidate in installed:
            return candidate
    return wanted


def main_font_family() -> str:
    return font_family(_current.main_font)


def label_font_family() -> str:
    return font_family(_current.label_font)


def font_families(wanted: str) -> list[str]:
    """The family and its fallbacks, for QFont.setFamilies."""
    out = [font_family(wanted)]
    out.extend(f for f in SYSTEM_FONT_STACK if f not in out)
    return out


_svg_dir: Path = RESOURCES / "img"

# the padding above and below a row of the Ensemble model list, at scale 1.0: the stylesheet
# rule and the list's own row arithmetic (uvr6.ui.panels.ensemble) read this one number
MODEL_ROW_PADDING = 6


def _svg(name: str) -> str:
    return (_svg_dir / name).as_posix()


# The fixed pitch families of the Process Log and the Error Log (the "log" role), best first: the
# platform's own programming font where there is one, the system's fixed pitch font otherwise.
FIXED_PITCH_STACK = ("Cascadia Mono", "Consolas", "Menlo", "DejaVu Sans Mono")
_fixed_pitch: str = ""


def fixed_pitch_family() -> str:
    """The family the log pages are set in: the first of FIXED_PITCH_STACK that is installed, else
    what the platform calls its fixed pitch font. Resolved once per process (the font database does
    not change while UVR runs) and only once an application exists."""
    global _fixed_pitch
    if _fixed_pitch:
        return _fixed_pitch
    if QGuiApplication.instance() is None:
        return FIXED_PITCH_STACK[-1]
    installed = _installed_families()
    family = next((f for f in FIXED_PITCH_STACK if f in installed), "")
    if not family:
        family = QFontDatabase.systemFont(QFontDatabase.FixedFont).family() or FIXED_PITCH_STACK[-1]
    _fixed_pitch = family
    return family


HINT_EDGE_STRENGTH = 0.10   # how much of the text colour the edge of a help hint takes: a soft bubble, still seen on the dark themes
POPUP_EDGE_STRENGTH = 0.45  # how much of the focus edge colour the edge of an open list or menu takes


CONSOLE_FOCUS_EDGE = 0.18   # how far the console's edge moves toward the text while it holds the focus
# the hover edge, from the dim accent (0) to the full accent (1). The full accent,
# so the border is seen to fade in on hover: halfway, the edge under the
# pointer is fainter than a dark theme's resting key edge (2.9 to 1 against 3.7 to 1 on the page).
# The full accent reads 4.4 to 1 on UVR Dark and
# 6.4 to 1 on UVR Light, clearly brighter than every resting edge, and state_fade fades it in and out.
HOVER_EDGE = 1.0
# a little deeper on a dark theme (the full accent is too light a teal there):
# 80 percent of the way to the full accent, still a clear teal against the grey resting edge
HOVER_EDGE_DARK = 0.8
# A calm, neutral
# hover. A bordered control's own edge brightens a little toward the text colour and its fill lifts a
# hair the same way, no teal under the pointer. Teal stays for the states that mean something: the
# keyboard's focus, the chosen tab and segment, a ticked box, Start Processing, a press. One number
# each to tune.
HOVER_EDGE_LIFT = 0.12      # how far a control's edge moves toward the text colour under the pointer
HOVER_FILL_LIFT = 0.02      # how far its fill moves toward the text colour
# the light family a step stronger (the dark family's lift can barely be seen in
# light mode)
HOVER_EDGE_LIFT_LIGHT = 0.30
HOVER_FILL_LIFT_LIGHT = 0.045
# a chosen row in a list or a menu (a solid accent fill reads too heavy): the accent's own
# hue, see-through over the list
SELECT_ALPHA = 0.32
NEUTRAL_HANDLE_LIFT = 0.25      # a scroll bar or splitter handle under the pointer: this far from the border to the text
SELECT_ALPHA_LIGHT = 0.26
ROW_HOVER_ALPHA_LIGHT = 0.12    # a list row under the pointer on a light theme (clearly seen, never loud)
# Start Processing keeps its fill; its hover and press go this part of the way from the rest fill
# to the theme's primary_hover and primary_pressed colours
PRIMARY_HOVER_STRENGTH = 0.45
PRIMARY_PRESS_STRENGTH = 0.55
EDGE_SOFT = 0.35             # how much of its edge colour a light theme's hairline keeps
BOX_EDGE = 0.55              # a check box keeps a soft edge of its own: an empty box must still be found


def _luminance(color: str) -> float:
    c = QColor(color)
    parts = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in (c.redF(), c.greenF(), c.blueF())]
    return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2]


def contrast(a: str, b: str) -> float:
    """The WCAG contrast ratio of two colours (1 to 21)."""
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def control_fill(t: "Theme | None" = None) -> str:
    """The fill every button, dropdown and field wears: the theme's raised surface (a brighter
    grey is far too bright on the dark themes, and the light family keeps its white keys)."""
    t = t or current()
    return t.bg_raised


# How much of its edge colour a control shows at rest, the rest being the colour it sits on
# (fainter, almost transparent, still visible). The buttons' edge in UVR Dark reads 2.6 to 1 against the page, the light
# themes' 1.7 to 1: faint, still found. The edge under the pointer is not reduced, so the hover
# reads a little more. High contrast outlines keeps the full edges.
REST_EDGE = 0.7


def rest_edge(t: "Theme", edge: str, fill: str) -> str:
    """A control's 1 px edge at rest: ``REST_EDGE`` of its edge colour over the colour it sits on."""
    if strong_outlines() or not edge or not edge.startswith("#"):
        return edge
    base = fill if fill and fill.startswith("#") else t.bg       # a transparent key sits on the page
    return _mix(edge, base, REST_EDGE)


def box_edge(t: "Theme", fill: str) -> str:
    """A check box's edge: the theme's faint text colour (an empty box must
    still be found)."""
    return t.text_faint


def readable(fg: str, bg: str, toward: str, ratio: float = 4.5) -> str:
    """``fg`` on ``bg``, moved toward ``toward`` just far enough to read at ``ratio`` (WCAG AA text)."""
    for step in range(0, 101, 2):
        color = _mix(toward, fg, step / 100)
        if contrast(color, bg) >= ratio:
            return color
    return toward


def hover_edge_color(t: "Theme | None" = None, edge: str | None = None) -> str:
    """The edge a control shows under the pointer, faded in and out by uvr6.ui.state_fade: its own edge
    at rest (``edge``, the theme's control edge when None) brightened HOVER_EDGE_LIFT toward the text
    colour, never teal."""
    t = t or current()
    return _mix(t.text, edge or t.border, HOVER_EDGE_LIFT if t.is_dark else HOVER_EDGE_LIFT_LIGHT)


def hover_fill_color(t: "Theme | None" = None, fill: str | None = None) -> str:
    """The fill a control shows under the pointer: its own fill (``fill``, the control fill when None,
    the page under a transparent one) lifted HOVER_FILL_LIFT toward the text colour."""
    t = t or current()
    if not fill or fill == "transparent":
        fill = t.bg if fill == "transparent" else control_fill(t)
    return _mix(t.text, fill, HOVER_FILL_LIFT if t.is_dark else HOVER_FILL_LIFT_LIGHT)


LIGHT_DISABLED_EDGE = 0.5      # how much of the soft border a grayed control keeps over the page (light themes)


def light_disabled_rules(t: "Theme") -> str:
    """A grayed control on a light theme. An enabled control is a white key
    with its edge; a grayed one lies flat on the page, the page's own grey with a faded edge, so the two
    are told apart at a glance. Its text and icons keep the light family's disabled contrast
    (text_faint, icon_disabled). Last in the stylesheet: it wins over the rules above."""
    fill = t.bg
    edge = _mix(t.border_soft, t.bg, LIGHT_DISABLED_EDGE)
    kinds = ", ".join((
        "QPushButton:disabled", 'QPushButton[role="outline"]:disabled', 'QPushButton[role="primary"]:disabled',
        'QPushButton[dropdown="true"]:disabled', "QComboBox:disabled", "QLineEdit:disabled", "QSpinBox:disabled",
        "QDoubleSpinBox:disabled", 'QComboBox[role="quiet"]:disabled', 'QSpinBox[role="quiet"]:disabled',
        'QDoubleSpinBox[role="quiet"]:disabled', 'QLineEdit[role="path"]:disabled'))
    return (f"/* a grayed control on a light theme lies flat on the page (light_disabled_rules) */\n    "
            f"{kinds} {{ background-color: {fill}; border-color: {edge}; color: {t.text_faint}; }}\n    "
            # a grayed box keeps the border itself: flat on the page like the fields, its edge at 1.1 to 1
            # could not be found otherwise
            f"QCheckBox::indicator:disabled, QRadioButton::indicator:disabled, QCheckBox::indicator:checked:disabled "
            f"{{ background-color: {fill}; border-color: {t.border}; }}")


def rgba(color: str, alpha: float) -> str:
    """``color`` at ``alpha`` (0 to 1) as a stylesheet rgba() value."""
    c = QColor(color)
    return f"rgba({c.red()}, {c.green()}, {c.blue()}, {max(0, min(255, round(alpha * 255)))})"


def selection_color(t: "Theme | None" = None) -> str:
    """A chosen row's fill in a list or a menu: the accent, see-through (SELECT_ALPHA)."""
    t = t or current()
    return rgba(t.accent, SELECT_ALPHA if t.is_dark else SELECT_ALPHA_LIGHT)


def row_hover_color(t: "Theme | None" = None) -> str:
    """A list row under the pointer: the faint accent on a dark theme, a see-through accent on a light one."""
    t = t or current()
    return t.accent_faint if t.is_dark else rgba(t.accent, ROW_HOVER_ALPHA_LIGHT)


def hover_colors(t: "Theme") -> dict[str, str]:
    """Every hover edge and fill the stylesheet uses, by control kind."""
    ctl = control_fill(t)
    key_bg = t.key_bg or ("transparent" if t.is_dark else t.bg_raised)
    key_edge = t.key_edge or (t.text_faint if t.is_dark else t.border)
    out = {
        "edge": hover_edge_color(t, t.border), "fill": hover_fill_color(t, ctl),
        "key_edge": hover_edge_color(t, key_edge), "key_fill": hover_fill_color(t, key_bg),
        "box_edge": hover_edge_color(t, box_edge(t, ctl)),
        "quiet_fill": hover_fill_color(t, "transparent" if t.is_dark else ctl),
    }
    if t.combo_bg or t.combo_edge:
        out["combo_edge"] = hover_edge_color(t, t.resolved("combo_edge"))
        out["combo_fill"] = hover_fill_color(t, t.resolved("combo_bg"))
    if t.path_bg or t.path_edge:
        out["path_edge"] = hover_edge_color(t, t.resolved("path_edge"))
        out["path_fill"] = hover_fill_color(t, t.resolved("path_bg"))
    return out


def quiet_base(t: "Theme") -> str:
    """What a quiet dropdown's text sits on: the page on a dark theme (no fill), its fill on a light one."""
    return t.bg if t.is_dark else control_fill(t)


def derived_colors(t: "Theme") -> set[str]:
    """Every colour the stylesheet works out from a theme's own tokens (the borderless controls'
    fill, edges and lifts), so they can be told from a stray literal."""
    ctl = control_fill(t)
    key_bg = t.key_bg or ("transparent" if t.is_dark else t.bg_raised)
    key_edge = t.key_edge or (t.text_faint if t.is_dark else t.border)
    key_base = t.bg if key_bg == "transparent" else key_bg
    out = {ctl, rest_edge(t, t.border, ctl), rest_edge(t, key_edge, key_bg), _mix(t.text, ctl, HOVER_LIFT),
           _mix(t.text, ctl, PRESS_LIFT), _mix(t.text, t.bg, HOVER_LIFT), _mix(t.text, key_base, HOVER_LIFT),
           _mix(t.text, key_base, PRESS_LIFT), box_edge(t, ctl), readable(t.text_dim, quiet_base(t), t.text),
           hover_edge_color(t)} | set(hover_colors(t).values())
    out.add(_mix(t.text, t.border, NEUTRAL_HANDLE_LIFT))
    out |= {_mix(t.resolved("primary_hover"), t.resolved("primary_bg"), PRIMARY_HOVER_STRENGTH),
            _mix(t.resolved("primary_pressed"), t.resolved("primary_bg"), PRIMARY_PRESS_STRENGTH)}
    if not t.is_dark:
        out.add(_mix(t.border_soft, t.bg, LIGHT_DISABLED_EDGE))
    if t.path_bg or t.path_edge:
        out.add(rest_edge(t, t.resolved("path_edge"), t.resolved("path_bg")))
    if t.combo_bg or t.combo_edge:
        out.add(rest_edge(t, t.resolved("combo_edge"), t.resolved("combo_bg")))
    from uvr6.ui import popup_motion

    out.add(popup_motion.seam_color(t))     # the open box's edge on its list's side (_open_edge_rules)
    return {c.lower() for c in out if c and c.startswith("#")}


HOVER_LIFT = 0.07     # how far a control's fill moves toward the text colour under the pointer
PRESS_LIFT = 0.13     # and while it is pressed


def _mix(color: str, other: str, amount: float) -> str:
    """``amount`` of ``color`` over ``other``, as a #rrggbb colour."""
    a, b = QColor(color), QColor(other)
    parts = [round(x * amount + y * (1.0 - amount)) for x, y in ((a.red(), b.red()), (a.green(), b.green()), (a.blue(), b.blue()))]
    return "#{:02x}{:02x}{:02x}".format(*parts)


# the narrowest a message box's text is laid out (see the rule in stylesheet())
MESSAGE_BOX_TEXT_MIN = 470


def _open_edge_rules(t: Theme, popup_edge_color: str) -> tuple[str, str]:
    """The rules that give an open box or button the faint grey line (popup_motion.seam_color) as its
    edge on the side its list hangs from, in every state it can be in while open (focus, hover,
    pressed, quiet, editable, a filter on), so its own teal edge never shows at the join."""
    from uvr6.ui import popup_motion

    seam = t.border if strong_outlines() else popup_motion.seam_color(t)
    combo = ("QComboBox{a}:on", "QComboBox{a}:on:focus", "QComboBox{a}:on:hover", "QComboBox{a}:editable:on",
             "QComboBox{a}:editable:on:focus", 'QComboBox[role="quiet"]{a}:on', 'QComboBox[role="quiet"]{a}:on:focus',
             'QComboBox[role="quiet"]{a}:on:hover')
    button = ('QPushButton[popup_side="{s}"]', 'QPushButton[popup_side="{s}"]:hover', 'QPushButton[popup_side="{s}"]:focus',
              'QPushButton[popup_side="{s}"]:pressed', 'QPushButton[role="icon"][popup_side="{s}"]:hover',
              'QPushButton[role="icon"][active="true"][popup_side="{s}"]', 'QPushButton[dropdown="true"][popup_side="{s}"]',
              'QPushButton[dropdown="true"][popup_side="{s}"]:focus', 'QPushButton[dropdown="true"][popup_side="{s}"]:hover',
              'QPushButton[dropdown="true"][popup_side="{s}"]:pressed')
    below = ", ".join(sel.format(a="") for sel in combo)
    above = ", ".join(sel.format(a='[popup_side="above"]') for sel in combo)
    combos = (f"{below} {{ border-bottom-color: {seam}; }}\n    "
              f"{above} {{ border-top-color: {seam}; border-bottom-color: {popup_edge_color}; }}")
    buttons = (f'{", ".join(sel.format(s="below") for sel in button)} {{ border-bottom-color: {seam}; }}\n    '
               f'{", ".join(sel.format(s="above") for sel in button)} {{ border-top-color: {seam}; }}')
    return combos, buttons


def stylesheet(theme: Theme | None = None, scale: float | None = None) -> str:
    t = (theme or _current).scaled(scale if scale is not None else _current_scale)
    main = font_family(t.main_font)
    label = font_family(t.label_font)
    mono = fixed_pitch_family()
    check = _svg("check.svg")
    check_off = _svg("check_off.svg")
    arrow = _svg("arrow_down.svg")
    arrow_up = _svg("arrow_up.svg")
    arrow_faint = _svg("arrow_down_faint.svg")
    arrow_up_faint = _svg("arrow_up_faint.svg")
    radio = _svg("radio.svg")
    radio_off = _svg("radio_off.svg")
    factor = text_scale(t)       # the text size setting (a Mac's and a font's text factor out)
    pxi = lambda v: max(1, round(v * factor))  # noqa: E731  pixel sizes follow the font
    px = lambda v: f"{pxi(v)}px"  # noqa: E731
    # An open list or menu wears a quiet edge in the colour of a focused box's edge, mixed toward its
    # own background so it stays very subtle (without it the list blends into the
    # background). One pixel, more at the larger text sizes.
    popup_edge_color = _mix(t.accent_bright, t.bg_raised, POPUP_EDGE_STRENGTH)
    # 1 px at every text size, as the boxes and buttons a list or menu hangs from (their "1px solid"):
    # a 2 px list under a 1 px box would break the line at the join at the largest text
    popup_edge = f"1px solid {popup_edge_color}"
    open_edge_rules, open_button_edge_rules = _open_edge_rules(t, popup_edge_color)
    # A box is control_height tall in every font (exactly proportional when the
    # font is switched). Qt makes a box as tall as its line of text plus the padding, and a font with a
    # tall line (Quicksand, Rajdhani, IBM Plex Sans) stands 1 to 2 px over the buttons' and boxes' inside.
    # The padding above and below gives way to such a font, never the box.
    # A font whose line fits (the default, at every text size) gets the full paddings.
    text_line = body_line_height(t)
    # (a field and a dropdown keep one more pixel above and below their line than a button does)
    fit_v = lambda pad, own=0: (max(1, min(pxi(pad), (t.control_height - 2 - text_line - own) // 2))  # noqa: E731
                                if text_line else pxi(pad))
    input_v, button_v = fit_v(5, 2), fit_v(7)
    # A menu's rows keep the height they have in the theme's own font: Qt makes a row as tall as its line
    # plus the padding, so a picked font with a short line (Josefin Sans, 24 px against 27) or a tall one
    # (Rajdhani) would change every menu. Only a picked font gets the two values: the theme's own font
    # keeps the plain padding.
    own_line = own_line_height(t) if text_line else 0
    picked = bool(own_line) and t.name in THEMES and THEMES[t.name].main_font != t.main_font
    # The line a row is made for is never under 15 px times the text size (the default's own at Normal):
    # at Compact the font's line rounds down further than the text shrinks, and a menu's rows would stand
    # 22 px where 24 is in proportion.
    menu_line = max(own_line, pxi(15)) if picked else pxi(15)
    menu_v = max(0, min(pxi(6), (menu_line + 2 * pxi(6) - text_line) // 2)) if picked else pxi(6)
    menu_row = f" min-height: {menu_line + 2 * pxi(6) - 2 * menu_v}px;"
    pad_v, pad_h = f"{input_v}px", px(8)
    btn_pad_v, btn_pad_h = f"{button_v}px", px(14)
    # Every control ends up control_height tall: the QSS min-height is the inside of the box.
    input_inner = f"{max(10, t.control_height - 2 * input_v - 2)}px"
    button_inner = f"{max(10, t.control_height - 2 * button_v - 2)}px"
    # Icon buttons are squares of control_height: the same inside box for width and height.
    icon_inner = f"{max(10, t.control_height - 2 * pxi(5) - 2)}px"
    toggle_inner = f"{max(10, t.control_height - 2 * pxi(5) - 2)}px"
    ind = f"{t.indicator}px"
    radius = f"{t.radius}px"
    # the capital headings of UVR Classic carry UVR5's letter spacing, the mixed case ones none
    tracking = "1px" if t.uppercase_headings else "0px"
    label_pt, label_weight, label_tracking = label_look(t)
    label_line = label_line_height(t, label)
    title_tracking = "1px" if t.uppercase_headings else "0.2px"
    # the GROUP HEADING: SemiBold with a touch of tracking in mixed case, UVR5's
    # capitals at their own weight and spacing in UVR Classic
    heading_weight = t.section_weight if t.uppercase_headings else max(t.section_weight, 600)
    heading_tracking = "1px" if t.uppercase_headings else "0.3px"
    # the light family's own rules, built outside the f-string below so the
    # module still compiles on Python 3.11 (no nested f-strings with the same quotes)
    key_bg = t.key_bg or ("transparent" if t.is_dark else t.bg_raised)
    key_edge = t.key_edge or (t.text_faint if t.is_dark else t.border)
    # the hover and press looks: the fill alone lifts a little toward the text
    # colour (lighter on a dark theme, deeper on a light one), the edge stays as it is at rest, and
    # uvr6.ui.state_fade fades between them
    # borderless controls (the difference in colour is what separates
    # a dropdown or button from the background): every control is told apart by its fill, its 1 px
    # edge (kept, so no size changes) takes the fill's own tone, invisible on a dark theme and a soft
    # hairline on a light one, where a white control on the pale page needs a trace of a line
    ctl = control_fill(t)
    ctl_edge = rest_edge(t, t.border, ctl)
    key_edge = rest_edge(t, key_edge, key_bg)
    key_base = t.bg if key_bg == "transparent" else key_bg
    lift = _mix(t.text, ctl, HOVER_LIFT)
    press = _mix(t.text, ctl, PRESS_LIFT)
    page_lift = _mix(t.text, t.bg, HOVER_LIFT)
    key_lift = _mix(t.text, key_base, HOVER_LIFT)
    key_press = _mix(t.text, key_base, PRESS_LIFT)
    quiet_bg = "transparent" if t.is_dark else ctl
    # one hover edge for every kind of control
    hover_edge = hover_edge_color(t)
    hov = hover_colors(t)       # the neutral hover of each control kind
    hov_edge, hov_fill, hov_key_edge, hov_key_fill = hov["edge"], hov["fill"], hov["key_edge"], hov["key_fill"]
    hov_box_edge, hov_quiet_fill = hov["box_edge"], hov["quiet_fill"]
    sel = selection_color(t)            # a chosen row, see-through
    # the accent is for what is chosen or can be used:
    # a scroll bar or a splitter under the pointer is a neutral step, a light theme's empty progress track
    # the soft border (a pure white stripe would be the brightest line of the window)
    neutral_handle = _mix(t.text, t.border, NEUTRAL_HANDLE_LIFT)
    progress_track = t.bg_raised if t.is_dark else t.border_soft
    light_disabled = "" if t.is_dark else light_disabled_rules(t)
    row_hover = row_hover_color(t)
    primary_rest = t.resolved("primary_bg")
    primary_hover = _mix(t.resolved("primary_hover"), primary_rest, PRIMARY_HOVER_STRENGTH)
    primary_press = _mix(t.resolved("primary_pressed"), primary_rest, PRIMARY_PRESS_STRENGTH)
    hover_kinds = ""
    if "combo_edge" in hov:
        hover_kinds += f'QComboBox:hover {{ border-color: {hov["combo_edge"]}; background-color: {hov["combo_fill"]}; }}\n    '
    if "path_edge" in hov:
        hover_kinds += f'QLineEdit[role="path"]:hover {{ border-color: {hov["path_edge"]}; background-color: {hov["path_fill"]}; }}\n    '
    light_outline = "" if t.is_dark else (
        f'''QPushButton[role="outline"] {{ background-color: {key_bg}; border-color: {key_edge}; color: {t.text}; }}\n    QPushButton[role="outline"]:disabled {{ background-color: {t.bg}; }}''')
    light_segment = "" if t.is_dark else (
        f'''QPushButton[role="segment"]:checked, QPushButton[role="segment"]:checked:focus {{ color: {t.accent_text}; }}\n    QPushButton[role="segment"]:checked:hover {{ color: {t.accent_text}; }}''')
    # the path boxes and the dropdowns, each its own look where a theme gives one (before the hover,
    # focus, drop and invalid rules below, which still win)
    kinds = ""
    if t.path_bg or t.path_edge:
        kinds += f'QLineEdit[role="path"] {{ background-color: {t.resolved("path_bg")}; border-color: {rest_edge(t, t.resolved("path_edge"), t.resolved("path_bg"))}; }}\n    '
    if t.combo_bg or t.combo_edge:
        kinds += f'QComboBox {{ background-color: {t.resolved("combo_bg")}; border-color: {rest_edge(t, t.resolved("combo_edge"), t.resolved("combo_bg"))}; }}\n    '
    console_rest = t.console_frame or t.border_soft
    if not t.is_dark:
        console_rest = t.border         # the light family's console edge (light_console)
    # the console's one focus cue: its own edge moved a little toward the text, very faint,
    # never a fill, which would take the notes' contrast under 4.5
    console_key = _mix(t.text, console_rest, CONSOLE_FOCUS_EDGE)
    light_console = "" if t.is_dark else (
        f'''QPlainTextEdit[role="console"], QTextBrowser[role="console"] {{ border-color: {t.border}; }}''')
    return f"""
    QWidget {{
        background-color: {t.bg};
        color: {t.text};
        font-family: "{main}";
        font-size: {t.base_pt}pt;
        selection-background-color: {t.accent};
        selection-color: {t.selection_text};
    }}
    QMainWindow, QDialog {{ background-color: {t.bg}; }}
    QWidget#workflowNav {{ background-color: transparent; }}
    QToolTip {{
        background-color: {t.bg_raised};
        color: {t.text};
        /* a soft bubble: a faint edge close to its own fill, rounder corners and a little more room */
        border: 1px solid {_mix(t.text, t.bg_raised, HINT_EDGE_STRENGTH)};
        border-radius: {px(10)};    /* no sharp corners, round_popups.py */
        padding: {px(8)} {px(11)};
        font-size: {t.small_pt}pt;
    }}

    /* ---- labels: the typography roles. FIELD LABEL ("section"), GROUP HEADING
       ("drawer-heading" in the panels, "group-heading" in the windows), TITLE, the SUPPORTING lines
       ("hint", "status", "section-note": one style, three jobs) and CONDITION (a warning that holds) ---- */
    QLabel {{ background: transparent; }}
    QLabel:disabled {{ color: {t.text_faint}; }}
    QLabel[role="section"] {{
        color: {t.heading};
        font-family: "{label}";
        font-size: {label_pt}pt;
        font-weight: {label_weight};
        letter-spacing: {label_tracking};
        padding: 0px;
        min-height: {label_line}px;
    }}
    QLabel[role="section"]:disabled {{ color: {t.text_faint}; }}
    QLabel[role="drawer-heading"], QLabel[role="group-heading"] {{
        color: {t.heading};
        font-family: "{label}";
        font-size: {t.section_pt}pt;
        font-weight: {heading_weight};
        letter-spacing: {heading_tracking};
        padding: {px(4)} 0px 0px 0px;
        border-bottom: 1px solid {t.border_soft};
    }}
    QLabel[role="hint"] {{ color: {t.text_dim}; font-size: {t.small_pt}pt; }}
    QLabel[role="section-note"] {{
        color: {t.text_dim};
        font-size: {t.small_pt}pt;
        padding: {px(4)} 0px 0px 0px;
        border-bottom: 1px solid {t.border_soft};
    }}
    QLabel[role="menu-heading"] {{
        color: {t.heading};
        font-family: "{label}";
        font-size: {label_pt}pt;
        font-weight: {label_weight};
        letter-spacing: {label_tracking};
        padding: {px(6)} {px(10)} {px(2)} {px(10)};
        background: transparent;
    }}
    QLabel[role="title"] {{
        color: {t.text};
        font-family: "{label}";
        font-size: {t.title_pt}pt;
        font-weight: {max(t.section_weight, 500)};
        letter-spacing: {title_tracking};
    }}
    QLabel[role="status"] {{ color: {t.text_dim}; font-size: {t.small_pt}pt; }}
    QLabel[role="condition"] {{ color: {t.warning}; font-size: {t.small_pt}pt; font-weight: 500; }}
    QLabel[role="danger"] {{ color: {t.danger_text}; }}
    QLabel[role="success"] {{ color: {t.success}; }}
    QLabel[role="warning"] {{ color: {t.warning}; }}
    QLabel[role="value"] {{ color: {t.text}; }}
    QLabel[role="accent"] {{ color: {t.accent}; }}
    QLabel[role="emphasis"] {{ color: {t.text}; font-weight: 600; }}
    QLabel[silenced="true"] {{ color: {t.text_faint}; }}
    QLabel[role="strip"] {{
        color: {t.text_dim};
        background-color: {t.bg_raised};
        border-top: 1px solid {t.border_soft};
        padding: {px(6)} {t.margin}px;
        font-size: {t.small_pt}pt;
    }}
    /* the strip keeps its height between messages, in the page colour, so a message never moves the page */
    QLabel[role="strip"][empty="true"] {{ background-color: {t.bg}; border-top-color: {t.bg}; }}

    /* ---- buttons ---- */
    QPushButton {{
        background-color: {ctl};
        border: 1px solid {ctl_edge};
        border-radius: {radius};
        padding: {btn_pad_v} {btn_pad_h};
        min-height: {button_inner};
        color: {t.text};
    }}
    QPushButton:hover {{ border-color: {hov_edge}; background-color: {hov_fill}; }}
    QPushButton:pressed {{ background-color: {t.accent_faint}; }}
    /* the keyboard's focus is a ring only, never the Start Processing fill */
    QPushButton:focus {{ border: 1px solid {t.accent_bright}; background-color: {ctl}; }}
    /* a focused button under the pointer still lifts */
    QPushButton:focus:hover {{ border: 1px solid {t.accent_bright}; background-color: {hov_fill}; }}
    QPushButton:disabled {{ color: {t.text_faint}; border-color: {t.border_soft}; }}
    QPushButton:checked {{ background-color: {t.accent_dim}; border-color: {t.accent}; color: {t.text}; }}
    QPushButton[role="primary"] {{
        background-color: {t.resolved("primary_bg")};
        border: 1px solid {t.accent};
        color: {t.resolved("primary_text")};
        font-weight: 600;
        letter-spacing: {"0.5px" if t.uppercase_headings else "0px"};
        min-height: {button_inner};
    }}
    QPushButton[role="primary"]:hover {{ background-color: {primary_hover}; border-color: {primary_hover if t.primary_bg else t.accent}; color: {t.resolved("primary_text")}; }}
    QPushButton[role="primary"]:pressed {{ background-color: {primary_press}; color: {t.resolved("primary_text")}; }}
    QPushButton[role="primary"]:focus {{ border: 2px solid {t.accent_bright}; padding: {max(1, button_v - 1)}px {max(1, pxi(14) - 1)}px; }}
    QPushButton[role="primary"]:disabled {{ background-color: {t.bg_raised}; border-color: {t.border}; color: {t.text_faint}; }}
    QPushButton[role="outline"] {{
        background-color: {key_bg};
        border: 1px solid {key_edge};
        color: {t.text};
    }}
    QPushButton[role="outline"]:hover {{ border-color: {hov_key_edge}; background-color: {hov_key_fill}; }}
    QPushButton[role="outline"]:focus {{ border-color: {t.accent_bright}; background-color: {key_bg}; }}
    QPushButton[role="outline"]:pressed {{ background-color: {t.accent_dim}; }}
    QPushButton[role="outline"]:disabled {{ border-color: {t.border_soft}; }}
    /* the light family: a secondary button is a raised key with a defined edge
       on the light page, never a transparent outline that reads washed out */
    {light_outline}
    QPushButton[role="icon"] {{
        padding: {px(5)};
        min-width: {icon_inner};
        max-width: {icon_inner};
        min-height: {icon_inner};
        max-height: {icon_inner};
    }}
    QPushButton[role="icon"][active="true"] {{ background-color: {t.accent_dim}; border-color: {t.accent}; }}
    QPushButton[role="danger"]:hover {{ border-color: {t.danger}; color: {t.danger_text}; }}
    QPushButton[role="toggle"] {{
        padding: {px(5)};
        min-width: {toggle_inner};
        max-width: {toggle_inner};
        min-height: {toggle_inner};
        max-height: {toggle_inner};
        font-weight: 600;
    }}
    QPushButton[role="toggle"][wide="true"] {{ min-width: 0px; max-width: 4000px; padding: {px(5)} {px(10)}; }}
    QPushButton[role="toggle"]:focus {{ border-color: {t.accent_bright}; }}
    QPushButton[role="toggle"]:checked {{ background-color: {t.accent}; border-color: {t.accent}; color: {t.accent_text}; }}
    QPushButton[role="toggle"]:checked:focus {{ border-color: {t.accent_bright}; background-color: {t.accent}; color: {t.accent_text}; }}
    QPushButton[role="toggle"]:checked:hover {{ background-color: {t.accent_bright}; border-color: {t.accent_bright}; color: {t.accent_text}; }}
    QPushButton[role="disclosure"] {{
        background-color: transparent;
        border: none;
        border-top: 1px solid {t.border_soft};
        border-radius: 0px;
        padding: 0px;
        min-height: {t.control_height - 1}px;
        max-height: {t.control_height - 1}px;
        text-align: left;
        color: {t.text_dim};
    }}
    /* the bar's lit fill (hover, keyboard focus, press) is painted with rounded corners by the bar
       itself under its straight top line */
    QPushButton[role="disclosure"]:hover {{ background-color: transparent; border-top-color: {t.border_soft}; }}
    QPushButton[role="disclosure"]:focus {{ background-color: transparent; border-top-color: {t.accent_bright}; color: {t.text}; }}
    QPushButton[role="disclosure"]:checked {{ background-color: transparent; border-top-color: {t.border_soft}; }}
    QPushButton[role="disclosure"]:checked:hover {{ background-color: transparent; }}
    QPushButton[role="disclosure"]:checked:focus {{ background-color: transparent; border-top-color: {t.accent_bright}; }}
    QPushButton[role="disclosure"]:pressed {{ background-color: transparent; }}

    /* ---- segmented control: the container paints the frame and the chosen surface (snapped to whole
       device pixels, SegmentedControl.chosen_colors), a segment only its text and its hover ---- */
    QPushButton[role="segment"] {{
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: {max(2, t.radius - 1)}px;
        padding: 0px {px(8)};
        min-height: 0px;
        color: {t.text_dim};
        font-weight: 500;
    }}
    QPushButton[role="segment"]:hover {{ color: {t.text}; background-color: {hov_quiet_fill}; }}
    QPushButton[role="segment"]:focus {{ color: {t.accent_bright}; border-color: {t.accent_bright}; }}
    QPushButton[role="segment"]:checked:focus {{ color: {t.text}; border-color: transparent; }}
    QPushButton[role="segment"]:checked {{ background-color: transparent; border-color: transparent; color: {t.text}; font-weight: 600; }}
    QPushButton[role="segment"]:checked:hover {{ background-color: transparent; border-color: transparent; }}
    {light_segment}
    QPushButton[role="segment"]:disabled {{ color: {t.text_faint}; background-color: transparent; }}

    /* ---- inputs ---- */
    QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{
        background-color: {ctl};
        border: 1px solid {ctl_edge};
        border-radius: {radius};
        padding: {pad_v} {pad_h};
        min-height: {input_inner};
    }}
    /* every list drops directly under its field, left aligned, at the picker's own width, a scroll
       bar past maxVisibleItems (Fusion's overlay mode put the list over the field, shifted by the
       chosen row, and ignored both) */
    QComboBox {{ combobox-popup: 0; }}
    /* a typed box (every number dropdown) draws its text in a field that keeps Qt's own 2 px inner
       margin, so its text sat 2 px right of a word dropdown's in the same column: the typed box's left padding gives those 2 px back */
    QComboBox:editable {{ padding-left: {max(0, pxi(8) - 2)}px; }}
    {kinds}
    QComboBox:hover, QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover {{ border-color: {hov_edge}; background-color: {hov_fill}; }}
    {hover_kinds}
    QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:editable:focus {{ border-color: {t.accent_bright}; }}
    /* an open box and its list are one block: the box wears the list's edge, its corners on the list's side are square, and the
       list sits on the box's edge line (popup_motion.place_combo_popup), one thin line between them */
    QComboBox:on {{ border-color: {popup_edge_color}; }}
    QComboBox[popup_side="below"] {{ border-bottom-left-radius: 0px; border-bottom-right-radius: 0px; }}
    QComboBox[popup_side="above"] {{ border-top-left-radius: 0px; border-top-right-radius: 0px; }}
    QComboBox QAbstractItemView[popup_side="below"] {{ border-top-left-radius: 0px; border-top-right-radius: 0px; border-top-width: 1px; }}
    QComboBox QAbstractItemView[popup_side="above"] {{ border-bottom-left-radius: 0px; border-bottom-right-radius: 0px; border-bottom-width: 1px; }}
    /* the open box's edge on its list's side is the faint grey line itself. The list covers that edge once it is in place, but in its first frames, or a screen
       pixel off at 125 %, the box's own teal (open) or bright teal (focus) edge showed through. Strong
       enough to win over the focus, hover and quiet rules, and written at the very end of the
       stylesheet (open_edge_rules there), after every rule of the same weight */
    QComboBox:disabled, QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{ color: {t.text_faint}; border-color: {t.border_soft}; }}
    QLineEdit:read-only {{ color: {t.text_dim}; }}
    QLineEdit[invalid="true"], QComboBox[invalid="true"] {{ border-color: {t.danger}; }}
    /* a file row the files being dragged would land in */
    QLineEdit[drop_target="true"] {{ border-color: {t.accent_bright}; background-color: {t.accent_faint}; }}
    QSpinBox[offgrid="true"] {{ border-color: {t.warning}; }}
    QComboBox::drop-down {{
        border: none;
        width: {px(22)};
        subcontrol-origin: padding;
        subcontrol-position: center right;
    }}
    QComboBox::down-arrow {{ image: url("{arrow}"); width: {px(10)}; height: {px(10)}; }}
    QComboBox::down-arrow:disabled {{ image: none; }}
    /* a quiet dropdown (the output format): no fill on a dark page (the control surface on a light one,
       where every control sits on that surface), a soft frame, a faint chevron, until it is used */
    QComboBox[role="quiet"] {{ background-color: {quiet_bg}; border-color: {ctl_edge}; color: {readable(t.text_dim, quiet_base(t), t.text)}; }}
    QComboBox[role="quiet"]:hover {{ border-color: {hov_edge}; background-color: {hov_quiet_fill}; color: {t.text}; }}
    QComboBox[role="quiet"]:focus {{ border-color: {t.accent_bright}; color: {t.text}; }}
    QComboBox[role="quiet"]:on {{ border-color: {popup_edge_color}; color: {t.text}; }}
    QComboBox[role="quiet"]:disabled {{ border-color: {t.border_soft}; color: {t.text_faint}; }}
    QComboBox[role="quiet"]::down-arrow {{ image: url("{arrow_faint}"); width: {px(9)}; height: {px(9)}; }}
    /* the output format box: no right padding, so its name sits a few pixels from its arrow */
    QComboBox[tight="true"] {{ padding-right: 0px; }}
    /* a quiet number box (the BPM of a key and tempo line): the same style as the quiet dropdown beside it */
    QSpinBox[role="quiet"], QDoubleSpinBox[role="quiet"] {{ background-color: {"transparent" if t.is_dark else t.bg_raised}; border-color: {t.border}; color: {t.text_dim}; }}
    QSpinBox[role="quiet"]:hover, QDoubleSpinBox[role="quiet"]:hover {{ border-color: {hov_edge}; background-color: {hov_quiet_fill}; color: {t.text}; }}
    QSpinBox[role="quiet"]:focus, QDoubleSpinBox[role="quiet"]:focus {{ border-color: {t.accent_bright}; color: {t.text}; }}
    QSpinBox[role="quiet"]:disabled, QDoubleSpinBox[role="quiet"]:disabled {{ border-color: {t.border_soft}; color: {t.text_faint}; }}
    QComboBox QAbstractItemView {{
        background-color: {ctl};
        color: {t.text};
        border: {popup_edge};
        /* rounded away from its box, its side
           on the box square (the popup_side rules below). Its window has clear corners
           (popup_motion.round_window): an opaque one left a square of the list's colour outside the
           arc, the corner "hanging down" under the side edge */
        border-radius: {radius};
        selection-background-color: {sel};
        selection-color: {t.text};
        outline: none;
        padding: {px(4)};
    }}
    /* a chosen or hovered row is a soft rounded band inside the list, never a sharp bar; the list's padding keeps it off the edge */
    QComboBox QAbstractItemView::item {{ min-height: {px(24)}; padding: 2px {px(6)}; border-radius: {radius}; }}
    QComboBox QAbstractItemView::item:selected {{ background-color: {sel}; color: {t.text}; border-radius: {radius}; }}
    /* the open list wears its quiet frame, never the bright focus frame of a field */
    QComboBox QListView:focus, QComboBox QAbstractItemView:focus {{ border: {popup_edge}; }}
    QComboBox QLineEdit {{ border: none; padding: 0px; background: transparent; min-height: 0px; color: {t.text}; }}
    QComboBox QLineEdit:disabled {{ color: {t.text_faint}; }}
    QSpinBox, QDoubleSpinBox {{ padding-right: {px(26)}; max-height: {input_inner}; }}
    QSpinBox::up-button, QDoubleSpinBox::up-button {{
        subcontrol-origin: border;
        subcontrol-position: top right;
        width: {px(22)};
        border: none;
        border-left: 1px solid {t.border_soft};
        border-top-right-radius: {radius};
        background: transparent;
    }}
    QSpinBox::down-button, QDoubleSpinBox::down-button {{
        subcontrol-origin: border;
        subcontrol-position: bottom right;
        width: {px(22)};
        border: none;
        border-left: 1px solid {t.border_soft};
        border-bottom-right-radius: {radius};
        background: transparent;
    }}
    QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
    QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{ background-color: {hov_fill}; }}
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url("{arrow_up}"); width: {px(8)}; height: {px(8)}; }}
    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url("{arrow}"); width: {px(8)}; height: {px(8)}; }}
    QSpinBox::up-arrow:disabled, QSpinBox::up-arrow:off, QDoubleSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:off {{ image: url("{arrow_up_faint}"); }}
    QSpinBox::down-arrow:disabled, QSpinBox::down-arrow:off, QDoubleSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:off {{ image: url("{arrow_faint}"); }}

    /* ---- check and radio ---- */
    QCheckBox, QRadioButton {{ spacing: {px(8)}; background: transparent; padding: {px(2)} 0px; }}
    QCheckBox[role="column"] {{ min-height: {max(10, t.control_height - 4)}px; }}
    QCheckBox:hover, QRadioButton:hover {{ color: {t.text}; }}
    QCheckBox:disabled, QRadioButton:disabled {{ color: {t.text_faint}; }}
    QCheckBox::indicator, QRadioButton::indicator {{
        width: {ind}; height: {ind};
        border: 1px solid {box_edge(t, ctl)};
        background-color: {ctl};
    }}
    /* every check box the Download Center table's: its
       box on the raised surface, its edge, its radius and its tick (smooth_edges draws them round) */
    QCheckBox::indicator {{ border-radius: {px(3)}; background-color: {t.bg_raised}; border-color: {t.text_faint}; }}
    QRadioButton::indicator {{ border-radius: {max(6, t.indicator // 2)}px; }}
    QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color: {hov_box_edge}; background-color: {hov_fill}; }}
    QCheckBox:focus, QRadioButton:focus {{ color: {t.accent_bright}; }}
    QCheckBox::indicator:focus, QRadioButton::indicator:focus {{ border: 2px solid {t.accent_bright}; }}
    /* a checked box: the same thin outline on the box's own surface, the tick in
       the accent is the state; no filled square */
    QCheckBox::indicator:checked {{
        background-color: {t.bg_raised};
        border-color: {t.text_faint};
        image: url("{check}");
    }}
    QCheckBox::indicator:checked:hover {{ border-color: {hov_box_edge}; background-color: {hov_fill}; }}
    QRadioButton::indicator:checked {{
        background-color: {t.accent};
        border-color: {t.accent};
        image: url("{radio}");
    }}
    QRadioButton::indicator:checked:hover {{ background-color: {t.accent_bright}; border-color: {t.accent_bright}; }}
    /* a disabled box keeps an edge that can be found: on a dark theme the resting edge of the outlined
       buttons, quieter than a live box's. A light theme's grayed controls: light_disabled_rules */
    QCheckBox::indicator:disabled, QRadioButton::indicator:disabled {{ border-color: {key_edge if t.is_dark else t.border}; background-color: {t.bg}; }}
    QCheckBox::indicator:checked:disabled {{ background-color: {t.bg}; border-color: {key_edge if t.is_dark else t.border}; image: url("{check_off}"); }}
    QRadioButton::indicator:checked:disabled {{ background-color: {t.border}; border-color: {t.border}; image: url("{radio_off}"); }}

    /* ---- console, lists, progress ---- */
    QPlainTextEdit[role="console"], QTextBrowser[role="console"] {{
        background-color: {t.resolved("console_bg")};
        color: {t.console_text};
        border: {t.console_frame_px}px solid {t.console_frame or t.border_soft};
        border-radius: {radius};
        padding: {px(6)};
        font-size: {t.console_pt}pt;
        font-weight: 500;   /* Montserrat Medium: the notes a little bolder */
    }}
    {light_console}
    /* the console takes no bright ring, only
       "a very faint" cue while it holds the focus, by click or by key: its edge a little toward the
       text, faded in and out by ConsoleWidget through state_fade (consolefocus, set after Qt's :focus) */
    QPlainTextEdit[role="console"]:focus, QTextBrowser[role="console"]:focus {{ border-color: {console_rest}; }}
    QPlainTextEdit[role="console"][consolefocus="true"] {{ border-color: {console_key}; }}
    /* the LOG role: the Process Log and the Error Log pages, a fixed pitch reading
       surface on the console's field, framed, with the body text colour (the console keeps its own) */
    QPlainTextEdit[role="log"] {{
        background-color: {t.resolved("console_bg")};
        color: {t.text};
        border: 1px solid {t.border};
        border-radius: {radius};
        padding: {px(8)};
        font-family: "{mono}";
        font-size: {t.small_pt}pt;
        selection-background-color: {t.accent};
        selection-color: {t.selection_text};
    }}
    QPlainTextEdit[role="log"]:focus {{ border-color: {t.accent_bright}; }}
    QPlainTextEdit[role="log"] QScrollBar:vertical {{ background: transparent; }}
    QPlainTextEdit, QTextEdit {{ background-color: {t.bg_raised}; color: {t.text}; border: 1px solid {t.border}; border-radius: {radius}; }}
    QPlainTextEdit:focus, QTextEdit:focus {{ border-color: {t.accent_bright}; }}
    QTextBrowser {{ background-color: {t.bg}; border: none; }}
    QTextBrowser[role="page"] {{ background-color: {t.bg}; border: none; padding: {px(4)}; }}
    QListWidget, QListView, QTreeView, QTableView, QTableWidget {{
        background-color: {t.bg_raised};
        color: {t.text};
        border: 1px solid {t.border};
        border-radius: {radius};
        outline: none;
        padding: 2px;
    }}
    QListWidget:disabled, QListView:disabled {{ color: {t.text_faint}; border-color: {t.border_soft}; }}
    QListWidget:focus, QListView:focus, QTreeView:focus, QTableView:focus {{ border-color: {t.accent_bright}; }}
    QListWidget::item {{ padding: {px(4)} {px(6)}; border-radius: {px(3)}; }}
    QListWidget::item:selected {{ background-color: {sel}; color: {t.text}; }}
    QListWidget::item:hover {{ background-color: {row_hover}; }}
    QListWidget::item:disabled {{ color: {t.text_faint}; }}
    QListWidget::indicator {{ width: {ind}; height: {ind}; border: 1px solid {t.text_faint}; border-radius: {px(3)}; background-color: {t.bg_raised}; }}
    QListWidget::indicator:hover {{ border-color: {hov_box_edge}; }}
    QListWidget::indicator:checked {{ background-color: {t.bg_raised}; border-color: {t.text_faint}; image: url("{check}"); }}
    QListWidget::indicator:checked:disabled {{ background-color: {t.bg}; border-color: {t.border_soft}; image: url("{check_off}"); }}
    QListWidget::indicator:disabled {{ border-color: {t.border_soft}; background-color: {t.bg}; }}
    QListWidget[role="nav"] {{ background-color: {t.bg}; border: none; border-right: 1px solid {t.border_soft}; border-radius: 0px; padding: {px(8)} {px(4)}; }}
    QListWidget[role="nav"]:focus {{ border-right: 1px solid {t.border_soft}; }}
    QListWidget[role="nav"]::item:selected:focus {{ border-left: 3px solid {t.accent_bright}; background-color: {t.accent_dim}; }}
    QListWidget[role="nav"]::item {{ padding: {px(9)} {px(12)}; margin: 1px 0px; color: {t.text}; border-left: 3px solid transparent; }}
    QListWidget[role="nav"]::item:selected {{ background-color: {t.accent_faint}; border-left: 3px solid {t.accent}; color: {t.text}; }}
    QListWidget[role="nav"]::item:hover {{ background-color: {t.accent_faint}; }}
    QListWidget[role="nav"]::item:selected:hover {{ background-color: {t.accent_faint}; }}
    QListWidget[role="models"]::item {{ padding: {px(MODEL_ROW_PADDING)} {px(8)}; }}
    /* the Ensemble's Available Models: star, box and name close together */
    QListWidget#ensembleModels::item {{ padding: {px(MODEL_ROW_PADDING)} {px(3)}; }}
    /* a table of rows (the Download Center's models): the list's look, column by column. A row is hovered
       along its whole width, so its cells carry no radius of their own */
    QTreeView:disabled {{ color: {t.text_faint}; border-color: {t.border_soft}; }}
    QTreeView::item {{ padding: {px(4)} {px(6)}; }}
    QTreeView::item:selected {{ background-color: {sel}; color: {t.text}; }}
    QTreeView::item:hover {{ background-color: {row_hover}; }}
    QTreeView::item:disabled {{ color: {t.text_faint}; }}
    QTreeView::indicator {{ width: {ind}; height: {ind}; border: 1px solid {t.text_faint}; border-radius: {px(3)}; background-color: {t.bg_raised}; }}
    QTreeView::indicator:hover {{ border-color: {hov_box_edge}; }}
    QTreeView::indicator:checked {{ background-color: {t.bg_raised}; border-color: {t.text_faint}; image: url("{check}"); }}
    QTreeView::indicator:checked:disabled {{ background-color: {t.bg}; border-color: {t.border_soft}; image: url("{check_off}"); }}
    QTreeView::indicator:disabled {{ border-color: {t.border_soft}; background-color: {t.bg}; }}
    QTreeView[role="models"]::item {{ padding: {px(MODEL_ROW_PADDING)} {px(8)}; }}
    /* the scroll bar of a raised list (and of the open picker) sits on the list's own surface */
    QListWidget QScrollBar:vertical, QListView QScrollBar:vertical, QTreeView QScrollBar:vertical,
    QTableView QScrollBar:vertical, QComboBox QAbstractItemView QScrollBar:vertical {{ background: transparent; }}
    QFrame[role="sidebar"] {{ background-color: {t.bg}; border: none; border-right: 1px solid {t.border_soft}; }}
    QFrame[role="sidebar"] QListWidget[role="nav"] {{ border-right: none; }}
    QHeaderView::section {{ background-color: {t.bg}; color: {t.text_dim}; border: none; border-bottom: 1px solid {t.border_soft}; padding: {px(4)} {px(6)}; }}
    QHeaderView {{ background-color: {t.bg}; }}
    /* a header that sorts: the text brightens under the pointer, and the themed arrow shows the order
       (up for A to Z, down for Z to A) in the room the label leaves it */
    QTreeView QHeaderView::section {{ padding: {px(5)} {px(8)}; }}
    QTreeView QHeaderView::section:hover {{ color: {t.text}; }}
    QTreeView QHeaderView::section:disabled {{ color: {t.text_faint}; }}
    QHeaderView::up-arrow {{ image: url("{arrow_up}"); width: {px(9)}; height: {px(9)}; subcontrol-origin: content; subcontrol-position: center right; }}
    QHeaderView::down-arrow {{ image: url("{arrow}"); width: {px(9)}; height: {px(9)}; subcontrol-origin: content; subcontrol-position: center right; }}
    QHeaderView::up-arrow:disabled {{ image: url("{arrow_up_faint}"); }}
    QHeaderView::down-arrow:disabled {{ image: url("{arrow_faint}"); }}
    QTableCornerButton::section {{ background-color: {t.bg}; border: none; }}
    QTableView {{ gridline-color: {t.border_soft}; }}
    QTableView::item:selected {{ background-color: {sel}; color: {t.text}; }}
    QProgressBar {{
        background-color: {progress_track};
        border: none;
        border-radius: {px(3)};    /* a pill, round ends */
        max-height: {px(6)};
        text-align: center;
        color: {t.text};
    }}
    QProgressBar::chunk {{ background-color: {t.accent}; border-radius: {px(3)}; }}
    QProgressBar[role="download"] {{ max-height: {px(10)}; }}

    /* ---- misc ---- */
    QFrame[role="separator"] {{ background-color: {t.border_soft}; max-height: 1px; min-height: 1px; border: none; }}
    QFrame[role="card"] {{
        background-color: {t.card_bg};
        border: 1px solid {t.border_soft};
        border-radius: {px(6)};
    }}
    QFrame[role="drawer"] {{ background-color: {t.bg}; border: none; }}
    /* an anchored popup panel (the Inference Enhancements of the drawer) looks like an open dropdown
       list: the list's surface and the list's edge, hung on its button's
       edge line with the grey seam (enhancements.py, popup_motion.hang_from) */
    QFrame[role="popup"] {{ background-color: {t.bg_raised}; border: {popup_edge}; border-radius: {radius}; padding: 0px; }}
    /* rounded away from its button, square where it hangs from it (popup_motion.hang_from) */
    QFrame[role="popup"][popup_side="below"], QMenu[popup_side="below"] {{ border-top-left-radius: 0px; border-top-right-radius: 0px; }}
    QFrame[role="popup"][popup_side="above"], QMenu[popup_side="above"] {{ border-bottom-left-radius: 0px; border-bottom-right-radius: 0px; }}
    QFrame[role="popup"] > QWidget {{ background-color: transparent; }}   /* its heading row lies on the panel's surface, not the page's */
    /* the group box cards left the Settings Guide (flat sections under group
       headings): the one left, the model configuration dialog, wears the group heading's type */
    QGroupBox {{
        border: 1px solid {t.border_soft};
        border-radius: {px(6)};
        margin-top: {px(14)};
        padding: {px(10)} {px(8)} {px(6)} {px(8)};
        font-family: "{label}";
        font-size: {t.section_pt}pt;
        font-weight: {heading_weight};
        color: {t.heading};
        letter-spacing: {heading_tracking};
    }}
    QGroupBox::title {{ subcontrol-origin: margin; left: {px(10)}; padding: 0 4px; }}
    /* the error dialog's text is a paragraph, not a seven line tower. Never under 470 pixels: Qt only
       wraps a message box's text once the box is wider than 500 pixels, and below that a long line
       was cut off at the box's right edge at the normal and the small text sizes */
    QMessageBox QLabel#qt_msgbox_label {{ min-width: {max(pxi(420), MESSAGE_BOX_TEXT_MIN)}px; }}
    QScrollBar:vertical {{ background: {t.bg}; width: {px(12)}; margin: 0; }}
    QScrollBar::handle:vertical {{ background: {t.border}; border-radius: {px(5)}; min-height: {px(24)}; margin: 0px {px(1)}; }}
    QScrollBar::handle:vertical:hover {{ background: {neutral_handle}; }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
    QScrollBar:horizontal {{ background: {t.bg}; height: {px(12)}; margin: 0; }}
    QScrollBar::handle:horizontal {{ background: {t.border}; border-radius: {px(5)}; min-width: {px(24)}; margin: {px(1)} 0px; }}
    QScrollBar::handle:horizontal:hover {{ background: {neutral_handle}; }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: transparent; }}
    /* menus: a tall one scrolls instead of wrapping into columns. A menu marked indicators="box"
       (Run Options, the options menus) shows a real indicator (the check box and radio look) at
       the left of a checkable line. The model filter menu keeps the earlier look: the
       style's own check mark beside a chosen line and nothing beside the others. */
    QMenu {{ background-color: {t.bg_raised}; color: {t.text}; border: {popup_edge}; border-radius: {radius}; padding: {px(4)}; menu-scrollable: 1; }}
    QMenu::item {{ padding: {menu_v}px {px(18)} {menu_v}px {px(14)}; border-radius: {radius};{menu_row} }}
    QMenu::item:selected {{ background-color: {sel}; color: {t.text}; }}
    QMenu::item:disabled {{ color: {t.text_faint}; }}
    QMenu::separator {{ height: 1px; background: {t.border}; margin: {px(4)} {px(8)}; }}
    QMenu[indicators="box"]::indicator {{
        width: {ind}; height: {ind};
        border: 1px solid {t.text_faint};
        border-radius: {px(3)};
        background-color: {t.bg_raised};
        left: {px(8)};
    }}
    QMenu[indicators="box"]::indicator:exclusive {{ border-radius: {max(6, t.indicator // 2)}px; }}
    QMenu[indicators="box"]::indicator:non-exclusive:checked {{ background-color: {t.bg_raised}; border-color: {t.text_faint}; image: url("{check}"); }}
    QMenu[indicators="box"]::indicator:exclusive:checked {{ background-color: {t.accent}; border-color: {t.accent}; image: url("{radio}"); }}
    QMenu[indicators="box"]::indicator:disabled {{ border-color: {t.border_soft}; background-color: {t.bg}; }}
    QMenu[indicators="box"]::indicator:non-exclusive:checked:disabled {{ background-color: {t.bg}; border-color: {t.border_soft}; image: url("{check_off}"); }}
    /* the model filter menu keeps its earlier look (a mark beside a chosen line, nothing beside the
       others), the mark now the check boxes' own tick, not the style's heavier one */
    QMenu[role="filter"]::indicator {{ width: {ind}; height: {ind}; border: none; background: transparent; image: none; left: {px(4)}; }}
    QMenu[role="filter"]::indicator:checked {{ image: url("{check}"); }}
    QMenu[role="filter"]::indicator:checked:disabled {{ image: url("{check_off}"); }}
    QMenu[indicators="box"]::indicator:exclusive:checked:disabled {{ background-color: {t.border}; border-color: {t.border}; image: url("{radio_off}"); }}
    /* a checkbox list (Run Options, Align Outputs, Ensemble Options) reads like a dropdown list: flat full width rows of the list's height, the list's padding,
       hung from its button on the button's edge line (popup_motion.place_checkbox_list) */
    QMenu[indicators="box"] {{ padding: {px(4)}; }}
    QMenu[indicators="box"]::item {{ padding: {menu_v}px {px(14)} {menu_v}px {px(14)}; border-radius: {radius}; }}
    QPushButton[popup_side="below"] {{ border-color: {popup_edge_color}; border-bottom-left-radius: 0px; border-bottom-right-radius: 0px; }}
    QPushButton[popup_side="above"] {{ border-color: {popup_edge_color}; border-top-left-radius: 0px; border-top-right-radius: 0px; }}
    /* the model filter button joins its open list the same way, also while a filter is on (its
       accent edge would not meet the list's) */
    QPushButton[role="icon"][active="true"][popup_side="below"], QPushButton[role="icon"][active="true"][popup_side="above"] {{ border-color: {popup_edge_color}; }}
    /* a menu button that reads as a dropdown box wears a box's looks: a box's hover and focus edge,
       never a fill, and the open edge of a box while its panel is up */
    QPushButton[dropdown="true"]:hover {{ border-color: {hov_edge}; background-color: {hov_fill}; }}
    QPushButton[dropdown="true"]:focus {{ border: 1px solid {t.accent_bright}; background-color: {t.bg_raised}; }}
    QPushButton[dropdown="true"]:pressed {{ background-color: {t.bg_raised}; }}
    QPushButton[dropdown="true"][popup_side="below"], QPushButton[dropdown="true"][popup_side="above"] {{ border-color: {popup_edge_color}; }}
    QMenu[role="filter"] {{ padding: {px(6)} {px(4)}; }}
    /* the check mark sits close to its label: "✓ Vocals", one unit */
    QMenu[role="filter"]::item {{ padding: {menu_v}px {px(18)} {menu_v}px {px(12)}; }}
    QMenu[role="filter"]::separator {{ height: 1px; background: {t.border}; margin: {px(6)} {px(8)}; }}
    QSlider::groove:horizontal {{ height: {px(4)}; background: {t.border}; border-radius: {px(2)}; }}
    QSlider::handle:horizontal {{ background: {t.accent}; width: {px(14)}; height: {px(14)}; margin: -{px(5)} 0; border-radius: {px(7)}; }}
    QSlider::handle:horizontal:hover {{ background: {t.accent_bright}; }}
    QSlider::handle:horizontal:disabled {{ background: {t.border}; }}
    QSlider::sub-page:horizontal {{ background: {t.accent_dim}; border-radius: {px(2)}; }}
    QSlider::sub-page:horizontal:disabled {{ background: {t.border_soft}; }}
    QSlider[role="pan"]::sub-page:horizontal {{ background: {t.border}; }}
    QSlider[role="pan"]::handle:horizontal {{ width: {px(10)}; height: {px(10)}; margin: -{px(3)} 0; border-radius: {px(5)}; }}
    QSlider:focus {{ border: none; }}
    QSlider::handle:horizontal:focus {{ background: {t.accent_bright}; border: 2px solid {t.bg_raised}; }}
    QLabel[role="clip"] {{ color: {t.text_faint}; font-weight: 600; letter-spacing: 0.5px; border: 1px solid transparent; border-radius: {radius}; padding: 0px {px(4)}; }}
    QLabel[role="clip"][lit="true"] {{ color: {t.danger_text}; border-color: {t.danger}; background-color: {t.bg_sunken}; }}
    QTabWidget::pane {{ border: 1px solid {t.border_soft}; border-radius: {radius}; }}
    QTabBar::tab {{ background: {t.bg}; padding: {px(8)} {px(14)}; border-bottom: 2px solid transparent; color: {t.text_dim}; }}
    QTabBar::tab:selected {{ color: {t.text}; border-bottom-color: {t.accent}; }}
    QTabBar::tab:hover {{ color: {t.text}; }}
    QTabBar:focus {{ border: none; outline: none; }}
    QTabBar::tab:focus {{ color: {t.accent_bright}; border-bottom-color: {t.accent_bright}; }}
    QSplitter::handle {{ background: {t.border_soft}; }}
    QSplitter::handle:hover {{ background: {neutral_handle}; }}
    /* the main window's handle is not a control (the sizes are computed): it is the page, so the
       console keeps its one pixel frame on every side instead of a band on its top edge */
    QSplitter::handle:disabled {{ background: {t.bg}; }}
    QScrollArea {{ border: none; background: transparent; }}
    QDialogButtonBox QPushButton {{ min-width: {px(80)}; }}
    {light_disabled}
    /* last: the open box's and open button's grey line on their list's side */
    {open_edge_rules}
    {open_button_edge_rules}
    """


_base_style_installed = False

# Qt copies the Windows "slide open combo boxes" and "fade or slide menus" settings: a list then
# rolls open over about 200 ms with its last rows first and the window still showing below it, and
# a menu fades in with the window showing through, which reads as a
# shudder. Every list and menu opens whole in one frame instead.
POPUP_EFFECTS_OFF = ("UI_AnimateCombo", "UI_AnimateMenu", "UI_FadeMenu")


def settle_popup_effects() -> None:
    """Turn off the roll and fade of lists and menus for the whole application."""
    from PySide6.QtCore import Qt

    for name in POPUP_EFFECTS_OFF:
        QApplication.setEffectEnabled(getattr(Qt.UIEffect, name), False)


_font_choice = ""


def font_choice() -> str:
    """The font the user picked ("" while the theme's own font is in use)."""
    return _font_choice


def picked_font() -> str:
    """The font the user picked when it differs from the current theme's own font, else "": the
    banner redraws its lettering only then (the drawn logo is the theme's own look)."""
    own = THEMES.get(_current.name, _current).main_font
    return _font_choice if _font_choice and _font_choice != own else ""


def shown_font(theme_name: str, choice: str) -> str:
    """What the Font dropdown shows for this theme and setting."""
    if choice in FONT_CHOICES:
        return choice
    own = THEMES.get(theme_name, UVR_DARK).main_font
    return own if own in FONT_CHOICES else FONT_CHOICES[0]


def text_scale(t: Theme | None = None) -> float:
    """The Text Size setting read off a scaled theme's base size, without the Mac's text factor and the
    picked font's size factor (for pixel sizes that follow the setting and not the font)."""
    t = t if t is not None else current()
    return t.base_pt / (UVR_DARK.base_pt * TEXT_FACTOR * t.size_factor)


# Windows gives lists, tables, menus, message boxes and help hints fonts of their own (the system's),
# kept by Qt per widget class. They do not carry the application font's "no hinting", and under the
# FreeType engine text drawn with them has uneven letter gaps ("Do wnload Center", "Mo del").
# Every such class gets the
# application's font, here and again whenever the system hands its own back (a system theme change).
CLASS_FONTS = ("QAbstractItemView", "QMenu", "QMenuBar", "QMessageBox", "QTipLabel", "QStatusBar",
               "QMdiSubWindowTitleBar", "QDockWidgetTitle")
_class_font_watch = None


def settle_class_fonts(app: QApplication, font: "QFont | None" = None) -> None:
    """The application's font for the widget classes Windows gives a font of their own."""
    global _class_font_watch
    if TEXT_FACTOR != WINDOWS_TEXT_FACTOR or WINDOWS_TEXT_FACTOR == 1.0:
        return                              # only where the Mac-style text is on (the real Windows screen)
    font = font if font is not None else app.font()
    for name in CLASS_FONTS:
        # by the hinting, not by ==: two fonts that differ only in their hinting compare equal
        if QApplication.font(name).hintingPreference() != font.hintingPreference() or QApplication.font(name) != font:
            QApplication.setFont(font, name)
    if _class_font_watch is None:
        from PySide6.QtCore import QEvent, QObject, QTimer

        class _Watch(QObject):
            def eventFilter(self, obj, event):  # noqa: N802
                if obj is app and event.type() == QEvent.ThemeChange:
                    QTimer.singleShot(0, lambda: settle_class_fonts(app))
                return False

        _class_font_watch = _Watch(app)
        app.installEventFilter(_class_font_watch)
        # and once the start has settled: the system's fonts can come back after the first apply
        for delay in (0, 1500):
            QTimer.singleShot(delay, lambda: settle_class_fonts(app))


def apply_theme(app: QApplication, theme_name: str | None = None, scale: float | None = None,
                font: str | None = None, progress=None) -> None:
    """Install (or switch) the theme and UI scale on the running application.

    Restyles every widget, then emits ``notifier.changed`` so open windows
    re-measure the sizes they set by hand and re-tint their icons. ``progress``: called with how far the
    restyle has come (0 to 1) between its parts that hold the GUI thread, for the sign that it is working."""
    global _current, _current_scale, TEXT_FACTOR, _label_lift
    load_fonts()
    if sys.platform == "win32" and QApplication.platformName() == "windows":
        TEXT_FACTOR = WINDOWS_TEXT_FACTOR       # the Mac's text size on the real Windows screen (see above)
        _label_lift = LABEL_WINDOWS_LIFT        # the labels over the controls a little larger (see LABEL_CAPS_SIZE)
    global _font_choice
    if font is not None:
        _font_choice = font if font in FONT_CHOICES else ""
    if theme_name is not None or font is not None:
        base = THEMES.get(theme_name if theme_name is not None else _current.name, UVR_DARK)
        # the picked font over the theme, its colours untouched (a skin: the same sizes and spacing)
        if _font_choice and _font_choice != base.main_font:
            base = replace(base, main_font=_font_choice, label_font=_font_choice,
                           size_factor=FONT_SIZE_FACTORS.get(_font_choice, 1.0))
        _current = base
    if scale is not None:
        _current_scale = max(0.7, min(2.0, float(scale)))
    t = current()
    global _base_style_installed
    if not _base_style_installed:
        # Fusion is installed once: installing it again repolishes every widget for nothing
        # and the stylesheet below carries every theme difference
        app.setStyle("Fusion")
        _base_style_installed = True
    settle_popup_effects()
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(t.bg))
    palette.setColor(QPalette.WindowText, QColor(t.text))
    palette.setColor(QPalette.Base, QColor(t.bg_raised))
    palette.setColor(QPalette.AlternateBase, QColor(t.bg))
    palette.setColor(QPalette.Text, QColor(t.text))
    palette.setColor(QPalette.Button, QColor(t.bg_raised))
    palette.setColor(QPalette.ButtonText, QColor(t.text))
    palette.setColor(QPalette.Highlight, QColor(t.accent))
    palette.setColor(QPalette.HighlightedText, QColor(t.selection_text))
    palette.setColor(QPalette.ToolTipBase, QColor(t.bg_raised))
    palette.setColor(QPalette.ToolTipText, QColor(t.text))
    palette.setColor(QPalette.PlaceholderText, QColor(t.text_faint))
    palette.setColor(QPalette.Link, QColor(t.accent))           # the LINK role's colour, everywhere a link is drawn
    palette.setColor(QPalette.LinkVisited, QColor(t.accent))
    palette.setColor(QPalette.Disabled, QPalette.Text, QColor(t.text_faint))
    palette.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(t.text_faint))
    palette.setColor(QPalette.Disabled, QPalette.WindowText, QColor(t.text_faint))
    app.setPalette(palette)
    font = QFont()
    font.setFamilies(font_families(t.main_font))
    font.setPointSizeF(t.base_pt)
    font.setStyleStrategy(QFont.PreferAntialias)
    if TEXT_FACTOR == WINDOWS_TEXT_FACTOR != 1.0:
        font.setHintingPreference(QFont.PreferNoHinting)   # the outlines as designed, as macOS draws them
    font.setLetterSpacing(QFont.PercentageSpacing, t.letter_spacing)
    app.setFont(font)
    settle_class_fonts(app, font)
    _write_svgs(t)
    # The new sheet goes over the old one in one call. Clearing the old sheet first and then setting
    # the new one is much cheaper, but it can leave Qt's style sheet caches in a state that
    # crashes a later restyle (an access violation inside QApplication::setStyleSheet), so the
    # one call is the default (see _fast_restyle). The cost falls with the widgets alive.
    #
    # Inside this one call Qt sends every widget a palette, a font and a
    # style change per ancestor (tens of thousands of events with every page built), and each of
    # them would go through the application wide event filters written in Python, which act on
    # none of them. The filters are lifted for the call and put back in their order.
    #
    # A click never leaves a control lit: the focus look is the keyboard's and a hover needs the
    # pointer (uvr6.ui.rest_look). Installed before the sheet that relies on it.
    from uvr6.ui import rest_look

    rest_look.install(app)
    # even edges on buttons, fields and dropdowns at 125 %, 150 % and 175 %,
    # uvr6.ui.crisp_edges
    from uvr6.ui import crisp_edges

    crisp_edges.install(app)
    # check boxes and radio buttons drawn smooth and round at those scales,
    # uvr6.ui.smooth_edges
    from uvr6.ui import smooth_edges

    smooth_edges.install(app)
    # capital headings through the font, uvr6.ui.caps_headings: lifted
    # during the restyle like the other filters, then put back on every heading at once
    from uvr6.ui import caps_headings

    lift_during_restyle(caps_headings.install(app))
    from uvr6.ui import event_hub

    lifted = []
    for event_filter in list(_restyle_filters):
        try:
            event_hub.lift(event_filter, app)
            lifted.append(event_filter)
        except RuntimeError:                      # its Qt object is gone (a window that was disposed)
            _restyle_filters.remove(event_filter)
    try:
        sheet = rest_look.keys_only(stylesheet())
        if _fast_restyle() and app.styleSheet():
            # One sheet set over another takes Qt seconds on a slow machine, whatever the sheet holds: Qt
            # unpolishes and repolishes every widget against both sheets, ancestor by ancestor. The sheet cleared
            # first and then set costs a fraction of that for the same widgets. Against the crash that path
            # can cause (see above) the widgets waiting to be deleted are deleted first, so no half-gone widget is
            # caught between the two sheets (the style sheet style is rebuilt by the second call). Nothing is
            # painted between the two calls
            from PySide6.QtCore import QCoreApplication, QEvent

            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            # Inside the two calls below Qt sends about
            # 30,000 events (a font, a palette and a style change per widget and ancestor) and every one of them
            # would cross into Python to the event hub, which hands on none that matter: the only ones any
            # of UVR's filters want are the Polish of a throwaway menu Qt makes and deletes per dropdown inside
            # the call, and the Hide of a scroll area's inner bar. The hub is taken off the application for the
            # two calls and put back right after. Nothing is shown, clicked or painted between. UVR6_QUIET_RESTYLE=off
            # keeps it on
            quiet = event_hub.hub() if _quiet_restyle() else None
            if quiet is not None:
                app.removeEventFilter(quiet)
            try:
                _tell(progress, 0.08)
                app.setStyleSheet("")
                _tell(progress, 0.4)
                # clearing the sheet puts the plain style back, and Qt then resets the fonts and colours kept per
                # kind of widget (a list's font among them, which would make its rows a pixel shorter than at a
                # fresh start). Set again, as above, before the sheet
                app.setPalette(palette)
                settle_class_fonts(app, font)
                app.setStyleSheet(sheet)
                _tell(progress, 0.85)
            finally:
                if quiet is not None:
                    app.installEventFilter(quiet)
            # a widget with its own style (the model filter menu's) loses the sheet's wrapper with the clear, and
            # setting the sheet again does not give it back (its rows would be shorter and its right edge
            # cut off). Given its own style again it is wrapped again
            _rewrap_own_styles()
            # and a widget whose font the sheet sets comes back without the application font's own settings
            # (its hinting and strategy, which changes the size of its text by a pixel here and
            # there). Qt compares fonts without their hinting, so nothing
            # puts them back by itself: given back here, only where they differ
            _restore_font_details(font)
        else:
            app.setStyleSheet(sheet)
    finally:
        for event_filter in reversed(lifted):     # Qt calls the filter installed last first
            event_hub.restore(event_filter, app)
    caps_headings.refresh_all()
    from uvr6.ui import icons

    icons.clear_cache()
    notifier.changed.emit()


def _tell(progress, value: float) -> None:
    """Report how far the restyle has come (apply_theme's ``progress``); a report that fails is no error."""
    if progress is not None:
        try:
            progress(value)
        except Exception:  # noqa: BLE001
            pass


def _fast_restyle() -> bool:
    # off unless asked for: the clear-first switch can end in an access violation inside Qt (see
    # apply_theme), so the one call is the default.
    # The card, the fades and the recentring work the same on either path. UVR6_FAST_RESTYLE=on turns it on
    return os.environ.get("UVR6_FAST_RESTYLE", "").strip().lower() == "on"


def _quiet_restyle() -> bool:
    return os.environ.get("UVR6_QUIET_RESTYLE", "").strip().lower() != "off"


def _rewrap_own_styles() -> int:
    """Every widget that set its own style and now runs on it bare, without the style sheet style around
    it, is given that style again (the fast restyle, see apply_theme). Returns how many."""
    from PySide6.QtCore import Qt

    count = 0
    for widget in QApplication.allWidgets():
        try:
            if not widget.testAttribute(Qt.WA_SetStyle):
                continue
            own = widget.style()
            if own is None or own.metaObject().className() == "QStyleSheetStyle":
                continue
            widget.setStyle(own)
            # polished now, not at its next show: the font the sheet gives it then would come without the
            # application font's hinting (and the menu would be wider), which _restore_font_details
            # gives back right after this
            widget.ensurePolished()
            count += 1
        except RuntimeError:
            continue
    return count


_font_fixes = {"widgets": 0}


def _restore_font_details(font: QFont) -> None:
    """Give every widget's font the application font's hinting and style strategy where it lost them (the
    fast restyle, see apply_theme). Family, size, weight and spacing stay as the sheet and the code set them."""
    hint, strategy = font.hintingPreference(), font.styleStrategy()
    fixed = 0
    for widget in QApplication.allWidgets():
        try:
            f = widget.font()
            if f.hintingPreference() == hint and f.styleStrategy() == strategy:
                continue
            # the letter spacing is left alone: the capital headings carry their own (caps_headings)
            f.setHintingPreference(hint)
            f.setStyleStrategy(strategy)
            widget.setFont(f)
            fixed += 1
        except RuntimeError:
            continue
    _font_fixes["widgets"] = fixed


# The application wide event filters that have nothing to do during a restyle (the Enter key
# handler, the secondary window manager). They register here when they are installed.
_restyle_filters: list = []


def lift_during_restyle(event_filter) -> None:
    if event_filter not in _restyle_filters:
        _restyle_filters.append(event_filter)


def keep_during_restyle(event_filter) -> None:
    """Forget a filter that was removed from the application (its window is gone)."""
    if event_filter in _restyle_filters:
        _restyle_filters.remove(event_filter)


def set_scale(app: QApplication, scale: float) -> None:
    apply_theme(app, None, scale)


def set_theme(app: QApplication, theme_name: str) -> None:
    apply_theme(app, theme_name, None)


def _write_svgs(t: Theme | None = None) -> None:
    """Tiny vector glyphs the stylesheet references, colored for the theme.

    Written into a folder of their own per set of colours under the temp folder
    (``uvr6_theme/<digest of the eight files>``), never into the application: written next to
    the images, every theme change would rewrite files of the installed package, and two UVR
    windows with different themes would share one set of files. A folder per set of colours is written
    once and never changed, so nothing is shared and nothing goes stale. The package keeps its
    eight files in the default colours: they are the last resort when the temp folder cannot be
    written."""
    global _svg_dir
    t = t or current()
    # the check box's tick: the accent itself on the box's own surface, the tick
    # carries the state and the box stays an understated outline. The bright accent on a dark theme
    # (the plain one is too deep on a near black box), the accent on a light one
    tick = t.accent_bright if t.is_dark else t.accent
    check = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><path d="M3.4 8.4l3 3 6.2-6.9" '
             f'fill="none" stroke="{tick}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/></svg>')
    check_off = check.replace(f'stroke="{tick}"', f'stroke="{t.text_faint}"')
    arrow = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><path d="M1.5 3.5l3.5 3.5 3.5-3.5" '
             f'fill="none" stroke="{t.text_dim}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>')
    arrow_up = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><path d="M1.5 6.5l3.5-3.5 3.5 3.5" '
                f'fill="none" stroke="{t.text_dim}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>')
    faint = arrow.replace(t.text_dim, t.text_faint)
    faint_up = arrow_up.replace(t.text_dim, t.text_faint)
    # the dot of a chosen radio button, on the accent fill (and on the grey fill when disabled)
    radio = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><circle cx="8" cy="8" r="3" fill="{t.accent_text}"/></svg>'
    radio_off = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><circle cx="8" cy="8" r="3" fill="{t.text_faint}"/></svg>'
    files = {"check.svg": check, "check_off.svg": check_off, "arrow_down.svg": arrow, "arrow_up.svg": arrow_up, "arrow_down_faint.svg": faint,
             "arrow_up_faint.svg": faint_up, "radio.svg": radio, "radio_off.svg": radio_off}
    import hashlib

    digest = hashlib.sha1("".join(files[name] for name in sorted(files)).encode("utf-8")).hexdigest()[:12]
    for folder in (Path(tempfile.gettempdir()) / "uvr6_theme" / digest, RESOURCES / "img"):
        try:
            folder.mkdir(parents=True, exist_ok=True)
            for name, text in files.items():
                path = folder / name
                if not path.is_file() or path.read_text() != text:    # the same theme as last time: nothing written
                    path.write_text(text)
            _svg_dir = folder
            return
        except OSError:
            continue


def pixel(v: float) -> int:
    """A pixel size scaled like the stylesheet does (for code that sizes widgets by hand)."""
    return max(1, round(v * _current_scale))


