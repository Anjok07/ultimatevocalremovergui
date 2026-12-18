"""The splash window, with a load bar that follows the real steps of the start.

One splash for the installed build and the dev build: the UVR6 logo over moving waves, a thin
load bar and one short label. It runs in a process of its own so its waves keep moving while
the application imports its libraries and builds the window.

    installed   UVR.exe starts ``UVR.exe --uvr6-splash PID USER_DATA SPAWNED``
    dev         run_uvr6.py starts ``python -m uvr6.ui.splash_window PID USER_DATA SPAWNED``

The application tells the splash which step it has reached over the splash's standard input, a
pipe it holds anyway: one short line per step (``StageLink.report``). No file is involved. A
write never waits and any error is swallowed: a splash that died never stops UVR.

Torch cannot say how far its import is, so the bar is paced by what the steps took the last time
(``Pacer``): each step owns a share of the bar as long as its saved time, the bar eases toward
the end of the step's share, moves on at once when the step ends early, slows down and waits
when it runs long, and never enters the next step's share before that step is reported. The
times are kept in ``temp/splash_logo.json`` in the user data folder, a file that is written at
close anyway (``remember``).

The top of this module imports the standard library only: the installed launcher imports it
before anything else, and the splash has to be up at once.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time

SPLASH_FLAG = "--uvr6-splash"      # the installed launcher answers this by calling main_from_args
LOGO_VERSION = 4                   # raised whenever the kept logo is made differently, so an older kept picture is not used
# the glyph's dot (the small 6 in the middle of the network glyph) lighter on a dark splash, where
# it would be too dark. The light family lifts it itself (banner_glyph_lift).
SPLASH_DARK_GLYPH_LIFT = 0.45


def splash_glyph_lift(chosen) -> float:
    """How much lighter the glyph's dot is drawn on this theme's splash."""
    own = float(getattr(chosen, "banner_glyph_lift", 0.0) or 0.0)
    return max(own, SPLASH_DARK_GLYPH_LIFT) if getattr(chosen, "is_dark", False) else own
KEPT_FILE = "splash_logo.json"     # in <user data>/temp: the kept logo's facts and the step times
KEPT_LOGO = "splash_logo.png"
LIMIT_S = 150.0                    # the splash never stays longer (the window's own limit is 120 s)


def tr_noop(text: str) -> str:
    """Marks a label for tools/i18n/extract_strings.py (as uvr6.ui.i18n.tr_noop does, which cannot
    be imported here: it loads Qt). The label is translated where it is drawn."""
    return text


# The steps of the start in the order uvr6.app.main reaches them, and what the user reads meanwhile.
#   start    Python, Qt, the folders, the log, the AMD setup
#   models   the settings, the model folders, the model tables (build_context)
#   window   torch starts loading in the background while the theme and the window are built
#   menus    the window is built: the Settings Guide and the banner's graphics card layer are made ready unseen
#            (the splash says so in a short message)
#   engine   what is left of torch's import and its device setup
STAGES = ("start", "models", "window", "menus", "engine")
READY = "ready"
LABELS = {
    "start": tr_noop("Starting"),
    "models": tr_noop("Checking models"),
    "window": tr_noop("Loading the audio engine"),
    "menus": tr_noop("Getting things ready"),
    "engine": tr_noop("Loading the audio engine"),
    READY: tr_noop("Ready"),
}
# typical step times on a fast desktop PC, used until a start has been timed
DEFAULT_TIMES = {"start": 0.3, "models": 0.3, "window": 1.0, "menus": 0.3, "engine": 1.2}
SHORTEST_S, LONGEST_S = 0.05, 120.0     # a saved time outside this range is pulled into it
BAR_TOP = 0.96             # the steps share this much of the bar, the rest fills when the window is up
ON_TIME_SHARE = 0.85       # how far into its share a step is when its saved time has passed
HOLD_SHARE = 0.985         # a step that runs long never gets closer to the next step's share
CATCH_UP_S = 0.12          # the bar closes a gap (a step that ended early) this smoothly
FILL_S = 0.25              # the bar fills in this time once the window is up
FADE_FROM_S, FADE_S = 0.35, 0.3


def clean_times(saved) -> dict:
    """The time of every step in seconds: the saved one where it is a sensible number, the
    default where it is missing or unusable (a damaged file, a string, a negative number)."""
    times = dict(DEFAULT_TIMES)
    if isinstance(saved, dict):
        for stage in STAGES:
            value = saved.get(stage)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0:
                times[stage] = min(LONGEST_S, max(SHORTEST_S, float(value)))
    return times


class Pacer:
    """Where the load bar stands, from 0 to 1. No Qt in here, and the clock is passed in."""

    def __init__(self, saved_times=None, now: float = 0.0, started_ago: float = 0.0):
        self.times = clean_times(saved_times)
        total = sum(self.times[s] for s in STAGES)
        self.ends = []                     # where each step's share of the bar ends
        reached = 0.0
        for stage in STAGES:
            reached += self.times[stage]
            self.ends.append(BAR_TOP * reached / total)
        self.index = 0
        self.stage_began = now - max(0.0, started_ago)     # the first step began when UVR was started
        self.shown = 0.0
        self.last = now
        self.done_at = None
        self.done_from = 0.0
        self.free_run_from = None          # set when no steps can arrive (see free_run)

    @property
    def stage(self) -> str:
        return READY if self.done_at is not None else STAGES[self.index]

    def share_of(self, stage: str) -> tuple:
        """(start, end) of a step's share of the bar."""
        i = STAGES.index(stage)
        return (self.ends[i - 1] if i else 0.0, self.ends[i])

    def report(self, stage: str, now: float) -> bool:
        """The application reached ``stage``. Steps only move forward: an unknown word or a step
        that is already behind changes nothing. True when the step was taken."""
        if self.done_at is not None:
            return False
        if stage == READY:
            self.done_at = now
            self.done_from = self.shown
            return True
        if stage in STAGES and STAGES.index(stage) > self.index:
            self.index = STAGES.index(stage)
            self.stage_began = now
            return True
        return False

    def free_run(self, now: float) -> None:
        """No pipe to read steps from (the splash was started by hand): the bar runs toward nine
        tenths by the clock."""
        if self.free_run_from is None:
            self.free_run_from = self.stage_began

    def target(self, now: float) -> float:
        """Where the bar may be at ``now``: always below the end of the current step's share."""
        if self.free_run_from is not None:
            return 0.9 * (1.0 - math.exp(-max(0.0, now - self.free_run_from) / 1.8))
        stage = STAGES[self.index]
        start, end = self.share_of(stage)
        x = max(0.0, now - self.stage_began) / self.times[stage]
        if x <= 1.0:
            part = ON_TIME_SHARE * x
        else:      # running long: slower and slower, and never all the way
            part = ON_TIME_SHARE + (HOLD_SHARE - ON_TIME_SHARE) * (1.0 - math.exp(-(x - 1.0) / 1.5))
        return start + (end - start) * min(HOLD_SHARE, part)

    def advance(self, now: float) -> float:
        """Moves the bar to ``now`` and returns it. It never goes back."""
        dt = max(0.0, now - self.last)
        self.last = now
        if self.done_at is not None:
            since = max(0.0, now - self.done_at)
            self.shown = max(self.shown, min(1.0, self.done_from + (1.0 - self.done_from) * since / FILL_S))
            return self.shown
        target = self.target(now)
        if target > self.shown:
            self.shown += (target - self.shown) * (1.0 - math.exp(-dt / CATCH_UP_S))
        return self.shown


# ------------------------------------------------------------------ the application's side
class StageLink:
    """The application's end of the pipe to the splash. Every method is safe to call when there is
    no splash, when it has died and when its pipe is gone."""

    MOST_BYTES = 1024      # far below a pipe's buffer: a write can never wait for the splash to read

    def __init__(self, process=None):
        self.process = process
        self.active = process is not None       # a splash process was started
        self.began = time.perf_counter()
        self.marks = [("start", self.began)]
        self._pipe = getattr(process, "stdin", None)
        self._sent = 0

    def report(self, stage: str) -> None:
        """Tells the splash that the start reached ``stage`` and notes the time."""
        try:
            if stage == READY or stage in STAGES:
                self.marks.append((stage, time.perf_counter()))
            pipe = self._pipe
            if pipe is None:
                return
            line = (stage + "\n").encode("ascii", "replace")
            if self._sent + len(line) > self.MOST_BYTES:
                return
            self._sent += len(line)
            pipe.write(line)
            if stage == READY:
                self.close()
        except Exception:  # noqa: BLE001 (a dead splash never stops the start)
            self.close()

    def close(self) -> None:
        pipe, self._pipe = self._pipe, None
        try:
            if pipe is not None:
                pipe.close()
        except Exception:  # noqa: BLE001
            pass

    def durations(self) -> dict:
        """What each step took in this start, in seconds. Empty until the start reached "ready"
        with every step reported in order (a start that failed half way teaches nothing)."""
        names = [name for name, _ in self.marks]
        if names != list(STAGES) + [READY]:
            return {}
        return {name: round(self.marks[i + 1][1] - at, 3) for i, (name, at) in enumerate(self.marks[:-1])}

    def describe(self) -> str:
        return ", ".join(f"{name} {seconds:.2f} s" for name, seconds in self.durations().items())


_link = None       # the one link of this process


def user_data_folder(user_data: str = "") -> str:
    return user_data or os.environ.get("UVR_USER_DATA_DIR") or os.path.join(os.environ.get("APPDATA", ""), "UVR")


def _child_command() -> tuple:
    """(command, working folder) that runs this module's splash in a process of its own."""
    if getattr(sys, "frozen", False):
        return [sys.executable, SPLASH_FLAG], None
    tree = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return [sys.executable, "-m", "uvr6.ui.splash_window"], tree


def start_child(user_data: str = "") -> StageLink:
    """Starts the splash process, once per process, and returns the link to it. Never raises: with
    no splash the link is simply not active."""
    global _link
    if _link is not None:
        return _link
    try:
        command, folder = _child_command()
        folder_arg = os.path.abspath(user_data) if user_data else ""
        process = subprocess.Popen(command + [str(os.getpid()), folder_arg, repr(time.time())],
                                   stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   bufsize=0, close_fds=True, cwd=folder,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        _link = StageLink(process)
    except Exception:  # noqa: BLE001
        _link = StageLink(None)
    return _link


def has_real_screen() -> bool:
    return os.environ.get("QT_QPA_PLATFORM", "").split(":")[0] not in ("offscreen", "minimal")


def launcher_splash_is_up() -> bool:
    """True in the installed Windows build: its launcher has started the splash before uvr6.app
    is imported (an older launcher starts its own, with no steps)."""
    return os.name == "nt" and bool(getattr(sys, "frozen", False))


def start_for_app(user_data: str = "") -> StageLink:
    """The link uvr6.app.main reports its steps to. Installed build: the link the launcher made (the
    application never starts a second splash). Dev build on Windows: starts the splash process.
    Anywhere else: a link with no splash, and the start shows its plain splash screen."""
    global _link
    try:
        if _link is None:
            if os.name == "nt" and not getattr(sys, "frozen", False) and has_real_screen():
                return start_child(user_data)
            _link = StageLink(None)
    except Exception:  # noqa: BLE001 (no splash is never a reason not to start)
        _link = StageLink(None)
    return _link


# ------------------------------------------------------------------ what is kept between starts
def read_kept(folder: str) -> dict:
    """temp/splash_logo.json of a user data folder. {} when it is missing or damaged."""
    try:
        with open(os.path.join(folder, "temp", KEPT_FILE), encoding="utf-8") as f:
            kept = json.load(f)
        return kept if isinstance(kept, dict) else {}
    except (OSError, ValueError):
        return {}


def blend_times(saved, measured: dict) -> dict:
    """The times to keep: half the last kept time and half this start's, so one odd start (a cold
    disk) does not throw the next bar off. The kept times as they were when nothing was measured."""
    old = saved if isinstance(saved, dict) else {}
    cleaned = clean_times(old)
    if not measured:
        return {stage: cleaned[stage] for stage in STAGES if stage in old}
    kept = {}
    for stage in STAGES:
        new = min(LONGEST_S, max(SHORTEST_S, float(measured.get(stage, cleaned[stage]))))
        kept[stage] = round((cleaned[stage] + new) / 2 if stage in old else new, 3)
    return kept


def logo_source_stamp(logo_path: str) -> list:
    """What the kept logo was made from: the logo file's size and a hash of its bytes. Not its time: a
    patch writes the same logo again with a new time, and the first splash after it showed the plain logo."""
    import hashlib

    with open(logo_path, "rb") as f:
        data = f.read()
    return [len(data), hashlib.sha1(data).hexdigest()]


def remember(user_data_dir, link=None) -> None:
    """Called when the application closes. Keeps, for the next splash, the logo as the current theme
    shows it (the subtitle line in the theme's ink, and on some themes the coloured marks turned to
    the theme's hue: that needs numpy and the banner module, far too slow for a splash that has
    to be up at once) and what the steps of this start took. One small file, written at the
    moment the settings are written anyway. The picture is only written when the theme or the
    logo changed. Never raises."""
    try:
        from PySide6.QtGui import QColor, QPixmap

        from uvr6.ui import theme
        from uvr6.ui.widgets.banner import LOGO_FILE, BannerWidget, lettered_logo

        chosen = theme.current()
        logo_path = str(theme.RESOURCES / "img" / LOGO_FILE)
        folder = os.path.join(str(user_data_dir), "temp")
        before = read_kept(str(user_data_dir))
        facts = {"theme": chosen.name, "source": logo_source_stamp(logo_path), "made": LOGO_VERSION}
        font = theme.picked_font()
        if font:
            facts["font"] = font        # the lettering in the picked font, as the banner shows it
        picture = os.path.join(folder, KEPT_LOGO)
        if any(before.get(k) != v for k, v in facts.items()) or before.get("font", "") != font or not os.path.isfile(picture):
            logo = QPixmap(logo_path)
            if logo.isNull():
                return
            if font:
                logo = lettered_logo(logo, font)
            # the banner's own colours in the banner's own order (BannerWidget.themed_logo), the 6's
            # lift included, so the splash logo matches the banner
            logo = BannerWidget.themed_logo(logo, chosen.banner_logo_ink, chosen.banner_subtitle_ink,
                                            chosen.banner_mark_hue, float(getattr(chosen, "banner_six_lift", 0.0) or 0.0),
                                            splash_glyph_lift(chosen))
            os.makedirs(folder, exist_ok=True)
            logo.save(picture)
        times = blend_times(before.get("times"), link.durations() if link is not None else {})
        if times:
            facts["times"] = times
        if facts != before:
            os.makedirs(folder, exist_ok=True)
            with open(os.path.join(folder, KEPT_FILE), "w", encoding="utf-8") as f:
                json.dump(facts, f)
    except Exception:  # noqa: BLE001
        pass                    # the splash then shows the logo as drawn and paces by the defaults


# ------------------------------------------------------------------ the splash process
def resources_folder() -> str:
    base = os.environ.get("UVR6_SPLASH_BASE")
    if not base and getattr(sys, "frozen", False):
        base = os.path.dirname(sys.executable)
    if base:
        return os.path.join(base, "uvr6", "ui", "resources")
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources")


def start_settings(folder: str) -> dict:
    """The three settings the splash follows, read straight from settings.json (the settings
    module is far too heavy for a splash). Anything missing or unreadable gives the defaults."""
    found = {"theme": None, "language": "system", "scale": 1.0, "font": ""}
    try:
        with open(os.path.join(folder, "settings.json"), encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data.get("ui_theme"), str):
            found["theme"] = data["ui_theme"]
        if isinstance(data.get("ui_language"), str):
            found["language"] = data["ui_language"]
        if isinstance(data.get("ui_font"), str):
            found["font"] = data["ui_font"]
        scale = data.get("ui_scale")
        if isinstance(scale, (int, float)) and not isinstance(scale, bool) and math.isfinite(scale):
            found["scale"] = min(1.5, max(0.9, float(scale)))
    except Exception:  # noqa: BLE001
        pass
    return found


def splash_font(theme_name, choice: str = "") -> tuple[str, list[str]]:
    """The splash label's font: the one the window will show (the Font choice, else the theme's own,
    Plus Jakarta Sans or UVR Classic's Montserrat), and the bundled files to load for it."""
    try:
        from uvr6.ui import theme

        family = theme.shown_font(theme_name or theme.DEFAULT_THEME, choice or "")
        files = [name for name, fam in theme.BUNDLED_FONTS.items() if fam == family]
        return family, [os.path.join(resources_folder(), "fonts", name) for name in files]
    except Exception:  # noqa: BLE001
        return "Plus Jakarta Sans", [os.path.join(resources_folder(), "fonts", "PlusJakartaSans.ttf")]


def splash_palette(theme_name) -> dict:
    """The colours of the splash: those of the theme that was saved last, so the splash and the
    window that follows it look like one piece. The logo is never recoloured here. An unknown
    theme gives the UVR Dark colours."""
    from PySide6.QtGui import QColor

    palette = {"top": QColor(18, 20, 22), "bottom": QColor(10, 11, 12), "wave_a": QColor(22, 163, 140),
               "wave_b": QColor(26, 104, 160), "bar_a": QColor(22, 163, 140), "bar_b": QColor(26, 104, 160),
               "track": QColor(34, 40, 43), "text": QColor(128, 142, 148), "edge": QColor(44, 52, 56), "theme": "UVR Dark"}
    try:
        from uvr6.ui import theme

        chosen = theme.THEMES.get(theme_name)
        if chosen is None:
            return palette

        def lifted(colour: str, least: int) -> QColor:
            """The banner's wave colours are drawn dark and glow in the banner. As plain lines on
            the splash they need a little more light, the hue stays the theme's."""
            c = QColor(colour)
            h, s, lightness, a = c.getHsl()
            c.setHsl(h, s, max(lightness, least), a)
            return c

        def lowered(colour: str, most: int) -> QColor:
            """On a light field the waves go the other way: deep enough to show on it."""
            c = QColor(colour)
            h, s, lightness, a = c.getHsl()
            c.setHsl(h, s, min(lightness, most), a)
            return c

        def readable(ink: QColor, *fields: QColor) -> QColor:
            """The label's ink, moved away from the field only as far as it takes to read on every
            part of it (4.5 to 1)."""
            for _ in range(40):
                if all(theme.contrast_ratio(ink.name(), f.name()) >= 4.5 for f in fields):
                    break
                h, sat, lightness, a = ink.getHsl()
                dark_field = fields[0].lightness() < 128
                ink.setHsl(h, sat, min(255, lightness + 3) if dark_field else max(0, lightness - 3), a)
            return ink

        def shows(line: QColor, *fields: QColor) -> QColor:
            """A wave line moved away from the field only as far as it takes to show on every part of it
            (3 to 1, a line and not text). A line that shows already keeps its colour exactly."""
            for _ in range(60):
                if all(theme.contrast_ratio(line.name(), f.name()) >= 3.0 for f in fields):
                    break
                h, sat, lightness, a = line.getHsl()
                dark_field = fields[0].lightness() < 128
                line.setHsl(h, sat, min(255, lightness + 3) if dark_field else max(0, lightness - 3), a)
            return line

        stops = [colour for _, colour in (chosen.banner_wave or theme.DESIGN_WAVE)]
        back = QColor(chosen.banner_bg)
        light = not chosen.is_dark
        wave_a = lowered(stops[0], 120) if light else lifted(stops[0], 88)
        wave_b = lowered(stops[(len(stops) * 2) // 3], 100) if light else lifted(stops[(len(stops) * 2) // 3], 100)
        top, bottom = back.lighter(125), (back.darker(106) if light else back.darker(125))
        palette.update({
            "top": top, "bottom": bottom,
            "wave_a": shows(wave_a, top, bottom), "wave_b": wave_b,
            "bar_a": QColor(chosen.accent), "bar_b": QColor(chosen.accent_bright),
            "track": back.lighter(240) if back.lightness() < 40 else back.darker(115),
            "text": readable(QColor(chosen.banner_subtitle_ink or chosen.accent_bright), top, bottom),
            "edge": back.lighter(300) if back.lightness() < 40 else back.darker(130), "theme": chosen.name,
        })
    except Exception:  # noqa: BLE001
        pass
    return palette


def splash_logo(folder: str, theme_name: str):
    """The logo to draw: as the theme showed it at the last close when that picture is still good
    (same theme, same logo file, made the current way), else the logo as drawn."""
    from PySide6.QtGui import QPixmap

    logo_path = os.path.join(resources_folder(), "img", "uvr6_logo.png")
    logo = QPixmap(logo_path)
    try:
        kept = read_kept(folder)
        if kept.get("made") == LOGO_VERSION and kept.get("theme") == theme_name and kept.get("source") == logo_source_stamp(logo_path):
            themed = QPixmap(os.path.join(folder, "temp", KEPT_LOGO))
            if not themed.isNull():
                return themed
    except OSError:
        pass
    return inked_for_light(logo, theme_name)


def inked_for_light(logo, theme_name):
    """The logo as drawn has white lettering, lost on a light theme's pale field when no themed
    picture was kept at the last close (a first start, a theme changed outside the app). Then the
    whole logo is drawn in the theme's deep logo ink, one cheap fill (the banner's recolouring needs
    numpy, far too slow for the splash). A dark theme gets the logo as drawn."""
    try:
        from PySide6.QtGui import QColor, QPainter

        from uvr6.ui import theme

        chosen = theme.THEMES.get(theme_name)
        if chosen is None or chosen.is_dark or logo.isNull():
            return logo
        inked = logo.copy()
        p = QPainter(inked)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        p.fillRect(inked.rect(), QColor(chosen.banner_logo_ink or chosen.heading))
        p.end()
        return inked
    except Exception:  # noqa: BLE001
        return logo


def _install_language(app, language: str) -> None:
    """The label in the user's language. English, the usual case, loads nothing."""
    try:
        from PySide6.QtCore import QLocale

        code = language if language and language != "system" else QLocale.system().name()
        if code.lower().startswith("en"):
            return
        from uvr6.ui import i18n

        i18n.install_translator(app, language)
    except Exception:  # noqa: BLE001
        pass


WIDTH, HEIGHT, RADIUS = 560, 300, 18
# (amplitude, wavelength, speed, phase, opacity): the look of the banner, a few slow sine lines
WAVES = [(26, 1.15, 0.55, 0.0, 0.85), (20, 1.7, -0.4, 1.3, 0.55), (32, 0.8, 0.3, 2.6, 0.35),
         (14, 2.3, 0.75, 4.0, 0.45), (24, 1.4, -0.6, 5.2, 0.25)]


def build_splash(folder: str, messages, parent_alive, parent_window_up, started_ago: float = 0.0,
                 clock=time.perf_counter, trace=None):
    """The splash window (not shown yet). ``messages`` is a deque the pipe's reader fills with the
    words the application sent. ``parent_alive`` and ``parent_window_up`` say whether the
    application is still there and whether its window is on screen. A QApplication must exist."""
    from PySide6.QtCore import QCoreApplication, QRectF, Qt, QTimer
    from PySide6.QtGui import (QColor, QFont, QFontDatabase, QFontMetricsF, QGuiApplication, QLinearGradient, QPainter,
                               QPainterPath, QPen)
    from PySide6.QtWidgets import QApplication, QWidget

    app = QApplication.instance()
    settings = start_settings(folder)
    family = "Segoe UI"         # only when no bundled font loads
    wanted, files = splash_font(settings["theme"], settings.get("font", ""))
    for path in files:
        font_id = QFontDatabase.addApplicationFont(path) if os.path.isfile(path) else -1
        if font_id >= 0 and QFontDatabase.applicationFontFamilies(font_id):
            family = QFontDatabase.applicationFontFamilies(font_id)[0]
    colours = splash_palette(settings["theme"])
    logo = splash_logo(folder, colours["theme"])
    teal, blue = colours["wave_a"], colours["wave_b"]
    scale = settings["scale"]           # the label follows the user's text size, the picture does not

    class Splash(QWidget):
        def __init__(self):
            super().__init__(None, Qt.WindowType.SplashScreen | Qt.WindowType.FramelessWindowHint
                             | Qt.WindowType.WindowStaysOnTopHint)
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
            self.setFixedSize(WIDTH, HEIGHT)
            screen = QGuiApplication.primaryScreen()
            if screen is not None:
                area = screen.availableGeometry()
                self.move(area.center().x() - WIDTH // 2, area.center().y() - HEIGHT // 2)
            self.started = clock()
            self.colours = colours
            self.pacer = Pacer(read_kept(folder).get("times"), self.started, started_ago)
            self.progress = 0.0
            self.checked = 0.0
            self.closing = False
            self.timer = QTimer(self)
            self.timer.timeout.connect(self.tick)
            self.timer.start(16)

        def label(self) -> str:
            return QCoreApplication.translate("UVR", LABELS[self.pacer.stage]).upper()

        def leave(self):
            self.closing = True
            self.timer.stop()
            self.close()
            app.quit()

        def take_messages(self, now):
            while messages:
                word = messages.popleft()
                if word == NO_PIPE:
                    self.pacer.free_run(now)
                elif word != PIPE_CLOSED and self.pacer.report(word, now) and trace is not None:
                    trace(f"{self.pacer.stage} {self.pacer.shown:.4f}")

        def tick(self):
            now = clock()
            elapsed = now - self.started
            if os.environ.get("UVR6_SPLASH_SNAPSHOT") and elapsed > 1.5:
                self.grab().save(os.environ["UVR6_SPLASH_SNAPSHOT"])       # saves one picture of the splash and leaves
                self.leave()
                return
            self.take_messages(now)
            if self.pacer.done_at is None:
                if now - self.checked > 0.1:
                    self.checked = now
                    if parent_window_up():
                        self.pacer.report(READY, now)
                        if trace is not None:
                            trace(f"{READY} {self.pacer.shown:.4f}")
                    elif not parent_alive() or elapsed > LIMIT_S:
                        self.leave()
                        return
            else:
                since = now - self.pacer.done_at
                if since > FADE_FROM_S:
                    self.setWindowOpacity(max(0.0, 1.0 - (since - FADE_FROM_S) / FADE_S))
                if since > FADE_FROM_S + FADE_S:
                    self.leave()
                    return
            self.progress = self.pacer.advance(now)
            self.update()

        def mousePressEvent(self, event):
            # an impatient click changes nothing: a splash that went away on a click would make UVR
            # look as if it had quit
            event.accept()

        def closeEvent(self, event):
            # Alt+F4 on the splash does not take it away while UVR is still starting
            if self.closing:
                event.accept()
            else:
                event.ignore()

        def paintEvent(self, event):
            t = clock() - self.started
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            panel = QPainterPath()
            panel.addRoundedRect(QRectF(0.5, 0.5, WIDTH - 1, HEIGHT - 1), RADIUS, RADIUS)
            back = QLinearGradient(0, 0, 0, HEIGHT)
            back.setColorAt(0.0, colours["top"])
            back.setColorAt(1.0, colours["bottom"])
            p.fillPath(panel, back)
            p.setClipPath(panel)

            # the waves, fading out toward both edges as the waves of the banner do
            middle = HEIGHT * 0.635
            for amplitude, length, speed, phase, opacity in WAVES:
                path = QPainterPath()
                for i in range(0, WIDTH + 1, 4):
                    u = i / WIDTH
                    envelope = math.sin(math.pi * u) ** 1.4
                    y = middle + 0.72 * amplitude * envelope * (math.sin(u * math.tau * length + phase + t * speed * 2.2)
                                                         + 0.35 * math.sin(u * math.tau * length * 2.3 - t * speed * 1.4))
                    if i == 0:
                        path.moveTo(i, y)
                    else:
                        path.lineTo(i, y)
                line = QLinearGradient(0, 0, WIDTH, 0)
                edge, mid_a, mid_b, end = QColor(teal), QColor(teal), QColor(blue), QColor(blue)
                edge.setAlphaF(0.0)
                mid_a.setAlphaF(opacity)
                mid_b.setAlphaF(opacity)
                end.setAlphaF(0.0)
                line.setColorAt(0.0, edge)
                line.setColorAt(0.3, mid_a)
                line.setColorAt(0.7, mid_b)
                line.setColorAt(1.0, end)
                p.setPen(QPen(line, 1.6))
                p.drawPath(path)

            # the logo, above the waves
            if not logo.isNull():
                w = 330
                h = w * logo.height() / logo.width()
                p.drawPixmap(QRectF((WIDTH - w) / 2, 36, w, h), logo, QRectF(logo.rect()))

            # the load bar
            bar = QRectF(70, HEIGHT - 56, WIDTH - 140, 5)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(colours["track"])
            p.drawRoundedRect(bar, 2.5, 2.5)
            fill = QRectF(bar.x(), bar.y(), max(5.0, bar.width() * self.progress), bar.height())
            colour = QLinearGradient(bar.x(), 0, bar.right(), 0)
            colour.setColorAt(0.0, colours["bar_a"])
            colour.setColorAt(1.0, colours["bar_b"])
            p.setBrush(colour)
            p.drawRoundedRect(fill, 2.5, 2.5)

            # the label: one short line, never wider than the bar
            text = self.label()
            p.setPen(colours["text"])
            size = max(10, round(12 * scale))
            font = QFont(family)
            while True:
                font.setPixelSize(size)
                font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.2 * size / 12)
                if size <= 9 or QFontMetricsF(font).horizontalAdvance(text) <= bar.width():
                    break
                size -= 1
            if QFontMetricsF(font).horizontalAdvance(text) > bar.width():
                text = QFontMetricsF(font).elidedText(text, Qt.TextElideMode.ElideRight, bar.width())
            p.setFont(font)
            p.drawText(QRectF(0, HEIGHT - 43, WIDTH, 24), Qt.AlignmentFlag.AlignCenter, text)

            p.setClipping(False)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(colours["edge"], 1))
            p.drawPath(panel)
            p.end()

    return Splash()


NO_PIPE = "<no pipe>"            # the reader found no pipe to read steps from
PIPE_CLOSED = "<pipe closed>"    # the application closed its end (it reached "ready", or it is gone)


def _read_steps(messages) -> None:
    """Runs on a thread of the splash process: reads the words the application writes to this
    process's standard input and hands them to the window. Windows calls are used directly, so
    it works in the windowed executable too, where Python's own sys.stdin is not set up."""
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        kernel32.GetStdHandle.restype = wintypes.HANDLE
        kernel32.GetFileType.argtypes = [wintypes.HANDLE]
        kernel32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_char_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                                      ctypes.c_void_p]
        handle = kernel32.GetStdHandle(-10)                       # STD_INPUT_HANDLE
        if not handle or handle == wintypes.HANDLE(-1).value or kernel32.GetFileType(handle) != 3:      # FILE_TYPE_PIPE
            messages.append(NO_PIPE)
            return
        block = ctypes.create_string_buffer(256)
        got = wintypes.DWORD()
        pending = b""
        while True:
            if not kernel32.ReadFile(handle, block, 256, ctypes.byref(got), None) or got.value == 0:
                messages.append(PIPE_CLOSED)
                return
            pending += block.raw[:got.value]
            while b"\n" in pending:
                line, pending = pending.split(b"\n", 1)
                messages.append(line.decode("ascii", "replace").strip())
            if len(pending) > 256:          # never a word this long: whatever writes is not UVR
                pending = b""
    except Exception:  # noqa: BLE001
        messages.append(NO_PIPE)


def run(parent_pid: int, user_data: str = "", spawned_at: float = 0.0) -> int:
    """The splash process. It closes when the application's window is on screen, when the
    application is gone, or after ``LIMIT_S``."""
    import collections
    import ctypes
    import threading
    from ctypes import wintypes

    from PySide6.QtWidgets import QApplication

    user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
    kernel32.OpenProcess.restype = wintypes.HANDLE
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    parent = kernel32.OpenProcess(0x00100000, False, parent_pid)          # SYNCHRONIZE

    def parent_alive() -> bool:
        return bool(parent) and kernel32.WaitForSingleObject(wintypes.HANDLE(parent), 0) == 258      # WAIT_TIMEOUT

    def parent_window_up() -> bool:
        found = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def each(hwnd, _):
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if pid.value == parent_pid and user32.IsWindowVisible(hwnd) and user32.GetWindowTextLengthW(hwnd) > 0:
                # a cloaked window is not on the screen yet: the application draws its first picture behind
                # the cloak and lifts it when the picture is whole (uvr6/ui/first_show.py)
                cloaked = wintypes.DWORD(0)
                try:
                    ctypes.windll.dwmapi.DwmGetWindowAttribute(wintypes.HWND(hwnd), 14, ctypes.byref(cloaked), 4)
                except Exception:  # noqa: BLE001
                    cloaked = wintypes.DWORD(0)
                if cloaked.value:
                    return True
                # the dev build runs in a console, and Windows counts that console's window as
                # the window of the program running in it: it is not UVR's window
                name = ctypes.create_unicode_buffer(64)
                user32.GetClassNameW(hwnd, name, 64)
                if name.value != "ConsoleWindowClass":
                    found.append(hwnd)
                    return False
            return True

        user32.EnumWindows(each, 0)
        return bool(found)

    trace = None
    if os.environ.get("UVR6_SPLASH_TRACE"):      # prints the steps the splash took to its output
        def trace(line: str) -> None:
            try:
                sys.stdout.write(line + "\n")
                sys.stdout.flush()
            except Exception:  # noqa: BLE001
                pass

    app = QApplication(sys.argv[:1])
    folder = user_data_folder(user_data)
    _install_language(app, start_settings(folder)["language"])
    messages = collections.deque()
    threading.Thread(target=_read_steps, args=(messages,), name="uvr6-splash-steps", daemon=True).start()
    started_ago = min(30.0, max(0.0, time.time() - spawned_at)) if spawned_at > 0 else 0.0
    splash = build_splash(folder, messages, parent_alive, parent_window_up, started_ago, trace=trace)
    splash.show()
    if trace is not None:
        trace(f"shown {started_ago:.3f}")
    return app.exec()


def main_from_args(args: list) -> int:
    """``PID [USER_DATA [SPAWNED]]``: what follows the splash flag on the command line."""
    try:
        spawned_at = float(args[2]) if len(args) > 2 else 0.0
    except ValueError:
        spawned_at = 0.0
    return run(int(args[0]), args[1] if len(args) > 1 else "", spawned_at)


if __name__ == "__main__":
    sys.exit(main_from_args(sys.argv[1:]))
