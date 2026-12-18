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
SHIPPED_COPY = ".logo"              # the ending of shipped_logo_copy
SHIPPED_FOLDER = ("img", "splash")  # in the resources: the logo of every theme, shown until a kept picture is good
LOGO_RETRY_S = 5.0                 # a logo that can't be read at first (a virus scanner holding a new file) is tried every 0.1 s
LOGO_RETRY_SLOW_S = 0.5            # and after that every half second, for as long as the splash is up
LOGO_FADE_S = 0.25                 # a logo that comes after the splash is up fades in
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
    if os.name != "nt" and not user_data and not os.environ.get("UVR_USER_DATA_DIR"):
        return _user_data_folder_posix()
    return user_data or os.environ.get("UVR_USER_DATA_DIR") or os.path.join(os.environ.get("APPDATA", ""), "UVR")


def _user_data_folder_posix() -> str:
    """``user_data_folder`` away from Windows, where there is no APPDATA: the folder the application
    itself keeps its settings in (the rule of uvr6.paths.default_user_data_dir, repeated here so the
    splash loads nothing for it). Without it the splash of a Mac read no settings: UVR Dark's colours
    whatever the theme, and no kept logo."""
    home = os.path.expanduser("~")
    if sys.platform == "darwin":
        return os.path.join(home, "Library", "Application Support", "UVR")
    return os.path.join(os.environ.get("XDG_DATA_HOME", os.path.join(home, ".local", "share")), "UVR")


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
        if os.name != "nt":
            # macOS keeps a finished child in its process table until its parent asks how it ended.
            # A thread that only waits for the splash asks, so no dead entry stays for as long as UVR runs
            import threading

            threading.Thread(target=process.wait, name="uvr6-splash-ended", daemon=True).start()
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


def stamp_matches(kept_source, logo_path: str) -> bool:
    """Whether the kept picture was made from this logo. UVR 6.0.0 and 6.0.1 stamped it with the logo's
    size and time, and a patch writes the logo again with a new time, so the first splash after the
    update to 6.0.2 showed the plain logo. That older stamp is taken on its size alone. The next close
    writes the new stamp."""
    now = logo_source_stamp(logo_path)
    if kept_source == now:
        return True
    return (isinstance(kept_source, list) and len(kept_source) == 2 and type(kept_source[0]) is int
            and type(kept_source[1]) is int and kept_source[0] == now[0])


def logo_inks(chosen) -> list:
    """The colours a theme's logo is made with. They are kept with the picture at a close: a patch that changes
    them makes the kept picture stale, and the splash shows the theme's own picture instead."""
    hue = getattr(chosen, "banner_mark_hue", -1.0)
    return [str(getattr(chosen, "banner_logo_ink", "") or ""), str(getattr(chosen, "banner_subtitle_ink", "") or ""),
            round(float(-1.0 if hue is None else hue), 4), round(float(getattr(chosen, "banner_six_lift", 0.0) or 0.0), 4),
            round(float(splash_glyph_lift(chosen)), 4)]


def theme_named(theme_name):
    """The theme of that name. None when there is none or the themes can't be read."""
    try:
        from uvr6.ui import theme

        return theme.THEMES.get(str(theme_name or ""))
    except Exception:  # noqa: BLE001
        return None


def picked_splash_font(theme_name, choice) -> str:
    """The font the logo's lettering is set in, decided as the application decides it (theme.picked_font): the
    Font choice when it is one of the choices and not the theme's own font, else "" (the logo as drawn)."""
    try:
        from uvr6.ui import theme

        chosen = theme.THEMES.get(str(theme_name or ""))
        if choice and choice in theme.FONT_CHOICES and (chosen is None or choice != chosen.main_font):
            return str(choice)
    except Exception:  # noqa: BLE001
        pass
    return ""


def shipped_logo_name(theme_name) -> str:
    """The file of a theme's own splash logo: "UVR Dark" is uvr_dark.png."""
    return str(theme_name or "").strip().lower().replace(" ", "_") + ".png"


def shipped_logo_path(theme_name) -> str:
    return os.path.join(resources_folder(), *SHIPPED_FOLDER, shipped_logo_name(theme_name))


def shipped_logo_copy(theme_name) -> str:
    """The same picture once more, byte for byte, under a name that isn't a picture's. Norton (and Avast and
    AVG) first run a program they don't know in a closed test box, where every .png and .jpg is hidden. That
    run shows the splash for ten seconds, and it had no logo."""
    return os.path.splitext(shipped_logo_path(theme_name))[0] + SHIPPED_COPY


def themed_splash_logo(chosen, font: str = ""):
    """The logo as the banner shows it in this theme: the banner's own colours in the banner's own order
    (BannerWidget.themed_logo), the 6's lift included, with the lettering in the picked font when there
    is one. remember() keeps it at every close, and tools/dev/make_splash_logos.py makes the picture of
    every theme that ships with UVR from it, with no font picked."""
    from PySide6.QtGui import QPixmap

    from uvr6.ui import theme
    from uvr6.ui.widgets.banner import LOGO_FILE, BannerWidget, lettered_logo

    logo = QPixmap(str(theme.RESOURCES / "img" / LOGO_FILE))
    if logo.isNull():
        return logo
    if font:
        logo = lettered_logo(logo, font)
    return BannerWidget.themed_logo(logo, chosen.banner_logo_ink, chosen.banner_subtitle_ink,
                                    chosen.banner_mark_hue, float(getattr(chosen, "banner_six_lift", 0.0) or 0.0),
                                    splash_glyph_lift(chosen))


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
        from uvr6.ui.widgets.banner import LOGO_FILE

        chosen = theme.current()
        logo_path = str(theme.RESOURCES / "img" / LOGO_FILE)
        folder = os.path.join(str(user_data_dir), "temp")
        before = read_kept(str(user_data_dir))
        facts = {"theme": chosen.name, "source": logo_source_stamp(logo_path), "made": LOGO_VERSION,
                 "inks": logo_inks(chosen)}
        font = theme.picked_font()
        if font:
            facts["font"] = font        # the lettering in the picked font, as the banner shows it
        picture = os.path.join(folder, KEPT_LOGO)
        if any(before.get(k) != v for k, v in facts.items()) or before.get("font", "") != font or not os.path.isfile(picture):
            logo = themed_splash_logo(chosen, font)
            if logo.isNull():
                return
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
        if os.name != "nt":
            # a Mac application keeps its files apart from its programs (Contents/Frameworks and
            # Contents/Resources, nothing beside UVR in Contents/MacOS): without this the splash of
            # the Mac application found neither the logo nor its font
            base = getattr(sys, "_MEIPASS", "") or base
    if base:
        return os.path.join(base, "uvr6", "ui", "resources")
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources")


def start_settings(folder: str) -> dict:
    """The settings the splash follows, read straight from settings.json (the settings
    module is far too heavy for a splash). Anything missing or unreadable gives the defaults."""
    found = {"theme": None, "language": "system", "scale": 1.0, "font": "", "progress": True}
    try:
        with open(os.path.join(folder, "settings.json"), encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data.get("ui_theme"), str):
            found["theme"] = data["ui_theme"]
        if isinstance(data.get("ui_language"), str):
            found["language"] = data["ui_language"]
        if isinstance(data.get("ui_font"), str):
            found["font"] = data["ui_font"]
        if isinstance(data.get("is_splash_progress"), bool):
            found["progress"] = data["is_splash_progress"]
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


def splash_logo(folder: str, theme_name: str, font_choice: str = ""):
    """The logo to draw (best_splash_logo)."""
    return best_splash_logo(folder, theme_name, font_choice)[0]


def best_splash_logo(folder: str, theme_name: str, font_choice: str = ""):
    """The logo to draw, always in the theme's own colours, and whether it is the theme's real logo. The
    first start after a patch showed the plain logo, its 6 and its lettering in UVR Dark's teal, under
    another theme's background and waves: the picture kept at the last close was the only themed logo
    there was, and a patch or a theme changed since made it stale.

    - with a font picked (the lettering redrawn in it), the picture kept at the last close, when it was made
      for this theme, this font, this logo and these logo colours
    - else the theme's own picture that ships with UVR, exactly what the banner shows with no font picked:
      every start with no font picked, the first start after an install or a patch, a kept picture that
      is stale
    - when that can't be read, its copy (shipped_logo_copy)
    - when that can't be read either (a virus scanner holding the new files of an install or a patch), the same
      picture made here, the way UVR makes it at a close
    - when not even that can be made, the logo as drawn filled with the theme's own colour (inked_whole),
      and build_splash keeps trying for the real one

    A null picture only while no logo file can be read at all: build_splash tries again until one can."""
    from PySide6.QtGui import QPixmap

    logo_path = os.path.join(resources_folder(), "img", "uvr6_logo.png")
    picked = picked_splash_font(theme_name, font_choice)
    if picked:
        try:
            kept = read_kept(folder)
            chosen = theme_named(theme_name)
            if (chosen is not None and kept.get("made") == LOGO_VERSION and kept.get("theme") == theme_name
                    and kept.get("font", "") == picked and kept.get("inks") == logo_inks(chosen)
                    and stamp_matches(kept.get("source"), logo_path)):
                themed = QPixmap(os.path.join(folder, "temp", KEPT_LOGO))
                if not themed.isNull():
                    return themed, True
        except Exception:  # noqa: BLE001
            pass
    shipped = QPixmap(shipped_logo_path(theme_name))
    if not shipped.isNull():
        return shipped, True
    try:
        with open(shipped_logo_copy(theme_name), "rb") as f:
            shipped.loadFromData(f.read())
    except OSError:
        pass
    if not shipped.isNull():
        return shipped, True
    made = made_in_splash(theme_name)
    if not made.isNull():
        return made, True
    return inked_whole(QPixmap(logo_path), theme_name), False


def made_in_splash(theme_name: str):
    """The theme's own picture made here, the way UVR makes it at a close (it needs numpy and the banner
    module, a moment longer than reading the shipped picture). A null picture when it can't be made."""
    from PySide6.QtGui import QPixmap

    try:
        chosen = theme_named(theme_name)
        if chosen is not None:
            return themed_splash_logo(chosen)
    except Exception:  # noqa: BLE001
        pass
    return QPixmap()


def last_resort_ink(chosen) -> str:
    """The one colour of inked_whole: the light family's deep logo ink, the lettering's ink on a dark theme.
    "" when the logo as drawn is the theme's own look (it has no inks of its own)."""
    if not chosen.is_dark:
        return chosen.banner_logo_ink or chosen.heading
    if not (chosen.banner_logo_ink or chosen.banner_subtitle_ink) and float(chosen.banner_mark_hue) < 0.0:
        return ""
    return chosen.banner_subtitle_ink or chosen.banner_logo_ink or chosen.accent_bright


def inked_whole(logo, theme_name):
    """The last resort, when neither the shipped picture nor a picture made here is there: the logo as drawn
    filled with the theme's own colour (one cheap fill), so that not even then does the plain logo's teal
    show under a theme with other colours. A theme whose own look has the plain colours keeps it as drawn."""
    try:
        from PySide6.QtGui import QColor, QPainter

        from uvr6.ui import theme

        chosen = theme.THEMES.get(theme_name)
        if chosen is None or logo.isNull():
            return logo
        ink = last_resort_ink(chosen)
        if not ink:
            return logo
        inked = logo.copy()
        p = QPainter(inked)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        p.fillRect(inked.rect(), QColor(ink))
        p.end()
        return inked
    except Exception:  # noqa: BLE001
        return logo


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


def _install_language(app, language: str, folder: str = "") -> None:
    """The label in the user's language. English, the usual case, loads nothing. ``folder`` is the user data
    folder, where an installed language pack is."""
    try:
        from PySide6.QtCore import QLocale

        code = language if language and language != "system" else QLocale.system().name()
        if code.lower().startswith("en"):
            return
        from uvr6.ui import i18n

        if language.startswith(i18n.PACK_PREFIX):
            from uvr6.ui import language_packs

            language_packs.set_packs_dir(os.path.join(folder, "languages"))
            i18n.install_pack(app, language, only=LABELS.values())      # the rest is the window's to read
            return
        i18n.install_translator(app, language)
    except Exception:  # noqa: BLE001
        pass


WIDTH, HEIGHT, RADIUS = 560, 300, 18
NO_PROGRESS_DROP = 27              # how far the logo and the waves stand lower without the bar and its label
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
    logo, logo_good = best_splash_logo(folder, colours["theme"], settings.get("font", ""))
    teal, blue = colours["wave_a"], colours["wave_b"]
    scale = settings["scale"]           # the label follows the user's text size, the picture does not
    # Show progress on the startup screen off: no bar and no label, and the logo and the waves move down
    # to the middle of the room that leaves
    with_progress = settings["progress"]
    drop = 0 if with_progress else NO_PROGRESS_DROP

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
            self.logo = logo
            self.logo_good = logo_good      # the theme's real logo: nothing more to look for
            self.logo_tried = self.started
            self.logo_before = None         # the stand-in a better logo fades over
            self.logo_since = None          # when a logo that came late arrived (it fades in from then)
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

        def look_for_logo(self, now):
            """The first start after an install or a patch: a virus scanner can hold the new files for a moment.
            Tried again for as long as the splash is up. The logo fades in when it comes, over the stand-in."""
            self.logo_tried = now
            found, good = best_splash_logo(folder, colours["theme"], settings.get("font", ""))
            if found.isNull() or (not good and not self.logo.isNull()):
                return
            self.logo_before = None if self.logo.isNull() else self.logo
            self.logo, self.logo_good, self.logo_since = found, good, now

        def tick(self):
            now = clock()
            elapsed = now - self.started
            if os.environ.get("UVR6_SPLASH_SNAPSHOT") and elapsed > 1.5:
                self.grab().save(os.environ["UVR6_SPLASH_SNAPSHOT"])       # saves one picture of the splash and leaves
                self.leave()
                return
            if not self.logo_good and now - self.logo_tried > (0.1 if elapsed < LOGO_RETRY_S else LOGO_RETRY_SLOW_S):
                self.look_for_logo(now)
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
            middle = HEIGHT * 0.635 + drop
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
            shown = 1.0
            if self.logo_since is not None:
                shown = max(0.0, min(1.0, (clock() - self.logo_since) / LOGO_FADE_S))
                if shown >= 1.0:
                    self.logo_before, self.logo_since = None, None
            for logo, opacity in ((self.logo_before, 1.0 - shown), (self.logo, shown)):
                if logo is None or logo.isNull() or opacity <= 0.0:
                    continue
                w = 330
                h = w * logo.height() / logo.width()
                p.setOpacity(opacity)
                p.drawPixmap(QRectF((WIDTH - w) / 2, 36 + drop, w, h), logo, QRectF(logo.rect()))
            p.setOpacity(1.0)
            if with_progress:
                self.paint_progress(p)

            p.setClipping(False)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(colours["edge"], 1))
            p.drawPath(panel)
            p.end()

        def paint_progress(self, p):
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

    return Splash()


NO_PIPE = "<no pipe>"            # the reader found no pipe to read steps from
PIPE_CLOSED = "<pipe closed>"    # the application closed its end (it reached "ready", or it is gone)


def _read_steps(messages) -> None:
    """Runs on a thread of the splash process: reads the words the application writes to this
    process's standard input and hands them to the window. Windows calls are used directly, so
    it works in the windowed executable too, where Python's own sys.stdin is not set up."""
    if os.name != "nt":
        _read_steps_posix(messages)
        return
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


_pipe_gone = []      # not empty once the reader below has no pipe left to read (macOS)


def _read_steps_posix(messages) -> None:
    """``_read_steps`` on macOS: the same words from the same pipe, read from file descriptor 0
    itself, which is there in the windowed application too."""
    try:
        import stat

        if not stat.S_ISFIFO(os.fstat(0).st_mode):
            _pipe_gone.append(NO_PIPE)
            messages.append(NO_PIPE)
            return
        pending = b""
        while True:
            block = os.read(0, 256)
            if not block:
                _pipe_gone.append(PIPE_CLOSED)
                messages.append(PIPE_CLOSED)
                return
            pending += block
            while b"\n" in pending:
                line, pending = pending.split(b"\n", 1)
                messages.append(line.decode("ascii", "replace").strip())
            if len(pending) > 256:          # never a word this long: whatever writes is not UVR
                pending = b""
    except Exception:  # noqa: BLE001
        _pipe_gone.append(NO_PIPE)
        messages.append(NO_PIPE)


def _mac_window_on_screen(pid: int) -> bool:
    """True when the process ``pid`` has an ordinary window on the screen. Asks macOS for the list of
    windows (owner and layer only, which needs no permission). False on any doubt."""
    try:
        import ctypes

        cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        cg.CGWindowListCopyWindowInfo.restype = ctypes.c_void_p
        cg.CGWindowListCopyWindowInfo.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        cf.CFArrayGetCount.restype = ctypes.c_long
        cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
        cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
        cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
        cf.CFDictionaryGetValue.restype = ctypes.c_void_p
        cf.CFDictionaryGetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cf.CFNumberGetValue.restype = ctypes.c_bool
        cf.CFNumberGetValue.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p]
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        key_owner = ctypes.c_void_p.in_dll(cg, "kCGWindowOwnerPID")
        key_layer = ctypes.c_void_p.in_dll(cg, "kCGWindowLayer")
        windows = cg.CGWindowListCopyWindowInfo(1 | 16, 0)      # on screen only, no desktop elements
        if not windows:
            return False
        try:
            for i in range(cf.CFArrayGetCount(windows)):
                entry = cf.CFArrayGetValueAtIndex(windows, i)
                owner, layer = ctypes.c_int32(-1), ctypes.c_int32(-1)
                owner_ref = cf.CFDictionaryGetValue(entry, key_owner)
                layer_ref = cf.CFDictionaryGetValue(entry, key_layer)
                if owner_ref and layer_ref and cf.CFNumberGetValue(owner_ref, 3, ctypes.byref(owner)) \
                        and cf.CFNumberGetValue(layer_ref, 3, ctypes.byref(layer)):      # 3: a 32 bit number
                    if owner.value == pid and layer.value == 0:
                        return True
            return False
        finally:
            cf.CFRelease(windows)
    except Exception:  # noqa: BLE001
        return False


def _mac_no_dock_icon() -> None:
    """The splash process draws one window and nothing else: macOS is told it is an accessory, so it
    gets no icon in the Dock and no menu bar of its own beside UVR's. Never raises."""
    try:
        import ctypes
        import ctypes.util

        objc = ctypes.CDLL(ctypes.util.find_library("objc"))
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        shared = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        policy = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long)(("objc_msgSend", objc))
        application = shared(objc.objc_getClass(b"NSApplication"), objc.sel_registerName(b"sharedApplication"))
        if application:
            policy(application, objc.sel_registerName(b"setActivationPolicy:"), 1)      # 1: accessory
    except Exception:  # noqa: BLE001
        pass


def _run_posix(parent_pid: int, user_data: str = "", spawned_at: float = 0.0) -> int:
    """``run`` on macOS. The application says "ready" over the pipe once its window is shown, and that
    is what ends the splash. The look at the screen is only for a start whose pipe is gone before
    that word (a message box shown in place of the window): the splash leaves for it too."""
    import collections
    import threading

    if sys.platform == "darwin":
        os.environ.setdefault("QT_MAC_DISABLE_FOREGROUND_APPLICATION_TRANSFORM", "1")
    from PySide6.QtWidgets import QApplication

    def parent_alive() -> bool:
        try:
            if os.getppid() == 1:       # the application is gone and this process was handed to the system
                return False
            os.kill(parent_pid, 0)
            return True
        except OSError:
            return False

    def parent_window_up() -> bool:
        return bool(_pipe_gone) and sys.platform == "darwin" and _mac_window_on_screen(parent_pid)

    trace = None
    if os.environ.get("UVR6_SPLASH_TRACE"):      # prints the steps the splash took to its output
        def trace(line: str) -> None:
            try:
                sys.stdout.write(line + "\n")
                sys.stdout.flush()
            except Exception:  # noqa: BLE001
                pass

    app = QApplication(sys.argv[:1])
    if sys.platform == "darwin" and app.platformName() == "cocoa":
        _mac_no_dock_icon()
    folder = user_data_folder(user_data)
    _install_language(app, start_settings(folder)["language"], folder)
    messages = collections.deque()
    threading.Thread(target=_read_steps, args=(messages,), name="uvr6-splash-steps", daemon=True).start()
    started_ago = min(30.0, max(0.0, time.time() - spawned_at)) if spawned_at > 0 else 0.0
    splash = build_splash(folder, messages, parent_alive, parent_window_up, started_ago, trace=trace)
    if sys.platform == "darwin":
        # macOS hides a window of this kind the moment another application comes to the front, and UVR
        # itself does exactly that when its window opens: the splash would be gone before it could fade
        # over the finished window. With this it stays until it leaves by itself, as on Windows
        from PySide6.QtCore import Qt

        splash.setAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow)
    splash.show()
    if trace is not None:
        trace(f"shown {started_ago:.3f}")
    return app.exec()


def run(parent_pid: int, user_data: str = "", spawned_at: float = 0.0) -> int:
    """The splash process. It closes when the application's window is on screen, when the
    application is gone, or after ``LIMIT_S``."""
    if os.name != "nt":
        return _run_posix(parent_pid, user_data, spawned_at)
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
    _install_language(app, start_settings(folder)["language"], folder)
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
