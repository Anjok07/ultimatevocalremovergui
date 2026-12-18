"""The UVR6 banner: the wave field with the logo.

A band of fine "guilloche" lines, each a blend of three slowly morphing
waveforms pinched at both ends, drawn in a theme's wave gradient that
fades out at the edges, with faint dots scattered behind and the UVR6
logo centered over a feathered readability zone. A small sun / moon
switch in the top right corner swaps between the dark and the light
family of themes (the window remembers the last theme of each).

Theme: the field, the dots, the wave gradient, the halo, the readability
zone, the subtitle ink and the ink of the theme switch are theme tokens
(``banner_bg``, ``banner_dot``, ``banner_wave``, ``banner_wave_alpha``,
``banner_halo``, ``banner_halo_alpha``, ``banner_zone`` with its
``banner_zone_rx``, ``banner_zone_ry`` and ``banner_zone_plateau``,
``banner_subtitle_ink``, ``banner_six_lift``, ``banner_toggle_ink``), so every theme owns its
banner outright: near black with the design's teal to navy waves on UVR
Dark, deep navy with its own blues on UVR Midnight, orchid to indigo on
UVR Violet, and a true light masthead on the light family
(a pale tint of the theme with the logo redrawn in a
deep shade of the theme's colour, never an inverted logo). Nothing in here
keys on whether the body is dark: the dots take the wave's colour on a
dark field and the theme's dot colour on a light one by looking at the
field itself, and the switch's track is the toggle ink at a low alpha on
every theme. The logo keeps its gradient 6 on every theme (the 6 a shade
lighter where a theme's ``banner_six_lift`` asks, UVR Violet alone: its
field would swallow the dark end of the 6). The dark themes keep the white
wordmark, the light family redraws the wordmark and the glyph in
``banner_logo_ink``. The subtitle line under the wordmark (ULTIMATE VOCAL
REMOVER) is recoloured into ``banner_subtitle_ink`` so it reads on the
theme's field. ``themed_logo`` applies these in one order shared with the
splash screens.

The readability zone: the wave
lines are attenuated behind the logo and the words under it, with a soft
elliptical falloff. ``banner_zone`` is how much of their opacity stays at
the centre, the keep is flat out to ``banner_zone_plateau`` of the zone's
reach, and a smoothstep feather takes it back to full opacity at the rim,
so the wordmark reads on a still banner and a moving one alike, with no
box, no edge and no halo blob: the halo (``banner_halo_alpha``) is 0 on
every shipped theme and its code path does nothing then.

Size: the banner is as wide as the window and ``BASE_HEIGHT`` tall at
scale 1.0 (following the UI scale), or less on a screen with little
height (the window sets a limit, never under ``MIN_HEIGHT``): the banner
is decoration and gives up height before any control does. The logo
keeps its aspect ratio, is scaled from the full size source for the
device pixel ratio and is never upscaled, so it stays sharp on HiDPI
screens and simply gets more wave on either side when the window is wider.

Animation: the waves move in a loop of ``LOOP_SECONDS``. The frames of
one period of the motion (the lines alone, on a transparent layer) are
rendered once, off the GUI thread, for the banner's size and scale, and
a tick of the animation is then one cached image drawn over the static
field and under the logo: under a millisecond of GUI thread time
whatever the machine, nothing the interface can feel. The motion is
periodic by construction (every wave component breathes with a sine of
the loop period, none drifts), so the last frame runs into the first
without a seam, and its swing is the same whatever the frame count, so
more frames mean a smoother motion and never a different one.

The rate is adaptive: the display runs at one of
``FPS_TIERS`` (about 24 frames a second when idle on a capable system,
14 on a moderate one, 8 under heavy processing, 5 when frames keep
missing their time) or stands still on the resting frame under severe
pressure, and the loop holds as many frames as the tier needs for its
period, within ``FRAME_BUDGET_BYTES`` (a very wide banner or a high
device pixel ratio renders the frames at a reduced internal resolution,
scaled smoothly, and takes a lower tier when even that does not fit).
A ``RateController`` watches how late every tick runs, how long a paint
takes, how late the event loop runs (a coarse monitor timer, which a
model loading on the GUI thread delays like everything else) and whether
a job is running, and steps the tier down at once and up only after a
quiet spell (hysteresis), so the rate never flaps. Lowering the tier
plays the same loop at the same speed with fewer frames shown, and the
loop is rendered again for the new count in the background. Nothing
here ever blocks the GUI thread.

Policy: nothing at all while the banner is hidden, the window is
minimized or the application is in the background, and off entirely (one
still frame) when the "Animate the banner" setting is off or Reduce
motion is on.

The resting frame: whenever the animation stops, for any reason (the
setting, Reduce motion, the application going to the background, the
window minimized, a loop that could not be rendered, severe pressure),
the banner shows one designated frame rather than wherever the loop
happened to be: the calmest frame of the loop, the one whose lines run
flattest across the logo (``resting_index``), chosen once per loop from
the same arithmetic that makes the frames. A banner the user stops glides
to that frame in a short crossfade (``CROSSFADE_MS``; Reduce motion snaps
to it), and the animation resumes from that frame's moment of the loop.
A loop that fails to render (no memory for the frames, a surprise in the
painter) leaves the resting frame on screen, rendered once, with the
animation off, and the render is tried again only when the banner's
size or scale changes, at most ``MAX_LOOP_FAILURES`` times for one size.

The static layers (the field with the dots, the halo with the logo) are
cached pixmaps, scaled once per size and device pixel ratio. The wave
path of a frame is vectorized with numpy and handed to Qt as one path in
one call (the path's own stream format, checked once against a path
built by hand), stroked with a solid pen into a mask and filled with the
gradient in one composite, then attenuated behind the logo in one more.
"""
from __future__ import annotations

import logging
import math
import time

import numpy as np
import shiboken6
from PySide6.QtCore import QByteArray, QDataStream, QEvent, QObject, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush, QColor, QFont, QFontMetricsF, QGuiApplication, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap,
    QPolygonF, QRadialGradient, QTransform,
)
from PySide6.QtWidgets import QApplication, QSizePolicy, QWidget

from uvr6.ui import i18n, theme
from uvr6.ui.i18n import tr
from uvr6.ui.workers import FunctionWorker, still_running

log = logging.getLogger(__name__)

LOGO_FILE = "uvr6_logo.png"

# the design's own wave gradient, left to right (position, hex): what a theme without one shows. It
# lives with the themes (theme.DESIGN_WAVE, which UVR Dark, Classic and the light family name as their
# own stops) and is also available here under this name.
WAVE_GRADIENT = theme.DESIGN_WAVE

LOOP_SECONDS = 3.0          # one period of the motion, whatever the frame count
FPS_TIERS = (24, 14, 8, 5)  # the display rates: idle on a capable system, moderate, under load, missing frames
BUSY_MAX_FPS = 8            # while a job runs: the worker needs the interpreter more than the banner does
IDLE_FPS = FPS_TIERS[0]     # the rate the banner starts at
BUSY_FPS = BUSY_MAX_FPS
MIN_FPS = FPS_TIERS[-1]
LOOP_FRAMES = 24            # the base frame count of a loop: the swing of the motion is scaled to it
MIN_LOOP_FRAMES = 15        # the fewest frames a loop holds (the lowest tier's period)
REFERENCE_FRAMES = 36       # the loop length the motion amplitudes below were written for
MOTION_SWING = LOOP_FRAMES / REFERENCE_FRAMES   # the swing of the motion: the same at every frame count
FRAME_BUDGET_BYTES = 48 * 1024 * 1024   # the cached loop takes no more than this
MAX_WAVE_WIDTH = 2200       # logical pixels the wave layer spans at most, centered
# The "lines" style, the splash screen's waves: five sine lines, each
# (amplitude, wavelength, speed, phase, opacity), with speeds that share no period, so the picture
# never comes back to where it was (the dense loop repeats every LOOP_SECONDS). LINE_PACE slows
# them for a window that stays open all day.
LINE_WAVES = ((26, 1.15, 0.55, 0.0, 0.85), (20, 1.7, -0.4, 1.3, 0.55), (32, 0.8, 0.3, 2.6, 0.35),
              (14, 2.3, 0.75, 4.0, 0.45), (24, 1.4, -0.6, 5.2, 0.25))
LINE_PACE = 0.2736          # the share of the splash screen's speed
LINE_MIDDLE = 0.56          # where the lines run, as a share of the banner's height
# Each line runs on its own level around
# LINE_MIDDLE (LINE_SPREAD of the height per step), and every level drifts slowly up and down
# (LINE_DRIFT of a step, a period of roughly 20 to 30 seconds), so the lines part and pass one another gently.
LINE_LEVELS = (0.0, -1.0, 0.5, 1.0, -0.5)   # per line, in steps (the widest line stays near the middle)
LINE_SPREAD = 0.075
LINE_DRIFT = 0.45
LINE_DRIFT_SPEEDS = (0.83, 1.07, 0.71, 0.97, 0.89)   # in paced clock units, sharing no period
LINE_REACH = 0.0118         # amplitude per unit of a line's own amplitude, as a share of the banner's height
LINE_WIDTH = 0              # a cosmetic pen: one device pixel, whatever the scale
LINE_GAIN = 1.35            # the one pixel lines are drawn this much more opaque than the splash screen's wider ones
LINE_STEP = 6.0             # logical pixels between two points of a line (a slow sine needs no more)
LINE_LIFT = (150, 165)       # the least value of the two line colours (the stops are drawn dark for the glow of the field)
# The lines move like the splash screen's waves, which are drawn every 16 ms, timed by the clock.
# They run on a precise timer at up to 60 frames a second (Windows rounds a coarse timer to its 15.6 ms
# tick, which gives uneven frames), and every stop and start is eased: the waves slow to a stop and
# gather speed again, never jump
LINE_FPS_TIERS = (60, 40, 24, 12)   # the lines' rates: one sine per point is cheap, so they may run like the splash
# While a job runs (or the event loop runs late) the lines cost the job time: Python's lock is shared with the
# separation's thread, and the five 1.6 pixel strokes are nearly all of a banner paint. The banner
# must not slow a job down, and a frozen banner looks wrong, so it slows down instead:
# under a job the lines ease over LINE_BUSY_EASE_S to LINE_BUSY_PACE of their speed while the
# frame rate steps down the tiers one at a time to LINE_BUSY_MAX_FPS, and both ease back after it. The lines
# are stroked only every LINE_KEY_SPAN of their own time, into a picture, and every frame between shows the last
# two pictures crossfaded by the lines' clock: two blits a frame instead of five strokes, and the lines glide on
LINE_BUSY_MAX_FPS = 12
LINE_BUSY_PACE = 0.5                # the lines' speed under a job, as a share of their own
LINE_BUSY_EASE_S = 1.2              # the time from full speed to the job's pace, and back
# The same at all times, not only under a job: stroked live 60 times a second the lines would keep one
# core of a slower machine busy with UVR sitting idle. Pictures every
# LINE_KEY_SPAN of the lines' own time (4 a second at full pace, 2 under a job) and crossfades between them
LINE_KEY_SPAN = 0.25                # the lines' clock between two stroked pictures
LINE_KEYS_ALWAYS = True
LINE_EASE_IN_S = 0.55               # from standing still to full speed (a smoothstep over this)
LINE_EASE_OUT_S = 0.35              # from full speed to standing still, when the motion stops
LINE_HOLD_EASE_OUT_S = 0.2          # the same under an open list, a sliding drawer or another window: quicker
# The look of the lines: stroked 1.6 pixels wide, antialiased, at full resolution, as the splash screen
# strokes its own. One pixel lines move a row of pixels at a time, which reads as choppy at the banner's
# slow pace, and a stroke at a reduced resolution scaled back up looks beaded or pixelated in motion.
# The stroke is the cost (about 5 ms a frame at 920 pixels on a slower machine; a
# background thread does not help, Qt keeps Python's lock while it draws), so the lines' rate controller allows
# a longer paint before it lowers the rate (LINE_PAINT_FRACTION)
LINE_PEN = 1.6              # the splash screen's width, in logical pixels
# the lines' opacity against the splash screen's, low enough that they do not overwhelm the
# banner or look too bright
LINE_LAYER_GAIN = 0.665
LINE_PAINT_FRACTION = 0.6   # the share of a frame's interval a paint of the lines may take before the rate steps down
# The subtitle ULTIMATE VOCAL REMOVER is in the waves' own teal, so a line crossing it would blend into it.
# The lines never dip into the subtitle's lettering, stay a few pixels above its top, keep moving, and
# need no fade and no hard stop (a soft stop would flatten every deep dip into the gap): over
# the logo the lines' middle rises (LINE_FLOOR_LIFT) and their swing is made smaller just enough that the deepest
# dip they can ever make ends at the floor, the shape of each line kept, so a dip only grazes it and swings back
LINE_FLOOR_GAP = 4.0        # logical pixels the lines' edge stays above the subtitle's letters, at their deepest
LINE_FLOOR_LIFT = 0.16      # how far the lines' middle rises over the logo, as a share of the banner's height
LINE_FLOOR_EASE = 0.65      # the share of the logo's width over which the limit comes in at both ends (wide: no bend)
LINE_SUBTITLE_TOP = 0.837   # where the subtitle's letters start in the shipped logo, as a share of its height
MAX_RENDER_SCALE = 1.5      # the internal resolution of the frames, in pixels per logical pixel, at most
RENDER_SCALES = (1.5, 1.25, 1.0)   # the internal resolutions tried, largest first, until the frames fit the budget
BUSY_RISE = 1.18            # how much taller the waves stand while a job runs (a vertical scale of the frames)
LATE_FRACTION = 0.5         # a tick later than this share of its interval counts as late
PAINT_FRACTION = 0.4        # painting longer than this share of the interval counts as too slow
JUDGE_SECONDS = 1.5         # how long a tier is watched before it is judged
DEMOTE_LATE_SHARE = 0.4     # the share of late ticks in a judged spell that steps the tier down
SEVERE_LATE_SHARE = 0.8     # the share of very late ticks (twice the interval) that stops the motion
PROMOTE_AFTER_SECONDS = 8.0 # a quiet spell this long steps the tier back up (hysteresis)
STATIC_HOLD_SECONDS = 12.0  # how long the banner stands still after severe pressure before it tries again
MONITOR_INTERVAL_MS = 250   # the event loop monitor's own tick
FRONT_CHECK_MS = 1000       # how often Windows is asked which program is in front (see foreground_elsewhere)
HOLD_WAVES_UNDER_UI = True  # the waves hold while a list or menu is open or another UVR window is in front
LOOP_LAG_BUSY_MS = 120      # an event loop this late is treated as heavy processing
RECOVER_AFTER = 45          # ticks before a step up, roughly PROMOTE_AFTER_SECONDS * fps
REGENERATE_DELAY_MS = 120   # after the last resize before the loop is rendered again
CROSSFADE_MS = 360          # a stopping banner glides to its resting frame over this
CROSSFADE_FPS = 20          # the glide's own rate: a few short steps
MAX_LOOP_FAILURES = 3       # renders that may fail for one size before the resting frame stays for good
RESTING_SPAN = (0.22, 0.78) # the share of the width the resting frame is judged on: where the logo sits
# the halo under the logo: its radii as fractions of the logo's width and height (the vertical one
# capped at half the banner), where the glow starts to fade and how much is left there
HALO_RX = 0.80
HALO_RY = 1.35
HALO_MID_AT = 0.62
HALO_MID_KEEP = 0.88
# the readability zone's shape (the attenuated lines): an ellipse of the logo's width and height times
# the theme's banner_zone_rx and banner_zone_ry, flat out to banner_zone_plateau of its reach. These are
# the Theme defaults, for a banner that paints before its theme is applied.
ZONE_RX = theme.Theme.banner_zone_rx
ZONE_RY = theme.Theme.banner_zone_ry
ZONE_PLATEAU = theme.Theme.banner_zone_plateau
TOGGLE_TRACK_ALPHA = 30     # the switch's track: the toggle ink at this alpha, on every theme


class _PathBuilder:
    """Builds the wave lines as one QPainterPath straight from numpy arrays.

    QPainterPath reads its elements from a QDataStream (an int32 count, then
    int32 type, float64 x, float64 y per element, then the int32 start index
    and fill rule), so the whole frame can be packed with numpy and parsed
    by Qt in one call instead of thousands of ``lineTo`` calls from Python.
    The first instance checks the format against a path built by hand and
    falls back to ``lineTo`` for good if it does not match.
    """

    ELEMENT = np.dtype([("type", ">i4"), ("x", ">f8"), ("y", ">f8")])
    TAIL = np.dtype([("cstart", ">i4"), ("fill", ">i4")])
    MOVE_TO, LINE_TO = 0, 1
    _stream_ok: bool | None = None

    def __init__(self, lines: int, samples: int, check: bool = True):
        self.lines, self.samples = lines, samples
        count = lines * samples
        self._buf = np.zeros(4 + count * self.ELEMENT.itemsize + self.TAIL.itemsize, np.uint8)
        self._buf[:4] = np.frombuffer(np.array([count], ">i4").tobytes(), np.uint8)
        self._elements = self._buf[4:4 + count * self.ELEMENT.itemsize].view(self.ELEMENT).reshape(lines, samples)
        self._elements["type"] = self.LINE_TO
        self._elements["type"][:, 0] = self.MOVE_TO
        tail = self._buf[4 + count * self.ELEMENT.itemsize:].view(self.TAIL)
        tail["cstart"], tail["fill"] = 0, 0     # start index 0, Qt.OddEvenFill (0)
        self._xs = np.linspace(0.0, 1.0, samples)
        if check and _PathBuilder._stream_ok is None:
            _PathBuilder._stream_ok = _PathBuilder._check()

    @classmethod
    def streams(cls) -> bool:
        """Whether paths are packed for Qt in one call (False: built with ``lineTo``)."""
        if cls._stream_ok is None:
            cls._stream_ok = cls._check()
        return cls._stream_ok

    def set_xs(self, xs: np.ndarray) -> None:
        self._xs = np.asarray(xs, dtype=float)
        self._elements["x"] = self._xs[None, :]

    def build(self, rows: np.ndarray) -> QPainterPath:
        if self._stream_ok:
            path = self._streamed(rows)
            if path is not None:
                return path
            _PathBuilder._stream_ok = False
        return self._by_hand(rows)

    def _streamed(self, rows: np.ndarray) -> QPainterPath | None:
        self._elements["y"] = rows
        path = QPainterPath()
        QDataStream(QByteArray(self._buf.tobytes())) >> path
        return path if path.elementCount() == self.lines * self.samples else None

    def _by_hand(self, rows: np.ndarray) -> QPainterPath:
        xs = self._xs.tolist()
        path = QPainterPath()
        line_to = path.lineTo
        for row in rows:
            ys = row.tolist()
            path.moveTo(xs[0], ys[0])
            for x, y in zip(xs[1:], ys[1:]):
                line_to(x, y)
        return path

    @classmethod
    def _check(cls) -> bool:
        """Does Qt read the packed stream as the path built by hand? Checked once per process."""
        try:
            probe = cls(2, 3, check=False)
            probe.set_xs(np.array([0.0, 1.5, 3.0]))
            rows = np.array([[1.0, 2.0, 3.0], [4.5, 5.5, 6.5]])
            streamed, by_hand = probe._streamed(rows), probe._by_hand(rows)
            if streamed is None or streamed.elementCount() != by_hand.elementCount():
                return False
            for i in range(by_hand.elementCount()):
                a, b = streamed.elementAt(i), by_hand.elementAt(i)
                if a.type != b.type or abs(a.x - b.x) > 1e-9 or abs(a.y - b.y) > 1e-9:
                    return False
            return True
        except Exception:   # any surprise in the stream format: build by hand for good
            return False


def wave_rows_at(t: float, params: dict, level: float) -> np.ndarray:
    """The y position of every wave line at every sample at loop time ``t`` (seconds).

    Three waveforms of five sine components each, blended across the lines, under an envelope
    pinched at both ends. Every component's phase swings with a sine of the loop period (one or
    two swings a loop), so the picture at ``t + LOOP_SECONDS`` is the picture at ``t``. The swing
    is the same whatever the frame count of the loop: a loop of more frames shows the same motion
    in smaller steps."""
    h = params["height"]
    x, env_base, blend = params["x"], params["env_base"], params["blend"]
    comp, freq, amp = params["comp"], params["freq"], params["amp"]
    osc_amp, osc_mult, osc_off = params["osc_amp"], params["osc_mult"], params["osc_off"]
    loop_seconds = float(params.get("loop_seconds", LOOP_SECONDS))
    omega = 2.0 * math.pi * t / loop_seconds
    swing = float(params.get("swing", MOTION_SWING))

    def wave(idx: int) -> np.ndarray:
        y = np.zeros_like(x)
        for k in range(comp.shape[1]):
            phase = comp[idx, k] + swing * osc_amp[k] * math.sin(omega * osc_mult[idx, k] + osc_off[idx, k])
            y += amp[k] * np.sin(freq[k] * x * math.pi * 1.6 + phase)
        return y / 2.2

    env = env_base * (0.75 + 0.25 * np.sin(x * 5 + swing * 0.6 * math.sin(omega)))
    w1, w2, w3 = wave(0), wave(1), wave(2)
    rows = ((1 - blend) ** 2 * w1 + 2 * blend * (1 - blend) * (1.6 * w3) + blend ** 2 * (-w2)) * env
    limit = max(1.0, h * 0.5 - 4.0)
    rows = rows * limit * (0.85 + 0.45 * level)
    peak = float(np.abs(rows).max())
    if peak > 1e-6:
        rows = rows / (1.0 + (peak / limit) ** 8) ** (1.0 / 8.0)
    return h * 0.5 - rows


def frame_time(index: int, params: dict) -> float:
    """The loop time of frame ``index`` of a loop of ``params["frames"]`` frames."""
    count = max(1, int(params["frames"]))
    return float(params.get("loop_seconds", LOOP_SECONDS)) * (index % count) / count


def resting_index(params: dict, level: float) -> int:
    """The calmest frame of the loop: the one whose lines run flattest across the logo's span
    (the least slope, so nothing cuts across the words at an angle), judged with the arithmetic
    that makes the frames. Chosen once per loop, in the worker or on the GUI thread alike (a
    loop's worth of rows is a few milliseconds)."""
    count = max(1, int(params["frames"]))
    samples = int(params["samples"])
    lo, hi = int(samples * RESTING_SPAN[0]), max(int(samples * RESTING_SPAN[0]) + 2, int(samples * RESTING_SPAN[1]))
    best, best_score = 0, None
    for i in range(count):
        rows = wave_rows_at(frame_time(i, params), params, level)
        centre = rows[:, lo:hi]
        score = float(np.abs(np.diff(centre, axis=1)).mean())
        if best_score is None or score < best_score - 1e-9:
            best, best_score = i, score
    return best


def wave_brush(width: int, stops=WAVE_GRADIENT, alpha: float = 0.95) -> QBrush:
    """The horizontal gradient as a brush, fading at both edges."""
    grad = QLinearGradient(0, 0, width, 0)
    for pos, hexcolor in stops:
        color = QColor(hexcolor)
        edge = min(1.0, pos / 0.12, (1.0 - pos) / 0.12) if 0 < pos < 1 else 0.0
        color.setAlphaF(alpha * max(edge, 0.0) if pos not in (0.0, 1.0) else 0.0)
        grad.setColorAt(pos, color)
    return QBrush(grad)


def zone_mask(width: int, height: int, dpr: float, zone: tuple | None, keep: float,
              plateau: float = 0.0) -> QImage | None:
    """The readability zone as an alpha mask: opaque everywhere, ``keep`` of the opacity at the
    centre of the ellipse ``zone`` (x, y, rx, ry in logical pixels), flat out to ``plateau`` of the
    radius, then a smoothstep feather back to full opacity at the rim. None when there is no zone or
    nothing is attenuated. ``plateau`` 0.0 is the plain falloff (the feather starts at the
    centre) and the banner passes the theme's ``banner_zone_plateau``."""
    if zone is None or keep >= 0.999:
        return None
    cx, cy, rx, ry = zone
    if rx <= 1 or ry <= 1:
        return None
    w, h = max(1, int(width * dpr)), max(1, int(height * dpr))
    xs = (np.arange(w) + 0.5) / dpr
    ys = (np.arange(h) + 0.5) / dpr
    d = np.sqrt(((xs[None, :] - cx) / rx) ** 2 + ((ys[:, None] - cy) / ry) ** 2)
    # a flat core, then a smoothstep from the plateau (keep) to the rim (1.0): no edge, no box
    plateau = min(max(float(plateau), 0.0), 0.99)
    u = np.clip((d - plateau) / (1.0 - plateau), 0.0, 1.0)
    s = u * u * (3.0 - 2.0 * u)
    alpha = keep + (1.0 - keep) * s
    data = np.zeros((h, w, 4), np.uint8)
    a = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
    data[:, :, 3] = a
    # premultiplied: the colour channels carry the alpha too (white at that alpha)
    data[:, :, 0] = a
    data[:, :, 1] = a
    data[:, :, 2] = a
    image = QImage(data.data, w, h, w * 4, QImage.Format_ARGB32_Premultiplied).copy()
    image.setDevicePixelRatio(dpr)
    return image


STRIP_DEVICE_PX = 128     # the width of one strip of a wide stroke, in device pixels


def stroke_strips(width: int, dpr: float, pen_width: float, xs: np.ndarray, lines: int) -> list:
    """How a frame's lines are stroked in narrow upright strips, or [] to stroke them in one go.

    A line wider than one device pixel (the largest text, or any text on a screen scaled past 100%)
    goes through Qt's full stroker: tens of milliseconds for a frame, in one call that holds
    Python's lock, so the GUI thread would stand still for that long again and again while the
    loop renders.
    Clipped to strips of ``STRIP_DEVICE_PX`` with two samples of the lines either side, each call is
    one to three milliseconds, the whole frame two to three times faster, and the pixels the same
    to the last bit. A thin line takes Qt's fast path, which strips
    would change at their edges: it stays one stroke.
    Each entry is (the strip's clip rectangle, first sample, end sample, its path builder)."""
    if pen_width * dpr <= 1.0 + 1e-6:
        return []
    xs = np.asarray(xs, dtype=float)
    n = len(xs)
    device_width = max(1, int(width * dpr))
    plan = []
    for d0 in range(0, device_width, STRIP_DEVICE_PX):
        d1 = min(device_width, d0 + STRIP_DEVICE_PX)
        x0, x1 = d0 / dpr, d1 / dpr
        i0 = max(0, int(np.searchsorted(xs, x0, side="right")) - 2)
        i1 = min(n, int(np.searchsorted(xs, x1, side="left")) + 2)
        if i1 - i0 < 2:
            return []           # fewer samples than strips: one stroke
        builder = _PathBuilder(lines, i1 - i0)
        builder.set_xs(xs[i0:i1])
        plan.append((QRectF(x0, -1e4, x1 - x0, 2e4), i0, i1, builder))
    return plan


def strip_paths(plan: list, rows: np.ndarray) -> list:
    """The paths of one frame for a ``stroke_strips`` plan: (clip rectangle, path) per strip."""
    return [(clip, builder.build(rows[:, i0:i1])) for clip, i0, i1, builder in plan]


def render_wave_layer(width: int, height: int, dpr: float, pen_width: float, path: QPainterPath | None,
                      brush: QBrush, mask: QImage | None = None, strips: list | None = None) -> QImage:
    """The lines of one frame on a transparent layer: stroked with a solid pen into a mask, then the
    mask filled with the gradient in one composite, then attenuated behind the logo by ``mask``
    (DestinationIn: the layer keeps the mask's alpha). A QImage, so it can be made on any thread.
    ``strips`` (from ``strip_paths``) strokes the same lines strip by strip instead of ``path``."""
    image = QImage(QSize(max(1, int(width * dpr)), max(1, int(height * dpr))), QImage.Format_ARGB32_Premultiplied)
    image.setDevicePixelRatio(dpr)
    image.fill(Qt.transparent)
    p = QPainter(image)
    p.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor(255, 255, 255))
    pen.setWidthF(pen_width)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    if strips:
        for clip, piece in strips:
            p.setClipRect(clip)
            p.drawPath(piece)
        p.setClipping(False)
    else:
        p.drawPath(path)
    p.setCompositionMode(QPainter.CompositionMode_SourceIn)
    p.fillRect(0, 0, width, height, brush)
    if mask is not None:
        p.setCompositionMode(QPainter.CompositionMode_DestinationIn)
        p.drawImage(QPointF(0.0, 0.0), mask)
    p.end()
    return image


def render_loop(width: int, height: int, dpr: float, pen_width: float, params: dict, level: float,
                should_stop=None, stops=WAVE_GRADIENT, alpha: float = 0.95, zone: tuple | None = None,
                keep: float = 1.0, plateau: float = 0.0, hold=None) -> list[QImage]:
    """Every frame of one period of the motion, for a worker thread: numpy for the rows, one
    QPainterPath per frame packed from the arrays, one layer per frame. ``should_stop`` is asked
    between frames (the banner changed size again): an empty list comes back then. The zone mask
    is made once and applied to every frame, so the readability zone is identical in all of them.
    ``hold`` is asked between frames too: while it says the user is busy with the window, the
    render waits (the frames come out the same, only later)."""
    count = max(1, int(params["frames"]))
    builder = _PathBuilder(int(params["lines"]), int(params["samples"]))
    xs = np.linspace(0.0, float(width), int(params["samples"]))
    builder.set_xs(xs)
    plan = stroke_strips(width, dpr, pen_width, xs, int(params["lines"]))
    brush = wave_brush(width, stops, alpha)
    mask = zone_mask(width, height, dpr, zone, keep, plateau)
    frames = []
    for i in range(count):
        if should_stop is not None and should_stop():
            return []
        while hold is not None and hold():
            if should_stop is not None and should_stop():
                return []
            time.sleep(YIELD_STEP_S)
        rows = wave_rows_at(frame_time(i, params), params, level)
        if plan:
            frames.append(render_wave_layer(width, height, dpr, pen_width, None, brush, mask, strips=strip_paths(plan, rows)))
        else:
            frames.append(render_wave_layer(width, height, dpr, pen_width, builder.build(rows), brush, mask))
    return frames


# The logo's layout as drawn in uvr6_logo.png (675 x 223), measured: the network glyph
# in x 0 to 170 and y 0 to 160, the U V R cap height from row 10 to 150 starting at x 180, the gradient 6
# from row 6 to 154, 20 px after the R, the subtitle from row 188 to 222 across the whole width.
LOGO_DESIGN_HEIGHT = 223
LOGO_GLYPH_BOX = (0, 0, 170, 160)
LOGO_LETTERS = (180, 10, 141)          # left, top, height of U V R
LOGO_SIX = (20, 6, 149)                # gap after the R, top, height of the 6
LOGO_SUBTITLE = (1, 188, 35)           # left, top, cap height of ULTIMATE VOCAL REMOVER
LOGO_SIX_STOPS = ((5, 102, 91), (14, 56, 95))     # the 6's gradient, top left to bottom right
LOGO_SUBTITLE_INK = (19, 132, 159)


def _fitted_path(path: QPainterPath, left: float, top: float, height: float) -> QPainterPath:
    """``path`` scaled to ``height`` with its ink box's top left at (left, top)."""
    box = path.boundingRect()
    if box.height() <= 0:
        return path
    k = height / box.height()
    tr = QTransform()
    tr.translate(left, top)
    tr.scale(k, k)
    tr.translate(-box.left(), -box.top())
    fitted = tr.map(path)
    fitted.setFillRule(Qt.WindingFill)
    return fitted


def lettered_logo(base: QPixmap, family: str) -> QPixmap:
    """The logo with its lettering set in ``family`` (the Font choice): the
    network glyph kept as drawn, U V R and the 6 at the drawn heights in the font's Medium weight, the 6
    with its own gradient, the subtitle in Regular spread across the logo's width like the drawn one.
    White wordmark, coloured 6 and subtitle, so ``themed_logo`` inks it in the theme's colours exactly
    as it inks the drawn logo. The logo as drawn when anything is missing."""
    if base.isNull() or not family:
        return base
    try:
        k = base.height() / LOGO_DESIGN_HEIGHT
        family = theme.font_family(family)

        def text_path(text: str, weight) -> tuple[QPainterPath, QFont]:
            font = QFont(family)
            font.setPixelSize(400)
            font.setWeight(weight)
            path = QPainterPath()
            # filled by winding as Qt fills text: a variable font's strokes are overlapping outlines,
            # and the even-odd rule a QPainterPath starts with cuts a hole wherever two overlap
            # (dots at the V's point and where the R's leg meets its bowl)
            path.setFillRule(Qt.WindingFill)
            path.addText(0, 0, font, text)
            return path, font

        left, top, height = LOGO_LETTERS
        letters = _fitted_path(text_path("UVR", QFont.Medium)[0], left * k, top * k, height * k)
        gap, six_top, six_height = LOGO_SIX
        six = _fitted_path(text_path("6", QFont.Medium)[0], letters.boundingRect().right() + gap * k,
                           six_top * k, six_height * k)
        width = int(math.ceil(six.boundingRect().right())) + 3
        words = "ULTIMATE VOCAL REMOVER"
        natural, font = text_path(words, QFont.Normal)
        metrics = QFontMetricsF(font)
        sub_left, sub_top, sub_height = LOGO_SUBTITLE
        scale = sub_height * k / max(1.0, natural.boundingRect().height())
        target = (width - 2 * sub_left - 1) / scale
        extra = (target - natural.boundingRect().width()) / (len(words) - 1)
        subtitle = natural
        for _ in range(4):      # the spacing that spreads the ink exactly across the logo's width
            subtitle = QPainterPath()
            subtitle.setFillRule(Qt.WindingFill)
            x = 0.0
            for ch in words:
                subtitle.addText(x, 0, font, ch)
                x += metrics.horizontalAdvance(ch) + extra
            extra += (target - subtitle.boundingRect().width()) / (len(words) - 1)
        subtitle = _fitted_path(subtitle, sub_left * k, sub_top * k, sub_height * k)
        image = QImage(width, base.height(), QImage.Format_ARGB32_Premultiplied)
        image.fill(Qt.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.Antialiasing, True)
        gx, gy, gw, gh = (round(v * k) for v in LOGO_GLYPH_BOX)
        painter.drawPixmap(gx, gy, base, gx, gy, gw, gh)
        painter.fillPath(letters, QColor("#ffffff"))
        box = six.boundingRect()
        gradient = QLinearGradient(box.topLeft(), box.bottomRight())
        gradient.setColorAt(0.0, QColor(*LOGO_SIX_STOPS[0]))
        gradient.setColorAt(1.0, QColor(*LOGO_SIX_STOPS[1]))
        painter.fillPath(six, QBrush(gradient))
        painter.fillPath(subtitle, QColor(*LOGO_SUBTITLE_INK))
        painter.end()
        return QPixmap.fromImage(image)
    except Exception:  # noqa: BLE001  (a font that fails to draw keeps the drawn logo)
        log.debug("the lettered logo could not be made", exc_info=True)
        return base


def _color_at(f: float, stops=WAVE_GRADIENT) -> QColor:
    """Interpolate the wave gradient at position f (0..1)."""
    f = min(max(f, 0.0), 1.0)
    colors = [(p, QColor(h)) for p, h in stops]
    for (p0, c0), (p1, c1) in zip(colors, colors[1:]):
        if f <= p1:
            u = (f - p0) / (p1 - p0) if p1 > p0 else 0.0
            return QColor(int(c0.red() + (c1.red() - c0.red()) * u), int(c0.green() + (c1.green() - c0.green()) * u),
                          int(c0.blue() + (c1.blue() - c0.blue()) * u))
    return QColor(colors[-1][1])


YIELD_QUIET_S = 0.5      # the loop render waits this long after the user's last click, key or wheel turn
YIELD_STEP_S = 0.02      # and looks again this often


class UserActivity(QObject):
    """Whether the user is busy with the window right now: a menu or a list open, or a click, a key
    or the wheel within the last ``YIELD_QUIET_S``. The banner's loop render waits between frames
    while it says so: a frame's painter holds Python's lock while it strokes, which would delay a
    menu opened during the render. ``stroke_strips`` keeps each hold short, and this keeps the
    render out of the way of a click altogether. The application wide event filter is installed only while a
    render runs (``watch`` and ``unwatch``, counted), so it costs nothing the rest of the time."""

    INPUT_EVENTS = frozenset((QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick, QEvent.Type.KeyPress,
                              QEvent.Type.Wheel, QEvent.Type.TouchBegin))

    def __init__(self) -> None:
        super().__init__()
        self.last_input = 0.0
        self.popup_open = False
        self._watching = 0

    def watching(self) -> bool:
        return self._watching > 0

    def watch(self) -> None:
        """A render starts (on the GUI thread)."""
        app = QApplication.instance()
        if app is None:
            return
        if self._watching == 0:
            self.popup_open = QApplication.activePopupWidget() is not None
            app.installEventFilter(self)
        self._watching += 1

    def unwatch(self) -> None:
        """A render ended, finished or dropped (on the GUI thread)."""
        if self._watching <= 0:
            return
        self._watching -= 1
        if self._watching == 0:
            app = QApplication.instance()
            if app is not None:
                app.removeEventFilter(self)
            self.popup_open = False

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        kind = event.type()
        if kind in self.INPUT_EVENTS:
            self.last_input = time.perf_counter()
        elif kind in (QEvent.Type.Show, QEvent.Type.Hide) and obj.isWidgetType() and obj.isWindow()                 and obj.windowType() == Qt.WindowType.Popup:
            if kind == QEvent.Type.Show:
                self.popup_open = True
            else:
                # a submenu closing leaves its parent menu open
                still = QApplication.activePopupWidget()
                self.popup_open = still is not None and still is not obj
            self.last_input = time.perf_counter()
        return False

    def busy(self) -> bool:
        """Asked from the render's worker thread (two plain attributes, read only)."""
        return self.popup_open or time.perf_counter() - self.last_input < YIELD_QUIET_S


_activity: UserActivity | None = None


def user_activity() -> UserActivity:
    """The one UserActivity of the application (made on the GUI thread, by the first render)."""
    global _activity
    if _activity is None or not shiboken6.isValid(_activity):
        _activity = UserActivity()
    return _activity


class RateController:
    """The adaptive frame rate, as arithmetic on a clock the caller supplies.

    ``tick(now, late, paint_ms)`` records one display tick: how late it ran and how long the last
    paint took. The controller judges the current tier every ``JUDGE_SECONDS``: too many late
    ticks step it down at once, very late ticks everywhere stop the motion for ``STATIC_HOLD_SECONDS``,
    and a quiet ``PROMOTE_AFTER_SECONDS`` steps it back up, one tier at a time. ``ceiling`` caps
    the tier from outside (a job running, the frame budget, the event loop lagging)."""

    def __init__(self, tiers=FPS_TIERS, start: int = 0, paint_fraction: float = PAINT_FRACTION,
                 may_stop: bool = True):
        self.tiers = tuple(tiers)
        self.paint_fraction = float(paint_fraction)
        # the lines never stop outright: very late ticks step
        # them down a tier instead, as late ones do
        self.may_stop = bool(may_stop)
        self.index = min(max(0, start), len(self.tiers) - 1)
        self.ceiling_index = 0
        self.static_until = 0.0
        self.quiet_since: float | None = None
        self.spell_start: float | None = None
        self.spell_ticks = 0
        self.spell_late = 0
        self.spell_very_late = 0
        self.spell_paint = 0.0
        self.demotions = 0
        self.promotions = 0
        self.stops = 0

    # --- the rate -------------------------------------------------------------------------------
    @property
    def fps(self) -> int:
        """The display rate in effect: 0 while the motion stands still."""
        if self.is_static:
            return 0
        return self.tiers[max(self.index, self.ceiling_index)]

    @property
    def is_static(self) -> bool:
        return self.static_until > 0.0

    def set_ceiling(self, fps: int | None) -> None:
        """No faster than ``fps`` (None: no cap): the slowest tier at or under it."""
        if fps is None:
            self.ceiling_index = 0
            return
        index = 0
        for i, tier in enumerate(self.tiers):
            if tier <= fps:
                index = i
                break
        else:
            index = len(self.tiers) - 1
        self.ceiling_index = index

    def reset_spell(self, now: float) -> None:
        self.spell_start = now
        self.spell_ticks = self.spell_late = self.spell_very_late = 0
        self.spell_paint = 0.0

    # --- the measurements --------------------------------------------------------------------------
    def tick(self, now: float, late: float, paint_ms: float) -> bool:
        """One display tick at ``now`` (seconds), ``late`` seconds behind its time, after a paint of
        ``paint_ms``. Returns True when the rate changed."""
        if self.is_static:
            return self.resume_if_due(now)
        interval = 1.0 / float(self.fps)
        if self.spell_start is None:
            self.reset_spell(now)
        self.spell_ticks += 1
        very_late = late > 2.0 * interval or paint_ms > interval * 1000.0
        if very_late:
            self.spell_very_late += 1
        if late > LATE_FRACTION * interval or paint_ms > self.paint_fraction * interval * 1000.0:
            self.spell_late += 1
            self.quiet_since = None
        elif self.quiet_since is None:
            self.quiet_since = now
        self.spell_paint = 0.8 * self.spell_paint + 0.2 * paint_ms if self.spell_ticks > 1 else paint_ms
        if now - self.spell_start >= JUDGE_SECONDS and self.spell_ticks >= 3:
            return self._judge(now)
        return False

    def _judge(self, now: float) -> bool:
        ticks = max(1, self.spell_ticks)
        late_share = self.spell_late / ticks
        very_late_share = self.spell_very_late / ticks
        self.reset_spell(now)
        if very_late_share >= SEVERE_LATE_SHARE and self.may_stop:
            self.static_until = now + STATIC_HOLD_SECONDS
            self.stops += 1
            self.quiet_since = None
            return True
        if late_share >= DEMOTE_LATE_SHARE:
            if self.index < len(self.tiers) - 1:
                self.index += 1
                self.demotions += 1
                self.quiet_since = None
                return True
            return False
        if self.quiet_since is not None and now - self.quiet_since >= PROMOTE_AFTER_SECONDS and self.index > 0:
            self.index -= 1
            self.promotions += 1
            self.quiet_since = now
            return True
        return False

    def resume_if_due(self, now: float) -> bool:
        """After a severe stop: the motion comes back at the lowest tier once the hold is over."""
        if self.is_static and now >= self.static_until:
            self.static_until = 0.0
            self.index = len(self.tiers) - 1
            self.quiet_since = now
            self.reset_spell(now)
            return True
        return False

    def describe(self) -> str:
        return f"{self.fps} fps (tier {self.index}, ceiling {self.ceiling_index}, {'static' if self.is_static else 'moving'})"


_user32 = None


def foreground_elsewhere() -> bool:
    """True when Windows has another program's window in front. Qt's application state misses one case: a
    window that opened without ever being activated (an installer starting UVR6 at its end while its own window
    keeps the focus) is never told it lost a focus it never had, so Qt goes on calling the application active
    and the lines go on moving behind other programs. False elsewhere than Windows, and when Windows gives no
    answer (between two windows): then Qt's state stands. Never raises."""
    global _user32
    import sys

    if sys.platform != "win32":
        return False
    try:
        import ctypes
        import os
        from ctypes import wintypes

        if _user32 is None:
            dll = ctypes.WinDLL("user32")         # its own copy: the types set here change no other caller
            dll.GetForegroundWindow.argtypes = []
            dll.GetForegroundWindow.restype = wintypes.HWND
            dll.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
            dll.GetWindowThreadProcessId.restype = wintypes.DWORD
            _user32 = dll
        hwnd = _user32.GetForegroundWindow()
        if not hwnd:
            return False
        pid = wintypes.DWORD(0)
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return pid.value != 0 and pid.value != os.getpid()
    except Exception:  # noqa: BLE001
        return False


_coregraphics = None


def screen_asleep() -> bool:
    """True when macOS says the main display sleeps (its sleep timer, a locked screen gone dark). Qt goes on
    drawing a window that is in front of a sleeping display, and with nothing to hold it to the screen's rate:
    the lines' layer drew about 8,000 frames a second for nobody and kept half a processor core busy (measured
    in the built app, 14 December 2026). False elsewhere than macOS, and when macOS gives no answer: then Qt's
    state stands. Never raises."""
    global _coregraphics
    import sys

    if sys.platform != "darwin":
        return False
    try:
        import ctypes
        import ctypes.util

        if _coregraphics is None:
            dll = ctypes.CDLL(ctypes.util.find_library("CoreGraphics")
                              or "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
            dll.CGMainDisplayID.argtypes = []
            dll.CGMainDisplayID.restype = ctypes.c_uint32
            dll.CGDisplayIsAsleep.argtypes = [ctypes.c_uint32]
            dll.CGDisplayIsAsleep.restype = ctypes.c_int
            _coregraphics = dll
        return bool(_coregraphics.CGDisplayIsAsleep(_coregraphics.CGMainDisplayID()))
    except Exception:  # noqa: BLE001
        return False


class BannerWidget(QWidget):
    theme_switch_requested = Signal()   # the sun / moon switch was clicked
    _toggle_locked = False              # a class default: _retranslate runs from __init__ before the attribute is set

    BASE_HEIGHT = 124
    MIN_HEIGHT = 80           # the least the window asks the banner to be on a short screen
    TINY_HEIGHT = 56          # the floor on a tiny screen (a small display scaled to 150%): the wordmark still reads
    LOGO_HEIGHT = 0.56        # logo height as a fraction of the banner height (a little more when compact)
    IDLE_LEVEL = 0.35
    LINES = 34
    SAMPLES = 96
    # state the event handlers may read before __init__ has set it (Qt sends events during construction)
    _at_rest = True
    _fade = None
    _loop_failed = ""
    _monitor = None
    _timer = None
    _animated = False
    _ramp = 0.0
    _keys = None
    _key_buf = None
    _zone_rx = ZONE_RX
    _zone_ry = ZONE_RY
    _zone_plateau = ZONE_PLATEAU

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._gpu = None            # the lines drawn by the graphics card (banner_gpu.GpuLayer), once attached
        self._gpu_failed = ""
        self._animated = True
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.CoarseTimer)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMouseTracking(True)
        # the theme switch is reachable with Tab (Space or Return flips it, the ring shows the focus);
        # a click on the banner never takes the focus from a control
        self.setFocusPolicy(Qt.TabFocus)
        i18n.bind(self, self._retranslate)
        # the banner fills every pixel it owns: nothing behind it needs repainting
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)
        self.setAutoFillBackground(False)
        path = theme.RESOURCES / "img" / LOGO_FILE
        self._logo_orig = QPixmap(str(path)) if path.is_file() else QPixmap()
        self._logo_drawn = self._logo_orig      # the logo as drawn, before any Font choice letters it
        self._logo_font = ""
        self._logo_src = self._logo_orig
        self._recolored: dict[str, QPixmap] = {}            # stays empty: themed_logo keeps the logos in _logo_variants
        self._logo_variants: dict[tuple, QPixmap] = {}      # per (logo ink, subtitle ink): the logo a theme shows
        self._scaled_logos: dict[tuple, QPixmap] = {}
        self._logo_cache: tuple = (None, None)
        self._static_cache: tuple = (None, None)
        self._logo_layer_cache: tuple = (None, None)
        self._gradient_brush: tuple = (None, None)
        self._fade_brush: tuple = (None, None)
        self._fade_share = 0.0
        self._page = QColor(theme.current().bg)
        self._mark_hue = -1.0
        self._path_builder: tuple = (None, None)
        self._toggle_hover = False
        self._toggle_locked = False      # grayed out while a run goes on (set_theme_locked)
        self._height_limit: int | None = None
        self._t = 0.0
        self._clock = 0.0           # the time of the "lines" style, in seconds of motion
        self._ramp = 0.0            # the lines' speed before the easing: 0 standing still, 1 full speed (_tick_lines)
        self._busy_mix = 0.0        # 0 the lines' own pace and rate, 1 a job's (LINE_BUSY_PACE, LINE_BUSY_MAX_FPS)
        self._keys = None           # the two stroked pictures of the lines the frames crossfade (_advance_keys)
        self._key_buf = None
        self._level = self.IDLE_LEVEL
        self._target_level = self.IDLE_LEVEL
        self._rate = RateController()
        self._busy = False
        self._loop_lag_ms = 0.0
        self._last_tick = 0.0
        self._paint_ms = 0.0
        self._paint_worst = 0.0
        self._late_ms = 0.0
        self._frames = 0
        self._throttled = 0
        rng = np.random.default_rng(7)
        # random but fixed spectral components for the three waveforms
        self._comp = rng.uniform(0, 2 * math.pi, size=(3, 5))
        self._freq = np.array([1.0, 1.7, 2.6, 3.9, 5.3])
        self._amp = np.array([1.0, 0.75, 0.55, 0.35, 0.2])
        # the motion: every component breathes with a sine of the loop period (one or two swings a
        # loop), so the loop closes on itself; the slow components swing less, the fast ones more
        self._osc_amp = np.array([0.08, 0.14, 0.22, 0.33, 0.44])
        self._osc_mult = rng.integers(1, 3, size=(3, 5)).astype(float)
        self._osc_off = rng.uniform(0, 2 * math.pi, size=(3, 5))
        self._dots = rng.random((60, 3))
        # the cached loop of wave frames, rendered off the GUI thread
        self._loop: list[QImage] = []
        self._loop_key: tuple | None = None
        self._loop_job: FunctionWorker | None = None
        self._loop_generation = 0
        self._loop_renders = 0
        self._loop_render_ms = 0.0
        self._still: QImage | None = None    # the wave layer shown while the loop is being rendered
        self._resume_from_rest = False       # the next loop starts on its resting frame (a theme change put that frame up)
        self._last_frame_key = None          # (frame index, rise) of the last frame painted from a tick
        self._tail_cache = (None, None)      # tail_gradient, keyed by what it depends on
        self._loop_failed = ""
        self._loop_failures = 0              # failed renders for the current size key
        self._direct_renders = 0
        # the resting frame: the calmest frame of the loop, shown whenever the animation stops
        self._resting: tuple = (None, None, None)    # (loop key, frame index, image)
        self._at_rest = True                 # the resting frame is what the banner shows
        self._fade: dict | None = None       # a crossfade to the resting frame in progress
        self._fade_timer = QTimer(self)
        self._fade_timer.setTimerType(Qt.CoarseTimer)
        self._fade_timer.timeout.connect(self._fade_tick)
        self._regen_timer = QTimer(self)
        self._regen_timer.setSingleShot(True)
        self._regen_timer.setInterval(REGENERATE_DELAY_MS)
        self._regen_timer.timeout.connect(self._start_loop_render)
        # the event loop monitor: a coarse timer whose lateness is the GUI thread's own
        self._monitor = QTimer(self)
        self._monitor.setTimerType(Qt.CoarseTimer)
        self._monitor.setInterval(MONITOR_INTERVAL_MS)
        self._monitor.timeout.connect(self._monitor_tick)
        self._monitor_last = 0.0
        self._timer.timeout.connect(self._tick)
        self._apply_theme()
        theme.notifier.changed.connect(self.rescale)
        app = QGuiApplication.instance()
        if app is not None:
            # a method, not a lambda: Qt drops the connection when the banner is destroyed
            app.applicationStateChanged.connect(self._on_application_state)
        # on Windows, Windows' own word on which program is in front, once a second while the banner is shown
        # (see foreground_elsewhere): a window that opened without the focus would animate behind other programs
        self._front: QTimer | None = None
        self._front_last = False
        if app is not None and app.platformName() == "windows":
            self._front = QTimer(self)
            self._front.setTimerType(Qt.VeryCoarseTimer)
            self._front.setInterval(FRONT_CHECK_MS)
            self._front.timeout.connect(self._front_tick)
        # on macOS, macOS' own word on whether the display sleeps, once a second while the banner is shown (see
        # screen_asleep): in front of a dark screen Qt still calls the application active
        self._dark: QTimer | None = None
        self._dark_last = False
        if app is not None and app.platformName() == "cocoa":
            self._dark = QTimer(self)
            self._dark.setTimerType(Qt.VeryCoarseTimer)
            self._dark.setInterval(FRONT_CHECK_MS)
            self._dark.timeout.connect(self._dark_tick)
        self.rescale()

    # --- public API -------------------------------------------------------------------------
    def _colour_key(self) -> tuple:
        """What the wave layer's colours depend on: a change means every cached frame is wrong."""
        return (self._wave_stops, round(self._wave_alpha, 3), round(self._zone_keep, 3), round(self._zone_plateau, 3),
                round(self._zone_rx, 3), round(self._zone_ry, 3))

    def _follow_font(self) -> None:
        """The lettering in the picked font, or as drawn when the theme's own font is in use."""
        wanted = theme.picked_font()
        if wanted == self._logo_font:
            return
        self._logo_font = wanted
        self._logo_orig = lettered_logo(self._logo_drawn, wanted) if wanted else self._logo_drawn
        self._logo_src = self._logo_orig
        self._logo_variants.clear()
        self._scaled_logos.clear()

    def rescale(self) -> None:
        before = self._colour_key() if hasattr(self, "_wave_stops") else None
        self._follow_font()
        self._apply_theme()
        self._apply_height()
        self._logo_cache = (None, None)
        self._static_cache = (None, None)
        self._logo_layer_cache = (None, None)
        self._tail_cache = (None, None)
        self._loop_failed = ""      # a theme or scale change is a new chance for a loop that could not be made
        self._loop_failures = 0
        if before is not None and before != self._colour_key() and (self._loop or self._still is not None):
            # the frames on screen carry the old theme's colours.
            # They go at once: the new theme's resting frame is rendered on the
            # spot (one frame, on the GUI thread) and stands until the new loop lands, which then
            # starts on that very frame.
            if self._loop_job is not None and still_running(self._loop_job):
                self._loop_job.detach()
                self._loop_job = None
            self._loop = []
            self._loop_key = None
            self._still = None
            self._resume_from_rest = True
            self._regen_timer.stop()
            self._start_loop_render()       # a theme change does not wait for the resize delay
        else:
            self._schedule_loop_render()
        self._update_timer()
        self.update()

    def set_height_limit(self, pixels: int | None) -> None:
        """The most height the banner may take (the window's screen budget); None: its own height.
        Never under TINY_HEIGHT at the current scale: the logo must stay readable."""
        limit = None if pixels is None else int(pixels)
        if limit != self._height_limit:
            self._height_limit = limit
            self._apply_height()
            self.updateGeometry()
            self.update()

    def height_limit(self) -> int | None:
        return self._height_limit

    def preferred_height(self) -> int:
        """The banner's height for its limit: BASE_HEIGHT, or the limit, never under TINY_HEIGHT (scaled)."""
        full = theme.pixel(self.BASE_HEIGHT)
        if self._height_limit is None:
            return full
        return max(theme.pixel(self.TINY_HEIGHT), min(full, self._height_limit))

    def _apply_height(self) -> None:
        wanted = self.preferred_height()
        if self.height() != wanted or self.minimumHeight() != wanted:
            self.setFixedHeight(wanted)

    def is_compact(self) -> bool:
        return self.height() < theme.pixel(self.BASE_HEIGHT)

    def logo_fraction(self) -> float:
        """The logo's share of the height: a little more on a compact banner, so it stays legible."""
        full = float(theme.pixel(self.BASE_HEIGHT))
        shortfall = max(0.0, min(1.0, (full - self.height()) / max(1.0, full - theme.pixel(self.TINY_HEIGHT))))
        return self.LOGO_HEIGHT + 0.16 * shortfall

    # --- the cached loop ----------------------------------------------------------------------------
    def wave_width(self) -> int:
        """The width of the wave layer: the banner's, up to MAX_WAVE_WIDTH."""
        return max(1, min(self.width(), theme.pixel(MAX_WAVE_WIDTH)))

    def wave_left(self) -> int:
        return (self.width() - self.wave_width()) // 2

    def render_scale(self) -> float:
        """The internal resolution of the frames in pixels per logical pixel: the device pixel ratio
        up to MAX_RENDER_SCALE, lowered when the budget asks (``plan_loop``)."""
        return self.plan_loop()[1]

    def plan_loop(self) -> tuple[int, float]:
        """(frame count, render scale) for the current size, within the frame budget: the top tier's
        frames at the finest resolution that fits, else a lower tier's count. The display tier plays
        no part: one loop serves every tier, a lower tier shows the time nearest
        frame of the same loop, so a tier change never renders anything."""
        w, h = self.wave_width(), self.height()
        dpr = round(self.devicePixelRatioF(), 3)
        finest = min(dpr, MAX_RENDER_SCALE)
        for index in range(len(FPS_TIERS)):
            frames = max(MIN_LOOP_FRAMES, int(round(LOOP_SECONDS * FPS_TIERS[index])))
            for scale in RENDER_SCALES:
                scale = min(scale, finest) if finest >= 1.0 else finest
                bytes_per_frame = max(1, int(w * scale) * int(h * scale) * 4)
                if frames * bytes_per_frame <= FRAME_BUDGET_BYTES:
                    return frames, scale
                if scale <= finest and finest < 1.0:
                    break
        return MIN_LOOP_FRAMES, min(1.0, finest)

    def _loop_key_now(self) -> tuple:
        frames, scale = self.plan_loop()
        zone = self.zone()
        return (self.wave_width(), self.height(), scale, round(self._pen_width(), 3), frames,
                self._wave_stops, round(self._wave_alpha, 3), round(self._zone_keep, 3),
                tuple(round(v, 1) for v in zone) if zone else None, round(self._zone_plateau, 3))

    def loop_frame_count(self) -> int:
        """How many frames the loop holds for the current size and tier: the budget decides."""
        return self.plan_loop()[0]

    def loop_seconds(self) -> float:
        """How long one pass of the loop takes."""
        return LOOP_SECONDS

    def loop_ready(self) -> bool:
        """True when the cached frames match the banner as it is now."""
        return bool(self._loop) and self._loop_key == self._loop_key_now()

    def loop_frames(self) -> list[QImage]:
        return list(self._loop)

    def loop_bytes(self) -> int:
        """The memory the cached frames take."""
        return sum(int(f.sizeInBytes()) for f in self._loop)

    def loop_renders(self) -> int:
        """How many loops were rendered so far."""
        return self._loop_renders

    def loop_render_ms(self) -> float:
        """How long the last loop took to render, off the GUI thread."""
        return self._loop_render_ms

    def direct_renders(self) -> int:
        """How many frames were rendered on the GUI thread (the first paint, or a failed loop)."""
        return self._direct_renders

    def is_rendering_loop(self) -> bool:
        return self._loop_job is not None and still_running(self._loop_job)

    def _wants_loop(self) -> bool:
        # a still banner (Reduce motion, the animation off) shows its resting frame alone: the loop
        # is rendered when the animation is turned on (set_animated schedules it), not before
        # nor is it rendered for a theme that draws lines, which is every shipped theme:
        # the lines are drawn from arithmetic on each tick and never read the loop, and rendering
        # it would keep a worker thread and the interpreter busy for nothing
        return (self.isVisible() and self.width() > 0 and self.height() > 0 and self._animated and not self.loop_ready()
                and not self._loop_failed and self._loop_failures < MAX_LOOP_FAILURES and self.wave_style() != "lines")

    def _schedule_loop_render(self) -> None:
        """Render the loop again soon (a resize in progress waits for its last step)."""
        if self._wants_loop():
            self._regen_timer.start()

    def _start_loop_render(self) -> None:
        if not self._wants_loop():
            return
        key = self._loop_key_now()
        if self._loop_job is not None and still_running(self._loop_job):
            if self._loop_job.loop_key == key:
                return      # the job in flight renders this very size
            self._loop_job.detach()      # a stale size: it stops at its next frame
            self._loop_job = None
        if self._loop:
            # the frame on screen stands in until the new loop lands, the old loop goes (one loop in memory)
            self._still = self._loop[self.frame_index()]
            self._loop = []
            self._loop_key = None
        self._loop_generation += 1
        generation = self._loop_generation
        w, h, scale, pen, frames = key[:5]
        params = self._motion_params(h, frames)
        level = self.IDLE_LEVEL
        stops, alpha, keep, zone = self._wave_stops, self._wave_alpha, self._zone_keep, self.zone()
        plateau = self._zone_plateau
        started = time.perf_counter()

        def stale() -> bool:
            return generation != self._loop_generation

        activity = user_activity()

        def work():
            return render_loop(w, h, scale, pen, params, level, should_stop=stale, stops=stops, alpha=alpha,
                               zone=zone, keep=keep, plateau=plateau, hold=activity.busy)

        def done(frames):
            if stale() or not shiboken6.isValid(self):
                return
            self._loop_job = None
            if not frames:
                self._schedule_loop_render()    # stopped before its first frame: once more
                return
            if any(f.isNull() for f in frames):
                fail("no memory for the frames")   # the allocator said no: the resting frame stays
                return
            self._loop = list(frames)
            self._loop_key = key
            self._loop_renders += 1
            self._loop_render_ms = (time.perf_counter() - started) * 1000.0
            self._loop_failures = 0
            self._still = None
            self._last_frame_key = None
            if self._resume_from_rest:
                self._t = self.resting_t()  # the motion picks up on the frame that stood meanwhile: no jump
                self._resume_from_rest = False
            if key != self._loop_key_now():
                self._schedule_loop_render()    # the banner moved on while the frames were made
            self._update_timer()
            self.update()

        def fail(message):
            if stale() or not shiboken6.isValid(self):
                return
            self._loop_job = None
            self._loop_failures += 1
            self._loop_failed = message     # the resting frame stays, nothing is drawn frame by frame
            log.warning("banner frames: %s", message)
            self._update_timer()
            self.update()

        # no parent: a thread still rendering when the banner goes must not be destroyed under its feet
        job = FunctionWorker(work, None, on_done=done, on_fail=fail)
        job.loop_key = key
        self._loop_job = job
        # the render gives way to the user while it runs: the watch ends when its thread does,
        # also for a render dropped on the way (detach takes its callbacks, not this signal)
        activity.watch()
        job.finished.connect(activity.unwatch)
        job.start()
        # a theme of the dense field: the frames are made behind everything else (the still frame stands
        # in meanwhile), so the render takes the processor only when the window does not want it
        try:
            job.setPriority(job.Priority.LowestPriority)
        except (RuntimeError, AttributeError):
            pass                        # it finished already

    def shutdown(self) -> None:
        """Stop the animation and let a loop render in flight go (the window is closing). The
        cached frames (about 20 MB) go now: a Python wrapper of the widget can outlive the window
        (a bound method connected to the theme's notifier), and the frames would
        stay with it."""
        self._timer.stop()
        self._monitor.stop()
        self._fade_timer.stop()
        self._fade = None
        self._regen_timer.stop()
        gpu, self._gpu = self._gpu, None
        if gpu is not None:
            gpu.close()
        self._loop_generation += 1      # a render in flight stops at its next frame
        if self._loop_job is not None:
            self._loop_job.detach()
            self._loop_job = None
        self._loop = []
        self._loop_key = None
        self._logo_cache = (None, None)
        self._static_cache = (None, None)
        self._logo_layer_cache = (None, None)

    def _motion_params(self, height: int, frames: int) -> dict:
        """Everything the frame renderer needs, as plain values (the worker never touches the widget)."""
        x, env_base, blend = self._constants()
        return {"height": int(height), "frames": int(frames), "loop_seconds": LOOP_SECONDS, "swing": MOTION_SWING,
                "comp": self._comp.copy(), "freq": self._freq.copy(), "amp": self._amp.copy(),
                "osc_amp": self._osc_amp.copy(), "osc_mult": self._osc_mult.copy(), "osc_off": self._osc_off.copy(),
                "x": x.copy(), "env_base": env_base.copy(), "blend": blend.copy(),
                "lines": self.LINES, "samples": self.SAMPLES}

    def _pen_width(self) -> float:
        return 0.7 * max(1.0, theme.text_scale())

    def frame_index(self, t: float | None = None) -> int:
        """Which frame of the loop loop time ``t`` (now, by default) falls on."""
        count = len(self._loop) or self.loop_frame_count()
        t = self._t if t is None else t
        return int(math.floor((t % LOOP_SECONDS) / LOOP_SECONDS * count + 1e-9)) % max(1, count)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._gpu is not None:
            self._gpu.refresh_layers()      # the pictures at the new size now, with the view's own new size
        self._keys = None           # pictures of another size: the live lines until new ones are stroked
        if self._loop_failed and self._loop_failures < MAX_LOOP_FAILURES:
            self._loop_failed = ""      # another size: another try, a few at most
        self._schedule_loop_render()

    def set_level(self, level: float) -> None:
        """0..1: how energetic the waves are (raised a little while a job runs)."""
        self._target_level = float(min(max(level, 0.0), 1.0))
        self._busy = self._target_level > self.IDLE_LEVEL + 0.05
        if self._gpu is not None:
            self._gpu.set_rise(self._rise_for(self._target_level))
        self._apply_ceiling()
        self._update_timer()
        if not self._animated:
            self.update()

    def fps(self) -> int:
        """The frame rate in effect (0 while the motion stands still under pressure)."""
        return self._rate.fps

    def rate(self) -> RateController:
        return self._rate

    def is_busy(self) -> bool:
        return self._busy

    def loop_lag_ms(self) -> float:
        """How late the event loop runs, smoothed (the monitor timer's own lateness)."""
        return self._loop_lag_ms

    def frame_stats(self) -> dict:
        """Smoothed and worst paint time and the lateness per frame, in milliseconds, plus the counts."""
        return {"fps": self.fps(), "target_fps": FPS_TIERS[self._rate.ceiling_index], "paint_ms": self._paint_ms,
                "worst_ms": self._paint_worst, "late_ms": self._late_ms, "frames": self._frames,
                "throttled": self._throttled, "tier": self._rate.index, "loop_lag_ms": self._loop_lag_ms,
                "static": self._rate.is_static}

    def reset_frame_stats(self) -> None:
        self._paint_ms = self._paint_worst = self._late_ms = 0.0
        self._frames = self._throttled = 0

    def set_animated(self, animated: bool, glide: bool = True) -> None:
        """Start or stop the motion. A stop glides to the resting frame in a short crossfade
        (``glide``; Reduce motion passes False and the frame is simply there)."""
        animated = bool(animated)
        if animated == self._animated:
            return
        self._animated = animated
        if self._gpu is not None and not animated and not glide:
            self._gpu.stand()           # Reduce motion: the lines stand still at once, where they are
        if self.wave_style() == "lines":
            if not animated and not glide:
                self._ramp = 0.0        # Reduce motion: the lines stand still at once, where they are
            # a stop otherwise slows the lines to a standstill where they are (_tick_lines): no resting frame
        elif not animated and glide and self._timer.isActive() and self.isVisible() and not self._loop_failed:
            self._begin_fade()
        self._update_timer()
        self.update()

    # --- the resting frame ------------------------------------------------------------------------
    def resting_index(self) -> int:
        """Which frame of the loop is the resting frame (the calmest one), for the current loop key.
        The score depends on the height, the frame count and the level alone (the x axis of the
        motion is the unit axis), so it is kept by those: a window settling through
        several widths at its first paint scores the loop once."""
        key = self._loop_key_now()
        if self._resting[0] == key and self._resting[1] is not None:
            return self._resting[1]
        frames = len(self._loop) if self.loop_ready() else self.loop_frame_count()
        score_key = (key[1], frames, self.IDLE_LEVEL)
        cached = getattr(self, "_resting_scores", {})
        index = cached.get(score_key)
        if index is None:
            params = self._motion_params(key[1], frames)
            index = resting_index(params, self.IDLE_LEVEL)
            cached = {score_key: index}      # one entry: the current height and count
            self._resting_scores = cached
        self._resting = (key, index, self._resting[2] if self._resting[0] == key else None)
        return index

    def resting_t(self) -> float:
        count = len(self._loop) if self.loop_ready() else self.loop_frame_count()
        return LOOP_SECONDS * self.resting_index() / max(1, count)

    def at_rest(self) -> bool:
        """True while the resting frame is what the banner shows (the animation is stopped)."""
        return self._at_rest and self._fade is None

    def is_fading(self) -> bool:
        return self._fade is not None

    def _resting_layer(self) -> QImage:
        """The resting frame's wave layer: the loop's own frame when the loop is ready, else one
        rendered on the spot, once per size (the only frame the GUI thread ever renders)."""
        key = self._loop_key_now()
        index = self.resting_index()
        if self._resting[0] == key and self._resting[2] is not None:
            return self._resting[2]
        if self.loop_ready() and 0 <= index < len(self._loop):
            image = self._loop[index]
        else:
            image = self._render_frame_now(self.resting_t())
        self._resting = (key, index, image)
        return image

    def _begin_fade(self) -> None:
        """Glide from the frame on screen to the resting frame."""
        try:
            current = self._current_wave_layer()
        except Exception:
            current = None
        if current is None or self._at_rest:
            return
        self._fade = {"from": current, "start": time.perf_counter(), "rise": self._rise()}
        self._fade_timer.start(int(1000 / CROSSFADE_FPS))

    def _fade_tick(self) -> None:
        if self._fade is None:
            self._fade_timer.stop()
            return
        if (time.perf_counter() - self._fade["start"]) * 1000.0 >= CROSSFADE_MS:
            self._fade = None
            self._fade_timer.stop()
        self.update()

    def _fade_progress(self) -> float:
        if self._fade is None:
            return 1.0
        return min(1.0, (time.perf_counter() - self._fade["start"]) * 1000.0 / CROSSFADE_MS)

    def is_animated(self) -> bool:
        return self._animated

    def is_running(self) -> bool:
        return self._timer.isActive()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(theme.pixel(600), self.preferred_height())

    # --- animation policy -------------------------------------------------------------------
    def _should_run(self) -> bool:
        if not self._animated or not self.isVisible() or self._loop_failed:
            return False
        window = self.window()
        if window is not None and window.isMinimized():
            return False
        app = QGuiApplication.instance()
        if app is not None:
            state = app.applicationState()
            if state in (Qt.ApplicationSuspended, Qt.ApplicationHidden):
                return False
            if self._in_background(app):
                return False   # another application is in front: a still banner costs nothing
        return True

    def _paused_by_focus(self) -> bool:
        """The animation is on and could run, but another application is in front: the motion
        pauses where it is instead of snapping to the resting frame (alt-tab, a file
        dialog or a click in Explorer would make the waves jump while the window stays on screen)."""
        if not self._animated or not self.isVisible() or self._loop_failed:
            return False
        window = self.window()
        if window is not None and window.isMinimized():
            return False
        app = QGuiApplication.instance()
        return app is not None and self._in_background(app)

    def _in_background(self, app) -> bool:
        """Another application is in front: Qt's application state says so, or on Windows Windows does (a window
        that opened without the focus is never told it does not have it). On macOS a sleeping display counts
        the same: nobody sees the banner (screen_asleep)."""
        name = app.platformName()
        if name == "offscreen":
            return False
        if app.applicationState() == Qt.ApplicationInactive:
            return True
        if name == "cocoa" and screen_asleep():
            return True
        return name == "windows" and foreground_elsewhere()

    def _front_tick(self) -> None:
        elsewhere = foreground_elsewhere()
        if elsewhere != self._front_last:
            self._front_last = elsewhere
            self._update_timer()

    def _dark_tick(self) -> None:
        asleep = screen_asleep()
        if asleep != self._dark_last:
            self._dark_last = asleep
            self._update_timer()

    def _apply_ceiling(self) -> None:
        """The cap on the tier from outside: a job running, or an event loop running late."""
        cap = None
        if self.wave_style() == "lines":
            # the lines step down one tier at a time as the job's mix eases in (_tick_lines), never at once
            steps = [fps for fps in LINE_FPS_TIERS if fps >= LINE_BUSY_MAX_FPS]
            index = min(len(steps) - 1, int(self._busy_mix * len(steps)))
            cap = steps[index] if index > 0 else None
        elif self._under_load():
            cap = BUSY_MAX_FPS
        self._rate.set_ceiling(cap)

    def _under_load(self) -> bool:
        return self._busy or self._loop_lag_ms > LOOP_LAG_BUSY_MS

    def _follow_style_rates(self) -> None:
        """The rate tiers and the timer of the theme's wave style: the lines run like the splash screen's,
        on a precise timer, the field's cached loop on a coarse one."""
        lines = self.wave_style() == "lines"
        tiers = LINE_FPS_TIERS if lines else FPS_TIERS
        if self._rate.tiers != tuple(tiers):
            self._rate = RateController(tiers, paint_fraction=LINE_PAINT_FRACTION if lines else PAINT_FRACTION,
                                        may_stop=not lines)
            self._apply_ceiling()
        kind = Qt.PreciseTimer if lines else Qt.CoarseTimer
        if self._timer.timerType() != kind:
            active, interval = self._timer.isActive(), self._timer.interval()
            self._timer.stop()
            self._timer.setTimerType(kind)
            if active:
                self._timer.start(interval)

    def _coasting(self) -> bool:
        """The lines are still slowing to a stop on screen (the motion was stopped, the application went to
        the background): the timer runs on until they stand still."""
        if self.wave_style() != "lines" or self._ramp <= 0.0 or not self.isVisible() or not self._timer.isActive():
            return False
        window = self.window()
        return window is None or not window.isMinimized()

    def _update_timer(self) -> None:
        if self._timer is None or self._monitor is None:
            return      # an event during construction: nothing to run yet
        if self._gpu is not None:
            # the graphics card draws the lines: no timer of the GUI thread, only the speed they ease to, from
            # where they are (they stop and start with the same easing: LINE_EASE_IN_S and LINE_EASE_OUT_S)
            self._timer.stop()
            self._monitor.stop()
            self._fade_timer.stop()
            if self._gpu.held():
                return          # a theme change's fade: they gather speed again when it is over
            target = 1.0 if self._should_run() else 0.0
            self._gpu.steer(target, LINE_EASE_IN_S if target > 0.0 else LINE_EASE_OUT_S)
            return
        self._follow_style_rates()
        if not self._should_run() and self._coasting():
            return      # _tick_lines stops the timer once the lines stand still
        if self._should_run():
            fps = self.fps()
            if fps <= 0:
                # severe pressure: the resting frame stands until the hold is over
                if not self._timer.isActive() and self._at_rest:
                    pass
                self._timer.stop()
                self._monitor.start()
                if not self._at_rest:
                    self._at_rest = True
                    self.update()
                self._last_tick = 0.0
                return
            interval = int(1000 / fps)
            if not self._timer.isActive() or self._timer.interval() != interval:
                if not self._timer.isActive() and self._at_rest:
                    # resuming from the resting frame: the loop goes on from that moment, no jump
                    self._t = self.resting_t()
                    self._fade = None
                    self._fade_timer.stop()
                self._at_rest = False
                self._timer.start(interval)
                self._last_tick = 0.0
                self._schedule_loop_render()    # an animation starting again wants its frames
            if not self._monitor.isActive():
                self._monitor_last = 0.0
                self._monitor.start()
        else:
            if self._paused_by_focus() and not self._at_rest:
                # paused, not stopped: the frame on screen stays, the loop goes on from it later
                self._timer.stop()
                self._monitor.stop()
                self._last_tick = 0.0
                return
            if self._timer.isActive() or not self._at_rest:
                self._at_rest = True            # stopped, for whatever reason: the resting frame
                self.update()
            self._timer.stop()
            self._monitor.stop()
            self._last_tick = 0.0

    def _on_application_state(self, _state) -> None:
        self._update_timer()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._front is not None:
            self._front_last = foreground_elsewhere()
            self._front.start()
        if self._dark is not None:
            self._dark_last = screen_asleep()
            self._dark.start()
        if self._gpu is not None:
            self._gpu.on_show()
        self._update_timer()
        self._schedule_loop_render()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        if self._front is not None:
            self._front.stop()
        if self._dark is not None:
            self._dark.stop()
        self._update_timer()        # stopped, and resting: shown again, it starts from the resting frame

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        self._update_timer()

    def _monitor_tick(self) -> None:
        """The event loop monitor: how late its own coarse tick runs is how late everything runs."""
        now = time.perf_counter()
        if self._monitor_last:
            late = max(0.0, now - self._monitor_last - MONITOR_INTERVAL_MS / 1000.0) * 1000.0
            self._loop_lag_ms = 0.7 * self._loop_lag_ms + 0.3 * late
        self._monitor_last = now
        before = self._rate.fps
        self._apply_ceiling()
        if self._rate.is_static and self._rate.resume_if_due(now):
            self._throttled += 1
        if self._rate.fps != before:
            self._update_timer()

    def _held_by_ui(self) -> bool:
        """The waves hold their frame while a list or a menu is open and while another UVR window (the
        Settings Guide, a dialog) is in front: each frame of the waves costs GUI thread time,
        the largest steady cost while a list opens and behind the Settings Guide. The eye is on
        the list or the other window then. The motion carries on from the same frame afterwards."""
        if not HOLD_WAVES_UNDER_UI:
            return False
        app = QApplication.instance()
        if app is None or app.platformName() == "offscreen":
            return False
        if app.activePopupWidget() is not None:
            return True
        if time.perf_counter() < self.__dict__.get("_hold_until", 0.0):
            return True
        active = app.activeWindow()
        return active is not None and active is not self.window()

    def hold_waves(self, ms: int = 120, immediate: bool = False) -> None:
        """The waves hold their frame for ``ms`` from now, as they do under an open list: the window
        calls this on every frame of a sliding Advanced Controls drawer, so that a wave frame never
        falls on top of one of the drawer's own and makes it late. The eye is on the drawer for
        that sixth of a second, and the waves carry on from the same frame."""
        if self._gpu is not None:
            # the graphics card's lines cost the GUI thread nothing: a list or a drawer holds nothing. A theme
            # change (immediate) stands them where its pictures caught them and lays the old look over the new
            if immediate:
                self._gpu.hold(int(ms))
            return
        self._hold_until = max(self.__dict__.get("_hold_until", 0.0), time.perf_counter() + max(0, int(ms)) / 1000.0)
        if immediate:
            # the banner's look was already pictured (a theme change fades from that picture): the lines stand
            # there now, so the picture and the banner under it agree when the fade ends, and they then gather
            # speed again from that very spot
            self._ramp = 0.0
            self._last_tick = 0.0

    def _tick_lines(self) -> None:
        """One tick of the lines (the splash screen's waves). Their time runs at a speed that eases between
        standing still and full speed (a smoothstep of ``_ramp``): they slow to a stop where they are when
        the motion stops or something holds it, and gather speed again from there, so they never freeze or
        jump."""
        run = self._should_run()
        held = run and self._held_by_ui()
        target = 1.0 if run and not held else 0.0
        now = time.perf_counter()
        fps = max(1, self.fps() or LINE_FPS_TIERS[-1])
        interval = 1.0 / fps
        late = 0.0
        if self._last_tick:
            elapsed = now - self._last_tick
            late = max(0.0, elapsed - interval)
        else:
            elapsed = interval
        self._last_tick = now
        # a long stall (a model loading on the GUI thread, a restyle) skips its time: the lines go on from
        # where they stood rather than leaping ahead
        step = min(elapsed, 2.0 * interval)
        if target > self._ramp:
            self._ramp = min(1.0, self._ramp + step / LINE_EASE_IN_S)
        elif target < self._ramp:
            span = LINE_HOLD_EASE_OUT_S if held else LINE_EASE_OUT_S
            self._ramp = max(0.0, self._ramp - step / span)
        # a job: the pace eases down and the frame rate follows it down the tiers; after it, both come back
        load = 1.0 if self._under_load() else 0.0
        if load != self._busy_mix:
            mix = self._busy_mix + math.copysign(min(abs(load - self._busy_mix), step / LINE_BUSY_EASE_S),
                                                 load - self._busy_mix)
            self._busy_mix = mix
            before = self._rate.fps
            self._apply_ceiling()
            if self._rate.fps != before:
                self._update_timer()
        pace = 1.0 - self._ease(self._busy_mix) * (1.0 - LINE_BUSY_PACE)
        speed = self._ease(self._ramp) * pace
        self._level += (self._target_level - self._level) * 0.08
        if speed > 0.0:
            self._clock += step * speed
            if not held:
                self._advance_keys(bool(load))      # under a hold nothing is painted: no picture stroked either
            self._frames += 1
            if not held:
                self.update()
            # under a list or a sliding drawer nothing is painted: the lines still slow to a stop on their clock,
            # and the first paint after the hold shows them a fraction of a pixel on, then they ease in again.
            # Painting them there would make the drawer's slide uneven on a slower machine
        if run and not held:
            self._late_ms = 0.8 * self._late_ms + 0.2 * late * 1000.0
            self._throttle(interval, now=now, late=late)
        elif not run and self._ramp <= 0.0:
            self._update_timer()        # standing still now: the timer stops

    def _tick(self) -> None:
        if self.wave_style() == "lines":
            self._tick_lines()
            return
        if not self._should_run():
            self._update_timer()    # stops, and settles on the resting frame
            return
        if self._held_by_ui():
            self._last_tick = 0.0   # the time held does not count: the waves go on from this frame
            return
        now = time.perf_counter()
        fps = max(1, self.fps())
        interval = 1.0 / fps
        late = 0.0
        if self._last_tick:
            elapsed = now - self._last_tick
            late = max(0.0, elapsed - interval)
            self._late_ms = 0.8 * self._late_ms + 0.2 * late * 1000.0
            # the loop advances by the time that passed (bounded, so a long stall skips, never races)
            self._t = (self._t + min(elapsed, 2.0 * interval)) % LOOP_SECONDS
            self._clock += min(elapsed, 2.0 * interval)      # the lines' own time: it never wraps
        else:
            self._t = (self._t + interval) % LOOP_SECONDS
            self._clock += interval
        self._last_tick = now
        self._level += (self._target_level - self._level) * 0.08
        self._frames += 1
        self._throttle(interval, now=now, late=late)
        key = (self.frame_index(), round(self._rise(), 3))
        if self.wave_style() == "lines":
            key = (round(self._clock, 3), key[1])            # every tick is a new picture of the lines
        if key == self._last_frame_key and self._fade is None and (self._loop or self._still is not None):
            return      # the same frame as the last paint, or a still frame standing in: nothing to draw
        self._last_frame_key = key
        self.update()

    def _throttle(self, interval: float, now: float | None = None, late: float | None = None) -> None:
        """Feed the rate controller one tick (``now`` and ``late`` default to the banner's own) and
        apply the rate it decides: a new tier plays the same loop at another pace, and the loop is
        rendered again for the tier's frame count in the background."""
        now = time.perf_counter() if now is None else now
        late = (self._late_ms / 1000.0) if late is None else late
        changed = self._rate.tick(now, late, self._paint_ms)
        if changed:
            self._throttled += 1
            self._late_ms = 0.0
            self._update_timer()
            self._schedule_loop_render()

    # --- theme ------------------------------------------------------------------------------------
    def _apply_theme(self) -> None:
        self._keys = None           # pictures in the old colours: the live lines until new ones are stroked
        t = theme.current()
        self.setAccessibleDescription(self._toggle_tip())
        self._bg = QColor(t.banner_bg)
        self._dot = QColor(t.banner_dot)
        # the masthead decides, never the body: on a
        # dark field the dots take the wave's colour at their x and stay faint, on a light field they
        # take the theme's dot colour, a little stronger
        self._field_dark = QColor(t.banner_bg).lightnessF() < 0.5
        self._dot_alpha = (45, 70) if self._field_dark else (60, 80)
        self._halo = QColor(t.banner_halo)
        self._halo.setAlpha(int(t.banner_halo_alpha))
        self._halo_shape = (float(t.banner_halo_rx), float(t.banner_halo_ry), float(t.banner_halo_plateau),
                            float(t.banner_halo_keep))
        self._halo_under = bool(t.banner_halo_under)
        self._toggle_ink = QColor(t.banner_toggle_ink)
        self._wave_stops = tuple(tuple(stop) for stop in (t.banner_wave or WAVE_GRADIENT))
        self._wave_alpha = float(t.banner_wave_alpha)
        self._zone_keep = float(t.banner_zone)
        self._zone_rx = float(t.banner_zone_rx)
        self._zone_ry = float(t.banner_zone_ry)
        self._zone_plateau = float(t.banner_zone_plateau)
        # the masthead's foot: on a theme whose page is not the field (the light family), the field
        # dissolves into the page over this share of the height, so the banner and the body read as
        # one surface instead of meeting on a hard line
        self._page = QColor(t.bg)
        self._fade_share = max(0.0, min(0.9, float(t.banner_fade))) if t.bg != t.banner_bg else 0.0
        self._fade_brush = (None, None)
        self._mark_hue = float(t.banner_mark_hue)
        self._knockout = max(0.0, float(getattr(t, "banner_logo_knockout", 0.0) or 0.0))
        self._logo_src = self._logo_for(t.banner_logo_ink, t.banner_subtitle_ink, self._mark_hue,
                                        float(t.banner_six_lift), float(getattr(t, "banner_glyph_lift", 0.0)))
        self._logo_cache = (None, None)
        self._static_cache = (None, None)
        self._logo_layer_cache = (None, None)
        self._gradient_brush = (None, None)

    def _logo_for(self, ink: str, subtitle_ink: str, mark_hue: float = -1.0, six_lift: float = 0.0,
                  glyph_lift: float = 0.0) -> QPixmap:
        """The logo as a theme shows it: as drawn, or with the wordmark in ``ink``, the subtitle line
        in ``subtitle_ink`` (either may be "", keeping that part as drawn), the coloured marks (the
        gradient 6, the glyph's dot) turned to ``mark_hue`` (-1 keeps them as drawn) and the 6 alone
        drawn lighter by ``six_lift``, the glyph's dot lighter by ``glyph_lift`` (0 keeps either as
        drawn). Made once per combination, so switching
        themes back and forth costs nothing."""
        wants_hue = mark_hue is not None and mark_hue >= 0.0
        six_lift = max(0.0, min(1.0, float(six_lift or 0.0)))
        glyph_lift = max(0.0, min(1.0, float(glyph_lift or 0.0)))
        if self._logo_orig.isNull() or not (ink or subtitle_ink or wants_hue or six_lift > 0.0 or glyph_lift > 0.0):
            return self._logo_orig
        key = (ink, subtitle_ink, round(float(mark_hue), 1) if wants_hue else -1.0)
        if six_lift > 0.0:
            key += (round(six_lift, 3),)      # a theme without a lift keeps the plain key
        if glyph_lift > 0.0:
            key += ("glyph", round(glyph_lift, 3))
        if key not in self._logo_variants:
            self._logo_variants[key] = self.themed_logo(self._logo_orig, ink, subtitle_ink, mark_hue, six_lift,
                                                        glyph_lift)
        return self._logo_variants[key]

    @staticmethod
    def themed_logo(pixmap: QPixmap, ink: str, subtitle_ink: str, mark_hue: float = -1.0,
                    six_lift: float = 0.0, glyph_lift: float = 0.0) -> QPixmap:
        """The logo in a theme's colours, in the one order the banner and both splash screens share:
        the marks' hue turn first, then the 6's lift and the glyph dot's lift (both found by colour,
        so before any ink), then the wordmark ink, then the subtitle ink.
        The ink goes on after the hue turn because the turn rotates every coloured pixel: a coloured
        ink (the light family's deep teal, navy and plum) put on first would come out purple on Pearl and
        wine red on Lavender."""
        pm = pixmap
        if pm.isNull():
            return pm
        if mark_hue is not None and mark_hue >= 0.0:
            pm = BannerWidget._recolor_marks(pm, float(mark_hue))
        six_lift = max(0.0, min(1.0, float(six_lift or 0.0)))
        if six_lift > 0.0:
            pm = BannerWidget._lift_six(pm, six_lift)
        glyph_lift = max(0.0, min(1.0, float(glyph_lift or 0.0)))
        # the dot is found before the ink and lifted after it: lifted first, a pale rim pixel of the
        # dot would turn neutral and the ink would then paint it as a dark speck
        dot = BannerWidget.glyph_mask(BannerWidget._logo_array(pm)[0]) if glyph_lift > 0.0 else None
        if ink:
            pm = BannerWidget._recolor_logo(pm, QColor(ink))
        if dot is not None:
            pm = BannerWidget._lift_glyph(pm, glyph_lift, dot)
        if subtitle_ink:
            pm = BannerWidget._recolor_subtitle(pm, QColor(subtitle_ink))
        return pm

    @staticmethod
    def _recolor_marks(pixmap: QPixmap, hue: float) -> QPixmap:
        """The logo's coloured marks (the gradient 6 and the glyph's dot, every coloured pixel above
        the subtitle band) turned so that their dominant hue becomes ``hue``: one rotation of the hue
        for the whole mark, its lightness, its saturation and its alpha kept, so the gradient of the
        6 and the anti-aliasing of its edges are exactly as drawn. The wordmark (neutral pixels) and
        the subtitle band are untouched."""
        arr, w, h = BannerWidget._logo_array(pixmap)
        band = BannerWidget.subtitle_band(arr[:, :, 3])
        top = arr[:band[0]] if band is not None else arr
        rgb = top[:, :, :3].astype(np.float64) / 255.0
        mx, mn = rgb.max(axis=2), rgb.min(axis=2)
        chroma = mx - mn
        coloured = (top[:, :, 3] > 0) & (chroma * 255.0 >= 16.0)
        if not coloured.any():
            return pixmap
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        safe = np.where(chroma > 0, chroma, 1.0)
        hue6 = np.where(mx == r, ((g - b) / safe) % 6.0, np.where(mx == g, (b - r) / safe + 2.0, (r - g) / safe + 4.0))
        light = (mx + mn) / 2.0
        sat = np.where(chroma > 0, chroma / (1.0 - np.abs(2.0 * light - 1.0) + 1e-9), 0.0)
        # the mark's own hue: the hue of its most saturated pixels, so the whole mark turns together
        weights = np.where(coloured, chroma, 0.0)
        strong = weights >= 0.6 * weights.max()
        reference = float(np.angle(np.sum(np.exp(1j * np.deg2rad(hue6[strong] * 60.0)))))
        delta = np.deg2rad(hue % 360.0) - reference
        new_hue = ((hue6 * 60.0 + np.rad2deg(delta)) % 360.0) / 60.0
        c = (1.0 - np.abs(2.0 * light - 1.0)) * sat
        x = c * (1.0 - np.abs(new_hue % 2.0 - 1.0))
        m = light - c / 2.0
        sector = np.floor(new_hue).astype(int) % 6
        zeros = np.zeros_like(c)
        r1 = np.select([sector == 0, sector == 1, sector == 2, sector == 3, sector == 4, sector == 5], [c, x, zeros, zeros, x, c])
        g1 = np.select([sector == 0, sector == 1, sector == 2, sector == 3, sector == 4, sector == 5], [x, c, c, x, zeros, zeros])
        b1 = np.select([sector == 0, sector == 1, sector == 2, sector == 3, sector == 4, sector == 5], [zeros, zeros, x, c, c, x])
        turned = np.stack([r1 + m, g1 + m, b1 + m], axis=2)
        turned = np.clip(np.rint(turned * 255.0), 0, 255).astype(np.uint8)
        top[coloured, :3] = turned[coloured]
        out = QImage(arr.data, w, h, w * 4, QImage.Format_RGBA8888).copy()
        return QPixmap.fromImage(out)

    @staticmethod
    def six_mask(arr: np.ndarray) -> np.ndarray | None:
        """The pixels of the logo's gradient 6 in an (h, w, 4) RGBA array, as an (h, w) mask: the
        coloured pixels (the wordmark is neutral) above the subtitle band, in the rightmost group of
        columns that hold any. The 6 closes the wordmark on the right and the glyph's coloured dot
        sits far to the left, so the group is found by walking left from the last coloured column
        until a gap of blank columns. None when there is no such glyph in the right half (another
        logo): nothing is touched then."""
        h, w = arr.shape[:2]
        band = BannerWidget.subtitle_band(arr[:, :, 3])
        top = band[0] if band is not None else h
        rgb = arr[:top, :, :3].astype(int)
        coloured = (arr[:top, :, 3] > 0) & ((rgb.max(axis=2) - rgb.min(axis=2)) >= 16)
        busy = coloured.any(axis=0)
        if not busy.any():
            return None
        last = int(np.flatnonzero(busy)[-1])
        first, gap, widest_gap = last, 0, max(2, w // 200)
        for x in range(last, -1, -1):
            if busy[x]:
                first, gap = x, 0
            else:
                gap += 1
                if gap > widest_gap:
                    break
        if first < w // 2 or last - first < w // 20:
            return None
        mask = np.zeros((h, w), dtype=bool)
        mask[:top, first:last + 1] = coloured[:, first:last + 1]
        return mask

    @staticmethod
    def _lift_six(pixmap: QPixmap, lift: float) -> QPixmap:
        """The logo with its gradient 6 drawn lighter: every pixel of the 6 (``six_mask``) moves
        ``lift`` of the way from its colour to white, its hue and its alpha kept, so the dark end of
        the gradient gains the most, the gradient is still there, a shade softer, and the edges are
        as drawn. Nothing else of the logo is touched."""
        arr, w, h = BannerWidget._logo_array(pixmap)
        mask = BannerWidget.six_mask(arr)
        if mask is None or lift <= 0.0:
            return pixmap
        rgb = arr[:, :, :3][mask].astype(np.float64) / 255.0
        out_rgb = rgb + float(lift) * (1.0 - rgb)
        arr[:, :, :3][mask] = np.clip(np.rint(out_rgb * 255.0), 0, 255).astype(np.uint8)
        out = QImage(arr.data, w, h, w * 4, QImage.Format_RGBA8888).copy()
        return QPixmap.fromImage(out)

    @staticmethod
    def glyph_mask(arr: np.ndarray) -> np.ndarray | None:
        """The pixels of the glyph's coloured dot (the small 6 in the middle of the network glyph) in an
        (h, w, 4) RGBA array, as an (h, w) mask: the coloured pixels above the subtitle band that are
        not the gradient 6 (``six_mask``) and sit in the left half, where the glyph is. None when there
        are none (a different logo): nothing is touched then."""
        h, w = arr.shape[:2]
        band = BannerWidget.subtitle_band(arr[:, :, 3])
        top = band[0] if band is not None else h
        rgb = arr[:top, :, :3].astype(int)
        coloured = (arr[:top, :, 3] > 0) & ((rgb.max(axis=2) - rgb.min(axis=2)) >= 16)
        mask = np.zeros((h, w), dtype=bool)
        mask[:top, :w // 2] = coloured[:, :w // 2]
        six = BannerWidget.six_mask(arr)
        if six is not None:
            mask &= ~six
        return mask if mask.any() else None

    @staticmethod
    def _lift_glyph(pixmap: QPixmap, lift: float, mask: np.ndarray | None = None) -> QPixmap:
        """The logo with the glyph's coloured dot drawn lighter, the way ``_lift_six`` lifts the 6:
        every pixel of the dot (``mask``, else ``glyph_mask``) moves ``lift`` of the way to white, its
        hue and alpha kept."""
        arr, w, h = BannerWidget._logo_array(pixmap)
        if mask is None:
            mask = BannerWidget.glyph_mask(arr)
        if mask is None or lift <= 0.0:
            return pixmap
        rgb = arr[:, :, :3][mask].astype(np.float64) / 255.0
        out_rgb = rgb + float(lift) * (1.0 - rgb)
        arr[:, :, :3][mask] = np.clip(np.rint(out_rgb * 255.0), 0, 255).astype(np.uint8)
        out = QImage(arr.data, w, h, w * 4, QImage.Format_RGBA8888).copy()
        return QPixmap.fromImage(out)

    @staticmethod
    def _logo_array(pixmap: QPixmap) -> tuple[np.ndarray, int, int]:
        """The logo's pixels as an (h, w, 4) RGBA array (a copy, straight alpha), with its size."""
        img = pixmap.toImage().convertToFormat(QImage.Format_RGBA8888)
        w, h = img.width(), img.height()
        arr = np.frombuffer(bytes(img.constBits()), np.uint8).reshape(h, img.bytesPerLine() // 4, 4)[:, :w].copy()
        return arr, w, h

    @staticmethod
    def _recolor_logo(pixmap: QPixmap, ink: QColor) -> QPixmap:
        """Turn the near white / grey parts of the logo into ``ink``, keep colored parts
        (the teal 6) and the alpha channel untouched."""
        arr, w, h = BannerWidget._logo_array(pixmap)
        rgb = arr[:, :, :3].astype(int)
        neutral = (rgb.min(axis=2) > 180) & ((rgb.max(axis=2) - rgb.min(axis=2)) < 16)
        arr[neutral, 0], arr[neutral, 1], arr[neutral, 2] = ink.red(), ink.green(), ink.blue()
        out = QImage(arr.data, w, h, w * 4, QImage.Format_RGBA8888).copy()
        return QPixmap.fromImage(out)

    @staticmethod
    def subtitle_band(alpha: np.ndarray) -> tuple[int, int] | None:
        """The rows of the subtitle line (ULTIMATE VOCAL REMOVER) in the logo, as (first, last) from an
        (h, w) alpha channel: the bottom group of rows with any visible pixel, the one below the last
        run of fully transparent rows. Found from the shape of the artwork, never from a colour, so a
        logo drawn in other colours would still be read the same way. None when the logo has no
        second group (no subtitle to recolour)."""
        visible = (alpha > 0).any(axis=1)
        if not visible.any():
            return None
        rows = np.flatnonzero(visible)
        last = int(rows[-1])
        gaps = np.flatnonzero(np.diff(rows) > 1)      # where a transparent run separates two groups
        if len(gaps) == 0:
            return None
        first = int(rows[gaps[-1] + 1])
        return first, last

    @staticmethod
    def _recolor_subtitle(pixmap: QPixmap, ink: QColor) -> QPixmap:
        """The subtitle band of the logo in ``ink``: every pixel with any alpha in the rows under the
        empty band between the wordmark and the subtitle gets the ink's RGB and keeps its alpha, so
        the anti-aliasing of the lettering is exactly as drawn. The wordmark, the glyph and the 6
        above the band are untouched."""
        arr, w, h = BannerWidget._logo_array(pixmap)
        band = BannerWidget.subtitle_band(arr[:, :, 3])
        if band is None:
            return pixmap
        first, last = band
        rows = arr[first:last + 1]
        lit = rows[:, :, 3] > 0
        rows[lit, 0], rows[lit, 1], rows[lit, 2] = ink.red(), ink.green(), ink.blue()
        out = QImage(arr.data, w, h, w * 4, QImage.Format_RGBA8888).copy()
        return QPixmap.fromImage(out)

    # --- the theme switch -----------------------------------------------------------------------
    def toggle_rect(self) -> QRectF:
        s = theme.text_scale()
        w, h = 36 * s, 20 * s
        return QRectF(self.width() - w - 10 * s, 10 * s, w, h)

    def set_theme_locked(self, locked: bool) -> None:
        """The switch grays out while a run goes on and says why when it is pointed at or clicked
        (no note in the console, a little message instead, unlike a help hint)."""
        locked = bool(locked)
        if locked == self._toggle_locked:
            return
        self._toggle_locked = locked
        if self._toggle_hover:
            self.setCursor(Qt.ArrowCursor if locked else Qt.PointingHandCursor)
        # never left on the whole banner once the pointer is off the switch
        self.setToolTip(self._toggle_tip() if self._toggle_hover else "")
        self._retranslate()
        self.update()

    def theme_locked(self) -> bool:
        return self._toggle_locked

    def _say_locked(self) -> None:
        """The warning tip at once, where the switch is (a click or a key on a grayed switch)."""
        from PySide6.QtWidgets import QToolTip

        r = self.toggle_rect()
        QToolTip.showText(self.mapToGlobal(r.bottomLeft().toPoint()), self._toggle_tip(), self)

    def mouseMoveEvent(self, event) -> None:
        over = self.toggle_rect().contains(event.position())
        if over != self._toggle_hover:
            self._toggle_hover = over
            self.setCursor((Qt.ArrowCursor if self._toggle_locked else Qt.PointingHandCursor) if over else Qt.ArrowCursor)
            self.setToolTip(self._toggle_tip() if over else "")
            self.update()

    def leaveEvent(self, event) -> None:
        if self._toggle_hover:
            self._toggle_hover = False
            self.unsetCursor()
            self.setToolTip("")
            self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self.toggle_rect().contains(event.position()):
            if self._toggle_locked:
                self._say_locked()
                event.accept()
                return
            self.theme_switch_requested.emit()
            self.setToolTip(self._toggle_tip())
            event.accept()
            return
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:
        """The theme switch from the keyboard: Space or Return flips it when the banner has focus."""
        if event.key() in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
            if self._toggle_locked:
                self._say_locked()
                event.accept()
                return
            self.theme_switch_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def _toggle_tip(self) -> str:
        if self._toggle_locked:
            # a warning, not a help hint: the warning colour's sign before the words
            colour = getattr(theme.current(), "warning", "#c9a24a")
            return (f'<span style="color:{colour}; font-weight:600;">&#9888;</span>&nbsp; '
                    + tr("The theme can be changed when processing is done."))
        return tr("Switch to the dark theme") if not theme.is_dark() else tr("Switch to the light theme")

    def _retranslate(self) -> None:
        self.setAccessibleName(tr("Theme switch"))
        self.setAccessibleDescription(tr("The theme can be changed when processing is done.") if self._toggle_locked
                                      else self._toggle_tip())

    def focusInEvent(self, event) -> None:
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event) -> None:
        super().focusOutEvent(event)
        self.update()

    def _paint_toggle(self, p: QPainter) -> None:
        """The sun / moon switch. Its position and glyph say which family the body is in (the knob
        sits left with a sun on a light theme, right with a moon on a dark one). Its colours come
        from the masthead alone: the track is the toggle ink at a low alpha, the knob the ink, the
        glyph the field, so the switch reads on the pale masthead of a light theme as well as on
        any dark theme. The knob's insets follow the UI scale like the track does."""
        r = self.toggle_rect()
        light = not theme.is_dark()
        ink = QColor(self._toggle_ink)
        if self._toggle_locked:
            ink.setAlpha(110)       # grayed out while a run goes on (set_theme_locked)
        track = QColor(ink)
        track.setAlpha(TOGGLE_TRACK_ALPHA)
        edge = QColor(ink)
        focused = self.hasFocus()
        edge.setAlpha(150 if (self._toggle_hover or focused) else 90)
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(edge, 2 if focused else 1))
        p.setBrush(track)
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        s = theme.text_scale()
        inset = 2 * s
        d = r.height() - 2 * inset
        kx = r.left() + inset if light else r.right() - inset - d
        knob = QRectF(kx, r.top() + inset, d, d)
        p.setPen(Qt.NoPen)
        p.setBrush(ink)
        p.drawEllipse(knob)
        c = knob.center()
        icon = QColor(self._bg)
        scale = d / 16.0
        if light:   # sun: dot and 8 rays
            p.setBrush(icon)
            p.drawEllipse(c, 2.3 * scale, 2.3 * scale)
            p.setPen(QPen(icon, 1.1 * scale, Qt.SolidLine, Qt.RoundCap))
            for i in range(8):
                a = i * math.pi / 4
                p.drawLine(QPointF(c.x() + 3.8 * scale * math.cos(a), c.y() + 3.8 * scale * math.sin(a)),
                           QPointF(c.x() + 5.0 * scale * math.cos(a), c.y() + 5.0 * scale * math.sin(a)))
        else:       # moon: crescent
            moon = QPainterPath()
            moon.addEllipse(c, 4.4 * scale, 4.4 * scale)
            cut = QPainterPath()
            cut.addEllipse(QPointF(c.x() + 2.4 * scale, c.y() - 1.6 * scale), 3.8 * scale, 3.8 * scale)
            p.setBrush(icon)
            p.drawPath(moon.subtracted(cut))
        p.restore()

    # --- painting ------------------------------------------------------------------------------------
    def _scaled_logo(self) -> QPixmap | None:
        if self._logo_src.isNull():
            return None
        dpr = self.devicePixelRatioF()
        max_h = int(self.height() * self.logo_fraction() * dpr)
        max_w = int(self.width() * 0.9 * dpr)
        key = (self._logo_src.cacheKey(), max_h, max_w, dpr)
        if self._logo_cache[0] != key:
            # scaled once per source, size and device pixel ratio, so switching themes back and
            # forth never rescales a logo it has already seen
            pm = self._scaled_logos.get(key)
            if pm is None:
                pm = self._logo_src
                if max_h < pm.height() or max_w < pm.width():
                    pm = pm.scaled(max_w, max_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                pm = QPixmap(pm)
                pm.setDevicePixelRatio(dpr)
                if len(self._scaled_logos) >= 8:
                    self._scaled_logos.clear()
                self._scaled_logos[key] = pm
            self._logo_cache = (key, pm)
        return self._logo_cache[1]

    def logo_rect(self) -> QRectF | None:
        """Where the logo sits, in logical pixels (None without a logo)."""
        logo = self._scaled_logo()
        if logo is None:
            return None
        d = logo.devicePixelRatio()
        lw, lh = logo.width() / d, logo.height() / d
        return QRectF((self.width() - lw) / 2, (self.height() - lh) / 2, lw, lh)

    def zone(self) -> tuple | None:
        """The readability zone (x, y, rx, ry): the ellipse around the logo, in the wave layer's
        own coordinates (the layer is centered in the banner), its reach the theme's share of the
        logo's width and height."""
        rect = self.logo_rect()
        if rect is None:
            return None
        return (rect.center().x() - self.wave_left(), rect.center().y(), rect.width() * self._zone_rx,
                rect.height() * self._zone_ry)

    def zone_plateau(self) -> float:
        """How far out the zone's keep stays flat (a share of its reach), from the theme."""
        return self._zone_plateau

    def _static_layer(self, keep_out: QRectF | None, logo_size: tuple[float, float] | None = None) -> QPixmap:
        """The field and the dots, which never move: cached per size and theme. On a theme whose halo
        is part of the field (``banner_halo_under``, with a halo alpha above 0: no shipped theme), the
        halo is painted here, under the waves, so the lines flow over it."""
        dpr = self.devicePixelRatioF()
        under = bool(getattr(self, "_halo_under", False)) and logo_size is not None and self._halo.alpha() > 0
        halo_key = (self._halo.rgba(), getattr(self, "_halo_shape", None), logo_size) if under else None
        field_dark = bool(getattr(self, "_field_dark", True))
        key = (self.width(), self.height(), dpr, self._bg.name(), self._dot.name(), field_dark, self._wave_stops,
               keep_out.toRect() if keep_out else None, halo_key)
        if self._static_cache[0] == key:
            return self._static_cache[1]
        w, h = self.width(), self.height()
        pm = QPixmap(int(w * dpr), int(h * dpr))
        pm.setDevicePixelRatio(dpr)
        pm.fill(self._bg)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        if under:
            self._paint_halo(p, w, h, logo_size[0], logo_size[1])
        p.setPen(Qt.NoPen)
        for dx, dy, ds in self._dots:
            if keep_out is not None and keep_out.contains(dx * w, dy * h):
                continue
            # the masthead's own field decides the dots' colour, never the body's theme
            color = _color_at(dx, self._wave_stops) if field_dark else QColor(self._dot)
            color.setAlpha(int(self._dot_alpha[0] + self._dot_alpha[1] * ds))
            p.setBrush(color)
            r = 0.6 + 1.2 * ds
            p.drawEllipse(QPointF(dx * w, dy * h), r, r)
        p.end()
        self._static_cache = (key, pm)
        return pm

    # arrays that never change for a given sample count
    _x_unit = None
    _env_base = None
    _blend = None

    @classmethod
    def _constants(cls):
        if cls._x_unit is None or len(cls._x_unit) != cls.SAMPLES or len(cls._blend) != cls.LINES:
            cls._x_unit = np.linspace(0.0, 1.0, cls.SAMPLES)
            cls._env_base = np.sin(math.pi * cls._x_unit) ** 1.4
            t = np.linspace(0.0, 1.0, cls.LINES)[:, None]
            cls._blend = 0.5 - 0.5 * np.cos(math.pi * t)
        return cls._x_unit, cls._env_base, cls._blend

    def wave_rows(self, t: float | None = None, level: float | None = None) -> np.ndarray:
        """The y position of every wave line at every sample, at loop time ``t`` (now) and ``level``."""
        params = self._motion_params(self.height(), len(self._loop) or self.loop_frame_count())
        return wave_rows_at(self._t if t is None else t, params, self._level if level is None else level)

    def _wave_brush(self, width: int):
        """The horizontal gradient as a brush, fading at both edges, built once per width and theme."""
        key = (width, self._wave_stops, self._wave_alpha)
        if self._gradient_brush[0] != key:
            self._gradient_brush = (key, wave_brush(width, self._wave_stops, self._wave_alpha))
        return self._gradient_brush[1]

    def path_builder(self, width: int | None = None) -> _PathBuilder:
        """The path builder for the wave width (made once per width)."""
        width = self.wave_width() if width is None else int(width)
        key = (width, self.LINES, self.SAMPLES)
        if self._path_builder[0] != key:
            builder = _PathBuilder(self.LINES, self.SAMPLES)
            builder.set_xs(np.linspace(0.0, float(width), self.SAMPLES))
            self._path_builder = (key, builder)
        return self._path_builder[1]

    def _wave_path(self, width: int, level: float | None = None) -> QPainterPath:
        return self.path_builder(width).build(self.wave_rows(level=level))

    def _logo_layer(self, logo: QPixmap) -> tuple[QPixmap, QPointF]:
        """The halo and the logo, which never move: cached per size, logo and halo color."""
        w, h = self.width(), self.height()
        dpr = logo.devicePixelRatio()
        lw, lh = logo.width() / dpr, logo.height() / dpr
        shape = getattr(self, "_halo_shape", (HALO_RX, HALO_RY, HALO_MID_AT, HALO_MID_KEEP))
        under = bool(getattr(self, "_halo_under", False))
        knock = theme.pixel(self._knockout) if getattr(self, "_knockout", 0.0) > 0 else 0
        key = (w, h, logo.cacheKey(), self._halo.rgba(), shape, under, knock, self._bg.rgba())
        if self._logo_layer_cache[0] != key:
            halo_rx, halo_ry, plateau, keep = shape
            # no halo on top (its alpha 0, or painted under the waves): the layer is the logo's own rect
            # (and the knockout's reach around it)
            no_glow = under or self._halo.alpha() <= 0
            rx, ry = (lw / 2.0 + knock, lh / 2.0 + knock) if no_glow else (lw * halo_rx, min(lh * halo_ry, h / 2.0))
            area = QRectF(w / 2 - rx, h / 2 - ry, 2 * rx, 2 * ry).intersected(QRectF(0, 0, w, h)).toAlignedRect()
            layer = QPixmap(max(1, int(area.width() * dpr)), max(1, int(area.height() * dpr)))
            layer.setDevicePixelRatio(dpr)
            layer.fill(Qt.transparent)
            p = QPainter(layer)
            p.setRenderHint(QPainter.Antialiasing)
            p.translate(-area.left(), -area.top())
            if not under:
                self._paint_halo(p, w, h, lw, lh)
            if knock > 0:
                p.drawImage(QPointF((w - lw) / 2 - knock, (h - lh) / 2 - knock), self.knockout_image(logo, knock, self._bg))
            p.drawPixmap(QPointF((w - lw) / 2, (h - lh) / 2), logo)
            p.end()
            self._logo_layer_cache = (key, (layer, QPointF(area.topLeft())))
        return self._logo_layer_cache[1]

    @staticmethod
    def knockout_image(logo: QPixmap, reach: int, field: QColor) -> QImage:
        """A thin edge in the field's colour around every stroke of the logo, ``reach`` logical pixels
        wide with a soft outer edge, drawn under the logo and over the waves: a wave line stops just
        short of the lettering instead of running through it. On the light
        masthead the deep lines of the same hue crossing the deep lettering would blur it (on a
        dark field the white wordmark has the contrast by itself). The image is ``reach`` larger than
        the logo on every side and carries the logo's device pixel ratio."""
        dpr = logo.devicePixelRatio()
        img = logo.toImage().convertToFormat(QImage.Format_RGBA8888)
        w, h = img.width(), img.height()
        alpha = np.frombuffer(bytes(img.constBits()), np.uint8).reshape(h, img.bytesPerLine() // 4, 4)[:, :w, 3]
        r = max(1, int(round(reach * dpr)))
        pad = np.zeros((h + 2 * r, w + 2 * r), dtype=np.float32)
        pad[r:r + h, r:r + w] = alpha.astype(np.float32) / 255.0
        out = np.zeros_like(pad)
        # a disc dilation: the strength at a pixel is the most logo within the disc, fading over its
        # outer third so the edge has no hard rim
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                dist = (dx * dx + dy * dy) ** 0.5
                if dist > r:
                    continue
                weight = 1.0 if dist <= r * 0.66 else max(0.0, (r - dist) / (r * 0.34))
                shifted = np.roll(np.roll(pad, dy, axis=0), dx, axis=1) * weight
                np.maximum(out, shifted, out=out)
        rgba = np.zeros((h + 2 * r, w + 2 * r, 4), dtype=np.uint8)
        rgba[:, :, 0], rgba[:, :, 1], rgba[:, :, 2] = field.red(), field.green(), field.blue()
        rgba[:, :, 3] = np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)
        result = QImage(rgba.data, w + 2 * r, h + 2 * r, (w + 2 * r) * 4, QImage.Format_RGBA8888).copy()
        result.setDevicePixelRatio(dpr)
        return result

    def _paint_halo(self, p: QPainter, w: int, h: int, lw: float, lh: float) -> None:
        """The halo under the logo: an elliptical falloff (a circular gradient under a vertical
        squeeze, so it reaches zero at the ellipse's edge in every direction, no rim at the top or
        the bottom of the banner) at full strength out to the theme's plateau, ``keep`` of it half way
        through the fade, and a smooth S curve to nothing at the edge, sampled so the fade has no
        corner anywhere. Kept for a theme that wants a glow: every shipped theme sets the halo's
        alpha to 0 (the readability zone alone carries the wordmark) and then nothing
        is built or painted here."""
        alpha = self._halo.alpha()
        if alpha <= 0:
            return
        halo_rx, halo_ry, plateau, keep = getattr(self, "_halo_shape", (HALO_RX, HALO_RY, HALO_MID_AT, HALO_MID_KEEP))
        rx, ry = lw * halo_rx, min(lh * halo_ry, h / 2.0)
        if rx <= 0 or ry <= 0:
            return
        halo = QRadialGradient(QPointF(0.0, 0.0), rx)
        halo.setColorAt(0.0, self._halo)
        for i in range(1, 9):
            r = plateau + (1.0 - plateau) * i / 8.0
            u = i / 8.0
            ease = 1.0 - (3.0 * u * u - 2.0 * u * u * u)
            share = ease * (1.0 - (1.0 - keep) * min(1.0, 2.0 * u))
            stop = QColor(self._halo)
            stop.setAlpha(int(round(alpha * share)))
            halo.setColorAt(min(1.0, r), stop)
        p.save()
        p.translate(w / 2.0, h / 2.0)
        p.scale(1.0, ry / rx)
        p.setPen(Qt.NoPen)
        p.setBrush(halo)
        p.drawEllipse(QPointF(0.0, 0.0), rx, rx)
        p.restore()

    def _render_frame_now(self, t: float | None = None) -> QImage:
        """One wave layer rendered on the GUI thread: the resting frame before the first loop
        exists, or when a loop could not be rendered. Never a frame of the animation."""
        key = self._loop_key_now()
        w, h, scale, pen, frames = key[:5]
        self._direct_renders += 1
        params = self._motion_params(h, len(self._loop) or frames)
        rows = wave_rows_at(self._t if t is None else t, params, self.IDLE_LEVEL)
        mask = zone_mask(w, h, scale, self.zone(), self._zone_keep, self._zone_plateau)
        return render_wave_layer(w, h, scale, pen, self.path_builder(w).build(rows), self._wave_brush(w), mask)

    def _current_wave_layer(self) -> QImage:
        """The frame for now: the resting frame while the animation is stopped or could not get
        its frames; the cached frame of the loop; the frame on screen when a new render started
        (a frame of the old size, stretched) while the loop is rendered again; and, before the
        first loop exists, the resting frame rendered on the spot, once."""
        if self._at_rest or self._loop_failed:
            return self._resting_layer()
        if self._loop:
            return self._loop[self.frame_index()]    # stretched if the banner changed size since
        if self._still is None:
            self._still = self._resting_layer()
            self._t = self.resting_t()               # the loop starts from the frame on screen
            self._schedule_loop_render()
        return self._still

    def _rise(self) -> float:
        """The vertical scale of the waves for the level: 1.0 at idle, BUSY_RISE at full."""
        span = max(1e-6, 1.0 - self.IDLE_LEVEL)
        return 1.0 + (BUSY_RISE - 1.0) * min(max((self._level - self.IDLE_LEVEL) / span, 0.0), 1.0)

    def _blit_layer(self, p: QPainter, image: QImage, h: int, rise: float, opacity: float = 1.0) -> None:
        dpr = image.devicePixelRatio() or 1.0
        iw, ih = image.width() / dpr, image.height() / dpr
        target = QRectF(self.wave_left(), 0.0, float(self.wave_width()), float(h))
        p.save()
        if opacity < 1.0:
            p.setOpacity(opacity)
        if rise > 1.001:
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.translate(0.0, h / 2.0)
            p.scale(1.0, rise)
            p.translate(0.0, -h / 2.0)
        if abs(iw - target.width()) < 0.5 and abs(ih - h) < 0.5 and abs(dpr - self.devicePixelRatioF()) < 1e-3:
            p.drawImage(target.topLeft(), image)
        else:
            # a frame rendered at another resolution (the budget's) or another size: scaled smoothly
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawImage(target, image)
        p.restore()

    def wave_style(self) -> str:
        """"lines" or "field": the theme's ``banner_style``."""
        return getattr(theme.current(), "banner_style", "field")

    def line_colors(self) -> tuple:
        """The two colours of the lines: the first stop of the theme's wave and the one two thirds
        along, lifted to a least brightness (the stops are drawn dark for the dense field)."""
        stops = [colour for _, colour in (self._wave_stops or WAVE_GRADIENT)]
        out = []
        for colour, least in zip((stops[0], stops[(len(stops) * 2) // 3]), LINE_LIFT):
            c = QColor(colour)
            hue, sat, value, _ = c.getHsv()
            if value < least:
                c.setHsv(hue, sat, least)
            out.append(c)
        return tuple(out)

    def line_points(self, index: int, width: float, height: float, clock: float | None = None) -> list:
        """The points of line ``index`` across ``width`` at ``clock`` seconds (the banner's own time
        by default): pure, so the motion can be read without a screen."""
        xs, ys = self._line_arrays(index, width, height, clock)
        return list(zip(xs.tolist(), ys.tolist()))

    def _line_arrays(self, index: int, width: float, height: float, clock: float | None = None):
        """The x and y of line ``index`` as arrays. The x positions and the envelope depend on the
        width alone and are kept, so a frame costs two sines per line over about 150 points."""
        amplitude, length, speed, phase, _opacity = LINE_WAVES[index]
        t = (self._clock if clock is None else clock) * LINE_PACE
        grid = self.__dict__.get("_line_grid")
        if grid is None or grid[0] != width:
            count = int(max(24, min(260, round(width / LINE_STEP)))) + 1
            u = np.linspace(0.0, 1.0, count)
            grid = (width, u * width, u, np.sin(np.pi * u) ** 1.4)
            self._line_grid = grid
        _, xs, u, envelope = grid
        reach = height * LINE_REACH * amplitude * self._rise()
        angle = u * (math.tau * length)
        level = LINE_LEVELS[index] + LINE_DRIFT * math.sin(t * LINE_DRIFT_SPEEDS[index] + phase * 1.7)
        middle = height * (LINE_MIDDLE + LINE_SPREAD * level * self._rise())
        ys = middle + (0.72 * reach) * envelope * (
            np.sin(angle + (phase + t * speed * 2.2)) + 0.35 * np.sin(angle * 2.3 - t * speed * 1.4))
        # the deepest this line can ever swing at each point: both sines at their peak together
        deepest = (0.72 * reach * 1.35) * envelope
        return xs, self._above_subtitle(xs, ys, middle, width, height, deepest)

    def _above_subtitle(self, xs: np.ndarray, ys: np.ndarray, middle: float, width: float, height: float,
                        deepest: np.ndarray) -> np.ndarray:
        """The lines' downward swing over the logo's width, limited softly so they stop short of the subtitle
        (LINE_FLOOR_GAP above its band): the middle rises by LINE_FLOOR_LIFT and the swing is scaled so its
        deepest possible dip ends at the floor, the line's shape kept. The limit comes in over
        LINE_FLOOR_EASE of the logo's width at both ends; elsewhere the lines are untouched."""
        if abs(width - self.wave_width()) > 0.5 or abs(height - self.height()) > 0.5:
            return ys       # another size than the banner's own: as computed
        rect = self.logo_rect()
        if rect is None:
            return ys
        floor = rect.top() + rect.height() * self._subtitle_top() - LINE_FLOOR_GAP - LINE_PEN / 2.0
        bx = xs + float(self.wave_left())       # the banner's own x
        ease = max(1.0, rect.width() * LINE_FLOOR_EASE)
        inside = np.clip(np.minimum(bx - (rect.left() - ease), (rect.right() + ease) - bx) / ease, 0.0, 1.0)
        weight = inside * inside * (3.0 - 2.0 * inside)
        # the middle rises over the logo, and the swing there is made smaller just enough (both ways, so the line
        # keeps its own shape) that its deepest possible dip ends at the floor: a dip touches it only for a
        # moment and swings back up, nothing is flattened against it
        centre = middle - weight * (height * LINE_FLOOR_LIFT)
        room = np.maximum(1.0, floor - centre)
        deepest = np.maximum(1e-6, deepest)
        fit = (1.0 + (deepest / room) ** 6) ** (-1.0 / 6.0)        # a smooth min(1, room / deepest)
        scale = 1.0 - weight * (1.0 - fit)
        return centre + scale * (ys - middle)

    def _subtitle_top(self) -> float:
        """Where the subtitle's letters start, as a share of the logo's height from its top: read from the logo
        itself (the first row of the last band of ink), so a Font choice that letters it anew is followed. Kept
        per logo picture."""
        logo = self._scaled_logo()
        if logo is None or logo.isNull():
            return LINE_SUBTITLE_TOP
        kept = self.__dict__.get("_subtitle_at")
        if kept is not None and kept[0] == logo.cacheKey():
            return kept[1]
        image = logo.toImage().convertToFormat(QImage.Format_ARGB32)
        w, h = image.width(), image.height()
        at = LINE_SUBTITLE_TOP
        try:
            raw = np.frombuffer(image.constBits(), dtype=np.uint8, count=image.bytesPerLine() * h)
            alpha = raw.reshape(h, image.bytesPerLine())[:, 3:w * 4:4]
            inked = (alpha > 40).sum(axis=1) > 0
            y = h - 1
            while y > 0 and not inked[y]:
                y -= 1
            while y > 0 and inked[y]:
                y -= 1
            if 0 < y < h - 1:
                at = (y + 1) / float(h)
        except Exception:  # noqa: BLE001
            pass                # the measured share of the shipped logo
        self._subtitle_at = (logo.cacheKey(), at)
        return at

    def _paint_lines(self, p: QPainter, w: int, h: int) -> None:
        """The waves as a few thin lines that fade out toward both edges. Standing still (Reduce
        motion, the window in the background) they are simply the lines of the moment they stopped."""
        left, width = float(self.wave_left()), float(self.wave_width())
        first, second = self.line_colors()
        alpha = float(getattr(theme.current(), "banner_wave_alpha", 0.95))
        # the five pens (a gradient that fades out toward both edges, the splash screen's width) are built once
        # per width, theme and opacity, not per frame
        key = (left, width, first.rgba(), second.rgba(), alpha)
        pens = self.__dict__.get("_line_pens")
        if pens is None or pens[0] != key:
            made = []
            for _a, _l, _s, _ph, opacity in LINE_WAVES:
                line = QLinearGradient(left, 0.0, left + width, 0.0)
                edge, mid_a, mid_b, end = QColor(first), QColor(first), QColor(second), QColor(second)
                edge.setAlphaF(0.0)
                mid_a.setAlphaF(min(1.0, opacity * alpha * LINE_LAYER_GAIN))
                mid_b.setAlphaF(min(1.0, opacity * alpha * LINE_LAYER_GAIN))
                end.setAlphaF(0.0)
                line.setColorAt(0.0, edge)
                line.setColorAt(0.3, mid_a)
                line.setColorAt(0.7, mid_b)
                line.setColorAt(1.0, end)
                made.append(QPen(QBrush(line), LINE_PEN))
            pens = (key, made)
            self._line_pens = pens
        p.save()
        p.setRenderHint(QPainter.Antialiasing, True)
        for index, pen in enumerate(pens[1]):
            xs, ys = self._line_arrays(index, width, float(h))
            p.setPen(pen)
            p.drawPolyline(QPolygonF([QPointF(left + x, y) for x, y in zip(xs.tolist(), ys.tolist())]))
        p.restore()

    def _key_picture(self, clock: float) -> QImage:
        """The lines at ``clock``, stroked as always, into a picture of the banner's size (_advance_keys)."""
        ratio = max(1.0, float(self.devicePixelRatioF()))
        w, h = self.width(), self.height()
        image = QImage(max(1, round(w * ratio)), max(1, round(h * ratio)), QImage.Format_ARGB32_Premultiplied)
        image.setDevicePixelRatio(ratio)
        image.fill(Qt.transparent)
        kept = self._clock
        self._clock = clock
        try:
            p = QPainter(image)
            self._paint_lines(p, w, h)
            p.end()
        finally:
            self._clock = kept
        return image

    def _advance_keys(self, load: bool) -> None:
        """The lines are stroked into a picture every LINE_KEY_SPAN of their motion, the next one ahead of the
        clock, and the frames between crossfade the two (_paint_keys). One picture per tick at most. When the
        pictures are no longer wanted (LINE_KEYS_ALWAYS off, off a job), they run to the end of their span and
        the live lines go on from exactly the last one."""
        keys = self._keys
        want = self.isVisible() and (LINE_KEYS_ALWAYS or (load and self._busy_mix >= 1.0))
        span = LINE_KEY_SPAN
        if keys is None:
            if want:
                self._keys = {"c0": self._clock, "a": self._key_picture(self._clock), "c1": self._clock + span,
                              "b": None}
            return
        if keys["b"] is None:
            keys["b"] = self._key_picture(keys["c1"])       # the next tick: no two strokings in one
            return
        if self._clock >= keys["c1"] + span:
            # the clock ran past both pictures (a hold, a stall): start again from where the lines are now
            self._keys = None
            self._advance_keys(load)
            return
        if self._clock >= keys["c1"]:
            if want:
                c0 = keys["c1"]
                self._keys = {"c0": c0, "a": keys["b"], "c1": c0 + span, "b": self._key_picture(c0 + span)}
            else:
                self._keys = None

    def _paint_keys(self, p: QPainter, keys: dict) -> None:
        """A frame between two pictures of the lines: their crossfade at the lines' clock, added up in a
        buffer (so a line seen in both keeps its strength) and laid over the banner."""
        a = min(1.0, max(0.0, (self._clock - keys["c0"]) / max(1e-6, keys["c1"] - keys["c0"])))
        first, second = keys["a"], keys["b"]
        buf = self._key_buf
        if buf is None or buf.size() != first.size():
            buf = QImage(first.size(), QImage.Format_ARGB32_Premultiplied)
            buf.setDevicePixelRatio(first.devicePixelRatio())
            self._key_buf = buf
        buf.fill(Qt.transparent)
        q = QPainter(buf)
        q.setCompositionMode(QPainter.CompositionMode_Plus)
        q.setOpacity(1.0 - a)
        q.drawImage(0, 0, first)
        q.setOpacity(a)
        q.drawImage(0, 0, second)
        q.end()
        p.drawImage(0, 0, buf)

    def _paint_waves(self, p: QPainter, w: int, h: int) -> None:
        """Draw the wave layer for this moment: a cached blit, taller while a job runs; during a
        stop, the frame the banner was on fading into the resting frame."""
        if self.wave_style() == "lines":
            keys = self._keys
            if keys is not None and keys["b"] is not None:
                self._paint_keys(p, keys)
            else:
                self._paint_lines(p, w, h)
            return
        if self._fade is not None:
            progress = self._fade_progress()
            rise = self._fade["rise"] + (1.0 - self._fade["rise"]) * progress
            self._blit_layer(p, self._fade["from"], h, rise)
            self._blit_layer(p, self._resting_layer(), h, rise, opacity=progress)
            return
        self._blit_layer(p, self._current_wave_layer(), h, self._rise())

    def fade_start(self) -> int:
        """Where the masthead starts to dissolve: under the logo's subtitle,
        never higher than ``banner_fade`` of the height allows, so the wordmark and the subtitle
        always stand on the full dark field."""
        h = self.height()
        start = h - int(round(h * getattr(self, "_fade_share", 0.0)))
        rect = self.logo_rect()
        if rect is not None:
            start = max(start, int(rect.bottom()) + theme.pixel(2))
        return min(h, start)

    def fade_height(self) -> int:
        """The height of the masthead's foot that dissolves into the page inside the banner (0 on a
        theme whose field is its page)."""
        if getattr(self, "_fade_share", 0.0) <= 0.0:
            return 0
        return self.height() - self.fade_start()

    def set_fade_tail(self, pixels: int) -> None:
        """How far below the banner the dissolve continues (the window paints that part on the body
        under the banner with ``tail_gradient``): the transition is the banner's foot plus this."""
        pixels = max(0, int(pixels))
        if pixels != getattr(self, "_fade_tail", 0):
            self._fade_tail = pixels
            self._fade_brush = (None, None)
            self.update()

    def fade_tail(self) -> int:
        return getattr(self, "_fade_tail", 0) if self.fade_height() > 0 else 0

    @staticmethod
    def _ease(u: float) -> float:
        u = min(1.0, max(0.0, u))
        return u * u * (3.0 - 2.0 * u)

    def _mixed(self, a: float) -> QColor:
        """The field with the page over it at opacity ``a``: the colour of the dissolve at a point."""
        f, g = self._bg, self._page
        return QColor(round(f.red() + (g.red() - f.red()) * a), round(f.green() + (g.green() - f.green()) * a),
                      round(f.blue() + (g.blue() - f.blue()) * a))

    def tail_gradient(self, top: float = 0.0) -> QLinearGradient | None:
        """The rest of the dissolve under the banner, for the widget below it: from the colour the
        banner's foot ends on to the page, over ``fade_tail`` pixels starting at ``top``."""
        fade, tail = self.fade_height(), self.fade_tail()
        if fade <= 0 or tail <= 0:
            return None
        key = (fade, tail, float(top), self._bg.rgba(), self._page.rgba())
        if self._tail_cache[0] == key:
            return self._tail_cache[1]     # the body repaints often (a layout, the console): one gradient per look
        total = float(fade + tail)
        gradient = QLinearGradient(0.0, float(top), 0.0, float(top + tail))
        for i in range(0, 9):
            v = i / 8.0
            gradient.setColorAt(v, self._mixed(self._ease((fade + v * tail) / total)))
        self._tail_cache = (key, gradient)
        return gradient

    def _paint_fade(self, p: QPainter, w: int, h: int) -> None:
        """The light family's edge: from under the logo's subtitle the masthead melts into the page,
        continuing under the banner (``fade_tail``), on one smoothstep, so the masthead and the
        light body read as one surface with no line between them. Inside the banner two fills: the
        waves and the dots sink into the field by the banner's foot (nothing is cut at the edge),
        and the page rises over the field on the same curve the body below continues. Painted over
        the waves and under the logo, two gradient fills a frame."""
        fade = self.fade_height()
        if fade <= 0:
            return
        tail = self.fade_tail()
        top = h - fade
        total = float(fade + tail)
        key = (h, fade, tail, self._page.rgba(), self._bg.rgba())
        if self._fade_brush[0] != key:
            cover = QLinearGradient(0.0, float(top), 0.0, float(h))
            page = QLinearGradient(0.0, float(top), 0.0, float(h))
            for i in range(0, 9):
                u = i / 8.0
                field = QColor(self._bg)
                field.setAlphaF(self._ease(u) if tail > 0 else 0.0)
                cover.setColorAt(u, field)
                stop = QColor(self._page)
                stop.setAlphaF(self._ease(u * fade / total))
                page.setColorAt(u, stop)
            self._fade_brush = (key, (QBrush(cover), QBrush(page)))
        p.save()
        p.setPen(Qt.NoPen)
        # as the first fill of paintEvent: not antialiased and a pixel past the widget (the clip cuts
        # it). At a fractional display scale the banner can end part way into a device row (119
        # pixels at 125% are 148.75 rows), an antialiased fill would cover that last row only in part,
        # and the page's colour under it would show through as a thin light line across the window
        # between the masthead and the body. The colours are the same.
        p.setRenderHint(QPainter.Antialiasing, False)
        for brush in self._fade_brush[1]:
            p.setBrush(brush)
            p.drawRect(0, top, w, fade + 1)
        p.restore()

    def paintEvent(self, event) -> None:
        started = time.perf_counter()
        w, h = self.width(), self.height()
        p = QPainter(self)
        if self._gpu is not None:
            rest = self._gpu.rest_picture()
            if rest is not None:
                # the view rests while the lines stand still: its last frame, the same pixels
                p.drawImage(QPointF(0, 0), rest)
                p.end()
                return
            # under the graphics card's view (a picture of the window, a moment before the view shows): the same
            # banner, its lines where the view draws them
            kept = self._gpu_paint_state()
            try:
                self._paint_under(p, w, h)
                self._paint_lines(p, w, h)
                self._paint_over(p, w, h)
            finally:
                self._clock, self._level = kept
            p.end()
            return
        self._paint_under(p, w, h)
        self._paint_waves(p, w, h)
        self._paint_over(p, w, h)
        p.end()
        cost = (time.perf_counter() - started) * 1000.0
        self._paint_ms = 0.8 * self._paint_ms + 0.2 * cost
        self._paint_worst = max(self._paint_worst, cost)

    def field_colour(self) -> QColor:
        """The colour every pixel of the banner starts from: the field's, the page's at a foot that dissolves."""
        t = theme.current()
        return QColor(t.bg if self.fade_height() > 0 else t.banner_bg)

    def _paint_under(self, p: QPainter, w: int, h: int) -> None:
        """The field and the dots: what lies under the lines."""
        # every pixel of the banner is painted, first with the field's colour (the page's at a foot
        # that dissolves into it). The layers are whole device pixels: at a fractional display or
        # interface scale they can end one row short of the widget, and that row would show as a black
        # line under the banner, or as leftovers of the window while a new size is settling. The
        # fill is not antialiased and reaches a pixel past the widget (the clip cuts it), so the
        # last, partly covered device row gets the full colour.
        p.setRenderHint(QPainter.Antialiasing, False)
        p.fillRect(self.rect().adjusted(0, 0, 1, 1), self.field_colour())
        p.setRenderHint(QPainter.Antialiasing)
        keep_out = None
        logo = self._scaled_logo()
        logo_size = None
        if logo is not None:
            rect = self.logo_rect()
            # no dots this close to the logo: a margin that follows the UI scale like the logo does
            keep_out = rect.adjusted(-theme.pixel(10), -theme.pixel(8), theme.pixel(10), theme.pixel(8))
            logo_size = (logo.width() / logo.devicePixelRatio(), logo.height() / logo.devicePixelRatio())
        p.drawPixmap(0, 0, self._static_layer(keep_out, logo_size))

    def _paint_over(self, p: QPainter, w: int, h: int) -> None:
        """The masthead's foot, the logo and the theme switch: what lies over the lines."""
        p.setRenderHint(QPainter.Antialiasing)
        self._paint_fade(p, w, h)
        logo = self._scaled_logo()
        if logo is not None:
            layer, origin = self._logo_layer(logo)
            p.drawPixmap(origin, layer)
        self._paint_toggle(p)

    # --- the graphics card banner (banner_gpu) ------------------------------------------------
    def attach_gpu(self) -> bool:
        """Draw the lines with the graphics card from now on, on Qt Quick's render thread (banner_gpu). Called
        behind the splash. False, and the banner as it was, where that cannot run."""
        if self._gpu is not None:
            return True
        if self.wave_style() != "lines":
            return False
        from uvr6.ui.widgets import banner_gpu

        if not banner_gpu.wanted():
            return False
        layer = banner_gpu.GpuLayer(self)
        layer._anchor = (time.perf_counter(), self._clock, 0.0, 0.0, 1e-4)    # standing, where the lines are
        layer._rise = (time.perf_counter(), self._rise(), self._rise(), 1e-4)
        if not layer.load():
            self._gpu_failed = layer.failed or "unknown"
            log.info("the banner's lines stay on the GUI thread: %s", self._gpu_failed)
            layer.close()
            layer.deleteLater()
            return False
        self._gpu = layer
        self._timer.stop()
        self._monitor.stop()
        self._keys = None
        log.info("the banner's lines are drawn by the graphics card (loaded in %.0f ms)", layer.load_ms)
        if self.isVisible():
            layer.on_show()
        self._update_timer()
        return True

    def detach_gpu(self) -> None:
        """Back to the QWidget banner, from where the lines stand (a scene graph error)."""
        gpu = self._gpu
        if gpu is None:
            return
        self._clock = gpu.clock()
        self._ramp = 1.0 if gpu.speed() > 0.5 else 0.0
        self._gpu = None
        gpu.close()
        gpu.deleteLater()
        self._last_tick = 0.0
        self._update_timer()
        super().update()

    def gpu_active(self) -> bool:
        return self._gpu is not None

    def gpu_layer(self):
        return self._gpu

    def gpu_failed(self) -> str:
        return self._gpu_failed

    def update(self, *args) -> None:  # noqa: D401
        """With the graphics card drawing the banner, what changed is painted into its two pictures (once per
        turn of the event loop, and only when they differ); the QWidget beneath it is not repainted."""
        gpu = self.__dict__.get("_gpu")
        if gpu is not None:
            gpu.schedule_layers()
            return
        super().update(*args)

    def _rise_for(self, level: float) -> float:
        span = max(1e-6, 1.0 - self.IDLE_LEVEL)
        return 1.0 + (BUSY_RISE - 1.0) * min(max((level - self.IDLE_LEVEL) / span, 0.0), 1.0)

    def _gpu_paint_state(self) -> tuple:
        """The lines' clock and level set to what the graphics card shows now; returns what to put back."""
        kept = (self._clock, self._level)
        gpu = self._gpu
        if gpu is not None:
            self._clock = gpu.clock()
            rise = gpu.rise()
            self._level = self.IDLE_LEVEL + (rise - 1.0) / (BUSY_RISE - 1.0) * (1.0 - self.IDLE_LEVEL)
        return kept

    def _blank_picture(self) -> QImage:
        ratio = max(1.0, float(self.devicePixelRatioF()))
        image = QImage(max(1, round(self.width() * ratio)), max(1, round(self.height() * ratio)),
                       QImage.Format_ARGB32_Premultiplied)
        image.setDevicePixelRatio(ratio)
        image.fill(Qt.transparent)
        return image

    def layers_key(self) -> tuple:
        """What the two pictures of the graphics card banner depend on."""
        logo = self._scaled_logo()
        t = theme.current()
        return (self.width(), self.height(), round(float(self.devicePixelRatioF()), 3), getattr(t, "name", ""),
                theme.text_scale(), self._logo_font, logo.cacheKey() if logo is not None else 0, self._toggle_hover,
                self._toggle_locked,
                self.hasFocus(), self.fade_tail(), self._bg.rgba(), self._page.rgba(), self._toggle_ink.rgba(),
                self._colour_key(), self.isEnabled())

    def layer_pictures(self) -> tuple:
        """The field and dots, and the foot, logo and switch, as two pictures of the banner's size."""
        w, h = self.width(), self.height()
        under = self._blank_picture()
        p = QPainter(under)
        self._paint_under(p, w, h)
        p.end()
        over = self._blank_picture()
        p = QPainter(over)
        self._paint_over(p, w, h)
        p.end()
        return under, over

    def picture_now(self) -> QImage:
        """The whole banner as it shows now (a theme change lays it over the new look)."""
        w, h = self.width(), self.height()
        image = self._blank_picture()
        p = QPainter(image)
        kept = self._gpu_paint_state()
        try:
            self._paint_under(p, w, h)
            self._paint_lines(p, w, h)
            self._paint_over(p, w, h)
        finally:
            self._clock, self._level = kept
            p.end()
        return image

    def line_values(self) -> dict:
        """The lines' own values for the graphics card: their colours, where they run, the floor over the logo."""
        first, second = self.line_colors()
        values = {"waveLeft": float(self.wave_left()), "waveWidth": float(self.wave_width()),
                  "waveAlpha": float(getattr(theme.current(), "banner_wave_alpha", 0.95)),
                  "colorA": first, "colorB": second, "logoOn": 0.0}
        rect = self.logo_rect()
        if rect is not None:
            floor = rect.top() + rect.height() * self._subtitle_top() - LINE_FLOOR_GAP - LINE_PEN / 2.0
            values.update({"logoLeft": float(rect.left()), "logoRight": float(rect.right()), "floorY": float(floor),
                           "logoOn": 1.0})
        return values


__all__ = ["BannerWidget", "RateController", "WAVE_GRADIENT", "IDLE_FPS", "BUSY_FPS", "MIN_FPS", "FPS_TIERS",
           "LOOP_FRAMES", "MIN_LOOP_FRAMES", "LOOP_SECONDS", "CROSSFADE_MS", "MAX_LOOP_FAILURES", "TOGGLE_TRACK_ALPHA",
           "render_loop", "UserActivity", "user_activity", "stroke_strips", "strip_paths", "STRIP_DEVICE_PX", "wave_rows_at", "resting_index", "frame_time", "zone_mask"]
