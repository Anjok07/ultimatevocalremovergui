"""How a dropdown list or a menu opens: kept inside the window, then a short soft fade.

Qt's own roll (the Windows "slide open combo boxes" setting) draws a list bottom rows first over
several frames with the window showing below it, so Qt's roll and fade are off
(``theme.settle_popup_effects``). Instead a popup is drawn once, whole, at opacity 0, and then
fades in over ``LIST_FADE_MS``.
Only the window's opacity and position change per frame, nothing is painted again.

No list or menu runs past the bottom of the UVR6 window: a list is cut to the
whole rows that fit between its box and the window's bottom edge and scrolls for the rest, as the
model list does in UVR5. A window too short for a list falls back to the screen's bottom edge. A menu, which cannot scroll, is moved up to stay inside.
A dropdown list never opens upward: with little room below it is shorter and
scrolls.

Reduce Motion in the Settings Guide skips the fade and the settle: the popup is simply there.
"""
from __future__ import annotations

import sys

from PySide6.QtCore import QAbstractAnimation, QEasingCurve, QEvent, QObject, QPoint, QRect, QSize, Qt, QTimer
from PySide6.QtGui import QFontMetrics, QGuiApplication
from PySide6.QtWidgets import QAbstractButton, QAbstractItemView, QApplication, QComboBox, QMenu, QProxyStyle, QStyle, QWidget, QWidgetAction

FADE_MS = 170
SETTLE_PX = 0            # no slide: a list fades in where it stands
LIST_FADE_MS = 170       # how long a list, a menu or a panel fades in
LIST_INSTANT = False     # True: every list opens whole on its first frame, as in UVR5
EDGE_MARGIN = 4          # between a popup and the window's edge
MIN_MENU_ROOM = 160      # the least a menu that scrolls is given below its button
MIN_ROWS = 3             # fewer whole rows than this below a box inside the window: the screen's bottom edge instead

_reduce_motion = lambda: False      # noqa: E731, set by install()
_motions: dict[int, "_Motion"] = {}

# --- never a stutter ---------------------------------------------------------------------------
# A motion that cannot keep its frames ends at once on its end state, the way state_fade's
# hover fades do: a frame that comes more than LATE_FRAME_MS after the one before
# ends the motion there, opaque and in place. Two motions cut short within CUT_WINDOW_S rest every
# list fade and drawer slide for SLOW_REST_S: a machine that cannot hold them opens everything at
# once, as UVR5 does, and tries a motion again later. Where the frames come on time nothing changes.
# The first frame is judged too, before anything has moved on the screen: a click whose first frame
# comes more than SLOW_START_MS after it (the list or the drawer took that long to get ready) is
# answered with the end state at once, so a slow machine sees an instant open and not one late jump.
LATE_FRAME_MS = 50.0        # state_fade.FRAME_BUDGET_MS, the same rule
SLOW_START_MS = 100.0       # well above the time a list or the drawer takes to get ready on ordinary hardware
CUTS_TO_REST = 2
CUT_WINDOW_S = 20.0
SLOW_REST_S = 60.0
_cuts: list[float] = []     # when motions were cut short, the last few
_rest_until = 0.0
_started: dict[int, float] = {}     # popup id -> when its open began (before_show), until its first frame

# --- macOS: never an invisible list ----------------------------------------------------------
# A popup is shown at opacity 0 and its fade brings it up. Were the fade ever not to run (on a Mac Qt's
# animation clock stood still while the banner drew nothing, and a list must never be invisible), a plain timer, which needs no animation clock, makes the popup whole
# SHOWN_BY_MS after its open. That is well after every fade has ended, so where the fades run it changes
# nothing. The motions then rest, as after late frames: what opens next is simply there. Windows makes no
# such timer.
SHOWN_GUARD = sys.platform == "darwin"
SHOWN_BY_MS = 600
guard_count = 0                     # how many popups the timer had to make whole (for diagnosis)
_guards: dict[int, QTimer] = {}     # popup id -> its timer, started again at each open
cut_count = 0               # motions cut short since the start
strict_budget = False       # True judges the frames on the offscreen platform too


def _judged() -> bool:
    """Whether frames are judged at all: not on the offscreen platform, where timing says nothing
    about a real screen (state_fade is off there too), unless ``strict_budget`` is set."""
    if strict_budget:
        return True
    app = QApplication.instance()
    return app is not None and app.platformName() != "offscreen"


def frame_late(before: "float | None", now: float) -> bool:
    """Whether the frame at ``now`` came too long after the one at ``before`` (perf_counter seconds)."""
    return before is not None and (now - before) * 1000.0 > LATE_FRAME_MS and _judged()


def start_late(started: "float | None", now: float) -> bool:
    """Whether a motion's first frame at ``now`` came too long after the click at ``started``."""
    return started is not None and (now - started) * 1000.0 > SLOW_START_MS and _judged()


def cut_short(counted: bool = True) -> None:
    """A motion was ended early because a frame came late. The second within CUT_WINDOW_S rests them all.
    ``counted`` False: the first open of a list or a drawer since the start, which builds what it shows
    (icons, rows) and is slower on every machine. It ends early like any other and says nothing
    about the machine."""
    global _rest_until, cut_count
    import time

    now = time.perf_counter()
    cut_count += 1
    if not counted:
        return
    _cuts[:] = [t for t in _cuts if now - t < CUT_WINDOW_S] + [now]
    if len(_cuts) >= CUTS_TO_REST:
        _rest_until = now + SLOW_REST_S
        _cuts.clear()


def _guard_shown(popup: QWidget) -> None:
    """macOS (SHOWN_GUARD): ``popup`` was put at opacity 0 to fade in. Look again SHOWN_BY_MS from now."""
    timer = _guards.get(id(popup))
    if timer is None:
        timer = QTimer(popup)
        timer.setSingleShot(True)
        timer.timeout.connect(lambda p=popup: _shown_by_now(p))
        _guards[id(popup)] = timer
        popup.destroyed.connect(lambda _=None, key=id(popup): _guards.pop(key, None))
    timer.start(SHOWN_BY_MS)


def _shown_by_now(popup: QWidget) -> None:
    """The look of _guard_shown: a popup that is open and still see-through is made whole, in place."""
    global _rest_until, guard_count
    import time

    try:
        if not popup.isVisible() or popup.windowOpacity() >= 1.0:
            return
        motion = _motions.get(id(popup))
        if motion is not None:
            motion.finish()
        else:
            popup.setWindowOpacity(1.0)
    except RuntimeError:
        return
    guard_count += 1
    _rest_until = time.perf_counter() + SLOW_REST_S


def motion_allowed() -> bool:
    """Whether a list may fade and a drawer may slide now: not with Reduce Motion, and not while the
    motions rest after frames came late."""
    import time

    return not _reduce_motion() and time.perf_counter() >= _rest_until


def forget_late_frames() -> None:
    """Forget every late frame and every rest: the state as at the start."""
    global _rest_until, cut_count, guard_count
    _cuts.clear()
    _started.clear()
    _rest_until = 0.0
    globals()["_burst"] = False
    cut_count = 0
    guard_count = 0


def _screen_rect(widget: QWidget) -> QRect:
    point = widget.mapToGlobal(widget.rect().center())
    screen = QGuiApplication.screenAt(point) or widget.screen() or QGuiApplication.primaryScreen()
    return screen.availableGeometry() if screen is not None else QRect(0, 0, 1 << 15, 1 << 15)


def window_bounds(widget: QWidget) -> QRect:
    """The part of the screen a popup of ``widget`` may use: its window's inside, within the screen
    (a maximized window, or one partly off the screen, gives the screen's edge)."""
    screen = _screen_rect(widget)
    top = widget.window()
    # a box inside a popup (BigShifts Passes in the Inference Enhancements panel): the room is the
    # main window the popup belongs to, not the small panel, so its list opens downward over the
    # panel and beyond, to the window's bottom, as any dropdown's does
    while top.windowType() == Qt.Popup and top.parentWidget() is not None:
        top = top.parentWidget().window()
    inside = QRect(top.mapToGlobal(QPoint(0, 0)), top.size())
    bounds = inside.intersected(screen)
    return bounds if bounds.isValid() and not bounds.isEmpty() else screen


# --- screen pixels ------------------------------------------------------------------------------------
# At a scale that is not a whole number (125% on Windows) a box's 1 px edge covers 1.25
# screen pixels and starts part way into one, so it shows as two blended columns, while a list's own
# window always starts on a whole screen pixel. The two edges then miss each other by a fraction of a
# pixel, and the join reads as a small break at each end of the seam.
# The list's frame (_Seam) draws its side
# edges where the box's are, to the fraction, so the box's sides run straight down into the list's.
def _native_x(widget: QWidget) -> "float | None":
    """The screen pixel (a fraction) where ``widget``'s left edge is drawn, on Windows, or None where
    that cannot be known (another platform, the offscreen platform)."""
    if sys.platform != "win32" or QGuiApplication.platformName() != "windows":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        top = widget.window()
        point = wintypes.POINT(0, 0)
        if not ctypes.windll.user32.ClientToScreen(wintypes.HWND(int(top.winId())), ctypes.byref(point)):
            return None
        local = 0 if widget is top else widget.mapTo(top, QPoint(0, 0)).x()
        return point.x + local * top.devicePixelRatioF()
    except Exception:  # noqa: BLE001 - only a finer join is lost
        return None


def _native_width(window: QWidget) -> "int | None":
    """How many screen pixels wide a window's inside is, on Windows (Qt's own width times the scale
    can be a pixel off: each side of the window is rounded on its own)."""
    if _native_x(window) is None:
        return None
    try:
        import ctypes
        from ctypes import wintypes

        rect = wintypes.RECT()
        if not ctypes.windll.user32.GetClientRect(wintypes.HWND(int(window.window().winId())), ctypes.byref(rect)):
            return None
        return rect.right - rect.left
    except Exception:  # noqa: BLE001
        return None


def _native_height(window: QWidget) -> "int | None":
    """How many screen pixels tall a window's inside is, on Windows (as ``_native_width``: Qt's own
    height times the scale can be a pixel off, and the list's last screen row is then not the one Qt
    believes it is, so a far edge placed from Qt's height falls outside the window or a row short
    of its end)."""
    if _native_x(window) is None:
        return None
    try:
        import ctypes
        from ctypes import wintypes

        rect = wintypes.RECT()
        if not ctypes.windll.user32.GetClientRect(wintypes.HWND(int(window.window().winId())), ctypes.byref(rect)):
            return None
        return rect.bottom - rect.top
    except Exception:  # noqa: BLE001
        return None


def _edge_offset(popup: QWidget, owner: QWidget) -> "float | None":
    """Where ``owner``'s left edge falls inside ``popup``, in the popup's own (fractional) pixels."""
    owner_x = _native_x(owner)
    popup_x = _native_x(popup)
    ratio = popup.devicePixelRatioF()
    if owner_x is None or popup_x is None or ratio <= 0 or abs(ratio - owner.devicePixelRatioF()) > 1e-6:
        return None
    return (owner_x - popup_x) / ratio


# --- one step for each refresh of the screen ---------------------------------------------------
# Qt steps a motion every 16 ms and a 60 Hz screen is drawn every 16.66 ms, so in a fade of eleven
# steps two of them fall between the same two refreshes in nearly every other open: one step is never
# seen, the next is twice as large, and the fade comes up unevenly although nothing is late.
# Where Windows says when the screen is refreshed (the compositor's own clock), a list's fade
# takes one step per refresh, each at the same moment within its refresh and well clear of the
# compositor's pass, which ends up to 2 ms after a refresh. The curve and the length of the fade are
# the same. Anywhere else (macOS, the offscreen platform) Qt's own 16 ms steps drive it.
PACE_AFTER_MS = 4.5         # a step is made this long after a refresh at the earliest ...
PACE_BEFORE_MS = 5.0        # ... and this long before the next one at the latest (a timer may come a little late)
PACE_GRACE_MS = 60          # Qt's own clock ends the motion this long after the fade's length, were a paced step to go missing
_dwm_timing = None          # DwmGetCompositionTimingInfo and its record, made once (False: not to be had)


def _refresh_clock() -> "tuple[float, float] | None":
    """(when the screen was or will next be refreshed, on perf_counter's clock, and the time between two
    refreshes, both in seconds) from the Windows compositor, or None where that is not known: another
    platform, the offscreen platform, a compositor that does not answer. Read only, a few microseconds."""
    global _dwm_timing
    if _dwm_timing is False or sys.platform != "win32" or QGuiApplication.platformName() != "windows":
        return None
    try:
        import ctypes

        if _dwm_timing is None:
            class _Timing(ctypes.Structure):        # DWM_TIMING_INFO, of which only the start is read
                _pack_ = 1
                _fields_ = [("cbSize", ctypes.c_uint32), ("rateRefresh", ctypes.c_uint32 * 2),
                            ("qpcRefreshPeriod", ctypes.c_uint64), ("rateCompose", ctypes.c_uint32 * 2),
                            ("qpcVBlank", ctypes.c_uint64), ("rest", ctypes.c_uint8 * 256)]

            ask = ctypes.windll.dwmapi.DwmGetCompositionTimingInfo
            ask.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            ask.restype = ctypes.c_long
            per_second = ctypes.c_int64()
            ctypes.windll.kernel32.QueryPerformanceFrequency(ctypes.byref(per_second))
            _dwm_timing = (ask, _Timing, float(per_second.value))
        ask, record, per_second = _dwm_timing
        info = record()
        info.cbSize = ctypes.sizeof(info)
        if ask(None, ctypes.byref(info)) != 0 or per_second <= 0:
            return None
        period = info.qpcRefreshPeriod / per_second
        if not 0.002 <= period <= 0.05:             # 20 to 500 Hz: anything else is not a screen's rate
            return None
        # perf_counter is the same counter on Windows, in seconds
        return info.qpcVBlank / per_second, period
    except Exception:  # noqa: BLE001 - only the pacing is lost, Qt's own steps drive the fade
        _dwm_timing = False
        return None


# --- the fade and the settle -------------------------------------------------------------------
class _Motion(QAbstractAnimation):
    """The fade and the settle. Its clock starts at its first frame, not at the call: the popup's
    first appearance on the screen takes some 60 ms on Windows, which would otherwise
    swallow the first third of the fade. Qt makes one frame inside
    ``start()``, at opacity 0, and starts its clock only after the list's first paint, two turns of the
    event loop later. The first frame that shows is the first one after that paint."""

    def __init__(self, popup: QWidget):
        super().__init__(popup)
        self.popup = popup
        self.target = QPoint()
        self.offset = 0
        self.lag: int | None = None
        self.last_frame: float | None = None
        self.runs = 0                   # how many times this popup has faded in (its first open builds what it shows)
        self.curve = QEasingCurve(QEasingCurve.OutCubic)
        # one step per refresh of the screen (see _refresh_clock): the timer that makes the steps, how long
        # a step is, when the first one that shows was made, how many have been made. ``paced`` None: Qt's steps
        self.pacer = QTimer(self)
        self.pacer.setSingleShot(True)
        self.pacer.setTimerType(Qt.PreciseTimer)
        self.pacer.timeout.connect(self._paced_step)
        self.paced: float | None = None
        self.pace_from = 0.0
        self.pace_steps = 0
        self.began: float | None = None     # when the open began (before_show), kept to judge the first frame that shows
        self.shown = False
        self.paint_seen = False

    def duration(self) -> int:
        if self.lag is None:
            return LIST_FADE_MS + 1000
        return LIST_FADE_MS + self.lag + (PACE_GRACE_MS if self.paced is not None else 0)

    def updateCurrentTime(self, msecs: int) -> None:  # noqa: N802
        import time

        now = time.perf_counter()
        if self.paced is not None:
            # the steps are made once per refresh (_paced_step): Qt's own clock only keeps the motion running.
            # Were a paced step to go missing, the motion still ends, opaque and in place
            if msecs - self.lag >= LIST_FADE_MS + PACE_GRACE_MS:
                self.pacer.stop()
                self._step(1.0)
            return
        first = self.lag is None
        if first:
            self.lag = msecs
            self.began = _started.pop(id(self.popup), None)
            if start_late(self.began, now):
                # the list took long to get ready: it is simply there, nothing has moved yet
                cut_short(self.runs > 1)
                self.lag = msecs - LIST_FADE_MS
        elif msecs - self.lag < LIST_FADE_MS and (frame_late(self.last_frame, now) if self.shown
                                                  else start_late(self.began, now)):
            # a frame came late: the fade ends here, opaque and in place (never a stutter). The clock is
            # moved so that this frame is the last one: the progress below is 1 and Qt ends the motion.
            # The first frame that shows is judged against the click (SLOW_START_MS), as the rule says, and
            # not against the frame Qt makes inside start(): that one is at opacity 0, nothing has moved
            # on the screen yet, and with a real click the list's first paint lies between the two,
            # which on a slow machine takes close to LATE_FRAME_MS by itself
            cut_short(self.runs > 1)
            self.lag = msecs - LIST_FADE_MS
        self.last_frame = now
        if not first:
            shown, self.shown = self.shown, True
            if not shown and msecs - self.lag < LIST_FADE_MS and self._pace(now):
                return      # the first frame after the list's first paint: from here one step per refresh
        progress = min(1.0, max(0.0, (msecs - self.lag) / LIST_FADE_MS))
        self._step(self.curve.valueForProgress(progress))

    def first_paint(self) -> None:
        """The list has just been painted and put on the screen for the first time in this open (_painted).
        The fade starts here, where the refreshes are known, and does not wait for Qt's next 16 ms tick,
        so the first frame that shows comes a refresh sooner after the click. Without
        this call (a menu, another platform) Qt's first tick starts it."""
        import time

        self.paint_seen = True
        if self.state() != QAbstractAnimation.Running or self.lag is None or self.shown or self.paced is not None:
            return
        now = time.perf_counter()
        if start_late(self.began, now):
            return              # too long after the click: Qt's next tick ends it at once (updateCurrentTime)
        if self._pace(now):
            self.shown = True
            self.last_frame = now

    def _pace(self, now: float) -> bool:
        """Take the fade's steps from here on once per refresh of the screen, where the refreshes are
        known. The first step is made now when now is well inside a refresh, or a few milliseconds on
        (never right at a refresh, where the compositor is at work and a step may fall on either side)."""
        clock = _refresh_clock()
        if clock is None:
            return False
        refresh, period = clock
        # a screen faster than 60 Hz: a step every second, third ... refresh, some 16 ms apart
        self.paced = period * max(1, round(0.016 / period))
        since = (now - refresh) % period
        wait = 0.0
        if since < PACE_AFTER_MS / 1000.0:
            wait = PACE_AFTER_MS / 1000.0 - since
        elif since > period - PACE_BEFORE_MS / 1000.0:
            wait = period - since + PACE_AFTER_MS / 1000.0
        self.pace_from = now + wait
        if wait > 0.0005:
            self.pacer.start(max(1, round(wait * 1000.0)))
        else:
            self._paced_step()
        return True

    def _paced_step(self) -> None:
        """One step of the fade, made once per refresh. The step's size comes from the count of refreshes
        since the first one, so every refresh gets its own evenly spaced step, and a timer that came late
        skips ahead by the time that went by: the fade is never longer than ``LIST_FADE_MS``."""
        import time

        if self.paced is None or self.state() != QAbstractAnimation.Running:
            return
        now = time.perf_counter()
        step = self.paced
        due = self.pace_from + self.pace_steps * step
        if now < due - 0.001:
            # the timer came early (by up to 2 ms, and a step made that early falls into the refresh
            # before its own): the rest is waited out
            self.pacer.start(max(1, round((due - now) * 1000.0)))
            return
        count = max(self.pace_steps + 1, round((now - self.pace_from) / step) + 1)
        progress = min(1.0, count * step * 1000.0 / LIST_FADE_MS)
        if progress < 1.0 and self.pace_steps and frame_late(self.last_frame, now):
            # a step came late: the fade ends here, opaque and in place (never a stutter), as in Qt's steps
            cut_short(self.runs > 1)
            progress = 1.0
        self.pace_steps = count
        self.last_frame = now
        self._step(self.curve.valueForProgress(progress))
        if progress >= 1.0:
            self.stop()
            return
        self.pacer.start(max(1, round((self.pace_from + count * step - time.perf_counter()) * 1000.0)))

    def updateState(self, new, old) -> None:  # noqa: N802
        if new == QAbstractAnimation.Stopped:
            self.pacer.stop()           # a close or a reopen in the middle, or the end

    def _step(self, value: float) -> None:
        popup = self.popup
        # Qt keeps a window's opacity in 8 bits: an eased value a hair under 1 (0.9999) is kept as 254 of
        # 255, which would leave a list a shade see-through at the end of its fade. The last steps are opaque
        popup.setWindowOpacity(1.0 if value >= 0.996 else value)
        if self.offset:
            popup.move(self.target.x(), self.target.y() + round(self.offset * (1.0 - value)))

    def run(self, offset: int) -> None:
        self.stop()
        self.target = self.popup.pos()
        self.offset = offset
        self.lag = None
        self.last_frame = None
        self.paced = None
        self.pace_steps = 0
        self.shown = False              # the first frame that shows has been made
        self.paint_seen = False         # the list's first paint of this open has been seen (_painted)
        self.runs += 1
        self._step(0.0)
        self.start()

    def finish(self) -> None:
        """Stop where it is going: opaque, in place (a close or a reopen in the middle)."""
        if self.state() != QAbstractAnimation.Stopped:
            self.stop()
            self.popup.move(self.target)
        self.popup.setWindowOpacity(1.0)


def _motion(popup: QWidget) -> _Motion:
    motion = _motions.get(id(popup))
    if motion is None:
        motion = _Motion(popup)
        _motions[id(popup)] = motion
        popup.destroyed.connect(lambda _=None, key=id(popup): _motions.pop(key, None))
    return motion


def round_window(popup: QWidget) -> bool:
    """No sharp corners: an open list or a hanging panel rounds its corners away from its box, the stylesheet's
    radius (the joined side stays square, ``popup_side``). The list is a window of its own, so its window
    is made with clear corners, before it is first shown, or the arc would sit on a square of the list's
    colour, and without the system's square drop shadow. True when it was
    set here. Menus are made so by round_popups."""
    if isinstance(popup, QMenu) or popup.testAttribute(Qt.WA_TranslucentBackground) or popup.isVisible():
        return False
    if not (popup.inherits("QComboBoxPrivateContainer") or popup.property("role") == "popup"):
        return False
    popup.setAttribute(Qt.WA_TranslucentBackground, True)
    # a clear window is not filled behind the panel: the stylesheet paints its rounded surface itself
    # (a list's view paints its own)
    popup.setAttribute(Qt.WA_StyledBackground, True)
    # setWindowFlags with the whole set: PySide6 6.11 leaves setWindowFlag(this flag, True) without effect
    popup.setWindowFlags(popup.windowFlags() | Qt.NoDropShadowWindowHint | Qt.FramelessWindowHint)
    return True


def rounded(popup: QWidget) -> bool:
    """Whether ``popup``'s far corners are rounded (its window has clear corners)."""
    try:
        return popup.testAttribute(Qt.WA_TranslucentBackground)
    except RuntimeError:
        return False


def before_show(popup: QWidget) -> None:
    """Called before the popup's window is shown: it comes up invisible, to fade in."""
    round_window(popup)
    motion = _motions.get(id(popup))
    if motion is not None and motion.state() != QAbstractAnimation.Stopped:
        motion.stop()
    if _reduce_motion():
        return
    import time

    now = time.perf_counter()
    _started[id(popup)] = now
    # A list is first seen 2 to 3 refreshes after its click and needs LIST_FADE_MS to fade in, so
    # under fast clicks each open would be shut again at whatever faintness it had reached: a flicker
    # of unequal faint lists, which no pacing can smooth. A list opened again within
    # QUICK_REOPEN_MS of a list being shut is therefore simply there, whole, on its first paint, every time
    # the same. After a pause the fade is back. The first open of a burst still fades.
    _at_once.discard(id(popup))
    if popup.inherits("QComboBoxPrivateContainer"):
        # Steady clicking can open a list on both sides of QUICK_REOPEN_MS after each shut, which
        # would mix whole and faded opens. Once a burst of clicks has begun, every open of it is
        # whole at once, until the lists have been left alone for BURST_CALM_MS. Then the fade is back.
        global _burst, _last_open
        _last_open = now
        since = (now - _last_shut) * 1000.0
        _burst = since < (BURST_CALM_MS if _burst else QUICK_REOPEN_MS)
        if _burst:
            _at_once.add(id(popup))
    # at opacity 0 to fade in, or simply there while the motions rest (frames came late)
    see_through = motion_allowed() and not LIST_INSTANT and id(popup) not in _at_once
    popup.setWindowOpacity(0.0 if see_through else 1.0)
    if see_through and SHOWN_GUARD:
        _guard_shown(popup)         # macOS: whole at the latest SHOWN_BY_MS from now, whatever the fade does


def fade_in(popup: QWidget, downward: bool = True, settle: bool = True) -> None:
    """Fade the shown popup in, settling toward where it opened from (down for a list below its box).
    Without ``settle`` it only fades, in place."""
    if LIST_INSTANT or not motion_allowed() or id(popup) in _at_once:
        _at_once.discard(id(popup))
        popup.setWindowOpacity(1.0)
        return
    _motion(popup).run(0 if not settle else -SETTLE_PX if downward else SETTLE_PX)


QUICK_REOPEN_MS = 300.0     # a list opened this soon after one was shut opens whole at once (see before_show)
BURST_CALM_MS = 900.0       # a burst of clicks ends once a list is opened this long after one was shut
_burst = False              # a burst of clicks on the lists is under way: every open of it is whole at once
_last_shut = 0.0            # when a dropdown list was last shut (perf_counter)
_last_open = 0.0            # when a dropdown list was last opened (perf_counter)
_at_once: set[int] = set()  # the lists (popup ids) whose open now under way is without a fade


def _list_shut() -> None:
    global _last_shut, _burst
    import time

    _last_shut = time.perf_counter()
    if (_last_shut - _last_open) * 1000.0 > BURST_CALM_MS:
        _burst = False          # it stood open for a while: that was no click of a burst


def _painted(popup: QWidget) -> None:
    """A dropdown list's window has been painted (_SideWatcher). The first paint of an open starts its fade,
    once the paint is on the screen (a turn of the event loop later): _Motion.first_paint."""
    motion = _motions.get(id(popup))
    if motion is not None and not motion.paint_seen and motion.state() == QAbstractAnimation.Running:
        motion.paint_seen = True
        QTimer.singleShot(0, motion, motion.first_paint)


def settle_now(popup: QWidget) -> None:
    """A close in the middle of the fade: the window is left opaque and in place for its next open."""
    if popup.inherits("QComboBoxPrivateContainer"):
        _list_shut()
    motion = _motions.get(id(popup))
    if motion is not None:
        motion.finish()
    else:
        popup.setWindowOpacity(1.0)


def is_moving(popup: QWidget) -> bool:
    motion = _motions.get(id(popup))
    return motion is not None and motion.state() == QAbstractAnimation.Running


# --- a dropdown list ------------------------------------------------------------------------------
def _row_heights(view, start: int):
    model = view.model()
    column = view.modelColumn() if hasattr(view, "modelColumn") else 0
    for row in range(start, model.rowCount()):
        if view.isRowHidden(row) if hasattr(view, "isRowHidden") else False:
            continue
        height = view.visualRect(model.index(row, column)).height()
        if height <= 0:
            height = view.sizeHintForRow(row)
        yield max(1, height)


def _whole_rows_height(view, start: int, room: int, most: int = 1 << 30) -> int:
    """The height of the whole rows from ``start`` that fit in ``room`` (at least one row), at
    most ``most`` rows."""
    used = 0
    for count, height in enumerate(_row_heights(view, start)):
        if count >= most or (used and used + height > room):
            break
        used += height
    return used


class _SideWatcher(QObject):
    """Clears a box's side mark when its list hides by any path (a click outside, Escape, a
    choice), not only through hidePopup."""

    def __init__(self, combo: QComboBox):
        super().__init__(combo)
        self.combo = combo

    @classmethod
    def watch(cls, combo: QComboBox) -> None:
        container = combo.view().window()
        if container.property("popup_side_watched"):
            return
        container.setProperty("popup_side_watched", True)
        container.installEventFilter(cls(combo))

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        kind = event.type()
        if kind == QEvent.Hide:
            _list_shut()                # by any path: the next open within QUICK_REOPEN_MS is without a fade
            mark_side(self.combo, None)
        elif kind == QEvent.Paint:
            _painted(obj)               # the first paint of an open starts its fade
        return False


def mark_side(combo: QComboBox, side: str | None) -> None:
    """The side of ``combo`` its open list is on ("below", "above", or None when shut): the
    stylesheet squares the box's corners on that side so the box and the list read as one block."""
    if combo.property("popup_side") == side:
        return
    if side is not None:
        _SideWatcher.watch(combo)
    for widget in (combo, combo.view()):
        widget.setProperty("popup_side", side)
        style = widget.style()
        style.unpolish(widget)
        style.polish(widget)
        QWidget.update(widget)      # the list view's own update() needs an index on some PySide6 versions


SEAM_STRENGTH = 0.375    # how much of the theme's border grey the seam line keeps over the box's colour
# The light family takes the same strength. Its border grey stands further from its white boxes, so the line reads
# a little stronger there: about 10 CIE lightness steps off the box against 3.5 to 4.9 in the dark
# and colour themes. One number per family, should they need to differ.
SEAM_STRENGTH_LIGHT = SEAM_STRENGTH
# the dark family's line: this part of the faint text grey over the box's colour (about 10 lightness
# steps off the list, as the light family's line)
SEAM_STRENGTH_DARK = 0.27


def seam_strength(chosen=None) -> float:
    from uvr6.ui import theme

    t = chosen or theme.current()
    return SEAM_STRENGTH if t.is_dark else SEAM_STRENGTH_LIGHT


def seam_color(chosen=None) -> str:
    """The colour of the thin line between a box or button and its open list. The line is
    faint: the theme's
    border grey, a part of it over the surface it lies on (``SEAM_STRENGTH``), a hairline just off the list's
    own colour that never reads as an edge. Never the accent. With High contrast outlines on it
    keeps the whole outline colour, as every other line does."""
    from uvr6.ui import theme

    t = chosen or theme.current()
    if chosen is None and theme.strong_outlines():
        return t.border
    if t.is_dark:
        # The dark
        # family's border grey sits too close to its boxes: a part of it is 3.5 to 4.9 CIE
        # lightness steps off the list, which a screen may not show. The line leans on the
        # faint text grey for the same step the light family gets, about 10.
        return theme._mix(t.text_faint, t.bg_raised, SEAM_STRENGTH_DARK)
    return theme._mix(t.border, t.bg_raised, seam_strength(t))


class _Seam(QWidget):
    """A strip in the box's own colour over the list's edge where it meets its box, with a thin grey
    line in place of the edge, up to the box's width, for every dropdown. Box and list then read as one control with a soft separation. Past the box's
    right edge (a list wider than its box) the list keeps its edge. A child of the list's window, so
    it fades and settles with it and costs no repaint per frame."""

    # the class's own defaults: a seam painted before its __init__ has run to the end (Qt can paint a
    # child while its window is being pictured as it is created) draws the plain strip
    at_top = True
    frame = None

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("popup_seam")
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.NoFocus)
        self.at_top = True              # the list opens below its box: the line is the strip's top row
        # the whole frame mode (see _Frame): None draws the plain strip over the list's edge
        self.frame: "_Frame | None" = None

    def paintEvent(self, event) -> None:  # noqa: N802
        from PySide6.QtGui import QColor, QPainter

        from uvr6.ui import theme

        if self.frame is not None:
            self.frame.paint(self)
            return
        t = theme.current()
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(t.bg_raised))
        # a thin, faint grey line where the edge was: the border grey blended into the
        # box's colour, never the accent
        line = 0 if self.at_top else self.height() - 1
        painter.fillRect(0, line, self.width(), 1, QColor(seam_color()))
        painter.end()


OWNER_EDGE = 1       # a box's or a button's edge, in pixels (the stylesheet's "1px solid" on fields and buttons)


class _Frame:
    """The seam and the list's side edges where it hangs from its box, in screen pixels.

    At a scale that is not a whole number Qt draws a box's 1 px edge over one or two screen pixels,
    blended differently with each position. Rather than imitate that, the frame copies the box's own
    edge pixels, read from its window (``row``, one screen row across the window at the box's middle),
    into the list's side columns all the way down, so the box's sides run straight on into the
    list's. Between them it draws the grey line across the box, and at the list's far end its own
    edge. The list's own side edges under these columns are covered. A side where the list does not
    end with its box (a menu wider than its button) keeps the list's own edge there.

    ``box_left`` and ``box_right`` are the box's left and right ends in the window's screen columns
    (fractions). Where the list's window is on the screen is measured at each paint: Qt may still
    move a menu after it was placed."""

    def __init__(self, popup: QWidget, owner: QWidget, row, box_left: float, box_right: float, ratio: float,
                 downward: bool):
        self.popup = popup
        self.owner = owner
        self.row = row
        self.window_left = box_left
        self.window_right = box_right
        self.ratio = ratio
        self.downward = downward
        self.measure()

    def measure(self) -> None:
        """Where the box's edges fall in the list's own screen columns, from where both windows are."""
        import math

        top = self.owner.window()
        top_x, popup_x = _native_x(top), _native_x(self.popup)
        if top_x is not None and popup_x is not None:
            self.shift = round(popup_x - top_x)
        else:                           # no screen pixels to read: Qt's own positions
            self.shift = round((self.popup.mapToGlobal(QPoint(0, 0)).x() - top.mapToGlobal(QPoint(0, 0)).x()) * self.ratio)
        self.columns = _native_width(self.popup) or round(self.popup.width() * self.ratio)
        edge = OWNER_EDGE * self.ratio
        self.left_first = math.floor(self.window_left + 1e-6) - self.shift
        self.left_last = math.ceil(self.window_left + edge - 1e-6) - 1 - self.shift
        self.right_first = math.floor(self.window_right - edge + 1e-6) - self.shift
        self.right_last = math.ceil(self.window_right - 1e-6) - 1 - self.shift

    def joined_left(self) -> bool:
        """The list starts on or a few screen pixels before the box's left edge."""
        return 0 <= self.left_first <= 4 and self.left_last >= self.left_first

    def joined_right(self, popup_width: int = 0) -> bool:
        """The list ends on or a few screen pixels past the box's right edge (it is not wider)."""
        return 0 <= self.columns - 1 - self.right_last <= 4 and self.right_last >= self.right_first

    def usable(self) -> bool:
        return self.joined_left() or self.joined_right()

    def _copied(self, column: int):
        from PySide6.QtGui import QColor

        x = max(0, min(self.row.width() - 1, column + self.shift))
        return QColor(self.row.pixel(x, 0))

    def paint(self, seam: QWidget) -> None:
        import math

        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QColor, QImage, QPainter

        from uvr6.ui import theme

        self.measure()
        t = theme.current()
        r = self.ratio
        W, H = self.popup.width(), seam.height()
        # the list's true extent in screen rows (the window's own, where it can be read): everything
        # below is placed from it, so the far edge is the window's last screen row, exactly
        native_rows = _native_height(self.popup)
        if native_rows:
            below_top = native_rows - round(seam.y() * r)
            if below_top > 0:
                H = below_top / r
        columns = self.columns
        own = math.ceil(1 * r - 1e-6)                       # the list's own 1px edge, in screen columns
        # the popup's own surface: an open list wears the control fill (borderless controls),
        # a menu or a panel the raised surface
        inside = QColor(theme.control_fill(t) if self.popup.inherits("QComboBoxPrivateContainer") else t.bg_raised)
        edge = QColor(popup_edge_color())
        grey = QColor(seam_color())
        line_y = 0 if self.downward else H - 1
        far_y = H - 1 if self.downward else 0
        # a rounded list (round_window): the far corners are the stylesheet's arcs, so the copied side
        # columns stop short of them and the far edge runs between them (``cut``: screen pixels)
        cut = math.ceil(t.radius * r - 1e-6) if rounded(self.popup) else 0
        side_top, side_height = (0.0, max(0.0, H - cut / r)) if self.downward else (cut / r, max(0.0, H - cut / r))
        # (first column, last column, the box's edge columns, the side) of each side the frame draws
        sides = []
        if self.joined_left():
            sides.append((0, max(self.left_last, own - 1), self.left_first, self.left_last, "left"))
        if self.joined_right():
            sides.append((min(self.right_first, columns - own), columns - 1, self.right_first, self.right_last, "right"))
        left_side = next((s for s in sides if s[4] == "left"), None)
        right_side = next((s for s in sides if s[4] == "right"), None)
        # across the inside of the box: the box's colour over the list's own top edge, then the grey line
        middle_first = left_side[1] + 1 if left_side else max(own, self.left_last + 1)
        middle_end = right_side[0] if right_side else min(columns - own, self.right_first)
        painter = QPainter(seam)
        if middle_end > middle_first:
            x0, x1 = middle_first / r, middle_end / r
            painter.fillRect(QRectF(x0, 0 if self.downward else H - 2, x1 - x0, 2), inside)
            painter.fillRect(QRectF(x0, line_y, x1 - x0, 1), grey)
        for first, last, edge_first, edge_last, side in sides:
            count = last - first + 1
            if count <= 0:
                continue
            image = QImage(count, 1, QImage.Format_RGB32)
            for i in range(count):
                column = first + i
                outside_edge = column < edge_first if side == "left" else column > edge_last
                copied = edge_first <= column <= edge_last or outside_edge
                image.setPixelColor(i, 0, self._copied(column) if copied else inside)
            image.setDevicePixelRatio(r)
            painter.drawImage(QRectF(first / r, side_top, count / r, side_height), image)
            # the grey line and the far end's edge, inside the box's edges only
            inner_first, inner_last = (edge_last + 1, last) if side == "left" else (first, edge_first - 1)
            if inner_last >= inner_first:
                span = QRectF(inner_first / r, 0, (inner_last - inner_first + 1) / r, H)
                painter.save()
                painter.setClipRect(span)
                painter.fillRect(QRectF(span.left(), line_y, span.width(), 1), grey)
                painter.restore()
        # the far end's edge on whole screen rows, from one side's edge to the other's: at 125 % a
        # 1 px edge would otherwise be two faint rows against the solid side columns, a break at
        # each corner
        rows = max(1, math.ceil(H * r - 1e-6))     # every screen row the list covers, the part one included
        weight = max(1, round(r))       # the list's own 1 px edge in whole screen rows
        touched = max(0, math.floor((H - 1) * r)) if self.downward else 0
        band_first, band_last = (touched, rows - 1) if self.downward else (0, max(weight, math.ceil(r)) - 1)
        edge_first, edge_last = (rows - weight, rows - 1) if self.downward else (0, weight - 1)
        # a side not joined to its box keeps the list's own edge column, which reaches the corner itself
        across_first = max((left_side[3] + 1) if left_side else own, cut)
        across_last = min((right_side[2] - 1) if right_side else columns - 1 - own, columns - 1 - cut)
        if across_last >= across_first:
            x0, x1 = across_first / r, (across_last + 1) / r
            painter.fillRect(QRectF(x0, band_first / r, x1 - x0, (band_last - band_first + 1) / r), inside)
        # the edge rows reach the side's first edge column, so the corner closes (at 125 % the box's
        # edge is one solid and one blended column, and the row has to reach the solid one)
        line_first = max((left_side[2] + 1) if left_side else own, cut)
        line_last = min((right_side[3] - 1) if right_side else columns - 1 - own, columns - 1 - cut)
        if line_last >= line_first:
            x0, x1 = line_first / r, (line_last + 1) / r
            painter.fillRect(QRectF(x0, edge_first / r, x1 - x0, (edge_last - edge_first + 1) / r), edge)
        if cut > 0:
            self._round_far_corners(painter, rows, weight, columns, left_side, right_side, edge, cut, r)
            # a side where the list passes its box (the model list is wider than its box): no box edge
            # to copy there, the frame draws the list's own edge and rounds the corner beside the box
            if left_side is None and right_side is not None:
                self._free_side(painter, "left", rows, weight, own, columns, edge, grey, inside, cut, r)
            if right_side is None and left_side is not None:
                self._free_side(painter, "right", rows, weight, own, columns, edge, grey, inside, cut, r)
        painter.end()

    def _free_side(self, painter, side: str, rows: int, weight: int, own: int, columns: int, edge, grey,
                   inside, cut: int, r: float) -> None:
        """The side of a list that passes its box (the model list is wider than its box). Two
        things only, the list's own edge is left as the stylesheet draws it:

        - the corner beside the box is rounded as the far ones are, clear outside its arc;
        - the box's own edge columns end in the list's edge row as the box shows them, so the
          list's edge does not run a screen pixel over the box."""
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QPainter, QPainterPath

        right = side == "right"
        first, last = (self.right_first, self.right_last) if right else (self.left_first, self.left_last)
        box_end = self._solid_column(first, last)           # the box's solid edge column
        if not (0 <= box_end < columns - 2 * cut - 2 if right else 2 * cut + 2 < box_end < columns):
            return
        near_top = 0 if self.downward else rows - cut       # the corner's square, beside the box
        near_edge = 0 if self.downward else rows - weight   # the list's edge rows on the box's side
        pad_top = 0 if self.downward else rows - own
        painter.save()
        painter.scale(1.0 / r, 1.0 / r)                     # screen pixels
        painter.setPen(Qt.NoPen)
        # the box's edge columns, and what lies between the solid one and the list's inside
        inner_columns = range(first, box_end) if right else range(box_end + 1, last + 1)
        for column in inner_columns:
            painter.fillRect(QRectF(column, pad_top, 1, own), inside)
            painter.fillRect(QRectF(column, near_edge, 1, weight), self._copied(column))
        # the list's own edge from the box's end to the corner, on whole screen rows: the same rows the
        # grey line across the box lies on. At a scale that is not a whole number the stylesheet draws a
        # 1 px edge as a solid row and a faint one under it, so past the box the line would stand a faint row
        # lower than the grey line it continues. The far edge is drawn on whole rows for the same reason
        if own > weight:
            # from the box's own solid column on, so no faint row is left under the line
            run_first, run_end = (box_end, columns - cut) if right else (cut, box_end + 1)
            if run_end > run_first:
                painter.fillRect(QRectF(run_first, pad_top, run_end - run_first, own), inside)
                painter.fillRect(QRectF(run_first, near_edge, run_end - run_first, weight), edge)
        # the corner: the square one's own edge taken away, clear outside the arc, the arc in the edge colour
        tall = 4 * cut
        left = columns - tall if right else 0
        top = 0 if self.downward else rows - tall
        outer = QPainterPath()
        outer.addRoundedRect(QRectF(left, top, tall, tall), cut, cut)
        inner = QPainterPath()
        inner.addRoundedRect(QRectF(left + weight, top + weight, tall - 2 * weight, tall - 2 * weight),
                             max(0.0, cut - weight), max(0.0, cut - weight))
        corner = QPainterPath()
        corner.addRect(QRectF(columns - cut if right else 0, near_top, cut, cut))
        old_edge = QPainterPath()
        old_edge.addRect(QRectF(columns - cut if right else 0, pad_top, cut, own))
        old_edge.addRect(QRectF(columns - own if right else 0, near_top, own, cut))
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillPath(old_edge.intersected(inner), inside)
        painter.setCompositionMode(QPainter.CompositionMode_Clear)
        painter.fillPath(corner.subtracted(outer), Qt.black)
        painter.setCompositionMode(QPainter.CompositionMode_SourceOver)
        painter.fillPath(corner.intersected(outer.subtracted(inner)), edge)
        painter.restore()

    def _solid_column(self, first: int, last: int) -> int:
        """Of the box's edge columns ``first``..``last`` (copied from the screen), the one that stands out
        most from the columns beside the edge: the solid one of a blended pair."""
        if last <= first:
            return first
        outside, inside = self._copied(first - 1), self._copied(last + 1)

        def stands_out(column: int) -> int:
            c = self._copied(column)
            return min(abs(c.red() - o.red()) + abs(c.green() - o.green()) + abs(c.blue() - o.blue())
                       for o in (outside, inside))

        return max(range(first, last + 1), key=stands_out)

    def _round_far_corners(self, painter, rows: int, weight: int, columns: int, left_side, right_side, edge,
                           cut: int, r: float) -> None:
        """The far corners of a rounded list, drawn here on the same screen pixel grid as the side columns
        and the far edge (the list's own arc, blended over two rows at 125 percent, would not meet
        the solid rows of the frame). Outside the arc is cleared (the window's corners are
        clear), so nothing pokes past the curve, a highlighted last row included; the arc is the list's edge
        colour, ``weight`` screen pixels thick."""
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QPainter, QPainterPath

        # the list's outer edge column on each side: the box's edge as the screen shows it. At 125 % that
        # edge is two screen columns, a faint one and a solid one, and the arc must start on the solid one
        # (started on the faint one, the corner bulges a pixel outside the side edge)
        x0 = self._solid_column(left_side[2], left_side[3]) if left_side else 0
        x1 = (self._solid_column(right_side[2], right_side[3]) + 1) if right_side else columns
        if x1 - x0 < 2 * cut + 2:
            return
        tall = 4 * cut
        top = rows - tall if self.downward else 0
        outer = QPainterPath()
        outer.addRoundedRect(QRectF(x0, top, x1 - x0, tall), cut, cut)
        inner = QPainterPath()
        inner.addRoundedRect(QRectF(x0 + weight, top + weight, x1 - x0 - 2 * weight, tall - 2 * weight),
                             max(0.0, cut - weight), max(0.0, cut - weight))
        far = rows - cut if self.downward else 0
        corners = QPainterPath()
        corners.addRect(QRectF(0, far, x0 + cut, cut))
        corners.addRect(QRectF(x1 - cut, far, columns - (x1 - cut), cut))
        painter.save()
        painter.scale(1.0 / r, 1.0 / r)                     # screen pixels
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(Qt.NoPen)
        painter.setCompositionMode(QPainter.CompositionMode_Clear)
        painter.fillPath(corners.subtracted(inner), Qt.black)
        painter.setCompositionMode(QPainter.CompositionMode_SourceOver)
        painter.fillPath(corners.intersected(outer.subtracted(inner)), edge)
        painter.restore()


def popup_edge_color() -> str:
    """The open list's and its box's edge colour (theme.stylesheet's popup_edge_color)."""
    from uvr6.ui import theme

    t = theme.current()
    return theme._mix(t.accent_bright, t.bg_raised, theme.POPUP_EDGE_STRENGTH)


LAST_FRAME_SKIP = ""        # why the last list got no frame (for diagnosis)


def _no_frame(reason: str) -> None:
    global LAST_FRAME_SKIP
    LAST_FRAME_SKIP = reason
    return None


def _make_frame(popup: QWidget, owner: QWidget, downward: bool) -> "_Frame | None":
    """The frame of ``popup`` hanging from ``owner``, or None when the two cannot be lined up."""
    top = owner.window()
    ratio = popup.devicePixelRatioF() or 1.0
    if abs(ratio - (top.devicePixelRatioF() or 1.0)) > 1e-6:
        return _no_frame("another screen")       # a list on another screen than its box's window
    if not owner.isVisible() or owner.visibleRegion().isEmpty():
        return _no_frame("box out of sight")     # scrolled away: nothing to line up with
    corner = owner.mapTo(top, QPoint(0, owner.height() // 2)) if owner is not top else QPoint(0, 0)
    from uvr6.ui import state_fade

    state_fade.finish(owner)            # its own look, not a hover fade half way (the copied edge is final)
    try:
        row = top.grab(QRect(0, corner.y(), top.width(), 1)).toImage()
    except RuntimeError:
        return _no_frame("grab failed")
    if row.isNull() or row.width() <= 0:
        return _no_frame("empty row")
    frame = _Frame(popup, owner, row, corner.x() * ratio, (corner.x() + owner.width()) * ratio, ratio, downward)
    if not frame.usable():
        return _no_frame(f"not joined: left {frame.left_first}..{frame.left_last}, right {frame.right_first}..{frame.right_last}, "
                         f"columns {frame.columns}, shift {frame.shift}")
    return frame


def seam_of(combo: QComboBox) -> "_Seam | None":
    """The strip over the open list's edge along its box."""
    return combo.view().window().findChild(_Seam, "popup_seam")


def blend_seam(combo: QComboBox, downward: bool) -> None:
    """Soften the line where the open list meets its box to a thin grey one, across the inside of
    the box only."""
    container = combo.view().window()
    frame = combo.view().geometry()
    if frame.height() <= 0:
        seam = seam_of(combo)
        if seam is not None:
            seam.hide()
        return
    box_left = combo.mapToGlobal(QPoint(0, 0)).x() - container.geometry().left()
    _lay_seam(container, box_left, combo.width(), downward, frame.top(), frame.bottom(), combo)


def _lay_seam(popup: QWidget, anchor_left: int, anchor_width: int, downward: bool, top_row: int,
              bottom_row: int, owner: "QWidget | None" = None) -> None:
    """The grey strip of ``popup`` (a list's window or a menu) across the inside of the box or button
    it hangs from, ``anchor_left`` in the popup's own coordinates. With ``owner`` known and the
    popup's left edge on the owner's, the whole frame instead (_Frame): the owner's side edges run
    on into the popup's to the fraction of a screen pixel."""
    from uvr6.ui import theme

    seam = popup.findChild(_Seam, "popup_seam") or _Seam(popup)
    side = theme.pixel(1)
    frame = _make_frame(popup, owner, downward) if owner is not None and bottom_row > top_row else None
    if frame is not None:
        seam.frame = frame
        seam.at_top = downward
        # a pixel more than the list each way: the window's screen size can be a pixel more than Qt's
        seam.setGeometry(QRect(0, top_row, popup.width() + 1, bottom_row - top_row + 2))
        seam.raise_()
        seam.show()
        seam.update()
        return
    seam.frame = None
    left = max(side, anchor_left + 1)
    right = min(popup.width() - side, anchor_left + anchor_width - 1)
    if right - left < 2:
        seam.hide()
        return
    height = side + 1
    top = top_row if downward else bottom_row - height + 1
    seam.at_top = downward
    seam.setGeometry(left, top, right - left, height)
    seam.raise_()
    seam.show()
    seam.update()


def mark_owner(owner: QWidget, side: str | None) -> None:
    """The side of a button its open checkbox list hangs on: the stylesheet squares the button's
    corners on that side and gives it the list's edge, as an open dropdown box does."""
    if owner.property("popup_side") == side:
        return
    owner.setProperty("popup_side", side)
    style = owner.style()
    style.unpolish(owner)
    style.polish(owner)
    owner.update()


def hang_from(popup: QWidget, owner: QWidget, downward: bool = True) -> None:
    """A popup already placed on the edge line of ``owner`` (the model filter list on its button,
    the Inference Enhancements panel on its box) joins it the way a checkbox list joins its button:
    the grey seam across the inside of the owner, and the owner squares its corners on that side
    and wears the popup's edge while it is open."""
    left = owner.mapToGlobal(QPoint(0, 0)).x() - popup.x()
    mark_owner(owner, "below" if downward else "above")
    # its corners on the button's side square. Never on a menu that is showing: polishing a visible menu
    # makes Qt size it again, and a short scrolling menu under its button would lose its height and its
    # place. A ScrollingMenu is marked before it opens instead (open_below)
    if not (isinstance(popup, QMenu) and popup.isVisible()):
        mark_owner(popup, "below" if downward else "above")
    _lay_seam(popup, left, owner.width(), downward, 0, popup.height() - 1, owner)


def let_go(popup: QWidget, owner: "QWidget | None") -> None:
    """The popup is shut, or could not be placed on its owner's edge line: no seam, and the owner
    is as it was."""
    try:
        seam = popup.findChild(_Seam, "popup_seam")
        if seam is not None:
            seam.hide()
        if owner is not None:
            mark_owner(owner, None)
        if popup.property("popup_side") and not (isinstance(popup, QMenu) and popup.isVisible()):
            mark_owner(popup, None)
    except RuntimeError:                 # one of them is already deleted (a window closing)
        pass


def _snap_to_box(container: QWidget, combo: QWidget, from_left: bool = True, keep_width: bool = False) -> None:
    """A list as wide as its box (or a menu on its button's edge), at a scale that is not a whole
    number: its window starts on the screen pixel where the box's left edge begins (or the one
    before), and ends at or past the pixel where the box's right edge ends, so the frame (_Frame)
    can draw both edges where the box's are. ``from_left`` False: a menu that ends at its button's
    right edge (Run Options), only its right end is moved. ``keep_width``: a list wider than its box
    (the model list), only its left end is put on the box's and its width stays. Nothing moves at a
    whole number scale."""
    import math

    geometry = container.geometry()
    offset = _edge_offset(container, combo)
    if offset is None:
        return
    if from_left and offset < -1e-6:    # Qt rounded the window a part of a pixel right of the box
        geometry.moveLeft(geometry.left() - 1)
        container.setGeometry(geometry)
        offset = _edge_offset(container, combo)
        if offset is None or offset < -1e-6:
            return
    if keep_width:
        return
    width = combo.width() + math.ceil(offset - 1e-6) if from_left else geometry.width()
    box_end = math.ceil((offset + combo.width()) * container.devicePixelRatioF() - 1e-6)
    for _ in range(3):
        if width != geometry.width():
            if container.maximumWidth() < width:        # a number box caps its list at its own width
                container.setMaximumWidth(width)
            geometry.setWidth(width)
            container.setGeometry(geometry)
        columns = _native_width(container)
        # the window reaches the last screen pixel of the box's right edge (each side of a window is
        # rounded on its own, so its width in screen pixels can come out one short)
        if columns is None or columns >= box_end:
            break
        width += 1


def wide_list_span(combo: QWidget, wanted: int) -> tuple[int, int]:
    """Where a list that may be wider than its box stands on the screen, as (left, width). Only the
    model list is one (the names and the architecture have to show, but a very long model name
    must not extend past the application). It is ``wanted`` wide, never narrower than its box and never wider than the
    inside of its window. It starts at the box's left edge and grows to the right, the way a
    checkbox list wider than its button does. Where that would pass the window's right edge it is
    moved left by just what is missing, and stays inside the window."""
    box_left = combo.mapToGlobal(QPoint(0, 0)).x()
    bounds = window_bounds(combo)
    width = max(combo.width(), min(int(wanted), bounds.width() - 2 * EDGE_MARGIN))
    if width <= combo.width():
        return box_left, combo.width()
    left = box_left
    over = left + width - 1 - (bounds.right() - EDGE_MARGIN)
    if over > 0:
        left = max(bounds.left() + EDGE_MARGIN, left - over)
    return left, width


def place_combo_popup(combo: QComboBox) -> bool:
    """Keep the open list of ``combo`` inside its window, cut to whole rows. True when it opens
    below the box (the settle then goes down)."""
    container = combo.view().window()
    view = combo.view()
    from uvr6.ui import state_fade

    state_fade.finish(combo)            # the box shows its open look at once, never a hover fade under its list
    natural = container.geometry()
    if natural.height() <= 0:
        return True
    box_top = combo.mapToGlobal(QPoint(0, 0)).y()
    box_bottom = box_top + combo.height()
    opened_below = natural.top() >= box_bottom - 1
    chrome = max(0, natural.height() - view.viewport().height())
    first = view.indexAt(QPoint(1, 1)).row()
    first = max(0, first)
    typical = next(iter(_row_heights(view, first)), view.sizeHintForRow(0) or 20)
    # the list's own height (Qt may already have shortened it to the screen): its rows up to the box's limit
    full = chrome + _whole_rows_height(view, first, 1 << 30, max(1, combo.maxVisibleItems()))
    needed = min(full, chrome + MIN_ROWS * typical)

    below_top = natural.top() if opened_below else box_bottom
    above_bottom = box_top              # Qt may have laid a list over its box when neither side fit

    def rooms(bounds: QRect):
        # a box partly past the screen's edge (a window dragged down): the list stays on the screen
        lowest = min(above_bottom, bounds.bottom() - EDGE_MARGIN + 1)
        return bounds.bottom() - EDGE_MARGIN - below_top + 1, lowest - (bounds.top() + EDGE_MARGIN), lowest

    bounds = window_bounds(combo)
    below, above, lowest = rooms(bounds)
    if below < needed:
        bounds = _screen_rect(combo)    # a window too short for a list: the screen's bottom edge instead
        below, above, lowest = rooms(bounds)
    # always downward: with little room below the list is shorter and scrolls, it never
    # flips above its box. At least one whole row shows
    downward = True
    room = max(below, chrome + typical)
    if downward and opened_below and natural.height() >= full and natural.height() <= room:
        height = natural.height()       # Qt's own height already fits
    else:
        height = min(full, chrome + _whole_rows_height(view, first, max(1, room - chrome)))
    # one block with its box: the list's edge lies on the box's edge line
    # (one thin line between them, not two with a gap) and starts at the box's left edge, so the
    # box's sides come straight down into the list's
    left = combo.mapToGlobal(QPoint(0, 0)).x()
    # as wide as its box (a list hanging past its box looks wrong): Qt widens a list to its longest row, the rows are cut with an ellipsis instead
    width = combo.width() if getattr(combo, "list_as_wide_as_box", True) else natural.width()
    wanted = getattr(combo, "wanted_list_width", None)
    if callable(wanted):
        # the one list that grows past its box (the model list): to the right,
        # inside the window
        left, width = wide_list_span(combo, wanted())
    elif left + width - 1 > _screen_rect(combo).right():
        left = natural.left()           # a wide list at the screen's right edge keeps Qt's place
    top = box_bottom - 1 if downward else min(lowest, box_top + 1) - height
    container.setGeometry(QRect(left, top, width, height))
    if width <= combo.width() + 2:
        _snap_to_box(container, combo)
    elif left == combo.mapToGlobal(QPoint(0, 0)).x():
        _snap_to_box(container, combo, keep_width=True)     # wider: its left edge on the box's, to the screen pixel
    mark_side(combo, "below" if downward else "above")
    blend_seam(combo, downward)
    index = view.currentIndex()
    if index.isValid():
        view.scrollTo(index, QAbstractItemView.EnsureVisible)
    return downward


# --- a menu -------------------------------------------------------------------------------------
PAST_WINDOW = "popup_past_window"   # a menu property: it may run past the window's bottom (the filter menu)
OPEN_BELOW = "popup_open_below"     # a menu property: the screen y it opens down from (its button's bottom)
OPEN_LEFT = "popup_open_left"       # a menu property: the screen x of its left edge (its button's left)
HELD_AT = "popup_held_at"           # a menu property: where place_checkbox_list put it, kept while open
HOLD_COUNT = "popup_hold_count"     # how many times it was put back during this open (at most a few)
NEEDED = "popup_needed_size"       # a menu property while it is open: the size it was placed at (see needed_size)
SIZE_COUNT = "popup_size_count"     # how many times its size was put back during this open
PAINTED = "popup_painted_once"     # its first paint of this open was seen (the size is looked at once more)
SIZE_CHECKS_MS = (0, 60, FADE_MS + 120)   # looks at the size after the show: at once, early in the fade, settled
MOST_SIZE_RESTORES = 6


def _native_follows(menu: QMenu) -> None:
    """The menu's native window is never left smaller than the menu. Qt creates that window as a
    menu first opens, at a new widget's 100 x 30, before the menu has its size. A move alone then goes
    out with the window's stale size. Windows puts the size right as it shows the window. macOS
    answers with 100 x 30 and the menu takes it: one row, its text cut."""
    handle = menu.windowHandle()
    if handle is None or menu.width() <= 0 or menu.height() <= 0:
        return
    size = handle.size()
    if size.width() < menu.width() - 1 or size.height() < menu.height() - 1:
        handle.setGeometry(menu.geometry())


def rows_width(menu: QMenu) -> int:
    """The width the rows of ``menu`` need, measured here from the rows themselves and from nothing
    Qt or the system reports about the menu: the widest row's text in the menu's own font (or the
    width a heading's label asks for), the room of the check mark, the row's padding and the
    menu's frame as the theme's stylesheet sets them. A floor under Qt's own measure: on macOS
    a list can otherwise stay 100 wide, a new widget's width, with every row
    cut on the right."""
    from uvr6.ui import theme

    menu.ensurePolished()
    metrics = QFontMetrics(menu.font())
    widest = 0
    checks = False
    for action in menu.actions():
        if not action.isVisible() or action.isSeparator():
            continue
        if isinstance(action, QWidgetAction):
            widget = action.defaultWidget()
            if widget is not None:
                widget.ensurePolished()
                widest = max(widest, widget.sizeHint().width())
            continue
        text = action.text().split("\t")[0]
        widest = max(widest, metrics.size(Qt.TextSingleLine | Qt.TextShowMnemonic, text).width())
        checks = checks or action.isCheckable()
    px = theme.pixel
    boxes = menu.property("indicators") == "box"
    frame = 2 * (px(1) + px(4))                          # the edge and the menu's padding, both sides
    if boxes:
        padding = px(14) + px(14)
        mark = theme.current().indicator + px(4) if checks else 0
    else:
        padding = (px(12) if menu.property("role") == "filter" else px(14)) + px(18)
        mark = px(12) if checks else 0
    return widest + mark + padding + frame


def wanted_width(menu: QMenu) -> int:
    """The least width of an open menu: Qt's own measure, the rows' measure and its minimum width
    (a checkbox list is at least as wide as its button), whichever is most."""
    return max(menu.sizeHint().width(), rows_width(menu), menu.minimumWidth())


def _held(menu: QMenu) -> bool:
    return isinstance(menu, ScrollingMenu) and bool(menu._held)


def needed_size(menu: QMenu) -> "QSize | None":
    """The least an open, placed menu may measure, worked out now from its rows and never from the
    size it happens to have: ``wanted_width``, and its rows' height (a scrolling menu held under its
    button: the height it was placed at)."""
    placed = menu.property(NEEDED)
    if not isinstance(placed, QSize):
        return None
    height = menu.sizeHint().height()
    if _held(menu) and 0 < placed.height() < height:
        height = placed.height()
    return QSize(wanted_width(menu), height)


def keep_size(menu: QMenu, counted: bool = False) -> None:
    """Put an open menu back to the size its rows need when anything left it smaller (the widget or
    its native window). Run on every resize of an open menu, after its first paint and three times
    after it is shown."""
    if not menu.isVisible():
        return
    needed = needed_size(menu)
    if needed is None:
        return
    if menu.width() < needed.width() or menu.height() < needed.height():
        count = menu.property(SIZE_COUNT) or 0
        if counted and count >= MOST_SIZE_RESTORES:
            return                       # something insists: no tug of war inside resize events
        menu.setProperty(SIZE_COUNT, count + 1)
        menu.resize(menu.size().expandedTo(needed))
    _native_follows(menu)


def hold_size(menu: QMenu) -> None:
    """From here until it closes the menu is never smaller than its rows need."""
    menu.setProperty(SIZE_COUNT, 0)
    menu.setProperty(PAINTED, False)
    menu.setProperty(NEEDED, menu.size())
    keep_size(menu)
    for delay in SIZE_CHECKS_MS:
        QTimer.singleShot(delay, menu, lambda m=menu: keep_size(m))


def fit_to_contents(menu: QMenu) -> None:
    """Size ``menu`` from its laid out, polished contents now, as it opens.
    Qt keeps the size it measured before the menu was ever shown, or before it knew the screen's
    scale. A font change notice makes the menu measure its rows again, and it is never left smaller
    than they need: in width never under ``rows_width``, measured here. A scrolling menu held under
    its button keeps the height ``place_menu`` gives it."""
    menu.ensurePolished()
    QApplication.sendEvent(menu, QEvent(QEvent.FontChange))   # Qt: the rows are measured again
    hint = menu.sizeHint()
    width = max(menu.width(), wanted_width(menu))
    height = menu.height() if _held(menu) else max(menu.height(), hint.height())
    if (width, height) != (menu.width(), menu.height()):
        menu.resize(width, height)



def place_checkbox_list(menu: QMenu, owner: QWidget) -> bool:
    """A checkbox list (Run Options, Align Outputs, Ensemble Options) hangs from its button the way
    a dropdown list hangs from its box, so that it matches the other
    dropdowns: on the button's edge line, from its left edge, at least as wide as the button, with
    the same grey seam. A list that would pass the window's side ends at the button's right edge
    instead (the small Run Options button stands at the window's right). Returns True below."""
    size = menu.size()
    width = max(size.width(), owner.width(), wanted_width(menu))
    height = max(size.height(), menu.sizeHint().height())
    a_left = owner.mapToGlobal(QPoint(0, 0)).x()
    a_top = owner.mapToGlobal(QPoint(0, 0)).y()
    a_bottom = a_top + owner.height()          # one past the button's last row
    bounds = window_bounds(owner)
    if height > bounds.height() - 2 * EDGE_MARGIN or width > bounds.width() - 2 * EDGE_MARGIN:
        bounds = _screen_rect(owner)
    left = a_left
    if left + width - 1 > bounds.right() - EDGE_MARGIN:
        left = a_left + owner.width() - width   # its right edge on the button's right edge
    left = max(bounds.left() + EDGE_MARGIN, left)
    below = bounds.bottom() - EDGE_MARGIN - (a_bottom - 1) + 1
    above = (a_top + 1) - (bounds.top() + EDGE_MARGIN)
    downward = height <= below or below >= above
    top = a_bottom - 1 if downward else a_top + 1 - height
    menu.setGeometry(QRect(left, top, width, height))
    if left == a_left and width <= owner.width() + 2:
        _snap_to_box(menu, owner)                   # its edges on the button's, to the screen pixel
    elif left + width == a_left + owner.width():
        _snap_to_box(menu, owner, from_left=False)
    left, width = menu.x(), menu.width()
    # Qt moves a push button's menu once more after it is shown (QPushButton.showMenu, about 200 ms
    # in, back to its own place under the button): the watcher puts it back here
    menu.setProperty(HELD_AT, QPoint(left, top))
    menu.setProperty(HOLD_COUNT, 0)
    mark_owner(owner, "below" if downward else "above")
    _lay_seam(menu, a_left - left, owner.width(), downward, 0, height - 1, owner)
    return downward


def place_menu(menu: QMenu) -> bool:
    """Place a menu as it is shown (``_place``), then hold it at the size its rows need until it
    closes (``hold_size``). True when it opens downward from its anchor."""
    menu.setProperty(NEEDED, None)       # nothing is held while it is measured and placed
    owner = menu.parentWidget()
    checkbox_list = menu.property("indicators") == "box" and isinstance(owner, QAbstractButton)
    # never narrower than its rows, and a checkbox list at least as wide as its button, its rows (and
    # their hover) across the whole width: Qt lays a menu's rows out at its minimum width, not at a
    # width given afterward, and no later resize from anywhere goes below it
    floor = rows_width(menu)
    menu.setMinimumWidth(max(floor, owner.width()) if checkbox_list else floor)
    fit_to_contents(menu)
    # the native window takes the menu's size before any move (a move alone carries the native
    # window's own size). macOS answers this first request with the window's first 100 x 30 and
    # the menu takes that, so the menu is fitted once more after it, from its rows
    _native_follows(menu)
    fit_to_contents(menu)
    downward = _place(menu, checkbox_list)
    hold_size(menu)
    return downward



def _place(menu: QMenu, checkbox_list: bool) -> bool:
    """Move a menu up (or down) so it stays inside its window, then the screen. True when it opens
    downward from its anchor.

    The one exception is a menu marked ``PAST_WINDOW``, the model filter
    menu: it opens down from its button and may pass the window's bottom so it shows whole and the
    button stays in sight. On a screen too short for it, it stops at the screen's bottom and scrolls."""
    owner = menu.parentWidget()
    geometry = menu.geometry()
    if owner is None or isinstance(owner, QMenu):
        return True                      # a submenu stays beside its row
    if checkbox_list:
        return place_checkbox_list(menu, owner)
    if menu.property(PAST_WINDOW):
        screen = _screen_rect(owner)
        below = menu.property(OPEN_BELOW)
        top = int(below) if isinstance(below, int) and below > 0 else geometry.top()
        top = max(screen.top(), min(top, screen.bottom()))
        wanted = max(menu.sizeHint().height(), geometry.height())
        room = screen.bottom() - EDGE_MARGIN - top + 1
        if room < MIN_MENU_ROOM:          # a button at the very bottom of the screen: lift the menu
            top = max(screen.top() + EDGE_MARGIN, top - (min(wanted, MIN_MENU_ROOM) - room))
            room = screen.bottom() - EDGE_MARGIN - top + 1
        height = min(wanted, room)
        left = menu.property(OPEN_LEFT)
        left = int(left) if isinstance(left, int) else geometry.left()
        width = max(geometry.width(), wanted_width(menu))
        left = max(screen.left(), min(left, screen.right() - width + 1))
        if QRect(left, top, width, height) != geometry:
            menu.setGeometry(left, top, width, height)
        # it joins its button the way a checkbox list does: the seam across the button, the
        # button's corners square on that side and its edge the list's. Only on the button's edge
        # line: a list lifted at the screen's bottom stands apart
        anchor = getattr(menu, "_anchor", None)
        if isinstance(anchor, QAbstractButton):
            edge_line = anchor.mapToGlobal(QPoint(0, anchor.height() - 1)).y()
            if top == edge_line:
                hang_from(menu, anchor, True)
            else:
                let_go(menu, anchor)
        return True
    bounds = window_bounds(owner)
    if geometry.height() > bounds.height() - 2 * EDGE_MARGIN:
        bounds = _screen_rect(owner)
    top = geometry.top()
    if geometry.bottom() > bounds.bottom() - EDGE_MARGIN:
        top = max(bounds.top() + EDGE_MARGIN, bounds.bottom() - EDGE_MARGIN - geometry.height() + 1)
    if top != geometry.top():
        menu.move(geometry.left(), top)
    owner_top = owner.mapToGlobal(QPoint(0, 0)).y()
    return top >= owner_top


class _HeldMenuStyle(QProxyStyle):
    """The style of every ScrollingMenu: while one does not fit under its button, Qt is told the
    screen has a wide frame. Qt then scrolls the menu, and never grows it upward over its button as
    it scrolls down (Qt grows a scrolling menu only while it is shorter than the screen less that
    frame). One style for the application, owned by it, so it outlives every menu."""

    def pixelMetric(self, metric, option=None, widget=None):  # noqa: N802
        if metric == QStyle.PM_MenuDesktopFrameWidth and isinstance(widget, ScrollingMenu) and widget._held:
            return widget._held
        return super().pixelMetric(metric, option, widget)


_held_style: _HeldMenuStyle | None = None


def _menu_style() -> _HeldMenuStyle:
    global _held_style
    if _held_style is None:
        _held_style = _HeldMenuStyle("Fusion")
        app = QApplication.instance()
        if app is not None:
            _held_style.setParent(app)
    return _held_style


class ScrollingMenu(QMenu):
    """A menu that scrolls when it does not fit under its button (the model filter menu,
    which grows with the number of favorites).

    Qt turns a menu's scrolling on only when the menu runs past the screen's frame, and grows it
    upward while it scrolls down. While this menu opens from ``open_below`` and does not fit in the
    room under it, its style reports a wide screen frame: Qt sets the scroll arrows, the wheel and
    the keyboard up and keeps the menu where it is. ``place_menu`` puts it under its button at the
    height that fits."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._held = 0
        self._anchor: QWidget | None = None     # the button it hangs from while it is open
        self.setStyle(_menu_style())
        # its own style polishes it here, before round_popups watches (that is installed once the main
        # window is built), so it is given its clear, round cornered window here
        from uvr6.ui import round_popups

        round_popups.prepare(self)

    def changeEvent(self, event) -> None:  # noqa: N802
        # its own style is polished again after a theme change, and the font the sheet gives it then comes
        # without the application font's hinting and strategy, which changes the menu's width.
        # Given back here, only where they differ
        super().changeEvent(event)
        if event.type() == QEvent.FontChange:
            want = QApplication.font()
            f = self.font()
            if f.hintingPreference() != want.hintingPreference() or f.styleStrategy() != want.styleStrategy():
                f.setHintingPreference(want.hintingPreference())
                f.setStyleStrategy(want.styleStrategy())
                self.setFont(f)

    def _button_at(self, point: QPoint) -> "QWidget | None":
        """The button whose bottom left corner is ``point``: the one this menu opens under."""
        parent = self.parentWidget()
        top = parent.window() if parent is not None else None
        if top is None:
            return None
        found = top.childAt(top.mapFromGlobal(point))
        while found is not None and not isinstance(found, QAbstractButton):
            found = found.parentWidget()
        return found

    def open_below(self, point: QPoint, anchor: "QWidget | None" = None) -> None:
        """Open under ``point`` (the bottom left corner of its button, on the screen). The list
        joins that button while it is open (``anchor``, or the button found at ``point``)."""
        screen = QGuiApplication.screenAt(point) or self.screen() or QGuiApplication.primaryScreen()
        area = screen.availableGeometry() if screen is not None else QRect(0, 0, 1 << 15, 1 << 15)
        self.setProperty(OPEN_BELOW, point.y())
        self.setProperty(OPEN_LEFT, point.x())
        room = area.bottom() - EDGE_MARGIN - point.y() + 1
        self._held = area.height() if self.sizeHint().height() > room else 0
        self._anchor = anchor if anchor is not None else self._button_at(point)
        if self._anchor is not None:
            mark_owner(self, "below")       # square where it hangs from its button, set before it shows
        try:
            self.exec(point)
        finally:
            self._held = 0
            let_go(self, self._anchor)
            if self.property("popup_side"):
                mark_owner(self, None)
            self._anchor = None


def is_popup_list(widget) -> bool:
    """A menu (the checkbox lists and the filter list are menus) or the window of a dropdown's list."""
    return isinstance(widget, QMenu) or (isinstance(widget, QWidget) and widget.inherits("QComboBoxPrivateContainer"))


def quiet_shadow(widget) -> bool:
    """On macOS a list opens without the system's drop shadow (with the shadow the system adds a
    light line and a dark rim around every open list). The window flag is set while the list is not showing, before
    its first show: when it is polished, and for the lists that already exist when the watcher is
    installed. Other systems keep their shadow. True when the flag was set here."""
    if sys.platform != "darwin" or not is_popup_list(widget):
        return False
    if widget.isVisible() or widget.windowFlags() & Qt.NoDropShadowWindowHint:
        return False
    # setWindowFlags with the whole set: PySide6 6.11 leaves setWindowFlag(this flag, True) without effect
    widget.setWindowFlags(widget.windowFlags() | Qt.NoDropShadowWindowHint)
    return True


class _MenuWatcher(QObject):
    """Sees every menu as it is shown: places it and fades it in."""

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        kind = event.type()
        if kind == QEvent.Show:
            if isinstance(obj, QMenu):
                downward = place_menu(obj)
                before_show(obj)
                fade_in(obj, downward)
        elif kind == QEvent.Move and isinstance(obj, QMenu) and obj.isVisible():
            held = obj.property(HELD_AT)
            count = obj.property(HOLD_COUNT) or 0
            if isinstance(held, QPoint) and not is_moving(obj) and obj.pos() != held and count < 3:
                obj.setProperty(HOLD_COUNT, count + 1)
                obj.move(held)
        elif kind == QEvent.Resize and isinstance(obj, QMenu) and obj.isVisible():
            keep_size(obj, counted=True)
        elif kind == QEvent.Paint and isinstance(obj, QMenu) and obj.property(PAINTED) is False:
            obj.setProperty(PAINTED, True)       # once per open: after the first paint the size is looked at again
            QTimer.singleShot(0, obj, lambda m=obj: keep_size(m))
        elif kind == QEvent.Polish and sys.platform == "darwin":
            quiet_shadow(obj)
        elif kind == QEvent.Hide and isinstance(obj, QMenu):
            obj.setProperty(HELD_AT, None)
            obj.setProperty(NEEDED, None)
            obj.setProperty(PAINTED, None)
            settle_now(obj)
            owner = obj.parentWidget()
            if owner is not None and owner.property("popup_side"):
                mark_owner(owner, None)
            anchor = getattr(obj, "_anchor", None)       # the filter list's button
            if anchor is not None:
                let_go(obj, anchor)
        return False


_watcher: _MenuWatcher | None = None


def keep_widgets_plain() -> bool:
    """No widget of a window becomes a native window of its own because a popup beside it has one.

    Asking a popup that has a parent widget for its native handle (``winId``, as the
    seam's screen pixel reads, ``warm_list``, the rounded corners and the window frames all do) makes
    Qt mark that parent "my children are native windows", and Qt's rule that the siblings of a native
    widget become native too carries it up the tree. The main window then holds dozens of native
    child windows: making them stalls the first hover fade or drawer slide, and every later move and
    repaint goes through them. UVR6 embeds no native widget that needs the rule (video, OpenGL),
    so it is turned off with ``Qt.AA_DontCreateNativeWidgetSiblings``.
    ``UVR6_NATIVE_SIBLINGS=on`` gives Qt's own rule back. True when the attribute was set here."""
    import os

    if os.environ.get("UVR6_NATIVE_SIBLINGS", "").strip().lower() == "on":
        return False
    QApplication.setAttribute(Qt.AA_DontCreateNativeWidgetSiblings, True)
    return True


def install(reduce_motion=None) -> None:
    """Start watching menus. ``reduce_motion()`` says whether the fade is skipped. Installed once the
    main window is built, so the filter does not see the window's own construction."""
    global _watcher, _reduce_motion
    keep_widgets_plain()
    if reduce_motion is not None:
        _reduce_motion = reduce_motion
    from uvr6.ui import state_fade

    state_fade.install(_reduce_motion)  # every control's hover and press look fades
    from uvr6.ui import window_fade

    window_fade.install()               # a new window fades in
    app = QApplication.instance()
    if app is None or _watcher is not None:
        return
    _watcher = _MenuWatcher(app)
    from uvr6.ui import event_hub

    event_hub.install(_watcher, (QEvent.Show, QEvent.Move, QEvent.Resize, QEvent.Paint, QEvent.Polish, QEvent.Hide), app)
    for widget in app.allWidgets():      # the lists built before the watcher: their shadow on macOS
        quiet_shadow(widget)
    from uvr6.ui import theme

    theme.lift_during_restyle(_watcher)
