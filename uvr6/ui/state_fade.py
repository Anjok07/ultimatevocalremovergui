"""Every control's hover and press look fades in and out instead of switching at once.

Every colour highlight of every dropdown, button and other control fades in and then out over a
fraction of a second, the way the drawer's three dots do.

How: the theme draws every control itself, its rest, hover and pressed looks
untouched. Just before a control's look changes (the pointer comes in or goes out, a press, a
release), a picture of the control as it is on the screen is taken. The control then draws its new
look, and a picture layer on top of it (a child widget the mouse goes through) shows the old picture,
fading out over a few dozen milliseconds. What the eye sees is the old look melting into the new one,
and when the fade ends the layer is gone and the control is exactly its own look again. Nothing
re-applies a stylesheet or changes a palette, so the theme's colours are the end colours by
construction, and many controls fading at once cost one shared timer and a picture each.

A fade that meets a new change starts from what is on the screen at that moment (the picture is taken
with the layer in it), so moving the pointer across a row of buttons never jumps. Anything that could
make the old picture wrong ends the fade at once: the control hides, moves, resizes, is typed into, or
a list opens from it (popup_motion asks for that before it copies a box's edge).

Reduce Motion (the Settings Guide's Accessibility page) makes every change instant, and
UVR6_STATE_FADE=off turns the whole thing off. The offscreen platform has it off unless
``set_enabled`` turns it on, so a control's colours read right after a hover there are its end
look.
"""
from __future__ import annotations

import math
import os
import time

from PySide6.QtCore import QEvent, QModelIndex, QObject, QPersistentModelIndex, QPoint, QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QPainter, QPixmap, QRegion
from PySide6.QtWidgets import (
    QAbstractButton, QAbstractItemView, QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QLabel, QLineEdit,
    QMainWindow, QRadioButton, QScrollArea, QTabBar, QWidget,
)

# slow and even: an ease in and out (no jump at either end) on a precise timer. An OutCubic curve
# drops a third of the old look in its first frame and then crawls, which the eye reads as a jump,
# and Windows' coarse timer steps unevenly.
HOVER_IN_MS = 234       # the pointer comes onto a control
HOVER_OUT_MS = 342      # the pointer leaves: a little slower, the colour lingers a moment
PRESS_MS = 60           # a press: fast, so a click feels instant
RELEASE_MS = 180        # back from the pressed look
TICK_MS = 12            # the shared timer, a precise one, a little over 60 frames a second
MAX_AREA = 900 * 120    # bigger than this is not a control: no picture is taken (logical pixels)
# Everything that highlights, changes colour or reveals a border fades, across the whole application.
# The path fields, search boxes and number boxes fade their hover and focus edges too, the rows of
# every list fade their hover and their selection, and the options a check box makes available or
# grays out fade with it.
ENABLE_MS = 288         # options becoming available or grayed out after a check box or a switch
ROW_IN_MS = 180         # a list row under the pointer
ROW_OUT_MS = 300        # a list row the pointer left: it dims from its first frame and trails off softly
SELECT_MS = 198         # a list's selection moving to the row clicked
MAX_PAGE_AREA = 1100 * 900      # the most of a page that is pictured when a check box changes it
MAX_LIST_AREA = 900 * 900       # the most of a list that is pictured when its selection changes
# a tick (it must not be abrupt, while the tick itself must register at once): the old look of the box (or the
# list row) fades out over the new from half strength, so the new tick is plain from the very first
# frame and still eases in, never a pop and never a wait
TICK_FADE_MS = 140
TICK_FROM = 0.5

_KINDS = (QAbstractButton, QComboBox, QTabBar, QLineEdit, QAbstractSpinBox)
# controls that already fade themselves (the drawer's three dots)
_OWN_FADE = {"DrawerDotsButton"}
LAYER_NAME = "state_fade_layer"
_STARTS = (QEvent.Enter, QEvent.Leave, QEvent.MouseButtonPress, QEvent.MouseButtonRelease)
_ENDS = (QEvent.Hide, QEvent.Move, QEvent.Resize, QEvent.KeyPress, QEvent.EnabledChange)
_ROWS = (QEvent.HoverMove, QEvent.HoverEnter, QEvent.HoverLeave, QEvent.MouseMove, QEvent.Wheel)
# every event the filter looks at: anything else (paints, timers, the many others) returns at once
_WATCHED = frozenset(_STARTS + _ENDS + _ROWS + (QEvent.Show, QEvent.KeyRelease))   # KeyRelease: a Space toggle

# the budget (a fade must never make the application stutter): a picture that took longer than GRAB_BUDGET_MS to take is not faded, a timer that falls
# FRAME_BUDGET_MS behind ends every fade at once on its true end look, and either rests the fades for
# COOL_S (a busy machine, a run, a slow screen), so a fade skips itself rather than stall a frame
GRAB_BUDGET_MS = 30.0
FRAME_BUDGET_MS = 50.0
COOL_S = 1.5
_cool_until = 0.0
costs = {"grabs": 0, "slow_grabs": 0, "late_ticks": 0, "worst_grab_ms": 0.0, "worst_gap_ms": 0.0}


def _budget(ms: float) -> float:
    """A budget as it applies now: eight times looser where the fades were forced on (set_enabled(True))
    on the offscreen platform, where a picture is slow to take under load."""
    app = QApplication.instance()
    if _enabled is True and app is not None and app.platformName() == "offscreen" and not _strict:
        return ms * 8.0
    return ms


_strict = False         # True: the budget is never loosened


_rest_reason = ""


def _rest(reason: str) -> None:
    global _cool_until, _rest_reason
    _cool_until = time.perf_counter() + COOL_S
    _rest_reason = reason
    costs[reason] = costs.get(reason, 0) + 1


def resting(cheap: bool = False) -> bool:
    """Whether the fades rest now (the budget was broken a moment ago). A ``cheap`` fade (one that needs no
    picture, a plain fill fading out) still runs after a slow picture, only a late timer rests it too."""
    if time.perf_counter() >= _cool_until:
        return False
    return not (cheap and _rest_reason == "slow_grabs")


_busy = lambda: False       # noqa: E731, set by the main window: True while a run is on


def set_busy_check(check) -> None:
    """``check()`` is True while processing: no picture is taken then (with
    Python work on the worker threads a picture can take seconds), the change shows at once."""
    global _busy
    _busy = check if check is not None else (lambda: False)


_enabled: bool | None = None            # None: decided by the platform and the environment
_reduce_motion = lambda: False          # noqa: E731, set by install()
_fader: "_Fader | None" = None


def set_enabled(on: bool | None) -> None:
    """Turn the fades on or off for every control (None: back to the default for the platform)."""
    global _enabled
    _enabled = on
    if not active() and _fader is not None:
        _fader.finish_all()


def active() -> bool:
    """Whether a change of look fades now."""
    if _reduce_motion():
        return False
    if _enabled is not None:
        return _enabled
    if os.environ.get("UVR6_STATE_FADE", "").strip().lower() == "off":
        return False
    app = QApplication.instance()
    return app is not None and app.platformName() != "offscreen"


def _ease_out(t: float) -> float:
    """InOutSine: starts gently, moves evenly through the middle, settles gently. No jump at the
    start (OutCubic makes one) and no overshoot."""
    t = min(1.0, max(0.0, t))
    return 0.5 - 0.5 * math.cos(math.pi * t)


def _ease_quick(t: float) -> float:
    """OutSine, for a page, an area or a drawer's content changing at a click, and for a list's rows under a
    moving pointer, never for a control's hover or a state fade (those keep InOutSine above). Switching modes, Settings Guide pages and Help tabs
    must change the moment the mouse is clicked, with no delay before the fade starts. InOutSine moves under
    10 percent in the first quarter of a fade, so the click would look unanswered for that
    long. OutSine moves from its first frame and settles as gently. Not OutCubic: its start reads
    as a jump."""
    t = min(1.0, max(0.0, t))
    return math.sin(0.5 * math.pi * t)


def _smooth(t: float) -> float:
    """Smoothstep from 0 to 1, flat at both ends (the soft fade's two halves)."""
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


def _aligned(v: int, dpr: float) -> int | None:
    """The nearest logical coordinate at or before ``v`` that falls on a whole device pixel."""
    for q in range(v, max(-1, v - 16), -1):
        if abs(q * dpr - round(q * dpr)) < 1e-6:
            return q
    return None


def snapshot(widget: QWidget, part: QRect | None = None, budget_ms: float | None = None, quiet: bool = False):
    """The control as it is on the screen now, pixel for pixel: (picture, origin).

    A ``widget.grab()`` drawn back stretched over the control is not exact: at 125 percent a control
    at a fraction of a device pixel comes out a fraction of a pixel off, so the icon and the text
    slide as the fade ends. The picture is therefore taken from the window, from a spot on a whole
    device pixel, and drawn back unscaled at that very device pixel: ``origin`` is where the picture's
    corner lies from the control's own corner, in device pixels, so it lands exactly on what was on the
    screen wherever the control is painted (the window, or a picture of a part of it). ``origin`` is
    None when no such spot exists (a plain ``widget.grab()``, drawn stretched). ``part``: only that rectangle
    of the widget (a list's rows), and ``origin`` is then from that rectangle's corner."""
    try:
        if _busy():
            costs["busy_skips"] = costs.get("busy_skips", 0) + 1
            return None, None
    except Exception:  # noqa: BLE001 (a check that fails means no fade, never an error)
        return None, None
    began = time.perf_counter()
    try:
        win = widget.window()
        dpr = win.devicePixelRatioF()
        part = QRect(part) if part is not None else widget.rect()
        at = widget.mapTo(win, part.topLeft())
        x0, y0 = _aligned(at.x(), dpr), _aligned(at.y(), dpr)
        if x0 is None or y0 is None or win is widget:
            return _costed(began, (widget.grab(part), None), budget_ms, quiet)
        rect = QRect(x0, y0, at.x() - x0 + part.width() + 1, at.y() - y0 + part.height() + 1)
        picture = win.grab(rect)
        picture.setDevicePixelRatio(1.0)        # drawn in device pixels, one to one
        return _costed(began, (picture, QPointF((x0 - at.x()) * dpr, (y0 - at.y()) * dpr)), budget_ms, quiet)
    except RuntimeError:
        return None, None


def _costed(began: float, result, budget_ms: float | None = None, quiet: bool = False):
    """The picture, or no picture when taking it broke the budget (the change then shows at once)."""
    ms = (time.perf_counter() - began) * 1000.0
    costs["grabs"] += 1
    costs["worst_grab_ms"] = max(costs["worst_grab_ms"], ms)
    if ms > _budget(budget_ms or GRAB_BUDGET_MS):
        if not quiet:
            _rest("slow_grabs")
        return None, None
    return result


# A page's first picture is slow (its parts are drawn for the first time), so under the plain budget
# the first grey-out after a window opens would be skipped while the next ones fade.
# A page fade may take PAGE_GRAB_BUDGET_MS: the picture
# is taken once, before the change, and fading it costs no more than any other fade. And a page is
# pictured once ahead, when the pointer first rests on one of its check boxes (``_warm``), so its first
# real picture is a quick one.
PAGE_GRAB_BUDGET_MS = 3 * GRAB_BUDGET_MS
# a change that itself took longer than this gets no second picture (the new look, for a solid fade): the
# click has already waited, another picture would make it longer
SLOW_APPLY_MS = 25.0
PAGE_GRACE_TICKS = 2    # late frames forgiven at the start of a page or area fade (its first paint)
GRACE_HOLD_MS = 120.0   # the most a forgiven frame holds the fade back: a fade never drags on behind a long stall
WARM_DELAY_MS = 120


class _Layer(QWidget):
    """The old look of a control, laid over it and fading out."""

    def __init__(self, target: QWidget):
        super().__init__(target)
        self.setObjectName(LAYER_NAME)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.setFocusPolicy(Qt.NoFocus)
        self.row = False            # True: one row of a list (each row the pointer crosses fades on its own)
        self.picture = None
        self.origin = None          # the picture's corner from the control's corner, device pixels (snapshot)
        self.opacity = 0.0
        self.hole = None            # a part left uncovered (a check box: its tick shows at once)
        # a solid fade (an area or a page changing, page_fade): a picture of the NEW look too, drawn under
        # the old one. The layer then covers its control whole (WA_OpaquePaintEvent), so a frame of the
        # fade is two pictures drawn and Qt repaints nothing beneath it. A see-through layer
        # makes every frame repaint every live control under it, which costs whole frames.
        self.after = None
        self.after_origin = None
        self.live = None            # a part left out of the layer whole, painting itself live (leave_live)
        self.soft = None            # the new look out of focus, between the old look and the sharp new one (soften)
        self.badge = None           # while held: the sign that a change is being applied (hold, _paint_badge)

    def set_after(self, after, origin) -> None:
        self.after, self.after_origin = after, origin
        self.soft = None
        self.badge = None
        self.setAttribute(Qt.WA_OpaquePaintEvent, after is not None)

    def _draw(self, painter: QPainter, picture, origin) -> None:
        if origin is not None:
            # paint in the window's device pixels: undo the scale and the offset the painter carries,
            # so the picture's pixels land on the very pixels they were taken from
            device = painter.deviceTransform()
            inverse, ok = device.inverted()
            if ok and not device.isRotating():
                corner = device.map(QPointF(0.0, 0.0))     # this layer's corner, where the control's is
                painter.save()
                painter.setWorldTransform(inverse)
                painter.drawPixmap(corner + origin, picture)
                painter.restore()
                return
        painter.drawPixmap(QRectF(self.rect()), picture, QRectF(picture.rect()))

    def paintEvent(self, event) -> None:  # noqa: N802
        if self.picture is None or (self.opacity <= 0.0 and self.after is None):
            return
        painter = QPainter(self)
        if self.after is not None:
            self._draw(painter, self.after, self.after_origin)
        if self.soft is not None and self.after is not None:
            # through focus (soften): the old look gives way over the first 60 percent to the soft new look,
            # which comes sharp over the last 60 percent. The two sharp layouts never show together
            gone = 1.0 - self.opacity
            soft = 1.0 - _smooth((gone - 0.4) / 0.6)
            old = 1.0 - _smooth(gone / 0.6)
            if soft > 0.0:
                painter.setOpacity(soft)
                self._draw(painter, self.soft, self.after_origin)
            if old > 0.0:
                painter.setOpacity(old)
                self._draw(painter, self.picture, self.origin)
            painter.end()
            return
        if self.opacity > 0.0:
            painter.setOpacity(self.opacity)
            if self.hole is not None and not self.hole.isEmpty():
                painter.setClipRegion(QRegion(self.rect()).subtracted(QRegion(self.hole)))
            self._draw(painter, self.picture, self.origin)
        if self.badge is not None and self.after is None:
            painter.setOpacity(1.0)
            painter.setClipping(False)
            _paint_badge(painter, QRectF(self.rect()), self.badge)
        painter.end()


def _paint_badge(painter: QPainter, area: QRectF, badge: dict) -> None:
    """The sign that a change is being applied (hold): at the window's centre, a rounded card with the
    change's name and a bar that fills as the change goes, at the opacity it has faded in to (tick_badges).
    Drawn with the old theme's colours and font, taken before the change, so nothing of the restyle shows."""
    from PySide6.QtGui import QColor, QFontMetricsF, QPen

    alpha = min(1.0, max(0.0, float(badge.get("alpha", 1.0))))
    font = badge["font"]
    metrics = QFontMetricsF(font)
    unit = max(1.0, metrics.height())
    text = badge["text"]
    width = max(metrics.horizontalAdvance(text) + 3.0 * unit, 11.0 * unit)
    height = 3.2 * unit
    card = QRectF(area.center().x() - width / 2.0, area.center().y() - height / 2.0, width, height)
    badge["rect"] = card.adjusted(-2.0, -2.0, 2.0, 2.0).toAlignedRect()     # what tick_badges repaints
    if alpha <= 0.0:
        return
    painter.save()
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setOpacity(alpha)
    painter.setFont(font)
    bg = QColor(badge["bg"])
    painter.setPen(QPen(QColor(badge["edge"]), 1.0))
    painter.setBrush(bg)
    painter.drawRoundedRect(card, 0.5 * unit, 0.5 * unit)
    painter.setPen(QColor(badge["fg"]))
    painter.drawText(QRectF(card.left(), card.top() + 0.45 * unit, card.width(), 1.4 * unit),
                     int(Qt.AlignHCenter | Qt.AlignVCenter), text)
    track = QRectF(card.left() + 1.2 * unit, card.bottom() - 0.95 * unit, card.width() - 2.4 * unit,
                   max(2.0, 0.2 * unit))
    painter.setPen(Qt.NoPen)
    rail = QColor(badge["fg"])
    rail.setAlphaF(0.18)
    painter.setBrush(rail)
    painter.drawRoundedRect(track, track.height() / 2.0, track.height() / 2.0)
    done = QRectF(track)
    done.setWidth(max(track.height(), track.width() * min(1.0, max(0.0, float(badge.get("shown", 0.0))))))
    painter.setBrush(QColor(badge["accent"]))
    painter.drawRoundedRect(done, track.height() / 2.0, track.height() / 2.0)
    painter.restore()


def _plain(index):
    """A persistent index as a plain one (None stays None)."""
    return QModelIndex(index) if isinstance(index, QPersistentModelIndex) else index


def _same_model(index, view) -> bool:
    """``index`` is a row of ``view``'s own model. The rows under the pointer are kept per list by the
    list's id, and a list that is gone can leave its id to a new one: a row kept for the old list is
    never faded on the new one."""
    if index is None or not index.isValid():
        return True
    try:
        import shiboken6

        return shiboken6.getCppPointer(index.model())[0] == shiboken6.getCppPointer(view.model())[0]
    except Exception:  # noqa: BLE001
        return False


def _own_layer(widget: QWidget):
    """The control's own fade layer (not one of a list's row layers), or None."""
    for child in widget.children():
        if isinstance(child, _Layer) and not child.row:
            return child
    return None


class _Fade:
    __slots__ = ("layer", "start", "duration", "from_opacity", "still", "grace", "quick")

    def __init__(self, layer: _Layer, duration: int, from_opacity: float = 1.0, still=None):
        self.layer = layer
        self.start = time.perf_counter()
        self.duration = max(1, int(duration))
        self.from_opacity = from_opacity
        self.still = still          # a check that the picture is still where it was (a list not scrolled)
        self.grace = 0              # late frames a page fade is forgiven at its start (PAGE_GRACE_TICKS)
        self.quick = False          # a page, an area or a drawer's content: it moves from its first frame (_ease_quick)


class _Fader(QObject):
    """The one timer and the fades it drives, and the filter that starts them."""

    def __init__(self, app: QApplication):
        super().__init__(app)
        # a control's own fade under id(control), a list row's under (id(viewport), row, parent)
        self.fades: dict[object, tuple[QWidget, _Fade]] = {}
        self.timer = QTimer(self)
        self.timer.setInterval(TICK_MS)
        self.timer.setTimerType(Qt.PreciseTimer)    # Windows' coarse timer steps unevenly
        self.timer.timeout.connect(self.tick)
        self.started = 0                 # fades begun (a counter)
        self.hovered: dict[int, object] = {}     # per list, the row under the pointer

    # --- the fades -------------------------------------------------------------------------------
    def begin(self, widget: QWidget, picture, duration: int, origin=None, part: QRect | None = None,
              still=None, cheap: bool = False, from_opacity: float = 1.0, after=None, grace: int = 0,
              key=None, quick: bool = False) -> None:
        """Lay ``picture`` (the control's old look) over ``widget`` and fade it out over ``duration``.
        ``origin``: where ``snapshot`` took it, for a pixel exact picture (None: drawn over the control).
        ``key``: a list row's own fade (``_row_key``), beside the other rows' (None: the control's one fade).
        ``quick``: the change moves from its first frame (``_ease_quick``)."""
        if isinstance(picture, tuple):
            picture, origin = picture
        own = id(widget) if key is None else key
        if picture is None or picture.isNull() or resting(cheap):
            # no fade (the picture broke the budget, or the fades rest): the control shows its true look
            # now, and an older fade on it ends too, so no old picture lies over the new look
            if key is None:
                self.finish(widget)
            else:
                self._end(key)
            return
        entry = self.fades.get(own)
        if entry is not None:
            layer = entry[1].layer
        elif key is not None:
            layer = self._row_layer(widget)
        else:
            layer = _own_layer(widget) or _Layer(widget)
        layer.picture = picture
        layer.origin = origin
        layer.hole = None
        if layer.live is not None:
            layer.live = None
            layer.clearMask()
        if isinstance(after, tuple) and after[0] is not None and not after[0].isNull() and part is None:
            layer.set_after(after[0], after[1])
        else:
            layer.set_after(None, None)
        layer.opacity = from_opacity
        layer.setGeometry(QRect(part) if part is not None else widget.rect())
        layer.raise_()
        layer.show()
        layer.update()
        fade = _Fade(layer, duration, from_opacity, still=still)
        fade.grace = max(0, int(grace))
        # a page, an area or a drawer's content changing at a click (a fade with grace, a solid one
        # with a picture of the new look, or a cheap one): the change shows in the very first paint
        # after the click. The fade's clock starts one tick back and the layer is laid at that tick's
        # opacity, about 16 percent of the way, instead of the old picture whole for a frame
        fade.quick = bool(quick) or fade.grace > 0 or layer.after is not None or bool(cheap)
        if fade.quick:
            fade.start -= TICK_MS / 1000.0
            layer.opacity = from_opacity * (1.0 - _ease_quick(TICK_MS / fade.duration))
        self.fades[own] = (widget, fade)
        self.started += 1
        if not self.timer.isActive():
            self.last_tick = time.perf_counter()
            self.timer.start()

    def _end(self, key) -> None:
        """End one fade now (a control's, or one row's of a list)."""
        entry = self.fades.pop(key, None)
        if entry is None:
            return
        try:
            entry[1].layer.hide()
            entry[1].layer.picture = None
            entry[1].layer.set_after(None, None)
        except RuntimeError:
            pass
        if not self.fades:
            self.timer.stop()

    def row_keys(self, widget: QWidget) -> list:
        """The keys of the row fades running on ``widget`` (a list's viewport)."""
        wid = id(widget)
        return [key for key in self.fades if isinstance(key, tuple) and key[0] == wid]

    def _row_layer(self, port: QWidget) -> "_Layer":
        """A row layer of ``port`` that no running fade uses (they are kept and used again), else a new one."""
        used = {id(entry[1].layer) for key, entry in self.fades.items() if isinstance(key, tuple) and key[0] == id(port)}
        for child in port.children():
            if isinstance(child, _Layer) and child.row and id(child) not in used:
                return child
        layer = _Layer(port)
        layer.row = True
        return layer

    def finish(self, widget: QWidget) -> None:
        """End the fade of ``widget`` now, and the fades of its rows (a list's): the control shows its own look."""
        self._end(id(widget))
        for key in self.row_keys(widget):
            self._end(key)

    def finish_all(self) -> None:
        for key in list(self.fades):
            self._end(key)

    last_tick = 0.0

    def tick(self) -> None:
        now = time.perf_counter()
        gap = (now - self.last_tick) * 1000.0 if self.last_tick else 0.0
        self.last_tick = now
        costs["worst_gap_ms"] = max(costs["worst_gap_ms"], gap)
        if gap > _budget(FRAME_BUDGET_MS):
            patient = [fade for _widget, fade in self.fades.values() if fade.grace > 0]
            if patient:
                # a page shown for the first time paints slowly once, right as its fade starts: the old
                # picture simply holds through that frame and the fade goes on from where it was
                held =min(gap, GRACE_HOLD_MS) / 1000.0     # never held longer than this per frame
                for _widget, fade in self.fades.values():
                    fade.start += held
                for fade in patient:
                    fade.grace -= 1
                costs["forgiven_ticks"] = costs.get("forgiven_ticks", 0) + 1
            else:
                # the window could not keep up (a run, a busy machine): every fade ends now on its true look
                _rest("late_ticks")
                self.finish_all()
                return
        for key, (widget, fade) in list(self.fades.items()):
            try:
                t = (now - fade.start) * 1000.0 / fade.duration
                if t >= 1.0 or not widget.isVisible() or (fade.still is not None and not fade.still()):
                    self._end(key)
                    continue
                fade.layer.opacity = fade.from_opacity * (1.0 - (_ease_quick(t) if fade.quick else _ease_out(t)))
                fade.layer.update()
            except RuntimeError:            # the control was deleted
                self.fades.pop(key, None)
        if not self.fades:
            self.timer.stop()

    # --- what starts them ----------------------------------------------------------------------
    @staticmethod
    def wants(obj) -> bool:
        if not isinstance(obj, _KINDS) or type(obj).__name__ in _OWN_FADE:
            return False
        if isinstance(obj, QLineEdit) and isinstance(obj.parentWidget(), (QComboBox, QAbstractSpinBox)):
            return False            # the text field inside a box: the box itself fades
        if obj.property("state_fade") is False:
            return False
        if not obj.isVisible() or not obj.isEnabled():
            return False            # a grayed control does not light up under the pointer
        size = obj.size()
        return 0 < size.width() * size.height() <= MAX_AREA

    def _focus_moves(self, obj) -> None:
        _focus_moves_impl(self, obj)

    @staticmethod
    def picture(widget: QWidget):
        """The control as it is on the screen now (with any fade on it, so a new fade starts there),
        pixel exact (``snapshot``)."""
        return snapshot(widget)

    # --- list rows ------------------------------------------------------------------------------
    @staticmethod
    def _view_of(obj):
        """The list whose rows ``obj`` shows (its viewport), else None."""
        parent = obj.parentWidget() if isinstance(obj, QWidget) else None
        if isinstance(parent, QAbstractItemView) and parent.viewport() is obj:
            return parent
        return None

    @staticmethod
    def _row_rect(view, index) -> QRect:
        if index is None or not index.isValid():
            return QRect()
        rect = view.visualRect(index)
        # the whole row, as the theme lights it (a list of one column, or a table's full row)
        return QRect(0, rect.top(), view.viewport().width(), rect.height())

    def _still(self, view):
        bars = (view.horizontalScrollBar(), view.verticalScrollBar())
        where = tuple(bar.value() for bar in bars)
        return lambda: tuple(bar.value() for bar in bars) == where

    def _row_fade(self, view, rect: QRect, duration: int) -> None:
        port = view.viewport()
        rect = rect.intersected(port.rect())
        if rect.isEmpty():
            return
        entry = self.fades.get(id(port))
        if entry is not None:
            rect = rect.united(entry[1].layer.geometry()).intersected(port.rect())
        picture, origin = snapshot(port, rect)
        if picture is not None and rect == port.rect():
            for key in self.row_keys(port):     # the picture holds the rows' fades as they are now
                self._end(key)
        self.begin(port, picture, duration, origin, part=rect, still=self._still(view))

    @staticmethod
    def _row_key(port, index):
        """What tells one row of a list from another (a table's cells of one row are one row)."""
        return (id(port), index.row(), index.internalId())

    def _rows_fade(self, view, left, entered, left_ms: int) -> None:
        """The pointer moved from row ``left`` to row ``entered`` (either may be None or invalid): each
        fades on its own picture, the row left out over ``left_ms``, the row reached in over ROW_IN_MS,
        both from their very first frame. One picture of both rows, taken again at every row, held the old
        light still while the pointer moved fast and let it jump only once it stopped (a user's
        recording of 13 December 2026, the model list): now the light follows the pointer, a fast
        pointer leaving a short fading trail.

        The row left dims from its first frame and trails off over ROW_OUT_MS (OutSine), whether the pointer
        went on to another row or out of the list. InOutSine over the row-in time held it lit and then dropped
        it, a blink at the end of every row of the trail that the same user found too sudden and too noticeable
        (14 December 2026)."""
        port = view.viewport()
        rows = []
        for index, ms, quick in ((left, left_ms, True), (entered, ROW_IN_MS, True)):
            if index is None or not index.isValid():
                continue
            rect = self._row_rect(view, index).intersected(port.rect())
            if not rect.isEmpty():
                rows.append((self._row_key(port, index), rect, ms, quick))
        # every picture first, so each holds the screen as it is now, then the layers
        pictures = [snapshot(port, rect) for _key, rect, _ms, _quick in rows]
        for (key, rect, ms, quick), (picture, origin) in zip(rows, pictures):
            self.begin(port, picture, ms, origin, part=rect, still=self._still(view), key=key, quick=quick)

    def _list_event(self, view, kind, event) -> None:
        port = view.viewport()
        key = id(view)
        if kind in (QEvent.HoverMove, QEvent.HoverEnter, QEvent.MouseMove):
            pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
            index = view.indexAt(pos)
            # kept as a persistent index: a list refilled since (the model list after an install) never
            # leaves a row that is gone to be asked about
            before = _plain(self.hovered.get(key))
            if not _same_model(before, view):
                before = None
            had = before is not None and before.isValid()
            same = had and index.isValid() and self._row_key(port, before) == self._row_key(port, index)
            if same or (not index.isValid() and not had):
                return
            self.hovered[key] = QPersistentModelIndex(index)
            self._rows_fade(view, before, index, ROW_OUT_MS)
        elif kind in (QEvent.HoverLeave, QEvent.Leave):
            before = _plain(self.hovered.pop(key, None))
            if not _same_model(before, view):
                before = None
            if before is not None and before.isValid():
                self._rows_fade(view, before, None, ROW_OUT_MS)
        elif kind == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
            pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
            index = view.indexAt(pos)
            if index.isValid() and index.data(Qt.CheckStateRole) is not None:
                # a tick: never under a full picture of the row as it was.
                # It fades on the release (_tick_row)
                self.finish(port)
                return
            rect = port.rect()
            if rect.width() * rect.height() <= MAX_LIST_AREA:
                self._row_fade(view, rect, SELECT_MS)
        elif kind == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
            pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
            index = view.indexAt(pos)
            if index.isValid() and index.data(Qt.CheckStateRole) is not None:
                self._tick_row(view, index)
        elif kind in (QEvent.Wheel, QEvent.KeyPress, QEvent.Resize):
            self.finish(port)

    def _tick_row(self, view, index) -> None:
        """A list row's tick about to change (the view toggles it on this release): the row as it is
        now fades out from half strength over the new tick (TICK_FADE_MS). A release that changes
        nothing fades a picture of the same look, which shows nothing."""
        port = view.viewport()
        rect = self._row_rect(view, index).intersected(port.rect())
        if rect.isEmpty():
            return
        picture, origin = snapshot(port, rect)
        self.begin(port, picture, TICK_FADE_MS, origin, part=rect, still=self._still(view),
                   from_opacity=TICK_FROM)

    def _tick_box(self, box) -> None:
        """A check box or a radio button about to toggle: its look now fades out from half strength
        over the new tick (TICK_FADE_MS), so the tick is there at once and still eases in."""
        if not isinstance(box, (QCheckBox, QRadioButton)) or not self.wants(box):
            return
        self.begin(box, self.picture(box), TICK_FADE_MS, from_opacity=TICK_FROM)

    # --- pages a check box changes ----------------------------------------------------------------
    @staticmethod
    def _page_of(widget: QWidget):
        """The part of the window a check box or a switch can change: its page in a scrolled page, or
        the widest group around it that is still a part of the window (never the whole main window)."""
        best = None
        node = widget.parentWidget()
        while node is not None and not node.isWindow():
            window = node.window()
            if isinstance(window, QMainWindow) and node is window.centralWidget():
                break               # never the whole main window (the banner moves under it)
            holder = node.parentWidget()
            if holder is not None and isinstance(holder.parentWidget(), QScrollArea):
                # the page inside a scroll area: its visible part (the viewport), however long the page
                # is, so a long page's options still fade
                port = holder.size()
                if port.width() * port.height() <= MAX_PAGE_AREA:
                    return holder
            size = node.size()
            if size.width() * size.height() > MAX_PAGE_AREA:
                break
            best = node
            holder = node.parentWidget()
            if holder is not None and isinstance(holder.parentWidget(), QScrollArea):
                break               # the page inside a scroll area: what can change is on it
            node = holder
        return best

    _warmed: set = set()

    def _warm_later(self, box) -> None:
        """Picture the page ``box`` changes once, a moment after the pointer came onto it, so the page's
        first grey-out fade has a quick picture (PAGE_GRAB_BUDGET_MS). Never during a run, never twice."""
        page = self._page_of(box)
        if page is None or id(page) in self._warmed:
            return
        self._warmed.add(id(page))
        page.destroyed.connect(lambda _=None, key=id(page): self._warmed.discard(key))

        def warm():
            try:
                if active() and not resting() and box.underMouse() and page.isVisible() and not _busy():
                    snapshot(page, budget_ms=PAGE_GRAB_BUDGET_MS)
                else:
                    self._warmed.discard(id(page))      # try again on the next visit
            except RuntimeError:
                pass

        QTimer.singleShot(WARM_DELAY_MS, box, warm)

    def _page_fade(self, button) -> None:
        # check boxes and radio buttons, the controls that make options available or gray them out
        # (never the workflow tabs or the banner's switch: those change the whole window)
        if not isinstance(button, (QCheckBox, QRadioButton)):
            return
        page = self._page_of(button)
        if page is None or not page.isVisible():
            return
        picture, origin = snapshot(page, budget_ms=PAGE_GRAB_BUDGET_MS)
        still = None
        scroll = page.parentWidget()
        if isinstance(scroll, QScrollArea) and scroll.viewport() is page:
            still = self._still(scroll)     # a scroll during the fade ends it: the picture would lie
        self.begin(page, picture, ENABLE_MS, origin, still=still)
        entry = self.fades.get(id(page))
        if entry is not None:
            # the box itself is not covered: its tick shows at once, its options fade around it
            entry[1].layer.hole = QRect(button.mapTo(page, QPoint(0, 0)), button.size())
            entry[1].layer.update()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        kind = event.type()
        if kind not in _WATCHED:
            return False
        view = self._view_of(obj)
        if view is not None:
            if active() or kind in _ENDS or kind == QEvent.Wheel:
                try:
                    self._list_event(view, kind, event)
                except RuntimeError:
                    pass
            return False
        if kind in _ROWS:
            return False
        if kind == QEvent.KeyPress and isinstance(obj, QAbstractItemView):
            self.finish(obj.viewport())
            return False
        if kind == QEvent.Show and isinstance(obj, QWidget) and obj.inherits("QComboBoxPrivateContainer"):
            box = obj.parentWidget()        # a list opened: its box shows its open look at once
            if box is not None and id(box) in self.fades:
                self.finish(box)
            return False
        if kind == QEvent.KeyRelease:
            # Qt toggles a check box on the Space release, as on the mouse's: the page is pictured now,
            # before the button handles it, so the options it greys or frees fade too
            if (isinstance(obj, (QCheckBox, QRadioButton)) and event.key() == Qt.Key_Space
                    and not event.isAutoRepeat() and active() and obj.isEnabled() and obj.isDown()):
                try:
                    self._tick_box(obj)
                    self._page_fade(obj)
                except RuntimeError:
                    pass
            return False
        if kind in (QEvent.Hide, QEvent.Move, QEvent.Resize, QEvent.KeyPress, QEvent.EnabledChange):
            if id(obj) in self.fades:
                self.finish(obj)
            elif kind == QEvent.KeyPress and isinstance(obj, QWidget):
                parent = obj.parentWidget()     # an editable box's text field
                if parent is not None and id(parent) in self.fades:
                    self.finish(parent)
            return False
        if kind not in _STARTS:
            return False
        if (kind == QEvent.MouseButtonRelease and isinstance(obj, QLabel) and event.button() == Qt.LeftButton
                and active()
                and isinstance(obj.buddy(), QAbstractButton) and obj.buddy().isCheckable() and obj.buddy().isEnabled()):
            try:
                self._tick_box(obj.buddy())
                self._page_fade(obj.buddy())      # a check box's wrapping label (CheckRow) toggles it
            except RuntimeError:
                pass
            return False
        if not obj.isWidgetType() or not self.wants(obj) or not active():
            return False
        try:
            # the picture is taken before the control handles the event. On Qt 6,
            # when Enter reaches the control it still shows its rest look, and when Leave reaches
            # it, its hover look (by HoverLeave it has already gone back), so these two are the moments
            if kind == QEvent.Enter and isinstance(obj, (QCheckBox, QRadioButton)):
                self._warm_later(obj)
            if kind == QEvent.Enter:
                self.begin(obj, self.picture(obj), HOVER_IN_MS)
            elif kind == QEvent.Leave:
                self.begin(obj, self.picture(obj), HOVER_OUT_MS)
            elif isinstance(obj, QComboBox):
                # its list opens on the press: the box shows its open look at once (the list's sides
                # are copied from the box's edge as it is then, popup_motion._make_frame)
                self.finish(obj)
            elif isinstance(obj, (QLineEdit, QAbstractSpinBox)):
                if kind == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
                    self._focus_moves(obj)
            elif event.button() == Qt.LeftButton:
                duration = PRESS_MS if kind == QEvent.MouseButtonPress else RELEASE_MS
                if kind == QEvent.MouseButtonPress:
                    self._focus_moves(obj)
                if kind == QEvent.MouseButtonRelease and isinstance(obj, (QCheckBox, QRadioButton)):
                    self._tick_box(obj)     # the tick shows at once and eases in (TICK_FADE_MS)
                else:
                    self.begin(obj, self.picture(obj), duration)
                if kind == QEvent.MouseButtonRelease and isinstance(obj, QAbstractButton) and obj.rect().contains(
                        event.position().toPoint()):
                    self._page_fade(obj)
        except RuntimeError:
            pass
        return False


def _focus_moves_impl(fader: "_Fader", obj) -> None:
    """A click is about to move the keyboard focus: the control losing it and the one gaining it
    show or drop their focus edge, so both fade from their look now."""
    leaving = QApplication.focusWidget()
    for widget in {leaving, obj}:
        if widget is None or not isinstance(widget, QWidget):
            continue
        if isinstance(widget, QLineEdit) and isinstance(widget.parentWidget(), (QComboBox, QAbstractSpinBox)):
            widget = widget.parentWidget()
        if widget is obj and not isinstance(widget, (QLineEdit, QAbstractSpinBox)):
            continue            # a button's own press fade is begun by the caller
        if fader.wants(widget) and id(widget) not in fader.fades:
            fader.begin(widget, fader.picture(widget), HOVER_IN_MS)


def finish(widget: QWidget) -> None:
    """End any fade on ``widget`` now (before something copies its pixels)."""
    if _fader is not None and widget is not None:
        _fader.finish(widget)


def new_look(widget: QWidget):
    """A picture of ``widget`` as it is now, after a change, for a solid fade (``_Layer.after``): any
    fade on it is ended first, so the picture is its own look. (None, None) when no picture may be taken."""
    if _fader is None:
        return None, None
    _fader.finish(widget)
    # quiet: a slow picture of the new look (a page drawn for the first time) does not rest the fades,
    # the fade then runs without it, the old picture over the live page
    return snapshot(widget, budget_ms=PAGE_GRAB_BUDGET_MS, quiet=True)


# Flipping fast through tabs must show no lag: a page or an area clicked while its
# last fade still runs fades in this long at most, so a run of quick clicks keeps up with the hand.
FLIP_MS = 60


def current_look(widget: QWidget):
    """What ``widget`` shows now while a solid fade runs on it, made from the fade's own two pictures
    (the new look, the old one over it at the fade's opacity) instead of a new picture of the window:
    the same pixels at a fraction of the cost (a page or a mode clicked again mid fade).
    (None, None) when there is no such fade."""
    if _fader is None or widget is None:
        return None, None
    entry = _fader.fades.get(id(widget))
    if entry is None:
        return None, None
    layer = entry[1].layer
    try:
        if _busy():
            return None, None
        after, picture = layer.after, layer.picture
        if after is None or picture is None or after.isNull() or picture.isNull() or layer.hole is not None \
                or after.size() != picture.size() or layer.geometry() != widget.rect() \
                or (layer.origin is None) != (layer.after_origin is None) \
                or (layer.origin is not None and layer.origin != layer.after_origin):
            return None, None
        began = time.perf_counter()
        look = QPixmap(after)
        painter = QPainter(look)
        painter.setOpacity(max(0.0, min(1.0, layer.opacity)))
        painter.drawPixmap(0, 0, picture)
        painter.end()
        look.setDevicePixelRatio(after.devicePixelRatio())
        costs["composed"] = costs.get("composed", 0) + 1
        costs["worst_compose_ms"] = max(costs.get("worst_compose_ms", 0.0), (time.perf_counter() - began) * 1000.0)
        return look, layer.after_origin
    except Exception:  # noqa: BLE001 (no composed picture: a real one is taken)
        return None, None


def flip_ms(widget: QWidget, ms: int) -> int:
    """``ms``, or FLIP_MS when ``widget`` is clicked again while its last fade still runs."""
    return min(ms, FLIP_MS) if fading(widget) else ms


def change(widget: QWidget, apply, ms: int = HOVER_IN_MS, solid: bool = False) -> None:
    """Fade ``widget`` from its look now to the look ``apply()`` gives it (a property set and the
    style polished again, for example). Instant when fades are off. ``solid``: for a whole page, the new
    look is pictured too and the fade repaints nothing beneath it (``_Layer.after``)."""
    if _fader is None or not active() or widget is None or not widget.isVisible():
        apply()
        return
    picture = (None, None)
    if solid:
        ms = flip_ms(widget, ms)
        picture = current_look(widget)
    if picture[0] is None:
        picture = snapshot(widget)
    began = time.perf_counter()
    apply()
    if solid and picture[0] is not None and (time.perf_counter() - began) * 1000.0 <= SLOW_APPLY_MS:
        _fader.begin(widget, picture, ms, after=new_look(widget), grace=PAGE_GRACE_TICKS)
        return
    _fader.begin(widget, picture, ms, grace=PAGE_GRACE_TICKS if solid else 0)


# A window the Text Size makes larger or smaller changes size while the theme change still holds the GUI
# thread: Windows shows the new size at once and the part the window has not painted yet black, under the old
# content, for as long as the restyle lasts. ``hold``
# lays the old look over the window whole before the change, and repaints it at once, stretched over the new
# size, whenever the window changes size, so no black part ever shows. The fade then takes the same layer over
# (Fader.begin finds it), or ``unhold`` takes it away.
_held: dict = {}
_hold_follower = None


class _HoldFollower(QObject):
    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Resize:
            layer = _held.get(id(obj))
            if layer is not None:
                try:
                    if layer.size() != obj.size():
                        layer.origin = None             # no longer pixel for pixel: drawn stretched
                        layer.setGeometry(obj.rect())
                        layer.raise_()
                        layer.repaint()                 # now, not after the restyle
                except RuntimeError:
                    pass
        return False


def hold(widget: QWidget, picture, badge: dict | None = None) -> None:
    """Lay ``picture`` (a ``snapshot``) over ``widget`` whole and keep it there through a change, following
    the widget's size, until ``unhold`` or a fade begun on the widget takes it over. ``badge``: the sign
    that the change is being applied, painted over it at once (_paint_badge, set_progress)."""
    global _hold_follower
    if widget is None:
        return
    pix, origin = picture if isinstance(picture, tuple) else (picture, None)
    if pix is None or pix.isNull():
        return
    try:
        layer = _own_layer(widget) or _Layer(widget)
        if layer.live is not None:
            layer.live = None
            layer.clearMask()
        layer.picture, layer.origin, layer.hole = pix, origin, None
        layer.set_after(None, None)
        layer.setAttribute(Qt.WA_OpaquePaintEvent, True)     # covers the window whole: nothing beneath paints
        layer.opacity = 1.0
        layer.badge = dict(badge) if badge else None
        if layer.badge is not None:
            # it starts unseen and fades in as the change goes on (tick_badges): the layer itself shows the very
            # look that is on the screen, so laying it costs no paint
            layer.badge.update({"t0": time.perf_counter(), "alpha": 0.0, "shown": 0.0, "floor": 0.0})
        layer.setGeometry(widget.rect())
        layer.raise_()
        layer.show()
        if _hold_follower is None:
            _hold_follower = _HoldFollower(QApplication.instance())
        widget.installEventFilter(_hold_follower)
        _held[id(widget)] = layer
    except RuntimeError:
        pass


# The card shown while a theme is applied fades in and out slowly and shows only for as long as it
# needs to, and its bar moves evenly, not in one jump per
# part of the restyle. The restyle is Qt's own work and holds the GUI thread throughout, but Qt does send
# events to every widget while it runs. A few widgets, spread over the application (SAMPLE_WIDGETS), get a
# small filter for the change (watch_change): on their events, at most once a refresh, it fades the card in a
# step and moves the bar on by the time gone against the time the change is expected to take, repainting
# only the card. The card fades out with the old look (it is part of the picture the fade starts from).
BADGE_DELAY_S = 0.06            # a change quicker than this never shows the card
BADGE_FADE_IN_S = 0.18
BADGE_FRAME_S = 1.0 / 40.0
SAMPLE_WIDGETS = 120
_rate = {"s_per_widget": 0.00055}   # the first estimate, about half a millisecond a widget on slow hardware (note_change_s corrects it)


def expected_change_s(widgets: int) -> float:
    return max(0.2, _rate["s_per_widget"] * max(1, int(widgets)))


def note_change_s(seconds: float, widgets: int) -> None:
    """How long a change took, so the next card's bar keeps the machine's own pace (between half and double)."""
    if widgets > 0 and seconds > 0.0:
        measured = seconds / widgets
        # up to 3 ms a widget: the one-call restyle (UVR6_FAST_RESTYLE off) takes about 2 ms a widget
        _rate["s_per_widget"] = min(0.003, max(0.00025, 0.5 * _rate["s_per_widget"] + 0.5 * measured))


MAC_SHOW_EVERY_S = 0.05    # macOS: the card is put on the screen at most this often during a change
_mac_shown_at = [0.0]
_mac_show = None       # macOS: (send, displayIfNeeded, CATransaction, flush), made once (False: not to be had)


def _show_now(widget) -> None:
    """macOS: puts what was just painted into ``widget``'s window on the screen at once. While a change holds
    the GUI thread, macOS draws nothing new until the thread is free again, so the card was painted and never
    seen (measured 16 December 2026, on an Intel Mac and through Rosetta). The window is asked to draw now
    and Core Animation to commit. Elsewhere and on any doubt: nothing."""
    global _mac_show
    if _mac_show is False:
        return
    if _mac_show is None:
        _mac_show = False
        import sys
        if sys.platform != "darwin":
            return
        try:
            import ctypes
            import ctypes.util

            ctypes.CDLL("/System/Library/Frameworks/QuartzCore.framework/QuartzCore")
            objc = ctypes.CDLL(ctypes.util.find_library("objc"))
            objc.objc_getClass.restype = ctypes.c_void_p
            objc.objc_getClass.argtypes = [ctypes.c_char_p]
            objc.sel_registerName.restype = ctypes.c_void_p
            objc.sel_registerName.argtypes = [ctypes.c_char_p]
            send = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
            parts = (send, objc.sel_registerName(b"window"), objc.sel_registerName(b"displayIfNeeded"),
                     objc.objc_getClass(b"CATransaction"), objc.sel_registerName(b"flush"))
            if all(parts[1:]):
                _mac_show = parts
        except Exception:  # noqa: BLE001
            _mac_show = False
            return
    if not _mac_show:
        return
    now = time.perf_counter()
    if now - _mac_shown_at[0] < MAC_SHOW_EVERY_S:
        return
    _mac_shown_at[0] = now
    send, window_sel, display_sel, transaction, flush_sel = _mac_show
    try:
        from PySide6.QtGui import QGuiApplication

        if QGuiApplication.platformName() != "cocoa":
            return
        top = widget.window()
        view = int(top.winId()) if top is not None else 0
        ns_window = send(view, window_sel) if view else None
        if ns_window:
            send(ns_window, display_sel)
        send(transaction, flush_sel)
    except Exception:  # noqa: BLE001
        pass

def tick_badges(force: bool = False) -> None:
    now = time.perf_counter()
    if not force and now - _ticker_state["last"] < BADGE_FRAME_S:
        return
    _ticker_state["last"] = now
    for layer in list(_held.values()):
        try:
            badge = layer.badge
            if badge is None or not layer.isVisible():
                continue
            gone = now - badge["t0"]
            alpha = _smooth((gone - badge.get("delay", BADGE_DELAY_S)) / BADGE_FADE_IN_S)
            expected = max(0.05, badge.get("expected", 1.0))
            by_time = 0.95 * (1.0 - (1.0 - min(1.0, gone / expected)) ** 1.4)
            if gone > expected:
                # a change slower than expected: the bar creeps on toward the end rather than standing at 95 %
                by_time += 0.045 * (1.0 - math.exp(-(gone - expected) / expected))
            shown = max(badge["shown"], badge["floor"], by_time)
            if abs(alpha - badge["alpha"]) < 0.02 and shown - badge["shown"] < 0.004:
                continue
            badge["alpha"], badge["shown"] = alpha, min(1.0, shown)
            rect = badge.get("rect")
            if rect is not None and not rect.isEmpty():
                layer.repaint(rect)     # the card only: a few hundred thousand pixels at most
            else:
                layer.repaint()
            _show_now(layer)
        except RuntimeError:
            continue


_ticker_state = {"last": 0.0, "filter": None, "watched": []}


class _ChangeTicker(QObject):
    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if _held:
            tick_badges()
        return False


def watch_change() -> None:
    """Let the card move while a change holds the GUI thread (see above): until ``unwatch_change``."""
    unwatch_change()
    if not any(layer.badge is not None for layer in _held.values()):
        return
    if _ticker_state["filter"] is None:
        _ticker_state["filter"] = _ChangeTicker(QApplication.instance())
    ticker = _ticker_state["filter"]
    try:
        widgets = [w for w in QApplication.allWidgets() if not isinstance(w, _Layer)]
    except RuntimeError:
        return
    step = max(1, len(widgets) // SAMPLE_WIDGETS)
    watched = []
    for w in widgets[::step]:
        try:
            w.installEventFilter(ticker)
            watched.append(w)
        except RuntimeError:
            continue
    _ticker_state["watched"] = watched


def unwatch_change() -> None:
    ticker = _ticker_state["filter"]
    for w in _ticker_state["watched"]:
        try:
            w.removeEventFilter(ticker)
        except RuntimeError:
            continue
    _ticker_state["watched"] = []


def set_progress(value: float) -> None:
    """The change has come at least this far (0 to 1, by its time): the bar never shows less from here on.
    Called between the parts of a change that hold the GUI thread."""
    for layer in list(_held.values()):
        try:
            if layer.badge is not None:
                layer.badge["floor"] = max(layer.badge["floor"], float(value))
        except RuntimeError:
            continue
    tick_badges(force=True)


def held_picture(widget: QWidget):
    """What the held layer over ``widget`` shows now (the old look, its sign and all, at the widget's size),
    for the fade that takes over from it, or None."""
    layer = _held.get(id(widget))
    if layer is None:
        return None
    try:
        if layer.badge is None or not layer.isVisible():
            return None
        if layer.badge.get("alpha", 0.0) <= 0.0:
            return None         # the card never showed: the plain old look, pixel for pixel
        return layer.grab()
    except RuntimeError:
        return None


def unhold(widget: QWidget) -> None:
    """Take away the picture ``hold`` laid over ``widget``, unless a fade has taken it over."""
    layer = _held.pop(id(widget), None)
    if layer is None:
        return
    try:
        if _hold_follower is not None:
            widget.removeEventFilter(_hold_follower)
        if _fader is None or id(widget) not in _fader.fades:
            layer.hide()
            layer.picture = None
            layer.set_after(None, None)
    except RuntimeError:
        pass


def soften(widget: QWidget, factor: int = 12) -> None:
    """Make the solid fade running on ``widget`` go through focus: the new look's picture made ``factor``
    times smaller and drawn back up to its size (a soft blur at the cost of two scalings, a few
    milliseconds), shown between the old look and the sharp new one (_Layer.paintEvent). A change of font or
    Text Size, where the two looks' text lies in different places (the theme change, main_window)."""
    if _fader is None or widget is None:
        return
    entry = _fader.fades.get(id(widget))
    if entry is None:
        return
    layer = entry[1].layer
    after = layer.after
    if after is None or after.isNull():
        return
    w, h = after.width(), after.height()
    small = after.scaled(max(1, w // max(2, int(factor))), max(1, h // max(2, int(factor))),
                         Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    soft = small.scaled(w, h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    soft.setDevicePixelRatio(after.devicePixelRatio())
    layer.soft = soft
    layer.update()


def leave_live(widget: QWidget, part: QWidget) -> None:
    """Leave ``part`` (a child of ``widget``) out of the fade running on ``widget``: the layer gets a mask
    without it, so ``part`` paints itself live through the whole fade. The mode selector during a mode
    change, so a click on it answers at once: the fade's two pictures, both taken before the clicked
    button's own fade has moved, would otherwise cover it for the length of the fade. Unlike ``hole`` this leaves out the new look's picture too, so it works on a solid fade."""
    if _fader is None or widget is None or part is None:
        return
    entry = _fader.fades.get(id(widget))
    if entry is None:
        return
    layer = entry[1].layer
    try:
        if not part.isVisible() or not widget.isAncestorOf(part):
            return
        rect = QRect(part.mapTo(widget, QPoint(0, 0)), part.size())
        layer.live = rect
        layer.setMask(QRegion(layer.rect()).subtracted(QRegion(rect.translated(-layer.pos()))))
        part.update()
    except RuntimeError:
        pass


def fading(widget: QWidget) -> bool:
    """Whether ``widget`` is fading now."""
    return _fader is not None and (id(widget) in _fader.fades or bool(_fader.row_keys(widget)))


def install(reduce_motion=None) -> "_Fader | None":
    """Start the fades for the whole application, once. ``reduce_motion()`` makes them instant."""
    global _fader, _reduce_motion
    if reduce_motion is not None:
        _reduce_motion = reduce_motion
    app = QApplication.instance()
    if app is None:
        return None
    if _fader is None:
        _fader = _Fader(app)
        from uvr6.ui import event_hub

        event_hub.install(_fader, _WATCHED, app)
        # the help hints fade in and out: Qt's own tooltip fade shows nothing on Windows, tip_fade fades the hint window itself
        from uvr6.ui import tip_fade

        tip_fade.install()
        from uvr6.ui import theme

        theme.lift_during_restyle(_fader)
    return _fader


__all__ = ["HOVER_IN_MS", "HOVER_OUT_MS", "PRESS_MS", "RELEASE_MS", "active", "change", "fading", "finish",
           "install", "set_enabled"]
