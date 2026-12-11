"""Soft cross-fades when a window changes what it shows: a subtle fade from one page of the Settings
Guide or the Help Guide into the next, and the same for the main window's modes and its audio tools,
all a hair shorter.

``switch`` changes a window's page (the Settings Guide, the Help Guide). ``crossfade`` changes a whole
area (the main window's content when the mode or the audio tool changes). Both picture what is on the
screen now, make the change and lay it out at once (a page built on its first visit is built and laid out
before the fade begins), then fade the old picture out over the new look on state_fade's one timer:

- a change mid fade starts from what is on the screen then, so quick clicks or held keys never leave a
  ghost or a half faded page (one picture per area, replaced);
- an area that changed size with the change is not faded (no picture where the layout moved), and one
  that is resized, moved or hidden during its fade ends it at once (state_fade's own rule);
- Reduce Motion, an offscreen run and UVR6_STATE_FADE=off change at once.

Skin only: no size, place or layout changes."""
from __future__ import annotations

import time

from PySide6.QtCore import QCoreApplication, QEvent

from uvr6.ui import state_fade

PAGE_MS = 135       # the tab fade's feel, a hair shorter
AREA_MS = 135       # the main window's audio tool changes, the same feel
MODE_MS = 70        # its mode changes, quicker: a longer fade
                    # feels like drag when switching modes
SETTINGS_MS = 100   # the Settings Guide's pages (the Help
                    # Guide keeps PAGE_MS). Its pages hold hundreds of controls, so its first frame comes
                    # later after the click than in the Help Guide, and a shorter fade makes up for it


def _lay_out_page(page) -> None:
    """``page`` laid out at its size before its first frame."""
    try:
        if page is None:
            return
        page.ensurePolished()
        layout = page.layout()
        if layout is not None:
            # a page built while hidden counts its layout as done with no size: done again, at its size
            layout.invalidate()
            layout.activate()
            if layout.geometry() != page.contentsRect():
                layout.setGeometry(page.contentsRect())
        QCoreApplication.sendPostedEvents(None, QEvent.LayoutRequest)
    except RuntimeError:
        pass


def _lay_out(stack) -> None:
    """The page now shown, laid out before its first frame."""
    try:
        _lay_out_page(stack.currentWidget())
    except RuntimeError:
        pass


def switch(stack, apply, ms: int = PAGE_MS) -> None:
    """Run ``apply()`` (which changes ``stack``'s page, and may scroll it) under a cross-fade from the
    page on the screen now. Instant when fades are off."""

    def run():
        apply()
        _lay_out(stack)

    state_fade.change(stack, run, ms, solid=True)


_busy = False


def _from_background(widget, fader, ms: int) -> None:
    """``widget``'s new look fades in from the window's background: a plain picture of the background,
    laid over it and faded out (no old picture, so nothing is shown where the layout moved)."""
    from PySide6.QtGui import QColor, QPixmap

    from uvr6.ui import theme

    try:
        if widget is None or not widget.isVisible() or widget.width() <= 0 or widget.height() <= 0:
            return
        ratio = widget.devicePixelRatioF() or 1.0
        picture = QPixmap(max(1, round(widget.width() * ratio)), max(1, round(widget.height() * ratio)))
        picture.setDevicePixelRatio(ratio)
        picture.fill(QColor(theme.current().bg))
        fader.begin(widget, picture, ms, cheap=True)     # no picture taken: runs even after a slow one
    except RuntimeError:
        pass


def crossfade(area, apply, ms: int = AREA_MS, inner=None, live=None) -> None:
    """Run ``apply()`` (a change inside ``area``) under a cross-fade from what ``area`` shows now. When
    ``area`` changes size with it (the window grew or shrank) the old picture would sit where the layout
    moved, so instead ``inner`` (the options pane) fades its new look in from the background, and with no
    ``inner`` nothing fades. Instant when fades are off. A crossfade asked for inside another (a mode
    change that also places an audio tool) is part of the outer one."""
    global _busy
    fader = getattr(state_fade, "_fader", None)
    if _busy or fader is None or area is None or not state_fade.active() or not area.isVisible():
        apply()
        return
    try:
        # clicked again mid fade (modes flipped fast): the shorter fade, and the look on the
        # screen made from the fade's own pictures instead of a new picture of the window
        ms = state_fade.flip_ms(area, ms)
        picture = state_fade.current_look(area)
        if picture[0] is None:
            picture = state_fade.snapshot(area)
        size = area.size()
    except RuntimeError:
        apply()
        return
    _busy = True
    began = time.perf_counter()
    try:
        apply()
        QCoreApplication.sendPostedEvents(None, QEvent.LayoutRequest)
    finally:
        _busy = False
    quick = (time.perf_counter() - began) * 1000.0 <= state_fade.SLOW_APPLY_MS
    try:
        if not area.isVisible() or area.size() != size:
            fader.finish(area)
            _from_background(inner, fader, ms)
            return
        # a solid fade: the new look pictured too, so no frame repaints the controls beneath
        fader.begin(area, picture, ms, after=state_fade.new_look(area) if quick and picture[0] is not None else None,
                    grace=state_fade.PAGE_GRACE_TICKS)
        if live is not None:
            state_fade.leave_live(area, live)       # the clicked selector shows its own change at once
    except RuntimeError:
        pass


MODEL_MS = 100      # the Advanced Controls drawer when another model changes what it holds
TEXT_MS = 90        # a label's words changing: a small fade, just enough to notice


def text_change(widget, apply, ms: int = TEXT_MS) -> None:
    """A label's or a bar's words changing (``apply()`` sets them) cross-fade from the old words. Not for
    text that changes many times a second (the console, a running percentage). Instant when fades are off
    or the widget is hidden. Not faded either when the words change the widget's size (a count going from
    9 to 10): the resize would cut the fade short, which reads as a jolt."""
    fader = getattr(state_fade, "_fader", None)
    if fader is None or widget is None or not state_fade.active() or not widget.isVisible():
        apply()
        return
    picture = state_fade.snapshot(widget)
    size = widget.size()
    apply()
    QCoreApplication.sendPostedEvents(None, QEvent.LayoutRequest)
    try:
        if widget.size() != size or not widget.isVisible():
            fader.finish(widget)
            return
        fader.begin(widget, picture, ms)
    except RuntimeError:
        pass


def crossfade_parts(parts, apply, ms: int = MODEL_MS) -> None:
    """``crossfade`` for a few separate parts at once (a drawer and its bar): each visible part is pictured,
    ``apply()`` runs once, and each part fades from its picture, or, where it changed size with the change,
    fades its new look in from the background (no picture where the layout moved). Instant when fades are off."""
    global _busy
    fader = getattr(state_fade, "_fader", None)
    shown = [p for p in parts if p is not None and p.isVisible()] if fader is not None else []
    if _busy or not shown or not state_fade.active():
        apply()
        return
    try:
        before = [(p, state_fade.snapshot(p), p.size()) for p in shown]
    except RuntimeError:
        apply()
        return
    _busy = True
    began = time.perf_counter()
    try:
        apply()
        QCoreApplication.sendPostedEvents(None, QEvent.LayoutRequest)
    finally:
        _busy = False
    quick = (time.perf_counter() - began) * 1000.0 <= state_fade.SLOW_APPLY_MS
    for part, picture, size in before:
        try:
            if not part.isVisible():
                fader.finish(part)
            elif part.size() != size:
                fader.finish(part)
                _from_background(part, fader, ms)
            else:
                fader.begin(part, picture, ms, after=state_fade.new_look(part) if quick and picture[0] is not None else None,
                            grace=state_fade.PAGE_GRACE_TICKS)
        except RuntimeError:
            continue


__all__ = ["PAGE_MS", "AREA_MS", "MODE_MS", "SETTINGS_MS", "MODEL_MS", "TEXT_MS", "switch", "crossfade", "crossfade_parts", "text_change"]
