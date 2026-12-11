"""Shared pieces of the options area.

Every workflow (Separation, Ensemble, Audio Tools) shows a three column
grid of labeled controls under the window's workflow selector. ModePanel
gives each workflow that grid (a FormGrid, which keeps every label band
and control edge of a row aligned), the controls bound to the shared
settings keys (the quick options cluster, the saved settings picker, the
model picker, the Output Stems choice) and the Advanced Controls drawer: a
full width disclosure bar under the grid and, when it is open, the
architecture tuning controls right beneath it, with the stem only toggles
of a multi stem model under those. Opening or closing the drawer never
moves the controls of the grid above it, the drawer only adds height
below, in a short slide (its maximum height is animated and the controls
inside sit at their final places from the first frame) that the next click
turns around, that a panel off the screen skips, and that the Reduce
motion setting turns off.

The drawer is bounded: its frame sits inside a
``BoundedDrawer`` whose height the window limits to what the screen has
room for. A drawer taller than that scrolls inside the bound, with a
scroll bar at its right, so no model, tool or setting can ever make the
window taller than the screen. The main surface itself never scrolls.
The drawer holds the three commonly useful advanced controls of a
workflow (three direct editing controls in one row, the
third of a separation model being the Inference Enhancements button that
opens a popup) and ends with a quiet "More ... Settings..." link to the
Settings Guide page that holds everything.

The row grammar: ``row(index, a, b, c)`` places one, two or
three controls as the peers of one row. Three peers take the grid's own
columns, one or two are laid out as equal peers from the left edge
(``FormGrid.set_row_peers``), so a two control row is two balanced peers
and never two cells of three with a hole at the end. The drawer's grid
shares the width equally (three equal peers under the bar), the main grid
keeps the panel's weights (its first column holds the main choice). A
drawer with one section has no heading row: the section's name is
painted on the disclosure bar instead, shut or open.

The quick options cluster (``quick_options``) is available, but no
workflow lays it out: a tool's own switches are peers of
its decision row (Off or On choices, compact menus), never check boxes
floating under it. GPU Conversion and Sample Mode are run options of the
whole application and live in the window's Run Options menu beside the
Start button, not in every workflow.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from PySide6.QtCore import (QAbstractAnimation, QEasingCurve, QEvent, QPoint, QPointF, QPropertyAnimation, QRect, QRectF, QSize, Qt,
                            QTimer, QVariantAnimation, Signal)
import shiboken6
from PySide6.QtGui import QColor, QFontMetrics, QFontMetricsF, QIcon, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollBar, QSizePolicy, QStyle, QStyleOptionButton,
    QStylePainter, QVBoxLayout, QWidget,
)

QWIDGETSIZE_MAX = (1 << 24) - 1   # Qt's "no maximum"
DRAWER_DURATION_MS = 160          # the drawer's open and close: short, and interrupted by the next click
# the least a bounded drawer shows (at scale 1.0): about one row of the drawer's controls (a label
# over most of its box), with the drawer's own scroll bar. Under it the whole options pane scrolls
# instead. Kept small, so that at a small window size the drawer still scrolls on its own:
# the rows above it never move and the wheel scrolls only the drawer.
MIN_DRAWER_HEIGHT = 48

from uvr6 import constants as c
from uvr6.ui import i18n, icons, rest_look, theme
from uvr6.ui import strings as S
from uvr6.ui.context import UIContext
from uvr6.ui.i18n import tr
from uvr6.ui.widgets.common import ModelCombo, OptionCombo, section_label
from uvr6.ui.widgets.form_grid import BAND_BOTH, BAND_CONTROL, FormGrid, LabeledControl
from uvr6.ui.widgets.menu_button import chevron_color, chevron_left
from uvr6.ui.widgets.stems import StemOutputCombo


class DrawerDotsButton(QPushButton):
    """The drawer's "..." button. A ghost: no border and no fill at rest, three dots in the section name's colour. A soft
    border and a faint fill fade in on hover and keyboard focus, and while its menu is open. The bar sizes
    and places it so the dots' centre sits on the middle of the section name's letters (``dots_y``, in this
    button's coordinates, a fraction of a pixel when that is where the letters' middle falls)."""

    FADE_MS = 120
    # the hover fill (no border, only a very subtle highlight): "neutral" the theme's raised surface,
    # "accent10" and "accent18" the accent at 10 and 18 percent
    HOVER = "neutral"
    HOVERS = ("neutral", "accent10", "accent18")

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)      # a click leaves no lit focus frame
        self.dots_y: float | None = None
        self.menu_open = False
        # it paints itself and the bar sizes it: the theme's button rules (their minimum height, the keyboard
        # focus one among them) never reach it, or it would grow taller after a Tab. A widget's own rules
        # beat the app's whatever their weight
        self.setStyleSheet("QPushButton { min-height: 0px; min-width: 0px; padding: 0px; border: none; "
                           "background: transparent; }")
        self._level = 0.0
        self._fade = QVariantAnimation(self)
        self._fade.setDuration(self.FADE_MS)
        self._fade.setEasingCurve(QEasingCurve.OutCubic)
        self._fade.valueChanged.connect(self._on_fade)
        # shown only while the drawer is open (the menu acts on the drawer's
        # contents), fading in and out. Hidden, it is out of the Tab order
        self._presence = 0.0
        self._present = False
        self._appear = QVariantAnimation(self)
        self._appear.setDuration(self.FADE_MS)
        self._appear.setEasingCurve(QEasingCurve.OutCubic)
        self._appear.valueChanged.connect(self._on_appear)
        self._appear.finished.connect(self._after_appear)

    def set_present(self, present: bool, animate: bool = True) -> None:
        """Show (fade in) or hide (fade out, then out of the Tab order)."""
        present = bool(present)
        if present == self._present and (self.isVisible() == present):
            return
        self._present = present
        self._appear.stop()
        self.setFocusPolicy(Qt.TabFocus if present else Qt.NoFocus)
        if present:
            self.setVisible(True)
        if not animate or not self.isVisible():
            self._on_appear(1.0 if present else 0.0)
            self._after_appear()
            return
        self._appear.setStartValue(self._presence)
        self._appear.setEndValue(1.0 if present else 0.0)
        self._appear.start()

    def is_present(self) -> bool:
        return self._present

    def follow(self, present: bool, opacity: float) -> None:
        """One frame of the drawer's own motion: the dots' opacity is how far open the drawer is
        (the fade lasts exactly as long as the drawer's open or close, so the two can
        never drift apart, and a click mid way turns both around from where they are). Out of the Tab
        order while on the way out."""
        self._appear.stop()
        self._present = bool(present)
        self.setFocusPolicy(Qt.TabFocus if self._present else Qt.NoFocus)
        if not self._present and self.hasFocus():
            self.clearFocus()
        if not self.isVisible():
            self.setVisible(True)
        self._on_appear(max(0.0, min(1.0, float(opacity))))

    def presence(self) -> float:
        """The dots' opacity, 0 hidden to 1 shown."""
        return self._presence

    def _on_appear(self, value) -> None:
        self._presence = float(value)
        self.update()

    def _after_appear(self) -> None:
        if not self._present:
            self.setVisible(False)

    def _on_fade(self, value) -> None:
        self._level = float(value)
        self.update()

    def level(self) -> float:
        """How far the hover look has faded in, 0 at rest to 1."""
        return self._level

    def hover_fill(self) -> QColor:
        t = theme.current()
        if self.HOVER == "accent10":
            fill = QColor(t.accent)
            fill.setAlphaF(0.10)
            return fill
        if self.HOVER == "accent18":
            fill = QColor(t.accent)
            fill.setAlphaF(0.18)
            return fill
        return QColor(t.bg_raised)

    def wants_look(self) -> bool:
        # at the Enter event Qt has not yet marked the button as under the pointer, and at Leave it still
        # has: the event itself says where the pointer is until Qt has settled (_settle_look)
        hovered = self._hover if self._hover is not None else self.testAttribute(Qt.WA_UnderMouse)
        return self.isEnabled() and (hovered or rest_look.focus_shown(self) or self.isDown() or self.menu_open)

    _hover: bool | None = None
    _next_ms: int | None = None

    def refresh_look(self, ms: int | None = None) -> None:
        """The hover look fades in and out like every other control's:
        state_fade's timings, in 120 ms, out 180, a press 60, its release 180, and its ease.
        Reduce Motion and a hidden button change at once."""
        from uvr6.ui import state_fade

        target = 1.0 if self.wants_look() else 0.0
        running = self._fade.state() == QAbstractAnimation.Running
        if abs(target - self._level) < 1e-6 and not running:
            return
        if running and abs(float(self._fade.endValue()) - target) < 1e-6:
            return                      # already on its way there (a settle check after the event)
        if ms is None:
            ms = self._next_ms
        if ms is None:
            ms = state_fade.HOVER_IN_MS if target > self._level else state_fade.HOVER_OUT_MS
        self._fade.stop()
        # out at once where the fades are off (the offscreen platform, Reduce Motion): never a lit button left
        animate = self.isVisible() and (state_fade.active() if target < self._level else not state_fade._reduce_motion())
        if not animate:
            self._on_fade(target)
            return
        self._fade.setDuration(max(1, int(ms)))
        self._fade.setEasingCurve(QEasingCurve.InOutSine)
        self._fade.setStartValue(self._level)
        self._fade.setEndValue(target)
        self._fade.start()

    def event(self, event) -> bool:
        if event.type() == QEvent.StyleChange:
            # the theme's button rules (the keyboard focus one among them) carry a minimum height: the bar
            # puts back the size it measured for the section name, or the button stays 9 px taller
            result = super().event(event)
            bar = self.parentWidget()
            place = getattr(bar, "_place_menu_button", None)
            if callable(place):
                place()
            return result
        if event.type() in (QEvent.Enter, QEvent.Leave, QEvent.FocusIn, QEvent.FocusOut, QEvent.EnabledChange,
                            QEvent.MouseButtonPress, QEvent.MouseButtonRelease):
            from uvr6.ui import state_fade

            result = super().event(event)
            kind = event.type()
            if kind == QEvent.Enter:
                self._hover = True
            elif kind == QEvent.Leave:
                self._hover = False
            self._next_ms = {QEvent.Enter: state_fade.HOVER_IN_MS, QEvent.Leave: state_fade.HOVER_OUT_MS,
                             QEvent.MouseButtonPress: state_fade.PRESS_MS,
                             QEvent.MouseButtonRelease: state_fade.RELEASE_MS}.get(kind)
            try:
                self.refresh_look()
            finally:
                self._next_ms = None
            bar = self.parentWidget()
            if bar is not None:
                bar.update()            # the bar's title follows (its hover look rests while the dots are busy)
            if kind == QEvent.Enter:
                # the Enter's word holds only until Qt has settled where the pointer is (an Enter with
                # no Leave after it, the button moved from under the pointer, must not leave it lit)
                from PySide6.QtCore import QTimer

                QTimer.singleShot(0, self._settle_look)
                QTimer.singleShot(60, self._settle_look)
            if event.type() in (QEvent.MouseButtonRelease, QEvent.Leave, QEvent.FocusIn, QEvent.FocusOut):
                # a press let go away from the button gets no Leave of its own: once Qt has settled where
                # the pointer is, the look is checked again, so it never stays lit
                from PySide6.QtCore import QTimer

                QTimer.singleShot(0, self._settle_look)
                QTimer.singleShot(60, self._settle_look)
            return result
        return super().event(event)

    def _settle_look(self) -> None:
        import shiboken6

        if shiboken6.isValid(self):
            self._hover = None          # Qt has settled: its own mark says where the pointer is
            self.refresh_look()
            # the bar shows through this button: its own hover is checked against the real pointer too
            bar = self.parentWidget()
            check = getattr(bar, "_check_hover", None)
            if callable(check):
                check()

    def paintEvent(self, _event) -> None:  # noqa: N802
        from uvr6.ui import pixel_snap

        t = theme.current()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setOpacity(max(0.0, min(1.0, self._presence)))
        if self._level > 0.0:
            # a soft rounded fill only, never a border
            grid = pixel_snap.grid_of(p)
            box = pixel_snap.snap_rect_on(grid, QRectF(self.rect()))
            fill = self.hover_fill()
            fill.setAlphaF(fill.alphaF() * self._level)
            path = QPainterPath()
            radius = float(theme.pixel(5))
            path.addRoundedRect(box, radius, radius)
            p.fillPath(path, fill)
        # the keyboard's cue without a border: the fill and brighter dots
        color = QColor(t.text_faint if not self.isEnabled() else t.text if rest_look.focus_shown(self) else t.text_dim)
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        radius = max(1.0, min(1.35 * theme.current_scale(), self.height() / 8.0))
        step = radius * 3.4
        cx = self.width() / 2.0
        cy = self.dots_y if self.dots_y is not None else self.height() / 2.0
        for k in (-1, 0, 1):
            p.drawEllipse(QPointF(cx + k * step, cy), radius, radius)
        p.end()


class DisclosureBar(QPushButton):
    """The Advanced Controls bar: full width, the title at the left, a chevron at the right.

    A checkable button that paints its own content so the chevron can sit at the
    right end (a QPushButton only puts an icon before its text). The frame comes
    from the stylesheet (role "disclosure"). ``set_info`` shows a short dim text
    before the chevron: the family of the chosen model or the tool's section, whose
    tuning the drawer holds, painted shut and open alike (a drawer with one section
    has no heading of its own). The bar never changes size when the text changes."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setProperty("role", "disclosure")
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        # A click must not leave the bar highlighted. The stylesheet paints a focused bar like a
        # hovered one, so a click must not give the bar the keyboard focus. The bar takes the
        # focus from the Tab key only, where the frame is what shows it.
        self.setFocusPolicy(Qt.TabFocus)
        self._title = ""
        self._info = ""
        # the drawer's menu button ("..."): a child of the bar, just left of the
        # section name and the chevron, bordered like the wrench and the help button
        self.menu_button: QWidget | None = None
        i18n.bind(self, self._retranslate)
        self.toggled.connect(self._after_toggle)
        theme.notifier.changed.connect(self.rescale)
        self.rescale()

    def _retranslate(self) -> None:
        self._title = tr("Advanced Controls")
        self.setAccessibleName(self._title)
        self.update()

    def text(self) -> str:
        return self._title

    def event(self, event) -> bool:
        # a leave while the pointer is still on the bar (macOS sends one when the drawer opens or
        # shuts under a still pointer):
        # the look is checked against where the pointer really is, right after
        if event.type() in (QEvent.Leave, QEvent.HoverLeave):
            from PySide6.QtCore import QTimer

            result = super().event(event)
            QTimer.singleShot(0, self._check_hover)     # on it still: lit again. Gone: at rest
            return result
        return super().event(event)

    def _after_toggle(self, _on: bool) -> None:
        """The drawer opens or shuts and the window may move the bar from under the pointer without
        a leave event: the hover highlight is checked against where the pointer really is, now and
        once the drawer has settled."""
        from PySide6.QtCore import QTimer

        self._check_hover()
        QTimer.singleShot(400, self._check_hover)

    def _check_hover(self) -> None:
        import shiboken6
        from PySide6.QtGui import QCursor

        if not shiboken6.isValid(self):
            return
        inside = self.isVisible() and self.rect().contains(self.mapFromGlobal(QCursor.pos()))
        if self.testAttribute(Qt.WA_UnderMouse) != inside:
            self.setAttribute(Qt.WA_UnderMouse, inside)
            self.style().unpolish(self)
            self.style().polish(self)
        self.update()

    _title_level = 0.0
    _title_motion = None

    def title_level(self) -> float:
        """How far the title and the chevron have faded to their hover colour, 0 at rest to 1."""
        return self._title_level

    def _follow_title(self) -> None:
        """The title's hover colour fades in and out like every other control's look, also when
        the pointer moves between the bar and its "..." button: state_fade's timings and ease. Off with Reduce Motion and on the offscreen platform."""
        from PySide6.QtCore import QEasingCurve, QVariantAnimation

        from uvr6.ui import state_fade

        target = 1.0 if self.title_lit() else 0.0
        motion = self._title_motion
        running = motion is not None and motion.state() == QVariantAnimation.Running
        if running and abs(float(motion.endValue()) - target) < 1e-6:
            return
        if not running and abs(self._title_level - target) < 1e-6:
            return
        if not state_fade.active() or not self.isVisible():
            if running:
                motion.stop()
            self._title_level = target
            return
        if motion is None:
            motion = QVariantAnimation(self)
            motion.setEasingCurve(QEasingCurve.InOutSine)
            motion.valueChanged.connect(self._on_title_level)
            self._title_motion = motion
        motion.stop()
        motion.setDuration(state_fade.HOVER_IN_MS if target > self._title_level else state_fade.HOVER_OUT_MS)
        motion.setStartValue(self._title_level)
        motion.setEndValue(target)
        motion.start()

    def _on_title_level(self, value) -> None:
        self._title_level = float(value)
        self.update()

    def title_lit(self) -> bool:
        """Whether the title and the chevron show the bar's hover colour: the pointer on the bar, not
        on its busy "..." button."""
        return self.underMouse() and self.isEnabled() and not self._dots_busy()

    def _dots_busy(self) -> bool:
        """The "..." button has the pointer, is pressed or has its menu open: the bar's own hover look
        (the bright title and chevron) stays at rest, so the title
        does not turn bright when that button is clicked. The open menu takes the pointer,
        so the button does not count as under it then: the open menu is checked on its own."""
        from PySide6.QtGui import QCursor

        button = self.menu_button
        if button is None or not button.isVisible():
            return False
        if getattr(button, "menu_open", False) or (hasattr(button, "isDown") and button.isDown()) or button.underMouse():
            return True
        return button.geometry().contains(self.mapFromGlobal(QCursor.pos()))

    def info(self) -> str:
        return self._info

    def set_info(self, text: str) -> None:
        if text != self._info:
            # the section name cross-fades: the bar pictured, the new name set, the old faded out
            from uvr6.ui import page_fade

            def apply():
                self._info = text or ""
                self._place_menu_button()
                self.update()

            page_fade.text_change(self, apply)

    def set_menu_button(self, button: QWidget) -> None:
        """Put the drawer's menu button on the bar, just left of the section name."""
        button.setParent(self)
        self.menu_button = button
        self._place_menu_button()

    def _info_font(self):
        font = self.font()
        font.setPointSizeF(theme.current().small_pt)
        return font

    def _info_width(self) -> int:
        if not self._info:
            return 0
        return QFontMetrics(self._info_font()).horizontalAdvance(self._info)

    def info_geometry(self) -> tuple[float, float]:
        """The section name's baseline and the middle of its letters, in the bar's coordinates. The
        baseline is where Qt's vertical centring of the line puts it, on a whole device pixel. The middle
        of the letters is halfway between the middle of a capital and the middle of a small letter (the
        ink of "Matchering", not its line box with the room for descenders): the dots sit on it."""
        rect = self.contentsRect()
        metrics = QFontMetricsF(self._info_font())
        ratio = self.devicePixelRatioF() or 1.0
        baseline = rect.top() + (rect.height() - metrics.height()) / 2.0 + metrics.ascent()
        baseline = round(baseline * ratio) / ratio
        middle = baseline - (metrics.capHeight() + metrics.xHeight()) / 4.0
        return baseline, middle

    def _chevron_x(self) -> int:
        return chevron_left(self.contentsRect().right() + 1, theme.current().icon_size)

    def _place_menu_button(self) -> None:
        button = self.menu_button
        if button is None:
            return
        rect = self.contentsRect()
        metrics = QFontMetricsF(self._info_font())
        # as tall as the section name's line and a little more, never taller than the bar, centred on the
        # middle of the name's letters, the dots exactly there (a fraction of a pixel inside the button)
        height = min(rect.height(), int(round(metrics.height())) + theme.pixel(8))
        # square: the dots and the hover fill around them, no wider (with the gap below)
        side = height
        button.setFixedSize(side, height)
        _baseline, middle = self.info_geometry()
        top = int(middle - height / 2.0)
        top = max(rect.top(), min(top, rect.bottom() + 1 - height))
        if hasattr(button, "dots_y"):
            button.dots_y = middle - top
            button.update()
        right = self._chevron_x() - theme.pixel(6)
        if self._info:
            # 2 px before the name, scaled with the text, the hover fill ending there, 2 px of slack so the
            # name is never elided
            right -= self._info_width() + theme.pixel(2) + 2
        left_most = rect.left() + theme.current().text_inset + self.fontMetrics().horizontalAdvance(self._title) + theme.pixel(8)
        x = max(left_most, right - side)
        button.move(x, top)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._place_menu_button()

    def rescale(self) -> None:
        self.setIconSize(icons.icon_size())
        self.updateGeometry()
        self._place_menu_button()
        self.update()

    def sizeHint(self):  # noqa: N802
        from PySide6.QtCore import QSize

        return QSize(super().sizeHint().width(), theme.current().control_height)

    def paintEvent(self, event) -> None:
        option = QStyleOptionButton()
        self.initStyleOption(option)
        lit = self.isEnabled() and bool(option.state & (QStyle.State_MouseOver | QStyle.State_HasFocus
                                                        | QStyle.State_Sunken))
        if lit:
            # the lit fill with the radius of the buttons, just under the bar's straight top line
            t = theme.current()
            fill = QPainter(self)
            fill.setRenderHint(QPainter.Antialiasing)
            fill.setPen(Qt.NoPen)
            fill.setBrush(QColor(t.accent_faint))
            fill.drawRoundedRect(QRectF(self.rect()).adjusted(0, 1, 0, 0), t.radius, t.radius)
            fill.end()
        painter = QStylePainter(self)
        option.text = ""
        option.icon = QIcon()
        painter.drawControl(QStyle.CE_PushButton, option)
        painter.end()

        t = theme.current()
        p = QPainter(self)
        p.setRenderHint(QPainter.TextAntialiasing)
        rect = self.contentsRect()
        pad = t.text_inset
        size = t.icon_size
        chevron = "chevron_up.svg" if self.isChecked() else "chevron_down.svg"
        button = self.menu_button
        self._follow_title()
        level = self._title_level if self.isEnabled() else 0.0

        def mix(rest: str, lit: str, level: float = level) -> QColor:
            a, b = QColor(rest), QColor(lit)
            if level <= 0.0:
                return a
            if level >= 1.0:
                return b
            return QColor(round(a.red() + (b.red() - a.red()) * level), round(a.green() + (b.green() - a.green()) * level),
                          round(a.blue() + (b.blue() - a.blue()) * level))

        # the chevron in 12 steps of the fade: its tinted pictures are cached per colour (icons.pixmap)
        chevron_rgb = mix(chevron_color(self.isEnabled(), False), chevron_color(self.isEnabled(), True), round(level * 12) / 12) \
            if self.isEnabled() else QColor(chevron_color(False, False))
        pixmap = icons.pixmap(chevron, size, color=chevron_rgb.name())
        chevron_x = chevron_left(rect.right() + 1, size)
        p.drawPixmap(chevron_x, rect.top() + (rect.height() - size) // 2, pixmap)
        fm = self.fontMetrics()
        # the title in the normal text colour, open or shut: drawn dim while shut it would be hard
        # to spot as something to click. The chevron shows the state.
        color = QColor(t.text_faint) if not self.isEnabled() else mix(t.text, t.accent_bright)
        p.setPen(color)
        title_rect = QRect(rect.left() + pad, rect.top(), chevron_x - theme.pixel(6) - (rect.left() + pad), rect.height())
        p.drawText(title_rect, Qt.AlignLeft | Qt.AlignVCenter, fm.elidedText(self._title, Qt.ElideRight, title_rect.width()))
        if self._info:
            # the family or the section, a supporting text at the right end, shut and open alike
            # the room from the title to the chevron, never from the "..." button: a short name (MDX23C,
            # VR) would fail the 40 px check below if the room ended at the button
            used = fm.horizontalAdvance(self._title) + pad
            info_rect = QRect(rect.left() + pad + used, rect.top(), chevron_x - theme.pixel(6) - (rect.left() + pad + used), rect.height())
            if info_rect.width() > theme.pixel(40):
                font = p.font()
                font.setPointSizeF(t.small_pt)
                p.setFont(font)
                small = QFontMetrics(font)
                p.setPen(QColor(t.text_faint if not self.isEnabled() else t.text_dim))
                text = small.elidedText(self._info, Qt.ElideRight, info_rect.width())
                baseline, _middle = self.info_geometry()
                # on the measured baseline, the one the "..." button's dots were centred from
                p.drawText(QPointF(info_rect.right() + 1 - small.horizontalAdvance(text), baseline), text)
        p.end()


class BoundedBox(QWidget):
    """A widget inside a bound.

    The content always has its natural height (every control at its final place, whatever the
    bound), and this widget shows as much of it as the bound allows: all of it when there is
    room, the top of it with a scroll bar at the right when there is not. The window sets the
    bound (``set_limit``) from what its screen has room for. It holds the Advanced Controls
    drawer of every workflow (the panel animates this widget's maximum height while the drawer
    slides, and the frame stays laid out under the clip) and, as the last resort of a very
    short screen, the options pane of the window itself."""

    MIN_HEIGHT = MIN_DRAWER_HEIGHT

    def __init__(self, content: QWidget, parent: QWidget | None = None, minimum: int | None = None):
        super().__init__(parent)
        self.content = content
        content.setParent(self)
        content.move(0, 0)
        self.bar = QScrollBar(Qt.Vertical, self)
        self.bar.hide()
        self.bar.valueChanged.connect(self._on_bar)
        # where the frame's top is drawn now: the bar's value, or on its way there (a move from row to row
        # glides, see _settle)
        self._shown_top = 0.0
        self._glide = None
        self._by_bar = False
        # while a drag is held (the console's grip, the bar's own handle) the frame follows the hand pixel
        # by pixel, and lands on a whole row when the hand lets go, so a smooth drag never gives up
        # a whole row in one step. ``_slack`` is what is left of the loose height while it lands
        self._loose = False
        self._slack = 0.0
        self._landing = None
        self.on_landing = None          # callable(): the window lays the pane out again for a landing frame
        self.bar.sliderPressed.connect(self._on_bar)
        self.bar.sliderReleased.connect(self._on_bar_released)
        self._land_nearest = False
        self._limit = QWIDGETSIZE_MAX
        self._minimum = minimum
        # whole rows only (a label over a dropdown is never cut at the top edge): a bounded
        # drawer ends between two controls and scrolls from one to the next
        self.whole_rows = False
        # pieces cut only together (the drawer never ends under a label with its dropdown out of
        # view): a callable giving (upper, lower)
        # widget pairs of the frame, a label and its control, a heading and the row under it
        self.joins = None
        # the scroll bar in the margin beside the frame instead of inside it (inside, the bar takes
        # its width from the drawer's columns, which then do not line up with the rows above)
        self.bar_outside = False
        self._watched: list = []
        self._bar_fade = None
        # the bar changes parent only from these deferred steps, never inside an event, a resize or a
        # style polish (a re-parent from the ancestors' event filter during a Text Size change crashes
        # Qt with an access violation)
        self._rehost_timer = QTimer(self)
        self._rehost_timer.setSingleShot(True)
        self._rehost_timer.setInterval(0)
        self._rehost_timer.timeout.connect(self._rehost)
        self._replace_timer = QTimer(self)
        self._replace_timer.setSingleShot(True)
        self._replace_timer.setInterval(0)
        self._replace_timer.timeout.connect(self._place)
        # a bar living in an ancestor goes with this widget
        self.destroyed.connect(self.bar.deleteLater)
        self._last_value = 0
        policy = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    # --- the bound --------------------------------------------------------------------------------
    def limit(self) -> int:
        return self._limit

    def set_limit(self, limit: int | None) -> None:
        """The most height the drawer may take (None: no bound). Never less than the floor
        (MIN_DRAWER_HEIGHT, or the minimum given)."""
        from uvr6.ui import theme

        floor = theme.pixel(self.MIN_HEIGHT if self._minimum is None else self._minimum)
        wanted = QWIDGETSIZE_MAX if limit is None else max(floor, int(limit))
        if wanted != self._limit:
            self._limit = wanted
            self.updateGeometry()
            self._place()

    def set_minimum(self, minimum: int | None) -> None:
        """The floor of the bound at scale 1.0 (the window lowers it on a tiny screen)."""
        if minimum != self._minimum:
            self._minimum = minimum
            self.updateGeometry()
            self._place()

    def minimum(self) -> int | None:
        return self._minimum

    def is_bounded(self) -> bool:
        """True when the frame is taller than the bound and scrolls inside it."""
        return self.natural_height() > self._limit

    # --- sizes ---------------------------------------------------------------------------------
    def _bar_width(self) -> int:
        return self.bar.sizeHint().width()

    def _bar_alive(self) -> bool:
        return shiboken6.isValid(self.bar)

    def _bar_is_outside(self) -> bool:
        return self._bar_alive() and self.bar.parentWidget() is not self

    def bar_room(self) -> int:
        """The width the scroll bar takes from the frame when it scrolls: none when it sits in the
        margin beside the frame."""
        # from where the bar belongs (a read only measure, the same in every frame), never from where it
        # happens to sit while a deferred move is pending: the two can differ for one frame, which
        # would move the rows above the drawer as it opens
        if not self._bar_alive():
            return 0
        return 0 if self._outside_host() is not None else self._bar_width()

    def _outside_host(self):
        """The nearest ancestor with room for the scroll bar to the right of this widget (the window's
        margin), or None: the bar then sits inside, at the frame's right."""
        if not self.bar_outside or self.width() <= 0:
            return None
        need = self._bar_width() + 2
        w = self.parentWidget()
        while w is not None:
            right = self.mapTo(w, QPoint(self.width(), 0)).x()
            if w.width() - right >= need:
                return w
            if w.isWindow():
                break
            w = w.parentWidget()
        return None

    def _watch_up_to(self, host) -> None:
        """Follow the moves of every widget between this one and the bar's host, so the bar stays beside it."""
        chain = []
        w = self.parentWidget()
        while w is not None and w is not host:
            chain.append(w)
            w = w.parentWidget()
        for old in self._watched:
            if old not in chain:
                try:
                    old.removeEventFilter(self)
                except RuntimeError:
                    pass
        for new in chain:
            if new not in self._watched:
                new.installEventFilter(self)
        self._watched = chain

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj in self._watched and event.type() in (QEvent.Move, QEvent.Resize, QEvent.Show, QEvent.Hide):
            self._replace_timer.start()       # placed after the event, never inside it
        return super().eventFilter(obj, event)

    def _rehost(self) -> None:
        """Give the bar the parent it should have now (the margin's ancestor, or this widget), outside
        of any event, then place it."""
        if not self._bar_alive():
            return
        bar = self.bar
        wanted = self._outside_host() or self
        if bar.parentWidget() is not wanted:
            bar.hide()
            bar.setParent(wanted)
            self._watch_up_to(wanted if wanted is not self else self.parentWidget())
        self._place()

    def _show_bar(self, host, x: int, y: int, width: int, height: int) -> None:
        bar = self.bar
        bar.setGeometry(x, y, width, height)
        if host is not self:
            bar.raise_()
        if host is not self and not self.isVisible():
            bar.hide()                # the frame is not on the screen: neither is a bar in its margin
        elif bar.isHidden():
            if host is not self:
                self._fade_bar_in()
            bar.show()

    def _fade_bar_in(self) -> None:
        """The bar comes in with a short fade (every visible change fades)."""
        from PySide6.QtWidgets import QGraphicsOpacityEffect

        from uvr6.ui import popup_motion, state_fade

        if not state_fade.active():
            return
        effect = self.bar.graphicsEffect()
        if not isinstance(effect, QGraphicsOpacityEffect):
            effect = QGraphicsOpacityEffect(self.bar)
            self.bar.setGraphicsEffect(effect)
        if self._bar_fade is None:
            self._bar_fade = QPropertyAnimation(effect, b"opacity", self)
            self._bar_fade.setDuration(popup_motion.FADE_MS)
            # no effect left on the bar once it is in (a scroll bar drawn plainly)
            self._bar_fade.finished.connect(lambda: self.bar.setGraphicsEffect(None))
        else:
            self._bar_fade.stop()
            self._bar_fade.setTargetObject(effect)
        effect.setOpacity(0.0)
        self._bar_fade.setStartValue(0.0)
        self._bar_fade.setEndValue(1.0)
        self._bar_fade.start()

    def hideEvent(self, event) -> None:  # noqa: N802
        super().hideEvent(event)
        if self._bar_is_outside():
            self.bar.hide()           # a bar in the margin is not hidden with the frame by Qt

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self.bar_outside:
            self._rehost_timer.start()        # in its place before it is needed
        self._place()

    def natural_height(self, width: int | None = None) -> int:
        """The frame's own height at ``width`` (the current width by default)."""
        width = self.width() if width is None else int(width)
        return self._content_height(max(1, width))

    def _content_height(self, width: int) -> int:
        content = self.content
        minimum = content.minimumSizeHint().height()
        if content.hasHeightForWidth():
            return max(content.heightForWidth(width), minimum)
        return max(content.sizeHint().height(), minimum)

    def bounded_height(self, width: int | None = None) -> int:
        """The height this widget takes for the frame at ``width``: the natural height within the bound,
        measured at the width the frame has once a scroll bar is needed. With ``whole_rows`` a bounded
        frame ends at the last whole row that fits (never through a control or its label)."""
        width = self.width() if width is None else int(width)
        natural = self._content_height(max(1, width))
        if natural > self._limit:
            natural = max(self._content_height(max(1, width - self.bar_room())), natural)
            if self._loose and self._slack:
                # a drag just taken up: on its way from the whole row out to the bound
                return max(1, min(natural, self._limit) + int(round(self._slack)))
            if self.whole_rows and not self._loose:
                from uvr6.ui import theme

                floor = theme.pixel(self.MIN_HEIGHT if self._minimum is None else self._minimum)
                fits = [cut for cut in self._cuts() if floor <= cut <= self._limit]
                if fits:
                    return min(min(natural, self._limit), max(fits) + max(0, int(round(self._slack))))
                # no row ends between the floor and the bound: the bound itself, never more (a taller
                # drawer would move the rows above it, which must hold still). Scrolled, the
                # top edge still lands on a whole row
        return min(natural, self._limit)

    def _cuts(self) -> list[int]:
        """Where the frame may be cut: every height that runs through no visible control, label or
        heading of the frame (the tops and bottoms of its pieces, outside all of them)."""
        spans = self._row_spans()
        edges = {0, self.content.height()}
        for top, bottom in spans:
            edges.add(top)
            edges.add(bottom)
        return sorted(edge for edge in edges if not any(top < edge < bottom for top, bottom in spans))

    def _row_spans(self, joined: bool = True) -> list[tuple[int, int]]:
        """The pieces of the frame that are only cut together, as (top, bottom) in the frame. Without
        ``joined`` the pieces alone: a label and its control then count each for itself."""
        content = self.content
        spans = []
        for widget in content.findChildren(QWidget):
            parent = widget.parentWidget()
            if parent is None or widget.isWindow() or not widget.isVisibleTo(content):
                continue
            # the pieces laid out in the frame (its grid's labels and controls, a row's own children);
            # the insides of a control lie within it
            if parent is not content and parent.parentWidget() is not content:
                continue
            top = widget.mapTo(content, widget.rect().topLeft()).y()
            if widget.height() > 1:
                spans.append((top, top + widget.height()))
        for upper, lower in (self.joins() if joined and self.joins is not None else ()):
            try:
                if not (upper.isVisibleTo(content) and lower.isVisibleTo(content)):
                    continue
                top = upper.mapTo(content, upper.rect().topLeft()).y()
                bottom = lower.mapTo(content, lower.rect().topLeft()).y() + lower.height()
            except RuntimeError:
                continue
            if bottom > top:
                spans.append((top, bottom))
        return spans

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self.bounded_height(width)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(self.content.sizeHint().width(), self.bounded_height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(self.content.minimumSizeHint().width(), self.bounded_height())

    def scroll_value(self) -> int:
        return self.bar.value() if self.bar.isVisible() else 0

    # --- placing the frame -------------------------------------------------------------------------
    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._place()

    def event(self, event) -> bool:
        # the frame's layout changed (a control appeared, a drawer slid a frame): this widget's own
        # height follows, and the layouts above it learn of it at once
        if event.type() == QEvent.LayoutRequest:
            self.updateGeometry()
            self._place()
            return True
        return super().event(event)

    def _place(self) -> None:
        width, height = self.width(), self.height()
        if width <= 0:
            return
        natural = self._content_height(width)
        visible = min(self._limit, max(height, 1))
        # a bar when the frame is taller than the bound (the slide's clip is not a bound: no bar then)
        scrolls = natural > self._limit
        if not self._bar_alive():
            scrolls = False
        if scrolls:
            bar_w = self._bar_width()
            host = self.bar.parentWidget()
            wanted = self._outside_host() or self
            room = 0 if wanted is not self else bar_w
            natural = self._content_height(max(1, width - room))
            if wanted is not host:
                self._rehost_timer.start()    # the bar moves house after this, outside of any event
                self.bar.hide()               # and shows from its new place
            elif host is self:
                self._show_bar(self, width - bar_w, 0, bar_w, height)
            elif host is not None and host.isAncestorOf(self):
                corner = self.mapTo(host, QPoint(width, 0))
                space = host.width() - corner.x()
                self._show_bar(host, corner.x() + max(0, (space - bar_w) // 2), corner.y(), bar_w, height)
            else:
                self.bar.hide()
            top_max = max(0, natural - visible)
            stops = self._row_stops(natural, visible)
            snaps = bool(stops) and not self._held()
            if stops:
                top_max = stops[-1]     # held or not: the bar's travel never changes under the hand
            self.bar.setRange(0, top_max)
            self.bar.setPageStep(max(1, visible))
            self.bar.setSingleStep(max(8, visible // 6))
            value = self.bar.value()
            if snaps:
                value = self._snapped(value, stops)
                if value != self.bar.value():
                    self.bar.blockSignals(True)
                    self.bar.setValue(value)
                    self.bar.blockSignals(False)
            self._last_value = value
            shown = self._settle(value, snaps)
            self.content.setGeometry(0, -shown, width - room, max(natural, value + visible, shown + visible))
        else:
            if self._bar_alive():
                self.bar.hide()
                self.bar.setValue(0)
            self._settle(0, False)
            self.content.setGeometry(0, 0, width, natural)

    GLIDE_MS = 130      # a move from one row to the next, about the hover's length

    def set_loose(self, loose: bool) -> None:
        """A drag that changes the bound is held (True) or was let go (False). Held, the frame's height is
        the bound itself, to the pixel. Let go, it lands on its last whole row, over a short glide where the
        motions are on."""
        from uvr6.ui import popup_motion, state_fade

        loose = bool(loose)
        if loose == self._loose:
            return
        landing = self._landing
        if landing is not None and landing.state() == QAbstractAnimation.Running:
            landing.stop()
        self._slack = 0.0
        before = self.bounded_height() if self.width() > 0 else 0
        self._loose = loose
        after = self.bounded_height() if self.width() > 0 else 0
        if (before != after and self.isVisible() and self.on_landing is not None
                and state_fade.active() and popup_motion.motion_allowed()):
            # let go: from the loose height down onto the row. Taken up: from the row out to the bound, so
            # the drag starts without a jump either
            if landing is None:
                from PySide6.QtCore import QVariantAnimation

                landing = self._landing = QVariantAnimation(self)
                landing.setEasingCurve(QEasingCurve.InOutSine)
                landing.valueChanged.connect(self._on_landing_step)
            self._slack = float(before - after)
            landing.setDuration(self.GLIDE_MS)
            landing.setStartValue(self._slack)
            landing.setEndValue(0.0)
            landing.start()
        self.updateGeometry()
        self._by_bar = not loose        # the frame's top lands on its row with the same glide
        try:
            self._place()
        finally:
            self._by_bar = False

    def is_loose(self) -> bool:
        return self._loose

    def _on_landing_step(self, slack) -> None:
        self._slack = float(slack)
        self.updateGeometry()
        if self.on_landing is not None:
            try:
                self.on_landing()
            except RuntimeError:
                pass

    def _on_bar(self, _value: int = 0) -> None:
        self._by_bar = True
        try:
            self._place()
        finally:
            self._by_bar = False

    def _on_bar_released(self) -> None:
        """The bar's handle was let go: the frame lands on the row nearest to where the hand left it."""
        self._land_nearest = True
        try:
            self._on_bar()
        finally:
            self._land_nearest = False

    def _held(self) -> bool:
        """A drag is held: the console's grip (``set_loose``) or the bar's own handle. The frame then follows
        the hand to the pixel, and lands on a row when it is let go."""
        return self._loose or (self._bar_alive() and self.bar.isVisible() and self.bar.isSliderDown())

    def _stops(self, natural: int, visible: int) -> list[int]:
        """The stops the frame keeps to now: none while a drag is held."""
        return [] if self._held() else self._row_stops(natural, visible)

    def _row_stops(self, natural: int, visible: int) -> list[int]:
        """Where the frame's top may stand when it scrolls from row to row (``whole_rows``), or nothing: it
        then follows the bar pixel by pixel. The case to avoid: a drawer of one row
        under a bound of half a row with its last stop on the frame's own end, so that most of its bar's
        travel shows an empty drawer.

        The stops are the row edges up to the last place, and the last place itself: where the frame's end
        meets the bound's end, or, when that would run through a control and the next row edge still shows
        a row, that edge (a little empty room under the end). Every part of the frame is in view
        at one stop or another, or there are no stops at all."""
        if not self.whole_rows:
            return []
        end = max(0, natural - visible)
        if end <= 0:
            return []
        def cuts_of(spans):
            edges = {0, natural}
            for top, bottom in spans:
                edges.add(top)
                edges.add(bottom)
            return sorted(edge for edge in edges if not any(top < edge < bottom for top, bottom in spans))

        def last_of(spans, cuts):
            if any(top < end < bottom for top, bottom in spans):
                later = [cut for cut in cuts if end < cut < natural and any(top >= cut for top, _bottom in spans)]
                if later:
                    return min(later)       # the top edge on a row, with a whole row still under it
            return end

        spans = [(top, min(bottom, natural)) for top, bottom in self._row_spans() if top < natural]
        cuts = cuts_of(spans)
        last = last_of(spans, cuts)
        if (visible - (natural - last)) * 2 > visible:
            # more than half of the drawer would stand empty at that place (a label with a tall control
            # over one short row). A label may then leave without its
            # control, and when that is no better either the frame's end meets the bound's end
            plain = [(top, min(bottom, natural)) for top, bottom in self._row_spans(joined=False) if top < natural]
            last = last_of(plain, cuts_of(plain))
            if (visible - (natural - last)) * 2 > visible:
                last = end
        stops = sorted({cut for cut in cuts if cut < last} | {last})
        if any(later - earlier > visible for earlier, later in zip(stops, stops[1:])):
            return []           # a row taller than the bound: some of it would never come into view
        return stops

    def _snaps(self, natural: int, visible: int) -> bool:
        """Whether the frame scrolls from row to row now."""
        return bool(self._stops(natural, visible))

    def _settle(self, value: int, snaps: bool) -> int:
        """Where the frame's top is drawn for the bar's ``value``: there at once, or, for a move of the bar
        from one row to another, on a short glide there (a jump from row to row
        does not read as a smooth movement). Never with Reduce Motion, never while the motions rest after late frames."""
        from uvr6.ui import popup_motion, state_fade

        glide = self._glide
        if glide is not None and glide.state() == QAbstractAnimation.Running:
            if int(glide.endValue()) == value:
                return int(round(self._shown_top))      # on its way there already
            glide.stop()
        start = int(round(self._shown_top))
        if not (snaps and self._by_bar and start != value and self.isVisible() and state_fade.active()
                and popup_motion.motion_allowed()):
            self._shown_top = float(value)
            return value
        if glide is None:
            from PySide6.QtCore import QVariantAnimation

            glide = self._glide = QVariantAnimation(self)
            glide.setEasingCurve(QEasingCurve.InOutSine)
            glide.valueChanged.connect(self._on_glide)
        glide.setDuration(self.GLIDE_MS)
        glide.setStartValue(float(start))
        glide.setEndValue(float(value))
        glide.start()
        return start

    def _on_glide(self, top) -> None:
        self._shown_top = float(top)
        self.content.move(0, -int(round(self._shown_top)))

    def _snapped(self, value: int, stops: "list[int] | None" = None) -> int:
        """``value`` moved onto the nearest row edge in the direction it moved, so the top edge never
        cuts a label or a control."""
        cuts = list(stops) if stops else [cut for cut in self._cuts() if 0 <= cut <= self.bar.maximum()]
        if not cuts or value in cuts:
            return value
        if self._land_nearest:
            return min(cuts, key=lambda cut: (abs(cut - value), cut))
        if value > self._last_value:
            later = [cut for cut in cuts if cut >= value]
            return min(later) if later else max(cuts)
        earlier = [cut for cut in cuts if cut <= value]
        return max(earlier) if earlier else min(cuts)

    def wheelEvent(self, event) -> None:
        if self.bar.isVisible():
            self.bar.wheelEvent(event)
            event.accept()
            return
        super().wheelEvent(event)

    def scroll_to_top(self) -> None:
        """Back to the top of the frame (another surface is shown: it starts at its first row)."""
        if self.bar.isVisible() and self.bar.value():
            self.bar.setValue(0)

    def ensure_visible(self, widget: QWidget) -> None:
        """Scroll so that ``widget`` (inside the frame) is in view (a focused control under the bound)."""
        if not self.bar.isVisible():
            return
        top = widget.mapTo(self.content, widget.rect().topLeft()).y()
        bottom = top + widget.height()
        value = self.bar.value()
        if top < value:
            self.bar.setValue(top)
        elif bottom > value + self.height():
            self.bar.setValue(bottom - self.height())

    def reveal(self, first: QWidget, last: QWidget) -> None:
        """Scroll so that the run from ``first`` down to ``last`` is in view, or, when it is taller
        than the bound, so that it starts at the top: a drawer that opened under the bound shows its
        heading and as much of itself as fits, instead of its last rows alone."""
        if not self.bar.isVisible():
            return
        top = first.mapTo(self.content, first.rect().topLeft()).y()
        bottom = last.mapTo(self.content, last.rect().topLeft()).y() + last.height()
        value = self.bar.value()
        if bottom - top > self.height() or top < value:
            self.bar.setValue(min(top, self.bar.maximum()))
        elif bottom > value + self.height():
            self.bar.setValue(bottom - self.height())


@dataclass
class DrawerSection:
    """A titled group of the Advanced Controls drawer: a heading row, the controls under it in the
    drawer's columns (at most three), then a centered row of check boxes.

    A box is a LabeledControl (a section label over its control) or a bare control that carries its
    own name (the Inference Enhancements button), which sits in the control band like its neighbours."""

    title: str
    boxes: list = field(default_factory=list)       # LabeledControls, or bare widgets of the control band
    toggles: list = field(default_factory=list)     # QCheckBoxes
    note: QWidget | None = None                     # a quiet label at the right of the heading (the panel owns it)
    translate: bool = True                          # False for a title that is a name (a model family), never prose


class ModePanel(QWidget):
    """One workflow's options grid plus its Advanced Controls drawer."""

    COLUMNS = 3
    # The share of the width each column takes. The first column holds the main choice of every
    # workflow (the model picker with its filter button, the stem pair, the audio tool) and shows
    # the longest names, so it is wider than the two beside it, in every workflow alike: switching
    # workflows never moves a column edge.
    WEIGHTS: list[float] | None = [4.0, 3.0, 3.0]
    saved_settings_action = Signal(str)
    advanced_toggled = Signal(bool)
    drawer_resized = Signal()            # the drawer changed height (every frame of its motion, and when it settles)
    settings_page_requested = Signal(str)   # "More ... Settings..." at the foot of the drawer: a Settings Guide page
    reset_section_requested = Signal(str)   # "Reset ... to Defaults" on the same row: a section of uvr6.settings.sections
    message = Signal(str)                   # a line for the window's console (a tool's analysis, a note)
    surface_changed = Signal()              # the drawer was filled again (another model, tool or mode): a new surface

    def __init__(self, ctx: UIContext, process_method: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.ctx = ctx
        self._process_method = process_method
        self.outer = QVBoxLayout(self)
        self.outer.setContentsMargins(0, 0, 0, 0)
        self.grid = FormGrid(self.COLUMNS, weights=self.WEIGHTS)
        self.outer.addLayout(self.grid)
        # the drawer: the disclosure bar and, under it, a frame with its own grid of three equal
        # columns (three equal peers under the bar, whatever the main grid's weights: the main
        # choice above is wider for its long names, a tuning box has no such reason).
        # The bar sits directly on the drawer (no layout spacing between them): the gap under
        # the bar is the drawer's own top margin, so a drawer sliding open from nothing adds
        # height from its first pixel instead of jumping by a spacing. The frame lives inside
        # a bound (BoundedDrawer) the window sizes to the screen.
        self.advanced_button: DisclosureBar | None = None
        self.drawer_block = QVBoxLayout()
        self.drawer_block.setContentsMargins(0, 0, 0, 0)
        self.drawer_block.setSpacing(0)
        self.drawer = QFrame()
        self.drawer.setProperty("role", "drawer")
        self.drawer_layout = QVBoxLayout(self.drawer)
        self.drawer_grid = FormGrid(self.COLUMNS)
        self.drawer_layout.addLayout(self.drawer_grid)
        self._drawer_info_source = ""       # the one section's title, painted on the bar
        self._drawer_info_translate = True  # a prose title is translated, a family's name is not
        self.drawer_toggles: QWidget | None = None    # the stem only pair of a multi stem model, under the tuning
        self._section_widgets: list[QWidget] = []     # headings and toggle rows of the drawer's sections
        self.drawer_view = BoundedBox(self.drawer, self)
        self.drawer_view.whole_rows = True
        self.drawer_view.joins = self._drawer_joins
        self.drawer_view.bar_outside = True
        self.drawer_view.setVisible(False)
        self.drawer_block.addWidget(self.drawer_view)
        self.outer.addLayout(self.drawer_block)
        self.outer.addStretch(1)
        # the drawer's menu: the "..." button on the bar opens "More ... Settings..." and
        # "Reset ... to Defaults"
        self._drawer_link_page: str | None = None
        self._drawer_link_text = ""
        self.drawer_menu_button: QPushButton | None = None
        self.drawer_menu = None
        self.drawer_more: QAction | None = None         # "More ... Settings...": the Settings Guide page
        self.drawer_reset: QAction | None = None        # "Reset ... to Defaults": the drawer's section
        self._drawer_reset_section: str | None = None
        self._drawer_link_row: QWidget | None = None    # never laid out (kept for callers that read it)
        # the drawer slides open and shut: the bound's maximum height is animated, the layout follows
        self._drawer_anim = QPropertyAnimation(self.drawer_view, b"maximumHeight", self)
        self._drawer_anim.setDuration(DRAWER_DURATION_MS)
        self._drawer_anim.setEasingCurve(QEasingCurve.OutCubic)
        self._drawer_anim.valueChanged.connect(self._on_drawer_frame)
        self._drawer_anim.finished.connect(self._on_drawer_settled)
        self._drawer_target = False
        self.model_combo: ModelCombo | None = None
        self.checkbox_box: QWidget | None = None
        self.stem_output: StemOutputCombo | None = None
        self.primary_only: QCheckBox | None = None
        self.secondary_only: QCheckBox | None = None
        self.gpu_check: QCheckBox | None = None
        self.sample_check: QCheckBox | None = None
        self.tuning_boxes: list = []     # LabeledControls and bare controls of the drawer's rows
        self.advanced = False
        theme.notifier.changed.connect(self.rescale)
        i18n.bind(self, self._retranslate_drawer_info)
        self.rescale()

    @property
    def process_method(self) -> str:
        return self._process_method

    # --- grid helpers ------------------------------------------------------------
    def place(self, item, row: int, col: int, rowspan: int = 1, colspan: int = 1, band: str = BAND_CONTROL,
              stretch: bool = False, grid: FormGrid | None = None) -> None:
        """Put a LabeledControl or a bare widget into the grid (or the drawer grid)."""
        grid = grid or self.grid
        if isinstance(item, LabeledControl):
            grid.add_labeled(item, row, col, rowspan, colspan, stretch=stretch)
        else:
            grid.add_widget(item, row, col, rowspan, colspan, band=band, stretch=stretch)

    def clear_grid(self) -> None:
        self.grid.clear()

    def row(self, index: int, *items, grid: FormGrid | None = None) -> None:
        """Row ``index`` of the grid (or the drawer grid) as one, two or three peers: LabeledControls
        or bare controls of the control band, left to right. Three take the grid's own columns, one
        or two are laid out as equal peers from the left edge, the rest of the row empty."""
        grid = grid or self.grid
        if not 1 <= len(items) <= self.COLUMNS:
            raise ValueError(f"a row holds one to {self.COLUMNS} peers")
        for col, item in enumerate(items):
            self.place(item, index, col, grid=grid)
        grid.set_row_peers(index, len(items))

    def labeled(self, text: str, control: QWidget, hint: str | None = None, topic: str | None = None) -> LabeledControl:
        """A section label (translated, kept translated) over a control, both owned by the panel.

        Both parts belong to the panel from the start, placed in the grid or not, so a control
        that a mode never shows is still owned (and freed) with the panel. ``topic`` is the help
        registry key of the control (the usual way), ``hint`` a literal text (the exception)."""
        control.setParent(self)
        label = section_label(text, self)
        label.setBuddy(control)
        box = LabeledControl(label, control)
        box.setVisible(False)   # hidden until a layout places it (a child of a shown panel would show)
        if topic:
            self.ctx.hints.topic(label, topic)
            self.ctx.hints.topic(control, topic)
        elif hint:
            self.ctx.hints.add(label, hint)
            self.ctx.hints.add(control, hint)
        return box

    # --- the Advanced Controls drawer ---------------------------------------------------
    def advanced_control(self) -> DisclosureBar:
        """The bar that opens the drawer, full width under the grid, directly above the drawer."""
        bar = DisclosureBar(self)
        bar.setVisible(False)
        bar.setChecked(self.advanced)
        bar.toggled.connect(self._on_advanced_button)
        self.ctx.hints.topic(bar, "advanced_controls")
        self.advanced_button = bar
        self.drawer_block.insertWidget(0, bar)
        if self.drawer_menu_button is not None:
            bar.set_menu_button(self.drawer_menu_button)
            self._retranslate_drawer_link()
        return bar

    def _on_advanced_button(self, on: bool) -> None:
        self.close_drawer_menu()
        self._refresh_menu_presence()
        if on != self.advanced:
            self.advanced_toggled.emit(bool(on))

    def _place_boxes(self, boxes: list, row: int) -> int:
        """The boxes of one section from ``row`` down, COLUMNS to a row, a short last row as equal
        peers. Returns the next free row."""
        for index, box in enumerate(boxes):
            self.place(box, row + index // self.COLUMNS, index % self.COLUMNS, grid=self.drawer_grid)
        rows = (len(boxes) + self.COLUMNS - 1) // self.COLUMNS
        last = len(boxes) % self.COLUMNS
        if boxes and last:
            self.drawer_grid.set_row_peers(row + rows - 1, last)
        return row + rows

    def set_drawer(self, boxes: list, toggles: QWidget | None = None) -> None:
        """Fill the drawer with up to COLUMNS tuning controls per row, and a row of toggles under them."""
        self._clear_drawer(toggles)
        self.tuning_boxes = list(boxes)
        rows = self._place_boxes(self.tuning_boxes, 0)
        self.drawer_toggles = toggles
        if toggles is not None:
            self.place(toggles, rows, 0, colspan=self.COLUMNS, band=BAND_BOTH, grid=self.drawer_grid)
            toggles.setVisible(True)
            rows += 1
        if self.tuning_boxes or toggles is not None:
            self._place_drawer_link(rows)
        self._set_drawer_info("")
        self._show_drawer()
        self.surface_changed.emit()

    def set_drawer_sections(self, sections: list[DrawerSection], extra: QWidget | None = None) -> None:
        """Fill the drawer with titled sections, and ``extra``, a ready made row (the stem only pair
        of a multi stem model), under them. One section builds no heading row: its title is painted
        on the disclosure bar instead. With several, the first one's title is on the bar too
        (every drawer names itself beside its "...") and the later ones keep their
        heading rows."""
        self._clear_drawer(extra)
        self.tuning_boxes = [box for section in sections for box in section.boxes]
        shown = [section for section in sections if section.boxes or section.toggles]
        named = bool(shown) and shown[0].note is None and bool(shown[0].title)
        self._set_drawer_info(shown[0].title if named else "", shown[0].translate if named else True)
        row = 0
        for n, section in enumerate(shown):
            if section.title and not (named and n == 0):
                heading = QLabel(self.drawer)
                heading.setProperty("role", "drawer-heading")
                heading.setIndent(theme.current().text_inset)
                if section.translate:
                    i18n.bind_heading(heading, section.title)
                else:
                    heading.setText(theme.heading_text(section.title))
                heading.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
                if section.note is not None:
                    # the heading and its note on one row: the note (a count, a state) reads at the right
                    head_row = QWidget(self.drawer)
                    hl = QHBoxLayout(head_row)
                    hl.setContentsMargins(0, 0, 0, 0)
                    hl.setSpacing(theme.current().quick_gap)
                    heading.setParent(head_row)
                    hl.addWidget(heading, 1)
                    section.note.setParent(head_row)
                    hl.addWidget(section.note, 0, Qt.AlignRight | Qt.AlignVCenter)
                    section.note.setVisible(True)
                    heading.setVisible(True)
                    heading = head_row
                self._section_widgets.append(heading)
                self.place(heading, row, 0, colspan=self.COLUMNS, band=BAND_BOTH, grid=self.drawer_grid)
                heading.setVisible(True)
                row += 1
            row = self._place_boxes(section.boxes, row)
            if section.toggles:
                toggles = QWidget(self.drawer)
                layout = QHBoxLayout(toggles)
                layout.setContentsMargins(0, 0, 0, 0)
                layout.setSpacing(theme.current().quick_gap)
                layout.addStretch(1)
                for check in section.toggles:
                    self.column_check(check)
                    check.setParent(toggles)
                    layout.addWidget(check)
                    check.setVisible(True)
                layout.addStretch(1)
                toggles.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
                self._section_widgets.append(toggles)
                self.place(toggles, row, 0, colspan=self.COLUMNS, band=BAND_BOTH, grid=self.drawer_grid)
                toggles.setVisible(True)
                row += 1
        self.drawer_toggles = extra
        if extra is not None:
            self.place(extra, row, 0, colspan=self.COLUMNS, band=BAND_BOTH, grid=self.drawer_grid)
            extra.setVisible(True)
            row += 1
        if row:
            self._place_drawer_link(row)
        self._show_drawer()
        self.surface_changed.emit()

    def _drawer_joins(self) -> list:
        """The drawer's pieces that are cut only together (BoundedBox.joins): each label with its
        control, and a section heading with the row under it."""
        cells = [cell for cell in self.drawer_grid.cells() if not cell.widget.isHidden()]
        pairs = [(cell.label, cell.widget) for cell in cells if cell.label is not None]
        headings = set(self._section_widgets)
        for cell in cells:
            widget = cell.widget
            heading = widget.property("role") == "drawer-heading" or any(
                lab.property("role") == "drawer-heading" for lab in widget.findChildren(QLabel))
            if widget not in headings or not heading:
                continue
            under = [c for c in cells if c.row == cell.row + 1]
            for c in under:
                pairs.append((widget, c.widget))
        return pairs

    def _set_drawer_info(self, source: str, translate: bool = True) -> None:
        """The one section's title on the bar (an English source kept translated, or a name as it
        is), or nothing."""
        self._drawer_info_source = source or ""
        self._drawer_info_translate = bool(translate)
        self._retranslate_drawer_info()

    def _retranslate_drawer_info(self) -> None:
        if self.advanced_button is None:
            return
        source = self._drawer_info_source
        self.advanced_button.set_info((tr(source) if self._drawer_info_translate else source) if source else "")

    def _clear_drawer(self, keep: QWidget | None) -> None:
        for box in self.tuning_boxes:
            box.setVisible(False)
        if self.drawer_toggles is not None and self.drawer_toggles is not keep:
            self.drawer_toggles.setVisible(False)
        self.drawer_toggles = None
        for widget in self._section_widgets:
            # the check boxes and the notes belong to the panel: they survive the row that held them
            for check in widget.findChildren(QCheckBox):
                check.setParent(self)
                check.setVisible(False)
            for note in widget.findChildren(QLabel):
                if note.property("role") == "section-note":
                    note.setParent(self)
                    note.setVisible(False)
            widget.setVisible(False)
            widget.deleteLater()
        self._section_widgets = []
        self.drawer_grid.clear()

    def has_advanced_controls(self) -> bool:
        return bool(self.tuning_boxes) or self.drawer_toggles is not None or bool(self._section_widgets)

    def drawer_controls(self) -> list[QWidget]:
        """The direct editing controls the drawer shows now, in reading order: the control of every
        labeled box, every bare control of the control band, and the check boxes of the sections'
        toggle rows. Not counted: the headings, the "More ... Settings..." link and the stem only pair
        of a multi stem model (``drawer_toggles``, a companion of Output Stems, not a tuning control).
        The design keeps this at three or fewer for every workflow, family and tool."""
        out: list[QWidget] = []
        for cell in self.drawer_grid.cells():
            widget = cell.widget
            if widget.isHidden() or widget is self._drawer_link_row or widget is self.drawer_toggles:
                continue
            if cell.label is not None:
                out.append(widget)
            elif widget in self._section_widgets:
                out.extend(check for check in widget.findChildren(QCheckBox) if not check.isHidden())
            elif cell.band == BAND_CONTROL:
                out.append(widget)
        return out

    # --- the "More ... Settings..." link ------------------------------------------------------------
    def set_drawer_link(self, text: str, page: str | None) -> None:
        """The quiet link at the foot of the drawer: ``text`` ("More Align Settings...") opens the
        Settings Guide on ``page``. None removes it (a tool whose every setting is in the drawer)."""
        self._drawer_link_text = text
        self._drawer_link_page = page
        self.close_drawer_menu()      # never left open on the previous tool's or model's lines
        self._ensure_link_row()
        self._retranslate_drawer_link()

    def set_drawer_reset(self, drawer: str | None) -> None:
        """The "Reset ... to Defaults" link at the left of the link row (a
        mini reset for each part of UVR): ``drawer`` is a drawer id of
        uvr6.settings.sections.DRAWER_SECTIONS, or None for a drawer with nothing of its own to
        reset. The link shares the row of the "More ... Settings..." link and is never counted as
        one of the drawer's controls."""
        from uvr6.settings import sections as SEC

        self._drawer_reset_section = drawer if drawer in SEC.DRAWER_SECTIONS else None
        self.close_drawer_menu()
        self._ensure_link_row()
        self._retranslate_drawer_link()

    def drawer_reset_section(self) -> str | None:
        return getattr(self, "_drawer_reset_section", None)

    def _ensure_link_row(self) -> None:
        """The "..." button and its menu, made once."""
        if self.drawer_menu_button is not None:
            return
        from PySide6.QtGui import QAction

        from uvr6.ui import popup_motion
        from uvr6.ui.widgets.common import IconButton

        button = DrawerDotsButton()
        i18n.bind_text(button, "More options for this section", "setAccessibleName")
        self.ctx.hints.topic(button, "drawer_menu")
        button.setVisible(False)
        menu = popup_motion.ScrollingMenu(button)
        more = QAction(menu)
        more.triggered.connect(self._on_drawer_link)
        reset = QAction(menu)
        reset.triggered.connect(self._on_drawer_reset)
        menu.addAction(more)
        menu.addAction(reset)
        button.clicked.connect(self.open_drawer_menu)
        button.installEventFilter(self)
        self.drawer_menu_button = button
        self.drawer_menu = menu
        self.drawer_more = more
        self.drawer_reset = reset
        i18n.bind(button, self._retranslate_drawer_link)
        if self.advanced_button is not None:
            self.advanced_button.set_menu_button(button)

    def _refresh_menu_presence(self, animate: bool = True) -> None:
        """The "..." button is there only while the drawer is open and has lines to offer."""
        button = self.drawer_menu_button
        if button is None:
            return
        bar = self.advanced_button
        present = bool(getattr(self, "_drawer_menu_shown", False)) and bar is not None and bar.isChecked()
        if present and self.drawer_is_moving() or (not present and self.drawer_is_moving()
                                                   and bool(getattr(self, "_drawer_menu_shown", False))):
            self._follow_drawer_dots()          # the drawer's frames fade the dots in or out
            return
        # still (or Reduce motion): shown or hidden at once, nothing left half drawn
        button.set_present(present, animate=False)

    def _follow_drawer_dots(self) -> None:
        """The "..." button's opacity on this frame of the drawer's motion: how far open the drawer is,
        its current height over its full height, so it follows the drawer's own duration and easing."""
        button = self.drawer_menu_button
        bar = self.advanced_button
        if button is None or bar is None or not bool(getattr(self, "_drawer_menu_shown", False)):
            return
        full = float(getattr(self, "_dots_full_height", 0) or 0)
        height = float(self.drawer_view.maximumHeight()) if self.drawer_is_moving() else (
            full if self._drawer_target else 0.0)
        opacity = (height / full) if full > 0 else (1.0 if self._drawer_target else 0.0)
        button.follow(bar.isChecked() and self._drawer_target, opacity)

    def close_drawer_menu(self) -> None:
        menu = getattr(self, "drawer_menu", None)
        if menu is not None and menu.isVisible():
            menu.close()

    def open_drawer_menu(self) -> None:
        """Open the drawer's menu under its button."""
        button = self.drawer_menu_button
        if button is None or not button.isVisible() or not self.drawer_menu.actions():
            return
        button.menu_open = True               # the hover look holds while the menu is open
        button.refresh_look()
        bar = self.advanced_button
        if bar is not None:
            bar.update()                      # its title stays at rest under the menu (_dots_busy)
        try:
            # its right edge on the button's right edge, never past the window's (macOS
            # cuts the menu's lines there), never narrower than
            # its words; on a window too narrow it starts at the screen's left edge
            from PySide6.QtCore import QPoint

            menu = self.drawer_menu
            width = max(menu.sizeHint().width(), menu.minimumSizeHint().width())
            right = button.mapToGlobal(QPoint(button.width(), button.height()))
            screen = button.screen().availableGeometry() if button.screen() is not None else None
            left = right.x() - width
            if screen is not None:
                left = max(screen.left(), min(left, screen.right() - width + 1))
            menu.open_below(QPoint(left, right.y()), anchor=button)
        finally:
            button.menu_open = False
            button.setDown(False)
            button.refresh_look()            # no stuck highlight once it closes
            if bar is not None:
                bar.update()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        # the "..." button opens its menu on Space, Enter and the Down arrow, like every menu button
        if obj is self.drawer_menu_button and event.type() == QEvent.KeyPress \
                and event.key() in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter, Qt.Key_Down):
            event.accept()
            self.open_drawer_menu()
            return True
        return super().eventFilter(obj, event)

    def _retranslate_drawer_link(self) -> None:
        if self.drawer_menu_button is None:
            return
        # an action reads "&" as a mnemonic mark: "Key & Tempo" is written as "Key && Tempo"
        text = tr(self._drawer_link_text) if self._drawer_link_text else ""
        self.drawer_more.setText(text.replace("&", "&&"))
        self.drawer_more.setVisible(bool(self._drawer_link_page))
        section = self.drawer_reset_section()
        if section:
            from uvr6.settings import sections as SEC

            self.drawer_reset.setText(SEC.reset_link_text(section).replace("&", "&&"))
        self.drawer_reset.setVisible(bool(section))
        shown = bool(self._drawer_link_page or section)
        self._drawer_menu_shown = shown
        self._refresh_menu_presence(animate=False)
        if self.advanced_button is not None:
            self.advanced_button._place_menu_button()
            self.advanced_button.update()

    def _on_drawer_link(self) -> None:
        if self._drawer_link_page:
            self.settings_page_requested.emit(self._drawer_link_page)

    def _on_drawer_reset(self) -> None:
        section = self.drawer_reset_section()
        if section:
            self.reset_section_requested.emit(section)

    def _place_drawer_link(self, row: int) -> None:
        """Nothing to place: the links are the bar's menu, so the drawer is one row
        shorter."""
        return
        self._drawer_link_row.setVisible(True)

    # --- the bound -------------------------------------------------------------------------------
    def set_drawer_limit(self, limit: int | None) -> None:
        """The most height the open drawer may take on this screen (the window decides)."""
        if limit == self.drawer_view.limit():
            return
        self.drawer_view.set_limit(limit)
        if self.drawer_view.isVisible() and not self.drawer_is_moving():
            self.drawer_view.updateGeometry()
            self.updateGeometry()       # the window refits the pane itself (it set the bound)

    def drawer_limit(self) -> int:
        return self.drawer_view.limit()

    def drawer_is_bounded(self) -> bool:
        """True when the open drawer is taller than its bound and scrolls inside it."""
        return self.drawer_view.isVisible() and self.drawer_view.is_bounded()

    def drawer_visible_height(self) -> int:
        """The height the drawer takes on screen now (0 when shut, less than its frame while sliding)."""
        return self.drawer_view.height() if self.drawer_view.isVisible() else 0

    def set_advanced(self, advanced: bool) -> None:
        advanced = bool(advanced)
        if advanced != self.advanced:
            self.advanced = advanced
            if self.advanced_button is not None and self.advanced_button.isChecked() != advanced:
                self.advanced_button.blockSignals(True)
                self.advanced_button.setChecked(advanced)
                self.advanced_button.blockSignals(False)
                self.advanced_button.rescale()
            self._show_drawer()
            self._refresh_menu_presence()       # the "..." button follows the drawer open or shut

    def _show_drawer(self) -> None:
        if self.advanced_button is not None:
            # no tuning for this workflow or tool: no bar either, nothing dead on the screen
            self.advanced_button.setVisible(self.has_advanced_controls())
        open_ = self.advanced and self.has_advanced_controls()
        if not open_:
            # a box inside the drawer that holds the focus lets it go before the drawer shuts: Qt
            # would hand it to the next control, the wrench, which would then stand lit for no reason
            focused = QApplication.focusWidget()
            if focused is not None and self.drawer_view.isAncestorOf(focused):
                focused.clearFocus()
        if self._can_animate() and open_ != self.drawer_is_open():
            self._animate_drawer(open_)
        else:
            self._settle_drawer(open_)
        self.updateGeometry()

    def drawer_is_open(self) -> bool:
        """Open, or opening (the drawer is on its way to its full height): where the drawer is
        heading, which a click mid way turns around before the motion has started again."""
        return self._drawer_target

    def drawer_is_moving(self) -> bool:
        return self._drawer_anim.state() == QAbstractAnimation.Running

    def drawer_end_height(self) -> int:
        """The height the drawer is heading for: its (bounded) full height while opening, 0 while
        closing, and what it has when it is still."""
        if self._drawer_anim.state() == QAbstractAnimation.Running:
            return int(self._drawer_anim.endValue())
        return self.drawer_view.height() if self.drawer_view.isVisible() else 0

    def drawer_progress(self) -> float:
        """How far along its motion the drawer is, 0 to 1 (eased, as its height is), and 1 when it is still."""
        anim = self._drawer_anim
        if anim.state() != QAbstractAnimation.Running:
            return 1.0
        start, end = float(anim.startValue()), float(anim.endValue())
        if end == start:
            return 1.0
        return min(1.0, max(0.0, (float(anim.currentValue()) - start) / (end - start)))

    def _can_animate(self) -> bool:
        """A short motion only where it can be seen and when it is wanted."""
        if bool(getattr(self.ctx.settings, "is_reduce_motion", False)):
            return False
        if getattr(self, "_switching", False):
            # a tool switch: the drawer is simply there inside the switch's cross-fade, never sliding
            # under it (a slide there would jerk the Start row)
            return False
        from uvr6.ui import popup_motion

        if not popup_motion.motion_allowed():
            return False                # the motions rest: frames came late a moment ago (never a stutter)
        return self.isVisible() and self.drawer_view.width() > 0

    def _drawer_height(self) -> int:
        """The height the drawer takes when it is fully open, at its current width, within its bound."""
        width = self.drawer_view.width() or self.width()
        return self.drawer_view.bounded_height(width)

    def drawer_natural_height(self) -> int:
        """The height the drawer's frame wants, bound or no bound."""
        return self.drawer_view.natural_height(self.drawer_view.width() or self.width())

    def _settle_drawer(self, open_: bool) -> None:
        """No motion: the drawer is simply there, or simply gone."""
        if self._drawer_anim.state() == QAbstractAnimation.Running:
            self._drawer_anim.stop()
        self.drawer_view.setMaximumHeight(QWIDGETSIZE_MAX)
        self.drawer_view.setVisible(open_)
        self.drawer.setVisible(open_)
        self._drawer_target = open_
        self.drawer_resized.emit()

    def _animate_drawer(self, open_: bool) -> None:
        """Slide the drawer open or shut from wherever it is now (a click mid way turns it around)."""
        anim = self._drawer_anim
        moving = anim.state() == QAbstractAnimation.Running
        if moving:
            anim.stop()
            start = self.drawer_view.maximumHeight()
        else:
            start = self.drawer_view.height() if self.drawer_view.isVisible() else 0
        self._drawer_target = open_
        if open_:
            self.drawer_view.setMaximumHeight(start)
            self.drawer_view.setVisible(True)
            self.drawer.setVisible(True)
            end = self._drawer_height()
        else:
            end = 0
        # the "..." fades over this same motion: its opacity is the height over the drawer's full height
        self._dots_full_height = max(1, int(self._drawer_height()))
        # the values are set quietly: a new end value would report a frame before the motion starts,
        # and the console would give the whole drawer at once instead of frame by frame
        anim.blockSignals(True)
        try:
            anim.setStartValue(min(start, QWIDGETSIZE_MAX))
            anim.setEndValue(end)
        finally:
            anim.blockSignals(False)
        import time

        self._drawer_frame_at = None
        self._drawer_started_at = time.perf_counter()
        self._drawer_slides += 1
        anim.start()

    _drawer_slides = 0                          # how many slides this panel has begun (the first builds what it shows)
    DRAWER_TAIL_PX = 4                          # the last pixels of a slide, where a late frame is not judged
    _drawer_frame_at: "float | None" = None     # when the slide's last frame came (perf_counter)
    _drawer_started_at: "float | None" = None   # when the slide was asked for, until its first frame

    def _on_drawer_frame(self, _value) -> None:
        import time

        from uvr6.ui import popup_motion

        running = self._drawer_anim.state() == QAbstractAnimation.Running
        now = time.perf_counter()
        before, self._drawer_frame_at = self._drawer_frame_at, now
        started, self._drawer_started_at = self._drawer_started_at, None
        # the first frame against the click, every later one against the frame before it
        late = popup_motion.start_late(started, now) if before is None else popup_motion.frame_late(before, now)
        # The slide's tail is not judged, its last frame least of all. The height is a whole number
        # and Qt reports a frame only when it changes: near the end of the ease it stands at one value
        # for two or three ticks, a long gap between two reports with the clock on time
        # throughout. And a frame that
        # moves the drawer a pixel or two is no stutter whenever it comes
        try:
            in_tail = abs(int(self._drawer_anim.endValue()) - int(_value)) <= self.DRAWER_TAIL_PX
        except (TypeError, ValueError):
            in_tail = True
        if running and not in_tail and late:
            # a frame came late (on a slower machine everything that drops stutters): the
            # slide ends at once on its end state, once this frame is through. Never a stutter
            self._drawer_frame_at = None
            popup_motion.cut_short(self._drawer_slides > 1)
            QTimer.singleShot(0, self._end_drawer_slide)
        elif running and self._one_pixel_left(_value):
            # One pixel from the end, the last pixel comes on the next tick. Left to its curve the height
            # stands at this value for two or three ticks and then reports its last pixel together with
            # all the work of settling, a last frame of 30 to 49 ms on slow hardware. The eye loses
            # nothing:
            # the same pixel, 16 to 32 ms sooner. A click that turned the slide around meanwhile is not ended
            slide = self._drawer_slides
            QTimer.singleShot(self.DRAWER_LAST_PIXEL_MS, lambda: self._drawer_slides == slide and self._end_drawer_slide())
        self.drawer_resized.emit()
        if running:
            self._follow_drawer_dots()

    DRAWER_LAST_PIXEL_MS = 14                   # one tick of the animation's clock (16 ms), a little early

    def _one_pixel_left(self, value) -> bool:
        try:
            return abs(int(self._drawer_anim.endValue()) - int(value)) == 1
        except (TypeError, ValueError):
            return False

    def _end_drawer_slide(self) -> None:
        anim = self._drawer_anim
        if shiboken6.isValid(self) and anim.state() == QAbstractAnimation.Running:
            self._drawer_frame_at = None
            anim.setCurrentTime(anim.duration())    # its last frame, then its own finished signal

    def _on_drawer_settled(self) -> None:
        self._settle_drawer(self._drawer_target)
        self._refresh_menu_presence(animate=False)  # exactly 0 or 1 at the end, out of the Tab order when gone
        if self.advanced_button is not None:
            self.advanced_button._check_hover()     # the hover follows the pointer once the drawer is still

    # --- shared controls -------------------------------------------------------------
    def quick_options(self) -> QWidget:
        """The quick options cluster: a tool's own switches, added with add_toggle (GPU Conversion and
        Sample Mode are the window's Run Options, the same for every workflow)."""
        box = QWidget(self)
        box.setVisible(False)
        layout = QHBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addStretch(1)   # the cluster keeps its own width, centered under the controls above
        layout.addStretch(1)
        self._checkbox_layout = layout
        box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.checkbox_box = box
        self.rescale()
        return box

    def add_toggle(self, check: QCheckBox, index: int | None = None) -> None:
        """Put another check box into the quick options cluster (hidden until a mode shows it).

        ``index`` counts the cluster's controls (0 puts it first). Without one the box goes last."""
        self.column_check(check)
        self.add_quick_control(check, index)

    def add_quick_control(self, widget: QWidget, index: int | None = None) -> None:
        """Put a control into the quick options cluster: a check box, or a compact menu button of a
        tool's optional behaviour (Align Outputs, Ensemble Options), hidden until a mode shows it."""
        layout = self._checkbox_layout
        controls = self.quick_controls()
        widget.setParent(self.checkbox_box)
        widget.setVisible(False)
        if index is None or index >= len(controls):
            layout.insertWidget(layout.count() - 1, widget)      # before the trailing stretch
        else:
            layout.insertWidget(layout.indexOf(controls[index]), widget)

    def quick_controls(self) -> list[QWidget]:
        """Every control of the cluster (check boxes and menu buttons), in order."""
        layout = self._checkbox_layout
        out = []
        for i in range(layout.count()):
            widget = layout.itemAt(i).widget()
            if widget is not None:
                out.append(widget)
        return out

    def quick_boxes(self) -> list[QCheckBox]:
        """The check boxes of the cluster, in order."""
        return [widget for widget in self.quick_controls() if isinstance(widget, QCheckBox)]

    def stem_output_control(self, label: str = S.OUTPUT_STEMS_MAIN_LABEL, topic: str = "output_stems",
                            primary_key: str = "is_primary_stem_only", secondary_key: str = "is_secondary_stem_only",
                            labeled: bool = True) -> StemOutputCombo:
        """The Output Stems choice for a two stem result: one choice instead of two "Only" boxes.

        With ``labeled`` it becomes a cell of its own (stems_box). A panel that puts it into a
        shared cell (Separation, which swaps it with the stem picker) labels that cell itself."""
        self.stem_output = StemOutputCombo(self.ctx.binder, primary_key, secondary_key)
        self.stem_output.setParent(self)
        if labeled:
            self.stems_box = self.labeled(label, self.stem_output, topic=topic)
        else:
            self.ctx.hints.topic(self.stem_output, topic)
        return self.stem_output

    def stem_toggles(self, primary_key: str = "is_primary_stem_only", secondary_key: str = "is_secondary_stem_only") -> QWidget:
        """<Stem> Only and <Other> Only for a multi stem model, a pair for the drawer's toggle row."""
        box = QWidget(self)
        box.setVisible(False)
        layout = QHBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        self._stem_toggle_layout = layout
        binder = self.ctx.binder
        self.primary_only = QCheckBox(c.PRIMARY_STEM_ONLY)
        self.secondary_only = QCheckBox(f"{c.SECONDARY_STEM} Only")
        binder.bind_check(self.primary_only, primary_key)
        binder.bind_check(self.secondary_only, secondary_key)
        # one or the other, never both (UVR5 unticked the other box): both ticked would write nothing
        primary, secondary = self.primary_only, self.secondary_only
        primary.toggled.connect(lambda on: on and secondary.isChecked() and secondary.setChecked(False))
        secondary.toggled.connect(lambda on: on and primary.isChecked() and primary.setChecked(False))
        self.ctx.hints.topic(self.primary_only, "stem_only")
        self.ctx.hints.topic(self.secondary_only, "stem_only")
        # While All Stems is chosen there is nothing to single out, and a greyed out pair reading
        # "Primary Stem Only" and "Secondary Stem Only" would make a six stem model look like a two
        # stem one. One plain line stands there instead,
        # and the two boxes show once a single stem is chosen in Output Stems, named after it.
        self.stem_hint = QLabel()
        self.stem_hint.setProperty("role", "status")
        self.stem_hint.setAlignment(Qt.AlignCenter)
        i18n.bind_text(self.stem_hint, "To save one stem only, choose that stem in Output Stems.")
        box.stem_hint = self.stem_hint
        layout.addStretch(1)   # centered like the quick options above the bar
        layout.addWidget(self.stem_hint)
        layout.addWidget(self.primary_only)
        layout.addWidget(self.secondary_only)
        layout.addStretch(1)
        self.primary_only.setVisible(False)
        self.secondary_only.setVisible(False)
        self._stem_names: tuple[str | None, str | None] = (None, None)
        i18n.bind(self, self._retranslate_stems)
        box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        for check in (self.primary_only, self.secondary_only):
            self.column_check(check)
        self.rescale()
        return box

    @staticmethod
    def column_check(check: QCheckBox) -> None:
        """A check box of a toggle row: one control height tall, so it keeps the grid's rhythm."""
        check.setProperty("role", "column")

    def sample_mode_text(self) -> str:
        return tr("Sample Mode ({0}s)").format(self.ctx.settings.model_sample_mode_duration)

    def _retranslate_stems(self) -> None:
        if self.primary_only is None:
            return
        primary, secondary = self._stem_names
        if not primary:
            self.primary_only.setText(tr(c.PRIMARY_STEM_ONLY))
            self.secondary_only.setText(tr("{0} Only").format(c.SECONDARY_STEM))
        else:
            self.primary_only.setText(tr("{0} Only").format(primary))
            self.secondary_only.setText(tr("{0} Only").format(secondary))

    def set_stem_labels(self, primary: str | None, secondary: str | None = None, enabled: bool = True,
                        keep_flags: bool = False) -> None:
        """UVR5 update_stem_checkbox_labels: the two "Only" boxes name the stems of the chosen stem.
        ``keep_flags``: the boxes go blank and disabled but keep their ticks, for a two stem model
        whose choice lives in Output Stems on the same settings."""
        if self.primary_only is None:
            return
        if not primary or primary in (c.ALL_STEMS, c.PRIMARY_STEM):
            self._stem_names = (None, None)
            enabled = False
        else:
            self._stem_names = (primary, secondary or c.secondary_stem(primary))
        self._retranslate_stems()
        self.primary_only.setEnabled(enabled)
        self.secondary_only.setEnabled(enabled)
        # the pair shows when there is a stem to single out, the line that says how to get there otherwise
        self.primary_only.setVisible(enabled)
        self.secondary_only.setVisible(enabled)
        hint = getattr(self.primary_only.parentWidget(), "stem_hint", None)
        if hint is not None:
            hint.setVisible(not enabled)
        if not enabled and not keep_flags:
            if self.primary_only.isChecked():
                self.primary_only.setChecked(False)
            if self.secondary_only.isChecked():
                self.secondary_only.setChecked(False)

    def saved_settings_control(self) -> LabeledControl:
        combo = OptionCombo()
        combo.set_menu_like()               # its rows are commands: the arrow keys open the list
        combo.setCurrentText(c.SELECT_SAVED_SET)
        self.saved_settings_combo = combo
        self.refresh_saved_settings()
        combo.activated.connect(self._on_saved_settings)
        self.ctx.signals.presets_changed.connect(self.refresh_saved_settings)
        self.saved_box = self.labeled(S.SELECT_SAVED_SETTINGS_MAIN_LABEL, combo, topic="saved_settings")
        return self.saved_box

    def refresh_saved_settings(self) -> None:
        combo = self.saved_settings_combo
        combo.blockSignals(True)
        combo.clear()
        combo.addItem(c.SELECT_SAVED_SET)
        names = self.ctx.presets.list_settings()
        combo.addItems(names)
        combo.insertSeparator(combo.count())
        combo.addItem(c.SAVE_SETTINGS)
        combo.addItem(c.RESET_TO_DEFAULT)
        combo.setCurrentIndex(0)
        combo.blockSignals(False)

    def _on_saved_settings(self, index: int) -> None:
        text = self.saved_settings_combo.itemText(index)
        self.saved_settings_combo.setCurrentIndex(0)
        if text and text != c.SELECT_SAVED_SET:
            self.saved_settings_action.emit(text)

    def model_control(self, label: str, placeholder: str = c.CHOOSE_MODEL) -> LabeledControl:
        combo = ModelCombo(placeholder)
        self.model_combo = combo
        self.model_box = self.labeled(label, combo, topic="choose_model")
        return self.model_box

    def model_actions(self) -> list[str]:
        actions = [c.INSTALL_NEW_MODEL, c.CHANGE_A_MODEL_DEFAULT, c.MANAGE_MODELS, c.OPEN_MODELS_FOLDER, c.DOWNLOAD_MORE]
        return actions

    def rescale(self) -> None:
        """Spacing that the layouts take from the theme (the grids read the theme themselves)."""
        t = theme.current()
        self.outer.setSpacing(t.panel_gap)
        self.drawer_layout.setContentsMargins(0, t.panel_gap, 0, 0)
        for name in ("_checkbox_layout", "_stem_toggle_layout"):
            layout = getattr(self, name, None)
            if layout is not None:
                layout.setSpacing(t.quick_gap)   # the cluster's own gap, tighter than the grid's columns
        for name in ("_toggles_default", "_toggles_demucs"):
            # both rows of stem check boxes, the hidden one too: it would otherwise keep the gap of the
            # text size it was built at and show it when its turn comes
            row = getattr(self, name, None)
            if row is not None and row.layout() is not None:
                row.layout().setSpacing(t.quick_gap)
        for widget in self._section_widgets:
            # a heading row with its note and a row of check boxes carry the cluster's gap, which
            # follows a Text Size change here
            row_layout = widget.layout()
            if isinstance(row_layout, QHBoxLayout):
                row_layout.setSpacing(t.quick_gap)
            # a section heading's text starts under the bar's title (the bar's own text inset)
            for heading in [widget, *widget.findChildren(QLabel)]:
                if isinstance(heading, QLabel) and heading.property("role") == "drawer-heading":
                    heading.setIndent(t.text_inset)
        self.grid.invalidate()
        self.drawer_grid.invalidate()
        self.drawer_view.updateGeometry()

    # --- hooks for subclasses ----------------------------------------------------------
    def refresh_models(self) -> None:
        """Called when the registry changed."""

    def on_shown(self) -> None:
        """Called when the panel becomes the visible workflow."""


BoundedDrawer = BoundedBox    # the drawer's own name for it

__all__ = ["ModePanel", "DisclosureBar", "DrawerSection", "BoundedBox", "BoundedDrawer", "LabeledControl", "BAND_BOTH", "BAND_CONTROL",
           "MIN_DRAWER_HEIGHT", "DRAWER_DURATION_MS", "QWIDGETSIZE_MAX"]
