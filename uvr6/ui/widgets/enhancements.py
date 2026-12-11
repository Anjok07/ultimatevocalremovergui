"""The Inference Enhancements button and its popup panel.

The Advanced Controls drawer of a separation model holds three controls:
the family's two tuning boxes and this button. The button opens a small
panel anchored under it with the enhancements the chosen architecture
supports (``SeparationPanel.drawer_plan`` decides which from the
augmentation capabilities): TTA as Off or On, Shift Averaging, the
BigShifts pass count, Demucs' own Shifts, and the number of runs per file
the settings add up to. The panel reuses the panel's own labeled controls
and their bindings (the keys ``is_tta``, ``shift_averaging``,
``bigshifts_passes`` and ``shifts`` are written by those bindings), so a
preset, the Settings Guide and the popup always agree.

The button is a labeled control of the drawer's third cell:
the field label over it says "Inference Enhancements", its face says only
what is on ("TTA, BigShifts x4", "None"), the way a combo shows its value,
so the face always fits and the title never has to give way to the state.

The panel is a ``Qt.Popup`` frame, built once and filled again when the
model's family changes. Its width is derived from the heading row, the
control columns and the button, bounded by the window, the screen and a
cap. It hangs from its button the way a
dropdown list hangs from its box: the right edges meet,
it lies on the button's edge line with the grey seam across the button,
it fades and settles in like a list, above the button only when nothing
fits below, always inside the window's content and the screen. The button
wears a box's looks: the open edge while the panel is up, and nothing of
it once the panel is shut. Before it is placed, the button is scrolled into view
inside its drawer and the options pane, so the panel never opens from a
control that is out of sight. It never resizes the main window, and it
closes on Escape, on a click outside and when the application loses the
focus. A mouse open leaves the keyboard on the frame, a keyboard open
(Space, Enter, the Down arrow) puts it on the first control, and Tab walks
the controls.
"""
from __future__ import annotations

import sys

from PySide6.QtCore import QEvent, QPoint, Qt, Signal
from PySide6.QtGui import QCursor, QGuiApplication
from PySide6.QtWidgets import QApplication, QFrame, QHBoxLayout, QLabel, QLayout, QSizePolicy, QStyle, QVBoxLayout, QWidget

from uvr6.ui import i18n, popup_motion, theme, windows
from uvr6.ui.widgets.form_grid import FormGrid, LabeledControl
from uvr6.ui.widgets.menu_button import MENU_BUTTON_MIN_WIDTH, MENU_BUTTON_WIDTH, SummaryButton

POPUP_MIN_WIDTH = 200    # the narrowest the panel opens, at scale 1.0
POPUP_MAX_WIDTH = 440    # the widest, before the window and the screen have their say
POPUP_COLUMN = 160       # the least a control column of the panel is wide, at scale 1.0
POPUP_GAP = -1           # the panel lies on its button's edge line, as a dropdown list lies on its box
NOTE_INSET = 18          # the pass count's distance from the heading, inside its own margins
BUTTON_WIDTH = MENU_BUTTON_WIDTH         # the button's own width hint (the drawer's column decides its real width)
BUTTON_MIN_WIDTH = MENU_BUTTON_MIN_WIDTH  # the least it asks of the grid (the face is elided below that)


class EnhancementsButton(SummaryButton):
    """The drawer's third control: opens the popup on a click, Space, Enter or the Down arrow."""

    open_requested = Signal(bool)     # True when the keyboard opened it (the first control takes the focus)

    def __init__(self, parent=None):
        super().__init__(parent, face_only=True)
        self.set_title("Inference Enhancements")
        # it reads as a dropdown box, so it wears a box's looks: the theme gives it a box's
        # hover and focus edge and no fill, and the open look is the one of an open box
        # (popup_side, set by the panel)
        self.setProperty("dropdown", "true")
        self._panel_open = False
        self._by_keys = False       # the focus came by the keyboard: only then is its edge shown
        self.clicked.connect(lambda _checked=False: self.open_requested.emit(False))

    def open_menu(self) -> None:
        self._by_keys = True
        self.open_requested.emit(True)

    # --- the looks of a dropdown box ---------------------------------------------------------------
    def set_open(self, open_: bool) -> None:
        """Its panel is open. Never painted pressed: an open box has no fill, only the list's edge."""
        open_ = bool(open_)
        if open_ != self._panel_open:
            self._panel_open = open_
            self.update()

    def is_open(self) -> bool:
        return self._panel_open

    def _is_lit(self) -> bool:
        return self.isEnabled() and (self._panel_open or super()._is_lit())

    def initStyleOption(self, option) -> None:  # noqa: N802
        super().initStyleOption(option)
        # the focus edge is for the keyboard: the focus the panel hands back after a mouse visit
        # shows nothing (a clicked button never keeps a lit frame, accessibility.py)
        if not self._by_keys:
            option.state &= ~QStyle.State_HasFocus
        # an open box shows the open look alone, and a pointer that left while the panel covered
        # the button leaves no hover behind
        if self._panel_open or not self.underMouse():
            option.state &= ~QStyle.State_MouseOver

    def focusInEvent(self, event) -> None:  # noqa: N802
        reason = event.reason()
        if reason == Qt.MouseFocusReason:
            self._by_keys = False
        elif reason not in (Qt.PopupFocusReason, Qt.ActiveWindowFocusReason):
            self._by_keys = True     # Tab, Shift+Tab, a shortcut, a caller's setFocus
        super().focusInEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802
        if event.reason() not in (Qt.PopupFocusReason, Qt.ActiveWindowFocusReason):
            self._by_keys = False
        super().focusOutEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self._by_keys = False
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        self._by_keys = True
        super().keyPressEvent(event)

    def settle_look(self) -> None:
        """The panel is shut: nothing of the open look stays. A pointer that moved away while the
        panel was up never told the button it left (macOS, a click outside the window): told now."""
        if self.isDown():
            self.setDown(False)
        if self.underMouse() and not self.rect().contains(self.mapFromGlobal(QCursor.pos())):
            QApplication.sendEvent(self, QEvent(QEvent.Leave))
        self.update()


class EnhancementsPopup(QFrame):
    """The anchored panel: a heading with the pass count at its right, the controls in a grid."""

    closed = Signal()

    def __init__(self, parent: QWidget | None = None):
        # frameless as well as a popup: no platform (the offscreen one included) may put
        # a frame around it, so the place computed is the place it takes
        flags = Qt.Popup | Qt.FramelessWindowHint
        if sys.platform == "darwin":
            flags |= Qt.NoDropShadowWindowHint     # as the lists: no system shadow line (popup_motion.quiet_shadow)
        super().__init__(parent, flags)
        self.setProperty("role", "popup")
        self.setFocusPolicy(Qt.StrongFocus)
        self._layout = QVBoxLayout(self)
        self._layout.setSizeConstraint(QLayout.SetNoConstraint)
        self.head = QWidget(self)
        self._head_layout = QHBoxLayout(self.head)
        self._head_layout.setContentsMargins(0, 0, 0, 0)
        self._head_layout.setSpacing(0)     # the heading's rule and the note's meet: one line edge to edge
        self.heading = QLabel(self.head)
        self.heading.setProperty("role", "drawer-heading")
        self.heading.setIndent(0)
        self.heading.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        i18n.bind_heading(self.heading, "Inference Enhancements")
        self._head_layout.addWidget(self.heading, 1)
        self._note: QWidget | None = None
        self._layout.addWidget(self.head)
        self.grid = FormGrid(2)
        self._layout.addLayout(self.grid)
        self._boxes: list[LabeledControl] = []
        self._anchor: QWidget | None = None
        self._downward = True       # it hangs below its button (above when nothing fits below)
        self._joined = False        # it lies on the button's edge line (not when a short screen clamps it)
        theme.notifier.changed.connect(self.rescale)
        app = QGuiApplication.instance()
        if app is not None:
            app.applicationStateChanged.connect(self._on_application_state)
        self.rescale()

    # --- content ---------------------------------------------------------------------------------
    def set_note(self, note: QWidget) -> None:
        """The pass count label (the panel owns it), at the right of the heading, its own inset
        keeping it off the heading's text (the layout has no spacing, so the rule under the two
        runs without a hole)."""
        if self._note is note:
            return
        self._note = note
        note.setParent(self.head)
        note.setContentsMargins(theme.pixel(NOTE_INSET), 0, 0, 0)
        self._head_layout.addWidget(note, 0)
        note.setVisible(True)

    def set_boxes(self, boxes: list) -> None:
        """The labeled controls the chosen architecture supports, two to a row (one alone spans both)."""
        for box in self._boxes:
            box.setVisible(False)
        self.grid.clear()
        self._boxes = list(boxes)
        if len(self._boxes) == 1:
            self.grid.add_labeled(self._boxes[0], 0, 0, colspan=2)
        else:
            for index, box in enumerate(self._boxes):
                self.grid.add_labeled(box, index // 2, index % 2)
        for box in self._boxes:
            box.control.installEventFilter(self)
            box.setVisible(True)
        self.updateGeometry()

    def boxes(self) -> list:
        return list(self._boxes)

    def columns(self) -> int:
        return 1 if len(self._boxes) <= 1 else 2

    def first_control(self) -> QWidget | None:
        for box in self._boxes:
            if box.control.isEnabled():
                return box.control
        return self._boxes[0].control if self._boxes else None

    def rescale(self) -> None:
        t = theme.current()
        self._layout.setContentsMargins(t.panel_gap, theme.pixel(6), t.panel_gap, t.panel_gap)
        self._layout.setSpacing(theme.pixel(6))
        if self._note is not None:
            self._note.setContentsMargins(theme.pixel(NOTE_INSET), 0, 0, 0)
        self.grid.invalidate()

    # --- placing --------------------------------------------------------------------------------
    def _head_width(self) -> int:
        """The heading and the widest pass count on one line, with the note's inset."""
        fm = self.heading.fontMetrics()
        width = fm.horizontalAdvance(self.heading.text()) + theme.pixel(NOTE_INSET)
        if self._note is not None:
            note_fm = self._note.fontMetrics()
            widest = max(note_fm.horizontalAdvance(self._note.text()),
                         note_fm.horizontalAdvance(i18n.tr("{0} passes per file").format(88)))
            width += widest
        return width

    def wanted_width(self, button: QWidget) -> int:
        """The panel's width, derived: the heading row or the control columns, whichever is wider,
        with the frame's margins, never narrower than the button, bounded by the window's content,
        the screen and a cap, and at least POPUP_MIN_WIDTH."""
        t = theme.current()
        columns = self.columns()
        grid = columns * theme.pixel(POPUP_COLUMN) + (columns - 1) * t.column_gap
        inner = max(self._head_width(), grid, self.grid.minimumSize().width())
        width = max(button.width(), inner + 2 * t.panel_gap + 2)
        area = windows.available_geometry(button)
        window = button.window()
        cap = min(area.width() - 2 * windows.SCREEN_MARGIN, theme.pixel(POPUP_MAX_WIDTH))
        if window is not None:
            cap = min(cap, window.width() - 2 * t.margin)
        return max(theme.pixel(POPUP_MIN_WIDTH), min(width, cap))

    @staticmethod
    def _reveal(button: QWidget) -> None:
        """Scroll the drawer and the options pane so that the whole button is in view."""
        parent = button.parentWidget()
        while parent is not None:
            reveal = getattr(parent, "ensure_visible", None)
            if callable(reveal):
                reveal(button)
            parent = parent.parentWidget()

    def place_at(self, button: QWidget) -> None:
        """Size the panel for its content and hang it from ``button`` the way a dropdown list hangs
        from its box: on the button's edge line (one thin line between them), the right edges meet,
        above it only when nothing fits below, inside the window's content edges and the screen's
        available area."""
        self._reveal(button)
        self.ensurePolished()           # measured with the theme's fonts, not the unstyled ones
        area = windows.available_geometry(button)
        width = self.wanted_width(button)
        self.setFixedWidth(width)
        self._layout.activate()
        height = self.heightForWidth(width) if self.hasHeightForWidth() else self.sizeHint().height()
        height = max(theme.pixel(40), min(height, area.height()))
        self.resize(width, height)
        origin = button.mapToGlobal(QPoint(0, 0))
        x = origin.x() + button.width() - width
        below = origin.y() + button.height() + POPUP_GAP
        above = origin.y() - POPUP_GAP - height
        y = below
        if y + height - 1 > area.bottom() and above >= area.top():
            y = above
        window = button.window()
        if window is not None:
            margin = theme.current().margin
            left_edge = window.mapToGlobal(QPoint(margin, 0)).x()
            right_edge = window.mapToGlobal(QPoint(window.width() - margin, 0)).x()
            x = max(left_edge, min(x, right_edge - width))
        x = max(area.left(), min(x, area.right() + 1 - width))
        y = max(area.top(), min(y, area.bottom() + 1 - height))
        self._downward = y != above or y == below
        self._joined = y in (below, above)
        self.move(x, y)

    def open_at(self, button: QWidget, keyboard: bool = False) -> None:
        """Show the panel under ``button``. With ``keyboard`` the first control takes the focus
        (the user came by the keys), otherwise the frame keeps it and Tab reaches the controls."""
        self._anchor = button
        self.setAttribute(Qt.WA_NoMouseReplay, False)
        self.place_at(button)
        # it opens the way every list does: drawn whole, then the fade and the settle, joined to
        # its button by the grey seam, the button wearing the open look of a box
        popup_motion.before_show(self)
        self.show()
        self.raise_()
        if self._joined:
            popup_motion.hang_from(self, button, self._downward)
        else:
            popup_motion.let_go(self, button)
        # a panel a short screen clamps only fades: a settle would start past the screen's edge
        popup_motion.fade_in(self, self._downward, settle=self._joined)
        first = self.first_control() if keyboard else None
        (first or self).setFocus(Qt.PopupFocusReason)

    def anchor(self) -> QWidget | None:
        return self._anchor

    # --- closing --------------------------------------------------------------------------------
    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Escape:
            event.accept()
            self.close()
            return
        super().keyPressEvent(event)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        # Escape on a control inside closes the panel (a spin box's line edit would swallow it)
        if event.type() == QEvent.KeyPress and event.key() == Qt.Key_Escape and self.isVisible():
            self.close()
            return True
        return super().eventFilter(obj, event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        # a press on the button while the panel is open closes it and stays closed, as a press on
        # an open box does: without this Qt hands the press on to the button, which would open it again
        anchor = self._anchor
        outside = not self.rect().contains(event.position().toPoint())
        if anchor is not None and outside and anchor.rect().contains(anchor.mapFromGlobal(event.globalPosition().toPoint())):
            self.setAttribute(Qt.WA_NoMouseReplay)
        super().mousePressEvent(event)

    def event(self, event) -> bool:
        if event.type() == QEvent.WindowDeactivate and self.isVisible():
            self.close()        # the application lost the focus: nothing floats over another program
        return super().event(event)

    def _on_application_state(self, state) -> None:
        # macOS, a click outside the window: the application is no longer the active one
        if state != Qt.ApplicationActive and self.isVisible():
            self.close()

    def paintEvent(self, event) -> None:  # noqa: N802
        # its window has clear corners (popup_motion.round_window: no sharp edges),
        # so nothing fills it from behind: the stylesheet's rounded surface is painted here, then the frame
        if self.testAttribute(Qt.WA_TranslucentBackground):
            from PySide6.QtGui import QPainter
            from PySide6.QtWidgets import QStyleOption

            painter = QPainter(self)
            option = QStyleOption()
            option.initFrom(self)
            self.style().drawPrimitive(QStyle.PE_Widget, option, painter, self)
            painter.end()
        super().paintEvent(event)

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        popup_motion.settle_now(self)
        anchor = self._anchor
        popup_motion.let_go(self, anchor)
        self.closed.emit()
        settle = getattr(anchor, "settle_look", None)
        if callable(settle):
            try:
                settle()
            except RuntimeError:        # the button is already deleted (the window closing)
                pass


__all__ = ["EnhancementsButton", "EnhancementsPopup", "POPUP_MIN_WIDTH", "POPUP_MAX_WIDTH", "POPUP_COLUMN", "POPUP_GAP",
           "BUTTON_WIDTH", "BUTTON_MIN_WIDTH"]
