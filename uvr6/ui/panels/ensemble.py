"""Ensemble Mode panel: stem pair, algorithm, saved ensembles and the model list.

Same grid as the Separation workflow: the stem pair and the algorithm on
the first row, the Saved Ensembles picker and Output Stems (both stems
of the pair, or either one, the two "Only" flags as one choice) on the
second, and the model list down the right. Each row of the list shows the
model name with its family (VR, MDX-Net, BS-Roformer, Demucs v4 ...) dim
beside it, the same names the Separation picker uses. The one line under
the pickers is a condition: "Needs two or more models."
while fewer than two are ticked, nothing otherwise. The pair, the
algorithm and the stems are the controls above it, which say the rest.
"""
from __future__ import annotations

import logging

from PySide6.QtCore import QEvent, QPoint, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QGridLayout, QLabel, QListWidget, QListWidgetItem, QMenu, QPushButton, QScrollArea, QSizePolicy, QSlider,
    QStyle, QVBoxLayout, QWidget,
)

from PySide6.QtWidgets import QCheckBox

from uvr6 import constants as c
from uvr6.audio import ensemble_algorithms as EA
from uvr6.inference.context import EnsembleSelection
from uvr6.ui import i18n, theme
from uvr6.ui import strings as S
from uvr6.ui.context import UIContext
from uvr6.ui.i18n import tr
from uvr6.ui.panels.base import BAND_BOTH, ModePanel
from uvr6.ui.pages import PAGE_ENSEMBLE
from uvr6.ui.widgets.common import OptionCombo, section_label, set_role, still_label
from uvr6.ui.widgets.family_delegate import FAMILY_ROLE, FAVORITE_ROLE, STARRABLE_ROLE, FamilyDelegate
from uvr6.ui.widgets.form_grid import LabeledControl

log = logging.getLogger(__name__)

TAG_ROLE = Qt.UserRole
WEIGHTS_KEY = "ensemble_model_weights"     # how many times a model counts in an average (model -> 2 to 10)

# Length Handling: the ensemble_trim_shortest boolean, shown as the two things it can do
LENGTH_PAD = "Pad to Longest"
LENGTH_TRIM = "Trim to Shortest"
LENGTH_HANDLING = (LENGTH_PAD, LENGTH_TRIM)


def length_handling_value(label: str) -> bool:
    return str(label).strip().lower().startswith("trim") or str(label).strip().lower() in ("true", "1")


def length_handling_label(value) -> str:
    on = value if isinstance(value, bool) else str(value).strip().lower() in ("true", "1", "trim to shortest")
    return LENGTH_TRIM if on else LENGTH_PAD


def fill_algorithm_combo(combo: OptionCombo, keys, current: str | None = None) -> None:
    """The combo shows friendly labels and keeps the stored names as item data."""
    combo.blockSignals(True)
    combo.clear()
    for key in keys:
        combo.addItem(EA.pair_label(key), key)
    if current is not None:
        index = combo.findData(current)
        if index < 0 and current:
            combo.addItem(EA.pair_label(current), current)     # a saved ensemble with a pair not on the list
            index = combo.count() - 1
        combo.setCurrentIndex(max(0, index))
    combo.blockSignals(False)


class ModelListWidget(QListWidget):
    """Checkable model list that grows with the window (rows, not pixels).

    UVR5's look (uvr6.ui.widgets.model_list_look): the rows one step smaller
    than the window's text, every name whole (never cut with "..."), a long one reached with the
    scrollbar at the bottom, and UVR5's small scrollbars with their arrows on both sides when they
    are needed. Each row starts with its network as the Download Center's tag (FamilyDelegate's
    ``scroll``). At rest the list sits scrolled fully left so every row shows its tag: after a
    refresh, a theme or text size change and a tick it goes back there.

    Only whole rows show: the list scrolls a row at a time, and the part of the height that holds
    no whole row is a margin under the last one, so no row is ever cut by the list's bottom or the
    scrollbar.

    The sideways bar shows only when called: at rest a long name ends in "..." and no bar shows. The pointer at the
    list's bottom edge fades in a thin bar laid over the list (it takes no room, nothing moves), and
    it fades out when the pointer leaves. Scrolled sideways (the bar, Shift and the wheel, a trackpad)
    every name shows whole, back at the left the "..." return. The full name stays in each row's
    tooltip and accessible name."""

    SELECTOR = "QListWidget#ensembleModels"
    EDGE_ZONE = 2.0         # the bottom band that calls the bar, in the bar's own heights

    def __init__(self, parent=None):
        self._bottom_margin = 0     # the margin under the last whole row (set before Qt calls updateGeometries)
        self._left_pending = False
        self._widest = None         # the widest row, measured once until the rows or the text change
        super().__init__(parent)
        self.setProperty("role", "models")
        self.setObjectName("ensembleModels")
        self.delegate = FamilyDelegate(self, row_toggles=True, scroll=True)
        self.setItemDelegate(self.delegate)
        self.setSelectionMode(QAbstractItemView.NoSelection)
        self.setMouseTracking(True)
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerItem)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)     # the overlay bar below stands in for it
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setTextElideMode(Qt.ElideNone)
        self._make_side_bar()
        model = self.model()
        model.rowsInserted.connect(self.rest_left)
        model.modelReset.connect(self.rest_left)
        model.dataChanged.connect(self._on_data_changed)
        for changed in (model.rowsInserted, model.rowsRemoved, model.modelReset, model.layoutChanged):
            changed.connect(self._forget_widest)
        theme.notifier.changed.connect(self.rescale)
        self.rescale()

    # --- the look ---------------------------------------------------------------------------
    def restyle(self) -> None:
        """The list's own style sheet: the smaller rows and UVR5's scrollbars in the theme's colours."""
        from uvr6.ui.widgets import model_list_look

        self.setStyleSheet(model_list_look.stylesheet(self.SELECTOR))

    def base_row_height(self) -> int:
        """A row in the window's text size: what the list's minimum and its size hint count in, so
        the smaller rows change nothing of the window's layout."""
        from PySide6.QtGui import QFontMetrics
        from PySide6.QtWidgets import QApplication

        return QFontMetrics(QApplication.font()).height() + 2 * theme.pixel(theme.MODEL_ROW_PADDING)

    def row_height(self) -> int:
        """One model row as shown: the row's smaller text line and the stylesheet's padding above and
        below it (the one number the stylesheet rule and this widget share, theme.MODEL_ROW_PADDING)."""
        return self.fontMetrics().height() + 2 * theme.pixel(theme.MODEL_ROW_PADDING)

    def rescale(self) -> None:
        self._widest = None
        self.restyle()
        self.ensurePolished()
        self.setMinimumHeight(self.base_row_height() * 4 + theme.pixel(8))
        self._hint_rows = 6
        self.updateGeometry()
        self.scheduleDelayedItemsLayout()
        self.rest_left()

    def sizeHint(self) -> QSize:
        return QSize(super().sizeHint().width(), self.base_row_height() * self._hint_rows + theme.pixel(8))

    # --- the sideways bar, shown only when called ----------------------------------------------
    def _make_side_bar(self) -> None:
        from PySide6.QtCore import QPropertyAnimation
        from PySide6.QtWidgets import QGraphicsOpacityEffect, QScrollBar

        from uvr6.ui import popup_motion

        inner = self.horizontalScrollBar()
        bar = QScrollBar(Qt.Horizontal, self)
        bar.setObjectName("modelListSideBar")
        bar.setFocusPolicy(Qt.NoFocus)
        bar.setCursor(Qt.ArrowCursor)
        inner.rangeChanged.connect(bar.setRange)
        inner.rangeChanged.connect(lambda *_: self._place_side_bar())
        inner.valueChanged.connect(bar.setValue)
        bar.valueChanged.connect(inner.setValue)
        inner.valueChanged.connect(lambda *_: self.viewport().update())     # the "..." go and come back
        effect = QGraphicsOpacityEffect(bar)
        effect.setOpacity(0.0)
        bar.setGraphicsEffect(effect)
        fade = QPropertyAnimation(effect, b"opacity", self)
        fade.setDuration(popup_motion.FADE_MS)
        fade.finished.connect(lambda: bar.setVisible(effect.opacity() > 0.01))
        bar.hide()
        bar.installEventFilter(self)
        self.side_bar, self._side_effect, self._side_fade = bar, effect, fade
        self._side_hold = QTimer(self)
        self._side_hold.setSingleShot(True)
        self._side_hold.setInterval(popup_motion.FADE_MS * 2)
        self._side_hold.timeout.connect(self._maybe_hide_side_bar)

    def _place_side_bar(self) -> None:
        bar = self.side_bar
        bar.setPageStep(self.horizontalScrollBar().pageStep())
        bar.setSingleStep(self.horizontalScrollBar().singleStep())
        view = self.viewport().geometry()
        height = max(1, bar.sizeHint().height())
        # in the room under the last whole row first (the margin _fit_whole_rows leaves), so it covers
        # as little of a name as it can; over the list's bottom only where that room is smaller
        bottom = view.bottom() + self._bottom_margin
        bar.setGeometry(view.left(), bottom + 1 - height, view.width(), height)
        bar.raise_()
        if self.horizontalScrollBar().maximum() <= 0:
            self._fade_side_bar(False)

    def side_bar_shown(self) -> bool:
        return self.side_bar.isVisible() and self._side_effect.opacity() > 0.5

    def _fade_side_bar(self, show: bool) -> None:
        if show and self.horizontalScrollBar().maximum() <= 0:
            return                      # every name fits: nothing to scroll to
        target = 1.0 if show else 0.0
        fade = self._side_fade
        if fade.endValue() == target and fade.state() == fade.State.Running:
            return
        fade.stop()
        if show:
            self._place_side_bar()
            self.side_bar.show()
        fade.setStartValue(self._side_effect.opacity())
        fade.setEndValue(target)
        fade.start()

    def _in_edge_zone(self, y: int) -> bool:
        view = self.viewport()
        return y >= view.height() - self.EDGE_ZONE * max(1, self.side_bar.sizeHint().height())

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        super().mouseMoveEvent(event)
        if self._in_edge_zone(int(event.position().y())):
            self._side_hold.stop()
            self._fade_side_bar(True)
        elif self.side_bar.isVisible() and not self.side_bar.isSliderDown():
            self._side_hold.start()

    def leaveEvent(self, event) -> None:  # noqa: N802
        super().leaveEvent(event)
        self._side_hold.start()

    def _maybe_hide_side_bar(self) -> None:
        bar = self.side_bar
        if bar.isSliderDown() or bar.underMouse():
            self._side_hold.start()
            return
        self._fade_side_bar(False)

    def wheelEvent(self, event) -> None:  # noqa: N802
        """Shift and the wheel, or a trackpad's sideways swipe, scroll the names sideways."""
        delta = event.angleDelta()
        sideways = delta.x() if delta.x() else (delta.y() if event.modifiers() & Qt.ShiftModifier else 0)
        if sideways:
            inner = self.horizontalScrollBar()
            inner.setValue(inner.value() - round(sideways / 120 * max(1, inner.singleStep() * 3)))
            event.accept()
            return
        super().wheelEvent(event)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        from PySide6.QtCore import QEvent

        if obj is getattr(self, "side_bar", None):
            if event.type() == QEvent.Enter:
                self._side_hold.stop()
            elif event.type() in (QEvent.Leave, QEvent.MouseButtonRelease):
                self._side_hold.start()
        return super().eventFilter(obj, event)

    def names_whole(self) -> bool:
        """The names show whole once the list is scrolled sideways, with "..." at rest."""
        return self.horizontalScrollBar().value() > 0

    # --- at rest, scrolled fully left ------------------------------------------------------
    def rest_left(self, *_args) -> None:
        """Back to the left edge, now and once the pending layout has set the range (a refresh
        lays the rows out after this call)."""
        self.horizontalScrollBar().setValue(0)
        if not self._left_pending:
            self._left_pending = True
            QTimer.singleShot(0, self._rest_left_now)

    def _rest_left_now(self) -> None:
        self._left_pending = False
        try:
            self.horizontalScrollBar().setValue(0)
        except RuntimeError:        # the list went with its window
            pass

    def _forget_widest(self, *_args) -> None:
        self._widest = None

    def _widest_row(self) -> int:
        """The width of the widest row. Measuring it asks the delegate for every row's size, so it is
        kept until the rows, their words or tags, or the text size change. A tick changes none of
        them, so it measures nothing."""
        if not self.count():
            return 0
        if self._widest is None:
            self._widest = max(0, self.sizeHintForColumn(0))
        return self._widest

    def _on_data_changed(self, _top, _bottom, roles=()) -> None:
        if not roles or any(int(role) != int(Qt.CheckStateRole) for role in roles):
            self._widest = None     # a name, a tag or a star changed: the rows are measured again
        if not roles or FAMILY_ROLE in roles:
            self.scheduleDelayedItemsLayout()   # a row's tag came or changed: its width changed
        if not roles or Qt.CheckStateRole in roles:
            self.rest_left()        # a tick (or a whole row changed): every row shows its network again

    # --- only whole rows ----------------------------------------------------------------------
    def updateGeometries(self) -> None:  # noqa: N802
        kept = self.horizontalScrollBar().value()     # Qt sets no sideways range with its bar off: keep the place
        super().updateGeometries()
        self._fit_whole_rows()
        # the built in sideways bar is off (the overlay stands in), and Qt then sets no range for it:
        # the range is the widest row past the view, set here on every layout pass
        bar = self.horizontalScrollBar()
        widest = self._widest_row()
        view = self.viewport().width()
        bar.setRange(0, max(0, widest - view))
        bar.setPageStep(max(1, view))
        bar.setSingleStep(max(1, theme.pixel(12)))
        if kept and not self._left_pending:
            bar.setValue(kept)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._fit_whole_rows()
        if hasattr(self, "side_bar"):
            self._place_side_bar()

    def _fit_whole_rows(self) -> None:
        """The viewport's height a whole number of rows: what is left over becomes a margin under
        the last row, so the bottom row is never cut by the list's edge or the scrollbar."""
        if self.count() == 0:
            margin = 0
        else:
            row = self.sizeHintForRow(0)
            room = self.viewport().height() + self._bottom_margin
            margin = room % row if row > 0 and room >= row else 0
        if margin != self._bottom_margin:
            self._bottom_margin = margin
            self.setViewportMargins(0, 0, 0, margin)
            if hasattr(self, "side_bar"):
                self._place_side_bar()


class WeightSlider(QSlider):
    """A model's weight in the ensemble, 1 to 10: how many times it counts in an average. A double
    click goes back to 1, as the player's sliders go back to their rest. A click on the line goes
    to the clicked weight, and a drag goes on from there. The arrow keys move one step, Home and
    End go to the ends, Tab goes to the next model's slider. The wheel is left to the list of
    sliders, so scrolling a long list never changes a weight."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(Qt.Horizontal, parent)
        self.setRange(EA.MIN_WEIGHT, EA.MAX_WEIGHT)
        self.setSingleStep(1)
        self.setPageStep(1)
        self.setFocusPolicy(Qt.StrongFocus)
        self.step_focus = None          # the panel's: (this slider, +1 or -1) moves to the next slider
        self.handle_width = 14          # the handle as the panel draws it, for the place of a click
        self._held = False

    def value_at(self, x: float) -> int:
        """The weight under a point of the line: the handle's middle goes to the pointer."""
        from PySide6.QtWidgets import QStyle

        span = max(1, self.width() - self.handle_width)
        return QStyle.sliderValueFromPosition(self.minimum(), self.maximum(), round(x - self.handle_width / 2), span)

    # the left button is the slider's own: a click goes to the clicked weight (Qt's own click on the
    # line moves one step), and holding it the handle follows the pointer
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.LeftButton:
            super().mousePressEvent(event)
            return
        self.setFocus(Qt.MouseFocusReason)
        self._held = True
        self.setSliderDown(True)
        self.setValue(self.value_at(event.position().x()))
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if not self._held:
            super().mouseMoveEvent(event)
            return
        self.setValue(self.value_at(event.position().x()))
        event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if not self._held or event.button() != Qt.LeftButton:
            super().mouseReleaseEvent(event)
            return
        self._held = False
        self.setSliderDown(False)
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        self._held = False
        self.setSliderDown(False)
        self.setValue(EA.MIN_WEIGHT)
        event.accept()

    def wheelEvent(self, event) -> None:  # noqa: N802
        event.ignore()

    def event(self, event) -> bool:
        # a menu takes Tab for itself (its next entry): between the sliders it is theirs
        if event.type() == QEvent.KeyPress and event.key() in (Qt.Key_Tab, Qt.Key_Backtab) and self.step_focus is not None:
            back = event.key() == Qt.Key_Backtab or bool(event.modifiers() & Qt.ShiftModifier)
            self.step_focus(self, -1 if back else 1)
            return True
        return super().event(event)


class WeightsPanel(QWidget):
    """The Model Weights panel of the model list's right click menu: one row per ticked model, in the
    list's order, with its name as the list shows it, a small slider from 1 to 10 and the value
    ("x3"). Moving a slider sets that model's weight at once. A click on the panel never closes the
    menu. More rows than fit are scrolled, so the menu never passes the screen: at most eight rows
    show at once, fewer on a short screen, and on a narrow screen the names give way first (they end
    in "..."), then the sliders down to a length that still works. The value is never cut. Beside the
    right edge of the screen the panel opens to the left of the menu."""

    VISIBLE_ROWS = 8
    FEWEST_ROWS = 2
    WIDTH_SHARE = 0.45       # of the screen's width: the panel stands beside the menu it opens from

    @staticmethod
    def rows_that_fit(row_height: int, spacing: int, other_height: int, available_height: int,
                      most: int = 8, fewest: int = 2) -> int:
        """How many rows show before the list scrolls: ``most``, or fewer when the screen is short.
        ``other_height`` is everything of the open menu that is not a row (its edges, Reset Weights)."""
        room = int(available_height) - int(other_height)
        fit = (room + spacing) // max(1, row_height + spacing)
        return max(fewest, min(most, fit))

    @staticmethod
    def widths_that_fit(name_width: int, slider_width: int, fixed_width: int, available_width: int,
                        least_name: int, least_slider: int) -> tuple[int, int]:
        """The widths of the name and the slider inside ``available_width``. The name gives way first,
        down to ``least_name``, then the slider, down to ``least_slider``. ``fixed_width`` is the rest
        of a row (the value, the gaps, the edges, the scroll bar)."""
        room = int(available_width) - fixed_width
        if name_width + slider_width <= room:
            return name_width, slider_width
        name = max(least_name, min(name_width, room - slider_width))
        slider = max(least_slider, min(slider_width, room - name))
        return name, slider

    @staticmethod
    def place_inside(rect: QRect, beside: QRect | None, available: QRect, overlap: int = 0) -> QPoint:
        """Where an open menu goes so that all of it is on the screen. A menu that opened from another
        one (``beside``) and has no room on its right stands to the left of it, edge to edge
        (``overlap`` is how far the two may cover each other, as they do on the right). Past the
        bottom it moves up."""
        width, height = rect.width(), rect.height()
        right_end = available.x() + available.width()
        x, y = rect.x(), rect.y()
        if beside is not None and (x < beside.x() or x + width > right_end):
            x = beside.x() - width + overlap
            if x < available.x():            # no room on the left either
                x = beside.x() + beside.width() - overlap
        x = max(available.x(), min(x, right_end - width))
        y = max(available.y(), min(y, available.y() + available.height() - height))
        return QPoint(x, y)

    def __init__(self, set_weight, rows: list[tuple[str, str, int]], parent: QWidget | None = None,
                 available: QSize | None = None):
        super().__init__(parent)
        self.available = available       # the room of the screen (None: the screen the panel opens on)
        self.shown_rows = 0
        self._after_show = QTimer(self)      # a child of the panel: it never fires once the panel is gone
        self._after_show.setSingleShot(True)
        self._after_show.setInterval(0)
        self._after_show.timeout.connect(self._focus_first)
        self._set_weight = set_weight
        self.sliders: dict[str, WeightSlider] = {}
        self.value_labels: dict[str, QLabel] = {}
        self.name_labels: dict[str, QLabel] = {}
        self.reset_button = None
        self.empty_label = None
        self.scroll = None
        px = theme.pixel
        outer = QVBoxLayout(self)
        outer.setContentsMargins(px(12), px(8), px(12), px(8))
        outer.setSpacing(px(6))
        if not rows:
            self.empty_label = QLabel(tr("Select the models first."), self)
            outer.addWidget(self.empty_label)
            return
        metrics = self.fontMetrics()
        name_width = metrics.averageCharWidth() * 26
        slider_width = metrics.height() * 7
        value_width = metrics.horizontalAdvance(f"x{EA.MAX_WEIGHT}") + px(4)
        room = self._room()
        # The theme's slider in the theme's colours, drawn in whole even numbers: a handle whose
        # corner radius passes half its size is drawn square, so the handle is
        # an even size and its radius exactly half. The slider has no ground of its own (the menu's
        # shows through). Every handle is the same size: the one with the keyboard wears a bright ring
        # inside that size.
        t = theme.current()
        handle = px(14) + px(14) % 2
        groove = px(4) + px(4) % 2
        slider_height = max(handle + px(8), metrics.height())
        # the whole row inside the screen's share: the name gives way first, the value never
        bar_width = self.style().pixelMetric(QStyle.PM_ScrollBarExtent) + px(4)
        fixed_width = value_width + 2 * px(10) + 2 * px(12) + bar_width + self.MENU_EDGES
        name_width, slider_width = self.widths_that_fit(
            name_width, slider_width, fixed_width, int(room.width() * self.WIDTH_SHARE),
            metrics.averageCharWidth() * 8, metrics.height() * 4)
        slider_sheet = (
            "QSlider { background: transparent; border: none; }"
            f"QSlider::groove:horizontal {{ height: {groove}px; background: {t.border}; border-radius: {groove // 2}px; }}"
            f"QSlider::sub-page:horizontal {{ background: {t.accent_dim}; border-radius: {groove // 2}px; }}"
            f"QSlider::handle:horizontal {{ background: {t.accent}; width: {handle}px; height: {handle}px; "
            f"margin: -{(handle - groove) // 2}px 0; border-radius: {handle // 2}px; }}"
            f"QSlider::handle:horizontal:hover {{ background: {t.accent_bright}; }}"
            f"QSlider::handle:horizontal:focus {{ background: {t.accent}; border: 2px solid {t.accent_bright}; "
            f"width: {handle - 4}px; height: {handle - 4}px; border-radius: {handle // 2}px; }}"
            f"QSlider::handle:horizontal:disabled {{ background: {t.border}; }}"
            f"QSlider::sub-page:horizontal:disabled {{ background: {t.border_soft}; }}")
        content = QWidget(self)
        grid = QGridLayout(content)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(px(10))
        grid.setVerticalSpacing(px(6))
        for row, (tag, shown, weight) in enumerate(rows):
            name = QLabel(metrics.elidedText(shown, Qt.ElideRight, name_width), content)
            name.setFixedWidth(name_width)
            name.setToolTip(shown)
            slider = WeightSlider(content)
            slider.setFixedSize(slider_width, slider_height)
            slider.handle_width = handle
            slider.setStyleSheet(slider_sheet)
            slider.setValue(EA.clean_weight(weight))
            slider.setAccessibleName(tr("Model Weights") + ": " + shown)
            slider.step_focus = self._step_focus
            value = QLabel(f"x{slider.value()}", content)
            value.setFixedWidth(value_width)
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            slider.valueChanged.connect(lambda number, t=tag: self._on_value(t, number))
            grid.addWidget(name, row, 0)
            grid.addWidget(slider, row, 1)
            grid.addWidget(value, row, 2)
            self.sliders[tag], self.value_labels[tag], self.name_labels[tag] = slider, value, name
        self.reset_button = QPushButton(tr("Reset Weights"), self)
        row_height = max(slider_height, name.sizeHint().height())
        other_height = 2 * px(8) + px(6) + self.reset_button.sizeHint().height() + self.MENU_EDGES
        self.shown_rows = min(len(rows), self.rows_that_fit(
            row_height, grid.verticalSpacing(), other_height, room.height(), self.VISIBLE_ROWS, self.FEWEST_ROWS))
        if len(rows) > self.shown_rows:
            self.scroll = QScrollArea(self)
            self.scroll.setFrameShape(QScrollArea.NoFrame)
            self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)      # its width is part of the panel's, no name is squeezed
            self.scroll.setWidgetResizable(True)
            self.scroll.setWidget(content)
            self.scroll.viewport().setAutoFillBackground(False)
            content.setAutoFillBackground(False)
            # the menu's own ground shows through: no panel of another shade inside it
            self.scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
            content.setObjectName("weightRows")
            content.setStyleSheet("QWidget#weightRows { background: transparent; }")
            self.scroll.setFixedHeight(self.shown_rows * row_height + (self.shown_rows - 1) * grid.verticalSpacing())
            outer.addWidget(self.scroll)
        else:
            self.scroll = None
            outer.addWidget(content)
        self.reset_button.setFocusPolicy(Qt.TabFocus)
        self.reset_button.installEventFilter(self)
        self.reset_button.clicked.connect(self.reset)
        outer.addWidget(self.reset_button, 0, Qt.AlignRight)

    MENU_EDGES = 24      # the open menu's own frame and padding around the panel, with room to spare

    def _screen_rect(self) -> QRect | None:
        """The usable part of the screen the panel is on (its menu's, else the widget it belongs to)."""
        from PySide6.QtGui import QGuiApplication

        screen = None
        top = self.window()
        if top is not None and top.isVisible():
            screen = QGuiApplication.screenAt(top.frameGeometry().topLeft()) or top.screen()
        if screen is None:
            owner = self.parentWidget()
            while owner is not None and owner.parentWidget() is not None and owner.isWindow():
                owner = owner.parentWidget()        # the menus up to the list they belong to
            screen = owner.screen() if owner is not None else QGuiApplication.primaryScreen()
        return screen.availableGeometry() if screen is not None else None

    def _room(self) -> QSize:
        if self.available is not None:
            return QSize(self.available)
        rect = self._screen_rect()
        return rect.size() if rect is not None else QSize(1920, 1040)

    def tags(self) -> list[str]:
        """The models the panel lists, in its order."""
        return list(self.sliders)

    def reset(self) -> None:
        """Every model counts once again."""
        for slider in self.sliders.values():
            if slider.isEnabled():
                slider.setValue(EA.MIN_WEIGHT)

    def _on_value(self, tag: str, number: int) -> None:
        if self._set_weight(tag, number) is False:
            # refused (a process started while the panel was open): the slider goes back, and the
            # panel takes no more changes
            self.refused(tag)
            return
        self.value_labels[tag].setText(f"x{number}")

    def refused(self, tag: str) -> None:
        slider = self.sliders[tag]
        shown = self.value_labels[tag].text()[1:]
        slider.blockSignals(True)
        slider.setValue(int(shown) if shown.isdigit() else EA.MIN_WEIGHT)
        slider.blockSignals(False)
        for other in self.sliders.values():
            other.setEnabled(False)
        if self.reset_button is not None:
            self.reset_button.setEnabled(False)

    def _step_focus(self, widget, step: int) -> None:
        order = list(self.sliders.values())
        if self.reset_button is not None and self.reset_button.isEnabled():
            order.append(self.reset_button)
        if widget not in order:
            return
        target = order[(order.index(widget) + step) % len(order)]
        target.setFocus(Qt.TabFocusReason if step > 0 else Qt.BacktabFocusReason)
        if self.scroll is not None and target is not self.reset_button:
            self.scroll.ensureWidgetVisible(target)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        # a menu takes Tab and Enter for itself: on Reset Weights they are the button's
        if obj is getattr(self, "reset_button", None) and event.type() == QEvent.KeyPress:
            key = event.key()
            if key in (Qt.Key_Tab, Qt.Key_Backtab):
                back = key == Qt.Key_Backtab or bool(event.modifiers() & Qt.ShiftModifier)
                self._step_focus(obj, -1 if back else 1)
                return True
            if key in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
                if not event.isAutoRepeat():
                    self.reset_button.click()
                return True
        return super().eventFilter(obj, event)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self.sliders:
            # the arrow keys change the first model's weight as soon as the panel is open
            self._after_show.start()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._after_show.stop()
        super().hideEvent(event)

    def _focus_first(self) -> None:
        try:
            if self.isVisible() and self.sliders and not any(s.hasFocus() for s in self.sliders.values()):
                next(iter(self.sliders.values())).setFocus(Qt.PopupFocusReason)
        except RuntimeError:        # the menu went with its click
            pass

    # a click beside a slider (a name, a gap) is the panel's: the menu stays open
    def mousePressEvent(self, event) -> None:  # noqa: N802
        event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        event.accept()


class ScreenMenu(QMenu):
    """A menu that is wholly on its screen from its first frame. Qt places a menu by its own measure
    of it, and the popup code then gives it the width its rows need: at the right edge of the screen
    the widened menu would pass the edge, and a panel opened to the left would cover the
    words of the menu it came from. Here the menu takes that width and its place before it shows."""

    def setVisible(self, visible: bool) -> None:  # noqa: N802
        if visible and not self.isVisible():
            try:
                self.fit_screen()
            except Exception:  # noqa: BLE001
                log.exception("a menu could not be placed on its screen")
        super().setVisible(visible)

    def fit_screen(self) -> bool:
        """True when the menu was resized or moved."""
        from PySide6.QtGui import QGuiApplication

        from uvr6.ui import popup_motion

        self.ensurePolished()
        size = QSize(max(self.width(), popup_motion.wanted_width(self)), max(self.height(), self.sizeHint().height()))
        parent = self.parentWidget()
        beside = parent.frameGeometry() if isinstance(parent, QMenu) and parent.isVisible() else None
        anchor = beside.center() if beside is not None else self.pos()
        screen = QGuiApplication.screenAt(anchor) or (parent.screen() if parent is not None else self.screen())
        if screen is None:
            return False
        overlap = max(0, -self.style().pixelMetric(QStyle.PM_SubMenuOverlap, None, self))
        rect = QRect(self.pos(), size)
        spot = WeightsPanel.place_inside(rect, beside, screen.availableGeometry(), overlap)
        if spot == self.pos() and size == self.size():
            return False
        self.setGeometry(QRect(spot, size))
        return True


class EnsemblePanel(ModePanel):
    # the model list takes a column of its own: three equal columns give it the room
    WEIGHTS = None
    eligible_models_needed = Signal(str)  # stem pair, resolved off the GUI thread by the window
    ensemble_action = Signal(str)         # Save Ensemble, Clear Selection(s)

    def __init__(self, ctx: UIContext, parent=None):
        super().__init__(ctx, c.ENSEMBLE_MODE, parent)
        self.selection = EnsembleSelection()
        self._eligible: list[str] = []
        self._pending_selection: list[str] = []
        self._pending_pair = ""             # the stem pair the pending saved models belong to
        self._loading_saved = False         # a saved ensemble is being loaded (its pair change keeps its name)
        self._list_pair = ""                # the stem pair whose models the list shows now

        self._families: dict[tuple[str, str], str] = {}

        self.main_stem = OptionCombo(c.ENSEMBLE_MAIN_STEM)
        # a language switch retranslates the pair's name, it picks no other pair: answered as one, it
        # would forget the loaded saved ensemble
        self.main_stem.currentTextChanged.connect(
            lambda _t: None if getattr(self.main_stem, "retranslating", False) else self._on_main_stem(self.main_stem.currentText()))
        self.stem_box = self.labeled(S.CHOOSE_MAIN_PAIR_MAIN_LABEL, self.main_stem, topic="ensemble_main_stem")

        self.algorithm = OptionCombo()
        fill_algorithm_combo(self.algorithm, EA.PAIRS, EA.PAIRS[0])
        self.algorithm.show_rows_whole()    # at Huge text a pair's words pass the box: the list opens wider
        self.algorithm.currentIndexChanged.connect(self._on_algorithm)
        self.algorithm_box = self.labeled(S.CHOOSE_ENSEMBLE_ALGORITHM_MAIN_LABEL, self.algorithm, topic="ensemble_algorithm")

        # the spectrogram settings of the spectrum algorithms live in the Advanced Controls drawer
        binder = self.ctx.binder
        self.fft_size = OptionCombo([str(n) for n in EA.FFT_SIZES])
        binder.bind_combo(self.fft_size, "ensemble_fft_size", coerce=int, display=lambda v: str(int(float(v or EA.DEFAULT_FFT_SIZE))))
        self.fft_box = self.labeled("FFT Size", self.fft_size, topic="ensemble_fft_size")
        self.hop_size = OptionCombo([EA.hop_label(d) for d in EA.HOP_DIVISORS])
        binder.bind_combo(self.hop_size, "ensemble_hop_divisor", coerce=EA.hop_divisor_of,
                          display=lambda v: EA.hop_label(EA.hop_divisor_of(v)))
        self.hop_box = self.labeled("Hop Size", self.hop_size, topic="ensemble_hop_divisor")
        # Length Handling: the one boolean as a choice that reads as what it does
        self.length_handling = OptionCombo(list(LENGTH_HANDLING))
        binder.bind_combo(self.length_handling, "ensemble_trim_shortest", coerce=length_handling_value,
                          display=length_handling_label)
        self.length_box = self.labeled("Length Handling", self.length_handling, topic="ensemble_trim_shortest")
        self.advanced_control()
        self.set_drawer_reset("ensemble")
        self.set_drawer_link("More Ensemble Settings...", PAGE_ENSEMBLE)

        self.saved = OptionCombo()
        self.saved.set_menu_like()          # its rows are commands: the arrow keys open the list
        self.saved.activated.connect(self._on_saved)
        self.options_box = self.labeled(S.ENSEMBLE_OPTIONS_MAIN_LABEL, self.saved, topic="ensemble_options")
        # the Saved Ensembles picker (UVR5's Ensemble Options) plays the model picker's part in the grid
        self.model_box = self.options_box

        # Output Stems: both stems of the pair, or either one, as one choice (the two "Only" flags)
        self.stem_output_control(S.OUTPUT_STEMS_MAIN_LABEL)
        self.stem_output.choice_changed = self._update_summary
        self.ctx.binder.changed.connect(self._on_flag_changed)

        self.quick_options()

        # The model list is a labeled cell like the pickers: same label band, same top edge.
        self.list_label = section_label(S.AVAILABLE_MODELS_MAIN_LABEL, self)
        self.model_list = ModelListWidget(self)
        i18n.bind(self, self._on_selection)
        self.model_list.itemChanged.connect(self._on_item_changed)
        self.ctx.hints.topic(self.model_list, "available_models")
        self.ctx.hints.topic(self.list_label, "available_models")
        # favorites show their star here too: a click on a row's star stars the model (the row
        # is not ticked), a right click offers the same
        self.model_list.delegate.on_star = self._on_star
        self.model_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.model_list.customContextMenuRequested.connect(self._row_menu)
        store = getattr(self.ctx, "favorites", None)
        if store is not None:
            store.changed.append(self._refresh_favorites)
        self.list_box = LabeledControl(self.list_label, self.model_list)
        self.list_box.setVisible(False)

        self.summary = still_label("", lines=1, parent=self)    # one line: the condition, or nothing
        set_role(self.summary, "condition")
        self.summary.setVisible(False)

        self.place(self.stem_box, 0, 0)
        self.place(self.algorithm_box, 0, 1)
        self.place(self.list_box, 0, 2, rowspan=3, stretch=True)
        self.place(self.options_box, 1, 0)
        self.place(self.stems_box, 1, 1)
        self.place(self.summary, 2, 0, colspan=2, band=BAND_BOTH)
        self.outer.setStretch(0, 1)   # the grid, and with it the model list, takes extra height
        self.set_drawer([self.fft_box, self.hop_box, self.length_box])

        self.refresh_saved_ensembles()
        self.ctx.signals.presets_changed.connect(self.refresh_saved_ensembles)
        self.stem_output.set_pair(None, keep_flags=True)   # building the panel changes no saved choice
        self.model_list.setEnabled(False)
        self.ctx.binder.changed.connect(self._on_ensemble_setting)
        self._update_summary()
        self._refresh_spectrum_controls()

    def _on_ensemble_setting(self, key: str, _value) -> None:
        if key == "is_wav_ensemble":
            self._refresh_spectrum_controls()
        elif key == WEIGHTS_KEY:
            self._refresh_weight_marks()       # a reset of the Ensemble settings: every model counts once again

    # --- weights: how many times a model counts in an average -------------------------------
    def weights(self) -> dict[str, int]:
        """The stored weights (model -> 2 to 10). A model that is not there counts once."""
        return EA.clean_weights(self.ctx.settings.get(WEIGHTS_KEY, {}))

    def weight_of(self, tag: str) -> int:
        return self.weights().get(tag, EA.MIN_WEIGHT)

    def weights_count(self) -> bool:
        """Whether a weight changes anything with the chosen algorithm (the averages only)."""
        return EA.uses_weights(self.current_algorithm())

    def weights_locked(self) -> bool:
        """While a process runs (a remix being made counts) the weights are set: the run took them
        at Start Processing, so nothing here changes them until it ends."""
        busy = getattr(self.ctx, "is_processing", None)
        try:
            return bool(busy()) if callable(busy) else False
        except Exception:  # noqa: BLE001
            return False

    def set_weight(self, tag: str, weight) -> bool:
        """A model's weight, as the user chose it with its slider. False when it was refused (a
        process is running), so a panel left open over Start Processing changes nothing."""
        if self.weights_locked():
            return False
        table = self.weights()
        table.pop(tag, None)
        if EA.clean_weight(weight) > EA.MIN_WEIGHT:
            table[tag] = EA.clean_weight(weight)
        if table == self.weights():
            return True
        self._forget_saved_name()           # no longer the saved ensemble, as after a tick
        self._store_weights(table)
        return True

    def _store_weights(self, table: dict) -> None:
        self.ctx.binder.set_value(WEIGHTS_KEY, dict(table))
        self._refresh_weight_marks()

    def _refresh_weight_marks(self) -> None:
        """Each row says its weight before its name while the weight counts ("x2  name"), and in its
        tooltip and its spoken name. Before the name, so a long name cut with "..." still shows it."""
        if not hasattr(self, "model_list"):
            return
        from uvr6.models.families import shown_name

        table = self.weights() if self.weights_count() else {}
        self.model_list.blockSignals(True)      # a mark is no tick: the saved ensemble keeps its name
        try:
            for i in range(self.model_list.count()):
                item = self.model_list.item(i)
                tag = item.data(TAG_ROLE) or ""
                arch, name = self.ctx.registry.split_ensemble_tag(tag)
                family = self._families.get((arch, name), "")
                weight = table.get(tag, EA.MIN_WEIGHT)
                # the mark stands where a Demucs version tag would be dropped, so the name is shown as the list shows it
                text = f"x{weight}  {shown_name(name) if family else name}" if weight > EA.MIN_WEIGHT else name
                if item.text() != text:
                    item.setText(text)
                item.setToolTip(self._tooltip(arch, name, family, weight))
                item.setData(Qt.AccessibleTextRole, self._spoken(arch, name, family, weight))
        finally:
            self.model_list.blockSignals(False)

    def _refresh_spectrum_controls(self) -> None:
        """The FFT controls are live only when a spectrum algorithm will run."""
        live = EA.uses_spectrum(self.current_algorithm(), bool(self.ctx.settings.is_wav_ensemble))
        for widget in (self.fft_size, self.hop_size):
            widget.setEnabled(live)
        for box in (self.fft_box, self.hop_box):
            box.label.setEnabled(live)

    def current_algorithm(self) -> str:
        """The stored name of the chosen algorithm (pair)."""
        data = self.algorithm.currentData()
        return str(data) if data else EA.pair_key(self.algorithm.currentText())

    # --- saved ensembles ----------------------------------------------------------------
    def refresh_saved_ensembles(self) -> None:
        self.saved.blockSignals(True)
        self.saved.clear()
        self.saved.addItem(c.CHOOSE_ENSEMBLE_OPTION)
        self.saved.addItems(self.ctx.presets.list_ensembles())
        self.saved.insertSeparator(self.saved.count())
        self.saved.addItem(c.SAVE_ENSEMBLE)
        self.saved.addItem(c.CLEAR_ENSEMBLE)
        # the loaded ensemble stays shown while it still exists (any preset change refreshes this
        # list, and its name still names the outputs)
        name = getattr(getattr(self, "selection", None), "name", c.CHOOSE_ENSEMBLE_OPTION)
        index = self.saved.findText(name) if name != c.CHOOSE_ENSEMBLE_OPTION else -1
        self.saved.setCurrentIndex(index if index > 0 else 0)
        if index <= 0 and hasattr(self, "selection"):
            self.selection.name = c.CHOOSE_ENSEMBLE_OPTION
        self.saved.blockSignals(False)

    def _on_saved(self, index: int) -> None:
        text = self.saved.itemText(index)
        if text in (c.SAVE_ENSEMBLE, c.CLEAR_ENSEMBLE):
            self.saved.setCurrentIndex(0)
            if text == c.CLEAR_ENSEMBLE:
                self.clear_selection()
            self.ensemble_action.emit(text)
            return
        if text == c.CHOOSE_ENSEMBLE_OPTION or not text:
            self.selection.name = c.CHOOSE_ENSEMBLE_OPTION
            self._update_summary()
            return
        saved = self.ctx.presets.load_ensemble(text)
        if saved and not self._can_load(saved):
            # a file edited by hand: it reads as no ensemble, like a file that cannot be read, so its
            # name never loads over the user's own ticks and names the outputs
            log.warning("saved ensemble %s names a stem pair or an algorithm UVR does not have (%s, %s)", text,
                        saved.ensemble_main_stem, saved.ensemble_type)
            saved = None
        if saved:
            pair_before = self.main_stem.currentText()
            self._pending_selection = list(saved.selected_models)
            self._pending_pair = saved.ensemble_main_stem
            # its models count as it was saved: once each for an ensemble saved without weights
            table = {tag: n for tag, n in self.weights().items() if tag not in saved.selected_models}
            table.update({tag: n for tag, n in EA.clean_weights(getattr(saved, "model_weights", {})).items()
                          if tag in saved.selected_models})
            self._store_weights(table)
            self._loading_saved = True
            try:
                self.main_stem.setCurrentText(saved.ensemble_main_stem)
                self.set_algorithm(saved.ensemble_type)
            finally:
                self._loading_saved = False
            self.selection.name = text
            if self.main_stem.currentText() == pair_before:
                # the list shown is the saved pair's: tick now. Another pair's list is on its way
                # (set_eligible_models ticks it when it arrives), and ticking the old one here
                # would empty the pending selection against the wrong models
                self._apply_pending_selection()
        else:
            # gone or unreadable since the list was filled: the list is read again, nothing is loaded
            self.selection.name = c.CHOOSE_ENSEMBLE_OPTION
            self.refresh_saved_ensembles()
        self._update_summary()

    @staticmethod
    def _can_load(saved) -> bool:
        """Whether a saved ensemble names a stem pair of the list and algorithms UVR has."""
        if saved.ensemble_main_stem == c.CHOOSE_STEM_PAIR or saved.ensemble_main_stem not in c.ENSEMBLE_MAIN_STEM:
            return False
        return all(part in EA.ALGORITHMS for part in str(saved.ensemble_type).split("/"))

    def set_algorithm(self, key: str) -> None:
        """Choose an algorithm (pair) by its stored name; an unlisted pair of a saved ensemble is added."""
        index = self.algorithm.findData(key)
        if index < 0 and key:
            self.algorithm.addItem(EA.pair_label(key), key)
            index = self.algorithm.count() - 1
        if index >= 0:
            self.algorithm.setCurrentIndex(index)

    # --- stem pair and algorithm -----------------------------------------------------------
    def _on_main_stem(self, text: str) -> None:
        self.selection.main_stem = text
        is_4 = text in (c.FOUR_STEM_ENSEMBLE, c.MULTI_STEM_ENSEMBLE)
        options = EA.ALGORITHMS if is_4 else EA.PAIRS
        current = self.current_algorithm()
        fill_algorithm_combo(self.algorithm, options, current if current in options else options[0])
        self.selection.algorithm = self.current_algorithm()
        self._refresh_spectrum_controls()
        if text == c.CHOOSE_STEM_PAIR:
            from uvr6.ui import page_fade

            def empty():
                self.model_list.clear()
                self.model_list.setEnabled(False)

            page_fade.crossfade_parts((self.model_list.viewport(),), empty)     # the models fade out too
            self._list_pair = ""
            self.stem_output.set_pair(None)
            # the emptied list has no ticked models and is no saved ensemble: the label's count
            # and the name in Saved Ensembles are cleared
            self._forget_saved_name()
            self._on_selection()
            return
        self.stem_output.set_pair(None if is_4 else text.partition("/")[0], None if is_4 else text.partition("/")[2])
        self.model_list.setEnabled(True)
        self._forget_saved_name()           # the user picked another pair (a load keeps its name)
        self.eligible_models_needed.emit(text)
        self._update_summary()

    def _on_algorithm(self, _index: int) -> None:
        key = self.current_algorithm()
        if key:
            self.selection.algorithm = key
            self._update_summary()
            self._refresh_spectrum_controls()
            self._refresh_weight_marks()        # the weights show only with an algorithm they count in

    # --- model list --------------------------------------------------------------------------
    def set_eligible_models(self, stem_pair: str, tags: list[str]) -> None:
        if stem_pair != self.main_stem.currentText():
            return  # stale answer
        # the pair's models fade in, never pop in: the list's visible part cross-fades in 100 ms. A
        # tick, a key or a scroll on the list during the fade ends it (state_fade's list rules)
        from uvr6.ui import page_fade

        page_fade.crossfade_parts((self.model_list.viewport(),), lambda: self._fill_eligible(stem_pair, tags))

    def _fill_eligible(self, stem_pair: str, tags: list[str]) -> None:
        keep = set(self.selected_tags())
        self._eligible = self._alphabetical(tags)
        self._list_pair = stem_pair
        self.model_list.blockSignals(True)
        self.model_list.clear()
        for tag in self._eligible:
            arch, name = self.ctx.registry.split_ensemble_tag(tag)
            family = self._families.get((arch, name), "")
            item = QListWidgetItem(name)
            item.setData(TAG_ROLE, tag)
            item.setData(FAMILY_ROLE, family)
            item.setData(FAVORITE_ROLE, self._is_favorite(arch, name))
            item.setData(STARRABLE_ROLE, True)
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if tag in keep else Qt.Unchecked)
            item.setToolTip(self._tooltip(arch, name, family))
            item.setData(Qt.AccessibleTextRole, self._spoken(arch, name, family))
            self.model_list.addItem(item)
        self.model_list.blockSignals(False)
        self._refresh_weight_marks()
        self._apply_pending_selection()
        self._on_selection()

    def _alphabetical(self, tags) -> list[str]:
        """The rows in alphabetical order of their network tag, then of the model's name within a
        network. A model
        without a known family sorts by its architecture's name."""
        def key(tag: str):
            arch, name = self.ctx.registry.split_ensemble_tag(tag)
            family = self._families.get((arch, name), "") or arch or ""
            from uvr6.models.families import name_sort_key

            return (family.casefold(), name_sort_key(name), tag)

        return sorted(tags, key=key)

    def _is_favorite(self, arch: str, name: str) -> bool:
        store = getattr(self.ctx, "favorites", None)
        if store is None:
            return False
        model = self.ctx.registry.find(arch, name)
        return store.is_favorite(arch, model.basename if model else name)

    def _refresh_favorites(self) -> None:
        for i in range(self.model_list.count()):
            item = self.model_list.item(i)
            arch, name = self.ctx.registry.split_ensemble_tag(item.data(TAG_ROLE) or "")
            item.setData(FAVORITE_ROLE, self._is_favorite(arch, name))
        self.model_list.viewport().update()

    def _on_star(self, index) -> None:
        """The star of a row was clicked: the model's favorite state flips."""
        store = getattr(self.ctx, "favorites", None)
        if store is None or not index.isValid():
            return
        item = self.model_list.item(index.row())
        if item is None:
            return
        arch, name = self.ctx.registry.split_ensemble_tag(item.data(TAG_ROLE) or "")
        model = self.ctx.registry.find(arch, name)
        store.toggle(arch, model.basename if model else name)

    def _row_menu(self, pos) -> None:
        menu = self.build_row_menu(self.model_list.itemAt(pos))     # anywhere on the list: the weights need no row
        menu.exec(self.model_list.viewport().mapToGlobal(pos))
        menu.deleteLater()          # a menu made per click goes with the click

    def build_row_menu(self, item=None):
        """The list's right click menu: the favorite state of the model under the pointer, and Model
        Weights, a panel with a small slider for every ticked model (how many times it counts, 1 to
        10). The weights are offered only with an algorithm they count in, and never while a process
        is running."""
        from PySide6.QtWidgets import QWidgetAction

        menu = ScreenMenu(self.model_list)
        store = getattr(self.ctx, "favorites", None)
        if item is not None and store is not None:
            arch, name = self.ctx.registry.split_ensemble_tag(item.data(TAG_ROLE) or "")
            model = self.ctx.registry.find(arch, name)
            basename = model.basename if model else name
            text = tr("Remove from Favorites") if store.is_favorite(arch, basename) else tr("Add to Favorites")
            menu.addAction(text, lambda: store.toggle(arch, basename))
        counts = self.weights_count()
        locked = self.weights_locked()
        if not counts:
            title = tr("Model Weights (Average Only)")
        elif locked:
            title = tr("Model Weights (Locked While Processing)")
        else:
            title = tr("Model Weights")
        weight_menu = ScreenMenu(title, menu)
        menu.addMenu(weight_menu)
        weight_menu.setEnabled(counts and not locked)      # not while a process runs: its weights are set
        panel = WeightsPanel(self.set_weight, self._weight_rows(), weight_menu)
        holder = QWidgetAction(weight_menu)
        holder.setDefaultWidget(panel)
        weight_menu.addAction(holder)
        menu.weight_menu = weight_menu
        menu.weights_panel = panel
        return menu

    def _weight_rows(self) -> list[tuple[str, str, int]]:
        """The ticked models in the list's order: (tag, the name as the list shows it, its weight)."""
        from uvr6.models.families import shown_name

        table = self.weights()
        rows = []
        for i in range(self.model_list.count()):
            item = self.model_list.item(i)
            if item.checkState() != Qt.Checked:
                continue
            tag = item.data(TAG_ROLE) or ""
            arch, name = self.ctx.registry.split_ensemble_tag(tag)
            rows.append((tag, shown_name(name) if self._families.get((arch, name), "") else name, table.get(tag, EA.MIN_WEIGHT)))
        return rows

    def _apply_pending_selection(self) -> None:
        if self._pending_selection and self._pending_pair != self.main_stem.currentText():
            # the saved ensemble's models belong to its own pair: another pair's list never gets them
            # (ticked there, they would wipe the user's ticks)
            self._pending_selection = []
        if self._list_pair != self.main_stem.currentText():
            # the list on screen is still the pair before: the saved models wait for their own list
            # (ticked against the old one, those it does not have would be lost)
            return
        if not self._pending_selection or not self.model_list.count():
            return
        wanted = set(self._pending_selection)
        self.model_list.blockSignals(True)
        for i in range(self.model_list.count()):
            item = self.model_list.item(i)
            item.setCheckState(Qt.Checked if item.data(TAG_ROLE) in wanted else Qt.Unchecked)
        self.model_list.blockSignals(False)
        self._pending_selection = []
        self._on_selection()

    def _on_item_changed(self, item: QListWidgetItem) -> None:
        self._forget_saved_name()
        self._on_selection()

    def clear_selection(self) -> None:
        self._forget_saved_name()
        self.model_list.blockSignals(True)
        for i in range(self.model_list.count()):
            self.model_list.item(i).setCheckState(Qt.Unchecked)
        self.model_list.blockSignals(False)
        self._on_selection()

    def selected_tags(self) -> list[str]:
        return [self.model_list.item(i).data(TAG_ROLE) for i in range(self.model_list.count())
                if self.model_list.item(i).checkState() == Qt.Checked]

    def set_families(self, families: dict[tuple[str, str], str], use_cases: dict | None = None) -> None:
        """(arch, model name) -> family name, and the curated use cases, from the window's resolver.
        The family stands beside the name; the use case waits in the row's tooltip."""
        self._families = dict(families)
        self._use_cases = dict(use_cases or {})
        for i in range(self.model_list.count()):
            item = self.model_list.item(i)
            arch, name = self.ctx.registry.split_ensemble_tag(item.data(TAG_ROLE) or "")
            item.setData(FAMILY_ROLE, self._families.get((arch, name), ""))
            item.setToolTip(self._tooltip(arch, name, self._families.get((arch, name), "")))
            item.setData(Qt.AccessibleTextRole, self._spoken(arch, name, self._families.get((arch, name), "")))
        self._refresh_weight_marks()
        self._sort_rows()

    def _sort_rows(self) -> None:
        """Put the rows back in alphabetical order once the families are known (the families can
        arrive after the rows). The items keep their ticks, stars and data."""
        tags = [self.model_list.item(i).data(TAG_ROLE) for i in range(self.model_list.count())]
        order = self._alphabetical(tags)
        if order == tags:
            return
        self._eligible = order
        self.model_list.blockSignals(True)
        items = []
        while self.model_list.count():
            items.append(self.model_list.takeItem(0))
        rank = {}
        for i, tag in enumerate(order):
            rank.setdefault(tag, i)
        for item in sorted(items, key=lambda it: rank.get(it.data(TAG_ROLE), len(order))):
            self.model_list.addItem(item)
        self.model_list.blockSignals(False)
        if hasattr(self.model_list, "rest_left"):
            self.model_list.rest_left()

    def _tooltip(self, arch: str, name: str, family: str, weight: int = 1) -> str:
        """The network and the name ("BS-Roformer: name", the tag's word in full), and the curated use
        case when there is one."""
        from uvr6.models import use_cases as U

        text = self._spoken(arch, name, family, weight)
        line = U.describe(getattr(self, "_use_cases", {}).get((arch, name), ()), tr)
        return f"{text}\n{line}" if line else text

    @staticmethod
    def _spoken(arch: str, name: str, family: str, weight: int = 1) -> str:
        """What a screen reader says of a row: its network (the tag's word) and the model's name.
        The tag on screen is a word, never a colour alone, and this says the same. A weight above 1
        is said after the name."""
        text = f"{family}: {name}" if family else f"{arch}: {name}"
        if weight > 1:
            text = text + ", " + tr("Weight {0}").format(weight)
        return text

    def use_cases_of(self, arch: str, name: str) -> tuple:
        return getattr(self, "_use_cases", {}).get((arch, name), ())

    def _on_selection(self) -> None:
        self.selection.selected_models = self.selected_tags()
        count = len(self.selection.selected_models)
        label = theme.mixed_case(tr(S.AVAILABLE_MODELS_MAIN_LABEL))
        if count:
            label = tr("{0} ({1} selected)").format(label, count)
        if label != getattr(self, "_list_label_shown", None):
            # the count cross-fades as it changes
            from uvr6.ui import page_fade

            self._list_label_shown = label
            page_fade.text_change(self.list_label, lambda: self.list_label.set_source(label, translate=False))   # the theme sets its case
        if hasattr(self, "summary"):
            self._update_summary()

    def current_selection(self) -> EnsembleSelection:
        """A copy of the panel's state for a job: the panel stays live during a run, and a job that
        held the panel's own object would change with it (the pair or the algorithm switched mid
        run)."""
        import dataclasses

        self.selection.algorithm = self.current_algorithm()
        self.selection.main_stem = self.main_stem.currentText()
        self.selection.selected_models = self.selected_tags()
        table = self.weights()
        self.selection.weights = {tag: table[tag] for tag in self.selection.selected_models if tag in table}
        return dataclasses.replace(self.selection, selected_models=list(self.selection.selected_models),
                                   weights=dict(self.selection.weights))

    def _forget_saved_name(self) -> None:
        """The user changed the models or the pair: the selection is no longer the saved ensemble, so
        its name no longer names the outputs (the output folder and the files). UVR5 resets it the
        same way on every change."""
        if self._loading_saved:
            return
        self.selection.name = c.CHOOSE_ENSEMBLE_OPTION
        if getattr(self, "saved", None) is not None and self.saved.currentIndex() != 0:
            self.saved.blockSignals(True)
            self.saved.setCurrentIndex(0)
            self.saved.blockSignals(False)

    def refresh_models(self) -> None:
        if self.main_stem.currentText() != c.CHOOSE_STEM_PAIR:
            self.eligible_models_needed.emit(self.main_stem.currentText())

    # --- the condition line -----------------------------------------------------------------
    def summary_text(self) -> str:
        """The condition the ensemble is under: it needs two or more ticked models. "" when it has
        them (the pair, the algorithm and the stems are the controls above the line)."""
        if self.main_stem.currentText() == c.CHOOSE_STEM_PAIR or len(self.selected_tags()) < 2:
            return tr("Needs two or more models.")
        return ""

    def _update_summary(self) -> None:
        if not hasattr(self, "summary"):
            return
        text = self.summary_text()
        if text == self.summary.text():
            return
        # it comes and goes as models are ticked: a soft fade, never a pop.
        # The line keeps its height
        # (StillLabel), so the fade never moves anything
        from uvr6.ui import page_fade

        page_fade.text_change(self.summary, lambda: self.summary.setText(text))

    def _on_flag_changed(self, key: str, _value) -> None:
        if key in self.stem_output.keys():
            self._update_summary()
