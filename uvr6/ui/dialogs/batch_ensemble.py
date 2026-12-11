"""Batch Manual Ensemble.

Sources on the left (a folder or a set of files each, usually one model's
outputs for many songs), the songs they matched up to on the right, and the
ensemble plan under them: one or more stages, each merging some sources
(and earlier stages) with one algorithm. The dialog only builds the plan;
the main window runs it with its console, progress bar and Stop button.
"""
from __future__ import annotations

import os

from PySide6.QtCore import QEvent, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QFrame, QHBoxLayout, QHeaderView, QLabel,
    QListWidget, QListWidgetItem, QMenu, QPushButton, QScrollArea, QSizePolicy, QTableWidget, QTableWidgetItem, QVBoxLayout,
    QWidget,
)

from uvr6.audio import ensemble_algorithms as EA
from uvr6.tools import batch_ensemble as BE
from uvr6.ui import i18n, theme
from uvr6.ui.i18n import tr
from uvr6.ui.widgets.common import IconButton, OptionCombo, audio_file_filter, hint_label, section_label, title_label

MISSING_TEXT = "missing"


class CheckGrid(QWidget):
    """A stage's check boxes in rows of equal columns, each box as wide as the longest name, so a
    name is never cut. As many columns as the width holds, then
    the next row. One row is as tall as the stage's own line, so a stage with few sources keeps a
    single line."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.boxes: list[QCheckBox] = []
        self.cell_width = 0           # every stage's columns alike: the dialog sets the widest name here
        self.first_row_height = 0     # the height of the stage's line (its algorithm box)
        policy = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    # --- sizes
    def natural_cell(self) -> int:
        """The width of the widest box, its whole name with it."""
        return max((box.sizeHint().width() for box in self.boxes), default=0)

    def cell(self) -> int:
        return max(self.cell_width, self.natural_cell(), 1)

    def row_height(self) -> int:
        return max((box.sizeHint().height() for box in self.boxes), default=0)

    @staticmethod
    def gaps() -> tuple[int, int]:
        t = theme.current()
        return t.quick_gap, t.label_gap + 3

    def columns(self, width: int) -> int:
        gap = self.gaps()[0]
        return max(1, min(len(self.boxes) or 1, (max(0, width) + gap) // (self.cell() + gap)))

    def rows(self, width: int) -> int:
        return -(-len(self.boxes) // self.columns(width)) if self.boxes else 1

    def _top(self) -> int:
        """Where the first row starts, so its boxes stand on the middle of the stage's line."""
        return max(0, (self.first_row_height - self.row_height()) // 2)

    def hasHeightForWidth(self) -> bool:  # noqa: N802 (Qt name)
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 (Qt name)
        rows, row = self.rows(width), self.row_height()
        if rows <= 1:
            return max(self.first_row_height, row, 1)
        return 2 * self._top() + rows * row + (rows - 1) * self.gaps()[1]

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt name)
        return QSize(self.cell(), self.heightForWidth(self.width() if self.width() > 0 else 10 ** 6))

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt name)
        return QSize(self.cell(), max(self.first_row_height, self.row_height(), 1))

    # --- the boxes
    def set_boxes(self, boxes: list[QCheckBox]) -> None:
        self.boxes = list(boxes)
        for box in self.boxes:
            box.setParent(self)
            box.show()
        self.place()

    def place(self) -> None:
        cell, row = self.cell(), self.row_height()
        gap, line_gap = self.gaps()
        columns, top = self.columns(self.width()), self._top()
        for i, box in enumerate(self.boxes):
            r, col = divmod(i, columns)
            height = box.sizeHint().height()
            box.setGeometry(col * (cell + gap), top + r * (row + line_gap) + (row - height) // 2, cell, height)
        self.updateGeometry()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt name)
        super().resizeEvent(event)
        self.place()


class PlanScroll(QScrollArea):
    """The ensemble plan (its stages, Add Stage and the plan in words) as tall as it is, up to a share
    of the window. Past that it scrolls, so many sources and many stages never push the window off the
    screen or squeeze the lists away."""

    SHARE = 0.45        # of the window's height, the most the plan takes before it scrolls

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        # the lines of the plan (each row of boxes, a stage's first line, Add Stage, each line of the
        # plan in words) as (top, bottom) in the plan's own coordinates: the dialog tells them
        self.lines = lambda: []
        # a line the scroll edge cuts through is covered, in the window's own background, until it is
        # scrolled into view whole: nothing ever stands half under the edge
        self.covers = (_EdgeCover(self.viewport()), _EdgeCover(self.viewport()))
        self.verticalScrollBar().valueChanged.connect(lambda _v: self.cover_edges())
        self._cover_timer = QTimer(self)
        self._cover_timer.setSingleShot(True)
        self._cover_timer.setInterval(0)
        self._cover_timer.timeout.connect(self.cover_edges)

    def breaks(self) -> list[int]:
        """The heights from the plan's top at which no line is cut."""
        spans = sorted(self.lines())
        out, reach = [], 0
        for top, bottom in spans:
            if top >= reach and reach > 0:
                out.append(reach)
            reach = max(reach, bottom)
        if reach:
            out.append(reach)
        return out

    def cover_edges(self) -> None:
        """Covers the part of a line the top or the bottom edge of the view cuts through."""
        top_cover, bottom_cover = self.covers
        inner = self.widget()
        view = self.viewport()
        if inner is None or self.verticalScrollBar().maximum() <= 0:
            top_cover.hide(); bottom_cover.hide()
            return
        offset = -inner.y()                # the plan's coordinate at the view's top
        height = view.height()
        cut_top = cut_bottom = None
        for top, bottom in self.lines():
            if top < offset < bottom:
                cut_top = max(cut_top or 0, bottom - offset)
            if top < offset + height < bottom:
                start = top - offset
                cut_bottom = start if cut_bottom is None else min(cut_bottom, start)
        for cover, rect in ((top_cover, None if cut_top is None else (0, 0, view.width(), cut_top)),
                            (bottom_cover, None if cut_bottom is None else (0, cut_bottom, view.width(), height - cut_bottom))):
            if rect is None or rect[3] <= 0:
                cover.hide()
            else:
                cover.setGeometry(*rect)
                cover.show()
                cover.raise_()

    def schedule_covers(self) -> None:
        self._cover_timer.start()

    def content_height(self) -> int:
        inner = self.widget()
        if inner is None:
            return 0
        width = self.viewport().width() if self.viewport().width() > 0 else self.width()
        if width > 0 and inner.hasHeightForWidth():
            return inner.heightForWidth(width)
        return inner.sizeHint().height()

    def most(self) -> int:
        window = self.window()
        return max(theme.pixel(140), int((window.height() if window is not None else 0) * self.SHARE))

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt name)
        content, most = self.content_height(), self.most()
        if content <= most:
            return QSize(super().sizeHint().width(), content)
        # when it scrolls, it ends between two lines: the deepest place within its share where no line
        # is cut, so at rest (its top) nothing stands half under the edge
        fits = [b for b in self.breaks() if b <= most]
        return QSize(super().sizeHint().width(), max(fits) if fits else most)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt name)
        return QSize(0, min(self.content_height(), theme.pixel(96)))

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 (Qt name)
        if obj is self.widget() and event.type() == QEvent.LayoutRequest:
            self.updateGeometry()       # the plan grew or shrank: the window gives it its new height
            self.schedule_covers()
        return super().eventFilter(obj, event)

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt name)
        super().resizeEvent(event)
        if event.oldSize().width() != event.size().width():
            self.updateGeometry()       # another width, another number of rows
        self.schedule_covers()


class _EdgeCover(QWidget):
    """A strip of the window's own background over a line the edge of the plan's view cuts through."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.hide()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt name)
        from PySide6.QtGui import QPainter, QPalette

        painter = QPainter(self)
        painter.fillRect(self.rect(), self.window().palette().color(QPalette.Window))
        painter.end()


class StageRow(QWidget):
    """One stage of the plan: Stage N, the inputs it merges (check boxes, in rows that wrap), and on
    its first line the algorithm and the remove button."""

    changed = Signal()
    remove_requested = Signal(object)

    def __init__(self, number: int, parent=None):
        super().__init__(parent)
        self.number = number
        self.checks: dict[str, QCheckBox] = {}
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(theme.current().quick_gap)
        self.label = QLabel()
        self.label.setProperty("role", "section")
        self.label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.label.setMinimumWidth(theme.pixel(64))
        layout.addWidget(self.label, 0, Qt.AlignTop)
        self.inputs = CheckGrid(self)
        layout.addWidget(self.inputs, 1, Qt.AlignTop)
        # the arrow, the algorithm and the remove button stay together on the stage's first line
        self.tail = QWidget(self)
        tail = QHBoxLayout(self.tail)
        tail.setContentsMargins(0, 0, 0, 0)
        tail.setSpacing(theme.current().quick_gap)
        self.arrow = QLabel("→")
        tail.addWidget(self.arrow)
        self.algorithm = OptionCombo()
        for key in EA.ALGORITHMS:
            self.algorithm.addItem(EA.label(key), key)
        # as wide as its longest name, which in some languages is more than 170 pixels
        self.algorithm.setSizeAdjustPolicy(self.algorithm.SizeAdjustPolicy.AdjustToContents)
        self.algorithm.setMinimumWidth(max(theme.pixel(170), self.algorithm.sizeHint().width()))
        self.algorithm.currentIndexChanged.connect(lambda _i: self.changed.emit())
        tail.addWidget(self.algorithm)
        self.remove = IconButton("clear.svg", tr("Remove this stage"))
        self.remove.clicked.connect(lambda: self.remove_requested.emit(self))
        tail.addWidget(self.remove)
        layout.addWidget(self.tail, 0, Qt.AlignTop)
        self.set_number(number)
        self._fit_first_line()

    def _fit_first_line(self) -> None:
        """The stage's name and the first row of boxes stand on the middle of the algorithm's line."""
        line = self.tail.sizeHint().height()
        self.label.setFixedHeight(line)
        if self.inputs.first_row_height != line:
            self.inputs.first_row_height = line
            self.inputs.place()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        # measured once the row wears the theme's font: before that the box reports a narrower need
        from PySide6.QtCore import QRect
        from PySide6.QtWidgets import QStyle, QStyleOptionComboBox

        box = self.algorithm
        box.ensurePolished()
        option = QStyleOptionComboBox()
        box.initStyleOption(option)
        option.rect = QRect(0, 0, 1000, max(20, box.height()))
        field = box.style().subControlRect(QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxEditField, box).width()
        around = 1000 - field if 0 < field < 1000 else theme.pixel(44)
        metrics = box.fontMetrics()
        longest = max((metrics.horizontalAdvance(str(box.itemData(i, Qt.DisplayRole) or "")) for i in range(box.count())), default=0)
        # the themed box draws its text inside its padding once more than the style reports, so that
        # padding is added to the style's own measure
        box.setMinimumWidth(max(theme.pixel(170), longest + around + theme.pixel(22)))
        self._fit_first_line()

    def set_number(self, number: int) -> None:
        self.number = number
        self.label.setText(theme.heading_text(tr("Stage {0}").format(number)))

    def set_inputs(self, refs: list[str], checked: set[str] | None = None) -> None:
        """The inputs this stage may use (the sources and the stages before it)."""
        previous = {ref for ref, check in self.checks.items() if check.isChecked()} if checked is None else set(checked)
        for check in self.checks.values():
            # out of sight at once: a box that only waits to be deleted is still drawn where it stood,
            # under the new ones
            check.hide()
            check.setParent(None)
            check.deleteLater()
        self.checks = {}
        for ref in refs:
            check = QCheckBox(BE.display_ref(ref), self.inputs)     # the name in the window's language, the key under it
            check.setChecked(ref in previous)
            check.toggled.connect(lambda _on: self.changed.emit())
            self.checks[ref] = check
        self.inputs.set_boxes(list(self.checks.values()))

    def selected(self) -> list[str]:
        """The ticked inputs, earlier stages first ("Stage 1 + Source 3 + Source 4" reads as the plan runs)."""
        chosen = [ref for ref, check in self.checks.items() if check.isChecked()]
        return [r for r in chosen if BE.stage_index(r) is not None] + [r for r in chosen if BE.stage_index(r) is None]

    def stage(self) -> BE.EnsembleStage:
        return BE.EnsembleStage(inputs=self.selected(), algorithm=str(self.algorithm.currentData()))

    def set_algorithm(self, key: str) -> None:
        index = self.algorithm.findData(key)
        if index >= 0:
            self.algorithm.setCurrentIndex(index)


class BatchEnsembleDialog(QDialog):
    def __init__(self, parent=None, plan: BE.BatchEnsemblePlan | None = None, default_algorithm: str = EA.AVERAGE_WAVE,
                 start_dir: str = "", seed_files: list[str] | None = None):
        super().__init__(parent)
        self.setWindowTitle(tr("Batch Manual Ensemble"))
        from uvr6.ui.windows import fit_minimum

        fit_minimum(self, theme.pixel(900), theme.pixel(640))     # never more than the screen has
        self.plan: BE.BatchEnsemblePlan | None = None
        self.sources: list[BE.SourceGroup] = []
        self.rows: list[BE.MatchRow] = []
        self.stage_rows: list[StageRow] = []
        self.start_dir = start_dir
        self._default_algorithm = default_algorithm
        t = theme.current()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(theme.pixel(20), theme.pixel(16), theme.pixel(20), theme.pixel(16))
        layout.setSpacing(t.panel_gap)
        layout.addWidget(title_label("Batch Manual Ensemble"))
        layout.addWidget(hint_label("Each source is a folder (or a set of files) with one version of many songs, "
                                    "such as one model's outputs. The songs are matched across the sources by name, "
                                    "then every song is merged by the plan: stage by stage, each with its own algorithm."))

        columns = QHBoxLayout()
        columns.setSpacing(t.row_gap)
        # --- sources
        left = QVBoxLayout()
        # no margin of its own: the list and its buttons start at the window's margin, where the title,
        # the text and the bottom buttons start (Qt's default margin would set them in on both sides)
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(t.label_gap + 2)
        left.addWidget(section_label("Sources"))
        self.source_list = QListWidget()
        i18n.bind_text(self.source_list, "Sources", "setAccessibleName")
        self.source_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.source_list.setProperty("role", "models")
        left.addWidget(self.source_list, 1)
        # the buttons under the list in up to three rows: one row when the window has room for it,
        # the icons on a row of their own, then each Add button on its own, so their words are
        # never cut at the largest text
        buttons = QVBoxLayout()
        buttons.setSpacing(t.panel_gap - 2)
        self.source_button_rows: list[QHBoxLayout] = []
        for _ in range(3):
            row_layout = QHBoxLayout()
            row_layout.setSpacing(t.panel_gap - 2)
            buttons.addLayout(row_layout)
            self.source_button_rows.append(row_layout)
        self.add_folder = QPushButton(tr("Add Folder"))
        self.add_folder.clicked.connect(self._add_folder)
        self.add_files = QPushButton(tr("Add Files"))
        self.add_files.clicked.connect(self._add_files)
        self.remove_source = IconButton("clear.svg", tr("Remove the selected source"))
        self.remove_source.clicked.connect(self._remove_source)
        self.move_up = IconButton("chevron_up.svg", tr("Move the selected source up"))
        self.move_up.clicked.connect(lambda: self._move_source(-1))
        self.move_down = IconButton("chevron_down.svg", tr("Move the selected source down"))
        self.move_down.clicked.connect(lambda: self._move_source(1))
        for b in (self.add_folder, self.add_files):
            # never narrower than its words, in any language
            b.setMinimumWidth(b.sizeHint().width())
        self.button_rows_used = 0
        self._arrange_source_buttons(1)
        left.addLayout(buttons)
        holder = QWidget()
        holder.setLayout(left)
        holder.setMinimumWidth(theme.pixel(260))
        self.sources_holder = holder
        columns.addWidget(holder, 2)
        # --- the songs
        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(t.label_gap + 2)
        right.addWidget(section_label("Songs"))
        self.table = QTableWidget(0, 1)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setSelectionBehavior(QAbstractItemView.SelectItems)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        # its heading from the start: an empty table would otherwise show Qt's column number "1"
        self.table.setHorizontalHeaderLabels([tr("Song")])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setAlternatingRowColors(True)
        self.table.setTextElideMode(Qt.ElideMiddle)
        # one line per cell: with word wrap on, a name that does not fit is broken at its first
        # space and shown as "song ..." whatever the elide mode says
        self.table.setWordWrap(False)
        self.table.cellDoubleClicked.connect(self._pick_file)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._table_menu)
        right.addWidget(self.table, 1)
        right.addWidget(hint_label("Double click a cell to choose the file for that song by hand, or to clear it."))
        holder = QWidget()
        holder.setLayout(right)
        columns.addWidget(holder, 3)
        layout.addLayout(columns, 1)

        # --- the plan
        plan_heading = section_label("Ensemble Plan")
        plan_heading.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        layout.addWidget(plan_heading)
        # the stages, Add Stage and the plan in words, inside one area that is as tall as they are
        # and scrolls only once they would take more than their share of the window
        self.plan_box = QWidget()
        plan_layout = QVBoxLayout(self.plan_box)
        plan_layout.setContentsMargins(0, 0, 0, 0)
        plan_layout.setSpacing(t.panel_gap)
        self.stages_box = QWidget()
        self.stages_layout = QVBoxLayout(self.stages_box)
        self.stages_layout.setContentsMargins(0, 0, 0, 0)
        self.stages_layout.setSpacing(t.panel_gap - 2)
        plan_layout.addWidget(self.stages_box)
        plan_buttons = QHBoxLayout()
        self.add_stage = QPushButton(tr("Add Stage"))
        self.add_stage.setCursor(Qt.PointingHandCursor)
        self.add_stage.clicked.connect(self._add_stage_clicked)
        plan_buttons.addWidget(self.add_stage)
        plan_buttons.addStretch(1)
        plan_layout.addLayout(plan_buttons)
        self.plan_text = hint_label("")
        plan_layout.addWidget(self.plan_text)
        self.plan_scroll = PlanScroll()
        self.plan_scroll.setWidget(self.plan_box)
        layout.addWidget(self.plan_scroll)
        self.plan_scroll.lines = self._plan_lines
        self._follow_plan_end = False       # True for a moment after Add Stage (see _add_stage_clicked)

        self.status = hint_label("")
        layout.addWidget(self.status)
        self.missing_box = QListWidget()
        i18n.bind_text(self.missing_box, "Missing files", "setAccessibleName")
        self.missing_box.setMaximumHeight(theme.pixel(88))
        self.missing_box.setVisible(False)
        layout.addWidget(self.missing_box)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText(tr("Use This Plan"))
        self.buttons.button(QDialogButtonBox.Cancel).setText(tr("Cancel"))     # Qt's own word is not translated
        self.buttons.accepted.connect(self._accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

        if plan is not None:
            self.sources = [BE.SourceGroup(s.name, list(s.files), s.folder) for s in plan.sources]
            self.rows = [BE.MatchRow(r.key, r.label, list(r.files), list(r.manual)) for r in plan.rows]
            self._refresh_sources()
            self._refresh_table()
            for stage in plan.stages:
                self._add_stage(stage)
        else:
            self._add_stage()
            # no plan yet: the files picked on Select Audio are where the user starts
            # (files shown as selected there must not be missing here)
            self.seed_from_files(seed_files or [])
        self._refresh_plan()

    def seed_from_files(self, files: list[str]) -> None:
        """The files selected for Manual Ensemble, each one a source, matched as one song: the same
        merge a single Manual Ensemble run makes of them. Files that are gone are left out."""
        kept: list[str] = []
        for path in files:
            if path and os.path.isfile(path) and path not in kept:
                kept.append(path)
        if not kept:
            return
        self.sources = [BE.SourceGroup(BE.source_ref(i), [path], "") for i, path in enumerate(kept)]
        self._rematch()
        if len(self.rows) > 1:
            # versions of one song from different models carry different names, and the matching
            # by name splits them into a row each: they were picked together, so they are one song
            lead = self.rows[0]
            self.rows = [BE.MatchRow(key=lead.key, label=lead.label, files=list(kept), manual=[False] * len(kept))]
            self._refresh_table()
            self._refresh_plan()

    def _arrange_source_buttons(self, rows: int) -> None:
        """The Add buttons and the icons under the source list on 1, 2 or 3 rows."""
        for row_layout in self.source_button_rows:
            while row_layout.count():
                row_layout.takeAt(0)        # the buttons stay in the window, the stretches go
        first, second, third = self.source_button_rows
        icons = (self.remove_source, self.move_up, self.move_down)
        first.addWidget(self.add_folder, 1)
        (first if rows < 3 else second).addWidget(self.add_files, 1)
        last = first if rows == 1 else (second if rows == 2 else third)
        if rows > 1:
            last.addStretch(1)
        for button in icons:
            last.addWidget(button)
        self.button_rows_used = rows

    def showEvent(self, event) -> None:
        super().showEvent(event)
        # the two buttons as wide as their words, and the column as wide as its row of buttons, so
        # the longer words of another language never run into each other
        for button in (self.add_folder, self.add_files):
            button.setMinimumWidth(button.sizeHint().width())
        self._wrap_source_buttons()
        self._even_stage_columns()      # measured again in the theme's font

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt name)
        super().resizeEvent(event)
        self.plan_scroll.updateGeometry()       # the plan's share follows the window's height

    def _plan_lines(self) -> list[tuple[int, int]]:
        """Every line of the plan as (top, bottom) in the plan's coordinates: a stage's first line (its
        name, first row of boxes and algorithm), each further row of boxes, Add Stage, and each line
        of the plan in words."""
        from PySide6.QtCore import QPoint

        lines: list[tuple[int, int]] = []
        box = self.plan_box
        for row in self.stage_rows:
            if not row.isVisible():
                continue
            top = row.mapTo(box, QPoint(0, 0)).y()
            lines.append((top, top + max(row.tail.height(), row.label.height())))
            grid = row.inputs
            for check in grid.boxes:
                y = check.mapTo(box, QPoint(0, 0)).y()
                lines.append((y, y + check.height()))
        y = self.add_stage.mapTo(box, QPoint(0, 0)).y()
        lines.append((y, y + self.add_stage.height()))
        label = self.plan_text
        if label.isVisible() and label.text():
            y = label.mapTo(box, QPoint(0, 0)).y()
            step = max(1, label.fontMetrics().lineSpacing())
            count = max(1, round(label.height() / step))
            each = label.height() / count
            for i in range(count):
                lines.append((y + int(i * each), y + int((i + 1) * each)))
        return sorted(set(lines))

    def _even_stage_columns(self) -> None:
        """Every stage's check boxes in columns of one width, the widest name's, so the columns of
        one stage stand under those of the stage above."""
        widest = max((row.inputs.natural_cell() for row in self.stage_rows), default=0)
        for row in self.stage_rows:
            if row.inputs.cell_width != widest:
                row.inputs.cell_width = widest
                row.inputs.place()

    def _add_stage_clicked(self) -> None:
        # the new stage is the last one and Add Stage stands under it: when the plan scrolls, Add Stage
        # comes to the bottom of the view with the new stage just above it, ready for a second click.
        # (Not the plan's very end: with many stages the plan in words under them is taller than the
        # view.) The plan grows over the next few layout passes, so the place is followed for a moment
        self._follow_plan_end = True
        bar = self.plan_scroll.verticalScrollBar()
        if not getattr(self, "_follow_wired", False):
            bar.rangeChanged.connect(lambda _low, _high: self._follow_plan_end and self._show_new_stage())
            self._follow_wired = True
        self._add_stage()
        self._show_new_stage()
        QTimer.singleShot(400, self._stop_following_plan_end)

    def _show_new_stage(self) -> None:
        bar = self.plan_scroll.verticalScrollBar()
        button = self.add_stage.geometry()
        below = button.bottom() + 1 + self.plan_box.layout().spacing() // 2
        bar.setValue(max(bar.minimum(), min(bar.maximum(), below - self.plan_scroll.viewport().height())))

    def _stop_following_plan_end(self) -> None:
        try:
            self._follow_plan_end = False
            self._show_new_stage()
        except RuntimeError:        # the window closed in between
            pass

    def _wrap_source_buttons(self) -> None:
        """The buttons under the source list on as few rows as the window's width allows, so the Add
        buttons keep their whole words at the largest text. Only the rows change: the window keeps
        its size and place."""
        layout = self.layout()
        for rows in (1, 2, 3):
            self._arrange_source_buttons(rows)
            self.sources_holder.setMinimumWidth(0)
            self.sources_holder.setMinimumWidth(max(theme.pixel(260), self.sources_holder.minimumSizeHint().width()))
            layout.invalidate()
            layout.activate()
            if layout.minimumSize().width() <= self.width():
                break

    # --- sources ---------------------------------------------------------------------------------
    def add_source(self, files: list[str], folder: str = "") -> None:
        files = [f for f in files if f and os.path.isfile(f)]
        if not files:
            return
        self.sources.append(BE.SourceGroup(BE.source_ref(len(self.sources)), files, folder))
        self._rematch()

    def _add_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("Select a Folder of Stems"), self.start_dir)
        if folder:
            self.start_dir = folder
            self.add_source(BE.list_audio_files(folder), folder)

    def _add_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, tr("Select Audio Files"), self.start_dir, audio_file_filter())
        if files:
            self.start_dir = os.path.dirname(files[0])
            self.add_source(files)

    def _remove_source(self) -> None:
        row = self.source_list.currentRow()
        if 0 <= row < len(self.sources):
            self.remove_source_at(row)

    def remove_source_at(self, index: int) -> None:
        mapping = {BE.source_ref(i): (BE.source_ref(i if i < index else i - 1) if i != index else None)
                   for i in range(len(self.sources))}
        del self.sources[index]
        self._remap_stage_inputs(mapping)
        self._rematch()

    def _move_source(self, step: int) -> None:
        row = self.source_list.currentRow()
        target = row + step
        if 0 <= row < len(self.sources) and 0 <= target < len(self.sources):
            self.move_source(row, target)
            self.source_list.setCurrentRow(target)

    def move_source(self, index: int, target: int) -> None:
        order = list(range(len(self.sources)))
        moved = order.pop(index)
        order.insert(target, moved)
        mapping = {BE.source_ref(old): BE.source_ref(new) for new, old in enumerate(order)}
        source = self.sources.pop(index)
        self.sources.insert(target, source)
        self._remap_stage_inputs(mapping)
        self._rematch()

    def _remap_stage_inputs(self, mapping: dict[str, str | None]) -> None:
        """A stage keeps merging the same sources when they are renumbered (a moved or removed one)."""
        for row in self.stage_rows:
            chosen = set()
            for ref, check in row.checks.items():
                if not check.isChecked():
                    continue
                new = mapping.get(ref, ref) if BE.source_index(ref) is not None else ref
                if new:
                    chosen.add(new)
            row._pending = chosen

    def _rematch(self) -> None:
        """The sources changed: name them by position, match them again and keep the stages' choices."""
        for i, source in enumerate(self.sources):
            source.name = BE.source_ref(i)
        self.rows = BE.match_sources(self.sources)
        self._refresh_sources()
        self._refresh_table()
        self._refresh_stage_inputs()
        self._refresh_plan()

    def _refresh_sources(self) -> None:
        self.source_list.clear()
        for source in self.sources:
            where = os.path.basename(source.folder.rstrip("/\\")) if source.folder else tr("{0} files").format(len(source.files))
            count = tr("{0} files").format(len(source.files))      # the word is translated with its count
            shown = BE.display_ref(source.name)
            text = f"{shown}: {where} ({count})" if source.folder else f"{shown}: {where}"
            item = QListWidgetItem(text)
            item.setToolTip((source.folder + "\n" if source.folder else "") + "\n".join(os.path.basename(f) for f in source.files[:40]))
            self.source_list.addItem(item)

    # --- the songs table --------------------------------------------------------------------------
    def _refresh_table(self) -> None:
        self.table.blockSignals(True)
        self.table.clear()
        self.table.setColumnCount(1 + len(self.sources))
        self.table.setHorizontalHeaderLabels([tr("Song")] + [BE.display_ref(s.name) for s in self.sources])
        self.table.setRowCount(len(self.rows))
        warning = theme.current().warning
        for r, row in enumerate(self.rows):
            song = QTableWidgetItem(row.label)
            song.setFlags(Qt.ItemIsEnabled)
            self.table.setItem(r, 0, song)
            for i, path in enumerate(row.files):
                item = QTableWidgetItem(os.path.basename(path) if path else tr(MISSING_TEXT))
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                if path:
                    item.setToolTip(path)
                else:
                    item.setForeground(QColor(warning))
                if i < len(row.manual) and row.manual[i]:
                    item.setToolTip(tr("Chosen by hand") + f"\n{path}")
                self.table.setItem(r, 1 + i, item)
        # the song's name takes the room it needs and the sources share the rest, so a file's name can
        # be read
        header = self.table.horizontalHeader()
        header.setMinimumSectionSize(theme.pixel(90))     # three sources still fit beside a wider Sources column
        if self.sources:
            header.setStretchLastSection(False)
            header.setSectionResizeMode(0, QHeaderView.Interactive)
            self.table.resizeColumnToContents(0)
            self.table.setColumnWidth(0, max(theme.pixel(90), min(theme.pixel(200), self.table.columnWidth(0) + theme.pixel(12))))
            for i in range(len(self.sources)):
                header.setSectionResizeMode(1 + i, QHeaderView.Stretch)
        else:
            header.setStretchLastSection(True)
        self.table.blockSignals(False)

    def _pick_file(self, row: int, column: int) -> None:
        if column < 1 or row >= len(self.rows):
            return
        index = column - 1
        menu = QMenu(self)
        group = self.sources[index]
        used = {r.files[index] for r in self.rows if r.files[index]}
        current = self.rows[row].files[index]
        candidates = [f for f in group.files if f not in used or f == current]
        for path in candidates[:30]:
            action = menu.addAction(os.path.basename(path))
            action.triggered.connect(lambda _=False, p=path: self.set_match(row, index, p))
        if candidates:
            menu.addSeparator()
        menu.addAction(tr("Browse..."), lambda: self._browse_match(row, index))
        if current:
            menu.addAction(tr("Clear"), lambda: self.set_match(row, index, None))
        cell = self.table.visualItemRect(self.table.item(row, column))
        menu.exec(self.table.viewport().mapToGlobal(cell.bottomLeft()))

    def _table_menu(self, pos) -> None:
        item = self.table.itemAt(pos)
        if item is not None:
            self._pick_file(item.row(), item.column())

    def _browse_match(self, row: int, index: int) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("Select Audio File"), self.sources[index].folder or self.start_dir, audio_file_filter())
        if path:
            self.set_match(row, index, path)

    def set_match(self, row: int, index: int, path: str | None) -> None:
        """A hand correction: the file of source ``index`` for song ``row`` (None clears it). A file
        that another song held moves here, that song loses it."""
        if path:
            for other in self.rows:
                if other.files[index] == path:
                    other.files[index] = None
                    other.manual[index] = False
            if path not in self.sources[index].files:
                self.sources[index].files.append(path)
        self.rows[row].files[index] = path
        self.rows[row].manual[index] = bool(path)
        self._refresh_table()
        self._refresh_plan()

    # --- the plan ----------------------------------------------------------------------------------
    def _input_refs(self, number: int) -> list[str]:
        return [s.name for s in self.sources] + [BE.stage_ref(i) for i in range(number - 1)]

    def _add_stage(self, stage: BE.EnsembleStage | None = None) -> StageRow:
        number = len(self.stage_rows) + 1
        row = StageRow(number, self.stages_box)
        refs = self._input_refs(number)
        if stage is not None:
            row.set_inputs(refs, set(stage.inputs))
            row.set_algorithm(stage.algorithm)
        else:
            # a new stage merges the sources (the first stage) or the previous stage with the rest
            checked = set(refs) if number == 1 else {BE.stage_ref(number - 2)}
            row.set_inputs(refs, checked)
            row.set_algorithm(self._default_algorithm)
        row.changed.connect(self._refresh_plan)
        row.remove_requested.connect(self._remove_stage)
        self.stages_layout.addWidget(row)
        self.stage_rows.append(row)
        self._refresh_plan()
        return row

    def _remove_stage(self, row: StageRow) -> None:
        if len(self.stage_rows) <= 1:
            # the last stage stays, and the status line says why
            self.status.setText(tr("The ensemble plan needs at least one stage."))
            return
        gone = self.stage_rows.index(row)
        self.stage_rows.remove(row)
        # the stages after the removed one move up a number. What each stage has ticked follows them,
        # and a tick on the removed stage goes with it
        for remaining in self.stage_rows:
            chosen = set()
            for ref, check in remaining.checks.items():
                if not check.isChecked():
                    continue
                index = BE.stage_index(ref)
                if index is None or index < gone:
                    chosen.add(ref)
                elif index > gone:
                    chosen.add(BE.stage_ref(index - 1))
            remaining._pending = chosen
        self.stages_layout.removeWidget(row)
        row.deleteLater()
        for i, remaining in enumerate(self.stage_rows, start=1):
            remaining.set_number(i)
        self._refresh_stage_inputs()
        self._refresh_plan()

    def _refresh_stage_inputs(self) -> None:
        """The sources changed: every stage keeps its choices, and the first stage takes a new
        source in by default (the usual plan merges every source in one stage)."""
        for i, row in enumerate(self.stage_rows, start=1):
            refs = self._input_refs(i)
            pending = getattr(row, "_pending", None)
            if pending is not None:
                checked = set(pending)
                row._pending = None
            else:
                checked = {ref for ref, check in row.checks.items() if check.isChecked()}
                if i == 1:
                    checked |= {ref for ref in refs if ref not in row.checks and BE.source_index(ref) is not None}
            row.set_inputs(refs, checked)

    def stages(self) -> list[BE.EnsembleStage]:
        return [row.stage() for row in self.stage_rows]

    def current_plan(self) -> BE.BatchEnsemblePlan:
        plan = BE.BatchEnsemblePlan(sources=list(self.sources), rows=list(self.rows), stages=self.stages())
        plan.label = BE.common_stem_tag(self.rows) or "Ensembled"
        return plan

    def _refresh_plan(self) -> None:
        plan = self.current_plan()
        self.plan_text.setText("\n".join(plan.describe_stages()))
        problem = plan.validate() if self.sources else tr("Add at least two sources.")
        ready = sum(1 for r in plan.rows if plan.row_ready(r))
        missing = plan.missing_report() if self.sources else []
        if problem:
            self.status.setText(problem)
        elif missing:
            self.status.setText(tr("{0} song(s) ready, {1} will be skipped for missing files:").format(ready, len(missing)))
        else:
            self.status.setText(tr("{0} song(s) ready.").format(ready))
        self.missing_box.clear()
        self.missing_box.addItems(missing)
        self.missing_box.setVisible(bool(missing))
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(problem is None)
        self._even_stage_columns()
        self.plan_scroll.updateGeometry()
        self.plan_scroll.schedule_covers()

    def _accept(self) -> None:
        plan = self.current_plan()
        if plan.validate():
            self._refresh_plan()
            return
        self.plan = plan
        self.accept()


__all__ = ["BatchEnsembleDialog", "CheckGrid", "PlanScroll", "StageRow"]
