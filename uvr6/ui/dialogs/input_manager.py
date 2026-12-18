"""The Input Manager: the inputs of a run, their order, and the part of each track to process.

A window of its own, opened from the input row (a click on the path, the
right click menu, Ctrl+I). It shows the main window's input list, which
stays the one list UVR processes: adding, removing and reordering here
changes that list, and the input row follows. Every row shows the file
name, its duration once known, and a tag when a processing range is set.

The selected track is drawn as a waveform with In and Out handles. The
range is non destructive: the original file is never touched, the run
processes a clip of the range (``uvr6.audio.io.create_range_clip``) and
names the outputs after it. A track with a range is processed as that
range even when Sample Mode is on: Sample Mode stays the quick, global
option for the tracks without a range. Ranges live with the input list
for the session (``input_ranges``), never in a preset.

Durations and waveforms come from the shared WaveformCache, off the GUI
thread: the selected track first, the durations of the other rows after
it, nothing decoded twice.
"""
from __future__ import annotations

import os

from PySide6.QtCore import QRect, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QFileDialog, QHBoxLayout, QListWidget, QListWidgetItem, QPushButton, QSpacerItem, QStyle,
    QStyledItemDelegate, QStyleOptionViewItem, QVBoxLayout, QWidget,
)

from uvr6.platform import open_path
from uvr6.ui import i18n, theme
from uvr6.ui.context import UIContext
from uvr6.ui.i18n import tr, tr_noop
from uvr6.ui.waveform.cache import PRIORITY_LATER
from uvr6.ui.waveform.view import format_clock, format_range
from uvr6.ui.widgets.common import IconButton, separator, still_label, title_label
from uvr6.ui.widgets.track_range import TrackRangeEditor

PATH_ROLE = Qt.UserRole
DURATION_ROLE = Qt.UserRole + 1   # seconds, or None
RANGE_ROLE = Qt.UserRole + 2      # (start, end) or None

class _InputDelegate(QStyledItemDelegate):
    """name ........ 00:42.300 → 01:17.800   3:45"""

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        style = opt.widget.style() if opt.widget else None
        t = theme.current()
        fm = QFontMetrics(opt.font)
        duration = index.data(DURATION_ROLE)
        track_range = index.data(RANGE_ROLE)
        selected = bool(opt.state & QStyle.State_Selected)
        right_parts = []
        if track_range:
            right_parts.append((format_range(*track_range), QColor(t.text if selected else t.accent)))
        right_parts.append((format_clock(duration, millis=False) if duration is not None else "",
                            QColor(t.text_dim if not selected else t.text)))
        pad = theme.pixel(10)
        right_width = sum(fm.horizontalAdvance(text) + pad for text, _ in right_parts if text)
        text_rect = QRect(opt.rect)
        text_rect.setRight(opt.rect.right() - right_width - theme.pixel(4))
        narrowed = QStyleOptionViewItem(opt)
        narrowed.rect = text_rect
        if style is not None:
            style.drawPrimitive(QStyle.PE_PanelItemViewItem, opt, painter, opt.widget)
        super().paint(painter, narrowed, index)
        painter.save()
        x = opt.rect.right() - theme.pixel(6)
        for text, color in reversed(right_parts):
            if not text:
                continue
            width = fm.horizontalAdvance(text)
            painter.setPen(color)
            painter.drawText(QRect(x - width, opt.rect.top(), width, opt.rect.height()), Qt.AlignRight | Qt.AlignVCenter, text)
            x -= width + pad
        painter.restore()


class InputList(QListWidget):
    """The rows, reordered by dragging; a drop tells the window the new order."""

    order_changed = Signal(list)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setProperty("role", "models")
        self.setItemDelegate(_InputDelegate(self))
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setDragDropMode(QAbstractItemView.InternalMove)
        self.setDefaultDropAction(Qt.MoveAction)
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setTextElideMode(Qt.ElideMiddle)
        self.setUniformItemSizes(True)

    def paths(self) -> list[str]:
        return [self.item(i).data(PATH_ROLE) for i in range(self.count())]

    def dropEvent(self, event) -> None:
        super().dropEvent(event)
        self.order_changed.emit(self.paths())


class InputManager(QWidget):
    """The input list with its order, durations and processing ranges."""

    def __init__(self, window, ctx: UIContext, source=None, title: str = "Inputs"):
        super().__init__(window, Qt.Window)
        # the list this window edits: the main window's Select Input list, or another list that answers
        # the same calls (ToolInputSource: Select Audio's files)
        self.main = source if source is not None else window
        self.ctx = ctx
        self.cache = ctx.waveform_cache()
        self._current_path = ""
        self._syncing = False
        self._items: dict[str, QListWidgetItem] = {}      # row by path (the list is rebuilt by refresh)
        self._known_seconds = 0.0     # the durations the rows hold, summed as they arrive (the status line)
        self._known_rows = 0
        self._refit_waiting = False   # a measure of the window is asked for the next turn of the event loop
        self._title_text = title
        i18n.bind_text(self, title, "setWindowTitle")
        self._build()
        self.cache.ready.connect(self._on_peaks_ready)
        self.cache.duration_ready.connect(self._on_duration_ready)
        self.cache.failed.connect(self._on_failed)
        from uvr6.ui.dialogs.window_fit import TextSizeFit

        # the window's size follows the Text Size the way the Settings Guide's does, growing and
        # shrinking with it
        self._fit = TextSizeFit(self, 760, 560, 560, 420)
        theme.notifier.changed.connect(self.rescale)
        self.rescale()
        # another language, other lengths: the minimum width is worked out again after the buttons
        # have their new words, hence the turn of the event loop
        from PySide6.QtCore import QTimer

        i18n.bind(self, lambda: QTimer.singleShot(0, self, self._fit_buttons))

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        self.root = QVBoxLayout(self)
        self.title = title_label(self._title_text)
        self.root.addWidget(self.title)
        self.title_gap = QSpacerItem(0, 0)      # the TITLE role's room to the first content (set in rescale)
        self.root.addItem(self.title_gap)

        self.list = InputList()
        self.list.currentItemChanged.connect(self._on_current_changed)
        self.list.itemSelectionChanged.connect(self._update_buttons)
        self.list.order_changed.connect(self._on_order_changed)
        self.list.itemDoubleClicked.connect(lambda _item: self._open_location())
        self.root.addWidget(self.list, 1)

        row = QHBoxLayout()
        self.actions_layout = row
        self.add_files_button = QPushButton()
        i18n.bind_text(self.add_files_button, "Add Files...")
        self.add_files_button.clicked.connect(self.add_files)
        self.add_folder_button = QPushButton()
        i18n.bind_text(self.add_folder_button, "Add Folder...")
        self.add_folder_button.clicked.connect(self.add_folder)
        self.remove_button = QPushButton()
        i18n.bind_text(self.remove_button, "Remove Selected")
        self.remove_button.clicked.connect(self.remove_selected)
        self.clear_button = QPushButton()
        i18n.bind_text(self.clear_button, "Clear")
        self.clear_button.clicked.connect(self.clear_all)
        self.up_button = IconButton("chevron_up.svg")
        i18n.bind_text(self.up_button, "Move the file up", "setAccessibleName")
        i18n.bind_text(self.up_button, "Move up (Ctrl+Up)", "setToolTip")
        self.up_button.clicked.connect(lambda: self.move_selected(-1))
        self.down_button = IconButton("chevron_down.svg")
        i18n.bind_text(self.down_button, "Move the file down", "setAccessibleName")
        i18n.bind_text(self.down_button, "Move down (Ctrl+Down)", "setToolTip")
        self.down_button.clicked.connect(lambda: self.move_selected(1))
        self.location_button = QPushButton()
        i18n.bind_text(self.location_button, "Open Location")
        self.location_button.clicked.connect(self._open_location)
        for button in (self.add_files_button, self.add_folder_button, self.remove_button, self.clear_button):
            row.addWidget(button)
        row.addStretch(1)
        row.addWidget(self.up_button)
        row.addWidget(self.down_button)
        row.addWidget(self.location_button)
        self.root.addLayout(row)

        self.root.addWidget(separator())

        # the selected track: the shared range editor (the Track A / Track B dialogs use the same)
        self.editor = TrackRangeEditor(self.cache, self)
        self.editor.range_changed.connect(self._on_editor_range)
        self.root.addWidget(self.editor)
        self.track_heading = self.editor.track_heading
        self.track_name = self.editor.track_name
        self.position_label = self.editor.position_label
        self.wave = self.editor.wave
        self.set_in_button = self.editor.set_in_button
        self.set_out_button = self.editor.set_out_button
        self.reset_button = self.editor.reset_button
        self.range_label = self.editor.range_label

        # the status line (the count, the length so far, the ranges) is the one text under the editor
        bottom = QHBoxLayout()
        self.status = still_label("", lines=1)
        self.status.setProperty("role", "status")
        self.done_button = QPushButton()
        i18n.bind_text(self.done_button, "Done")
        self.done_button.setProperty("role", "primary")
        self.done_button.clicked.connect(self.close)
        bottom.addWidget(self.status, 1)
        bottom.addWidget(self.done_button)
        self.root.addLayout(bottom)

        delete = QShortcut(QKeySequence(Qt.Key_Delete), self.list, activated=self.remove_selected)
        delete.setContext(Qt.WidgetWithChildrenShortcut)     # Delete in the editor's fields is the field's
        QShortcut(QKeySequence("Ctrl+Up"), self, activated=lambda: self.move_selected(-1))
        QShortcut(QKeySequence("Ctrl+Down"), self, activated=lambda: self.move_selected(1))
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self.close)      # the way the dialogs close
        self.setAcceptDrops(True)
        for button, text in ((self.add_files_button, tr_noop("Add audio files to the inputs")),
                             (self.add_folder_button, tr_noop("Add every audio file of a folder to the inputs")),
                             (self.remove_button, tr_noop("Take the selected files out of the inputs")),
                             (self.clear_button, tr_noop("Empty the input list")),
                             (self.location_button, tr_noop("Show the selected file in its folder")),
                             (self.done_button, tr_noop("Close this window (the list is already in use)"))):
            i18n.bind_text(button, text, "setToolTip")
        self.list.setAccessibleName(tr("Inputs"))

    def rescale(self) -> None:
        from uvr6.ui.windows import surface_margins

        t = theme.current()
        side, top = surface_margins()
        self._fit.rescale()         # the size for a new Text Size, read before anything below can grow the window
        self.root.setContentsMargins(side, top, side, top)
        self.root.setSpacing(t.inline_gap)
        self.title_gap.changeSize(0, max(0, t.row_gap + 2 - t.inline_gap))
        self.root.invalidate()
        self.actions_layout.setSpacing(t.inline_gap)
        self.done_button.setMinimumWidth(theme.pixel(110))
        # never narrower than the row of buttons needs, which is more than the design minimum of
        # 560. The minimum still stays on the screen.
        self._fit_buttons()

    def _fit_buttons(self) -> None:
        from PySide6.QtWidgets import QLayout

        self.ensurePolished()
        # every layout, not only the outer one: while the window is closed the row of buttons keeps the
        # widths it last worked out, which may be another language's
        for layout in self.findChildren(QLayout):
            layout.invalidate()
        self.root.invalidate()
        needed = self.root.minimumSize().width()
        self._fit.raise_minimum(max(theme.pixel(560), needed), theme.pixel(420))

    # ------------------------------------------------------------------ the list
    def paths(self) -> list[str]:
        return list(self.main.input_paths)

    def refresh(self) -> None:
        """Rebuild the rows from the main window's list, keeping the selection and the current track."""
        if self._syncing:
            return
        self._syncing = True
        try:
            current = self._current_path
            selected = {item.data(PATH_ROLE) for item in self.list.selectedItems()}
            bar = self.list.verticalScrollBar()
            scroll = bar.value()
            self.list.clear()
            self._items = {}
            self._known_seconds, self._known_rows = 0.0, 0
            for path in self.paths():
                item = QListWidgetItem(os.path.basename(path))
                item.setData(PATH_ROLE, path)
                seconds = self.cache.duration(path)
                item.setData(DURATION_ROLE, seconds)
                item.setData(RANGE_ROLE, self.main.input_range(path))
                item.setToolTip(path)
                self.list.addItem(item)
                self._items[path] = item
                if seconds is not None:
                    self._known_seconds += seconds
                    self._known_rows += 1
                if path in selected:
                    item.setSelected(True)
            rows = self.list.count()
            if rows:
                wanted = next((i for i in range(rows) if self.list.item(i).data(PATH_ROLE) == current), None)
                if wanted is None:
                    after = getattr(self, "_row_after_removal", None)
                    wanted = min(after, rows - 1) if after is not None else 0
                self._row_after_removal = None
                self.list.setCurrentRow(wanted)
                if scroll and self.list.item(wanted).data(PATH_ROLE) == current:
                    # the same track, so the list stays where it was scrolled
                    self.list.doItemsLayout()
                    bar.setValue(min(scroll, bar.maximum()))
            else:
                self._show_track("")
            self._request_durations()
            self._update_status()
            self._update_buttons()
        finally:
            self._syncing = False
        self._on_current_changed(self.list.currentItem(), None)

    def _request_durations(self) -> None:
        """Durations for the rows that do not have one, after the selected track."""
        for i in range(self.list.count()):
            item = self.list.item(i)
            if item.data(DURATION_ROLE) is None:
                known = self.cache.request_duration(item.data(PATH_ROLE), PRIORITY_LATER)
                if known is not None:
                    self._set_duration(item, known)

    def _item_for(self, path: str) -> QListWidgetItem | None:
        return self._items.get(path)

    def range_changed(self, path: str) -> None:
        """The main window stored a new range for one track (a handle dragged here, a pair dialog
        elsewhere): that row and the status line follow, the list is not rebuilt (a
        handle drag sends many of these)."""
        item = self._items.get(path)
        if item is not None:
            item.setData(RANGE_ROLE, self.main.input_range(path))
            self.list.viewport().update()
        if path == self._current_path:
            self._update_buttons()
        self._update_status()

    def selected_paths(self) -> list[str]:
        return [item.data(PATH_ROLE) for item in self.list.selectedItems()]

    def current_path(self) -> str:
        return self._current_path

    # ------------------------------------------------------------------ editing the list
    def add_files(self) -> None:
        from uvr6.ui.main_window import audio_filter

        from uvr6.ui import folder_wake

        start = folder_wake.ready(self.main.settings.lastDir or os.path.expanduser("~"), os.path.expanduser("~"))
        files, _ = QFileDialog.getOpenFileNames(self, tr("Add Audio Files"), start, audio_filter())
        if files:
            self.main.add_inputs(files)

    def add_folder(self) -> None:
        from uvr6.ui import folder_wake

        start = folder_wake.ready(self.main.settings.lastDir or os.path.expanduser("~"), os.path.expanduser("~"))
        folder = QFileDialog.getExistingDirectory(self, tr("Add Folder"), start)
        if folder:
            self.main.add_inputs([folder])

    def remove_selected(self) -> None:
        paths = self.selected_paths()
        if paths:
            # the row after the removed ones becomes current (the last row when they were at the
            # end), not the first file of the list
            rows = [i for i in range(self.list.count()) if self.list.item(i).data(PATH_ROLE) in set(paths)]
            self._row_after_removal = min(rows) if rows else None
            self.main.remove_inputs(paths)

    def clear_all(self) -> None:
        if self.paths():
            self.main.set_inputs([])

    def move_selected(self, delta: int) -> None:
        """Move the selected rows one step up (-1) or down (1), keeping them together."""
        paths = self.paths()
        selected = set(self.selected_paths())
        if not selected or not paths:
            return
        order = list(paths)
        indexes = [i for i, p in enumerate(order) if p in selected]
        if delta < 0:
            if indexes[0] == 0:
                return
            for i in indexes:
                order[i - 1], order[i] = order[i], order[i - 1]
        else:
            if indexes[-1] == len(order) - 1:
                return
            for i in reversed(indexes):
                order[i + 1], order[i] = order[i], order[i + 1]
        self.main.reorder_inputs(order)
        for item in (self._item_for(p) for p in selected):
            if item is not None:
                item.setSelected(True)

    def _on_order_changed(self, paths: list[str]) -> None:
        self.main.reorder_inputs(paths)

    def _open_location(self) -> None:
        path = self._current_path or (self.selected_paths() or [""])[0]
        # the song's folder, whether the song is still in it or was deleted since it was listed
        folder = os.path.dirname(path) if path else ""
        if folder and os.path.isdir(folder):
            open_path(folder)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.main.add_inputs(paths)
            event.acceptProposedAction()

    # ------------------------------------------------------------------ the selected track
    def _on_current_changed(self, current, _previous) -> None:
        if self._syncing:
            return
        path = current.data(PATH_ROLE) if current is not None else ""
        self._show_track(path)
        self._update_buttons()

    def _show_track(self, path: str) -> None:
        self._current_path = path
        self.editor.show_track(path, self.main.input_range(path) if path else None)
        self._refit_soon()

    def _on_peaks_ready(self, path: str) -> None:
        if path == self._current_path:
            self._update_buttons()
        self._on_duration_ready(path, self.cache.duration(path) or 0.0)

    def _set_duration(self, item: QListWidgetItem, seconds: float) -> None:
        if item.data(DURATION_ROLE) is None:
            self._known_seconds += float(seconds)
            self._known_rows += 1
        item.setData(DURATION_ROLE, float(seconds))

    def _on_duration_ready(self, path: str, seconds: float) -> None:
        item = self._item_for(path)
        if item is not None and seconds:
            self._set_duration(item, seconds)
            self.list.viewport().update()
        if path == self._current_path:
            self._update_buttons()
            self._refit_soon()      # an hour or more: the In and Out fields show the hours and grow
        self._update_status()

    def _on_failed(self, path: str, message: str) -> None:
        pass    # the editor shows the message beside the track's name

    def _on_editor_range(self, path: str, track_range) -> None:
        if not path or path != self._current_path:
            return
        if track_range is None:
            self.main.clear_input_range(path)      # the window stores it and calls range_changed back
        else:
            self.main.set_input_range(path, track_range[0], track_range[1])

    def _update_status(self) -> None:
        paths = self.paths()
        if not paths:
            self.status.setText(tr("No inputs selected. Add files or a folder, or drop them here."))
            return
        total, known = self._known_seconds, self._known_rows    # summed as the durations arrive: no stat per file
        ranged = sum(1 for p in paths if self.main.input_range(p))
        text = tr("{0} file(s)").format(len(paths))
        if known:
            text += f", {format_clock(total, millis=False)}" + ("" if known == len(paths) else " " + tr("so far"))
        if ranged:
            text += ", " + tr("{0} with a range").format(ranged)
        self.status.setText(text)

    def _update_buttons(self) -> None:
        selected = self.list.selectedItems()
        rows = self.list.count()
        self.remove_button.setEnabled(bool(selected))
        self.clear_button.setEnabled(rows > 0)
        self.location_button.setEnabled(bool(self._current_path))
        indexes = [self.list.row(item) for item in selected]
        self.up_button.setEnabled(bool(indexes) and min(indexes) > 0)
        self.down_button.setEnabled(bool(indexes) and max(indexes) < rows - 1)
        self.editor._update_buttons()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        # the track first: its times and its range text are part of the width the range row needs,
        # and a window measured without them opened narrower than its row
        self.refresh()
        self._fit_buttons()         # whatever changed the words while it was closed

    def _refit_soon(self) -> None:
        """Measure the window again once the layouts have the new track (one measure for any number
        of calls in a row)."""
        if self._refit_waiting or not self.isVisible():
            return
        from PySide6.QtCore import QTimer

        self._refit_waiting = True

        def refit() -> None:
            self._refit_waiting = False
            if self.isVisible():
                self._fit_buttons()

        QTimer.singleShot(0, self, refit)


class ToolInputSource:
    """Select Audio's files (the single-file Audio Tools' own list, ``audio_tool_inputs``) and their
    processing ranges (``audio_tool_ranges``), answering the calls the Input Manager makes of the main
    window. Time Stretch and the other one-file tools need the same Set In and
    Set Out as Select Input. The ranges are their own: a range set here never trims a separation of
    the same file, and Select Input's never trims a tool."""

    KEY = "audio_tool_inputs"

    def __init__(self, window):
        self.window = window

    @property
    def settings(self):
        return self.window.settings

    @property
    def input_paths(self) -> list[str]:
        values = getattr(self.window.settings, self.KEY, None) or []
        return [str(p) for p in values if isinstance(p, str) and p]

    def _refused(self) -> bool:
        if self.window.is_processing():
            # the run works through the files it started with (the same answer Select Input gives)
            self.window.console_note(tr("You cannot remove inputs during an active process."))
            return True
        return False

    def _store(self, paths: list[str]) -> None:
        self.window.ctx.binder.set_value(self.KEY, list(paths))     # the window prunes and refreshes on this

    def set_inputs(self, paths: list[str], keep_if_none_usable: bool = True) -> None:
        if not paths:
            if self._refused():
                return
            self._store([])
            return
        self.window.tools.set_tool_inputs(list(paths), tool=self.window.tools.SINGLE_FILE_TOOL)

    def add_inputs(self, paths: list[str]) -> None:
        from uvr6.inference.job import path_key
        from uvr6.inference.pipeline import expand_input_paths

        found = expand_input_paths([os.path.normpath(str(p)) for p in paths if p],
                                   bool(getattr(self.window.settings, "is_accept_any_input", False)))
        if paths and not found:
            self.window.console_note(tr("None of the chosen files can be processed by UVR, so the input list was not changed."))
            return
        listed = {path_key(p) for p in self.input_paths}
        new = [p for p in found if path_key(p) not in listed]
        if new:
            self._store(self.input_paths + new)
            self.window.settings.lastDir = os.path.dirname(new[0])

    def remove_inputs(self, paths: list[str]) -> None:
        if self._refused():
            return
        gone = set(paths)
        if gone & set(self.input_paths):
            self._store([p for p in self.input_paths if p not in gone])

    def reorder_inputs(self, paths: list[str]) -> None:
        current = self.input_paths
        wanted = [p for p in paths if p in current]
        if sorted(wanted) == sorted(current) and wanted != current:
            self._store(wanted)

    def input_range(self, path: str):
        return self.window.tool_ranges.get(path)

    def set_input_range(self, path: str, start, end=None) -> None:
        self.window.set_tool_range(path, start, end)

    def clear_input_range(self, path: str) -> None:
        self.window.set_tool_range(path, None)


__all__ = ["InputManager", "InputList", "ToolInputSource", "PATH_ROLE", "DURATION_ROLE", "RANGE_ROLE"]
