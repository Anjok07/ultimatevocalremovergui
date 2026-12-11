"""Batch pairs for the two file audio tools (UVR5 menu_batch_dual).

Two lists side by side: the first files and the second files. Rows pair up
by position, so the user drops or adds files into each list, moves a file
across with the arrow buttons when it landed in the wrong column, and
confirms. The result is the list of (file 1, file 2) pairs the tool runs.

Ranges: every file of a pair may be processed as a range
of itself. A row shows its range beside the name, Range... (or a double
click) opens the track's window (``TrackDialog``: the waveform, In and
Out, Full Track) for the selected file of that column, and the ranges
leave with the pairs, aligned with them, so pair N keeps its Track A
range and its Track B range. Nothing is cut: the run processes clips.

Drag and drop: a row drags to another place in
its list or across to the other list, at the line drawn where it will land,
and its range goes with it. Both lists always show as many rows as the longer
one: a missing partner is a numbered "Drop file here" row that takes a file
from Explorer or Finder or from the other list. A pair without both files is
skipped, and the status line says so.
"""
from __future__ import annotations

import os
from itertools import count

from PySide6.QtCore import QByteArray, QMimeData, Qt, Signal
from PySide6.QtGui import QColor, QDrag, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QListWidget, QListWidgetItem, QMenu,
    QPushButton, QVBoxLayout, QWidget,
)

from uvr6.platform import open_path
from uvr6.ui import theme
from uvr6.ui.i18n import tr
from uvr6.ui.waveform.view import format_range
from uvr6.ui.widgets.common import IconButton, audio_file_filter, hint_label, section_label, title_label

ROW_MIME = "application/x-uvr6-dual-row"     # a row dragged inside the window: "<list key>:<row>"
_list_keys = count(1)


class FileListWidget(QListWidget):
    """A list of file paths with drag and drop, right click actions, numbering and a range per row."""

    changed = Signal()
    range_requested = Signal(int)     # a row asks for its range window (a double click)
    left_out = Signal(int)            # a drop held this many files that are not audio or video

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setAcceptDrops(True)
        # a long name gives way in its middle: the number stays at the left, the range at the right
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setTextElideMode(Qt.ElideMiddle)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self.itemDoubleClicked.connect(lambda _item: self.range_requested.emit(self.currentRow()))
        self.paths: list[str] = []
        self.ranges: list = []        # aligned with paths: (start, end) or None
        self.accept_any = False       # Accept Any Input: a drop then takes every file, as the main list does
        # rows drag to a new place, here or in the other list. The landing line is drawn by paintEvent
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragDrop)
        self.setDefaultDropAction(Qt.MoveAction)
        self.setDropIndicatorShown(False)
        self.slots = 0                # rows shown: the longer list's length, the missing ones read "Drop file here"
        self.partner: FileListWidget | None = None     # the other list of the window, rows cross to it
        self.drag_key = next(_list_keys)
        self._drop_at: int | None = None
        self.clear_all_handler = None     # the window's Clear All, which empties both lists

    def add_paths(self, paths: list[str], ranges: list | None = None, at: int | None = None) -> None:
        self._align()
        at = len(self.paths) if at is None else max(0, min(at, len(self.paths)))
        for i, p in enumerate(paths):
            if p and os.path.isfile(p) and p not in self.paths:
                self.paths.insert(at, p)
                self.ranges.insert(at, ranges[i] if ranges is not None and i < len(ranges) else None)
                at += 1
        self.refresh()
        self.changed.emit()

    def _align(self) -> None:
        while len(self.ranges) < len(self.paths):
            self.ranges.append(None)
        del self.ranges[len(self.paths):]

    def take_row(self, source: "FileListWidget", row: int, at: int) -> bool:
        """A dragged row lands before row ``at`` of this list, its range with it. False when it can't."""
        if not (0 <= row < len(source.paths)):
            return False
        self._align()
        source._align()
        if source is self:
            if at > row:
                at -= 1                    # the row leaves first, the rows below it move up one
            at = max(0, min(at, len(self.paths) - 1))
            if at != row:
                self.paths.insert(at, self.paths.pop(row))
                self.ranges.insert(at, self.ranges.pop(row))
                self.refresh()
                self.changed.emit()
            self.setCurrentRow(at)
            return True
        path = source.paths[row]
        if path in self.paths:
            return False                   # this list holds that file already: it stays where it was
        track_range = source.ranges[row]
        del source.paths[row]
        del source.ranges[row]
        source.refresh()
        source.changed.emit()
        at = max(0, min(at, len(self.paths)))
        self.paths.insert(at, path)
        self.ranges.insert(at, track_range)
        self.refresh()
        self.setCurrentRow(at)
        self.changed.emit()
        return True

    def remove_selected(self) -> tuple[str, object] | None:
        row = self.currentRow()
        if row < 0 or row >= len(self.paths):
            return None
        path = self.paths.pop(row)
        track_range = self.ranges.pop(row) if row < len(self.ranges) else None
        self.refresh()
        self.changed.emit()
        return path, track_range

    def clear_all(self) -> None:
        self.paths = []
        self.ranges = []
        self.refresh()
        self.changed.emit()

    def range_of(self, row: int):
        return self.ranges[row] if 0 <= row < len(self.ranges) else None

    def set_range(self, row: int, track_range) -> None:
        if 0 <= row < len(self.paths):
            while len(self.ranges) < len(self.paths):
                self.ranges.append(None)
            self.ranges[row] = tuple(track_range) if track_range else None
            self.refresh()
            self.setCurrentRow(row)
            self.changed.emit()

    def refresh(self) -> None:
        current = self.currentRow()
        self.clear()
        for i, p in enumerate(self.paths, start=1):
            track_range = self.range_of(i - 1)
            text = f"{i}: {os.path.basename(p)}"
            if track_range:
                text += f"   ({format_range(*track_range)})"
            self.addItem(text)
            self.item(i - 1).setToolTip(p)
        # the pairs the other list has and this one lacks: a numbered place to drop the partner. Not a file,
        # so it takes no selection, no Range and no Remove
        dim = QColor(theme.current().text_dim)
        for i in range(len(self.paths) + 1, self.slots + 1):
            item = QListWidgetItem(f"{i}: " + tr("Drop file here"))
            item.setFlags(Qt.NoItemFlags)
            font = item.font()
            font.setItalic(True)
            item.setFont(font)
            item.setForeground(dim)
            self.addItem(item)
        if 0 <= current < len(self.paths):
            self.setCurrentRow(current)

    def is_placeholder(self, row: int) -> bool:
        return len(self.paths) <= row < self.count()

    def row_mime(self, row: int) -> QMimeData:
        mime = QMimeData()
        mime.setData(ROW_MIME, QByteArray(f"{self.drag_key}:{row}".encode("ascii")))
        return mime

    def _row_source(self, mime) -> tuple["FileListWidget", int] | None:
        if not mime.hasFormat(ROW_MIME):
            return None
        try:
            key, row = (int(part) for part in bytes(mime.data(ROW_MIME)).decode("ascii").split(":"))
        except ValueError:
            return None
        for lst in (self, self.partner):
            if lst is not None and lst.drag_key == key and 0 <= row < len(lst.paths):
                return lst, row
        return None

    def drop_row(self, pos) -> int:
        """Where a drop at ``pos`` (viewport coordinates) lands: before this row. The empty space and the
        "Drop file here" rows all mean the end of the files."""
        index = self.indexAt(pos)
        if not index.isValid() or index.row() >= len(self.paths):
            return len(self.paths)
        return index.row() + (1 if pos.y() > self.visualRect(index).center().y() else 0)

    def startDrag(self, supported_actions) -> None:  # noqa: N802
        row = self.currentRow()
        if not (0 <= row < len(self.paths)):
            return
        drag = QDrag(self)
        drag.setMimeData(self.row_mime(row))
        item = self.item(row)
        if item is not None:
            drag.setPixmap(self.viewport().grab(self.visualItemRect(item)))
        drag.exec(Qt.MoveAction)

    def _drag_ok(self, event) -> bool:
        mime = event.mimeData()
        if self._row_source(mime) is not None:
            event.setDropAction(Qt.MoveAction)
            event.accept()
            return True
        if mime.hasUrls():
            event.acceptProposedAction()
            return True
        event.ignore()
        return False

    def dragEnterEvent(self, event) -> None:
        self._drag_ok(event)

    def dragMoveEvent(self, event) -> None:
        at = self.drop_row(event.position().toPoint()) if self._drag_ok(event) else None
        if at != self._drop_at:
            self._drop_at = at
            self.viewport().update()

    def dragLeaveEvent(self, event) -> None:
        self._drop_at = None
        self.viewport().update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self._drop_at is None:
            return
        if self._drop_at < self.count():
            y = self.visualRect(self.model().index(self._drop_at, 0)).top()
        elif self.count():
            y = self.visualRect(self.model().index(self.count() - 1, 0)).bottom() + 1
        else:
            y = 0
        painter = QPainter(self.viewport())
        pen = QPen(QColor(theme.current().accent))
        pen.setWidth(max(2, theme.pixel(2)))
        painter.setPen(pen)
        y = max(1, y)
        painter.drawLine(theme.pixel(4), y, self.viewport().width() - theme.pixel(4), y)
        painter.end()

    def keyPressEvent(self, event) -> None:
        # Delete (Backspace on a Mac keyboard) removes the selected file. A "Drop file here" row is never selected
        if event.key() in (Qt.Key_Delete, Qt.Key_Backspace) and 0 <= self.currentRow() < len(self.paths):
            self.remove_selected()
            event.accept()
            return
        super().keyPressEvent(event)

    def dropEvent(self, event) -> None:
        self._drop_at = None
        self.viewport().update()
        at = self.drop_row(event.position().toPoint())
        source = self._row_source(event.mimeData())
        if source is not None:
            self.take_row(source[0], source[1], at)
            event.setDropAction(Qt.MoveAction)
            event.accept()
            return
        if not event.mimeData().hasUrls():
            event.ignore()
            return
        # what the main window's input list takes, and nothing else: a dropped folder's cover picture
        # and text files are left out, since each would become a pair that fails
        from uvr6.inference.job import expand_input_paths

        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        files, left_out = [], 0
        for p in paths:
            taken = expand_input_paths([p], self.accept_any)
            if os.path.isdir(p):
                taken = sorted(taken)
                left_out += sum(len(names) for _root, _dirs, names in os.walk(p)) - len(taken)
            elif not taken:
                left_out += 1
            files += taken
        self.add_paths(files, at=at)
        if left_out:
            self.left_out.emit(left_out)
        event.acceptProposedAction()

    def menu_row(self, pos) -> int | None:
        """The row a right click at ``pos`` (viewport coordinates) is for: the file under the pointer, or
        the selected one when the menu came from the keyboard (the Menu key, Shift+F10) away from a row.
        None on a "Drop file here" row: it is not a file, so it has no menu."""
        index = self.indexAt(pos)
        if index.isValid():
            return None if self.is_placeholder(index.row()) else index.row()
        return self.currentRow()

    def context_menu(self, pos) -> QMenu | None:
        row = self.menu_row(pos)
        if row is None:
            return None
        if 0 <= row < len(self.paths):
            self.setCurrentRow(row)       # Remove takes the selected row: the one clicked is selected first
        return self._build_menu(row)

    def _menu(self, pos) -> None:
        menu = self.context_menu(pos)
        if menu is not None:
            menu.exec(self.viewport().mapToGlobal(pos))
            menu.deleteLater()

    def _build_menu(self, row: int) -> QMenu:
        menu = QMenu(self)
        if 0 <= row < len(self.paths):
            path = self.paths[row]
            menu.addAction(tr("Range..."), lambda: self.range_requested.emit(row))
            if self.range_of(row):
                menu.addAction(tr("Full Track"), lambda: self.set_range(row, None))
            menu.addSeparator()
            menu.addAction(tr("Open Location"), lambda: open_path(os.path.dirname(path)))
            menu.addAction(tr("Open File"), lambda: open_path(path))
            menu.addAction(tr("Remove"), self.remove_selected)
            menu.addSeparator()
        # the window's Clear All (both lists, asked first when many files would go) when there is one
        menu.addAction(tr("Clear All"), self.clear_all_handler or self.clear_all)
        return menu


class DualBatchDialog(QDialog):
    def __init__(self, label_one: str, label_two: str, pairs: list[tuple[str, str]] | None = None, parent=None,
                 ranges: list | None = None, ctx=None):
        super().__init__(parent)
        self.ctx = ctx
        self.labels = (label_one, label_two)
        self.setWindowTitle(tr("Batch Dual Processing"))
        from uvr6.ui.windows import fit_minimum

        fit_minimum(self, theme.pixel(640), theme.pixel(440))
        from uvr6.ui.windows import fit_size

        fit_size(self, theme.pixel(800), theme.pixel(460))
        self.pairs: list[tuple[str, str]] = []
        self.ranges: list[list] = []
        self._track_dialog = None
        t = theme.current()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(theme.pixel(20), theme.pixel(16), theme.pixel(20), theme.pixel(16))
        layout.setSpacing(t.panel_gap)
        layout.addWidget(title_label("Batch Dual Processing"))
        layout.addWidget(hint_label("Files pair up by position: the first file in each list is processed together, "
                                    "then the second, and so on. Drop files or folders into the lists. Range... (or a "
                                    "double click) chooses the part of a file to process."))

        columns = QHBoxLayout()
        columns.setSpacing(t.row_gap)
        self.left = FileListWidget()
        self.right = FileListWidget()
        self.lists = (self.left, self.right)
        self.left.partner, self.right.partner = self.right, self.left
        self.move_buttons: list[IconButton] = []
        self.range_buttons: list[QPushButton] = []
        for side, (lst, label, other, arrow) in enumerate(((self.left, label_one, self.right, "chevron_right.svg"),
                                                           (self.right, label_two, self.left, "chevron_left.svg"))):
            col = QVBoxLayout()
            # the lists start at the window's margin, as the title and the bottom buttons do
            # (Qt's default margin would set them in on both sides)
            col.setContentsMargins(0, 0, 0, 0)
            col.setSpacing(t.label_gap + 2)
            col.addWidget(section_label(label, translate=False))
            col.addWidget(lst, 1)
            row = QHBoxLayout()
            row.setSpacing(t.panel_gap - 2)
            add = QPushButton(tr("Add Files"))
            add.setToolTip(tr("Add audio files to this list"))
            add.clicked.connect(lambda _=False, target=lst: self._add_files(target))
            range_button = QPushButton(tr("Range..."))
            range_button.setToolTip(tr("The part of the selected file to process: its waveform with In and Out points"))
            range_button.clicked.connect(lambda _=False, s=side: self._edit_range(s))
            range_button.setEnabled(False)
            self.range_buttons.append(range_button)
            move = IconButton(arrow, tr("Move the selected file to the other list"))
            move.setAccessibleName(tr("Move the selected file to the other list"))
            move.clicked.connect(lambda _=False, src=lst, dst=other: self._move(src, dst))
            self.move_buttons.append(move)
            row.addWidget(add, 1)
            row.addWidget(range_button)
            row.addWidget(move)
            col.addLayout(row)
            holder = QWidget()
            holder.setLayout(col)
            columns.addWidget(holder, 1)
            lst.range_requested.connect(lambda r, s=side: self._edit_range(s, r))
            lst.currentRowChanged.connect(lambda _r, s=side: self._update_buttons())
            lst.setAccessibleName(label)
        layout.addLayout(columns, 1)

        self.status = hint_label("")
        layout.addWidget(self.status)
        self.left.changed.connect(self._update_status)
        self.right.changed.connect(self._update_status)
        for lst in self.lists:
            lst.accept_any = bool(ctx is not None and getattr(ctx.settings, "is_accept_any_input", False))
            lst.left_out.connect(self._say_left_out)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText(tr("Confirm Entries"))
        buttons.button(QDialogButtonBox.Cancel).setText(tr("Cancel"))     # Qt's own word is not translated
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        # Clear All: both lists at once, at the left of the window's own buttons
        self.clear_button = QPushButton(tr("Clear All"))
        self.clear_button.setToolTip(tr("Remove every file from both lists"))
        self.clear_button.clicked.connect(self.clear_all)
        for lst in self.lists:
            lst.clear_all_handler = self.clear_all
        bottom = QHBoxLayout()
        bottom.addWidget(self.clear_button)
        bottom.addStretch(1)
        bottom.addWidget(buttons)
        layout.addLayout(bottom)

        if pairs:
            ranges = list(ranges or [])
            self.left.add_paths([p[0] for p in pairs], [r[0] if r and len(r) > 0 else None for r in ranges] + [None] * len(pairs))
            self.right.add_paths([p[1] for p in pairs], [r[1] if r and len(r) > 1 else None for r in ranges] + [None] * len(pairs))
        self._update_status()
        self._update_buttons()

    def _add_files(self, target: FileListWidget) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, tr("Select Audio Files"), "", audio_file_filter())
        if files:
            target.add_paths(files)

    def _move(self, src: FileListWidget, dst: FileListWidget) -> None:
        taken = src.remove_selected()
        if taken:
            path, track_range = taken
            dst.add_paths([path], [track_range])

    def _update_buttons(self) -> None:
        for side, lst in enumerate(self.lists):
            self.range_buttons[side].setEnabled(0 <= lst.currentRow() < len(lst.paths) and self.ctx is not None)

    def _edit_range(self, side: int, row: int | None = None) -> None:
        """The track window for the selected file of one list: its range comes back into the row."""
        if self.ctx is None:
            return
        from uvr6.ui.widgets.track_range import TrackDialog

        lst = self.lists[side]
        row = lst.currentRow() if row is None else row
        if not (0 <= row < len(lst.paths)):
            return
        path = lst.paths[row]
        label = f"{self.labels[side]} {row + 1}"
        dialog = TrackDialog(self.ctx, label, path, lst.range_of(row), parent=self, audio_filter=audio_file_filter())
        dialog.file_row.button.setEnabled(False)      # the batch lists own the files: the window sets the range
        dialog.range_changed.connect(lambda p, r, s=side: self._range_from_window(s, p, r))
        if self._track_dialog is not None:
            # one range window at a time
            try:
                self._track_dialog.close()
                self._track_dialog.deleteLater()
            except RuntimeError:
                pass
        self._track_dialog = dialog
        # its own modal loop on top of this window, which itself runs modal (exec). On macOS a plain window
        # opened from a modal dialog takes no click, and one shown as application modal can
        # still land behind this dialog's modal panel. A
        # nested exec() is always placed in front, and it is raised and activated once shown
        from PySide6.QtCore import QTimer

        dialog.setWindowModality(Qt.ApplicationModal)

        def to_front() -> None:
            try:
                if dialog.isVisible():
                    dialog.raise_()
                    dialog.activateWindow()
            except RuntimeError:
                pass

        QTimer.singleShot(0, to_front)
        try:
            dialog.exec()
        finally:
            if self._track_dialog is dialog:
                self._track_dialog = None
            self.raise_()                      # the batch window has the input again
            self.activateWindow()

    def _range_from_window(self, side: int, path: str, track_range) -> None:
        """A range window belongs to a file, not to a row. The row may have moved or left the list since
        the window opened, so the range is set on the file's own row, found by its path."""
        lst = self.lists[side]
        if path in lst.paths:
            lst.set_range(lst.paths.index(path), track_range)

    def _update_status(self) -> None:
        n1, n2 = len(self.left.paths), len(self.right.paths)
        pairs, slots = min(n1, n2), max(n1, n2)
        for lst in self.lists:         # both lists show every pair: the missing partners read "Drop file here"
            if lst.slots != slots:
                lst.slots = slots
                lst.refresh()
        text = tr("{0} pair(s) ready.").format(pairs)
        if n1 != n2:
            # a soft word, no dialog: an unfilled pair is skipped when the batch runs
            missing = self.labels[0 if n1 < n2 else 1]
            first, last = pairs + 1, slots
            if first == last:
                text += " " + tr("Pair {0} has no {1} file yet, so it will be skipped.").format(first, missing)
            elif last == first + 1:
                text += " " + tr("Pairs {0} and {1} have no {2} file yet, so they will be skipped.").format(first, last, missing)
            else:
                text += " " + tr("Pairs {0} to {1} have no {2} file yet, so they will be skipped.").format(first, last, missing)
        self.status.setText(text)
        self._update_buttons()

    CLEAR_ASK_ABOVE = 4     # Clear All asks first only when more files than this would go

    def clear_all(self) -> bool:
        """Empties both lists. With more than four files in them it asks first, softly: a slip of the
        mouse should not undo a long list. True when the lists were emptied."""
        total = len(self.left.paths) + len(self.right.paths)
        if not total:
            return False
        if total > self.CLEAR_ASK_ABOVE:
            from PySide6.QtWidgets import QMessageBox

            answer = QMessageBox.question(self, tr("Clear All"),
                                          tr("Remove all {0} files from both lists?").format(total),
                                          QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
            if answer != QMessageBox.Yes:
                return False
        for lst in self.lists:
            lst.clear_all()
        return True

    def _say_left_out(self, count: int) -> None:
        """After a drop: how many of the dropped files are not audio or video and were not added."""
        self.status.setText(self.status.text() + " " + tr("{0} dropped file(s) were left out. They aren't audio or video files.").format(count))

    def _accept(self) -> None:
        self.pairs = list(zip(self.left.paths, self.right.paths))
        self.ranges = [[self.left.range_of(i), self.right.range_of(i)] for i in range(len(self.pairs))]
        self.accept()
