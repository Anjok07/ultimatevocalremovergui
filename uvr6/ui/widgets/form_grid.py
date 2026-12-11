"""FormGrid: the layout of UVR's options area, with alignment built in.

UVR's main window is a grid of labeled controls: a small teal section label
over a dropdown, three columns wide, two rows deep. If each label plus
control were one widget with its own vertical box, every cell would
measure its own label, and a label that wraps, a longer translation or a
different font would move that one control a few pixels away from its
neighbours. This layout has no per cell measurement.

Every visual row of the grid has one label band and one control band. The
label band is as tall as the tallest label in that row, labels sit on the
bottom edge of the band so the gap between every label and its control is
the same, and every control starts on the same top edge. Columns are
equal widths. Nothing in a cell can move a neighbour.

Cells are added with ``add_labeled`` (a LabeledControl: label and control
laid out in the two bands), or ``add_widget`` for a bare widget that
either sits in the control band (``band="control"``, the checkbox column,
top aligned with the dropdowns beside it) or starts at the top of the
label band (``band="both"``, the file rows and the summary line). A cell
can span columns and rows, and one cell can be marked ``stretch`` to take
the extra height when the window grows (the ensemble model list).

The row grammar: a row holds one, two or three peers. Three
peers are the grid's own columns. A row of one or two (``set_row_peers``)
is laid out from the left edge as equal peers, each exactly as wide as the
first column, the column gap between them and the rest of the row empty,
so two controls never read as two cells of a three column row with a hole
at the end. Full width rows (a cell spanning every column) are untouched.

All sizes come from the theme (label gap, row gap, column gap) and follow
the UI scale.
"""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtWidgets import QLayout, QLayoutItem, QSizePolicy, QWidget, QWidgetItem

from uvr6.ui import theme

BAND_CONTROL = "control"
BAND_BOTH = "both"


class LabeledControl:
    """A section label and the control under it: the unit of the options grid.

    Not a widget. FormGrid places the two parts in its label and control
    bands, so the label's height can never push its own control out of line
    with the controls beside it."""

    def __init__(self, label: QWidget, control: QWidget):
        self.label = label
        self.control = control
        # the label names the control for a screen reader: a buddy, unless the
        # label is not a QLabel or already has one
        if hasattr(label, "setBuddy") and hasattr(label, "buddy") and label.buddy() is None:
            label.setBuddy(control)

    def widgets(self) -> tuple[QWidget, QWidget]:
        return self.label, self.control

    def setVisible(self, visible: bool) -> None:  # noqa: N802 - mirrors QWidget
        self.label.setVisible(visible)
        self.control.setVisible(visible)

    def isVisible(self) -> bool:  # noqa: N802
        return self.control.isVisible()

    def set_text(self, text: str) -> None:
        if hasattr(self.label, "set_source"):
            self.label.set_source(text, translate=False)
        else:
            self.label.setText(theme.heading_text(text))

    def rescale(self) -> None:
        """Sizes come from the stylesheet and the layout, nothing to do by hand."""


@dataclass
class Cell:
    label: QWidget | None
    widget: QWidget
    row: int
    col: int
    rowspan: int = 1
    colspan: int = 1
    band: str = BAND_CONTROL
    stretch: bool = False
    holder: object = None     # the LabeledControl this cell came from, for indexOf


@dataclass
class RowMetrics:
    label_band: int = 0
    gap: int = 0
    control: int = 0

    @property
    def height(self) -> int:
        return self.label_band + self.gap + self.control


class FormGrid(QLayout):
    def __init__(self, columns: int = 3, parent: QWidget | None = None, weights: list[float] | None = None):
        super().__init__(parent)
        self.columns = columns
        self._weights: list[float] = list(weights) if weights else [1.0] * columns
        if len(self._weights) != columns or min(self._weights) <= 0:
            raise ValueError("one positive weight per column")
        self._cells: list[Cell] = []
        self._items: list[QLayoutItem] = []     # one per widget, for Qt's accounting
        self._measured: dict[int, list[RowMetrics]] = {}   # rows by width, until something changes
        self._peers: dict[int, int] = {}        # row -> its peer count (1 or 2) when fewer than the columns
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(0)

    def invalidate(self) -> None:
        """Qt calls this when a child's size hint or visibility changes (and the grid when its cells
        do): the measurements are taken again at the next request."""
        self._measured.clear()
        super().invalidate()

    def weights(self) -> list[float]:
        """The share of the width each column takes (equal by default)."""
        return list(self._weights)

    def set_weights(self, weights: list[float]) -> None:
        if len(weights) != self.columns or min(weights) <= 0:
            raise ValueError("one positive weight per column")
        self._weights = list(weights)
        self.invalidate()

    # ------------------------------------------------------------------ the row grammar
    def set_row_peers(self, row: int, peers: int) -> None:
        """Row ``row`` holds ``peers`` equal peers (1 or 2): each as wide as the first column, laid
        out from the left edge with the column gap between them, the rest of the row empty. A count
        of the grid's columns (or more) gives the row back its weighted columns."""
        peers = int(peers)
        if peers < 1:
            raise ValueError("a row holds at least one peer")
        if peers >= self.columns:
            self._peers.pop(row, None)
        else:
            self._peers[row] = peers
        self.invalidate()

    def row_peers(self, row: int) -> int | None:
        """The peer count of a row laid out as equal peers, None for a row of the grid's columns."""
        return self._peers.get(row)

    def _is_peer(self, cell: Cell) -> bool:
        return cell.row in self._peers and cell.colspan < self.columns

    def _cell_span(self, widths: list[int], cell: Cell) -> tuple[int, int]:
        """(x offset from the grid's left edge, width) of ``cell``: its weighted columns, or its
        place among the equal peers of its row."""
        gap = theme.current().column_gap
        if self._is_peer(cell):
            width = widths[0]
            return cell.col * (width + gap), width * cell.colspan + gap * (cell.colspan - 1)
        return sum(widths[: cell.col]) + gap * cell.col, self._span_width(widths, cell.col, cell.colspan)

    # ------------------------------------------------------------------ building
    def add_labeled(self, box: LabeledControl, row: int, col: int, rowspan: int = 1, colspan: int = 1,
                    stretch: bool = False) -> Cell:
        cell = Cell(box.label, box.control, row, col, rowspan, colspan, BAND_CONTROL, stretch, holder=box)
        self._add_cell(cell)
        return cell

    def add_widget(self, widget: QWidget, row: int, col: int, rowspan: int = 1, colspan: int = 1,
                   band: str = BAND_CONTROL, stretch: bool = False) -> Cell:
        cell = Cell(None, widget, row, col, rowspan, colspan, band, stretch, holder=widget)
        self._add_cell(cell)
        return cell

    def _add_cell(self, cell: Cell) -> None:
        for existing in self._cells:
            if existing.widget is cell.widget:
                raise ValueError("widget is already in the grid")
        self._cells.append(cell)
        for w in (cell.label, cell.widget):
            if w is not None:
                self.addChildWidget(w)
                self._items.append(QWidgetItem(w))
                # A grid that is not installed on a widget yet cannot give ``w`` a parent, and a
                # widget shown without a parent is a top level window of its own until Qt moves
                # it into place: a small dark window that flashes up and is gone. Qt shows it
                # with the rest once the grid is installed.
                if self.parentWidget() is not None or w.parentWidget() is not None:
                    w.setVisible(True)
        self.invalidate()

    def clear(self) -> None:
        """Take every cell out and hide its widgets (they stay alive for the next layout)."""
        for cell in self._cells:
            for w in (cell.label, cell.widget):
                if w is not None:
                    w.setVisible(False)
        self._cells = []
        self._items = []
        self._peers = {}
        self.invalidate()

    def cells(self) -> list[Cell]:
        return list(self._cells)

    def row_count(self) -> int:
        return max((c.row + c.rowspan for c in self._cells), default=0)

    # the QGridLayout calls of the same names, for compatibility
    def indexOf(self, target) -> int:  # noqa: N802
        for i, cell in enumerate(self._cells):
            if cell.holder is target or cell.widget is target or cell.label is target:
                return i
        return -1

    def getItemPosition(self, index: int) -> tuple[int, int, int, int]:  # noqa: N802
        cell = self._cells[index]
        return cell.row, cell.col, cell.rowspan, cell.colspan

    # ------------------------------------------------------------------ QLayout interface
    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802
        # Only reached through QLayout.addWidget, which the grid does not use.
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        if not 0 <= index < len(self._items):
            return None
        item = self._items.pop(index)
        widget = item.widget()
        self._cells = [c for c in self._cells if c.widget is not widget and c.label is not widget]
        return item

    def expandingDirections(self):  # noqa: N802
        if any(c.stretch for c in self._cells):
            return Qt.Horizontal | Qt.Vertical
        return Qt.Horizontal

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._total_height(self._measure(width))

    def sizeHint(self) -> QSize:  # noqa: N802
        width = self._hint_width()
        return QSize(width, self.heightForWidth(width))

    def minimumSize(self) -> QSize:  # noqa: N802
        """The narrowest the controls allow, and the height of the grid with its labels on one line.

        The height is the floor a parent that does not ask heightForWidth reserves (a box layout's
        minimum, a splitter pane), so it is measured at the hint width, where no label wraps. A
        narrower grid asks for its extra lines through heightForWidth when it is laid out."""
        return QSize(self._minimum_width(), self.heightForWidth(self._hint_width()))

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._place(rect)

    # ------------------------------------------------------------------ measuring
    def _visible_cells(self) -> list[Cell]:
        return [c for c in self._cells if not c.widget.isHidden()]

    def _column_widths(self, width: int) -> list[int]:
        """The columns share the width by their weights; the pixels the shares leave go to the first columns."""
        gap = theme.current().column_gap
        usable = max(0, width - gap * (self.columns - 1))
        total = sum(self._weights)
        widths = [int(usable * w / total) for w in self._weights]
        for i in range(usable - sum(widths)):
            widths[i % self.columns] += 1
        return widths

    def _span_width(self, widths: list[int], col: int, colspan: int) -> int:
        gap = theme.current().column_gap
        cols = widths[col: col + colspan]
        return sum(cols) + gap * (len(cols) - 1)

    def _grid_width_for(self, cell: Cell, wanted: int) -> int:
        """The grid width at which the columns ``cell`` spans are ``wanted`` wide together (a peer
        cell takes the first column's share)."""
        gap = theme.current().column_gap
        if self._is_peer(cell):
            share = self._weights[0] * cell.colspan / sum(self._weights)
        else:
            share = sum(self._weights[cell.col: cell.col + cell.colspan]) / sum(self._weights)
        usable = (wanted - gap * (cell.colspan - 1)) / share
        return int(usable + 0.999) + gap * (self.columns - 1)

    def _hint_width(self) -> int:
        """The width the grid would like: every control at its hint width and every label on one line.

        The labels matter: a wrapping label's own sizeHint is for a narrow width, so a grid of
        narrow controls under long headings would otherwise report the height of wrapped headings
        and whatever holds the grid (a drawer, a splitter pane) would reserve a line too many."""
        widest = 0
        for cell in self._visible_cells():
            wanted = cell.widget.sizeHint().width()
            if cell.label is not None and cell.label.text():
                fm = cell.label.fontMetrics()
                wanted = max(wanted, fm.boundingRect(cell.label.text()).width() + 4)
            widest = max(widest, self._grid_width_for(cell, wanted))
        return widest

    def _minimum_width(self) -> int:
        widest = 0
        for cell in self._visible_cells():
            widest = max(widest, self._grid_width_for(cell, cell.widget.minimumSizeHint().width()))
        return widest

    @staticmethod
    def _height_of(widget: QWidget, width: int) -> int:
        if widget.hasHeightForWidth():
            return max(widget.heightForWidth(max(1, width)), widget.minimumSizeHint().height())
        return widget.sizeHint().height()

    def _measure(self, width: int) -> list[RowMetrics]:
        """The bands of every row at ``width``. One layout pass asks dozens of times for the same
        width (the drawer's animation, every parent asking heightForWidth), so the answer is kept
        per width until the grid or a child changes. Callers get a copy to adjust."""
        rows = self._measured.get(width)
        if rows is None:
            rows = self._measured[width] = self._measure_rows(width)
        return [RowMetrics(r.label_band, r.gap, r.control) for r in rows]

    def _measure_rows(self, width: int) -> list[RowMetrics]:
        t = theme.current()
        widths = self._column_widths(width)
        rows = [RowMetrics() for _ in range(self.row_count())]
        cells = self._visible_cells()
        # the label band of a row is its tallest label
        for cell in cells:
            if cell.label is not None:
                _x, span_w = self._cell_span(widths, cell)
                rows[cell.row].label_band = max(rows[cell.row].label_band, self._height_of(cell.label, span_w))
        # a row of bare control band widgets (a checkbox column on its own) keeps the band the
        # labeled rows have, so the widgets sit where they sit in every other mode
        reference = max((r.label_band for r in rows), default=0)
        for index, row in enumerate(rows):
            if row.label_band == 0 and any(c.row == index and c.band == BAND_CONTROL for c in cells):
                row.label_band = reference
        for row in rows:
            row.gap = t.label_gap if row.label_band > 0 else 0
        # the control band is the tallest single row widget
        for cell in cells:
            if cell.rowspan != 1 or cell.stretch:
                continue
            row = rows[cell.row]
            _x, span_w = self._cell_span(widths, cell)
            needed = self._height_of(cell.widget, span_w)
            if cell.band == BAND_BOTH and cell.label is None:
                # a bare widget from the label band down: what it needs beyond the band is control space
                needed -= row.label_band + row.gap
            row.control = max(row.control, needed)
        # a cell spanning several rows (the ensemble model list) keeps its own minimum height: when
        # the rows beside it are shorter than that, its last row grows by the difference
        for cell in cells:
            if cell.rowspan <= 1:
                continue
            last = min(cell.row + cell.rowspan - 1, len(rows) - 1)
            top = rows[cell.row].label_band + rows[cell.row].gap if not (cell.band == BAND_BOTH and cell.label is None) else 0
            spanned = sum(r.height for r in rows[cell.row: last + 1]) + t.row_gap * (last - cell.row) - top
            least = max(cell.widget.minimumSizeHint().height(), cell.widget.minimumHeight())
            deficit = least - spanned
            if deficit > 0:
                rows[last].control += deficit
        return rows

    def _total_height(self, rows: list[RowMetrics]) -> int:
        if not rows:
            return 0
        return sum(r.height for r in rows) + theme.current().row_gap * (len(rows) - 1)

    def _row_tops(self, rows: list[RowMetrics], top: int) -> list[int]:
        gap = theme.current().row_gap
        tops = []
        y = top
        for row in rows:
            tops.append(y)
            y += row.height + gap
        return tops

    # ------------------------------------------------------------------ placing
    def _place(self, rect: QRect) -> None:
        rows = self._measure(rect.width())
        if not rows:
            return
        needed = self._total_height(rows)
        extra = rect.height() - needed
        stretch_rows = {c.row + c.rowspan - 1 for c in self._visible_cells() if c.stretch}
        if extra > 0 and stretch_rows:
            rows[max(stretch_rows)].control += extra
        widths = self._column_widths(rect.width())
        tops = self._row_tops(rows, rect.top())
        for cell in self._visible_cells():
            offset, w = self._cell_span(widths, cell)
            x = rect.left() + offset
            row = rows[cell.row]
            last = min(cell.row + cell.rowspan - 1, len(rows) - 1)
            bottom = tops[last] + rows[last].height
            if cell.label is not None:
                label_h = min(row.label_band, self._height_of(cell.label, w))
                label_y = tops[cell.row] + row.label_band - label_h
                cell.label.setGeometry(QRect(x, label_y, w, label_h))
            if cell.band == BAND_BOTH and cell.label is None:
                y = tops[cell.row]
            else:
                y = tops[cell.row] + row.label_band + row.gap
            available = bottom - y
            policy = cell.widget.sizePolicy().verticalPolicy()
            fixed = policy in (QSizePolicy.Fixed, QSizePolicy.Maximum) and not cell.stretch
            h = min(available, self._height_of(cell.widget, w)) if fixed else available
            cell.widget.setGeometry(QRect(x, y, w, max(0, h)))
