"""ModelTable: the Download Center's models as a sortable table.

Six columns (Model, Network, Model Type, Maintainer / Repository, License, Status) over one
item model. There is no widget per row or per cell: the rows are plain data (``TableRow``), a
sort or a filter hands the view a new list of them, and the view keeps its scroll position and
its current row across the change.

What is ticked is not kept here. The page owns a set of entry keys and the model reads and
writes that set, so a tick survives a sort, a filter and a search, also for a row the filter
hides at the moment.

Tags: the network, the license and the status of a row
are small rounded labels the delegate paints, each holding its word, so the colour is never the
only carrier of the meaning. The colours come from a fixed table of hues, set against the
surface of the theme in use so the contrast holds in every theme. A tag never leaves its
column: the word inside it is cut with an ellipsis and the tooltip has it whole.

The maintainer of a row whose files live on an outside repository is a link: the theme's link
colour, underlined under the pointer, a pointing hand. A click on it asks for the page
(``link_clicked``) and does not tick the row.

The table also answers the calls of a list widget (``count``, ``item``,
``visualItemRect``, ``itemAt``, ``setCurrentRow`` and an item with ``text``, ``flags``,
``checkState``, ``setCheckState``, ``data`` and ``toolTip``), so the page can address
a row as a list item.

A click anywhere else on a row ticks it, once per click. The keyboard: the arrows move the
current row, Space ticks it, Enter asks for View Details, the Menu key opens the row's menu.

The hover preview is Qt's own tooltip, shown for the whole row: it stays where it appeared
while the pointer moves inside the row and goes when the pointer leaves it. A cell with
something of its own to say (a text that does not fit, the note of a missing license) shows
that instead when the pointer rests on it.
"""
from __future__ import annotations

import html
import math
import os
from collections import OrderedDict
from dataclasses import dataclass, field

from PySide6.QtCore import QAbstractTableModel, QEvent, QModelIndex, QPoint, QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush, QColor, QContextMenuEvent, QFont, QImage, QPainter, QPainterPath, QPalette, QPen, QPixmap, QRegion,
)
from PySide6.QtWidgets import (
    QAbstractItemView, QHeaderView, QStyle, QStyledItemDelegate, QStyleOptionViewItem, QToolTip, QTreeView, QWidget,
)

from uvr6.ui import pixel_snap, theme
from uvr6.ui.widgets.family_delegate import FAMILY_ROLE

COL_MODEL, COL_NETWORK, COL_TYPE, COL_MAINTAINER, COL_LICENSE, COL_STATUS = range(6)
COLUMN_COUNT = 6
# every column sorts by its header: the five texts alphabetically, Status by what can be done (the
# page's ``status_rank``: what can be downloaded, then what is installed, then what is not available)
SORTABLE_COLUMNS = (COL_MODEL, COL_NETWORK, COL_TYPE, COL_MAINTAINER, COL_LICENSE, COL_STATUS)
# how the width left of the License and Status columns is shared (those two are as wide as their tags)
COLUMN_WEIGHTS = (0.40, 0.22, 0.17, 0.21)
MODEL_LEAST = 0.29         # the least of the four text columns' room the Model column keeps when the others get all they need
MODEL_SHARE = 0.42         # past this share the Model column passes part of its spare room to the maintainer
STATUS_SHARE = 0.22        # the most of the table the Status column may take
LICENSE_SHARE = 0.20       # the most of the table the License column may take

TAG_ROLE = Qt.UserRole + 20         # the kind of tag a cell is painted as (a TAG_ name), None for plain text
LINK_ROLE = Qt.UserRole + 21        # the address a cell links to, "" for a cell that is no link

# --- the tags ------------------------------------------------------------------------------------
TAG_AVAILABLE = "available"         # Status: can be downloaded (green)
TAG_INSTALLED = "installed"         # Status: the files are here (blue)
TAG_DOWNLOAD = "download"           # Status: ticked for download (the theme's accent)
TAG_UNAVAILABLE = "unavailable"     # Status: nothing to download (red)
TAG_SIGN_IN = "sign-in"             # Status: its publisher asks for a sign-in, the user gets it from its page (violet)
TAG_NETWORK = "network"             # Network: gray, the tone of the family beside a name in the model lists
TAG_NO_LICENSE = "no-license"       # License: none on record, "N/A" (red)
TAG_LICENSE_OTHER = "license"       # License: a name outside the table below (neutral)
# One tag per common license, by its name as the catalog writes it. The permissive ones are greens,
# the copyleft one blue, and the non commercial ones ambers: informative, never an alarm, and never
# a colour that reads as "more open" than a permissive license.
LICENSE_TAGS = {
    "MIT": "license-mit",
    "Apache-2.0": "license-apache",
    "GPL-3.0": "license-gpl",
    "CC BY 4.0": "license-cc-by",
    "CC BY-NC 4.0": "license-cc-by-nc",
    "CC BY-NC-SA 4.0": "license-cc-by-nc-sa",
}
# the hue of every coloured tag, the same in every theme and every run. The tag's surface and its
# text are worked out from the hue and the theme (``tag_colors``)
TAG_HUES = {
    TAG_AVAILABLE: "#2f9e5c",
    TAG_INSTALLED: "#3d82c6",
    TAG_UNAVAILABLE: "#d14b4b",
    TAG_SIGN_IN: "#7f6bd0",
    TAG_NO_LICENSE: "#d14b4b",
    "license-mit": "#2f9e7a",
    "license-apache": "#2a9aa6",
    "license-gpl": "#5a7fd4",
    "license-cc-by": "#7d9b35",
    "license-cc-by-nc": "#c08a2a",
    "license-cc-by-nc-sa": "#c4733a",
}
NEUTRAL_TAGS = (TAG_NETWORK, TAG_LICENSE_OTHER)
TAG_CONTRAST = 4.5          # the least contrast of a tag's word on its own surface


def license_tag(name: str) -> str:
    """The tag of a license name: its own for the common ones, the neutral one for any other
    name, the red "N/A" one for no name at all."""
    name = (name or "").strip()
    if not name:
        return TAG_NO_LICENSE
    return LICENSE_TAGS.get(name, TAG_LICENSE_OTHER)


def _mix(a: str, b: str, share: float) -> str:
    """``share`` of colour ``a`` over colour ``b``."""
    ca, cb = QColor(a), QColor(b)
    return QColor(round(ca.red() * share + cb.red() * (1 - share)), round(ca.green() * share + cb.green() * (1 - share)),
                  round(ca.blue() * share + cb.blue() * (1 - share))).name()


_tag_cache: dict = {}


def tag_colors(kind: str, t=None) -> tuple:
    """(surface, text) of a tag in theme ``t`` (the current one by default). The surface is the
    tag's hue thinned into the list's own surface. The text is the hue, moved towards the theme's
    text until it stands at TAG_CONTRAST on that surface. The gray tags take the theme's dim text."""
    t = t if t is not None else theme.current()
    hue = t.accent if kind == TAG_DOWNLOAD else TAG_HUES.get(kind)
    key = (kind, hue, t.bg_raised, t.text, t.text_dim, t.is_dark)
    found = _tag_cache.get(key)
    if found is not None:
        return found
    if hue is None:
        found = (_mix(t.text, t.bg_raised, 0.10), t.text_dim)
    else:
        surface = _mix(hue, t.bg_raised, 0.24 if t.is_dark else 0.16)
        text = hue
        for step in range(1, 11):
            if theme.contrast_ratio(text, surface) >= TAG_CONTRAST:
                break
            text = _mix(t.text, hue, step / 10)
        found = (surface, text)
    _tag_cache[key] = found
    return found


# the flags and the roles are asked for every cell at every layout and paint: worked out once
_NO_FLAGS = Qt.NoItemFlags
_ROW_FLAGS = Qt.ItemIsEnabled | Qt.ItemNeverHasChildren
_TICK_FLAGS = _ROW_FLAGS | Qt.ItemIsUserCheckable
_DISPLAY, _CHECK, _TIP, _KEY, _COLOR = (int(Qt.DisplayRole), int(Qt.CheckStateRole), int(Qt.ToolTipRole), int(Qt.UserRole),
                                        int(Qt.ForegroundRole))
_FAMILY = int(FAMILY_ROLE)
_ACCESSIBLE_TEXT = int(Qt.AccessibleTextRole)
_TAG = int(TAG_ROLE)
_LINK = int(LINK_ROLE)
_ROLES = (_DISPLAY, _CHECK, _TIP, _KEY, _COLOR, _FAMILY, _ACCESSIBLE_TEXT, _TAG, _LINK)


@dataclass
class TableRow:
    """One model as the table shows it."""

    key: str
    cells: tuple                    # the texts of the five columns before Status
    installed: bool = False
    available: bool = True          # False: the catalog has nothing to download for it ("Not available")
    preview: str = ""               # the hover text, plain lines
    preview_html: str = ""          # the same as the tooltip shows it (it wraps)
    tag: str = ""                   # the family beside the name
    legacy_text: str = ""           # the row as a list item's text: the name, "(installed)" after it
    dim: tuple = ()                 # the columns whose plain text is a stand in ("N/A")
    license_tag: str = TAG_NO_LICENSE   # the tag of the License cell (``license_tag``)
    link: str = ""                  # the page of the maintainer's repository when it is an outside one
    tips: dict = field(default_factory=dict)    # column -> what that cell itself has to say on hover
    gated: bool = False             # its publisher asks for a sign-in: grayed out, a click shows how to get it


class ModelTableModel(QAbstractTableModel):
    """The rows of the table. ``ticked`` is the page's own set of entry keys."""

    ticks_changed = Signal()

    def __init__(self, ticked: set, parent=None):
        super().__init__(parent)
        self.ticked = ticked
        self.rows: list[TableRow] = []
        self.placeholder = ""
        self.headers: list[str] = [""] * COLUMN_COUNT
        self.short_headers: dict[int, str] = {}     # column -> the label shown while the full one does not fit
        self.shortened: set = set()                 # the columns showing their short label now
        self.status_installed = "Installed"
        self.status_ticked = "Download"
        self.status_open = "Available"
        self.status_unavailable = "Not available"
        self.status_sign_in = "Sign in"
        self.header_tip = None          # callable(section) -> the tooltip of a column header
        self._row_of: dict[str, int] = {}

    # --- filling ---------------------------------------------------------------------------------
    def set_rows(self, rows: list, placeholder: str = "") -> None:
        self.beginResetModel()
        self.rows = list(rows)
        self.placeholder = placeholder if not self.rows else ""
        self._row_of = {row.key: i for i, row in enumerate(self.rows)}
        self.endResetModel()

    def set_labels(self, headers: list, installed: str, ticked: str, available: str, unavailable: str = "Not available",
                   sign_in: str = "Sign in") -> None:
        self.headers = list(headers)
        self.status_installed, self.status_ticked, self.status_open = installed, ticked, available
        self.status_unavailable = unavailable
        self.status_sign_in = sign_in
        self.headerDataChanged.emit(Qt.Horizontal, 0, COLUMN_COUNT - 1)

    def is_placeholder(self) -> bool:
        return not self.rows and bool(self.placeholder)

    def row_of(self, key) -> int:
        return self._row_of.get(key, -1)

    def row_at(self, row: int) -> TableRow | None:
        return self.rows[row] if 0 <= row < len(self.rows) else None

    # --- ticks -----------------------------------------------------------------------------------
    def can_tick(self, row: int) -> bool:
        found = self.row_at(row)
        return found is not None and not found.installed and found.available

    def is_ticked(self, row: int) -> bool:
        return self.can_tick(row) and self.rows[row].key in self.ticked

    def set_ticked(self, row: int, on: bool) -> bool:
        if not self.can_tick(row):
            return False
        key = self.rows[row].key
        if (key in self.ticked) == bool(on):
            return True
        if on:
            self.ticked.add(key)
        else:
            self.ticked.discard(key)
        self.dataChanged.emit(self.index(row, 0), self.index(row, COLUMN_COUNT - 1))
        self.ticks_changed.emit()
        return True

    def toggle(self, row: int) -> bool:
        return self.set_ticked(row, not self.is_ticked(row))

    def is_gated(self, row: int) -> bool:
        """A row whose model its publisher keeps behind a sign-in, and that is not installed: a click
        or Space on it shows how to get it."""
        found = self.row_at(row)
        return found is not None and found.gated and not found.installed

    def status_tag(self, row: TableRow) -> str:
        """The state of a row, as the name of its Status tag."""
        if row.installed:
            return TAG_INSTALLED
        if row.gated:
            return TAG_SIGN_IN
        if not row.available:
            return TAG_UNAVAILABLE
        return TAG_DOWNLOAD if row.key in self.ticked else TAG_AVAILABLE

    def status_text(self, row: TableRow) -> str:
        return {TAG_INSTALLED: self.status_installed, TAG_UNAVAILABLE: self.status_unavailable, TAG_SIGN_IN: self.status_sign_in,
                TAG_DOWNLOAD: self.status_ticked, TAG_AVAILABLE: self.status_open}[self.status_tag(row)]

    def tag_of(self, row: TableRow, column: int) -> str | None:
        """The tag a cell is painted as, None for a cell of plain text."""
        if column == COL_STATUS:
            return self.status_tag(row)
        if column == COL_LICENSE:
            return row.license_tag
        if column == COL_NETWORK and row.cells[COL_NETWORK]:
            return TAG_NETWORK
        return None

    # --- the item model --------------------------------------------------------------------------
    def rowCount(self, parent=QModelIndex()) -> int:  # noqa: N802
        if parent.isValid():
            return 0
        return len(self.rows) if self.rows else (1 if self.placeholder else 0)

    def columnCount(self, parent=QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else COLUMN_COUNT

    def flags(self, index):
        if not self.rows or not index.isValid():
            return _NO_FLAGS
        if index.column() == COL_MODEL:
            row = self.rows[index.row()]
            if not row.installed and row.available:
                return _TICK_FLAGS
        return _ROW_FLAGS

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        role = int(role)
        if role not in _ROLES:
            return None             # the font, the size, the decoration and the rest: the view's own
        column = index.column()
        if not self.rows:
            if column == COL_MODEL and role in (_DISPLAY, _ACCESSIBLE_TEXT):
                return self.placeholder
            if role == _COLOR:
                return QBrush(QColor(theme.current().text_faint))
            return None
        row = self.rows[index.row()]
        if role in (_DISPLAY, _ACCESSIBLE_TEXT):
            # what a screen reader is told of a cell is its word, tag or not
            if column == COL_MODEL and role == _DISPLAY:
                from uvr6.models.families import shown_name

                return shown_name(row.cells[column])     # the Network column says "Demucs v4"
            return self.status_text(row) if column == COL_STATUS else row.cells[column]
        if role == _CHECK:
            if column != COL_MODEL or row.installed or not row.available:
                return None
            return Qt.Checked if row.key in self.ticked else Qt.Unchecked
        if role == _TIP:
            if column in row.tips:
                return row.tips[column]
            if column == COL_MODEL:
                return row.preview_html
            return self.status_text(row) if column == COL_STATUS else row.cells[column]
        if role == _KEY:
            return row.key
        if role == _FAMILY:
            return row.tag
        if role == _TAG:
            return self.tag_of(row, column)
        if role == _LINK:
            return row.link if column == COL_MAINTAINER else ""
        if role == _COLOR:
            if row.installed or row.gated:
                # an installed model and one behind a sign-in are grayed out (the second can't be ticked)
                return QBrush(QColor(theme.current().text_faint))
            if column in row.dim:
                return QBrush(QColor(theme.current().text_dim))
            return None
        return None

    def setData(self, index, value, role=Qt.EditRole) -> bool:  # noqa: N802
        if role != Qt.CheckStateRole or not index.isValid():
            return False
        return self.set_ticked(index.row(), Qt.CheckState(value) == Qt.Checked)

    def set_shortened(self, column: int, short: bool) -> None:
        """Show the column's short label (or its full one again). The tooltip keeps the full one."""
        if short == (column in self.shortened) or not self.short_headers.get(column):
            return
        if short:
            self.shortened.add(column)
        else:
            self.shortened.discard(column)
        self.headerDataChanged.emit(Qt.Horizontal, column, column)

    def headerData(self, section, orientation, role=Qt.DisplayRole):  # noqa: N802
        if orientation != Qt.Horizontal or not 0 <= section < COLUMN_COUNT:
            return None
        if role == Qt.DisplayRole:
            if section in self.shortened and self.short_headers.get(section):
                return self.short_headers[section]
            return self.headers[section]
        if role == Qt.ToolTipRole:
            return self.header_tip(section) if self.header_tip is not None else self.headers[section]
        if role == Qt.TextAlignmentRole:
            return int(Qt.AlignLeft | Qt.AlignVCenter)
        return None


class RowItem:
    """A row, addressed as a list item. It follows its model through a sort: it is
    the row of its entry key, wherever that row stands now."""

    def __init__(self, table: "ModelTable", key):
        self._table = table
        self.key = key

    def row(self) -> int:
        model = self._table.rows_model
        if self.key is None:
            return 0 if model.is_placeholder() else -1
        return model.row_of(self.key)

    def _index(self) -> QModelIndex:
        row = self.row()
        return self._table.rows_model.index(row, COL_MODEL) if row >= 0 else QModelIndex()

    def text(self) -> str:
        model = self._table.rows_model
        if self.key is None:
            return model.placeholder
        found = model.row_at(self.row())
        return found.legacy_text if found is not None else ""

    def flags(self):
        index = self._index()
        if not index.isValid():
            return Qt.NoItemFlags
        flags = self._table.rows_model.flags(index)
        if flags == _TICK_FLAGS:
            return Qt.ItemIsEnabled | Qt.ItemIsUserCheckable
        return Qt.ItemIsEnabled if flags == _ROW_FLAGS else Qt.NoItemFlags

    def checkState(self):  # noqa: N802
        return Qt.Checked if self._table.rows_model.is_ticked(self.row()) else Qt.Unchecked

    def setCheckState(self, state) -> None:  # noqa: N802
        self._table.rows_model.set_ticked(self.row(), Qt.CheckState(state) == Qt.Checked)

    def data(self, role):
        index = self._index()
        return self._table.rows_model.data(index, role) if index.isValid() else None

    def toolTip(self) -> str:  # noqa: N802
        found = self._table.rows_model.row_at(self.row()) if self.key is not None else None
        return found.preview if found is not None else ""

    def __eq__(self, other) -> bool:
        return isinstance(other, RowItem) and other._table is self._table and other.key == self.key

    def __hash__(self) -> int:
        return hash((id(self._table), self.key))


class ModelTableDelegate(QStyledItemDelegate):
    """Paints a cell with the style (so the theme's sheet decides the look), a tag or a link where
    the cell is one, ticks a row on a click anywhere on it, and shows the hover preview."""

    def __init__(self, table: "ModelTable"):
        super().__init__(table)
        self.table = table
        self._boxes: dict = {}          # the smooth tick boxes, by state and size (_smooth_box)
        self._tip_key = None        # the row the tooltip on screen belongs to
        self._tip_text = ""

    # --- geometry --------------------------------------------------------------------------------
    @staticmethod
    def cell_margin() -> int:
        """The room left and right of a cell's content: the padding the sheet gives a row's text."""
        return theme.pixel(8)

    @staticmethod
    def tag_padding() -> int:
        """The room left and right of the word inside a tag."""
        return theme.pixel(7)

    def tag_full_width(self, text: str, metrics) -> int:
        """The width of a tag that shows all of its word. Two pixels more than the word measures:
        on Windows the drawn word can be a fraction of a pixel wider than its whole number
        advance, and a tag made exactly that wide would have its word cut to an ellipsis."""
        return metrics.horizontalAdvance(text) + 2 * self.tag_padding() + 2

    def tag_rect(self, cell: QRect, text: str, metrics) -> QRect:
        """Where the tag of a cell sits: at the cell's left, as wide as its word and never wider
        than the cell allows, a little taller than the text and centred in the row."""
        margin = self.cell_margin()
        room = max(0, cell.width() - 2 * margin)
        width = min(room, self.tag_full_width(text, metrics))
        height = min(cell.height() - 2, metrics.height() + theme.pixel(4))
        return QRect(cell.left() + margin, cell.top() + (cell.height() - height) // 2, width, height)

    def link_rect(self, cell: QRect, text: str, metrics) -> QRect:
        """The part of a link cell that is the link: its words, the row high."""
        margin = self.cell_margin()
        room = max(0, cell.width() - 2 * margin)
        return QRect(cell.left() + margin, cell.top(), min(room, metrics.horizontalAdvance(text)), cell.height())

    def link_at(self, index: QModelIndex, pos: QPoint) -> str:
        """The address of the link under ``pos`` (in the viewport), "" when there is none there."""
        if not index.isValid() or index.column() != COL_MAINTAINER:
            return ""
        link = index.data(LINK_ROLE) or ""
        if not link:
            return ""
        text = index.data(Qt.DisplayRole) or ""
        return link if self.link_rect(self.table.visualRect(index), text, self.table.fontMetrics()).contains(pos) else ""

    # --- painting --------------------------------------------------------------------------------
    def _box_room(self, option: QStyleOptionViewItem, style) -> int:
        """How far the tick box moves the name of a row: a row without a box (installed, or nothing
        to download) sets its name in by as much, so every name of the column starts on one line."""
        probe = QStyleOptionViewItem(option)
        probe.text = "x"
        probe.features = (probe.features | QStyleOptionViewItem.HasDisplay) & ~QStyleOptionViewItem.HasCheckIndicator
        plain = style.subElementRect(QStyle.SE_ItemViewItemText, probe, option.widget).left()
        probe.features |= QStyleOptionViewItem.HasCheckIndicator
        probe.checkState = Qt.Unchecked
        boxed = style.subElementRect(QStyle.SE_ItemViewItemText, probe, option.widget).left()
        return max(0, boxed - plain)

    def _panel(self, painter: QPainter, opt: QStyleOptionViewItem, index: QModelIndex) -> None:
        """The cell's own background (the hover of its row), without any text."""
        style = opt.widget.style() if opt.widget is not None else None
        if style is None:
            return
        full = QStyleOptionViewItem(opt)
        self.initStyleOption(full, index)
        full.text = ""
        full.features &= ~QStyleOptionViewItem.HasCheckIndicator
        style.drawPrimitive(QStyle.PE_PanelItemViewItem, full, painter, opt.widget)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        table = self.table
        if table._learning:
            # the table only asks Qt what state the row is in (hover, enabled, active): the row itself
            # is drawn from its picture (ModelTable.drawRow)
            if table._seen_state is None:
                table._seen_state = option.state
            return
        opt = QStyleOptionViewItem(option)
        opt.state &= ~QStyle.State_HasFocus          # the table frames the whole current row itself
        model = self.table.rows_model
        row = model.row_at(index.row())
        column = index.column()
        if row is None:
            super().paint(painter, opt, index)
            return
        kind = model.tag_of(row, column)
        if kind is not None:
            self._panel(painter, opt, index)
            self._paint_tag(painter, opt, index.data(Qt.DisplayRole) or "", kind,
                            faded=(row.installed or row.gated) and column != COL_STATUS)
            return
        if column == COL_MAINTAINER and row.link:
            self._panel(painter, opt, index)
            self._paint_link(painter, opt, index, row)
            return
        if column == COL_MODEL and not model.can_tick(index.row()):
            style = opt.widget.style() if opt.widget is not None else None
            if style is not None:
                self._panel(painter, opt, index)
                opt.rect.setLeft(opt.rect.left() + self._box_room(opt, style))
        elif column == COL_MODEL and self._smooth_box(painter, opt, index):
            return
        super().paint(painter, opt, index)

    # --- the tick box, smooth where the display scale is not whole ---------------------------------
    # At a fractional display scale the style's own one pixel outline is stretched and looks
    # thinner and dimmer than the check boxes of the same page. Those are drawn by
    # uvr6.ui.smooth_edges: at four times the size, averaged down, on whole screen pixels. The
    # table's box is drawn the same way, from the same stylesheet rule (QTreeView::indicator), in
    # its place and at its size.
    def _smooth_box(self, painter: QPainter, opt: QStyleOptionViewItem, index: QModelIndex) -> bool:
        """Paint a cell that has a tick box with the box drawn smooth. False (nothing painted) at a
        whole display scale, with smooth edges off, or for a cell without a box."""
        from uvr6.ui import smooth_edges

        style = opt.widget.style() if opt.widget is not None else None
        device = painter.deviceTransform()
        scale = device.m11()
        if (style is None or not smooth_edges.enabled() or not smooth_edges.fractional(scale) or device.isRotating()
                or abs(scale - device.m22()) > 1e-6):
            return False
        full = QStyleOptionViewItem(opt)
        self.initStyleOption(full, index)
        if not (full.features & QStyleOptionViewItem.HasCheckIndicator):
            return False
        box = style.subElementRect(QStyle.SE_ItemViewItemCheckIndicator, full, opt.widget)
        if box.width() < 4 or box.height() < 4:
            return False
        inverse, ok = device.inverted()
        if not ok:
            return False
        w, h = max(1, round(box.width() * scale)), max(1, round(box.height() * scale))
        state = full.state & ~QStyle.State_HasFocus
        if full.checkState == Qt.Checked:
            state |= QStyle.State_On
        elif full.checkState == Qt.PartiallyChecked:
            state |= QStyle.State_NoChange
        else:
            state |= QStyle.State_Off
        key = (int(state.value), box.width(), box.height(), w, h)
        picture = self._boxes.get(key)
        if picture is None:
            picture = self._box_picture(style, full, box, state, w, h)
            if picture is None:
                return False
            if len(self._boxes) > 64:
                self._boxes.clear()
            self._boxes[key] = picture
        around = QRegion(box.adjusted(-1, -1, 1, 1))
        # the cell's own ground under the box, then the box on whole screen pixels
        painter.save()
        painter.setClipRegion(around, Qt.IntersectClip)
        self._panel(painter, opt, index)
        corner = device.map(QPointF(box.topLeft()))
        painter.setWorldTransform(inverse * painter.worldTransform())
        painter.drawImage(QPoint(round(corner.x()), round(corner.y())), picture)
        painter.restore()
        # everything else of the cell as the style paints it, the style's own box left out
        painter.save()
        painter.setClipRegion(QRegion(opt.rect).subtracted(around), Qt.IntersectClip)
        QStyledItemDelegate.paint(self, painter, opt, index)
        painter.restore()
        return True

    def _box_picture(self, style, full: QStyleOptionViewItem, box: QRect, state, w: int, h: int):
        """The tick box as the stylesheet draws it, at smooth_edges.SUPER times, averaged down to
        ``w`` by ``h`` screen pixels."""
        from uvr6.ui import smooth_edges

        big = QImage(box.width() * smooth_edges.SUPER, box.height() * smooth_edges.SUPER, QImage.Format_ARGB32_Premultiplied)
        if big.isNull():
            return None
        big.setDevicePixelRatio(smooth_edges.SUPER)
        big.fill(Qt.transparent)
        option = QStyleOptionViewItem(full)
        option.rect = QRect(0, 0, box.width(), box.height())
        option.state = state
        brush = QPainter(big)
        if not brush.isActive():
            return None
        try:
            style.drawPrimitive(QStyle.PE_IndicatorItemViewItemCheck, option, brush, full.widget)
        finally:
            brush.end()
        big.setDevicePixelRatio(1.0)
        return big.scaled(w, h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)

    def _paint_tag(self, painter: QPainter, opt: QStyleOptionViewItem, text: str, kind: str, faded: bool = False) -> None:
        if not text:
            return
        metrics = opt.fontMetrics
        rect = self.tag_rect(opt.rect, text, metrics)
        if rect.width() <= 0:
            return
        surface, color = tag_colors(kind)
        painter.save()
        if faded or not (opt.state & QStyle.State_Enabled):
            painter.setOpacity(0.55)        # an installed row, a table that waits for a download
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(surface))
        radius = theme.pixel(4)
        # its edges on whole device pixels at any display scale (pixel_snap), so a tag's surface
        # ends as cleanly at 125 % as at 100 %
        painter.drawRoundedRect(pixel_snap.snap_rect(painter, rect), radius, radius)
        painter.setPen(QColor(color))
        painter.setFont(opt.font)
        inner = rect.adjusted(self.tag_padding(), 0, -self.tag_padding(), 0)
        # a tag that has its full width shows its word as it is: the word is only cut when the
        # column is too narrow for it
        shown = text if rect.width() >= self.tag_full_width(text, metrics) else metrics.elidedText(text, Qt.ElideRight, inner.width())
        painter.drawText(inner, int(Qt.AlignLeft | Qt.AlignVCenter | Qt.TextSingleLine), shown)
        painter.restore()

    def _paint_link(self, painter: QPainter, opt: QStyleOptionViewItem, index: QModelIndex, row: TableRow) -> None:
        t = theme.current()
        text = row.cells[COL_MAINTAINER]
        metrics = opt.fontMetrics
        rect = self.link_rect(opt.rect, text, metrics)
        hot = self.table.hot_link() == row.key and bool(opt.state & QStyle.State_Enabled)
        font = QFont(opt.font)
        font.setUnderline(hot)
        painter.save()
        if row.installed or row.gated or not (opt.state & QStyle.State_Enabled):
            painter.setOpacity(0.55)
        painter.setFont(font)
        painter.setPen(QColor(t.accent_bright if hot else t.accent))
        # a link that has the room of its words is drawn as it is (the same one pixel as the tags:
        # cut only when the column is too narrow for it)
        whole = rect.width() >= metrics.horizontalAdvance(text)
        shown = text if whole else metrics.elidedText(text, Qt.ElideRight, rect.width())
        flags = int(Qt.AlignLeft | Qt.AlignVCenter | Qt.TextSingleLine)
        if whole:
            flags |= int(Qt.TextDontClip)
        painter.drawText(rect, flags, shown)
        painter.restore()

    # --- the mouse -------------------------------------------------------------------------------
    def editorEvent(self, event, model, option: QStyleOptionViewItem, index: QModelIndex) -> bool:  # noqa: N802
        """A left click on a link asks for its page and ticks nothing. A left click anywhere else
        on a row that can be ticked flips its tick, once: on the release. The press is left to the
        view, which makes the row the current one."""
        if event.type() not in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease, QEvent.MouseButtonDblClick):
            return False
        if event.button() != Qt.LeftButton or not (option.state & QStyle.State_Enabled):
            return False
        if self.link_at(index, event.position().toPoint()):
            if event.type() == QEvent.MouseButtonRelease:
                self.table.link_clicked.emit(index.data(Qt.UserRole))
            return event.type() != QEvent.MouseButtonPress
        if self.table.rows_model.is_gated(index.row()):
            # nothing to tick: the click shows how to get the model, once, on the release
            if event.type() == QEvent.MouseButtonRelease:
                self.table.gated_clicked.emit(index.data(Qt.UserRole))
                return True
            return event.type() == QEvent.MouseButtonDblClick
        if not self.table.rows_model.can_tick(index.row()):
            return False
        if event.type() == QEvent.MouseButtonDblClick:
            return True         # the two releases of a double click are the two clicks, nothing more
        if event.type() != QEvent.MouseButtonRelease:
            return False
        return self.table.rows_model.toggle(index.row())

    # --- the hover preview -----------------------------------------------------------------------
    def is_elided(self, option: QStyleOptionViewItem, index: QModelIndex) -> bool:
        """True when the cell's text does not fit its column."""
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        if not opt.text:
            return False
        width = opt.fontMetrics.horizontalAdvance(opt.text)
        if index.data(TAG_ROLE) is not None:
            return self.tag_full_width(opt.text, opt.fontMetrics) > opt.rect.width() - 2 * self.cell_margin()
        if index.data(LINK_ROLE):
            return width > opt.rect.width() - 2 * self.cell_margin()
        style = opt.widget.style() if opt.widget is not None else None
        if style is None:
            return False
        room = style.subElementRect(QStyle.SE_ItemViewItemText, opt, opt.widget).width()
        if index.column() == COL_MODEL and not (opt.features & QStyleOptionViewItem.HasCheckIndicator):
            room -= self._box_room(opt, style)
        margin = style.pixelMetric(QStyle.PM_FocusFrameHMargin, opt, opt.widget) + 1
        return width > room - 2 * margin

    def own_tip(self, option: QStyleOptionViewItem, index: QModelIndex) -> str:
        """What a cell itself has to say: its note when it has one (a missing license says which
        kind of missing), its whole text when the column cut it, else nothing."""
        row = self.table.rows_model.row_at(index.row()) if index.isValid() else None
        if row is None:
            return ""
        column = index.column()
        text = index.data(Qt.DisplayRole) or ""
        elided = self.is_elided(option, index)
        if column in row.tips:
            note = row.tips[column]
            if not (elided and text):
                return note
            # a note already in paragraphs (one that wraps) is not escaped again
            return "<p>" + html.escape(text) + "</p>" + (note if note.startswith("<p>") else "<p>" + html.escape(note) + "</p>")
        if column == COL_MODEL:
            return ""
        return text if elided else ""

    def tip_text(self, option: QStyleOptionViewItem, index: QModelIndex) -> str:
        """What resting on a cell shows: the model's preview on its name (led by the whole name when
        the column cut it), what any other cell has of its own to say (``own_tip``), else nothing."""
        row = self.table.rows_model.row_at(index.row()) if index.isValid() else None
        if row is None:
            return ""
        if index.column() != COL_MODEL:
            return self.own_tip(option, index)
        text = index.data(Qt.DisplayRole) or ""
        preview = row.preview_html
        if text and self.is_elided(option, index):
            return "<p>" + html.escape(text) + "</p>" + preview
        return preview

    def helpEvent(self, event, view, option: QStyleOptionViewItem, index: QModelIndex) -> bool:  # noqa: N802
        if event.type() != QEvent.ToolTip:
            return super().helpEvent(event, view, option, index)
        key = index.data(Qt.UserRole) if index.isValid() else None
        text = self.tip_text(option, index)
        showing = QToolTip.isVisible() and QToolTip.text() == self._tip_text and key is not None and key == self._tip_key
        if showing and (not text or text == self._tip_text):
            return True         # the same row and nothing new to say: the tip stays as it is, where it is
        if not text:
            self._tip_key, self._tip_text = None, ""
            QToolTip.hideText()
            event.ignore()
            return False
        self._tip_key, self._tip_text = key, text
        # the row is the tip's area: it goes when the pointer leaves the row, not before
        QToolTip.showText(event.globalPos(), text, view.viewport(), self.table.row_rect(index.row()))
        return True


# Off unless UVR6_ROW_PICTURES=on: the pictures are not the direct paint pixel for pixel at
# every display scale (the tick of a ticked row can land a pixel off), so the table paints
# every row directly by default.
_ROW_PICTURES = os.environ.get("UVR6_ROW_PICTURES", "").strip().lower() == "on"


class _HeaderBacking(QWidget):
    """The heading band's colour in the thin strip between the band and the table's frame.

    The table's stylesheet gives it two pixels of padding inside its frame, and the header sits
    inside that padding, so the list's own ground would show around the band. This widget lies
    under the header, from the frame's inner edge down to the band's bottom line, and paints the
    band's colour and the band's bottom line there. The header, the rows and the columns keep
    their geometry."""

    def __init__(self, table: "ModelTable"):
        super().__init__(table)
        self.table = table
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.setFocusPolicy(Qt.NoFocus)
        self.lower()

    def place(self) -> None:
        header = self.table.header()
        if header is None or header.isHidden() or header.height() <= 0:
            self.hide()
            return
        self.setGeometry(0, 0, self.table.width(), header.geometry().bottom() + 1)
        self.lower()            # under the header, the rows and the scrollbar
        self.show()
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        from uvr6.ui import crisp_edges

        t = theme.current()
        table = self.table
        frame, line = QRectF(table.rect()), 1.0
        ratio = self.devicePixelRatioF()
        if crisp_edges.enabled() and crisp_edges.fractional(ratio):
            # the frame as crisp_edges draws it at this scale: on whole screen pixels, its line a whole count of them
            found = crisp_edges.device_frame(table, ratio)
            if found is not None:
                frame, line = found, max(1, round(ratio)) / ratio
        inside = frame.adjusted(line, line, -line, -line)
        radius = max(0.0, float(t.radius) - line)
        path = QPainterPath()
        path.addRoundedRect(inside, radius, radius)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillPath(path, QColor(t.bg))
        painter.setClipPath(path, Qt.IntersectClip)
        # the band's own bottom line, with the same share of each screen pixel row the header gives it
        painter.fillRect(QRectF(0.0, float(table.header().geometry().bottom()), float(self.width()), 1.0), QColor(t.border_soft))
        painter.end()
_NO_FOCUS = ~int(QStyle.State_HasFocus.value)


class ModelTable(QTreeView):
    """The table view. ``ticked`` is the page's set of ticked entry keys."""

    details_requested = Signal(object)      # the entry key of the current row (Enter)
    link_clicked = Signal(object)           # the entry key of the row whose maintainer link was clicked
    gated_clicked = Signal(object)          # the entry key of a row behind a sign-in that was clicked (or Space)

    def __init__(self, ticked: set, parent=None):
        super().__init__(parent)
        self.rows_model = ModelTableModel(ticked, self)
        self.setModel(self.rows_model)
        self.table_delegate = ModelTableDelegate(self)
        self.setItemDelegate(self.table_delegate)
        self._hot_link = None               # the entry key of the row whose link is under the pointer
        self._license_words: list = []      # the license names the catalog has: the License column fits the longest
        self._status_words: list = []       # the Status words in use
        self._fitting = False               # fit_columns is setting the widths (not the user)
        self._wants = None                  # what the Network, Model Type and maintainer columns need (cached)
        self._network_words: list = []      # the network names the catalog has: the Network column fits the longest tag
        self._type_words: list = []         # the model type of every entry of the catalog: the column fits the longest
        self._maintainer_words: list = []   # the maintainer of every entry: the column fits the one most rows name
        self._user_widths = False           # the user dragged a column edge: the widths are theirs now
        # row pictures (drawRow): a painted row is kept as a picture and drawn again with one blit
        self._row_pictures: OrderedDict = OrderedDict()
        self._row_bytes = 0
        self._learning = False              # Qt's drawRow runs only to tell the row's state
        self._rendering = False             # a row is being painted into its picture
        self._seen_state = None
        self._paint_facts_now = None        # the widths and the scale, read once per paint
        self.row_picture_hits = 0           # counters: pictures drawn again, pictures painted
        self.row_picture_misses = 0
        self.rows_model.modelReset.connect(self.clear_row_pictures)
        self.rows_model.layoutChanged.connect(self.clear_row_pictures)
        self.rows_model.headerDataChanged.connect(self.clear_row_pictures)
        self.rows_model.dataChanged.connect(self._forget_row_pictures)
        theme.notifier.changed.connect(self.clear_row_pictures)
        self._header_backing = _HeaderBacking(self)     # the band's colour out to the frame
        self.setRootIsDecorated(False)
        self.setItemsExpandable(False)
        self.setExpandsOnDoubleClick(False)
        self.setIndentation(0)
        self.setUniformRowHeights(True)
        self.setAllColumnsShowFocus(True)
        self.setSelectionMode(QAbstractItemView.NoSelection)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setTextElideMode(Qt.ElideRight)
        self.setMouseTracking(True)
        self.viewport().setAttribute(Qt.WA_Hover, True)
        header = self.header()
        header.setSectionsMovable(False)
        header.setSectionsClickable(True)
        header.setHighlightSections(False)
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(theme.pixel(24))
        # the edge of a header can be dragged to read a long name in full (and double clicked to fit
        # the column to its text). Until the user does, the columns share the viewport.
        header.setSectionResizeMode(QHeaderView.Interactive)
        header.sectionResized.connect(self._on_section_resized)
        header.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        header.setTextElideMode(Qt.ElideRight)                # a narrow column cuts its label with an ellipsis
        header.setSortIndicatorShown(True)
        header.setSortIndicator(-1, Qt.AscendingOrder)        # no column is sorted until one is clicked

    # --- filling ---------------------------------------------------------------------------------
    def set_rows(self, rows: list, placeholder: str = "") -> None:
        """Show ``rows`` (or one line of ``placeholder`` when there are none). The current row stays
        on its model and the table stays where it was scrolled."""
        current = self.current_key()
        bar = self.verticalScrollBar()
        scroll = bar.value()
        self.rows_model.set_rows(rows, placeholder)
        if self.rows_model.is_placeholder():
            self.setFirstColumnSpanned(0, QModelIndex(), True)      # the one line runs across the table
        row = self.rows_model.row_of(current) if current is not None else -1
        if row < 0 and self.hasFocus() and self.rows_model.rows:
            row = 0
        if row >= 0:
            self.setCurrentIndex(self.rows_model.index(row, COL_MODEL))
        if scroll:
            self.doItemsLayout()            # the range is right only once the rows are laid out
        bar.setValue(min(scroll, bar.maximum()))

    def set_labels(self, headers: list, installed: str, ticked: str, available: str, unavailable: str = "Not available",
                   sign_in: str = "Sign in") -> None:
        self.rows_model.set_labels(headers, installed, ticked, available, unavailable, sign_in)
        self._wants = None
        self.fit_columns()
        self.viewport().update()

    def set_short_label(self, column: int, label: str) -> None:
        """The label a column shows while its full one does not fit (the tooltip keeps the full one)."""
        self.rows_model.short_headers[column] = label
        self._wants = None
        self.fit_columns()

    def set_content_words(self, licenses: list, statuses: list, networks: list | None = None, kinds: list | None = None,
                          maintainers: list | None = None) -> None:
        """The words the License and the Status tags can hold with this catalog: those two columns
        are as wide as the longest of them (up to their share of the table). ``networks`` (the
        network names) and ``kinds`` (the model type of every entry) size the Network and the
        Model Type columns for the whole catalog, so a filter never moves the columns. ``maintainers``
        (the maintainer cell of every entry) does the same for that column."""
        self._license_words = [w for w in licenses if w]
        self._status_words = [w for w in statuses if w]
        self._network_words = sorted({w for w in networks or [] if w})
        self._type_words = [w for w in kinds or [] if w]
        self._maintainer_words = [w for w in maintainers or [] if w]
        self._wants = None
        self.fit_columns()

    # --- the list's calls ------------------------------------------------------------------------
    def count(self) -> int:
        return self.rows_model.rowCount()

    def item(self, row: int) -> RowItem | None:
        model = self.rows_model
        if model.is_placeholder():
            return RowItem(self, None) if row == 0 else None
        found = model.row_at(row)
        return RowItem(self, found.key) if found is not None else None

    def itemAt(self, pos: QPoint) -> RowItem | None:  # noqa: N802
        index = self.indexAt(pos)
        return self.item(index.row()) if index.isValid() else None

    def row_rect(self, row: int) -> QRect:
        """The whole row in the viewport, from its left edge to its right one."""
        rect = self.visualRect(self.rows_model.index(row, COL_MODEL))
        if not rect.isValid():
            return QRect()
        return QRect(0, rect.top(), self.viewport().width(), rect.height())

    def visualItemRect(self, item: RowItem) -> QRect:  # noqa: N802
        row = item.row() if item is not None else -1
        return self.row_rect(row) if row >= 0 else QRect()

    def currentRow(self) -> int:  # noqa: N802
        index = self.currentIndex()
        return index.row() if index.isValid() else -1

    def setCurrentRow(self, row: int) -> None:  # noqa: N802
        if 0 <= row < len(self.rows_model.rows):
            self.setCurrentIndex(self.rows_model.index(row, COL_MODEL))

    def currentItem(self) -> RowItem | None:  # noqa: N802
        return self.item(self.currentRow())

    def setCurrentItem(self, item: RowItem) -> None:  # noqa: N802
        if item is not None:
            self.setCurrentRow(item.row())

    def scrollToItem(self, item: RowItem) -> None:  # noqa: N802
        row = item.row() if item is not None else -1
        if row >= 0:
            self.scrollTo(self.rows_model.index(row, COL_MODEL))

    def current_key(self):
        """The entry key of the current row, None without one."""
        found = self.rows_model.row_at(self.currentRow())
        return found.key if found is not None else None

    # --- the columns -----------------------------------------------------------------------------
    def _tag_column_width(self, words: list, header: str) -> int:
        """The width of a column of tags: the longest word in its tag with the cell's margins, or
        the header's label when that is wider."""
        delegate = self.table_delegate
        metrics = self.fontMetrics()
        longest = max((metrics.horizontalAdvance(word) for word in words), default=0)
        tag = longest + 2 * delegate.tag_padding() + 2 * delegate.cell_margin() + 2
        label = self.header().fontMetrics().horizontalAdvance(header) + theme.pixel(22)
        return max(tag, label)

    def status_width(self) -> int:
        model = self.rows_model
        words = self._status_words or [model.status_installed, model.status_ticked, model.status_open]
        return self._tag_column_width(words, model.headers[COL_STATUS])

    def license_width(self) -> int:
        return self._tag_column_width(self._license_words + ["N/A"], self.rows_model.headers[COL_LICENSE])

    def _label_width(self, label: str) -> int:
        return self.header().fontMetrics().horizontalAdvance(label) + theme.pixel(22)

    def column_wants(self):
        """(network, model type, maintainer, maintainer with its short label): the widths at which
        the Network tags, every Model Type cell and the headers read in full. None
        while nothing is known of the catalog. Measured once per catalog and per set of labels."""
        model = self.rows_model
        networks = self._network_words or sorted({row.cells[COL_NETWORK] for row in model.rows})
        kinds = self._type_words or [row.cells[COL_TYPE] for row in model.rows]
        if not networks or not kinds:
            return None
        if self._wants is None:
            metrics = self.fontMetrics()
            network = self._tag_column_width(networks, model.headers[COL_NETWORK])
            room = 2 * self.table_delegate.cell_margin() + theme.pixel(14)     # a cell's margins and what the view keeps free
            # every model type reads in full, the longest too
            widest = max(metrics.horizontalAdvance(word) for word in kinds)
            kind = max(widest + room, self._label_width(model.headers[COL_TYPE]))
            # the maintainer most rows name (Original UVR) reads in full, a long repository name is cut
            names = sorted(metrics.horizontalAdvance(word) for word in self._maintainer_words)
            name = names[len(names) // 2] + room if names else 0
            full = max(name, self._label_width(model.headers[COL_MAINTAINER]))
            short = max(name, self._label_width(model.short_headers.get(COL_MAINTAINER) or model.headers[COL_MAINTAINER]))
            self._wants = (network, kind, full, min(full, short))
        return self._wants

    def fit_columns(self) -> None:
        """Share the viewport between the columns: Status and License as wide as their tags (up to
        their share). With room, Network is as wide as its widest tag, Model Type as its widest
        cell, the maintainer as its header (the short one when the full one does not fit), and
        Model takes what is left. Without that room the four share it by weight. The columns
        always add up to the viewport, so the table never scrolls sideways."""
        total = self.viewport().width()
        if total <= 0 or self._user_widths:
            return                          # widths the user set are left alone
        header = self.header()
        status = min(self.status_width(), int(total * STATUS_SHARE))
        license_ = min(self.license_width(), int(total * LICENSE_SHARE))
        rest = total - status - license_
        widths = None
        wants = self.column_wants()
        if wants is not None:
            network, kind, full, short = wants
            for maintainer in (full, short):
                model = rest - network - kind - maintainer
                if model < int(rest * MODEL_LEAST):
                    continue
                spare = model - int(rest * MODEL_SHARE)
                if spare > 0:               # a wide table: repository names get part of the spare room
                    model -= int(spare * 0.4)
                    maintainer += int(spare * 0.4)
                widths = [model, network, kind, rest - model - network - kind]
                break
        if widths is None:
            widths = [int(rest * weight) for weight in COLUMN_WEIGHTS[:-1]]
            widths.append(rest - sum(widths))
        self._fitting = True
        try:
            for column, width in enumerate(widths):
                header.resizeSection(column, width)
            header.resizeSection(COL_LICENSE, license_)
            header.resizeSection(COL_STATUS, status)
        finally:
            self._fitting = False
        self._sync_header_labels()

    def _sync_header_labels(self) -> None:
        """A column shows its short label exactly while its full one does not fit."""
        model = self.rows_model
        for column in list(model.short_headers):
            model.set_shortened(column, self.header().sectionSize(column) < self._label_width(model.headers[column]))

    def _on_section_resized(self, _column: int, _old: int, _new: int) -> None:
        """A column edge was dragged (or double clicked): from here on the widths are the user's,
        and the table scrolls sideways when they add up to more than it shows."""
        # every cell is drawn again at its new width: the tags and the cut names are painted by the
        # delegate from the cell's rectangle, and the view does not ask for them again by itself
        self.viewport().update()
        if self._fitting:
            return
        self._sync_header_labels()
        if self._user_widths:
            return
        self._user_widths = True
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)

    def has_user_widths(self) -> bool:
        return self._user_widths

    def reset_columns(self) -> None:
        """Back to the columns sharing the viewport, with no sideways scroll."""
        self._user_widths = False
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.fit_columns()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.fit_columns()
        self._header_backing.place()

    def updateGeometries(self) -> None:  # noqa: N802
        super().updateGeometries()      # the header's height follows the text size
        backing = getattr(self, "_header_backing", None)
        if backing is not None:
            backing.place()

    def rescale(self) -> None:
        self.header().setMinimumSectionSize(theme.pixel(24))
        self._wants = None
        self.clear_row_pictures()
        self.reset_columns()                # widths in pixels of the old scale mean nothing at the new one

    # --- the link under the pointer --------------------------------------------------------------
    def hot_link(self):
        """The entry key of the row whose maintainer link the pointer is on, None when on none."""
        return self._hot_link

    def _set_hot_link(self, key) -> None:
        if key == self._hot_link:
            return
        self._hot_link = key
        if key is None:
            self.viewport().unsetCursor()
        else:
            self.viewport().setCursor(Qt.PointingHandCursor)
        self.viewport().update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position().toPoint()
        index = self.indexAt(pos)
        on_link = self.isEnabled() and bool(self.table_delegate.link_at(index, pos))
        self._set_hot_link(index.data(Qt.UserRole) if on_link else None)
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._set_hot_link(None)
        super().leaveEvent(event)

    # --- row pictures ----------------------------------------------------------------------------
    # Painting every cell of every visible row on each scroll frame, through the delegate and the
    # style, costs about 15 ms a frame for 28 rows at 125 %. With row pictures a row is painted
    # once into a picture and drawn again with one blit until something it shows changes.
    #
    # What a picture depends on is its key: the row and its state (installed, available, ticked),
    # the state Qt gives its cells (hover, enabled, active window), the link under the pointer, the
    # frame of the current row, the column widths, the row's height, the scale, and where the row
    # starts inside a screen pixel (at 125 % a row can start on a quarter of a pixel, and its text
    # and edges then land differently). Qt itself still says which row is under the pointer: its own
    # drawRow runs first with a delegate that only notes the state, so no hover is ever guessed.
    # The pictures go when the rows, the headers, the theme, the font or the scale change.
    # Off by default (see _ROW_PICTURES): UVR6_ROW_PICTURES=on switches the pictures on.
    ROW_PICTURE_BUDGET = 24 * 1024 * 1024       # bytes of pictures kept (the oldest go first)

    def clear_row_pictures(self, *_args) -> None:
        self._row_pictures.clear()
        self._row_bytes = 0
        delegate = getattr(self, "table_delegate", None)
        if delegate is not None:
            delegate._boxes.clear()         # the smooth tick boxes are in the theme's colours
        backing = getattr(self, "_header_backing", None)
        if backing is not None:
            backing.update()

    def _forget_row_pictures(self, top=None, bottom=None, *_args) -> None:
        """The rows from ``top`` to ``bottom`` changed (a tick): their pictures go."""
        try:
            first, last = top.row(), bottom.row()
        except AttributeError:
            self.clear_row_pictures()
            return
        if last - first > 8:
            self.clear_row_pictures()
            return
        keys = {row.key for row in self.rows_model.rows[first:last + 1]}
        for key in [k for k in self._row_pictures if k[0] in keys]:
            self._row_bytes -= self._row_pictures.pop(key)[1]

    def paintEvent(self, event) -> None:  # noqa: N802
        self._paint_facts_now = None
        super().paintEvent(event)

    def changeEvent(self, event) -> None:  # noqa: N802
        if event.type() in (QEvent.StyleChange, QEvent.FontChange, QEvent.PaletteChange, QEvent.LayoutDirectionChange):
            self.clear_row_pictures()
        super().changeEvent(event)

    def _paint_facts(self, painter: QPainter):
        """What every row picture of this paint shares: the column widths and the painter's scale.
        False when the rows cannot be drawn from pictures (a turned or unevenly scaled painter)."""
        facts = self._paint_facts_now
        if facts is None:
            device = painter.deviceTransform()
            sx, sy = device.m11(), device.m22()
            # a fractional scale (125 %) paints directly: a row's picture is not the direct paint
            # pixel for pixel there
            if (device.isRotating() or sx <= 0 or abs(sx - sy) > 1e-6 or abs(sx - round(sx)) > 1e-6
                    or self.selectionBehavior() != QAbstractItemView.SelectRows):
                facts = False
            else:
                header = self.header()
                facts = (tuple(header.sectionSize(c) for c in range(COLUMN_COUNT)), header.offset(), self.viewport().width(),
                         round(sx, 4), self.hasFocus(), self.currentRow())
            self._paint_facts_now = facts
        return facts

    def _row_ground(self) -> QColor:
        """What lies under every row: the table's own background."""
        return self.viewport().palette().color(QPalette.Base)

    def _row_picture(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex, rect: QRect,
                     scale: float, fx: float, fy: float):
        """The row painted on the table's background, in screen pixels, starting at the same part of
        a pixel as on the screen. None when it would be too large."""
        w = math.ceil(rect.width() * scale + fx - 1e-6)
        h = math.ceil(rect.height() * scale + fy - 1e-6)
        if w <= 0 or h <= 0 or w * h * 4 > self.ROW_PICTURE_BUDGET // 2:
            return None
        picture = QPixmap(w, h)
        picture.fill(self._row_ground())
        picture.setDevicePixelRatio(scale)
        brush = QPainter(picture)
        self._rendering = True
        try:
            brush.setFont(painter.font())
            brush.setPen(painter.pen())
            brush.setRenderHints(painter.renderHints())
            brush.translate(fx / scale - rect.x(), fy / scale - rect.top())
            self._draw_row_now(brush, option, index)
        finally:
            self._rendering = False
            brush.end()
        picture.setDevicePixelRatio(1.0)        # drawn back in screen pixels, one to one
        return picture

    def drawRow(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:  # noqa: N802
        if self._rendering or self._learning or not _ROW_PICTURES:
            self._draw_row_now(painter, option, index)
            return
        row = index.row()
        found = self.rows_model.row_at(row)
        facts = self._paint_facts(painter) if found is not None else False
        if not facts:
            self._draw_row_now(painter, option, index)
            return
        # Qt works out the state of the row's cells and hands it to the delegate, which paints nothing
        self._learning = True
        self._seen_state = None
        try:
            QTreeView.drawRow(self, painter, option, index)
        finally:
            self._learning = False
        seen = self._seen_state
        if seen is None:
            return                              # no cell of the row is on the screen
        try:
            state = int(seen.value) & _NO_FOCUS
            widths, offset, width, scale, focused, current = facts
            rect = QRect(0, option.rect.top(), width, option.rect.height())
            device = painter.deviceTransform()
            dx = device.m11() * rect.x() + device.dx()
            dy = device.m22() * rect.top() + device.dy()
            ix, iy = math.floor(dx + 1e-6), math.floor(dy + 1e-6)
            fx, fy = round(dx - ix, 3), round(dy - iy, 3)
            key = (found.key, found.installed, found.available, found.key in self.rows_model.ticked, state,
                   self._hot_link == found.key, focused and row == current, rect.height(), fx, fy, widths, offset, width, scale)
            entry = self._row_pictures.get(key)
            if entry is None:
                picture = self._row_picture(painter, option, index, rect, scale, fx, fy)
                if picture is None:
                    self._draw_row_now(painter, option, index)
                    return
                size = picture.width() * picture.height() * 4
                self._row_pictures[key] = (picture, size)
                self._row_bytes += size
                while self._row_bytes > self.ROW_PICTURE_BUDGET and len(self._row_pictures) > 1:
                    self._row_bytes -= self._row_pictures.popitem(last=False)[1][1]
                self.row_picture_misses += 1
            else:
                picture = entry[0]
                self._row_pictures.move_to_end(key)
                self.row_picture_hits += 1
            inverse, ok = device.inverted()
            if not ok:
                self._draw_row_now(painter, option, index)
                return
            painter.save()
            painter.setClipRect(rect, Qt.IntersectClip)     # a screen pixel two rows share belongs to one of them
            painter.setWorldTransform(inverse * painter.worldTransform())
            painter.drawPixmap(QPoint(ix, iy), picture)
            painter.restore()
        except RuntimeError:
            self._draw_row_now(painter, option, index)

    # --- painting --------------------------------------------------------------------------------
    def _draw_row_now(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        """A ticked row reads as chosen along its whole width, and the current row of a table the
        keyboard is in has a frame in the bright accent (the table has no selection to show it)."""
        t = theme.current()
        row = index.row()
        rect = QRect(0, option.rect.top(), self.viewport().width(), option.rect.height())
        if self.rows_model.is_ticked(row):
            painter.save()
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(t.accent_faint))
            painter.drawRoundedRect(pixel_snap.inset_rect(painter, rect, 1), 3, 3)     # whole device pixels
            painter.restore()
        QTreeView.drawRow(self, painter, option, index)
        if self.hasFocus() and row == self.currentRow() and self.rows_model.row_at(row) is not None:
            painter.save()
            painter.setRenderHint(QPainter.Antialiasing, True)
            frame, width = pixel_snap.stroke_rect(painter, rect)     # whole device pixels, one weight all round
            painter.setPen(QPen(QColor(t.accent_bright), width))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(frame, 3, 3)
            painter.restore()

    def currentChanged(self, current: QModelIndex, previous: QModelIndex) -> None:  # noqa: N802
        super().currentChanged(current, previous)
        self.viewport().update()            # the frame of the current row runs across every column

    def focusInEvent(self, event) -> None:  # noqa: N802
        super().focusInEvent(event)
        self.viewport().update()

    def focusOutEvent(self, event) -> None:  # noqa: N802
        super().focusOutEvent(event)
        self.viewport().update()

    # --- the keyboard ----------------------------------------------------------------------------
    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        plain = not (event.modifiers() & ~Qt.KeypadModifier)
        row = self.currentRow()
        if plain and key in (Qt.Key_Return, Qt.Key_Enter):
            found = self.rows_model.row_at(row)
            if found is not None:
                self.details_requested.emit(found.key)
                event.accept()
                return
        if plain and key in (Qt.Key_Space, Qt.Key_Select):
            if self.rows_model.is_gated(row):
                self.gated_clicked.emit(self.rows_model.row_at(row).key)
                event.accept()
                return
            if self.rows_model.row_at(row) is not None:
                self.rows_model.toggle(row)
                event.accept()
                return
        super().keyPressEvent(event)

    def event(self, event) -> bool:
        # the Menu key: Qt hands the position of the current row in the viewport's coordinates as if
        # they were the table's own, which is one header too high. The menu is asked for the row.
        if event.type() == QEvent.ContextMenu and isinstance(event, QContextMenuEvent) \
                and event.reason() == QContextMenuEvent.Keyboard:
            row = self.currentRow()
            if self.rows_model.row_at(row) is not None:
                rect = self.row_rect(row)
                self.customContextMenuRequested.emit(QPoint(rect.left() + theme.pixel(24), rect.center().y()))
            event.accept()
            return True
        return super().event(event)


__all__ = ["ModelTable", "ModelTableModel", "ModelTableDelegate", "RowItem", "TableRow", "COLUMN_COUNT", "SORTABLE_COLUMNS",
           "COL_MODEL", "COL_NETWORK", "COL_TYPE", "COL_MAINTAINER", "COL_LICENSE", "COL_STATUS", "TAG_ROLE", "LINK_ROLE",
           "TAG_AVAILABLE", "TAG_INSTALLED", "TAG_DOWNLOAD", "TAG_UNAVAILABLE", "TAG_SIGN_IN", "TAG_NETWORK", "TAG_NO_LICENSE",
           "TAG_LICENSE_OTHER", "LICENSE_TAGS", "TAG_HUES", "license_tag", "tag_colors"]
