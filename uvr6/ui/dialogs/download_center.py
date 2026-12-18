"""The Download Center page and the Manual Downloads dialog.

The filters on top, the models that are not installed yet in a table that
can be sorted by its headers (Model, Network, Model Type, Maintainer /
Repository, License, Status), one Download button, a progress line with
speed and remaining time, Stop, Refresh List, View Details and Manual
Downloads. A row is ticked to queue its download. What is ticked is a set
of entry keys the page owns, so a tick survives a sort, a filter and a
search. Downloads run on a DownloadWorker, verify, land in the normal
model folders and show up in the model pickers through the registry like
any other file.
"""
from __future__ import annotations

import os
import time

from PySide6.QtCore import Qt, QPoint, QTimer, Signal
from PySide6.QtGui import QAction, QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QDialog, QHBoxLayout, QListWidget, QListWidgetItem,
    QProgressBar, QPushButton, QVBoxLayout, QWidget,
)
from PySide6.QtCore import QUrl

from uvr6.ui.widgets.glide_progress import GlideProgressBar
from uvr6 import constants as c
from uvr6.platform import open_path
from uvr6.models import families as F
from uvr6.models import use_cases as U
from uvr6.ui import i18n, theme
from uvr6.ui.context import UIContext
from uvr6.ui.i18n import tr
from uvr6.ui.widgets.common import (
    IconButton, OptionCombo, SearchField, hint_label, plain_tooltip, section_label, still_label, title_label, tooltip_html,
)
from uvr6.ui.widgets.form_grid import FormGrid, LabeledControl
from uvr6.ui.widgets.model_table import (
    COL_LICENSE, COL_MAINTAINER, COL_MODEL, COL_STATUS, COL_TYPE, SORTABLE_COLUMNS, ModelTable, TableRow, license_tag,
)
from uvr6.ui.workers import DownloadWorker, FunctionWorker, still_running

# The catalog is organised by model folder, which is where the files go and nothing the user
# needs to know. The filter lists the real families (the same names the Separation picker and the
# Ensemble list use), resolved once per catalog from its metadata, and All Models first.
ALL_MODELS = "All Models"
ANY_USE_CASE = "Any use case"
# the list's order: as the catalog publishes it, by network (the family order the
# model lists use, then the name), or by name alone. Also by every other
# column of the table and by use case, in the order of the table's columns (the header
# sort is easy to miss, so Sort By offers every order a header gives)
SORT_RECOMMENDED = "Recommended"     # the best and newest models first, the older networks last (the default)
SORT_CATALOG = "Catalog order"
SORT_NETWORK = "Network"
SORT_NAME = "Name"
SORT_TYPE = "Model Type"
SORT_USE_CASE = "Use Case"
SORT_MAINTAINER = "Maintainer"
SORT_LICENSE = "License"
SORT_STATUS = "Status"
SORT_ORDERS = (SORT_RECOMMENDED, SORT_CATALOG, SORT_NAME, SORT_NETWORK, SORT_TYPE, SORT_USE_CASE, SORT_MAINTAINER, SORT_LICENSE,
               SORT_STATUS)


def sort_labels() -> list:
    """The rows of Sort By in the language shown, in the order of SORT_ORDERS (literal tr calls, so
    the translation template collects them)."""
    return [tr("Recommended"), tr("Catalog order"), tr("Name"), tr("Network"), tr("Model Type"), tr("Use Case"),
            tr("Maintainer"), tr("License"), tr("Status")]
FOLDER_ARCHS = (c.VR_ARCH_TYPE, c.MDX_ARCH_TYPE, c.DEMUCS_ARCH_TYPE, c.APOLLO_TYPE)


def human_size(n: float | None) -> str:
    if n is None:
        return "?"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def human_time(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    return f"{seconds // 60}m {seconds % 60:02d}s"


SEARCH_DEBOUNCE_MS = 80       # the list is rebuilt once the typing pauses, not per keystroke


class DownloadCenterPage(QWidget):
    models_installed = Signal(list)   # installed file paths
    status_changed = Signal(str)      # short text for the console
    install_requested = Signal(str)   # Install Model for a model behind a sign-in (the arch it goes to)

    def __init__(self, ctx: UIContext, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.catalog = None
        self.source_name = ""
        self.worker: DownloadWorker | None = None
        self._loading: FunctionWorker | None = None
        self._queue: list = []
        self._queue_total = 0
        self._started_at = 0.0
        self._stopping = False           # Stop was pressed for the download that runs (it is said once)
        self._entry_over = False         # the running download already said how it ended, its thread is winding down
        self._end_note = ""              # the status line's last word for a queue in which a model failed or was stopped
        self._stale = False              # the installed models changed while another page was shown
        self._installed: dict = {}       # entry key -> installed, kept until the models change (no stat per row per keystroke)
        self._ticked: set = set()        # the entry keys ticked for download: the page's, never the widgets'
        self._header_sort: tuple | None = None    # (column, Qt.SortOrder) while a header orders the table
        self._cells: dict = {}           # entry key -> the values of its columns, kept until the catalog or the language changes
        self._rows: dict = {}            # (entry key, installed, family shown) -> its table row, kept as long (a sort builds nothing)
        self.details_dialog = None
        self.gated_dialog = None         # How to get a model behind a sign-in (gated_model), one at a time
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(SEARCH_DEBOUNCE_MS)
        self._search_timer.timeout.connect(self._populate_faded)
        ctx.signals.models_changed.connect(self._models_changed)

        layout = QVBoxLayout(self)
        self.layout_ = layout
        self.title = title_label("Download Center")
        layout.addWidget(self.title)

        # The family picker, the use case picker, the sort order and the search box share one label
        # band, like the main window's grid. The family is the real architecture; the use case is the
        # curated purpose (uvr6.models.use_cases), a second, optional filter beside it, Any use case
        # by default; Sort By orders what the filters leave.
        # Sort By's weight of 1.0 keeps "Catalog order" whole at the Settings Guide's usual width
        top = FormGrid(4, weights=[1.1, 1.0, 1.0, 1.3])
        self._families: dict[str, F.ModelFamily] = {}   # catalog entry key -> family, resolved with the catalog
        self._use_cases: dict[str, tuple] = {}          # catalog entry key -> use cases, resolved with the catalog
        self._family_keys: list[str] = [""]             # the combo's rows: "" is All Models
        self._wanted_family = ""                        # a family to show once the list has it
        # the family an Audio Tool's Download More Models set. Arriving at the page any other way
        # shows all models again. A family the user picks is theirs.
        self._auto_family = ""
        # the line that says where the list came from, said again after a language switch while it is
        # still the line on screen (otherwise it would stay in the old language)
        self._list_status = None                        # a function giving the line in today's language
        self._list_status_shown = ""
        # the English name: the box translates its own rows and says them again after a language
        # switch. Handed a translated name it would keep that language for good
        self.family = OptionCombo([ALL_MODELS])
        self.family.currentIndexChanged.connect(self._populate_faded)
        self.family.activated.connect(self._family_picked_by_hand)
        self.family_box = LabeledControl(section_label("Model Family"), self.family)
        top.add_labeled(self.family_box, 0, 0)
        self._use_case_keys: list[str] = [U.ALL_USE_CASES] + list(U.USE_CASES)
        self.use_case = OptionCombo([tr(ANY_USE_CASE)] + [tr(U.LABELS[k]) for k in U.USE_CASES])
        self.use_case.currentIndexChanged.connect(self._populate_faded)
        self.use_case_box = LabeledControl(section_label("Use Case"), self.use_case)
        top.add_labeled(self.use_case_box, 0, 1)
        self.sort = OptionCombo(sort_labels())
        self.sort.currentIndexChanged.connect(self._sort_picked)
        self.sort.activated.connect(self._sort_picked)       # the same order chosen again still takes the table back from a header
        self.sort_box = LabeledControl(section_label("Sort By"), self.sort)
        top.add_labeled(self.sort_box, 0, 2)
        self.ctx.hints.topic(self.sort, "download_sort")
        self.search = SearchField()
        i18n.bind_text(self.search, "Name, network, author, license", "setPlaceholderText")
        self.search.textChanged.connect(lambda _text: self._search_timer.start())    # one rebuild per pause in typing
        self.search_box = LabeledControl(section_label("Search"), self.search)
        top.add_labeled(self.search_box, 0, 3)
        layout.addLayout(top)

        # one row over the table: what it lists on the left, View Details for its current row on the
        # right (the row of buttons under the table is full at the Settings Guide's smallest width)
        over = QHBoxLayout()
        self.over_layout = over
        self.show_installed = QCheckBox()
        i18n.bind_text(self.show_installed, "Show installed models")
        self.show_installed.toggled.connect(self._populate_faded)
        over.addWidget(self.show_installed)
        over.addStretch(1)
        # what the catalog records about the current row (the row the arrows or the last click are on)
        self.details_button = QPushButton()
        i18n.bind_text(self.details_button, "View Details")
        self.details_button.clicked.connect(lambda: self.open_details())
        self.ctx.hints.topic(self.details_button, "download_view_details")
        over.addWidget(self.details_button)
        layout.addLayout(over)

        # the models: a table over plain rows (no widget per row), sorted by its headers. It answers
        # the calls of a list widget, so a row is ``self.list.item(i)``
        self.list = ModelTable(self._ticked)
        self.list.setProperty("role", "models")
        i18n.bind_text(self.list, "Models to download", "setAccessibleName")
        # a click on the row or on its box toggles once (the delegate handles it), the keyboard too
        self.list.rows_model.ticks_changed.connect(self._update_buttons)
        self.list.rows_model.header_tip = self._header_tip
        self.list.selectionModel().currentRowChanged.connect(lambda *_: self._update_buttons())
        self.list.header().sortIndicatorChanged.connect(self._header_sorted)
        self.ctx.hints.topic(self.list.header(), "download_table_headers")
        # the details, the publisher's page and licence: a right click on a row, or the Menu key.
        # Enter on the current row opens View Details
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._row_menu)
        self.list.details_requested.connect(self._details_for_key)
        self.list.link_clicked.connect(self._link_clicked)       # the maintainer link of a row: asks, then opens
        # a model behind a sign-in can't be ticked: a click (or Space) on it shows how to get it
        self.list.gated_clicked.connect(self._gated_for_key)
        layout.addWidget(self.list, 1)

        # not bound to its source text: a language switch would put "Loading" back over the status
        self.status = still_label(tr("Loading the model list..."), lines=1, translate=False)
        self.status.setProperty("role", "status")
        # the status names models by the names of the online list: shown as plain text, so a name
        # can never be read as markup (rich text may name a picture for Qt to open)
        self.status.setTextFormat(Qt.PlainText)
        layout.addWidget(self.status)
        self.progress = GlideProgressBar()
        self.progress.setProperty("role", "download")
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        layout.addWidget(self.progress)

        buttons = QHBoxLayout()
        self.buttons_layout = buttons
        self.download_button = QPushButton(tr("Download"))
        self.download_button.setProperty("role", "primary")
        self.download_button.clicked.connect(self.start_downloads)
        self.stop_button = IconButton("stop.svg")
        i18n.bind_text(self.stop_button, "Stop the download", "setAccessibleName")
        i18n.bind_text(self.stop_button, "Stop the download (it can be resumed later)", "setToolTip")
        self.stop_button.clicked.connect(self.stop_download)
        self.stop_button.setEnabled(False)
        self.refresh_button = QPushButton()
        i18n.bind_text(self.refresh_button, "Refresh List")
        self.refresh_button.clicked.connect(lambda: self.load(force=True))
        self.manual_button = QPushButton()
        i18n.bind_text(self.manual_button, "Manual Downloads")
        self.manual_button.clicked.connect(self.open_manual_downloads)
        self.ctx.hints.topic(self.manual_button, "manual_downloads")
        self.folder_button = QPushButton()
        i18n.bind_text(self.folder_button, "Open Model Folder")
        self.folder_button.clicked.connect(lambda: open_path(self.ctx.paths.models_dir))
        buttons.addWidget(self.download_button, 1)
        buttons.addWidget(self.stop_button)
        buttons.addWidget(self.refresh_button)
        buttons.addWidget(self.manual_button)
        buttons.addWidget(self.folder_button)
        layout.addLayout(buttons)
        # F1 on these leads to the Download Center's entry of the Help Guide,
        # the hints they show are kept
        for widget in (self.family, self.use_case, self.search, self.show_installed, self.list,
                       self.refresh_button, self.folder_button, self.download_button, self.stop_button):
            if self.ctx.hints.topic_of(widget) is None:
                self.ctx.hints.help_topic(widget, "download_center")
        # a second row for Manual Downloads and Open Model Folder, used only when the page is too
        # narrow for the five buttons in one row (the Settings Guide at its smallest width on
        # Windows). Hidden, it takes no room.
        self.buttons_more = QWidget()
        self.buttons_more_layout = QHBoxLayout(self.buttons_more)
        self.buttons_more_layout.setContentsMargins(0, 0, 0, 0)
        self.buttons_more.hide()
        self._buttons_two_rows = False
        self._buttons_below = 0          # how many buttons the second row holds: 0, 2 or 3
        layout.addWidget(self.buttons_more)
        self._update_buttons()
        i18n.bind(self, self._retranslate)
        theme.notifier.changed.connect(self.rescale)
        self.rescale()

    def rescale(self) -> None:
        from uvr6.ui.windows import scroll_bar_width, surface_margins

        t = theme.current()
        side, top = surface_margins()
        # the page never scrolls: it reserves what a page's scroll bar takes, so it ends on the same edge
        self.layout_.setContentsMargins(side, top, side + scroll_bar_width(), top)
        self.layout_.setSpacing(t.row_gap)
        self.buttons_layout.setSpacing(t.inline_gap)
        self.buttons_more_layout.setSpacing(t.inline_gap)
        self.over_layout.setSpacing(t.inline_gap)
        self.list.rescale()
        self._fit_filters()
        self._reflow_buttons()

    def _fit_filters(self) -> None:
        """Use Case and Sort By at least as wide as their longest choice in the window's language and
        font (the Spanish "Cualquier caso de uso" and "Orden del catalogo" are long, and fonts
        differ in width): the text, plus what the box's frame, padding and arrow take
        as the style reports it, plus a small margin that scales with the text."""
        from PySide6.QtCore import QRect
        from PySide6.QtWidgets import QStyle, QStyleOptionComboBox

        for box in (self.use_case, self.sort):
            option = QStyleOptionComboBox()
            box.initStyleOption(option)
            option.rect = QRect(0, 0, 1000, max(1, box.height()))
            field = box.style().subControlRect(QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxEditField, box).width()
            room = 1000 - field if 0 < field < 1000 else theme.pixel(44)
            metrics = box.fontMetrics()
            widest = max((metrics.horizontalAdvance(box.itemText(i)) for i in range(box.count())), default=0)
            box.setMinimumWidth(widest + room + theme.pixel(10))

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._reflow_buttons()

    def _reflow_buttons(self) -> None:
        """One row of buttons when their words fit the page, two when they do not: no button is
        ever made narrower than its label. Manual Downloads and Open Model Folder go down first.
        Refresh List follows them when Download also says how many models the filter hides and
        the page is narrow."""
        first = [self.download_button, self.stop_button, self.refresh_button]
        rest = [self.manual_button, self.folder_button]
        margins = self.layout_.contentsMargins()
        room = self.width() - margins.left() - margins.right()
        gap = self.buttons_layout.spacing()

        def needed(buttons: list) -> int:
            return sum(b.sizeHint().width() for b in buttons) + gap * (len(buttons) - 1)

        if needed(first + rest) <= room:
            below = 0
        elif needed(first) <= room:
            below = 2
        else:
            below = 3
        if below == self._buttons_below:
            return
        self._buttons_below = below
        self._buttons_two_rows = below > 0
        moving = [self.refresh_button] + rest
        for button in moving:
            self.buttons_layout.removeWidget(button)
            self.buttons_more_layout.removeWidget(button)
        for button in moving[:len(moving) - below]:
            self.buttons_layout.addWidget(button)
        for button in moving[len(moving) - below:]:
            self.buttons_more_layout.addWidget(button, 1)
        self.buttons_more.setVisible(below > 0)

    @staticmethod
    def column_labels() -> list:
        """The headers of the table, in the order of its columns."""
        return [tr("Model"), tr("Network"), tr("Model Type"), tr("Maintainer / Repository"), tr("License"), tr("Status")]

    def _header_tip(self, section: int) -> str:
        """The tooltip of a header: its whole label (a narrow column cuts it), and the Help Hint of
        the headers while the hints are on."""
        from uvr6.ui import help_topics

        labels = self.column_labels()
        parts = [labels[section] if 0 <= section < len(labels) else ""]
        if self.ctx.hints.enabled:
            parts.append(tr(help_topics.simple("download_table_headers")))
        return tooltip_html(parts)

    def _forget_rows(self) -> None:
        """The catalog or the language changed: every row is worked out again when it is next shown."""
        self._cells.clear()
        self._rows.clear()

    def _retranslate(self) -> None:
        self._forget_rows()
        from uvr6.ui.dialogs.gated_model import SIGN_IN_FIRST

        self.list.set_labels(self.column_labels(), tr("Installed"), tr("Download"), tr("Available"), tr("Not available"),
                             tr(SIGN_IN_FIRST))
        # the label the maintainer column shows while its full one does not fit (the tooltip keeps the full one)
        self.list.set_short_label(COL_MAINTAINER, tr("Maintainer"))
        self._fit_tag_columns()
        self._update_buttons()
        current = max(0, self.use_case.currentIndex())
        self.use_case.blockSignals(True)
        self.use_case.clear()
        self.use_case.addItems([tr(ANY_USE_CASE)] + [tr(U.LABELS[k]) for k in U.USE_CASES])
        self.use_case.setCurrentIndex(current)
        self.use_case.blockSignals(False)
        current = max(0, self.sort.currentIndex())
        self.sort.blockSignals(True)
        self.sort.clear()
        self.sort.addItems(sort_labels())
        self.sort.setCurrentIndex(current)
        self.sort.blockSignals(False)
        # the line under the table is said again in the new language, but only while
        # it is still the line on screen: a download's line is left alone
        if self._list_status is not None and self.status.text() == self._list_status_shown:
            self._show_list_status()
        self._fit_filters()
        if self.catalog is not None:
            self._populate()

    # --- catalog ----------------------------------------------------------------------------------
    @property
    def current_family(self) -> str:
        """The family the filter shows ("" for All Models)."""
        index = max(0, self.family.currentIndex())
        return self._family_keys[index] if index < len(self._family_keys) else ""

    @property
    def current_use_case(self) -> str:
        """The use case the filter shows ("" for Any use case)."""
        index = max(0, self.use_case.currentIndex())
        return self._use_case_keys[index] if index < len(self._use_case_keys) else ""

    @property
    def current_sort(self) -> str:
        """The list's order: one of SORT_ORDERS (SORT_RECOMMENDED unless Sort By says otherwise)."""
        index = max(0, self.sort.currentIndex())
        return SORT_ORDERS[index] if index < len(SORT_ORDERS) else SORT_RECOMMENDED

    def select_sort(self, order: str) -> None:
        """Order the list by one of SORT_ORDERS, as Sort By does. A header's order ends."""
        if order in SORT_ORDERS:
            index = SORT_ORDERS.index(order)
            if index == self.sort.currentIndex():
                self._sort_picked()
            else:
                self.sort.setCurrentIndex(index)

    def _sort_picked(self, *_args) -> None:
        """Sort By was used: its order is the table's order, and no header shows an arrow."""
        self._show_header_sort(None)
        self._populate_faded()

    # --- the headers' order -----------------------------------------------------------------------
    @property
    def header_sort(self) -> tuple | None:
        """(column, Qt.AscendingOrder or Qt.DescendingOrder) while a header orders the table, else None."""
        return self._header_sort

    def sort_by_column(self, column: int, order=Qt.AscendingOrder) -> None:
        """Order the table by one of its sortable columns, as a click on that header does."""
        if column in SORTABLE_COLUMNS:
            self._show_header_sort((column, Qt.SortOrder(order)))
            self._populate()

    def clear_header_sort(self) -> None:
        """Back to the order Sort By names."""
        self._show_header_sort(None)
        self._populate()

    def _show_header_sort(self, state: tuple | None) -> None:
        """Keep ``state`` and show it as the header's arrow, without the header calling back."""
        self._header_sort = state
        header = self.list.header()
        header.blockSignals(True)
        if state is None:
            header.setSortIndicator(-1, Qt.AscendingOrder)
        else:
            header.setSortIndicator(state[0], state[1])
        header.blockSignals(False)
        header.viewport().update()

    def _header_sorted(self, section: int, order) -> None:
        """A header was clicked: Qt already turned its arrow (ascending first, then descending).
        Every column sorts (Status too). A section that does not sort would
        leave the order as it was."""
        if section not in SORTABLE_COLUMNS:
            self._show_header_sort(self._header_sort)
            return
        self._header_sort = (section, Qt.SortOrder(order))
        self._populate()

    def column_value(self, entry, column: int) -> str:
        """What a column sorts an entry by: the recorded value, "" when there is none (the table
        then shows "N/A" or "Not specified", which is not a value)."""
        values = self._cell_values(entry)
        return values[column] if 0 <= column < len(values) else ""

    def _cell_values(self, entry) -> tuple:
        """The recorded values of an entry's five columns, read once (the repository is worked out
        from the address of the model file)."""
        found = self._cells.get(entry.key)
        if found is None:
            found = (entry.display_name, self.family_of(entry).name, entry.model_type, entry.repository, entry.license_name)
            self._cells[entry.key] = found
        return found

    def status_rank(self, entry) -> int:
        """Where an entry's Status puts it: 0 for a model that can be downloaded (ticked or not),
        1 for one that is installed, 2 for one the catalog has nothing to download for (a model
        behind a sign-in among them)."""
        if self._is_installed(entry):
            return 1
        return 0 if self.is_available(entry) else 2

    def _column_key(self, entry, column: int):
        """What a column sorts an entry by: the status rank for Status, else the column's text case
        blind. None when the entry has no value there."""
        if column == COL_STATUS:
            return self.status_rank(entry)
        if column == COL_MODEL:
            return F.name_sort_key(self.column_value(entry, column).strip()) or None
        return self.column_value(entry, column).strip().lower() or None

    def _use_case_key(self, entry):
        """The place of an entry's first curated use case in the Use Case filter's order, None
        without one."""
        uses = self.use_cases_of(entry)
        if not uses:
            return None
        return U.USE_CASES.index(uses[0]) if uses[0] in U.USE_CASES else len(U.USE_CASES)

    @staticmethod
    def _ordered(entries: list, key, descending: bool = False) -> list:
        """``entries`` by ``key``, the entries whose key is None last either way, and entries that
        compare equal in the order they came in."""
        keyed = [(key(e), e) for e in entries]
        valued = [pair for pair in keyed if pair[0] is not None]
        valued.sort(key=lambda pair: pair[0], reverse=descending)
        return [e for _k, e in valued] + [e for k, e in keyed if k is None]

    def _recommended_key(self, entry) -> tuple:
        """The place of an entry in the Recommended order (``sorted`` keeps the published order of
        the entries that share one)."""
        place = getattr(entry.meta, "recommended", None) if entry.meta else None
        if place is not None:
            return (0, place)
        return (2 if F.family_group_name(self.family_of(entry)) in F.CLASSIC_FAMILIES else 1, 0)

    def sorted_entries(self, entries: list) -> list:
        """``entries`` in the chosen order. A clicked header comes first: its column's text, case
        blind (Status: what can be downloaded, then what is installed, then what is not available),
        ascending or descending, the rows without a value last either way, and rows that compare
        equal in the order they came in. Else Sort By. Recommended: the models the catalog ranks, then
        every other model, then the ones on the older networks (VR, MDX-Net, Demucs), each part as
        published. Network: the families in the order the
        model lists use (VR, MDX-Net, MDX23C, the Roformers, SCNet, Bandit, Demucs, Apollo, then any
        other name), the versions of one family together, the names alphabetical within a family.
        Name: alphabetical, case blind. Model Type, Maintainer, License and Status: as the header
        of that column sorts them, ascending. Use Case: by the first curated use case, in the Use
        Case filter's order, the models without one last. Catalog order leaves the list as
        published."""
        if self._header_sort is not None:
            column, order = self._header_sort
            return self._ordered(entries, lambda e: self._column_key(e, column), order == Qt.DescendingOrder)
        choice = self.current_sort
        if choice == SORT_RECOMMENDED:
            return sorted(entries, key=self._recommended_key)
        if choice == SORT_NAME:
            return sorted(entries, key=lambda e: F.name_sort_key(e.display_name))
        if choice == SORT_NETWORK:
            rank = {name: i for i, name in enumerate(F.FAMILY_ORDER)}

            def key(e):
                fam = self.family_of(e)
                return (rank.get(F.family_group_name(fam), len(rank)), fam.name, F.name_sort_key(e.display_name))
            return sorted(entries, key=key)
        by_column = {SORT_TYPE: COL_TYPE, SORT_MAINTAINER: COL_MAINTAINER, SORT_LICENSE: COL_LICENSE, SORT_STATUS: COL_STATUS}
        if choice in by_column:
            column = by_column[choice]
            return self._ordered(entries, lambda e: self._column_key(e, column))
        if choice == SORT_USE_CASE:
            return self._ordered(entries, self._use_case_key)
        return list(entries)

    def select_use_case(self, key: str) -> None:
        """Show one use case (U.VOCAL ...), or "" for any."""
        if key in self._use_case_keys:
            self.use_case.setCurrentIndex(self._use_case_keys.index(key))

    def family_of(self, entry) -> F.ModelFamily:
        fam = self._families.get(entry.key)
        if fam is None:
            fam = F.catalog_family(entry, self.ctx.metadata)
            self._families[entry.key] = fam
        return fam

    def use_cases_of(self, entry) -> tuple:
        """The curated use cases of a catalog entry (() when unknown), the same the picker shows."""
        uses = self._use_cases.get(entry.key)
        if uses is None:
            uses = F.catalog_use_cases(entry)
            self._use_cases[entry.key] = uses
        return uses

    def families_present(self) -> list[str]:
        """The families of the catalog, in the canonical order, each once (Demucs versions together)."""
        present = {F.family_group_name(self.family_of(e)) for e in (self.catalog.entries if self.catalog else [])}
        ordered = [name for name in F.FAMILY_ORDER if name in present]
        return ordered + sorted(present - set(ordered))

    def _fill_family_combo(self) -> None:
        """All Models first, then only the families the catalog has, keeping the current choice."""
        current = self.current_family
        self._family_keys = [""] + self.families_present()
        if self._wanted_family and self._wanted_family in self._family_keys:
            current, self._wanted_family = self._wanted_family, ""     # asked for before the list was there
        self.family.blockSignals(True)
        self.family.clear()
        self.family.addItem(ALL_MODELS)         # the box shows its translation (see __init__)
        for name in self._family_keys[1:]:
            self.family.addItem(name)
        self.family.setCurrentIndex(self._family_keys.index(current) if current in self._family_keys else 0)
        self.family.blockSignals(False)

    def _family_picked_by_hand(self, _index: int) -> None:
        self._auto_family = ""          # the user's own choice stays until they change it

    def show_tool_family(self, name: str) -> None:
        """Download More Models from an Audio Tool: show that tool's models. The filter is the
        application's, not the user's, so the next arrival by another way shows everything again.
        The tool names its model folder: the family of that folder is what the filter shows (the
        MIDI folder's models are MuScriptor)."""
        found = F.resolve_family(name)
        if found.name != F.UNKNOWN:
            name = F.family_group_name(found)
        self.select_family(name)
        self._auto_family = name if (self.current_family == name or self._wanted_family == name) else ""

    def arrive(self) -> None:
        """The page is opened in any way but an Audio Tool's Download More Models: a family that
        route set is dropped, and all available models show."""
        if not self._auto_family:
            return
        auto, self._auto_family = self._auto_family, ""
        if self._wanted_family == auto:
            self._wanted_family = ""
        if self.current_family == auto:
            self.select_family("")

    def showEvent(self, event) -> None:  # noqa: N802
        # the Settings Guide's page list, the Help Guide's link, the Separation panel: every way in
        # passes here. The tool route sets its family after the page is up.
        self.arrive()
        if self._stale:
            # a model was installed or deleted while another page was shown: the table asked the
            # disk for nothing then, so it asks now
            self._stale = False
            if self.catalog is not None:
                self._populate()
        super().showEvent(event)

    def select_family(self, name: str) -> None:
        """Show one family (or "" for All Models). A family asked for before the model list has
        loaded is shown as soon as it has."""
        if name in self._family_keys:
            self._wanted_family = ""
            self.family.setCurrentIndex(self._family_keys.index(name))
        elif len(self._family_keys) > 1:
            # the list is there and has no model of that family: everything is shown, never the
            # filter that happened to be set before
            self._wanted_family = ""
            self.family.setCurrentIndex(0)
        else:
            self._wanted_family = name

    def _show_list_status(self) -> None:
        self._list_status_shown = self._list_status()
        self.status.setText(self._list_status_shown)

    def load(self, force: bool = False) -> None:
        """Fetch the catalog off the GUI thread (cache first unless force)."""
        if self._loading is not None and still_running(self._loading):
            return
        paths = self.ctx.paths
        self.status.setText(tr("Refreshing the model list...") if force else tr("Loading the model list..."))
        self.refresh_button.setEnabled(False)

        metadata = self.ctx.metadata

        def work():
            from uvr6.models.catalog import load_catalog

            catalog, source = load_catalog(paths, prefer_cache_seconds=0 if force else 3600)
            # the families and the use cases are read once here, off the GUI thread, never again per row
            families = {entry.key: F.catalog_family(entry, metadata) for entry in catalog.entries}
            uses = {entry.key: F.catalog_use_cases(entry) for entry in catalog.entries}
            return catalog, source, families, uses

        def done(result):
            self.catalog, self.source_name, self._families, self._use_cases = result
            self._forget_rows()
            self._fit_tag_columns()
            self._fill_family_combo()
            self._populate()          # the buttons too: Refresh List stays off while a download runs
            if self.worker is not None:
                return                # while a download runs, the line under the table is the download's
            if self.source_name == "online":
                self._list_status = lambda: tr("Model list refreshed.")
            elif self.source_name == "cache":
                self._list_status = lambda: tr("Model list loaded from the last refresh.")
            else:
                self._list_status = lambda: tr("Offline: showing the model list bundled with UVR.")
            self._show_list_status()

        def fail(message):
            self._update_buttons()
            if self.worker is None:
                self.status.setText(tr("Could not load the model list: {0}").format(message))

        self._loading = FunctionWorker(work, self, on_done=done, on_fail=fail)
        self._loading.start()

    def entries_shown(self) -> list:
        """The catalog entries of the chosen family and use case (every entry under All Models and
        Any use case), in the chosen order (catalog order unless Sort By says otherwise). The two
        filters combine: Roformer + Instrumental, say."""
        if self.catalog is None:
            return []
        chosen = self.current_family
        wanted = self.current_use_case
        out = []
        for e in self.catalog.entries:
            if chosen and F.family_group_name(self.family_of(e)) != chosen:
                continue
            if not U.matches(self.use_cases_of(e), wanted):
                continue
            out.append(e)
        return self.sorted_entries(out)

    def _populate_faded(self, *_args) -> None:
        """A filter, the search, the sort or Show installed models changed: the table's rows cross-fade to
        the new list, the table's look unchanged.
        A refresh for a download's progress is not faded."""
        from uvr6.ui import page_fade

        page_fade.crossfade_parts((self.list.viewport(),), self._populate, page_fade.MODEL_MS)

    def _populate(self, *_args) -> None:
        # the rows are handed to the table again for a filter, a sort, a search or an install. What the
        # user ticked is the page's own set of keys, so it outlives all of them (also for a row the
        # filter hides now), and the table stays where it was scrolled
        self._prune_ticks()
        rows = []
        placeholder = ""
        if self.catalog is not None:
            chosen = self.current_family
            needle = self.search.text().strip().lower()
            for entry in self.entries_shown():
                installed = self._is_installed(entry)
                if installed and not self.show_installed.isChecked():
                    continue
                if needle and not matches_every_word(needle, self.search_text(entry)):
                    continue
                rows.append(self._row(entry, installed, chosen))
            if not rows:
                placeholder = tr(c.NO_NEW_MODELS) if not (needle or self.current_use_case) else tr("No models match the filter.")
        self.list.set_rows(rows, placeholder)
        self._update_buttons()

    def _prune_ticks(self) -> None:
        """A tick ends with its model: when the catalog no longer lists it, or once it is installed."""
        if self.catalog is None or not self._ticked:
            return
        keep = {e.key for e in self.catalog.entries
                if e.key in self._ticked and not self._is_installed(e) and self.is_available(e)}
        self._ticked.intersection_update(keep)

    def is_available(self, entry) -> bool:
        """False for a model the catalog has nothing to download for (no model file, or a model
        file without a web address): its Status reads "Not available" and it cannot be ticked."""
        from uvr6.ui.dialogs.model_details import is_downloadable

        return is_downloadable(entry)

    def _fit_tag_columns(self) -> None:
        """Tell the table which words its License and Status tags can hold with this catalog."""
        from uvr6.ui.dialogs.gated_model import SIGN_IN_FIRST

        entries = self.catalog.entries if self.catalog is not None else []
        statuses = [tr("Installed"), tr("Download"), tr("Available")]
        if any(not self.is_available(e) and not e.gated for e in entries):
            statuses.append(tr("Not available"))
        if any(e.gated for e in entries):
            statuses.append(tr(SIGN_IN_FIRST))
        cells = [self._cell_values(e) for e in entries]
        self.list.set_content_words(sorted({e.license_name for e in entries if e.license_name}), statuses,
                                    networks=[c[1] for c in cells], kinds=[c[2] for c in cells],
                                    maintainers=[self.shown_repository(c[3]) for c in cells])

    @staticmethod
    def shown_repository(repository: str) -> str:
        """What the Maintainer / Repository column shows for a recorded value: "Original UVR" in the
        language shown (the value stays English, it is compared and sorted), N/A for none."""
        from uvr6.models.model_catalog import ORIGINAL_UVR

        if repository == ORIGINAL_UVR:
            return tr(ORIGINAL_UVR)
        return repository or tr("N/A")

    def search_text(self, entry) -> str:
        """What Search looks in, lower case: the model's name, its network, its model type, its author,
        its repository and its license, as recorded and as the table shows them."""
        name, network, model_type, repository, license_name = self._cell_values(entry)
        parts = (entry.name, name, network, entry.network_name, model_type, entry.author,
                 repository, self.shown_repository(repository))
        # a model without a license reads "N/A" in the table. "Not specified" finds it too
        missing = () if license_name else (tr("N/A"), tr("Not specified"))
        return "\n".join(p for p in parts + (license_name,) + missing if p).lower()

    def _row(self, entry, installed: bool, chosen: str = "") -> TableRow:
        """The table's row of an entry: the five texts, the stand ins for what is not recorded, and
        the hover preview. Built once and kept, so a sort only puts the rows in another order."""
        cached = self._rows.get((entry.key, installed, chosen))
        if cached is None:
            cached = self._rows[(entry.key, installed, chosen)] = self._build_row(entry, installed, chosen)
        return cached

    def _build_row(self, entry, installed: bool, chosen: str = "") -> TableRow:
        from uvr6.ui.dialogs.model_details import license_tip, outside_repository_link

        name, network, model_type, repository, license_name = self._cell_values(entry)
        dim = (() if repository else (COL_MAINTAINER,)) + (() if model_type else (COL_TYPE,))
        lines = self.hover_lines(entry)
        # a missing license is a red "N/A" tag. Its tooltip says which kind of missing, and nothing
        # about the model: no license on record is not a permission and not a verdict
        tips = {} if license_name else {COL_LICENSE: license_tip(entry)}
        if entry.gated and not installed:
            # resting on its Sign in tag says why and what a click does (it wraps like the preview)
            from uvr6.ui.dialogs.gated_model import TAG_HINT

            tips[COL_STATUS] = tooltip_html([tr(TAG_HINT)])
        described = bool(entry.meta.best_for or entry.meta.short)
        return TableRow(
            key=entry.key,
            # nothing is left blank: a type or a repository nobody recorded reads N/A
            cells=(name, network, model_type or tr("N/A"), self.shown_repository(repository), license_name or tr("N/A")),
            installed=installed,
            available=self.is_available(entry),
            license_tag=license_tag(license_name),
            link=outside_repository_link(entry),
            tips=tips,
            preview="\n".join(lines),
            # a description is sentences (a paragraph each, they wrap), the other lines are a list
            preview_html=tooltip_html(lines if described else ["\n".join(lines)]),
            # the family beside the name under All Models, and the version under a family that has
            # several (Demucs v4, v3 ...), kept on the row for whoever asks it
            tag=network if (not chosen or network != chosen) else "",
            legacy_text=self._item_text(entry, installed),
            dim=dim,
            gated=entry.gated,
        )

    def hover_lines(self, entry) -> list:
        """What resting on a model's name shows. With a description in the catalog: what the model
        is best for and the short overview. Without one: the curated use case when there is one,
        the files, and what the publisher declared. Never anything made up."""
        from uvr6.ui.dialogs.gated_model import TAG_HINT

        meta = entry.meta
        # a model behind a sign-in ends with what a click on it does (not once it is installed)
        steps = [tr(TAG_HINT)] if entry.gated and not self._is_installed(entry) else []
        if meta.best_for or meta.short:
            lines = []
            if meta.best_for:
                lines.append(tr("Best for: {0}").format(meta.best_for))
            if meta.short:
                lines.append(meta.short)
            return lines + steps
        lines = [f.name for f in entry.files]
        use_line = U.describe(self.use_cases_of(entry), tr)
        if use_line:
            lines.insert(0, use_line)
        lines.extend(self.info_lines(entry))
        return lines + steps

    def hover_text(self, entry) -> str:
        """The hover preview of an entry as plain lines."""
        return "\n".join(self.hover_lines(entry))

    @staticmethod
    def info_lines(entry) -> list:
        """The publisher lines of a row's tooltip: who published it, the licence they declared (or
        that none was declared), and that the menu opens the page. Nothing for a row without metadata."""
        if not getattr(entry, "has_info", False):
            return []
        lines = []
        if entry.author:
            lines.append(tr("Published by {0}").format(entry.author))
        if entry.license_name:
            lines.append(tr("License: {0}").format(entry.license_name))
        elif entry.license_declared is False:
            lines.append(tr("License: none declared by the publisher"))
        else:
            lines.append(tr("License: not specified"))
        if entry.source_url or entry.license_url:
            lines.append(tr("Right click for the source page and the license"))
        return lines

    def entry_of(self, key):
        """The catalog entry with ``key`` (None when the catalog has none)."""
        if not key or self.catalog is None:
            return None
        return self.catalog.find(key) if hasattr(self.catalog, "find") else next((e for e in self.catalog.entries if e.key == key), None)

    def entry_at(self, pos: QPoint):
        item = self.list.itemAt(pos)
        if item is None or self.catalog is None:
            return None
        return self.entry_of(item.data(Qt.UserRole))

    def current_entry(self):
        """The entry of the table's current row (the row the arrows or the last click are on)."""
        return self.entry_of(self.list.current_key())

    def _row_menu(self, pos: QPoint) -> None:
        entry = self.entry_at(pos)
        if entry is None:
            return
        self._show_menu(self.row_menu(entry), self.list.viewport().mapToGlobal(pos))

    def _show_menu(self, menu, where: QPoint) -> None:
        menu.exec(where)

    def row_menu(self, entry):
        """The menu of a row: View Details, then the pages of the entry's publisher (View Source,
        View Model Repository and View License). An entry without a page is greyed out, and each
        page is asked for before it opens ("Open this page in your browser?")."""
        from PySide6.QtWidgets import QMenu

        from uvr6.ui.dialogs.model_details import is_web_link, repository_link

        # a menu must not stay with the page until UVR closes: the one before is deleted first
        # (as with the model lists)
        previous = getattr(self, "_row_menu_widget", None)
        if previous is not None:
            self._row_menu_widget = None
            previous.deleteLater()
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        self.get_model = None
        if entry.gated:
            # a model behind a sign-in: how to get it comes first
            self.get_model = QAction(tr("How to Get It..."), menu)
            self.get_model.setToolTip(tr("See how to get this model from its page and bring it into UVR."))
            self.get_model.triggered.connect(lambda: self.open_gated(entry))
            menu.addAction(self.get_model)
            menu.addSeparator()
        self.view_details = QAction(tr("View Details"), menu)
        self.view_details.setToolTip(tr("Show everything the catalog records about this model."))
        self.view_details.triggered.connect(lambda: self.open_details(entry))
        menu.addAction(self.view_details)
        self.view_source = QAction(tr("View Source"), menu)
        self.view_source.setEnabled(is_web_link(entry.source_url))
        self.view_source.setToolTip(tr("Open the page this model was published on."))
        self.view_source.triggered.connect(lambda: self.confirm_open(entry.source_url))
        menu.addAction(self.view_source)
        self.view_repository = QAction(tr("View Model Repository"), menu)
        self.view_repository.setEnabled(is_web_link(repository_link(entry)))
        self.view_repository.setToolTip(tr("Open the repository this model's files are kept in."))
        self.view_repository.triggered.connect(lambda: self.confirm_open(repository_link(entry)))
        menu.addAction(self.view_repository)
        if entry.license_name:
            label = tr("View License")
        elif entry.license_declared is False:
            label = tr("View License (none declared)")
        else:
            label = tr("View License (not specified)")
        self.view_license = QAction(label, menu)
        self.view_license.setEnabled(is_web_link(entry.license_url))
        self.view_license.setToolTip(tr("Open the license the publisher declared for this model."))
        self.view_license.triggered.connect(lambda: self.confirm_open(entry.license_url))
        menu.addAction(self.view_license)
        self._row_menu_widget = menu
        return menu

    def confirm_open(self, url) -> bool:
        """Ask "Open this page in your browser?" with the address, and open it on Open. Every outside
        page the Download Center offers goes through here: the menu and the maintainer link."""
        from uvr6.ui.dialogs import model_details

        return model_details.confirm_open(url, self)

    def _link_clicked(self, key) -> None:
        """The maintainer link of a row was clicked: its repository, after the question."""
        from uvr6.ui.dialogs.model_details import outside_repository_link

        entry = self.entry_of(key)
        if entry is not None:
            self.confirm_open(outside_repository_link(entry))

    # the calls below open a page at once (the question was asked by whoever calls them). Only an
    # https address is ever opened
    def open_source(self, entry) -> None:
        from uvr6.ui.dialogs.model_details import open_link

        open_link(entry.source_url)

    def open_repository(self, entry) -> None:
        from uvr6.ui.dialogs.model_details import open_link, repository_link

        open_link(repository_link(entry))

    def open_license(self, entry) -> None:
        from uvr6.ui.dialogs.model_details import open_link

        open_link(entry.license_url)

    def _gated_for_key(self, key) -> None:
        entry = self.entry_of(key)
        if entry is not None:
            self.open_gated(entry)

    def open_gated(self, entry):
        """How to get a model behind a sign-in: the steps, its page and Install Model. Returns the
        window, which is open and modal to the Settings Guide (a second click on the same model
        brings the open one forward)."""
        from uvr6.ui.dialogs import gated_model

        if entry is None or not entry.gated:
            return None
        self.gated_dialog = gated_model.open_for(self.ctx, entry, self, on_install=self._install_gated,
                                                 previous=self.gated_dialog)
        return self.gated_dialog

    def _install_gated(self, entry) -> None:
        """Install Model for the model's folder, opened by the main window (it owns that window)."""
        self.install_requested.emit(entry.meta.gated_arch or entry.arch)

    def _details_for_key(self, key) -> None:
        entry = self.entry_of(key)
        if entry is not None:
            self.open_details(entry)

    def open_details(self, entry=None):
        """View Details for ``entry`` (the current row's without one). Returns the dialog, which is
        open and modal to the Settings Guide, or None when there is no row to show."""
        from uvr6.ui.dialogs.model_details import ModelDetailsDialog

        entry = entry if entry is not None else self.current_entry()
        if entry is None:
            return None
        previous = self.details_dialog
        if previous is not None:
            self.details_dialog = None
            previous.close()
            previous.deleteLater()
        back_to = QApplication.focusWidget()
        dialog = ModelDetailsDialog(self.ctx, entry, self.family_of(entry).name, self._is_installed(entry), parent=self)
        self.details_dialog = dialog
        dialog.finished.connect(lambda _code=0, widget=back_to: self._details_closed(widget))
        dialog.open()
        return dialog

    def _details_closed(self, widget) -> None:
        """The keyboard goes back to where it was when View Details was opened."""
        try:
            if widget is not None and widget.window() is self.window() and widget.isVisible() and widget.isEnabled():
                widget.setFocus(Qt.OtherFocusReason)
        except RuntimeError:
            pass

    def _is_installed(self, entry) -> bool:
        key = entry.key
        installed = self._installed.get(key)
        if installed is None:
            installed = self._installed[key] = entry.is_installed(self.ctx.paths)
        return installed

    def _models_changed(self) -> None:
        """The installed set changed (a download here, a deletion, a rescan): the rows ask the disk again."""
        self._installed.clear()
        if self.catalog is not None and self.isVisible():
            self._populate()
        else:
            self._stale = True

    def family_name(self, entry) -> str:
        """The family shown beside a catalog row, in the names the rest of UVR uses."""
        return self.family_of(entry).name

    @staticmethod
    def _item_text(entry, installed: bool) -> str:
        text = entry.display_name
        if installed:
            text = tr("{text}   (installed)").format(text=text)
        return text

    def checked_entries(self) -> list:
        """Every ticked model that is not installed, in the order the table sorts by, whether or
        not a filter or the search shows its row right now. The Download button counts these."""
        if self.catalog is None or not self._ticked:
            return []
        return [e for e in self.sorted_entries(list(self.catalog.entries))
                if e.key in self._ticked and not self._is_installed(e) and self.is_available(e)]

    def is_ticked(self, entry) -> bool:
        return entry.key in self._ticked

    def set_ticked(self, entry, on: bool = True) -> None:
        """Tick or untick ``entry`` for download, whether or not its row is shown. An installed model
        cannot be ticked."""
        if on and (self._is_installed(entry) or not self.is_available(entry)):
            return
        row = self.list.rows_model.row_of(entry.key)
        if row >= 0:
            self.list.rows_model.set_ticked(row, on)
            return
        if on:
            self._ticked.add(entry.key)
        else:
            self._ticked.discard(entry.key)
        self._update_buttons()

    def _update_buttons(self) -> None:
        busy = self.worker is not None
        chosen = self.checked_entries()
        count = len(chosen)
        # a ticked model the filter, the search or the network list hides right now is still
        # downloaded: the button says how many of those there are, and its tooltip names every model
        hidden = sum(1 for e in chosen if self.list.rows_model.row_of(e.key) < 0)
        text = tr("Download {0} Model(s)").format(count) if count > 1 else tr("Download")
        if hidden:
            text = tr("{0} ({1} not shown by the filter)").format(tr("Download {0} Model(s)").format(count), hidden)
        # where the keyboard is before the buttons change (see the end of this method)
        focused = self.window().focusWidget()
        self.download_button.setEnabled(not busy and count > 0)
        reworded = text != self.download_button.text()
        self.download_button.setText(text)
        if reworded:
            self._reflow_buttons()      # longer words may need the second row, shorter ones give it back
        self.download_button.setToolTip(plain_tooltip("\n".join([tr("Selected for download:")] + [e.display_name for e in chosen]))
                                        if chosen else "")
        self.stop_button.setEnabled(busy)
        self.family.setEnabled(not busy)
        self.use_case.setEnabled(not busy)
        self.list.setEnabled(not busy)
        self.details_button.setEnabled(self.current_entry() is not None)
        self.refresh_button.setEnabled(not busy and not (self._loading is not None and still_running(self._loading)))
        # the keyboard follows the one button that acts: Download hands it to Stop when a download
        # starts and gets it back at the end. Qt would give it to the next enabled button, Manual
        # Downloads, and Enter or Space after Download would open that window
        if busy and focused is self.download_button:
            self.stop_button.setFocus(Qt.OtherFocusReason)
        elif not busy and focused is self.stop_button:
            (self.download_button if self.download_button.isEnabled() else self.list).setFocus(Qt.OtherFocusReason)
        elif not busy and focused is self.download_button and not self.download_button.isEnabled():
            self.list.setFocus(Qt.OtherFocusReason)     # nothing is left to download: the table has the keyboard

    # --- downloading --------------------------------------------------------------------------------
    def start_downloads(self) -> None:
        if self.worker is not None:
            return
        self._queue = self.checked_entries()
        self._queue_total = len(self._queue)
        if not self._queue:
            return
        self._installed_paths: list[str] = []
        self._end_note = ""
        self._started_at = time.time()
        self._next_download()

    def _next_download(self) -> None:
        if not self._queue:
            self._finish_queue()
            return
        from uvr6.models.download import ModelDownloader

        entry = self._queue.pop(0)
        self.worker = DownloadWorker(entry, ModelDownloader(), self)
        self.worker.set_progress_callback(self._on_progress)
        self.worker.finished_ok.connect(self._on_entry_done)
        self.worker.failed.connect(self._on_entry_failed)
        self.worker.finished.connect(self._reap_worker)
        position = self._queue_total - len(self._queue)
        prefix = f"[{position}/{self._queue_total}] " if self._queue_total > 1 else ""
        self.status.setText(tr("{0}Downloading {1}...").format(prefix, entry.display_name))
        self.status_changed.emit(tr("Downloading {display_name}...").format(display_name=entry.display_name))
        self.progress.setValue(0)
        self._current_prefix = prefix
        self._current_entry = entry
        self._stopping = False
        self._entry_over = False
        self._update_buttons()
        self.worker.start()

    def _on_progress(self, p) -> None:
        self.progress.setValue(int(p.overall_fraction * 1000))
        if self._stopping:
            return                  # "Stopping..." stays until the download says it stopped
        done = human_size(p.bytes_done)
        total = human_size(p.bytes_total) if p.bytes_total else "?"
        speed = f"{human_size(p.speed_bps)}/s" if p.speed_bps else ""
        eta = tr("{0} left").format(human_time(p.eta_seconds)) if p.eta_seconds is not None else ""
        resumed = tr(" (resumed)") if p.resumed_from else ""
        item = tr("Item {0}/{1}").format(p.file_index + 1, p.file_count) if p.file_count > 1 else ""
        parts = [x for x in (item, p.file_name, f"{done} / {total}", speed, eta) if x]
        self.status.setText(f"{self._current_prefix}" + "   ".join(parts) + resumed)

    def _on_entry_done(self, installed: list) -> None:
        self._installed_paths += installed
        self._entry_over = True
        name = self._current_entry.display_name
        if installed:
            self.status_changed.emit(tr("Installed {name}.").format(name=name))
        else:
            # nothing was missing: the line says so, in place of the last progress figures
            self._end_note = tr("{name}: {message}").format(name=name, message=tr(c.FILE_EXISTS))
            self.status.setText(self._end_note)
            self.status_changed.emit(self._end_note)
        if self._stopping:
            self._queue = []        # Stop was pressed as this model finished: the ones after it do not start
        self.progress.setValue(1000)

    def _on_entry_failed(self, message: str, cancelled: bool) -> None:
        name = self._current_entry.display_name
        self._entry_over = True
        # the sentence is kept for the end of the queue: the models after this one write over it, and
        # the last word must not be "Models installed" with a model left out
        if cancelled:
            self._end_note = tr("Download stopped. {0} can be resumed later.").format(name)
            self.status_changed.emit(tr("{status}: {name}").format(status=tr(c.DOWNLOAD_STOPPED), name=name))
            self._queue = []
        else:
            self._end_note = tr("{name}: {message}").format(name=name, message=message)
            self.status_changed.emit(tr("{status}: {name}. {message}").format(status=tr(c.DOWNLOAD_FAILED), name=name, message=message))
            if self._stopping:
                self._queue = []    # Stop was pressed as this model failed
        self.status.setText(self._end_note)
        self.progress.setValue(0)

    def _reap_worker(self) -> None:
        self.worker = None
        self._stopping = False
        if not self._queue:
            self._update_buttons()
        self._next_download()

    def _finish_queue(self) -> None:
        installed = list(self._installed_paths) if hasattr(self, "_installed_paths") else []
        self._update_buttons()
        if installed:
            elapsed = human_time(time.time() - self._started_at)
            self.status.setText(tr("{0} file(s) installed in {1}. Refreshing model data...").format(len(installed), elapsed))
            self._after_install(installed)
        else:
            self._populate()
            if self._end_note:
                self.status.setText(self._end_note)

    def _after_install(self, installed: list[str]) -> None:
        """Refresh the model tables after a completed download, as UVR5 does."""
        paths, metadata, registry = self.ctx.paths, self.ctx.metadata, self.ctx.registry

        def work():
            from uvr6.models.catalog import refresh_model_tables

            return refresh_model_tables(paths, metadata)

        # One rescan and one family pass per download (the window's folder watcher may already have
        # rescanned when the file landed): the tables refreshed means every family is looked up again,
        # with the cached hashes, so a model that arrived before its table entry gets its family.
        def done(result):
            registry.reload_name_mappers()
            changed = registry.refresh()
            self._installed.clear()
            if result.get("updated"):
                self.ctx.signals.metadata_changed.emit()
            elif changed:
                self.ctx.signals.models_changed.emit()
            self.models_installed.emit(installed)
            self._populate()
            if self.worker is not None:
                return              # the next download was started meanwhile: the line is its own
            if self._end_note:
                self.status.setText(self._end_note)     # a model failed or was stopped: that is the last word
            elif result.get("errors"):
                self.status.setText(tr("Models installed. The model data tables could not be refreshed (offline?)."))
            else:
                self.status.setText(tr("Models installed and model data refreshed."))

        def fail(message):
            self._installed.clear()
            if registry.refresh():
                self.ctx.signals.models_changed.emit()
            self.models_installed.emit(installed)
            self._populate()
            if self.worker is None:
                self.status.setText(self._end_note or tr("Models installed."))

        self._tables_worker = FunctionWorker(work, self, on_done=done, on_fail=fail)
        self._tables_worker.start()

    def stop_download(self) -> None:
        """Stop is said once. A second press, or one that lands after the download has said how
        it ended, never writes "Stopping..." over that sentence."""
        if self.worker is None or self._stopping:
            return
        self._stopping = True
        if self._entry_over:
            self._queue = []        # this model is through: the ones after it do not start
        else:
            self.worker.stop()
            self.status.setText(tr("Stopping..."))

    def is_downloading(self) -> bool:
        return self.worker is not None

    def detach_workers(self) -> None:
        """The window is closing: a catalog fetch still in flight finishes without us."""
        if self._loading is not None:
            self._loading.detach()
            self._loading = None

    # --- manual downloads -------------------------------------------------------------------------
    def open_manual_downloads(self) -> None:
        dialog = ManualDownloadsDialog(self.ctx, self.catalog, self)
        dialog.exec()
        dialog.deleteLater()        # a closed window is not kept with the page


def matches_every_word(needle: str, haystack: str) -> bool:
    """Every word of the search is somewhere in the text, as the Help Guide's search does: "roformer
    vocals" finds a model whose network says Roformer and whose name says Vocals. Whatever a
    search for the whole phrase would find, this finds too."""
    return all(word in haystack for word in needle.split())


class ManualDownloadsDialog(QDialog):
    """UVR5 "Manual Downloads": every known model with its link, for people who download by hand."""

    def __init__(self, ctx: UIContext, catalog=None, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.setWindowTitle(tr("Manual Downloads"))
        from uvr6.ui.windows import fit_minimum

        fit_minimum(self, theme.pixel(720), theme.pixel(480))     # never more than the screen has
        from uvr6.ui.windows import surface_margins

        side, top = surface_margins()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(side, top, side, top)
        layout.setSpacing(theme.current().panel_gap)
        layout.addWidget(title_label("Manual Downloads"))
        layout.addWidget(hint_label("Pick a model, open its link in your browser and save the file into the folder shown. "
                                    "Yaml configs go next to the models in the config folder."))
        self.search = SearchField("Filter by name")
        self.search.textChanged.connect(self._populate)
        i18n.bind_text(self.search, "Filter by name", "setAccessibleName")
        layout.addWidget(self.search)
        self.list = QListWidget()
        i18n.bind_text(self.list, "Manual downloads", "setAccessibleName")
        self.list.currentItemChanged.connect(lambda *_: self._update_details())
        layout.addWidget(self.list, 1)
        self.details = hint_label("")
        self.details.setTextFormat(Qt.PlainText)      # file names and folders of the online list, never markup
        self.details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.details)
        buttons = QHBoxLayout()
        self.open_button = QPushButton(tr("Open Link"))
        self.open_button.clicked.connect(self._open_link)
        self.copy_button = QPushButton(tr("Copy Link"))
        self.copy_button.clicked.connect(self._copy_link)
        self.folder_button = QPushButton(tr("Open Model Folder"))
        self.folder_button.clicked.connect(self._open_folder)
        close = QPushButton(tr("Close"))
        close.clicked.connect(self.accept)
        for b in (self.open_button, self.copy_button, self.folder_button):
            buttons.addWidget(b)
        buttons.addStretch(1)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        # Enter in the filter field must not press a button Qt picked (Open Link would open the
        # first model's page in the browser). Enter on a focused button still clicks it
        # (accessibility.EnterActivatesButtons), Escape still closes.
        from uvr6.ui.dialogs.settings_dialog import no_auto_defaults

        no_auto_defaults(self)

        from uvr6.models.catalog import load_manual_download_list

        try:
            self.entries = load_manual_download_list(ctx.paths, catalog)
        except Exception as e:  # a broken json must not take the dialog down
            self.entries = []
            self.details.setText(str(e))
        self._populate()

    def _populate(self) -> None:
        needle = self.search.text().strip().lower()
        self.list.clear()
        for entry in self.entries:
            if needle and not matches_every_word(needle, entry.name.lower()):
                continue
            item = QListWidgetItem(entry.name)
            item.setData(Qt.UserRole, entry.key)
            self.list.addItem(item)
        if self.list.count():
            self.list.setCurrentRow(0)
        self._update_details()

    def _current(self):
        item = self.list.currentItem()
        if item is None:
            return None
        key = item.data(Qt.UserRole)
        for entry in self.entries:
            if entry.key == key:
                return entry
        return None

    def _update_details(self) -> None:
        entry = self._current()
        if entry is None:
            self.details.setText("")
            return
        if getattr(entry, "gated", False):
            from uvr6.ui.dialogs.gated_model import file_text

            # nothing here can be downloaded by a link: its page, the file to get there, and Install Model
            self.details.setText(tr("Sign in on the model page to download {file}, then bring it into UVR with Install "
                                    "Model.").format(file=file_text(entry)) + "\n" + entry.meta.gated_page)
            return
        lines = [f"{f.name}  ->  {os.path.dirname(str(f.dest_for(self.ctx.paths)))}" for f in entry.files]
        self.details.setText("\n".join(lines))

    def _links(self) -> list[str]:
        entry = self._current()
        if entry is not None and getattr(entry, "gated", False):
            return [entry.meta.gated_page] if entry.meta.gated_page else []
        return [f.url for f in entry.files] if entry else []

    def _open_link(self) -> None:
        # through the one check the other links pass: an https address opens in the browser,
        # anything else (a file address, another scheme) is never handed to the system
        from uvr6.ui.dialogs.model_details import open_link

        for url in self._links():
            open_link(url)

    def _copy_link(self) -> None:
        links = self._links()
        if links:
            QApplication.clipboard().setText("\n".join(links))
            self.details.setText(tr("Copied {0} link(s) to the clipboard.").format(len(links)))

    def _open_folder(self) -> None:
        entry = self._current()
        if entry and entry.files:
            folder = os.path.dirname(str(entry.files[0].dest_for(self.ctx.paths)))
            os.makedirs(folder, exist_ok=True)
            open_path(folder)
