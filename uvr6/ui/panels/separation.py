"""The Separation panel: every single model workflow in one place.

UVR5 made VR, MDX-Net and Demucs separate top level modes. UVR6 lists all
installed models in one picker and keeps the architecture visible where
it helps instead of making the user choose it first: each row of the
picker shows the model name with its family dim at the right (VR,
MDX-Net, MDX23C, BS-Roformer, Mel-Band Roformer, SCNet, Bandit, Demucs v4
...), resolved from its metadata by ``uvr6.models.families``. A small
filter button beside the picker narrows the list to one family for big
libraries. Picking a model sets ``chosen_process_method`` to the method
that runs it (VR Architecture, MDX-Net or Demucs) and the matching model
key (vr_model, mdx_net_model, demucs_model), so presets, the pipeline and
the saved settings behave exactly as in UVR5.

The grid never moves:

    CHOOSE MODEL [picker][filter]   OUTPUT STEMS                 SELECT SAVED SETTINGS
    [ ] GPU Conversion   [ ] Sample Mode
    Advanced Controls                                                      SCNet   v

Output Stems says what comes out. For a two stem model it is one choice
(Vocals + Instrumental, Vocals Only, Instrumental Only) that writes the
two "Only" flags UVR5 kept as check boxes. For a multi stem model it is
the stem picker (All Stems or one stem), and the "Only" pair for a single
stem sits in the Advanced Controls drawer, under the architecture tuning,
which changes with the family of the chosen model. The bar names the
family at its right end.

The drawer holds three controls: the family's two tuning
boxes (window size and aggression for VR, segment size and overlap for
the MDX-Net families, segment and overlap for Demucs) and the Inference
Enhancements button, which opens a popup with TTA, Shift Averaging, the
BigShifts passes, Demucs' own Shifts and the pass count, as the
architecture supports them (``uvr6.ui.widgets.enhancements``). The batch
sizes the performance profile decides live on the Settings Guide pages
that "More Model Settings..." opens, locked there by the profile.
"""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QEvent, QRect, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QHBoxLayout, QLabel, QListView, QMenu, QSizePolicy, QStackedLayout, QStyleOptionViewItem,
    QWidgetAction, QWidget,
)

from uvr6 import constants as c
from uvr6.models import families as F
from uvr6.models import use_cases as U
from uvr6.models.families import ModelFamily
from uvr6.ui import i18n, popup_motion, theme
from uvr6.ui import strings as S
from uvr6.ui.context import UIContext
from uvr6.ui.i18n import tr, tr_noop
from uvr6.ui.panels.base import BAND_BOTH, DrawerSection, ModePanel
from uvr6.ui.profile_locks import apply_profile_locks
from uvr6.ui.widgets.common import (SWITCH_OFF, SWITCH_ON, IconButton, OptionCombo, SwitchCombo, hint_label, plain_tooltip, set_flag,
                                    switch_label, switch_value)
from uvr6.ui.widgets.enhancements import EnhancementsButton, EnhancementsPopup
from uvr6.ui.widgets.family_delegate import FAMILY_ROLE, FAVORITE_ROLE, STARRABLE_ROLE, FamilyDelegate
from uvr6.ui.widgets.numeric import NumberCombo, number_presets

MODEL_KEYS = {c.VR_ARCH_PM: "vr_model", c.MDX_ARCH_TYPE: "mdx_net_model", c.DEMUCS_ARCH_TYPE: "demucs_model"}
METHOD_OF_ARCH = {c.VR_ARCH_TYPE: c.VR_ARCH_PM, c.MDX_ARCH_TYPE: c.MDX_ARCH_TYPE, c.DEMUCS_ARCH_TYPE: c.DEMUCS_ARCH_TYPE}
ARCH_OF_METHOD = {v: k for k, v in METHOD_OF_ARCH.items()}
SEPARATION_METHODS = tuple(MODEL_KEYS)

# the help of the TTA and shift averaging controls lives in uvr6.ui.help_topics

FILTER_LABELS = {
    F.GROUP_ALL: "All Architectures", F.GROUP_VR: "VR", F.GROUP_MDX: "MDX", F.GROUP_DEMUCS: "Demucs", F.GROUP_SCNET: "SCNet",
    F.GROUP_BANDIT: "Bandit", F.GROUP_ROFORMER: "Roformer",
}
# the Best For filters of the picker: All, then the curated purposes a separation model can have
# (Restoration is Apollo's, an audio tool, so it is not here)
USE_CASE_FILTERS = (U.ALL_USE_CASES, U.VOCAL, U.INSTRUMENTAL, U.KARAOKE, U.FULL_BAND, U.CLEANUP)
USE_CASE_FILTER_LABELS = {U.ALL_USE_CASES: U.ALL_LABEL, **{k: U.LABELS[k] for k in USE_CASE_FILTERS if k}}
# the headings of the filter menu: quiet, never clickable
MENU_ARCHITECTURE = tr_noop("Architecture")
MENU_BEST_FOR = tr_noop("Best For")
MENU_FAVORITES = tr_noop("Favorites")
ENTRY_ROLE = Qt.UserRole


def demucs_stem_options(info: dict | None) -> list[str]:
    """The Output Stems list for a Demucs model: All Stems and every stem the model makes, any
    number of them. The standard four and six stem models keep UVR5's order (Vocals first); a
    model with stems of its own (a drum splitter, a custom model) lists them as its file does."""
    if not info:
        return list(c.DEMUCS_4_STEM_OPTIONS)
    if info.get("stem_count") == 2:
        return list(c.DEMUCS_2_STEM_OPTIONS)
    if info.get("custom_stems"):
        return [c.ALL_STEMS, *info["custom_stems"]]
    stems = [str(stem) for stem in info.get("stems") or []]
    for options in (c.DEMUCS_4_STEM_OPTIONS, c.DEMUCS_6_STEM_OPTIONS):
        if stems and sorted(stems) == sorted(options[1:]):
            return list(options)
    if len(stems) >= 3:
        return [c.ALL_STEMS, *stems]
    return list(c.DEMUCS_6_STEM_OPTIONS if info.get("stem_count") == 6 else c.DEMUCS_4_STEM_OPTIONS)


@dataclass(frozen=True)
class ModelEntry:
    arch: str
    name: str
    family: ModelFamily
    use_cases: tuple = ()           # curated (uvr6.models.use_cases), () when unknown
    basename: str = ""              # the file name without extension: the stable identity a favorite is kept by

    @property
    def method(self) -> str:
        return METHOD_OF_ARCH[self.arch]

    @property
    def identity(self) -> tuple[str, str]:
        return self.arch, self.basename or self.name

    def describe(self) -> str:
        """One tooltip line: the family, and the use case when it is known."""
        parts = [self.family.badge]
        line = U.describe(self.use_cases, tr)
        if line:
            parts.append(line)
        return "   ".join(parts)


class FamilyModelCombo(OptionCombo):
    """The unified model picker: every model with its family, a filter, and the action rows."""

    action_triggered = Signal(str)
    entry_selected = Signal(object)   # ModelEntry, or None for the placeholder

    favorite_toggled = Signal(object)  # ModelEntry whose favorite state the user flipped from the list

    def __init__(self, placeholder: str = c.CHOOSE_MODEL, parent=None):
        super().__init__(parent=parent)
        self.placeholder = placeholder
        self._entries: list[ModelEntry] = []
        self._actions: list[str] = []
        self._filter = F.GROUP_ALL
        self._use_filter = U.ALL_USE_CASES
        self._favorites_only = False
        self._is_favorite = lambda entry: False     # set_favorites gives the real test
        self._current: ModelEntry | None = None
        self._popup_width: int | None = None   # the widest row, measured once per list and per theme
        self._rebuild_after_popup = False      # the favorites changed while the list was open
        self.delegate = FamilyDelegate(self)
        self.delegate.on_star = self._on_star
        self.setItemDelegate(self.delegate)
        # callable() -> the longest name the Download Center lists (the panel gives it): the list's
        # name allowance is measured from it, see name_allowance
        self.longest_listed_name = None
        view = self.view()
        if isinstance(view, QListView):
            # every row is one height (the separator is a line across a row of that height), so the
            # list lays out a library of hundreds of models from one measurement
            view.setUniformItemSizes(True)
            view.setContextMenuPolicy(Qt.CustomContextMenu)
            view.customContextMenuRequested.connect(self._row_menu)
            view.setMouseTracking(True)
            # a click on a row's star toggles the favorite and nothing else: this filter sees the
            # click before the combo's own (which would choose the model and close the list)
            view.viewport().installEventFilter(self)
        self.currentIndexChanged.connect(self._on_index_changed)
        theme.notifier.changed.connect(self._forget_popup_width)

    # --- the star ---------------------------------------------------------------------------------
    def star_rect(self, row: int) -> QRect | None:
        """Where the star of ``row`` sits in the popup's viewport (None for a row without one)."""
        view = self.view()
        index = self.model().index(row, 0)
        if not self.delegate.can_star(index):
            return None
        return self.delegate.star_rect(view.visualRect(index), view.fontMetrics())

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        view = self.view()
        if obj is view.viewport() and event.type() in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease,
                                                       QEvent.MouseButtonDblClick):
            if event.button() == Qt.LeftButton:
                pos = event.position().toPoint()
                index = view.indexAt(pos)
                if index.isValid() and self.delegate.star_hit(index, view.visualRect(index), pos, view.fontMetrics()):
                    if event.type() == QEvent.MouseButtonRelease:
                        self._on_star(index)
                    return True
        return super().eventFilter(obj, event)

    def _on_star(self, index) -> None:
        entry = index.data(ENTRY_ROLE)
        if isinstance(entry, ModelEntry):
            self.favorite_toggled.emit(entry)

    def hidePopup(self) -> None:  # noqa: N802
        super().hidePopup()
        if self._rebuild_after_popup:
            self._rebuild_after_popup = False
            self.refresh_favorites()

    # --- favorites ----------------------------------------------------------------------------
    def set_favorites(self, is_favorite) -> None:
        """``is_favorite(entry) -> bool``; the list is rebuilt so the stars and the order follow."""
        self._is_favorite = is_favorite
        self.refresh_favorites()

    def refresh_favorites(self) -> None:
        """The favorites changed. With the list open the stars change in place and the rows stay
        where they are (a row jumping to the top under the mouse would be a surprise); the order
        follows when the list closes."""
        view = self.view()
        if view is not None and view.isVisible():
            for row in range(self.count()):
                entry = self.itemData(row, ENTRY_ROLE)
                if isinstance(entry, ModelEntry):
                    self.setItemData(row, bool(self._is_favorite(entry)), FAVORITE_ROLE)
            view.viewport().update()
            self._rebuild_after_popup = True
            return
        wanted = (self._current.arch, self._current.name) if self._current else None
        self._rebuild()
        self.select(wanted[0], wanted[1]) if wanted else self.select(None, None)

    def set_favorites_only(self, on: bool) -> None:
        on = bool(on)
        if on == self._favorites_only:
            return
        self._favorites_only = on
        self.refresh_favorites()

    def favorites_only(self) -> bool:
        return self._favorites_only

    def _row_menu(self, pos) -> None:
        """Right click on a model row: add it to or remove it from the favorites."""
        view = self.view()
        index = view.indexAt(pos)
        entry = index.data(ENTRY_ROLE) if index.isValid() else None
        if not isinstance(entry, ModelEntry):
            return
        menu = QMenu(view)
        text = tr("Remove from Favorites") if self._is_favorite(entry) else tr("Add to Favorites")
        menu.addAction(text, lambda: self.favorite_toggled.emit(entry))
        menu.exec(view.viewport().mapToGlobal(pos))
        menu.deleteLater()          # a menu made per click goes with the click

    # --- content ----------------------------------------------------------------------------
    def set_entries(self, entries: list[ModelEntry], actions: list[str], current: tuple[str, str] | None = None) -> None:
        from uvr6.models.families import name_sort_key

        # by network tag A to Z, then by the name the list shows within a network, natural and case
        # blind, as the Ensemble list. families.name_sort_key
        self._entries = sorted(entries, key=lambda e: (name_sort_key(e.family.badge or e.arch),
                                                       name_sort_key(e.name), e.arch.casefold()))
        self._actions = list(actions)
        wanted = current if current is not None else ((self._current.arch, self._current.name) if self._current else None)
        self._rebuild()
        self.select(wanted[0], wanted[1]) if wanted else self.select(None, None)

    def set_filter(self, group: str) -> None:
        if group == self._filter:
            return
        self._filter = group
        wanted = (self._current.arch, self._current.name) if self._current else None
        self._rebuild()
        self.select(wanted[0], wanted[1]) if wanted else self.select(None, None)

    def filter_group(self) -> str:
        return self._filter

    def set_use_case_filter(self, use_case: str) -> None:
        """Narrow the picker to one use case (U.VOCAL ...); '' shows every model. Combines with the family."""
        if use_case == self._use_filter:
            return
        self._use_filter = use_case
        wanted = (self._current.arch, self._current.name) if self._current else None
        self._rebuild()
        self.select(wanted[0], wanted[1]) if wanted else self.select(None, None)

    def use_case_filter(self) -> str:
        return self._use_filter

    def visible_entries(self) -> list[ModelEntry]:
        """The entries the filters let through, the favorites first (the user's own short list sits
        at the top of All Models), each group in natural order."""
        shown = [e for e in self._entries if e.family.in_group(self._filter) and U.matches(e.use_cases, self._use_filter)]
        starred = [e for e in shown if self._is_favorite(e)]
        if self._favorites_only:
            return starred
        return starred + [e for e in shown if e not in starred]

    def favorite_count(self) -> int:
        return sum(1 for e in self._entries if self._is_favorite(e))

    def entries(self) -> list[ModelEntry]:
        return list(self._entries)

    def _rebuild(self) -> None:
        self.blockSignals(True)
        self.clear()
        self.addItem(self.placeholder)
        starred_rows = 0
        for entry in self.visible_entries():
            favorite = self._is_favorite(entry)
            if starred_rows and not favorite and not self._favorites_only and self.count() - 1 == starred_rows:
                self.insertSeparator(self.count())      # the favorites, a line, then the rest
            self.addItem(entry.name)
            row = self.count() - 1
            self.setItemData(row, entry, ENTRY_ROLE)
            self.setItemData(row, entry.family.badge, FAMILY_ROLE)
            self.setItemData(row, bool(favorite), FAVORITE_ROLE)
            self.setItemData(row, True, STARRABLE_ROLE)
            # the full name (an elided row is one hover away) and what it is best for, never in the row
            # a display name can come from a name mapper refreshed online: the characters, never markup
            self.setItemData(row, plain_tooltip(f"{entry.name}   {entry.describe()}"), Qt.ToolTipRole)
            if favorite:
                starred_rows += 1
        if self._actions:
            self.insertSeparator(self.count())
            for action in self._actions:
                self.addItem(action)
        self.blockSignals(False)
        self._popup_width = None

    # --- selection ---------------------------------------------------------------------------
    def find_entry(self, arch: str | None, name: str | None) -> ModelEntry | None:
        for entry in self._entries:
            if entry.arch == arch and entry.name == name:
                return entry
        return None

    def _row_of(self, entry: ModelEntry | None) -> int:
        if entry is None:
            return 0
        for row in range(self.count()):
            if self.itemData(row, ENTRY_ROLE) == entry:
                return row
        return -1

    def select(self, arch: str | None, name: str | None) -> ModelEntry | None:
        """Select a model without emitting. Returns the entry, or None for the placeholder.

        A model hidden by the filter stays current but the box shows the placeholder."""
        entry = self.find_entry(arch, name)
        row = self._row_of(entry)
        self.blockSignals(True)
        self.setCurrentIndex(max(row, 0))
        self.blockSignals(False)
        self._current = entry
        return entry

    def current_entry(self) -> ModelEntry | None:
        return self._current

    def current_model(self) -> str:
        return self._current.name if self._current else self.placeholder

    def _last_walkable_row(self) -> int:
        """The last model row: the keys and the wheel on the closed box never reach an action row
        (the walk is OptionCombo's)."""
        last = 0
        for row in range(self.count()):
            if isinstance(self.itemData(row, ENTRY_ROLE), ModelEntry):
                last = row
        return last

    def _on_index_changed(self, index: int) -> None:
        text = self.itemText(index)
        if text in self._actions:
            self.select(self._current.arch, self._current.name) if self._current else self.select(None, None)
            if not self._navigating:
                self.action_triggered.emit(text)
            return
        entry = self.itemData(index, ENTRY_ROLE)
        if index == 0:
            entry = None
        if entry is None and text != self.placeholder:
            return   # the separator row
        self._current = entry
        self.entry_selected.emit(entry)

    def _forget_popup_width(self) -> None:
        self._popup_width = None

    # --- the list's width ------------------------------------------------------------------------
    # A list only as wide as its box would cut the names and the family tags, and the family tag
    # must always be visible. So this one list grows
    # past its box, to the right: as wide as its widest row needs (name, family tag, margins), a
    # name counted up to the allowance, and never past the window (popup_motion.wide_list_span).
    # A name that still does not fit is cut in its middle, the family tag never.
    NAME_ALLOWANCE_FACTOR = 2      # the name allowance: this many times the Download Center's longest name

    def name_allowance(self) -> tuple[int, int] | None:
        """The most of a name the list makes room for, as (characters, pixels in the list's font):
        twice the longest name the Download Center lists, read from the catalog. None when no
        catalog can be read (the list is then as wide as its widest row, inside the window)."""
        longest = ""
        if self.longest_listed_name is not None:
            try:
                longest = str(self.longest_listed_name() or "")
            except Exception:  # noqa: BLE001 - a list that cannot be read never keeps the picker shut
                longest = ""
        if not longest:
            return None
        metrics = self.view().fontMetrics()
        factor = self.NAME_ALLOWANCE_FACTOR
        return factor * len(longest), factor * metrics.horizontalAdvance(longest)

    def _widest_row(self) -> int:
        """The width the widest row needs (name, family tag, the row's own margins, the list's frame
        and scroll bar), a name counted up to the allowance. Measured once per list and per theme."""
        if self._popup_width is None:
            delegate = self.itemDelegate()
            view = self.view()
            view.ensurePolished()
            metrics = view.fontMetrics()
            option = QStyleOptionViewItem()
            option.font = view.font()
            model = self.model()
            allowance = self.name_allowance()
            widest = bare = 0
            for row in range(self.count()):
                hint = delegate.sizeHint(option, model.index(row, 0)).width()
                bare = max(bare, hint)
                if allowance is not None:
                    hint -= max(0, metrics.horizontalAdvance(self.itemText(row)) - allowance[1])
                widest = max(widest, hint)
            # the list's own measure counts the padding the theme gives every row, which the bare
            # option above does not know: without it the longest name would be cut
            # in a list with room to spare
            widest += max(0, view.sizeHintForColumn(0) - bare)
            # around the rows: the list's edge and padding on both sides, and its scroll bar
            around = 2 * (theme.pixel(4) + 1) + view.verticalScrollBar().sizeHint().width() + theme.pixel(2)
            self._popup_width = widest + max(theme.pixel(24), around)
        return self._popup_width

    def wanted_list_width(self) -> int:
        """What popup_motion.place_combo_popup asks: the width the rows need, before the window's limit."""
        return self._widest_row()

    def popup_width(self) -> int:
        """How wide the list opens: what its widest row needs, at least the picker's own width and
        at most the inside of the window."""
        return popup_motion.wide_list_span(self, self._widest_row())[1]

    def showPopup(self) -> None:  # noqa: N802
        self.view().setMinimumWidth(self.popup_width())
        self.view().setTextElideMode(Qt.ElideMiddle)
        super().showPopup()


# TTA as a choice: the one boolean, shown as Off or On. The words and the two
# conversions are the shared ones of uvr6.ui.widgets.common (Apollo's TTA and Clock Drift Correction
# read the same way), under this panel's own names.
TTA_OFF = SWITCH_OFF
TTA_ON = SWITCH_ON
tta_value = switch_value
tta_label = switch_label

# Process Left and Right Separately in the Inference Enhancements popup (the Settings Guide's check box
# says it in full), and its word on the popup's button when it is on (with its shorter form)
SPLIT_CHANNELS_LABEL = tr_noop("Left and Right Separately")
SPLIT_CHANNELS_FACE = tr_noop("L/R Separately")
SPLIT_CHANNELS_FACE_SHORT = tr_noop("L/R")


class SeparationPanel(ModePanel):
    """One grid for every single model architecture."""

    # Three equal columns, the drawer's own: Choose Model (with its filter button inside the
    # column), Output Stems and Select Saved Settings stand exactly over the three drawer
    # controls, edge for edge and centre for centre.
    WEIGHTS = None
    model_changed = Signal(str, str)   # arch, model name (c.CHOOSE_MODEL when none)

    def __init__(self, ctx: UIContext, parent=None):
        super().__init__(ctx, c.MDX_ARCH_TYPE, parent)
        binder = ctx.binder
        self._method = c.MDX_ARCH_TYPE
        self._info: dict | None = None
        self.is_mdx_c = False
        self.multi_stem = False

        # --- row 0: the model picker with its filter button, the stems, the saved settings ---
        self.model_combo = FamilyModelCombo(c.CHOOSE_MODEL)
        self.model_combo.longest_listed_name = self._longest_listed_name
        self._read_longest_name_ahead()
        self.filter_button = IconButton("sliders.svg")
        i18n.bind_text(self.filter_button, "Filter the model list", "setAccessibleName")
        self.filter_button.setProperty("active", "false")   # "true" while a filter narrows the list
        self.filter_button.setAccessibleName(tr("Filter the model list"))
        self.ctx.hints.topic(self.filter_button, "model_filter")
        self.filter_button.clicked.connect(self._open_filter_menu)
        self._filter_keys = list(F.FILTER_GROUPS)
        # the filter menu: three sections under quiet headings (Architecture, Best For, Favorites),
        # stronger dividers between them, nothing clickable but the choices
        self.filter_menu = popup_motion.ScrollingMenu(self)
        self.filter_menu.setProperty("role", "filter")
        # the one menu that may run past the window's bottom, so it shows whole under its button,
        # stopping at the screen's bottom and scrolling on a short screen
        self.filter_menu.setProperty(popup_motion.PAST_WINDOW, True)
        self.filter_menu.setToolTipsVisible(True)      # the full model name of the elided favorites line
        self._menu_headings: dict[str, QLabel] = {}
        self._add_menu_heading(MENU_ARCHITECTURE)
        self._filter_actions: dict[str, QAction] = {}
        group = QActionGroup(self.filter_menu)
        group.setExclusive(True)
        for key in self._filter_keys:
            action = QAction(self.filter_menu)
            action.setCheckable(True)
            action.setChecked(key == F.GROUP_ALL)
            action.setData(key)
            action.triggered.connect(lambda _checked=False, k=key: self.set_filter(k))
            group.addAction(action)
            self.filter_menu.addAction(action)
            self._filter_actions[key] = action
        # Best For: what a model is for, combined with the architecture
        self.filter_menu.addSeparator()
        self._add_menu_heading(MENU_BEST_FOR)
        self._use_case_actions: dict[str, QAction] = {}
        use_group = QActionGroup(self.filter_menu)
        use_group.setExclusive(True)
        for key in USE_CASE_FILTERS:
            action = QAction(self.filter_menu)
            action.setCheckable(True)
            action.setChecked(key == U.ALL_USE_CASES)
            action.setData(key)
            action.triggered.connect(lambda _checked=False, k=key: self.set_use_case_filter(k))
            use_group.addAction(action)
            self.filter_menu.addAction(action)
            self._use_case_actions[key] = action
        # Favorites: the favorites alone, and the star of the chosen model (the star in the list is
        # the main way; this line is the keyboard's)
        self.filter_menu.addSeparator()
        self._add_menu_heading(MENU_FAVORITES)
        self.favorites_action = QAction(self.filter_menu)
        self.favorites_action.setCheckable(True)
        self.favorites_action.triggered.connect(lambda checked=False: self.set_favorites_only(bool(checked)))
        self.filter_menu.addAction(self.favorites_action)
        self.favorite_current_action = QAction(self.filter_menu)
        self.favorite_current_action.setCheckable(True)
        self.favorite_current_action.triggered.connect(lambda _checked=False: self._toggle_current_favorite())
        self.filter_menu.addAction(self.favorite_current_action)
        i18n.bind(self.filter_menu, self._retranslate_filter)
        self._filter_active = False
        self._mark_filter()          # the button tells a screen reader its state from the start
        self.model_combo.favorite_toggled.connect(self._toggle_favorite)
        self.model_combo.set_favorites(self._is_favorite)
        store = getattr(self.ctx, "favorites", None)
        if store is not None:
            store.changed.append(self._on_favorites_changed)
        model_cell = QWidget(self)
        cell_layout = QHBoxLayout(model_cell)
        cell_layout.setContentsMargins(0, 0, 0, 0)
        cell_layout.addWidget(self.model_combo, 1)
        cell_layout.addWidget(self.filter_button)
        self.model_cell_layout = cell_layout
        model_cell.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.model_box = self.labeled(S.CHOOSE_MODEL_MAIN_LABEL, model_cell, topic="choose_model")
        self.ctx.hints.topic(self.model_combo, "choose_model")
        # the filter button opens its menu from the keyboard too (Space, Enter, the Down arrow)
        self.filter_button.installEventFilter(self)

        # Output Stems: one cell, two faces of the same height. The pair choice for a two stem
        # model, the stem picker for a multi stem model. Swapping them never moves the cell.
        self.stem_output_control(labeled=False)
        self.stems = OptionCombo([c.ALL_STEMS])
        self.stems.currentTextChanged.connect(lambda _t: self._on_stem_choice(self.stems.currentText()))
        self.ctx.hints.topic(self.stems, "choose_stems")
        self._stems_key: str | None = None
        stems_cell = QWidget(self)
        self.stems_stack = QStackedLayout(stems_cell)
        self.stems_stack.setContentsMargins(0, 0, 0, 0)
        self.stems_stack.setStackingMode(QStackedLayout.StackOne)
        self.stems_stack.addWidget(self.stem_output)
        self.stems_stack.addWidget(self.stems)
        stems_cell.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.stems_box = self.labeled(S.OUTPUT_STEMS_MAIN_LABEL, stems_cell, topic="output_stems")

        self.saved_settings_control()
        self.quick_options()    # nothing in it for Separation: GPU and Sample Mode are the window's Run Options

        # the "Only" pair of a multi stem model, for the drawer: the generic flags, or the Demucs pair
        self._toggles_default = self.stem_toggles()
        self._pair_default = (self.primary_only, self.secondary_only)
        self._toggles_demucs = self.stem_toggles("is_primary_stem_only_Demucs", "is_secondary_stem_only_Demucs")
        self._pair_demucs = (self.primary_only, self.secondary_only)
        self.primary_only, self.secondary_only = self._pair_default
        # TTA: Off or On, a choice like its neighbours (Shift Averaging, BigShifts Passes), bound to the
        # one setting, in the Inference Enhancements section (no lone check box)
        self.tta_mode = OptionCombo([tr(TTA_OFF), tr(TTA_ON)])
        binder.bind_combo(self.tta_mode, "is_tta", coerce=tta_value, display=tta_label)
        i18n.bind(self.tta_mode, self._retranslate_tta)
        self.tta_box = self.labeled("TTA", self.tta_mode, topic="is_tta")
        # Process Left and Right Separately: Off or On like TTA (the Settings Guide's check box), for
        # the backends that can take one channel at a time (AugmentCapability.channel_split)
        self.split_channels = SwitchCombo(binder, "is_split_channels")
        self.split_channels_box = self.labeled(SPLIT_CHANNELS_LABEL, self.split_channels, topic="is_split_channels")
        # the runs per file the enhancements add up to, at the right of the popup's heading
        self.passes_note = hint_label("")
        self.passes_note.setProperty("role", "section-note")
        self.passes_note.setWordWrap(False)
        self.passes_note.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.ctx.hints.topic(self.passes_note, "inference_passes")
        # the drawer's third control: one button that says what is on and opens the
        # popup with the enhancement controls, built once and filled per family. A labeled cell
        # like its neighbours: the field label names the menu, the face is the state
        self.enhancements_button = EnhancementsButton(self)
        self.enhancements_button.open_requested.connect(self.toggle_enhancements)
        self.enhancements_box = self.labeled("Inference Enhancements", self.enhancements_button, topic="inference_enhancements")
        self.enhancements_popup = EnhancementsPopup(self)
        self.enhancements_popup.set_note(self.passes_note)
        self.enhancements_popup.closed.connect(self._on_enhancements_closed)

        # --- the disclosure bar and the drawer controls, per family ---
        self.advanced_control()
        self.set_drawer_link("More Model Settings...", None)
        # UVR5's typed dropdowns: each lists UVR5's values and takes a
        # typed one, held to the setting's range. 320, 512 and 1024 are the usual sizes, any whole
        # number from 32 up is accepted, nothing else can be typed
        self.window_size = NumberCombo(32, 8192, number_presets("window_size"))
        binder.bind_spin(self.window_size, "window_size")
        self.window_box = self.labeled(S.WINDOW_SIZE_MAIN_LABEL, self.window_size, topic="window_size")
        self.aggression = NumberCombo(-100, 100, number_presets("aggression_setting"))
        binder.bind_spin(self.aggression, "aggression_setting")
        self.aggression_box = self.labeled(S.AGGRESSION_SETTING_MAIN_LABEL, self.aggression, topic="aggression_setting")
        # the batch sizes (VR, and MDX23C with the Roformers) are not here: the
        # performance profile decides them on a GPU and they never change the sound, so they live on
        # the family's Settings Guide page, locked there by the profile

        self.segment = NumberCombo(0, 1000000, number_presets("mdx_segment_size"), special=c.DEF_OPT)
        self.segment.set_multiple(32)
        binder.bind_spin(self.segment, "mdx_segment_size", special=c.DEF_OPT)
        self.segment_box = self.labeled(S.SEGMENT_MDX_MAIN_LABEL, self.segment, topic="mdx_segment_size")
        self.overlap_mdx = NumberCombo(0.0, 0.999, number_presets("overlap_mdx"), decimals=3, special=c.DEF_OPT)
        binder.bind_spin(self.overlap_mdx, "overlap_mdx", special=c.DEF_OPT)
        self.overlap_box = self.labeled(S.OVERLAP_MAIN_LABEL, self.overlap_mdx, topic="overlap_mdx")
        self.overlap_mdx23 = NumberCombo(2, 100, number_presets("overlap_mdx23"))
        binder.bind_spin(self.overlap_mdx23, "overlap_mdx23")
        self.overlap23_box = self.labeled(S.OVERLAP_MAIN_LABEL, self.overlap_mdx23, topic="overlap_mdx23")

        self.demucs_segment = NumberCombo(0, 200, number_presets("segment"), special=c.DEF_OPT)
        binder.bind_spin(self.demucs_segment, "segment", special=c.DEF_OPT)
        self.demucs_segment_box = self.labeled(S.CHOOSE_SEGMENT_MAIN_LABEL, self.demucs_segment, topic="segment")
        self.shifts = NumberCombo(0, 20, number_presets("shifts"))
        binder.bind_spin(self.shifts, "shifts")
        self.shifts_box = self.labeled("Shifts", self.shifts, topic="shifts")
        self.demucs_overlap = NumberCombo(0.001, 0.999, number_presets("overlap"), decimals=3)
        binder.bind_spin(self.demucs_overlap, "overlap")
        self.demucs_overlap_box = self.labeled(S.OVERLAP_MAIN_LABEL, self.demucs_overlap, topic="overlap")

        # shift averaging: the architecture's own, or BigShifts rotations
        from uvr6.inference import augment as AUG

        self.shift_mode = OptionCombo(list(AUG.SHIFT_MODES))
        binder.bind_combo(self.shift_mode, "shift_averaging")
        self.shift_mode_box = self.labeled("Shift Averaging", self.shift_mode, topic="shift_averaging")
        self.bigshifts = NumberCombo(1, AUG.MAX_BIGSHIFTS_PASSES, number_presets("bigshifts_passes"))
        binder.bind_spin(self.bigshifts, "bigshifts_passes", store=int)
        self.bigshifts_box = self.labeled("BigShifts Passes", self.bigshifts, topic="bigshifts_passes")
        self.shift_mode.currentTextChanged.connect(lambda _t: self._refresh_shift_controls())
        # the live estimate rides on the hint of every control that changes it, and on the button's
        for control in (self.tta_mode, self.shift_mode, self.bigshifts, self.shifts, self.split_channels, self.enhancements_button):
            self.ctx.hints.set_detail(control, self._passes_line)
        self.ctx.binder.changed.connect(self._on_enhancement_setting)

        # --- the grid, laid out once: one row, the Advanced Controls bar under it ---
        self.place(self.model_box, 0, 0)
        self.place(self.stems_box, 0, 1)
        self.place(self.saved_box, 0, 2)

        self.model_combo.entry_selected.connect(self._on_entry_selected)
        self._apply_method(self._method)
        self.set_entries([])
        self.set_stem_labels(None, keep_flags=True)     # building the panel changes no saved choice

    # --- the model list ------------------------------------------------------------------------
    def set_entries(self, entries: list[ModelEntry]) -> None:
        """The installed models with their families (resolved by the window, off the GUI thread)."""
        method = self.ctx.settings.chosen_process_method
        if method not in SEPARATION_METHODS:
            method = self._method
        wanted = (ARCH_OF_METHOD[method], str(self.ctx.settings.get(MODEL_KEYS[method], c.CHOOSE_MODEL)))
        self.model_combo.set_entries(entries, self.model_actions(), current=wanted)
        self._sync_current(persist=False)

    def refresh_models(self) -> None:
        """The registry changed: the window re-resolves the families and calls set_entries."""
        self._sync_current(persist=False)

    def select_method(self, method: str) -> None:
        """Show the model stored for ``method`` (after a preset load or a workflow switch)."""
        if method not in SEPARATION_METHODS:
            return
        name = str(self.ctx.settings.get(MODEL_KEYS[method], c.CHOOSE_MODEL))
        current = self.current_entry()
        if current is not None and current.method == method and current.name == name and self._method == method:
            return   # already showing it
        self.model_combo.select(ARCH_OF_METHOD[method], name)
        self._method = method
        self._sync_current(persist=False)

    def current_method(self) -> str:
        return self._method

    @property
    def process_method(self) -> str:
        return self._method

    def current_entry(self) -> ModelEntry | None:
        return self.model_combo.current_entry()

    def current_family(self) -> ModelFamily | None:
        entry = self.current_entry()
        return entry.family if entry else None

    def _on_entry_selected(self, entry: ModelEntry | None) -> None:
        if entry is not None:
            self._method = entry.method
        # the Advanced Controls the new model brings fade in: the drawer and its bar, never while the drawer itself slides open or shut
        from uvr6.ui import page_fade

        view = getattr(self, "drawer_view", None)
        if view is not None and view.isVisible() and not self.drawer_is_moving():
            page_fade.crossfade_parts((view, getattr(self, "advanced_button", None)),
                                      lambda: self._sync_current(persist=True))
        else:
            self._sync_current(persist=True)

    def _sync_current(self, persist: bool) -> None:
        entry = self.current_entry()
        method = entry.method if entry else self._method
        name = entry.name if entry else c.CHOOSE_MODEL
        # the bar names the family whose tuning the drawer holds: the drawer's own section title,
        # set when the drawer is filled (_update_drawer), so the two can never disagree
        self._refresh_favorite_button()
        # the chosen model's guidance rides on the picker's hint: its family and, when curated, its use case
        self.ctx.hints.set_detail(self.model_combo, (lambda e=entry: f"{e.name}: {e.describe()}") if entry else None)
        # the family the list shows decides the drawer at once (MDX-Net's Overlap or the newer models' own),
        # never the model chosen before while this one's details are read: that check can be slow, or fail
        # (a tester's recording of 13 December 2026: every Roformer kept MDX-Net's Overlap list)
        self.is_mdx_c = self._family_is_mdx_c(method, entry)
        self._apply_method(method)
        if persist:
            # the model key first: the method change makes the window re-read it
            self.ctx.binder.set_value(MODEL_KEYS[method], name)
            if self.ctx.settings.chosen_process_method != method:
                self.ctx.binder.set_value("chosen_process_method", method)
                self.ctx.signals.process_method_changed.emit(method)
        self.model_changed.emit(ARCH_OF_METHOD[method], name)
        win = self.window()
        if hasattr(win, "describe_model_for_panel"):
            # the setup of an unrecognized model is offered when the user chooses it, never again at
            # a rescan, a workflow switch or the method change that choice itself caused
            win.describe_model_for_panel(self, ARCH_OF_METHOD[method], name, quiet=not persist)

    # --- per architecture state --------------------------------------------------------------
    def _family_is_mdx_c(self, method: str, entry: ModelEntry | None) -> bool:
        """Whether the chosen model is one of the newer MDX-Net folder models (MDX23C, the Roformers,
        SCNet, Bandit and the community networks), from its family: these have their own Overlap and
        Settings Guide page. A model of unknown family keeps what was known until its details are read."""
        if method != c.MDX_ARCH_TYPE:
            return False
        family = entry.family if entry is not None else None
        if family is None or family.name == F.UNKNOWN or family.arch != c.MDX_ARCH_TYPE:
            return self.is_mdx_c
        return family.name != F.MDX_NET

    def _apply_method(self, method: str) -> None:
        self._method = method
        self.primary_only, self.secondary_only = self._pair_demucs if method == c.DEMUCS_ARCH_TYPE else self._pair_default
        if method == c.VR_ARCH_PM:
            self.multi_stem = False    # every VR model is a pair, no need to wait for its metadata
        self._retranslate_stems()
        self._update_drawer()

    def drawer_plan(self) -> dict:
        """What the drawer holds for the chosen model, decided from what its architecture can do
        (``uvr6.inference.augment.capability_for``), never from a list of rows per family:

        tuning        the family's own two controls (window size and aggression, segment and
                      overlap) under the family's name
        enhancements  TTA when the backend can be augmented (or has its own), shift averaging and the
                      BigShifts pass count when whole input rotations work, Demucs' own Shifts when
                      the backend has native shifts: the controls of the Inference Enhancements
                      popup, whose button is the drawer's third control
        stem_toggles  the "Only" pair of a multi stem model
        page          the Settings Guide page of the family
        reset         the drawer id of the "Reset ... to Defaults" link (uvr6.settings.sections)

        A future family declares its capability and its tuning controls and gets the same drawer."""
        from uvr6.inference import augment as AUG
        from uvr6.ui.pages import PAGE_DEMUCS, PAGE_MDX, PAGE_ROFORMER, PAGE_VR

        method = self._method
        arch = ARCH_OF_METHOD.get(method, c.MDX_ARCH_TYPE)
        family = self.current_family()
        capability = AUG.capability_for(arch, self.is_mdx_c, family=family.badge if family is not None else None)
        if method == c.VR_ARCH_PM:
            tuning = [self.window_box, self.aggression_box]
            page = PAGE_VR
            reset = "vr"
        elif method == c.DEMUCS_ARCH_TYPE:
            tuning = [self.demucs_segment_box, self.demucs_overlap_box]
            page = PAGE_DEMUCS
            reset = "demucs"
        else:
            tuning = [self.segment_box, self.overlap23_box if self.is_mdx_c else self.overlap_box]
            # MDX23C, Roformer, SCNet and Bandit models have their own Settings Guide page
            page = PAGE_ROFORMER if self.is_mdx_c else PAGE_MDX
            reset = "roformer" if self.is_mdx_c else "mdx"
        enhancements: list = []
        toggles: list = []
        if capability.native_tta or capability.polarity or capability.channel_swap:
            enhancements.append(self.tta_box)
        if capability.native_shifts:
            enhancements.append(self.shifts_box)
        if capability.rotation:
            enhancements.extend([self.shift_mode_box, self.bigshifts_box])
        if self._splits_channels(capability):
            # last, so the boxes before it keep their places (with three it fills the empty cell)
            enhancements.append(self.split_channels_box)
        title = family.badge if family is not None else (tr("VR Architecture") if method == c.VR_ARCH_PM else method)
        return {"title": title, "tuning": tuning, "enhancements": enhancements, "enhancement_toggles": toggles,
                "stem_toggles": self._toggles_demucs if method == c.DEMUCS_ARCH_TYPE else self._toggles_default,
                "multi_stem": method == c.DEMUCS_ARCH_TYPE or self.multi_stem, "page": page, "reset": reset,
                "capability": capability}

    def _update_drawer(self) -> None:
        """One section, one row: the two tuning boxes and the Inference Enhancements button (when the
        architecture has any enhancement), the stem only pair under it, the link at the foot."""
        plan = self.drawer_plan()
        boxes = list(plan["tuning"])
        if plan["enhancements"]:
            boxes.append(self.enhancements_box)
        # the family's name is metadata, never translated (the bar paints it as the section's title)
        sections = [DrawerSection(plan["title"], boxes, list(plan["enhancement_toggles"]), translate=False)]
        stem_toggles = plan["stem_toggles"] if plan["multi_stem"] else None
        key = (plan["title"], tuple(id(b) for b in plan["tuning"]), tuple(id(b) for b in plan["enhancements"]),
               tuple(id(t) for t in plan["enhancement_toggles"]), id(stem_toggles) if stem_toggles else None)
        if key != getattr(self, "_drawer_key", None):
            self._drawer_key = key
            if self.enhancements_popup.isVisible():
                self.enhancements_popup.close()      # another family: its own popup content next time
            self.set_drawer_reset(plan["reset"])      # its drawer id in uvr6.settings.sections
            self.set_drawer_link("More Model Settings...", plan["page"])
            self.set_drawer_sections(sections, extra=stem_toggles)
            self.enhancements_popup.set_boxes(list(plan["enhancements"]))
        self._refresh_shift_controls()
        self._refresh_profile_locks()
        self._refresh_passes()

    # --- the Inference Enhancements popup -------------------------------------------
    def toggle_enhancements(self, keyboard: bool = False) -> None:
        """The button: open the popup under it, or close it when it is open. ``keyboard`` says the
        keys opened it (the first control takes the focus)."""
        if self.enhancements_popup.isVisible():
            self.enhancements_popup.close()
            return
        self.open_enhancements(keyboard)

    def open_enhancements(self, keyboard: bool = False) -> None:
        if not self.enhancements_popup.boxes():
            return
        self.enhancements_button.set_open(True)
        self.enhancements_popup.open_at(self.enhancements_button, keyboard=bool(keyboard))

    def set_advanced(self, advanced: bool) -> None:
        # the drawer shutting (the keyboard, the setting) takes the popup with it
        if not advanced and self.enhancements_popup.isVisible():
            self.enhancements_popup.close()
        super().set_advanced(advanced)

    def hideEvent(self, event) -> None:
        # another workflow: nothing of this one floats over it
        if self.enhancements_popup.isVisible():
            self.enhancements_popup.close()
        super().hideEvent(event)

    def _on_enhancements_closed(self) -> None:
        self.enhancements_button.set_open(False)
        # the keyboard comes back to the button (unless the user went to another window)
        if self.enhancements_button.isVisible() and QApplication.activeWindow() is self.window():
            self.enhancements_button.setFocus(Qt.PopupFocusReason)

    def enhancements_summary(self, counts: bool = True) -> str:
        """What is on, for the button: TTA, the BigShifts passes, Demucs' own shifts ("" when nothing
        is). Without ``counts`` the names alone ("TTA, BigShifts"), for a button short of room."""
        from uvr6.inference import augment as AUG

        s = self.ctx.settings
        capability = self.drawer_plan()["capability"]
        parts = []
        if bool(s.is_tta) and (capability.native_tta or capability.polarity or capability.channel_swap):
            parts.append(tr("TTA"))
        mode = str(s.shift_averaging)
        policy = AUG.ShiftPolicy.from_settings(s)
        if mode == AUG.SHIFT_BIGSHIFTS and capability.rotation and policy.passes > 1:
            parts.append(tr("BigShifts x{0}").format(policy.passes) if counts else tr("BigShifts"))
        elif mode == AUG.SHIFT_STANDARD and capability.native_shifts:
            try:
                shifts = int(float(s.shifts))
            except (TypeError, ValueError):
                shifts = 0
            if shifts > 0:
                parts.append(tr("Shifts x{0}").format(shifts) if counts else tr("Shifts"))
        if bool(s.get("is_split_channels", False)) and self._splits_channels(capability):
            parts.append(tr(SPLIT_CHANNELS_FACE) if counts else tr(SPLIT_CHANNELS_FACE_SHORT))
        return ", ".join(parts)

    def _splits_channels(self, capability) -> bool:
        """Whether Process Left and Right Separately can run for the chosen model: its backend takes one
        channel at a time (AugmentCapability.channel_split) and, once its details are read, it is not
        a mono network or an upmixer (the "stereo_network" of the model's info)."""
        if not capability.channel_split:
            return False
        info = getattr(self, "_info", None)
        return not (isinstance(info, dict) and info.get("stereo_network") is False)

    def _refresh_enhancements_button(self) -> None:
        self.enhancements_button.set_summary(self.enhancements_summary(), short=self.enhancements_summary(counts=False))

    # --- the runs per file --------------------------------------------------------
    def estimated_passes(self) -> int:
        """How many times the chosen model runs per file with the enhancements as set."""
        from uvr6.inference import augment as AUG

        s = self.ctx.settings
        capability = self.drawer_plan()["capability"]
        try:
            shifts = int(float(s.shifts))
        except (TypeError, ValueError):
            shifts = 0
        return AUG.estimate_passes(capability, AUG.TTAPolicy(enabled=bool(s.is_tta)), AUG.ShiftPolicy.from_settings(s),
                                   native_shifts=shifts, denoise_on=str(getattr(s, "denoise_option", "None")) == c.DENOISE_S,
                                   split_channels=bool(s.get("is_split_channels", False)) and self._splits_channels(capability))

    def _passes_line(self) -> str:
        n = self.estimated_passes()
        return tr("Estimated inference passes: {0}x per file").format(n)

    def _refresh_passes(self) -> None:
        n = self.estimated_passes()
        self.passes_note.setText(tr("{0} passes per file").format(n) if n > 1 else tr("1 pass per file"))
        for control in (self.tta_mode, self.shift_mode, self.bigshifts, self.shifts, self.split_channels, self.enhancements_button):
            self.ctx.hints.refresh_detail(control)
        self._refresh_enhancements_button()

    def _on_enhancement_setting(self, key: str, _value) -> None:
        """A setting of the section changed anywhere (the drawer, the Settings Guide, a preset): the
        count and the live boxes follow."""
        if key in ("is_tta", "shift_averaging", "bigshifts_passes", "bigshifts_step", "shifts", "denoise_option",
                   "is_split_channels"):
            if key == "shift_averaging":
                self._refresh_shift_controls()
            self._refresh_passes()

    def _retranslate_tta(self) -> None:
        """The two choices in the current language, the chosen one kept."""
        self.tta_mode.blockSignals(True)
        self.tta_mode.clear()
        self.tta_mode.addItems([tr(TTA_OFF), tr(TTA_ON)])
        self.tta_mode.blockSignals(False)
        self.ctx.binder.refresh("is_tta")
        if hasattr(self, "passes_note"):
            self._refresh_passes()

    # --- the performance profile: the boxes it decides are shown, not edited ----------------------
    def _refresh_profile_locks(self) -> None:
        """A box the performance profile decides (the MDX segment size under Conservative Memory)
        is disabled, its Help Hint saying the profile's value, and Custom frees it. The batch sizes it
        decides on a GPU are on the Settings Guide pages, locked by the same helper."""
        apply_profile_locks(self.ctx, {"mdx_segment_size": (self.segment, self.segment_box.label),
                                       "segment": (self.demucs_segment, self.demucs_segment_box.label)})

    def on_profile_changed(self) -> None:
        """The window's word that the profile, the device choice or the probed device changed: this
        drawer's locks follow, and every other window with a locked box (the Settings Guide pages,
        the Apollo drawer) hears of it through the shared signal."""
        self._refresh_profile_locks()
        self.ctx.signals.profile_changed.emit()

    def _refresh_shift_controls(self) -> None:
        """The pass count is live only for BigShifts, and Demucs' own Shifts box only when Standard uses it."""
        from uvr6.inference import augment as AUG

        mode = str(self.ctx.settings.shift_averaging)
        self.bigshifts.setEnabled(mode == AUG.SHIFT_BIGSHIFTS)
        self.bigshifts_box.label.setEnabled(mode == AUG.SHIFT_BIGSHIFTS)
        native = mode == AUG.SHIFT_STANDARD
        self.shifts.setEnabled(native)
        self.shifts_box.label.setEnabled(native)

    # --- the filter menu: a small button beside the picker, three sections under headings ----------
    def _add_menu_heading(self, title: str) -> QLabel:
        """A quiet, non clickable heading row of the filter menu."""
        label = QLabel(self.filter_menu)
        label.setProperty("role", "menu-heading")
        label.setFocusPolicy(Qt.NoFocus)
        holder = QWidgetAction(self.filter_menu)
        holder.setDefaultWidget(label)
        holder.setEnabled(False)       # never highlighted, never triggered: a heading
        self.filter_menu.addAction(holder)
        self._menu_headings[title] = label
        return label

    def menu_headings(self) -> list[str]:
        """The headings of the filter menu, in order."""
        return list(self._menu_headings)

    def _retranslate_filter(self) -> None:
        for title, label in self._menu_headings.items():
            label.setText(theme.heading_text(tr(title)))
        for key, action in self._filter_actions.items():
            action.setText(tr(FILTER_LABELS[key]))
        for key, action in self._use_case_actions.items():
            action.setText(tr(USE_CASE_FILTER_LABELS[key]))
        self.favorites_action.setText(tr("Show Favorites Only"))
        self._refresh_favorite_button()

    # --- favorites ---------------------------------------------------------------------------------
    def _is_favorite(self, entry: ModelEntry) -> bool:
        store = getattr(self.ctx, "favorites", None)
        if store is None:
            return False
        arch, basename = entry.identity
        return store.is_favorite(arch, basename)

    def _toggle_favorite(self, entry: ModelEntry | None) -> None:
        store = getattr(self.ctx, "favorites", None)
        if store is None or entry is None:
            return
        arch, basename = entry.identity
        store.toggle(arch, basename)

    def _toggle_current_favorite(self) -> None:
        self._toggle_favorite(self.current_entry())

    def _on_favorites_changed(self) -> None:
        self.model_combo.refresh_favorites()
        self._refresh_favorite_button()
        self._mark_filter()

    def _refresh_favorite_button(self) -> None:
        """The menu's star line names the chosen model and shows its state."""
        action = getattr(self, "favorite_current_action", None)
        if action is None:
            return
        entry = self.current_entry()
        starred = entry is not None and self._is_favorite(entry)
        action.setEnabled(entry is not None)
        action.setChecked(starred)
        if entry is None:
            action.setText(tr("Add the chosen model to Favorites"))
            action.setToolTip("")
            return
        # a long model name is elided in the line (the menu's width never follows a name), the full
        # name in the line's tooltip
        name = self.filter_menu.fontMetrics().elidedText(entry.name, Qt.ElideMiddle, theme.pixel(160))
        source = tr_noop("Remove {0} from Favorites") if starred else tr_noop("Add {0} to Favorites")
        action.setText(tr(source).format(name))
        action.setToolTip(tr(source).format(entry.name) if name != entry.name else "")

    def set_favorites_only(self, on: bool) -> None:
        """Show the favorites alone (on top of the family and use case filters), or everything again."""
        self.model_combo.set_favorites_only(bool(on))
        self._follow_shown_model()
        if self.favorites_action.isChecked() != bool(on):
            self.favorites_action.setChecked(bool(on))
        self._mark_filter()

    def favorites_only(self) -> bool:
        return self.model_combo.favorites_only()

    def _longest_listed_name(self) -> str:
        """The longest model name the Download Center lists, read from its catalog without going
        online (the model list's name allowance is twice this, FamilyModelCombo.name_allowance)."""
        from uvr6.models.catalog import longest_listed_name

        return longest_listed_name(self.ctx.paths)

    def _read_longest_name_ahead(self) -> bool:
        """Start reading that name now, on a thread of its own, while the window is still being built
        behind the splash: the Choose Model list's first open then finds it read and does not
        wait for the catalog's read. Not on the offscreen platform, where many windows are built
        and the name is read on demand. True when the read was started."""
        from PySide6.QtWidgets import QApplication

        if QApplication.platformName() == "offscreen":
            return False
        try:
            from uvr6.models.catalog import read_longest_listed_name_ahead

            read_longest_listed_name_ahead(self.ctx.paths)
            return True
        except Exception:  # noqa: BLE001 - reading ahead is never needed: the first open then reads it
            return False

    def _open_filter_menu(self) -> None:
        button = self.filter_button
        self.filter_menu.open_below(button.mapToGlobal(button.rect().bottomLeft()))

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        # the filter button opens its menu on Space, Enter and the Down arrow, like every menu button
        if obj is self.filter_button and event.type() == QEvent.KeyPress \
                and event.key() in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter, Qt.Key_Down):
            event.accept()
            self._open_filter_menu()
            return True
        return super().eventFilter(obj, event)

    def set_filter(self, group: str) -> None:
        """Narrow the picker to one family group (F.GROUP_*); All shows everything."""
        if group not in self._filter_keys:
            group = F.GROUP_ALL
        self.model_combo.set_filter(group)
        self._follow_shown_model()
        action = self._filter_actions[group]
        if not action.isChecked():
            action.setChecked(True)
        self._mark_filter()

    def set_use_case_filter(self, use_case: str) -> None:
        """Narrow the picker to one use case (U.VOCAL ...); '' is any. Combines with the family filter."""
        if use_case not in USE_CASE_FILTERS:
            use_case = U.ALL_USE_CASES
        self.model_combo.set_use_case_filter(use_case)
        self._follow_shown_model()
        action = self._use_case_actions[use_case]
        if not action.isChecked():
            action.setChecked(True)
        self._mark_filter()

    def _mark_filter(self) -> None:
        """A filter is on: the button's surface says so, and so does a dot on its artwork (never the
        colour alone) and what it tells a screen reader."""
        active = self.filter_group() != F.GROUP_ALL or bool(self.use_case_filter()) or self.favorites_only()
        set_flag(self.filter_button, "active", active)
        artwork = "sliders_active.svg" if active else "sliders.svg"
        if self.filter_button.artwork != artwork:
            self.filter_button.set_artwork(artwork)
        # the state is the hint's detail line: the screen reader hears the help
        # text and the state, and the tooltip shows the state under the help text
        self._filter_active = active
        self.ctx.hints.set_detail(self.filter_button, lambda: tr("A filter is on") if self._filter_active else tr("Showing every model"))

    def filter_group(self) -> str:
        return self.model_combo.filter_group()

    def use_case_filter(self) -> str:
        return self.model_combo.use_case_filter()

    # --- model info from the window (stems, mdx-c) ------------------------------------------------
    def _shows_no_model(self) -> bool:
        """The picker shows its Choose Model row (no model, or the chosen one hidden by a filter)."""
        return self.model_combo.currentIndex() <= 0

    def _follow_shown_model(self) -> None:
        """A filter changed what the picker shows: Output Stems follows it at once."""
        if self._shows_no_model():
            if not getattr(self, "_stems_blank", False):
                self._stems_blank = True
                self._show_pair(None)
        elif getattr(self, "_stems_blank", False):
            self._sync_current(persist=False)      # the model is back in view: its stems again

    def apply_model_info(self, info: dict | None) -> None:
        """Called by the window once the model's metadata is known (off the GUI thread)."""
        self._info = info
        method = self._method
        if method != c.MDX_ARCH_TYPE:
            is_mdx_c = False
        elif info:
            is_mdx_c = bool(info.get("is_mdx_c"))
        else:
            # nothing could be read (the file is gone, or the check found nothing): the family decides
            is_mdx_c = self._family_is_mdx_c(method, self.current_entry())
        if is_mdx_c != self.is_mdx_c:
            self.is_mdx_c = is_mdx_c
            self._update_drawer()
        self._stems_blank = self._shows_no_model()
        if self._stems_blank:
            # the picker says Choose Model (none chosen, or the chosen one hidden by a filter):
            # Output Stems says All Stems, greyed, and the saved stem choice is kept
            self._show_pair(None)
        elif method == c.DEMUCS_ARCH_TYPE:
            self._apply_demucs_info(info)
        elif method == c.MDX_ARCH_TYPE:
            self._apply_mdx_info(info)
        else:
            self._show_pair(info.get("primary_stem") if info else None)

    def _show_pair(self, primary: str | None, secondary: str | None = None) -> None:
        """A two stem model: Output Stems is the choice between both stems and either one."""
        self._stems_key = None
        self.multi_stem = False
        # a model whose stems are not known yet keeps the saved Vocals Only or Instrumental Only, and
        # the hidden drawer boxes share those settings, so they keep their ticks too
        self.stem_output.set_pair(primary, secondary, keep_flags=True)
        self.stems_stack.setCurrentWidget(self.stem_output)
        self.set_stem_labels(None, keep_flags=True)
        self._update_drawer()

    def _show_choice(self, key: str, options: list[str]) -> None:
        """A multi stem model: Output Stems is the Choose Stem(s) picker bound to ``key``, and the
        "Only" pair for a single stem waits in the drawer."""
        self._stems_key = None
        self.stems.blockSignals(True)
        self.stems.clear()
        self.stems.addItems(list(options))
        current = str(self.ctx.settings.get(key))
        if current not in options:
            self.ctx.binder.set_value(key, options[0])
            current = options[0]
        self.stems.setCurrentText(current)
        self.stems.blockSignals(False)
        self.stems.setEnabled(True)
        self._stems_key = key
        self.stems_stack.setCurrentWidget(self.stems)
        chosen = self.stems.currentText()
        self.set_stem_labels(None if chosen == c.ALL_STEMS else chosen)
        self._update_drawer()

    def _on_stem_choice(self, text: str) -> None:
        if self._stems_key and text:
            self.ctx.binder.set_value(self._stems_key, text)
            self.set_stem_labels(None if text == c.ALL_STEMS else text)

    def _apply_mdx_info(self, info: dict | None) -> None:
        stems = list(info.get("stems", [])) if info else []
        multi = len(stems) >= 3
        self.multi_stem = multi
        if multi:
            self._show_choice("mdx_stems", [c.ALL_STEMS] + stems)
            return
        elif info and info.get("primary_stem"):
            # mdx_stems is the multi stem models' choice and a two stem model leaves it alone: it once took
            # this model's first stem, so the next multi stem model opened on that stem and not on the
            # user's All Stems. A two stem model's run never reads the choice (ModelData takes its stems
            # from the model, and the Pre-process Model goes by the model's kind).
            self._show_pair(info["primary_stem"], stems[1] if len(stems) == 2 else None)
        else:
            self._show_pair(None)

    def _apply_demucs_info(self, info: dict | None) -> None:
        """UVR5 update_button_states: the stem list follows the chosen Demucs model."""
        self.multi_stem = True
        self._show_choice("demucs_stems", demucs_stem_options(info))

    def on_shown(self) -> None:
        self._sync_current(persist=False)

    def rescale(self) -> None:
        super().rescale()
        t = theme.current()
        layout = getattr(self, "model_cell_layout", None)
        if layout is not None:
            layout.setSpacing(t.button_gap)     # the filter button is a main window button
        box = getattr(self, "model_box", None)
        if box is not None:
            # "Choose Model" is centered over its column, like the drawer label under it: the
            # picker and its filter button share the column, the button ends on its right edge
            box.label.setContentsMargins(0, 0, 0, 0)


__all__ = ["SeparationPanel", "FamilyModelCombo", "ModelEntry", "MODEL_KEYS", "METHOD_OF_ARCH", "ARCH_OF_METHOD",
           "SEPARATION_METHODS", "FILTER_LABELS", "USE_CASE_FILTERS", "USE_CASE_FILTER_LABELS"]
