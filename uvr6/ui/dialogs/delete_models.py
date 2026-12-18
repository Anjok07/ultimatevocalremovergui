"""The Delete Models tab of the Installed Models page.

The page's title row carries a switch, Details or Delete Models. Delete Models lists every installed
model with a tick box, a search over the names and networks, Select All (the models the list shows),
Clear Selection, and Delete Selected Models. UVR asks first, naming the models, the space that comes
back once the bin is emptied, any model whose file is also kept elsewhere (UVR5 keeps it) and any
model picked right now (that choice is cleared). The files go to the Recycle Bin (the Trash on a Mac
or Linux) through ``uvr6.models.model_delete``, off the window's thread, and every model list
refreshes once they have gone.

Ticks are for now: leaving the page, or closing the Settings Guide, clears them and the search, and
the line under the list says how many ticked models the search hides.

The tab's rows live in the page's one form, after the details' rows: the switch shows one set and
hides the other (QFormLayout.setRowVisible), so both read with the page's own headings, margins and
columns.

Every text with a place to fill uses numbered places ({0}, {1}): a translation can't rename them.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtWidgets import QAbstractItemView, QHBoxLayout, QLineEdit, QListWidget, QListWidgetItem, QMessageBox

from uvr6 import constants as c
from uvr6.models import model_delete as MD
from uvr6.ui import i18n, theme
from uvr6.ui.i18n import tr, tr_noop
from uvr6.ui.widgets.common import hint_label
from uvr6.ui.widgets.family_delegate import FAMILY_ROLE, FamilyDelegate
from uvr6.ui.widgets.segmented import SegmentedControl

log = logging.getLogger(__name__)

TAB_DETAILS = "details"
TAB_DELETE = "delete"
TAB_LABELS = {TAB_DETAILS: tr_noop("Details"), TAB_DELETE: tr_noop("Delete Models")}

LIST_ROWS = 10           # the rows the list shows before it scrolls
MAX_NAMES = 12           # the names the question lists before "and N more" (Show Details has them all)
KEY_ROLE = Qt.UserRole + 20

HINT_TEXT = tr_noop("Tick the models you no longer need, then click Delete Selected Models. They go to the {0}, "
                    "so you can bring one back from there if you change your mind.")
BUSY_TEXT = tr_noop("Models can't be deleted while UVR is processing. Please wait for the process to finish, "
                    "or stop it, then try again.")
DOWNLOAD_BUSY_TEXT = tr_noop("Models can't be deleted while a model is downloading. Please wait for the download "
                             "to finish, or stop it, then try again.")
INSTALL_BUSY_TEXT = tr_noop("Models can't be deleted while a model is being installed. Please wait for the install "
                            "to finish, then try again.")


def bin_name() -> str:
    """Where deleted files go on this system, in the user's language."""
    return tr("Recycle Bin") if sys.platform == "win32" else tr("Trash")


def human_size(n: int) -> str:
    from uvr6.ui.dialogs.download_center import human_size as size_text

    return size_text(n)


def model_key(model) -> tuple[str, str]:
    return (model.arch, str(model.path))


def matches(needle: str, haystack: str) -> bool:
    """Every word of the search is somewhere in the row's text, in any order and case."""
    text = haystack.casefold()
    return all(word in text for word in needle.casefold().split())


def _names_with_more(names: list[str]) -> list[str]:
    return names[:MAX_NAMES] + ([tr("and {0} more").format(len(names) - MAX_NAMES)] if len(names) > MAX_NAMES else [])


# --- the texts ---------------------------------------------------------------------------------------------
def count_text(count: int, size: int, hidden: int = 0) -> str:
    """How many are ticked and their size, and how many of them the search hides."""
    if not count:
        return tr("No models selected.")
    if size > 0:
        text = (tr("1 model selected, {0}.").format(human_size(size)) if count == 1
                else tr("{0} models selected, {1}.").format(count, human_size(size)))
    else:
        text = tr("1 model selected.") if count == 1 else tr("{0} models selected.").format(count)
    if hidden:
        if count == 1:
            text += " " + tr("It's hidden by your search.")
        elif hidden == 1:
            text += " " + tr("1 of them is hidden by your search.")
        else:
            text += " " + tr("{0} of them are hidden by your search.").format(hidden)
    return text


def question_text(plans: list, picked: int, no_bin: int = 0) -> str:
    """The question before a deletion: the models, where they go, the space, the shared files, the
    choices cleared, and how many sit on a drive with no bin (asked about again)."""
    n = len(plans)
    names = [p.model.display_name for p in plans]
    lines = [tr("Delete this model?") if n == 1 else tr("Delete these {0} models?").format(n), ""]
    lines += _names_with_more(names)
    lines.append("")
    where = (tr("It goes to the {0}, so you can bring it back from there.") if n == 1
             else tr("They go to the {0}, so you can bring them back from there.")).format(bin_name())
    freed = MD.total_size(plans)
    if freed > 0:
        where += " " + tr("Emptying the {0} then frees {1}.").format(bin_name(), human_size(freed))
    lines.append(where)
    shared = sum(1 for p in plans if p.shared)
    if shared:
        if n == 1:
            lines.append(tr("Its file is also kept elsewhere on this drive, for example by UVR5, so that copy stays."))
        elif shared == 1:
            lines.append(tr("1 of them is also kept elsewhere on this drive, for example by UVR5, so that copy stays."))
        else:
            lines.append(tr("{0} of them are also kept elsewhere on this drive, for example by UVR5, so those copies "
                            "stay.").format(shared))
    if no_bin:
        lines.append(tr("1 of them is on a drive with no {0}, like a USB stick or a network drive, so UVR asks again "
                        "before deleting it for good.").format(bin_name()) if no_bin == 1
                     else tr("{0} of them are on a drive with no {1}, like a USB stick or a network drive, so UVR asks "
                             "again before deleting them for good.").format(no_bin, bin_name()))
    if picked:
        lines.append(tr("It's picked right now, so that choice will be cleared.") if n == 1
                     else tr("Some of them are picked right now, so those choices will be cleared."))
    return "\n".join(lines)


def for_good_text(plans: list, picked: int) -> str:
    """The question for models on a drive with no bin: deleting them there is for good."""
    n = len(plans)
    if n == 1:
        lines = [tr("{0} is on a drive with no {1}, like a USB stick or a network drive.").format(
            plans[0].model.display_name, bin_name())]
    else:
        lines = [tr("These models are on a drive with no {0}, like a USB stick or a network drive:").format(bin_name()),
                 ""] + _names_with_more([p.model.display_name for p in plans])
    lines.append("")
    ask = (tr("Delete it for good? It can't be brought back afterwards.") if n == 1
           else tr("Delete them for good? They can't be brought back afterwards."))
    freed = MD.total_size(plans)
    if freed > 0:
        ask += " " + tr("Deleting for good frees {0} right away.").format(human_size(freed))
    lines.append(ask)
    if picked:
        lines.append(tr("It's picked right now, so that choice will be cleared.") if n == 1
                     else tr("Some of them are picked right now, so those choices will be cleared."))
    return "\n".join(lines)


def ask_for_good(parent, plans: list, picked: int) -> bool:
    """Delete for Good or Cancel, Cancel the default (Escape and Enter both keep the models)."""
    box = QMessageBox(QMessageBox.Warning, tr("Delete Models"), for_good_text(plans, picked), parent=parent)
    if len(plans) > MAX_NAMES:
        box.setDetailedText("\n".join(p.model.display_name for p in plans))
    delete_button = box.addButton(tr("Delete for Good"), QMessageBox.DestructiveRole)
    cancel_button = box.addButton(QMessageBox.Cancel)
    box.setDefaultButton(cancel_button)
    box.setEscapeButton(cancel_button)
    box.exec()
    return box.clickedButton() is delete_button


def ask_to_delete(parent, plans: list, picked: int, no_bin: int = 0) -> bool:
    """Delete or Cancel, Cancel the default (Escape and Enter both keep the models). More than
    MAX_NAMES models: Show Details lists every one."""
    box = QMessageBox(QMessageBox.Question, tr("Delete Models"), question_text(plans, picked, no_bin), parent=parent)
    if len(plans) > MAX_NAMES:
        box.setDetailedText("\n".join(p.model.display_name for p in plans))
    delete_button = box.addButton(tr("Delete"), QMessageBox.DestructiveRole)
    cancel_button = box.addButton(QMessageBox.Cancel)
    box.setDefaultButton(cancel_button)
    box.setEscapeButton(cancel_button)
    box.exec()
    return box.clickedButton() is delete_button


def failed_text(failed: list) -> str:
    names = [model.display_name for model, _path in failed]
    if len(names) == 1:
        return tr("{0} couldn't be moved to the {1}, so it's still installed. It may be open in another program, "
                  "its folder may be read only, or its drive may have no {1}, like a USB stick or a network "
                  "drive.").format(names[0], bin_name())
    return "\n".join([tr("These models couldn't be moved to the {0}, so they're still installed:").format(bin_name()), ""]
                     + _names_with_more(names)
                     + ["", tr("They may be open in another program, their folder may be read only, or their drive may "
                               "have no {0}, like a USB stick or a network drive.").format(bin_name())])


def failed_for_good_text(failed: list) -> str:
    """Models a delete for good couldn't remove."""
    names = [model.display_name for model, _path in failed]
    if len(names) == 1:
        return tr("{0} couldn't be deleted, so it's still installed. It may be open in another program, or its folder "
                  "may be read only.").format(names[0])
    return "\n".join([tr("These models couldn't be deleted, so they're still installed:"), ""] + _names_with_more(names)
                     + ["", tr("They may be open in another program, or their folder may be read only.")])


def left_behind_for_good_text(paths: list) -> str:
    """Files of a model deleted for good that stayed in the models folder."""
    return "\n".join([tr("These files couldn't be deleted, so they're still in your models folder. You can delete them "
                         "by hand:"), ""] + _names_with_more([Path(p).name for p in paths]))


def left_behind_text(paths: list) -> str:
    """Files of a deleted model that stayed in the models folder."""
    return "\n".join([tr("These files couldn't be moved to the {0}, so they're still in your models folder. You can "
                         "delete them by hand:").format(bin_name()), ""] + _names_with_more([Path(p).name for p in paths]))


def lost_text(paths: list) -> str:
    """Files that left the models folder without going into a bin."""
    return "\n".join([tr("These files couldn't go to the {0}, and they were deleted for good:").format(bin_name()), ""]
                     + _names_with_more([Path(p).name for p in paths]))


def done_text(deleted: list) -> str:
    if len(deleted) == 1:
        return tr("Deleted {0}. It's in the {1}.").format(deleted[0].display_name, bin_name())
    return tr("Deleted {0} models. They're in the {1}.").format(len(deleted), bin_name())


def done_for_good_text(deleted: list) -> str:
    if len(deleted) == 1:
        return tr("Deleted {0} for good.").format(deleted[0].display_name)
    return tr("Deleted {0} models for good.").format(len(deleted))


# --- the switch ----------------------------------------------------------------------------------------------
def add_tabs(page) -> SegmentedControl:
    """Details or Delete Models, on the page's title row (as Install Model's From Hugging Face or Manual)."""
    layout = page.layout_
    index = layout.indexOf(page.title)
    layout.removeWidget(page.title)
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.addWidget(page.title)
    row.addStretch(1)
    switch = SegmentedControl([(key, tr(label)) for key, label in TAB_LABELS.items()])
    switch.setObjectName("installed_models_tabs")
    row.addWidget(switch, 0, Qt.AlignVCenter)
    layout.insertLayout(index, row)
    i18n.bind(switch, lambda: switch.set_labels({key: tr(label) for key, label in TAB_LABELS.items()}))
    page.ctx.hints.topic(switch, "installed_models_view")
    for key in TAB_LABELS:
        page.ctx.hints.topic(switch.button(key), "installed_models_view")
    return switch


class _HideWatch(QObject):
    """Calls ``on_leave`` when the page is hidden by the program (another page chosen, the Settings
    Guide closed), not when the window system hides it (the window minimized)."""

    def __init__(self, page, on_leave):
        super().__init__(page)
        self._on_leave = on_leave
        page.installEventFilter(self)

    def eventFilter(self, obj, event):  # noqa: N802 (Qt's name)
        if event.type() == QEvent.Hide and not event.spontaneous():
            self._on_leave()
        return False


# --- the tab ---------------------------------------------------------------------------------------------------
class DeleteModelsTab:
    """The rows of the Delete Models tab in ``page``'s form (built after the details' rows)."""

    def __init__(self, page):
        self.page = page
        self.ctx = page.ctx
        self._ticked: set = set()            # model_key of each ticked model, kept across a rescan
        self._rows: list = []                # (model, label, badge, size, shared), in the list's order
        self._parts: dict = {}               # the Demucs yamls' parts, read once per refresh
        self._filling = False
        self._stale = True                   # the list waits for the tab to be on screen
        self._worker = None                  # the delete running off the window's thread
        form = page._form()
        self.first_row = form.rowCount()     # the break row before the heading (hidden on both tabs)
        page.section("Delete Models")
        self.note = page.note_row(form, hint_label("", translate=False))
        i18n.bind(self.note, lambda: self.note.setText(tr(HINT_TEXT).format(bin_name())))

        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        i18n.bind_text(self.search, "Search", "setPlaceholderText")
        self.search.textChanged.connect(self._filter)
        form.addRow(self.search)

        self.list = QListWidget()
        self.list.setObjectName("delete_models_list")
        self.list.setProperty("role", "models")
        self.delegate = FamilyDelegate(self.list, fit=True, row_toggles=True, stars=False)
        self.list.setItemDelegate(self.delegate)
        self.list.setSelectionMode(QAbstractItemView.NoSelection)
        self.list.setMouseTracking(True)
        self.list.setUniformItemSizes(True)
        self.list.setVerticalScrollMode(QAbstractItemView.ScrollPerItem)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.itemChanged.connect(self._on_item_changed)
        form.addRow(self.list)

        self.count = page.note_row(form, hint_label("", translate=False))
        i18n.bind(self.count, self._show_count)

        self.select_all_button = page.action(tr_noop("Select All"), self.select_all, topic="delete_models")
        self.clear_button = page.action(tr_noop("Clear Selection"), self.clear_selection, topic="delete_models")
        self.delete_button = page.action(tr_noop("Delete Selected Models..."), self.delete_ticked, topic="delete_models")
        self.delete_button.setObjectName("delete_models_button")
        # on the page margin, as every button row of the Settings Guide (the Model Tools row of the Details tab)
        page.button_row(form, (self.select_all_button, self.clear_button, self.delete_button))
        for widget in (self.search, self.list, self.note, self.count):
            self.ctx.hints.topic(widget, "delete_models")
        self.last_row = form.rowCount()
        theme.notifier.changed.connect(self._later_size)
        self._hide_watch = _HideWatch(page, self.forget_ticks)

    # --- the rows ------------------------------------------------------------------------------------------
    def rows(self) -> range:
        """The form rows of this tab (the break row before its heading is not one of them)."""
        return range(self.first_row + 1, self.last_row)

    def on_screen(self) -> bool:
        tabs = getattr(self.page, "tabs", None)
        return tabs is None or tabs.current() == TAB_DELETE

    def _row_size(self, model) -> tuple[int, bool]:
        """The bytes deleting ``model`` alone gives back, and whether its file is also kept elsewhere."""
        path = Path(model.path)
        if path.suffix.lower() == c.YAML:
            plans = MD.plan(self.ctx.registry, [model], self._parts)
            return (plans[0].size, plans[0].shared) if plans else (0, False)
        links = MD._links(path)
        return (0 if links > 1 else MD._size(path)), links > 1

    def refresh(self) -> None:
        """The list follows the page's installed models (the same order as the Details picker), the
        ticks kept for every model still installed. Off screen, the list only notes that it is stale
        and fills when the tab is shown (``show``): no file is read for a tab nobody sees."""
        if not self.on_screen():
            self._stale = True
            self._ticked &= {model_key(m) for _l, m in self.page._entries}
            return
        self._stale = False
        families = self.page._families
        self._parts = MD.demucs_parts_map(self.ctx.registry)
        labels = [label for label, _m in self.page._entries]
        rows = []
        for label, model in self.page._entries:
            try:
                badge = families.family(model).badge
            except Exception:  # noqa: BLE001 (a model whose family can't be read still lists)
                badge = ""
            size, shared = self._row_size(model)
            if labels.count(label) > 1:                 # two files under one name: say which is which
                label = f"{label} ({Path(model.path).name})"
            rows.append((model, label, badge, size, shared))
        self._rows = rows
        keys = {model_key(r[0]) for r in rows}
        self._ticked &= keys
        self._filling = True
        self.list.setUpdatesEnabled(False)
        try:
            self.list.clear()
            for model, label, badge, size, shared in rows:
                item = QListWidgetItem(label)
                item.setData(FAMILY_ROLE, badge)
                item.setData(KEY_ROLE, model_key(model))
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if model_key(model) in self._ticked else Qt.Unchecked)
                tip = [f"{label}   {badge}".strip(), Path(model.path).name, human_size(size) if size else ""]
                if shared:
                    tip.append(tr("Also kept elsewhere on this drive, for example by UVR5. Deleting it here frees no space."))
                item.setToolTip("\n".join(t for t in tip if t))
                item.setData(Qt.AccessibleTextRole, ", ".join(t for t in (label, badge) if t))
                self.list.addItem(item)
        finally:
            self.list.setUpdatesEnabled(True)
            self._filling = False
        self._filter()
        self._size_list()

    def show(self) -> None:
        """The tab came on screen: fill the list if a refresh waited."""
        if self._stale:
            self.refresh()

    def _filter(self, *_args) -> None:
        needle = self.search.text().strip()
        for i in range(self.list.count()):
            item = self.list.item(i)
            item.setHidden(bool(needle) and not matches(needle, f"{item.text()} {item.data(FAMILY_ROLE) or ''}"))
        self._show_count()

    def _later_size(self, *_args) -> None:
        QTimer.singleShot(0, self._size_list)

    def _size_list(self) -> None:
        """LIST_ROWS whole rows at the current text size."""
        try:
            row = self.list.sizeHintForRow(0) if self.list.count() else -1
        except RuntimeError:
            return
        if row <= 0:
            row = self.list.fontMetrics().height() + theme.pixel(8)
        frame = self.list.frameWidth() * 2
        self.list.setFixedHeight(row * LIST_ROWS + frame)

    def rescale(self) -> None:
        self._size_list()

    # --- the ticks -----------------------------------------------------------------------------------------
    def _on_item_changed(self, item) -> None:
        if self._filling:
            return
        key = item.data(KEY_ROLE)
        if item.checkState() == Qt.Checked:
            self._ticked.add(key)
        else:
            self._ticked.discard(key)
        self._show_count()

    def _set_all(self, on: bool, shown_only: bool) -> None:
        self._filling = True
        try:
            for i in range(self.list.count()):
                item = self.list.item(i)
                if shown_only and item.isHidden():
                    continue
                item.setCheckState(Qt.Checked if on else Qt.Unchecked)
                key = item.data(KEY_ROLE)
                if on:
                    self._ticked.add(key)
                else:
                    self._ticked.discard(key)
        finally:
            self._filling = False
        self._show_count()

    def select_all(self) -> None:
        """Ticks every model the list shows (all of them, or the ones the search found)."""
        self._set_all(True, shown_only=True)

    def clear_selection(self) -> None:
        """Clears every tick, the ones the search hides too (the safe way round for a delete)."""
        self._set_all(False, shown_only=False)

    def forget_ticks(self) -> None:
        """Leaving the page or closing the Settings Guide: ticks and the search are for now only.
        A delete still running keeps its own list of models."""
        if self._worker is not None:
            return
        self._ticked.clear()
        if self.search.text():
            self.search.clear()                 # refilters and says the count
        self._filling = True
        try:
            for i in range(self.list.count()):
                self.list.item(i).setCheckState(Qt.Unchecked)
        finally:
            self._filling = False
        self._show_count()

    def ticked_models(self) -> list:
        return [r[0] for r in self._rows if model_key(r[0]) in self._ticked]

    def _hidden_ticked(self) -> int:
        hidden = 0
        for i in range(self.list.count()):
            item = self.list.item(i)
            if item.isHidden() and item.data(KEY_ROLE) in self._ticked:
                hidden += 1
        return hidden

    def _show_count(self) -> None:
        """One plan of everything ticked, as the question makes: a Demucs part two ticked models
        share is counted once."""
        models = self.ticked_models()
        size = MD.total_size(MD.plan(self.ctx.registry, models, self._parts)) if models else 0
        self.count.setText(count_text(len(models), size, self._hidden_ticked()))

    # --- deleting --------------------------------------------------------------------------------------------
    def _ensemble_tags(self) -> set:
        """The models ticked in the main window's Ensemble list."""
        try:
            window = self.page.window()
            for owner in (window, window.parentWidget()):
                panel = getattr(owner, "ensemble", None)
                if panel is not None and callable(getattr(panel, "selected_tags", None)):
                    return set(panel.selected_tags())
        except Exception:  # noqa: BLE001 (no Ensemble list to ask: nothing ticked there)
            pass
        return set()

    def picked_count(self, models: list) -> int:
        """The models picked right now, on a page, as a secondary model or in the Ensemble list. A
        model whose name another installed model still answers to keeps its choice: not counted."""
        from uvr6.ui.dialogs.install_model import _BinderSettings

        settings = _BinderSettings(self.ctx)
        ensemble = self._ensemble_tags()
        registry = self.ctx.registry
        return sum(1 for m in models if not MD.answered_by_others(registry, m, models)
                   and (MD.picked_in(settings, m) or MD.model_tag(m) in ensemble))

    def _busy(self) -> str:
        """Why models can't be deleted right now, in the user's language, or "" when they can: a run (or a
        remix being made) holds the networks, and a download or an install is writing the models folder."""
        busy = getattr(self.ctx, "is_processing", None)
        if callable(busy) and busy():
            return tr(BUSY_TEXT)
        adding = getattr(self.ctx, "adding_models", None)
        what = adding() if callable(adding) else ""
        if what == "download":
            return tr(DOWNLOAD_BUSY_TEXT)
        if what == "install":
            return tr(INSTALL_BUSY_TEXT)
        return ""

    def _say_busy(self) -> bool:
        """Says why models can't be deleted now, if they can't. True when it said so."""
        busy = self._busy()
        if busy:
            QMessageBox.warning(self.page, tr("Delete Models"), busy)
        return bool(busy)

    def delete_ticked(self) -> None:
        if self._worker is not None:
            return
        models = self.ticked_models()
        if not models:
            self.count.setText(tr("Tick the models you want to delete first."))
            self.list.setFocus(Qt.OtherFocusReason)
            return
        if self._say_busy():
            return
        plans = MD.plan(self.ctx.registry, models, self._parts)
        no_bin = sum(1 for p in plans if p.files and not MD.bin_takes(p.files[0]))
        if no_bin and no_bin == len(plans):
            # every one is on a drive with no bin: the one question is about deleting them for good
            self.ask_and_delete_for_good(plans)
            return
        if not ask_to_delete(self.page, plans, self.picked_count(models), no_bin):
            return
        if self._say_busy():     # a run or a download started while the question was open
            return
        # the loaded network lets go of its file first (a file held open can't be moved)
        MD.forget_in_cache(getattr(self.ctx, "models_loaded", None), [f for p in plans for f in p.files])
        self._start(plans)

    def ask_and_delete_for_good(self, plans) -> None:
        """Models on a drive with no bin: deleted for good, only once the user says so."""
        if not plans or self._worker is not None:
            return
        if not ask_for_good(self.page, plans, self.picked_count([p.model for p in plans])):
            return
        if self._say_busy():
            return
        MD.forget_in_cache(getattr(self.ctx, "models_loaded", None), [f for p in plans for f in p.files])
        self._start(plans, for_good=True)

    def _start(self, plans, for_good: bool = False) -> None:
        """The move off the window's thread: a sleeping drive or forty models never stop the window."""
        from uvr6.ui.workers import FunctionWorker

        self._set_working(True)
        work = (lambda: MD.delete(plans, trash=MD.remove_for_good)) if for_good else (lambda: MD.delete(plans))
        self._worker = FunctionWorker(work, parent=self.page,
                                      on_done=lambda result: self._ended(result, plans, for_good),
                                      on_fail=lambda error: self._ended_badly(error, plans))
        self._worker.start()

    def _set_working(self, on: bool) -> None:
        for widget in (self.search, self.list, self.select_all_button, self.clear_button, self.delete_button):
            widget.setEnabled(not on)
        if on:
            self.page.setCursor(Qt.WaitCursor)
        else:
            self.page.unsetCursor()

    def _ended(self, result, plans, for_good: bool = False) -> None:
        self._worker = None
        self._set_working(False)
        self.finish(result, plans, for_good)

    def _ended_badly(self, error: str, plans) -> None:
        """The move itself raised (it never should: each file's refusal is caught). Nothing is known
        to have moved, so the lists look again."""
        log.warning("deleting models failed: %s", error)
        self._worker = None
        self._set_working(False)
        self.finish(MD.DeleteResult(), plans)

    def finish(self, result, plans, for_good: bool = False) -> None:
        """After the files moved: the choices that picked a deleted model are cleared, its loaded
        network let go, every list told, and anything that went wrong said in one box. Models kept
        because their drive has no bin are asked about last: deleting them is for good."""
        deleted = list(result.deleted)
        if deleted:
            from uvr6.ui.dialogs.install_model import _BinderSettings

            gone = [f for p in plans if p.model in deleted for f in p.files]
            registry = self.ctx.registry
            cleared = [m for m in deleted if not MD.answered_by_others(registry, m, deleted)]
            MD.forget_in_settings(_BinderSettings(self.ctx), cleared)
            MD.forget_in_cache(getattr(self.ctx, "models_loaded", None), gone)
            MD.forget_hashes(registry, gone)
            for model in deleted:
                self._ticked.discard(model_key(model))
            log.info("deleted %d model(s) %s: %s", len(deleted),
                     "for good" if for_good else "to the " + ("Recycle Bin" if sys.platform == "win32" else "Trash"),
                     [m.display_name for m in deleted])
            registry.reload_name_mappers()
            registry.refresh()
            self.ctx.signals.models_changed.emit()
            lost = {MD._key(p) for p in result.lost}
            in_bin = [m for m in deleted if MD._key(m.path) not in lost]
            notify = getattr(self.page.window(), "notify", None)
            if callable(notify):
                if for_good:
                    notify(done_for_good_text(deleted))
                elif in_bin:
                    notify(done_text(in_bin))
        if result.left_behind:
            log.warning("files left behind after deleting models: %s", [str(p) for p in result.left_behind])
        if result.lost:
            log.warning("files deleted for good, no bin took them: %s", [str(p) for p in result.lost])
        parts = []
        if result.failed:
            parts.append(failed_for_good_text(result.failed) if for_good else failed_text(result.failed))
        if result.left_behind:
            parts.append(left_behind_for_good_text(result.left_behind) if for_good
                         else left_behind_text(result.left_behind))
        if result.lost:
            parts.append(lost_text(result.lost))
        if parts:
            QMessageBox.warning(self.page, tr("Delete Models"), "\n\n".join(parts))
        self._show_count()
        if result.no_bin and not for_good:
            self.ask_and_delete_for_good(list(result.no_bin))


__all__ = ["DeleteModelsTab", "add_tabs", "TAB_DETAILS", "TAB_DELETE", "count_text", "question_text", "ask_to_delete",
           "for_good_text", "ask_for_good", "failed_text", "failed_for_good_text", "left_behind_text",
           "left_behind_for_good_text", "lost_text", "done_text",
           "done_for_good_text", "bin_name"]
