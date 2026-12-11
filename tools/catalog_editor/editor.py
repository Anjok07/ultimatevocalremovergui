"""The Model Catalog Editor window.

A plain window of standard Qt widgets over ``CatalogDocument``: the list of models on the left, the
form of the selected model on the right, and under the form what the Download Center will show for
it and what is wrong with it. Nothing here talks to the network: the only thing that leaves the
machine is a link opened in the browser when Open Link is chosen.

Every action has two halves: an ``on_...`` method that asks (a file dialog, a confirmation) and a
plain method that does the work, so the work can be driven without a dialog in the way.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QKeySequence, QPalette, QShortcut
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit, QProgressDialog, QPushButton,
                               QScrollArea, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from uvr6.models import model_catalog as MC
from uvr6.models import use_cases as U

from tools.catalog_editor import document as D

TITLE = "Model Catalog Editor"
FILE_FILTER = "Model catalog (*.json);;All files (*)"
PREVIEW_COLUMNS = (("model", "Model"), ("network", "Network"), ("model_type", "Model Type"), ("maintainer", "Maintainer"),
                   ("license", "License"))
ERROR_COLOR = QColor("#ff8a80")
WARNING_COLOR = QColor("#ffd27f")


def publish_steps(path) -> str:
    """Where the exported file is and the three steps that publish it."""
    repository, branch, target = D.publish_target()
    folder = target.rsplit("/", 1)[0] if "/" in target else "the top folder"
    return (f"The file to upload is here:\n{path}\n\n"
            f"1. Open https://github.com/{repository} in the browser, branch {branch}, folder {folder}.\n"
            f"2. Choose Add file, then Upload files, and drop {D.EXPORT_NAME} there (it replaces the one that is there). "
            f"Its path in the repository must be {target}.\n"
            f"3. Choose Commit changes. In UVR, Refresh List in the Download Center then shows the new catalog.")


def apply_dark_palette(app) -> None:
    app.setStyle("Fusion")
    palette = QPalette()
    for role, colour in ((QPalette.Window, "#1e1e1e"), (QPalette.WindowText, "#e6e6e6"), (QPalette.Base, "#151515"),
                         (QPalette.AlternateBase, "#232323"), (QPalette.Text, "#e6e6e6"), (QPalette.Button, "#2d2d2d"),
                         (QPalette.ButtonText, "#e6e6e6"), (QPalette.ToolTipBase, "#2d2d2d"), (QPalette.ToolTipText, "#e6e6e6"),
                         (QPalette.Highlight, "#3a6ea5"), (QPalette.HighlightedText, "#ffffff"), (QPalette.Link, "#7fb4ff"),
                         (QPalette.PlaceholderText, "#8a8a8a")):
        palette.setColor(role, QColor(colour))
    for role in (QPalette.Text, QPalette.ButtonText, QPalette.WindowText):
        palette.setColor(QPalette.Disabled, role, QColor("#777777"))
    app.setPalette(palette)


class HashWorker(QThread):
    """Reads a file off the GUI thread: its sha256 and size, or its UVR hash."""

    progress = Signal(int)          # percent
    done = Signal(dict)             # {"sha256": ..., "size": ..., "name": ...} or {"hash": ...}
    failed = Signal(str)

    def __init__(self, path, kind: str, parent=None) -> None:
        super().__init__(parent)
        self.path = str(path)
        self.kind = kind            # "sha256" or "uvr"
        self._percent = -1

    def _progress(self, done: int, total: int) -> None:
        percent = int(done * 100 / total) if total else 100
        if percent != self._percent:
            self._percent = percent
            self.progress.emit(percent)

    def run(self) -> None:
        try:
            if self.kind == "uvr":
                from uvr6.models.registry import uvr_model_hash

                value = uvr_model_hash(self.path)
                if value is None:
                    raise OSError("the file could not be read")
                result = {"hash": value}
            else:
                found = D.file_sha256(self.path, self._progress, self.isInterruptionRequested)
                if found is None:
                    return
                result = {"sha256": found[0], "size": found[1], "name": Path(self.path).name}
        except OSError as e:
            self.failed.emit(str(e))
            return
        self.done.emit(result)


class JsonEdit(QPlainTextEdit):
    """A text box for a JSON object, checked when the cursor leaves it."""

    left = Signal()

    def focusOutEvent(self, event) -> None:
        super().focusOutEvent(event)
        self.left.emit()


class MatchPicker(QDialog):
    """Choose an entry of the bundled download lists instead of typing its name."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Choose a model of the download lists")
        self.resize(760, 520)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Type to filter")
        self.list = QListWidget()
        for arch, name in D.download_entries():
            item = QListWidgetItem(f"{arch}   |   {name}")
            item.setData(Qt.UserRole, (arch, name))
            self.list.addItem(item)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.list.itemDoubleClicked.connect(lambda _item: self.accept())
        self.search.textChanged.connect(self._filter)
        layout = QVBoxLayout(self)
        layout.addWidget(self.search)
        layout.addWidget(self.list)
        layout.addWidget(buttons)

    def _filter(self, text: str) -> None:
        needle = text.strip().lower()
        for i in range(self.list.count()):
            item = self.list.item(i)
            item.setHidden(bool(needle) and needle not in item.text().lower())

    def chosen(self):
        item = self.list.currentItem()
        return item.data(Qt.UserRole) if item is not None and not item.isHidden() else None


class EditorWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.doc = D.CatalogDocument()
        self._loading = False               # the form is being filled: widget signals are not edits
        self._hash_worker = None
        self._hash_dialog = None
        self._last_url_field = None
        self.validate_dialog = None
        self.lines: dict[str, QLineEdit] = {}
        self.texts: dict[str, QPlainTextEdit] = {}
        self.url_fields: list[QLineEdit] = []
        self.resize(1320, 900)
        self._build_list()
        self._build_form()
        self._build_actions()
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.left_panel)
        splitter.addWidget(self.right_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)
        self.setCentralWidget(splitter)
        QApplication.instance().focusChanged.connect(self._focus_changed)
        self._fill_list()

    # ------------------------------------------------------------------------------ building
    def _build_list(self) -> None:
        self.left_panel = QWidget()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search the models (Ctrl+F)")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._apply_search)
        self.list = QListWidget()
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setTextElideMode(Qt.ElideRight)
        self.list.currentRowChanged.connect(self._selection_changed)
        self.count_label = QLabel("")
        layout = QVBoxLayout(self.left_panel)
        layout.setContentsMargins(6, 6, 0, 6)
        layout.addWidget(self.search)
        layout.addWidget(self.list, 1)
        layout.addWidget(self.count_label)
        delete = QShortcut(QKeySequence(Qt.Key_Delete), self.list)
        delete.setContext(Qt.WidgetShortcut)
        delete.activated.connect(self.on_remove)

    def _line(self, path: str, url: bool = False, placeholder: str = "") -> QLineEdit:
        edit = QLineEdit()
        edit.setPlaceholderText(placeholder)
        edit.textEdited.connect(lambda text, p=path: self._field_edited(p, text))
        self.lines[path] = edit
        if url:
            self.url_fields.append(edit)
        return edit

    def _text(self, path: str, height: int, as_list: bool = False) -> QPlainTextEdit:
        edit = QPlainTextEdit()
        edit.setTabChangesFocus(True)
        edit.setFixedHeight(height)
        edit.setProperty("as_list", as_list)
        edit.textChanged.connect(lambda p=path, e=edit: self._text_edited(p, e))
        self.texts[path] = edit
        return edit

    @staticmethod
    def _row(*widgets) -> QWidget:
        holder = QWidget()
        layout = QHBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        for widget in widgets:
            layout.addWidget(widget, 1 if isinstance(widget, (QLineEdit, QComboBox)) else 0)
        return holder

    def _build_form(self) -> None:
        self.tabs = QTabWidget()
        self.tabs.addTab(self._identity_tab(), "Identity")
        self.tabs.addTab(self._people_tab(), "People and links")
        self.tabs.addTab(self._description_tab(), "Description")
        self.tabs.addTab(self._download_tab(), "Download")
        self.tabs.addTab(self._install_tab(), "Install")
        self.tabs.addTab(self._capabilities_tab(), "Capabilities")

        preview_box = QGroupBox("Download Center preview")
        self.preview_table = QTableWidget(1, len(PREVIEW_COLUMNS))
        self.preview_table.setHorizontalHeaderLabels([label for _key, label in PREVIEW_COLUMNS])
        self.preview_table.verticalHeader().hide()
        self.preview_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.preview_table.setSelectionMode(QTableWidget.NoSelection)
        self.preview_table.setFocusPolicy(Qt.NoFocus)
        self.preview_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.preview_table.setFixedHeight(62)
        self.preview_hover = QLabel("")
        self.preview_hover.setWordWrap(True)
        self.preview_hover.setTextInteractionFlags(Qt.TextSelectableByMouse)
        preview_layout = QVBoxLayout(preview_box)
        preview_layout.addWidget(self.preview_table)
        preview_layout.addWidget(QLabel("Hover text of the row:"))
        preview_layout.addWidget(self.preview_hover)

        problems_box = QGroupBox("Problems of this model")
        self.problem_list = QListWidget()
        self.problem_list.setWordWrap(True)
        self.problem_list.setFocusPolicy(Qt.NoFocus)
        problems_layout = QVBoxLayout(problems_box)
        problems_layout.addWidget(self.problem_list)

        lower = QWidget()
        lower_layout = QVBoxLayout(lower)
        lower_layout.setContentsMargins(0, 0, 0, 0)
        lower_layout.addWidget(preview_box)
        lower_layout.addWidget(problems_box, 1)
        self.right_panel = QSplitter(Qt.Vertical)
        self.right_panel.addWidget(self.tabs)
        self.right_panel.addWidget(lower)
        self.right_panel.setStretchFactor(0, 3)
        self.right_panel.setStretchFactor(1, 2)

    def _identity_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        self.suggest_button = QPushButton("Suggest")
        self.suggest_button.setToolTip("An id from the architecture and the model file (or the name). For a new model only.")
        self.suggest_button.clicked.connect(self.suggest_id)
        form.addRow("Id", self._row(self._line("id", placeholder="lower case, never changed once published"), self.suggest_button))
        form.addRow("Name", self._line("name", placeholder="The display name. Needed for a model with its own download."))
        self.match_arch = QComboBox()
        self.match_arch.addItems(["", *MC.ARCHS])
        self.match_arch.currentTextChanged.connect(lambda text: self._field_edited("match.arch", text))
        self.pick_button = QPushButton("Choose...")
        self.pick_button.setToolTip("Choose the model from the download lists bundled with UVR.")
        self.pick_button.clicked.connect(self.on_pick_match)
        form.addRow("Match: architecture", self.match_arch)
        form.addRow("Match: name in the download lists", self._row(self._line("match.name"), self.pick_button))
        self.network = QComboBox()
        self.network.setEditable(True)
        self.network.currentTextChanged.connect(lambda text: self._field_edited("network", text))
        form.addRow("Network", self.network)
        self.model_type = QComboBox()
        self.model_type.setEditable(True)
        self.model_type.addItems(["", *MC.MODEL_TYPES])
        self.model_type.currentTextChanged.connect(lambda text: self._field_edited("model_type", text))
        form.addRow("Model type", self.model_type)
        self.category_boxes: dict[str, QCheckBox] = {}
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        for key in U.USE_CASES:
            box = QCheckBox(U.LABELS[key])
            box.toggled.connect(self._categories_edited)
            self.category_boxes[key] = box
            row.addWidget(box)
        row.addStretch(1)
        form.addRow("Categories", holder)
        return page

    def _people_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        form.addRow("Author", self._line("author", placeholder="Who trained the model. Never guessed."))
        form.addRow("Contributor", self._line("contributor"))
        self.from_link_button = QPushButton("From link")
        self.from_link_button.setToolTip("Fill the repository and its page from the download, model or source link.")
        self.from_link_button.clicked.connect(self.fill_from_link)
        form.addRow("Maintainer: repository", self._row(self._line("maintainer.repository", placeholder="owner/repository"), self.from_link_button))
        form.addRow("Maintainer: link", self._line("maintainer.url", url=True))
        form.addRow("Source link", self._line("source_url", url=True, placeholder="The page the model was published on"))
        form.addRow("Model link", self._line("model_url", url=True))
        form.addRow("Licence name", self._line("license.name", placeholder="MIT, CC BY 4.0 ... as the publisher declared it"))
        form.addRow("Licence link", self._line("license.url", url=True))
        self.no_license = QCheckBox("The publisher declared no licence")
        self.no_license.setToolTip("Ticked: the catalog records that no licence was declared.\n"
                                   "Not ticked, with no name: the catalog records nothing about the licence.")
        self.no_license.toggled.connect(self._no_license_toggled)
        form.addRow("", self.no_license)
        return page

    def _description_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        form.addRow("Best for", self._line("description.best_for", placeholder="One line. The first line of the hover text."))
        form.addRow("Short", self._text("description.short", 60))
        form.addRow("Details", self._text("description.details", 110))
        form.addRow("Strengths (one per line)", self._text("description.strengths", 76, as_list=True))
        form.addRow("Limitations (one per line)", self._text("description.limitations", 76, as_list=True))
        form.addRow("Workflow", self._text("description.workflow", 76))
        form.addRow("Technical", self._text("description.technical", 76))
        form.addRow("Tier", self._line("tier"))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        return scroll

    def _download_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.download_arch = QComboBox()
        self.download_arch.addItems(["", *MC.ARCHS])
        self.download_arch.currentTextChanged.connect(self._download_arch_edited)
        top = QFormLayout()
        top.addRow("Architecture", self.download_arch)
        layout.addLayout(top)
        self.files_table = QTableWidget(0, len(D.FILE_KEYS))
        self.files_table.setHorizontalHeaderLabels(["File name", "Link", "Kind", "sha256", "Size in bytes"])
        header = self.files_table.horizontalHeader()
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        self.files_table.setColumnWidth(0, 220)
        self.files_table.setColumnWidth(3, 200)
        self.files_table.itemChanged.connect(self._file_item_changed)
        layout.addWidget(self.files_table, 1)
        self.add_file_button = QPushButton("Add File")
        self.remove_file_button = QPushButton("Remove File")
        self.file_hash_button = QPushButton("Compute from a local file...")
        self.file_hash_button.setToolTip("Fill the sha256 and the size of the selected row from the file on your disk.")
        self.add_file_button.clicked.connect(self.add_file)
        self.remove_file_button.clicked.connect(self.remove_file)
        self.file_hash_button.clicked.connect(self.on_compute_file)
        buttons = QHBoxLayout()
        for button in (self.add_file_button, self.remove_file_button, self.file_hash_button):
            buttons.addWidget(button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        hosts = QLabel(f"Downloads are accepted from: {', '.join(MC.DOWNLOAD_HOSTS)}")
        hosts.setWordWrap(True)
        layout.addWidget(hosts)
        return page

    def _install_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        self.uvr_hash_button = QPushButton("Compute from a local file...")
        self.uvr_hash_button.setToolTip("The UVR hash of the model file on your disk (not its sha256).")
        self.uvr_hash_button.clicked.connect(self.on_compute_uvr_hash)
        form.addRow("UVR hash", self._row(self._line("install.hash", placeholder="32 characters"), self.uvr_hash_button))
        form.addRow("Config file name", self._line("install.config", placeholder="x.yaml"))
        self.params_edit = JsonEdit()
        self.params_edit.left.connect(lambda: self.commit_json("install.params"))
        self.params_error = QLabel("")
        self.params_error.setWordWrap(True)
        form.addRow("Params (JSON)", self.params_edit)
        form.addRow("", self.params_error)
        return page

    def _capabilities_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        self.capabilities_edit = JsonEdit()
        self.capabilities_edit.left.connect(lambda: self.commit_json("capabilities"))
        self.capabilities_error = QLabel("")
        self.capabilities_error.setWordWrap(True)
        form.addRow("Capabilities (JSON)", self.capabilities_edit)
        form.addRow("", self.capabilities_error)
        return page

    def _build_actions(self) -> None:
        def action(text: str, slot, shortcut=None) -> QAction:
            made = QAction(text, self)
            if shortcut is not None:
                made.setShortcut(shortcut)
            made.triggered.connect(lambda _checked=False: slot())
            return made

        self.new_action = action("New", self.on_new, QKeySequence("Ctrl+N"))
        self.open_action = action("Open...", self.on_open, QKeySequence("Ctrl+O"))
        self.open_bundled_action = action("Open Bundled Catalog", self.on_open_bundled)
        self.save_action = action("Save", self.on_save, QKeySequence("Ctrl+S"))
        self.save_as_action = action("Save As...", self.on_save_as, QKeySequence("Ctrl+Shift+S"))
        self.export_action = action("Export for GitHub...", self.on_export, QKeySequence("Ctrl+E"))
        self.validate_action = action("Validate All", self.validate_all, QKeySequence("F5"))
        self.add_action = action("Add", self.add_model)
        self.duplicate_action = action("Duplicate", self.duplicate_model, QKeySequence("Ctrl+D"))
        self.remove_action = action("Remove", self.on_remove)
        self.up_action = action("Move Up", lambda: self.move_model(-1), QKeySequence("Ctrl+Up"))
        self.down_action = action("Move Down", lambda: self.move_model(1), QKeySequence("Ctrl+Down"))
        self.describe_action = action("Apply a waiting description...", self.on_apply_description)
        self.link_action = action("Open Link", self.open_link, QKeySequence("Ctrl+L"))
        self.link_action.setToolTip("Open the link of the field the cursor is in, in the browser (https only).")
        self.find_action = action("Find", self.focus_search, QKeySequence("Ctrl+F"))
        quit_action = action("Quit", self.close, QKeySequence("Ctrl+Q"))

        file_menu = self.menuBar().addMenu("File")
        for item in (self.new_action, self.open_action, self.open_bundled_action, None, self.save_action, self.save_as_action,
                     self.export_action, None, quit_action):
            file_menu.addSeparator() if item is None else file_menu.addAction(item)
        model_menu = self.menuBar().addMenu("Model")
        for item in (self.add_action, self.duplicate_action, self.remove_action, None, self.up_action, self.down_action, None,
                     self.describe_action, self.link_action, None, self.find_action):
            model_menu.addSeparator() if item is None else model_menu.addAction(item)
        check_menu = self.menuBar().addMenu("Check")
        check_menu.addAction(self.validate_action)

        bar = self.addToolBar("Main")
        bar.setMovable(False)
        for item in (self.new_action, self.open_action, self.open_bundled_action, self.save_action, self.save_as_action,
                     self.export_action, None, self.validate_action, None, self.add_action, self.duplicate_action,
                     self.remove_action, None, self.describe_action, self.link_action):
            bar.addSeparator() if item is None else bar.addAction(item)

    # ------------------------------------------------------------------------------ the list
    def current_model(self) -> dict | None:
        row = self.list.currentRow()
        return self.doc.models[row] if 0 <= row < len(self.doc.models) else None

    def select(self, index: int) -> None:
        if 0 <= index < self.list.count():
            self.list.item(index).setHidden(False)
            self.list.setCurrentRow(index)
            self.list.scrollToItem(self.list.item(index))

    def select_id(self, model_id: str) -> bool:
        for n, model in enumerate(self.doc.models):
            if model.get("id") == model_id:
                self.select(n)
                return True
        return False

    def _fill_list(self, select: int = 0) -> None:
        """Rebuild the list from the document (after open, add, remove, move)."""
        self.list.blockSignals(True)
        self.list.clear()
        for _model in self.doc.models:
            self.list.addItem(QListWidgetItem(""))
        self.list.blockSignals(False)
        self._refresh_rows()
        self._apply_search(self.search.text())
        if self.doc.models:
            self.select(max(0, min(select, len(self.doc.models) - 1)))
        self._load_form()
        self._refresh_title()

    @staticmethod
    def _row_text(model: dict) -> str:
        name = model.get("name") if isinstance(model.get("name"), str) and model.get("name") else MC.entry_name(model)
        _, sep, rest = name.partition(":")
        name = rest.strip() if sep and rest.strip() else name
        return f"{model.get('id') or '(no id)'}    {name}"

    def _refresh_rows(self) -> list:
        """The text and the problem marker of every row. Returns the problems, computed once."""
        problems = self.doc.problems()
        errors = {p.index for p in problems if not p.warning}
        warnings = {p.index for p in problems if p.warning}
        normal = self.palette().color(QPalette.Text)
        for n, model in enumerate(self.doc.models):
            item = self.list.item(n)
            if item is None:
                continue
            mark = "(!) " if n in errors else ("(w) " if n in warnings else "")
            item.setText(mark + self._row_text(model))
            item.setForeground(ERROR_COLOR if n in errors else (WARNING_COLOR if n in warnings else normal))
            item.setToolTip("\n".join(p.text for p in problems if p.index == n))
        self.count_label.setText(f"{len(self.doc.models)} models, {len(errors)} with problems, {len(warnings - errors)} with warnings only")
        return problems

    def _apply_search(self, text: str) -> None:
        needle = text.strip().lower()
        for n, model in enumerate(self.doc.models):
            item = self.list.item(n)
            if item is None:
                continue
            hay = f"{model.get('id')} {model.get('name')} {MC.entry_name(model)} {model.get('author')} {model.get('network')}".lower()
            item.setHidden(bool(needle) and needle not in hay)

    def focus_search(self) -> None:
        self.search.setFocus()
        self.search.selectAll()

    def _selection_changed(self, _row: int) -> None:
        self._load_form()

    # ------------------------------------------------------------------------------ the form
    def _load_form(self) -> None:
        """Show the selected model in the form."""
        model = self.current_model()
        self._loading = True
        try:
            self.tabs.setEnabled(model is not None)
            shown = model or {}
            for path, edit in self.lines.items():
                edit.setText(str(self.doc.get(shown, path)))
            for path, edit in self.texts.items():
                value = self.doc.get(shown, path)
                edit.setPlainText("\n".join(value) if isinstance(value, list) else str(value))
            self.match_arch.setCurrentText(str(self.doc.get(shown, "match.arch")))
            networks = sorted({m["network"] for m in self.doc.models if isinstance(m.get("network"), str) and m["network"]})
            self.network.clear()
            self.network.addItems(["", *networks])
            self.network.setCurrentText(str(self.doc.get(shown, "network")))
            self.model_type.setCurrentText(str(self.doc.get(shown, "model_type")))
            categories = self.doc.get(shown, "categories")
            for key, box in self.category_boxes.items():
                box.setChecked(key in categories)
            declared_none = self.doc.license_state(shown) == D.LICENSE_NONE
            self.no_license.setChecked(declared_none)
            for path in ("license.name", "license.url"):
                self.lines[path].setEnabled(not declared_none)
            self.download_arch.setCurrentText(str(self.doc.get(shown, "download.arch")))
            self._load_files(shown)
            self.params_edit.setPlainText(self.doc.get_json(shown, "install.params"))
            self.capabilities_edit.setPlainText(self.doc.get_json(shown, "capabilities"))
            self.params_error.setText("")
            self.capabilities_error.setText("")
        finally:
            self._loading = False
        self._refresh_panels()

    def _load_files(self, model: dict) -> None:
        was = self._loading
        self._loading = True
        files = self.doc.files(model)
        self.files_table.setRowCount(len(files))
        for row, item in enumerate(files):
            for column, key in enumerate(D.FILE_KEYS):
                if key == "kind":
                    combo = QComboBox()
                    combo.addItems(list(MC.FILE_KINDS))
                    kind = str(item.get("kind", "model"))
                    if kind not in MC.FILE_KINDS:
                        combo.addItem(kind)
                    combo.setCurrentText(kind)
                    combo.currentTextChanged.connect(lambda text, r=row: self.set_file(r, "kind", text))
                    self.files_table.setCellWidget(row, column, combo)
                else:
                    value = item.get(key)
                    self.files_table.setItem(row, column, QTableWidgetItem("" if value is None else str(value)))
        self._loading = was

    def _field_edited(self, path: str, text: str) -> None:
        model = self.current_model()
        if self._loading or model is None:
            return
        if self.doc.set(model, path, text):
            self._after_change()

    def _text_edited(self, path: str, edit: QPlainTextEdit) -> None:
        model = self.current_model()
        if self._loading or model is None:
            return
        text = edit.toPlainText()
        if self.doc.set(model, path, text.split("\n") if edit.property("as_list") else text):
            self._after_change()

    def _categories_edited(self, _checked: bool = False) -> None:
        model = self.current_model()
        if self._loading or model is None:
            return
        ticked = [key for key, box in self.category_boxes.items() if box.isChecked()]
        unknown = [v for v in self.doc.get(model, "categories") if v not in U.USE_CASES]
        if self.doc.set(model, "categories", ticked + unknown):
            self._after_change()

    def _no_license_toggled(self, checked: bool) -> None:
        model = self.current_model()
        if self._loading or model is None:
            return
        self.doc.set_license_state(model, D.LICENSE_NONE if checked else D.LICENSE_UNKNOWN)
        self._loading = True
        for path in ("license.name", "license.url"):
            self.lines[path].setText("")
            self.lines[path].setEnabled(not checked)
        self._loading = False
        self._after_change()

    def _download_arch_edited(self, text: str) -> None:
        model = self.current_model()
        if self._loading or model is None:
            return
        if self.doc.set_download_arch(model, text):
            self._after_change()

    def _file_item_changed(self, item: QTableWidgetItem) -> None:
        if not self._loading:
            self.set_file(item.row(), D.FILE_KEYS[item.column()], item.text())

    def set_file(self, row: int, key: str, value) -> None:
        model = self.current_model()
        if self._loading or model is None:
            return
        if self.doc.set_file(model, row, key, value):
            self._after_change()

    def add_file(self) -> None:
        model = self.current_model()
        if model is None:
            return
        self.doc.add_file(model)
        self._load_files(model)
        self.files_table.setCurrentCell(self.files_table.rowCount() - 1, 0)
        self._after_change()

    def remove_file(self) -> None:
        model = self.current_model()
        row = self.files_table.currentRow()
        if model is None or row < 0:
            return
        self.doc.remove_file(model, row)
        self._load_files(model)
        self._after_change()

    def commit_json(self, path: str) -> bool:
        """Check a JSON box and write it into the model. False (and the reason under the box) when
        the text is not a JSON object: the model then keeps what it had."""
        model = self.current_model()
        if self._loading or model is None:
            return True
        edit, label = (self.params_edit, self.params_error) if path == "install.params" else (self.capabilities_edit, self.capabilities_error)
        before = self.doc.get_json(model, path)
        why = self.doc.set_json(model, path, edit.toPlainText())
        label.setText(why + " The model keeps what it had until this is corrected." if why else "")
        if not why and self.doc.get_json(model, path) != before:
            self._after_change()
        return not why

    def set_match(self, arch: str, name: str) -> None:
        model = self.current_model()
        if model is None:
            return
        self.doc.set(model, "match.arch", arch)
        self.doc.set(model, "match.name", name)
        self._load_form()
        self._after_change()

    def on_pick_match(self) -> None:
        picker = MatchPicker(self)
        if picker.exec() == QDialog.Accepted and picker.chosen() is not None:
            self.set_match(*picker.chosen())

    def suggest_id(self) -> None:
        model = self.current_model()
        if model is None:
            return
        files = [f for f in self.doc.files(model) if f.get("kind", "model") == "model" and f.get("name")]
        arch = self.doc.get(model, "download.arch") or self.doc.get(model, "match.arch")
        source = files[0]["name"] if files else (self.doc.get(model, "match.name") or self.doc.get(model, "name"))
        if not source:
            self.statusBar().showMessage("Add a download file, a match or a name first: the id is made from it.", 8000)
            return
        if self.doc.set(model, "id", self.doc.suggest_id(str(arch), str(source), skip=model)):
            self._load_form()
            self._after_change()

    def fill_from_link(self) -> None:
        model = self.current_model()
        if model is None:
            return
        if self.doc.fill_from_url(model):
            self._load_form()
            self._after_change()
        else:
            self.statusBar().showMessage("No download, model or source link names a Hugging Face or GitHub repository.", 8000)

    def _after_change(self) -> None:
        """Something in the document changed: the row markers, the preview, the problems, the title."""
        problems = self._refresh_rows()
        self._refresh_panels(problems)
        self._refresh_title()
        if self.validate_dialog is not None and self.validate_dialog.isVisible():
            self._fill_validate_list(problems)

    def _refresh_panels(self, problems: list | None = None) -> None:
        model = self.current_model()
        self.problem_list.clear()
        if model is None:
            for column in range(len(PREVIEW_COLUMNS)):
                self.preview_table.setItem(0, column, QTableWidgetItem(""))
            self.preview_hover.setText("")
            return
        preview = self.doc.download_center_preview(model)
        for column, (key, _label) in enumerate(PREVIEW_COLUMNS):
            cell = QTableWidgetItem(preview[key])
            cell.setToolTip(preview["hover"])
            self.preview_table.setItem(0, column, cell)
        self.preview_hover.setText(preview["hover"] or "(none: the model has no Best for line and no short description)")
        found = self.doc.problems_of(model, problems)
        for problem in found:
            item = QListWidgetItem(("Warning: " if problem.warning else "") + problem.text[:1].upper() + problem.text[1:] + ".")
            item.setForeground(WARNING_COLOR if problem.warning else ERROR_COLOR)
            self.problem_list.addItem(item)
        if not found:
            self.problem_list.addItem("No problems.")

    def _refresh_title(self) -> None:
        name = self.doc.path.name if self.doc.path else "new catalog"
        self.setWindowTitle(f"{name}{' *' if self.doc.dirty else ''} - {TITLE}")

    # ------------------------------------------------------------------------------ models
    def add_model(self) -> None:
        self.doc.add_model()
        self.search.clear()
        self._fill_list(len(self.doc.models) - 1)
        self.tabs.setCurrentIndex(0)

    def duplicate_model(self) -> None:
        row = self.list.currentRow()
        if row >= 0:
            self.doc.duplicate(row)
            self._fill_list(row + 1)

    def remove_model(self) -> None:
        row = self.list.currentRow()
        if row >= 0:
            self.doc.remove(row)
            self._fill_list(row)

    def on_remove(self) -> None:
        model = self.current_model()
        if model is None:
            return
        text = f"Remove {model.get('id') or 'this model'} from the catalog?"
        if self.doc.original_id(model):
            text += "\n\nIt was in the file when it was opened. If it is published, UVR will stop showing its description."
        if QMessageBox.question(self, TITLE, text, QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
            self.remove_model()

    def move_model(self, delta: int) -> None:
        row = self.list.currentRow()
        if row >= 0:
            self._fill_list(self.doc.move(row, delta))

    def apply_description(self, item: dict) -> None:
        model = self.current_model()
        if model is None:
            return
        self.doc.apply_description(model, item)
        self._load_form()
        self._after_change()

    def on_apply_description(self) -> None:
        model = self.current_model()
        if model is None:
            return
        try:
            items = D.curated_descriptions()
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, TITLE, f"The curated descriptions could not be read: {e}")
            return
        items.sort(key=lambda item: bool(item.get("entry_name")))          # the waiting ones first
        labels = [D.curated_label(item) for item in items]
        chosen, ok = QInputDialog.getItem(self, TITLE, f"Description to put on {model.get('id')}:", labels, 0, False)
        if not ok or chosen not in labels:
            return
        if MC.ModelMeta(model).has_description:
            answer = QMessageBox.question(self, TITLE, "This model has a description. Replace it?",
                                          QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                return
        self.apply_description(items[labels.index(chosen)])
        self.tabs.setCurrentIndex(2)

    # ------------------------------------------------------------------------------ links
    def _focus_changed(self, _old, new) -> None:
        if new in self.url_fields or new is self.files_table:
            self._last_url_field = new

    def link_to_open(self) -> str:
        """The link of the field the cursor is in (or was in last): a link field of the form, or
        the Link cell of the selected download file. "" when it is not a plain https address."""
        field = self._last_url_field
        if field is self.files_table:
            cell = self.files_table.item(self.files_table.currentRow(), D.FILE_KEYS.index("url"))
            text = cell.text() if cell is not None else ""
        else:
            text = field.text() if field is not None else ""
        text = text.strip()
        return text if text and not MC.check_url(text) else ""

    def open_link(self) -> bool:
        url = self.link_to_open()
        if not url:
            self.statusBar().showMessage("Put the cursor in a link field that holds an https address first.", 8000)
            return False
        QDesktopServices.openUrl(QUrl(url))
        return True

    # ------------------------------------------------------------------------------ hashes
    def start_hash(self, path, kind: str, on_done) -> None:
        """Read a file in a worker thread with a progress window, then hand the result to ``on_done``."""
        if self._hash_worker is not None and self._hash_worker.isRunning():
            return
        worker = HashWorker(path, kind, self)
        dialog = QProgressDialog(f"Reading {Path(path).name}...", "Cancel", 0, 100, self)
        dialog.setWindowTitle(TITLE)
        dialog.setWindowModality(Qt.WindowModal)
        dialog.setMinimumDuration(400)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        worker.progress.connect(dialog.setValue)
        dialog.canceled.connect(worker.requestInterruption)
        worker.done.connect(on_done)
        worker.failed.connect(lambda text: QMessageBox.warning(self, TITLE, f"The file could not be read: {text}"))
        worker.finished.connect(dialog.close)
        self._hash_worker, self._hash_dialog = worker, dialog
        worker.start()

    def compute_file(self, path, row: int) -> None:
        """Fill the sha256 and the size (and the name, when the row has none) of a download file."""
        model = self.current_model()
        if model is None or not 0 <= row < len(self.doc.files(model)):
            return

        def done(result: dict) -> None:
            if row >= len(self.doc.files(model)):
                return
            self.doc.set_file(model, row, "sha256", result["sha256"])
            self.doc.set_file(model, row, "size", result["size"])
            if not self.doc.files(model)[row].get("name"):
                self.doc.set_file(model, row, "name", result["name"])
            if self.current_model() is model:
                self._load_files(model)
            self._after_change()

        self.start_hash(path, "sha256", done)

    def on_compute_file(self) -> None:
        row = self.files_table.currentRow()
        if row < 0:
            self.statusBar().showMessage("Select the row of the file first (Add File makes one).", 8000)
            return
        path, _filter = QFileDialog.getOpenFileName(self, "The file on your disk", "", "All files (*)")
        if path:
            self.compute_file(path, row)

    def compute_uvr_hash(self, path) -> None:
        model = self.current_model()
        if model is None:
            return

        def done(result: dict) -> None:
            self.doc.set(model, "install.hash", result["hash"])
            if self.current_model() is model:
                self.lines["install.hash"].setText(result["hash"])
            self._after_change()

        self.start_hash(path, "uvr", done)

    def on_compute_uvr_hash(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(self, "The model file on your disk", "", "All files (*)")
        if path:
            self.compute_uvr_hash(path)

    # ------------------------------------------------------------------------------ files
    def open_path(self, path) -> bool:
        """Open a catalog file. A file that is not one is refused with a plain message and the
        document in hand stays."""
        try:
            self.doc.open(path)
        except MC.ModelCatalogError as e:
            QMessageBox.warning(self, TITLE, f"{path}\n\n{e}")
            return False
        self.search.clear()
        self._fill_list(0)
        if self.doc.notes:
            QMessageBox.information(self, TITLE, "\n".join(self.doc.notes))
        return True

    def confirm_discard(self) -> bool:
        """True when it is fine to drop the document in hand (nothing unsaved, saved now, or the
        user chose to discard)."""
        if not self.doc.dirty:
            return True
        answer = QMessageBox.question(self, TITLE, "The catalog has unsaved changes. Save them?",
                                      QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
        if answer == QMessageBox.Save:
            return self.on_save()
        return answer == QMessageBox.Discard

    def on_new(self) -> None:
        if self.confirm_discard():
            self.doc.new()
            self._fill_list(0)

    def on_open(self) -> None:
        if not self.confirm_discard():
            return
        start = str(self.doc.path.parent) if self.doc.path else str(D.BUNDLED_CATALOG.parent)
        path, _filter = QFileDialog.getOpenFileName(self, "Open a model catalog", start, FILE_FILTER)
        if path:
            self.open_path(path)

    def on_open_bundled(self) -> None:
        if self.confirm_discard():
            self.open_path(D.BUNDLED_CATALOG)

    def save_to(self, path) -> bool:
        self.commit_json("install.params")
        self.commit_json("capabilities")
        try:
            self.doc.save(path)
        except OSError as e:
            QMessageBox.warning(self, TITLE, f"The file could not be saved: {e}")
            return False
        self._refresh_title()
        self.statusBar().showMessage(f"Saved {self.doc.path}", 8000)
        return True

    def on_save(self) -> bool:
        if self.doc.path is None:
            return self.on_save_as()
        return self.save_to(self.doc.path)

    def on_save_as(self) -> bool:
        start = str(self.doc.path) if self.doc.path else str(Path.home() / D.EXPORT_NAME)
        path, _filter = QFileDialog.getSaveFileName(self, "Save the model catalog", start, FILE_FILTER)
        return bool(path) and self.save_to(path)

    def export_to(self, folder) -> Path | None:
        """Write the file to upload into ``folder``, under the name UVR fetches it by."""
        self.commit_json("install.params")
        self.commit_json("capabilities")
        try:
            path = self.doc.export(folder)
        except OSError as e:
            QMessageBox.warning(self, TITLE, f"The file could not be written: {e}")
            return None
        self._refresh_title()
        self.statusBar().showMessage(f"Exported {path}", 8000)
        return path

    def on_export(self) -> None:
        errors = [p for p in self.doc.problems() if not p.warning]
        if errors:
            names = sorted({p.label for p in errors})
            answer = QMessageBox.question(
                self, TITLE,
                f"{len(names)} models have problems ({', '.join(names[:6])}{' ...' if len(names) > 6 else ''}). UVR leaves such "
                "a model out and uses what is bundled for it. Validate All lists them.\n\nExport anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                return
        start = str(self.doc.path.parent) if self.doc.path and self.doc.path != D.BUNDLED_CATALOG else str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, f"Folder to write {D.EXPORT_NAME} into", start)
        if not folder:
            return
        path = self.export_to(folder)
        if path is not None:
            QMessageBox.information(self, "Export for GitHub", publish_steps(path))

    # ------------------------------------------------------------------------------ validate all
    def validate_all(self) -> QDialog:
        """Every problem of the document in a window of its own. Double click jumps to the model."""
        if self.validate_dialog is None:
            dialog = QDialog(self)
            dialog.setWindowTitle("Validate All")
            dialog.resize(900, 460)
            dialog.summary = QLabel("")
            dialog.list = QListWidget()
            dialog.list.setWordWrap(True)
            dialog.list.itemDoubleClicked.connect(self._jump_to_problem)
            layout = QVBoxLayout(dialog)
            layout.addWidget(dialog.summary)
            layout.addWidget(dialog.list)
            layout.addWidget(QLabel("Double click a line to go to the model."))
            self.validate_dialog = dialog
        self._fill_validate_list(self.doc.problems())
        self.validate_dialog.show()
        self.validate_dialog.raise_()
        return self.validate_dialog

    def _fill_validate_list(self, problems: list) -> None:
        dialog = self.validate_dialog
        dialog.list.clear()
        for problem in problems:
            item = QListWidgetItem(problem.sentence())
            item.setData(Qt.UserRole, problem.index)
            item.setForeground(WARNING_COLOR if problem.warning else ERROR_COLOR)
            dialog.list.addItem(item)
        errors = len([p for p in problems if not p.warning])
        if not problems:
            dialog.summary.setText(f"No problems in {len(self.doc.models)} models. The catalog can be exported.")
        else:
            dialog.summary.setText(f"{errors} problems and {len(problems) - errors} warnings in {len(self.doc.models)} models. "
                                   "UVR leaves a model with a problem out. A warning does not stop it.")

    def _jump_to_problem(self, item: QListWidgetItem) -> None:
        index = item.data(Qt.UserRole)
        if isinstance(index, int):
            self.search.clear()
            self.select(index)

    # ------------------------------------------------------------------------------ closing
    def closeEvent(self, event) -> None:
        if not self.confirm_discard():
            event.ignore()
            return
        if self._hash_worker is not None and self._hash_worker.isRunning():
            self._hash_worker.requestInterruption()
            self._hash_worker.wait(5000)
        event.accept()


def main(argv=None) -> int:
    argv = list(sys.argv if argv is None else argv)
    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName(TITLE)
    apply_dark_palette(app)
    window = EditorWindow()
    target = Path(argv[1]) if len(argv) > 1 else D.BUNDLED_CATALOG
    if target.is_file():
        window.open_path(target)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
