"""Cocoa menu bar and Finder document delivery for the Qt desktop app."""
from PySide6.QtCore import QEvent, QObject, QTimer, Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QPushButton, QWidget

from uvr6.platform import open_path
from uvr6.ui import accessibility, i18n


class FinderOpens(QObject):
    """Finder can send one event per file while the splash is pumping events."""

    def __init__(self, app):
        super().__init__(app)
        self.window = None
        self.pending = []
        self.timer = QTimer(self, singleShot=True, interval=50)
        self.timer.timeout.connect(self.flush)
        app.installEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.FileOpen and event.url().isLocalFile():
            self.pending.append(event.url().toLocalFile())
            if self.window is not None:
                self.timer.start()
            return True
        return False

    def attach(self, window):
        self.window = window
        if self.pending:
            self.timer.start()

    def flush(self):
        paths, self.pending = self.pending, []
        window = self.window
        if window.tool_inputs_window_applies():
            window.tools.set_tool_inputs(window.tools.tool_inputs() + paths)
        else:
            window.add_inputs(paths)
        window.setWindowState(window.windowState() & ~Qt.WindowMinimized)
        window.raise_()
        window.activateWindow()


def model_prompt(window):
    """The local Mac build ships without model weights."""
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    label = QLabel()
    i18n.bind_text(label, "No models are installed yet.")
    layout.addWidget(label, 1)
    install = QPushButton()
    i18n.bind_text(install, "Install Model...")
    install.clicked.connect(lambda: window.open_install_model())
    layout.addWidget(install)
    download = QPushButton()
    i18n.bind_text(download, "Download Center")
    download.clicked.connect(lambda: window._open_download_center())
    download.setEnabled(window.ctx.is_online)
    window.ctx.signals.online_state_changed.connect(download.setEnabled)
    layout.addWidget(download)
    return row


class _FollowButton(QObject):
    """Keep menu and keyboard availability in sync with the processing controls."""

    def __init__(self, action, button):
        super().__init__(action)
        self.action = action
        action.setEnabled(button.isEnabled())

    def eventFilter(self, button, event):
        if event.type() == QEvent.EnabledChange:
            self.action.setEnabled(button.isEnabled())
        return False


def install_menus(window, slots):
    """Use one QAction per command so Qt never dispatches a shortcut twice."""
    bar = window.menuBar()
    bar.setNativeMenuBar(True)
    actions = {}

    def menu(title):
        result = bar.addMenu(title)
        i18n.bind_text(result, title, "setTitle")
        return result

    def add(parent, title, callback, keys="", role=QAction.NoRole):
        action = QAction(parent)
        action.setMenuRole(role)
        i18n.bind_text(action, title)
        if keys:
            action.setShortcut(QKeySequence(keys))
        action.triggered.connect(lambda checked=False: callback())
        parent.addAction(action)
        return action

    def command(parent, name, role=QAction.NoRole):
        row = accessibility.shortcut_for(name)
        actions[name] = add(parent, row.title, slots[name], row.keys, role)

    file = menu("File")
    command(file, "select_input")
    add(file, "Select Input Folder", window.select_input_folder)
    command(file, "input_manager")
    file.addSeparator()
    command(file, "select_output")
    add(file, "Open Output Folder", window._open_output_folder)
    file.addSeparator()
    add(file, "Close Window", lambda: (QApplication.activeWindow() or window).close(), "Ctrl+W")
    command(file, "settings", QAction.PreferencesRole)

    workflow = menu("Workflow")
    for name in ("workflow_separation", "workflow_ensemble", "workflow_tools", "advanced"):
        command(workflow, name)
    workflow.addSeparator()
    command(workflow, "start")
    command(workflow, "stop")
    command(workflow, "results")
    for name, button in (("start", window.start_button), ("stop", window.stop_button),
                         ("results", window.results_button)):
        button.installEventFilter(_FollowButton(actions[name], button))

    models = menu("Models")
    command(models, "download_center")
    add(models, "Install Model", window.open_install_model)
    add(models, "Installed Models", window.open_installed_models)
    add(models, "Open Models Folder", lambda: open_path(window.ctx.paths.models_dir))

    help_menu = menu("Help")
    add(help_menu, "Help Guide", window.open_help)
    command(help_menu, "shortcuts")
    return actions
