"""Install Model (the UVR5 installer, rebuilt as a UVR6 window) and the model info and alias widgets.

The window answers the five questions in order: what model am I installing (the file row), what
type of model is it (told by the file, or chosen when UVR cannot tell), am I copying or moving it
(Copy is the default), did UVR recognize it (the install runs the real loader off the GUI thread
and reports), and what will it be called (the alias row, live once the model is installed).

``ModelInfoBlock`` (the installed file, its type, its UID, its settings file, with Copy Name, Copy
UID, Copy All and Open Settings File) and ``AliasRow`` (set, change or remove the alias of one
model) are shared with the Installed Models page of the Settings Guide, so a model is managed the
same way wherever it is met. The logic lives in uvr6.models.installer; this module only drives it.
"""
from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QPushButton, QRadioButton,
    QSizePolicy, QStackedWidget, QVBoxLayout, QWidget,
)

from uvr6 import constants as c
from uvr6.models import installer as I
from uvr6.platform import open_path
from uvr6.ui import i18n, theme
from uvr6.ui.context import UIContext
from uvr6.ui.i18n import tr, tr_noop
from uvr6.ui.widgets.common import OptionCombo, PathRow, condition_label, group_heading, hint_label, section_label, title_label
from uvr6.ui.widgets.segmented import SegmentedControl

INSTALL_TOPIC = "install_model"
SOURCE_HF = "hugging_face"
SOURCE_MANUAL = "manual"


class _BinderSettings:
    """The live settings through the binder, so a renamed reference reaches the open window."""

    def __init__(self, ctx: UIContext):
        self.ctx = ctx

    def get(self, key: str, default=None):
        return self.ctx.settings.get(key, default)

    def set(self, key: str, value) -> None:
        self.ctx.binder.set_value(key, value)


def alias_manager(ctx: UIContext) -> I.AliasManager:
    return I.AliasManager(ctx.registry, _BinderSettings(ctx), ctx.presets)


# ------------------------------------------------------------------ the model's identity
class ModelInfoBlock(QWidget):
    """The raw model name, the type, the UID and the settings file of one model, with copy actions
    (UVR5's "Model Installed: ... / Model UID: ..." lines and their right click menu)."""

    def __init__(self, ctx: UIContext, parent: QWidget | None = None):
        super().__init__(parent)
        self.ctx = ctx
        self._name = ""
        self._uid = ""
        self._settings_file = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.layout_ = layout
        self.rows: dict[str, tuple[QLabel, QLabel]] = {}
        for key, label in (("name", tr_noop("Model")), ("kind", tr_noop("Type")), ("uid", tr_noop("Model UID")),
                           ("file", tr_noop("Settings File"))):
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            head = section_label(label, inline=True)
            head.setFixedWidth(theme.pixel(92))
            value = QLabel("")
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            value.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            if key in ("uid", "file"):
                value.setProperty("role", "status")
            row.addWidget(head)
            row.addWidget(value, 1)
            layout.addLayout(row)
            self.rows[key] = (head, value)
        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        self.actions_layout = actions
        self.copy_name = self._link("Copy Name", lambda: self._copy(self._name))
        self.copy_uid = self._link("Copy UID", lambda: self._copy(self._uid))
        self.copy_all = self._link("Copy All", lambda: self._copy(self.text()))
        self.open_file = self._link("Open Settings File", self._open_settings_file)
        for button in (self.copy_name, self.copy_uid, self.copy_all, self.open_file):
            actions.addWidget(button)
        actions.addStretch(1)
        layout.addLayout(actions)
        theme.notifier.changed.connect(self.rescale)
        # a new language changes the heads' widths: measured once their own texts have changed
        i18n.bind(self, self._rescale_soon, tag="head_width")
        self.rescale()
        self.clear()

    def _rescale_soon(self) -> None:
        from PySide6.QtCore import QTimer

        QTimer.singleShot(0, self._rescale_if_alive)

    def _rescale_if_alive(self) -> None:
        import shiboken6

        if shiboken6.isValid(self):
            self.rescale()

    def _link(self, text: str, slot) -> QPushButton:
        button = QPushButton()
        i18n.bind_text(button, text)
        button.setCursor(Qt.PointingHandCursor)
        button.clicked.connect(slot)
        return button

    def rescale(self) -> None:
        t = theme.current()
        self.layout_.setSpacing(t.label_gap)
        self.actions_layout.setSpacing(t.inline_gap + 6)
        # one column for the four heads, as wide as the widest needs: a fixed width would cut the
        # longer translated heads at the larger text sizes
        heads = [head for head, _value in self.rows.values()]
        for head in heads:
            head.ensurePolished()
        width = max([theme.pixel(92)] + [head.fontMetrics().horizontalAdvance(head.text()) + 2 for head in heads])
        for head in heads:
            head.setFixedWidth(width)

    def show_model(self, name: str, kind: str, uid: str | None, settings_file: str = "", config_file: str = "") -> None:
        """``settings_file``: the file UVR keeps this model's own settings in, when it has one.
        ``config_file``: the config (a .yaml) the model runs with, when it runs with one. The line
        says which of them the model uses, or that the model is built in."""
        self._name = name
        self._uid = uid or ""
        own = settings_file if settings_file and os.path.isfile(settings_file) else ""
        config = config_file if config_file and os.path.isfile(config_file) else ""
        self._settings_file = own or config
        if own and config:
            shown = tr("{name} (your settings for this model), with {config}").format(
                name=os.path.basename(own), config=os.path.basename(config))
        elif own:
            shown = tr("{name} (your settings for this model)").format(name=os.path.basename(own))
        elif config:
            shown = tr("{name} (the config this model runs with)").format(name=os.path.basename(config))
        elif name:
            shown = tr("Built in. UVR already knows this model's settings.")
        else:
            shown = ""
        self._settings_shown = shown
        self.rows["name"][1].setText(name)
        self.rows["kind"][1].setText(kind)
        self.rows["uid"][1].setText(self._uid or tr("(not available)"))
        self.rows["file"][1].setText(shown)
        self.rows["file"][1].setToolTip(self._settings_file or shown)
        self.copy_name.setEnabled(bool(name))
        self.copy_uid.setEnabled(bool(self._uid))
        self.copy_all.setEnabled(bool(name))
        self.open_file.setEnabled(bool(self._settings_file))

    def clear(self) -> None:
        self._name = self._uid = self._settings_file = ""
        for key, (_head, value) in self.rows.items():
            value.setText("")
            value.setToolTip("")
        for button in (self.copy_name, self.copy_uid, self.copy_all, self.open_file):
            button.setEnabled(False)

    def text(self) -> str:
        """The lines as UVR5 copied them."""
        lines = [tr("Model: {name}").format(name=self._name), tr("Type: {kind}").format(kind=self.rows["kind"][1].text()),
                 tr("Model UID: {uid}").format(uid=self._uid or tr("(not available)"))]
        if self._settings_file:
            lines.append(tr("Settings File: {settings_file}").format(settings_file=self._settings_file))
        elif getattr(self, "_settings_shown", ""):
            lines.append(tr("Settings File: {settings_file}").format(settings_file=self._settings_shown))
        return "\n".join(lines)

    @staticmethod
    def _copy(text: str) -> None:
        if text and QApplication.instance() is not None:
            QApplication.clipboard().setText(text)

    def _open_settings_file(self) -> None:
        if self._settings_file and os.path.isfile(self._settings_file):
            open_path(os.path.dirname(self._settings_file))


def config_file_of(ctx, arch: str, digest: str | None) -> str:
    """The config (.yaml) a model runs with, as a path, "" when it runs without one or it is not
    known: what UVR's tables or the model's own settings name for it."""
    if not digest:
        return ""
    try:
        params = ctx.metadata.lookup(arch, digest) or {}
        name = params.get("config_yaml") if isinstance(params, dict) else None
        if not name:
            return ""
        for path in (ctx.metadata.mdx_c_config_path(str(name)), ctx.metadata.apollo_config_path(str(name))):
            if os.path.isfile(str(path)):
                return str(path)
    except Exception:  # noqa: BLE001 (a line of information: a table that cannot be read leaves it out)
        return ""
    return ""


# ------------------------------------------------------------------ the alias
class AliasRow(QWidget):
    """An alias for one model: the field, Set Alias, Remove Alias, one line of feedback.

    ``set_model(arch, model_name)`` binds it; ``changed`` fires after a set or a remove, with the
    message the user should read."""

    changed = Signal(str)       # the message

    def __init__(self, ctx: UIContext, parent: QWidget | None = None):
        super().__init__(parent)
        self.ctx = ctx
        self._arch = ""
        self._model_name = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.layout_ = layout
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        self.row_layout = row
        self.field = QLineEdit()
        i18n.bind_text(self.field, "Your own name for this model", "setPlaceholderText")
        self.field.setMaxLength(25)
        self.field.returnPressed.connect(self.apply)
        self.set_button = QPushButton()
        i18n.bind_text(self.set_button, "Set Alias")
        self.set_button.clicked.connect(self.apply)
        self.remove_button = QPushButton()
        i18n.bind_text(self.remove_button, "Remove Alias")
        self.remove_button.clicked.connect(self.remove)
        row.addWidget(self.field, 1)
        row.addWidget(self.set_button)
        row.addWidget(self.remove_button)
        layout.addLayout(row)
        self.note = condition_label("")
        layout.addWidget(self.note)
        self.ctx.hints.topic(self.field, "model_alias")
        self.ctx.hints.topic(self.set_button, "model_alias")
        self.ctx.hints.topic(self.remove_button, "model_alias")
        theme.notifier.changed.connect(self.rescale)
        self.rescale()
        self.set_model("", "")

    def rescale(self) -> None:
        t = theme.current()
        self.layout_.setSpacing(t.label_gap)
        self.row_layout.setSpacing(t.button_gap)

    def set_model(self, arch: str, model_name: str) -> None:
        self._arch, self._model_name = arch, model_name
        self._say("", warning=False)
        can = bool(arch and model_name and I.has_alias(arch))
        self.field.setEnabled(can)
        self.set_button.setEnabled(can)
        current = self.ctx.registry.user_alias(arch, model_name) if can else ""
        self.field.setMaxLength(I.alias_limit(arch) if arch in I.SPECS else 25)
        self.field.setText(current)
        self.remove_button.setEnabled(bool(current))
        if arch and model_name and not can:
            self._say(tr("{0} models keep their own names.").format(tr(I.spec_of(arch).label)), warning=False)

    def current_alias(self) -> str:
        return self.ctx.registry.user_alias(self._arch, self._model_name) if self._arch else ""

    def _waits_for_the_process(self) -> bool:
        """True, and said, while UVR is processing. An alias is the name the model goes
        by: setting or removing one rewrites the live settings, the saved settings and the saved
        ensembles, and a process finds each of its models by that name when it reaches it. The change
        waits for the process, like saving, loading or resetting settings does, and is refused with the
        same words (in a message: the row's one line would cut them). What was typed stays in the field."""
        busy = getattr(self.ctx, "is_processing", None)
        if not (callable(busy) and busy()):
            return False
        from PySide6.QtWidgets import QMessageBox

        from uvr6.ui import strings as S

        QMessageBox.warning(self, tr(S.SET_TO_ANY_PROCESS_ERROR[0]), tr(S.SET_TO_ANY_PROCESS_ERROR[1]))
        return True

    def apply(self) -> None:
        if not self._arch or not self._model_name:
            return
        if self._waits_for_the_process():
            return
        ok, message = alias_manager(self.ctx).set(self._arch, self._model_name, self.field.text())
        self._say(message, warning=not ok)        # translated by the installer, where it is written
        if ok:
            self.field.setText(self.ctx.registry.user_alias(self._arch, self._model_name))
            self.remove_button.setEnabled(True)
            self.ctx.signals.models_changed.emit()
            self.changed.emit(message)

    def remove(self) -> None:
        if not self._arch or not self._model_name:
            return
        if self._waits_for_the_process():
            return
        ok, message = alias_manager(self.ctx).remove(self._arch, self._model_name)
        self._say(message, warning=not ok)
        if ok:
            self.field.setText("")
            self.remove_button.setEnabled(False)
            self.ctx.signals.models_changed.emit()
            self.changed.emit(message)

    def _say(self, text: str, warning: bool) -> None:
        self.note.setText(text)
        self.note.setProperty("role", "condition" if warning else "hint")
        self.note.style().unpolish(self.note)
        self.note.style().polish(self.note)


# ------------------------------------------------------------------ the Pre-process Model choice
PRE_PROC_CHOICE_LABELS = {
    "Automatic": tr_noop("Automatic"),
    "Always": tr_noop("Always"),
    "Never": tr_noop("Never"),
}


class PreProcChoiceRow(QWidget):
    """The model's Pre-process Model choice (uvr6.models.preproc_choice): Automatic, Always or Never,
    set where the alias is set. ``auto_save`` stores a change at once (Installed Models, Install
    Model). Without it the caller stores ``choice()`` itself (the Model Settings window on Save)."""

    changed = Signal(str)       # the message

    def __init__(self, ctx: UIContext, parent: QWidget | None = None, auto_save: bool = True):
        from uvr6.models import preproc_choice

        super().__init__(parent)
        self.ctx = ctx
        self.auto_save = auto_save
        self._arch = ""
        self._model_name = ""
        self._choices = list(preproc_choice.CHOICES)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.layout_ = layout
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        self.label = section_label(tr_noop("Use for This Model"), inline=True)
        self.combo = OptionCombo([])
        self.label.setBuddy(self.combo)
        row.addWidget(self.label)
        row.addWidget(self.combo)
        row.addStretch(1)
        layout.addLayout(row)
        self.note = condition_label("")
        self.note.setProperty("role", "hint")
        layout.addWidget(self.note)
        self.ctx.hints.topic(self.combo, "model_pre_proc_choice")
        self.combo.currentIndexChanged.connect(self._on_changed)
        i18n.bind(self.combo, self._fill)
        theme.notifier.changed.connect(self.rescale)
        self.rescale()
        self.set_model("", "")

    def rescale(self) -> None:
        t = theme.current()
        self.layout_.setSpacing(t.label_gap)
        self._fit_combo()

    def _fit_combo(self) -> None:
        """The box stands at its own width (nothing stretches it). The theme draws the text a few
        pixels narrower than the width the box asks for, so it asks for that much more and the
        word is never cut."""
        self.combo.ensurePolished()
        self.combo.setMinimumWidth(self.combo.sizeHint().width() + theme.pixel(12))

    def _fill(self) -> None:
        index = max(0, self.combo.currentIndex())
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItems([tr(PRE_PROC_CHOICE_LABELS[choice]) for choice in self._choices])
        self.combo.setCurrentIndex(index)
        self.combo.blockSignals(False)
        self._fit_combo()
        # the note under the box follows the language too
        note = getattr(self, "_note_text", None)
        if note is not None:
            self.note.setText(note())

    def _set_note(self, note) -> None:
        """``note`` makes the line's text in the current language (None leaves it empty)."""
        self._note_text = note
        self.note.setText(note() if note is not None else "")

    def set_model(self, arch: str, model_name: str) -> None:
        from uvr6.models import preproc_choice

        self._arch, self._model_name = arch, model_name
        can = bool(arch and model_name and preproc_choice.has_choice(arch))
        current = preproc_choice.get(self.ctx.registry.paths, arch, model_name) if can else preproc_choice.AUTOMATIC
        self._fill()
        self.combo.blockSignals(True)
        self.combo.setCurrentIndex(self._choices.index(current))
        self.combo.blockSignals(False)
        self.combo.setEnabled(can)
        if arch and model_name and not can:
            if arch == c.DEMUCS_ARCH_TYPE:
                self._set_note(lambda: tr("Demucs models follow UVR's own rule: three stems or more use it, two stem models never do."))
            else:
                self._set_note(lambda: tr("The Pre-process Model does not apply to this kind of model."))
        else:
            self._set_note(None)

    def choice(self) -> str:
        index = self.combo.currentIndex()
        return self._choices[index] if 0 <= index < len(self._choices) else self._choices[0]

    def save(self) -> str:
        """Store the choice shown. Returns the message for the user ("" when nothing was stored)."""
        from uvr6.models import preproc_choice

        if not (self._arch and self._model_name and preproc_choice.has_choice(self._arch)):
            return ""
        try:
            preproc_choice.set_choice(self.ctx.registry.paths, self._arch, self._model_name, self.choice())
        except OSError as e:
            return tr("The Pre-process Model choice could not be saved: {error}").format(error=e)
        return tr("Pre-process Model for this model: {choice}.").format(choice=tr(PRE_PROC_CHOICE_LABELS[self.choice()]))

    def _on_changed(self, _index: int) -> None:
        if self.auto_save:
            message = self.save()
            if message:
                choice = self.choice()
                stored = message == tr("Pre-process Model for this model: {choice}.").format(choice=tr(PRE_PROC_CHOICE_LABELS[choice]))
                self._set_note((lambda: tr("Pre-process Model for this model: {choice}.").format(
                    choice=tr(PRE_PROC_CHOICE_LABELS[choice]))) if stored else (lambda: message))
                self.changed.emit(message)


# ------------------------------------------------------------------ the window
class _SourceSwitch(SegmentedControl):
    """The From Hugging Face / Manual switch, a little shorter than a standard control. It sits on
    the title row, and at the largest text the window is as tall as the screen: a full height switch
    would take the Manual page's last pixels and cut its link row."""

    def control_height(self) -> int:
        return super().control_height() - theme.pixel(4)


class InstallModelDialog(QDialog):
    """Install Model."""

    installed = Signal(str, str)        # arch, the installed file's path
    error_logged = Signal(str)          # the technical detail of a failed install, for the Error Log

    def __init__(self, ctx: UIContext, arch_hint: str | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.ctx = ctx
        self.arch_hint = arch_hint
        self._info: I.Inspection | None = None
        self._worker = None
        self._inspection = 0            # the number of the file reading whose answer counts (set_source)
        self._result: I.InstallResult | None = None
        self._target_name: str | None = None
        self._had_override = True
        i18n.bind_text(self, "Install Model", "setWindowTitle")
        self.setModal(False)
        outer = QVBoxLayout(self)
        self.outer = outer
        # the title and the switch share one row, so the switch takes no height from the Manual page
        # (at the largest text the window is as tall as the screen already)
        tabs_row = QHBoxLayout()
        tabs_row.setContentsMargins(0, 0, 0, 0)
        self.title = title_label("Install Model")
        tabs_row.addWidget(self.title)
        tabs_row.addStretch(1)
        outer.addLayout(tabs_row)

        # two ways in: From Hugging Face, shown first, and Manual, the install from
        # a file on disk. A file chosen, dropped or handed over switches to Manual.
        from uvr6.ui.dialogs.install_hf_page import HuggingFacePage
        self.source_tabs = _SourceSwitch([(SOURCE_HF, tr("From Hugging Face")), (SOURCE_MANUAL, tr("Manual"))])
        self.ctx.hints.topic(self.source_tabs, "install_source")
        for key in (SOURCE_HF, SOURCE_MANUAL):
            self.ctx.hints.topic(self.source_tabs.button(key), "install_source")
        self.source_tabs.changed.connect(self._source_changed)
        i18n.bind(self, lambda: self.source_tabs.set_labels({SOURCE_HF: tr("From Hugging Face"), SOURCE_MANUAL: tr("Manual")}))
        tabs_row.addWidget(self.source_tabs, 0, Qt.AlignVCenter)
        self.pages = QStackedWidget()
        self.hf_page = HuggingFacePage(ctx)
        self.hf_page.installed.connect(lambda result: self.installed.emit(result.arch, result.path))
        self.hf_page.error_logged.connect(self.error_logged.emit)
        self.manual_page = QWidget()
        self.pages.addWidget(self.hf_page)
        self.pages.addWidget(self.manual_page)
        outer.addWidget(self.pages, 1)
        root = QVBoxLayout(self.manual_page)
        self.root = root

        # 1. the file
        self.file_row = PathRow(tr("Choose Model File..."), accept_drops=True)
        i18n.bind_text(self.file_row.button, "Choose Model File...")    # follows a language switch
        self.file_row.button_clicked.connect(self.choose_file)
        self.file_row.browse_clicked.connect(self._open_source_folder)
        self.file_row.path_dropped.connect(lambda paths: self.set_source(paths[0]) if paths else None)
        self.ctx.hints.topic(self.file_row.button, INSTALL_TOPIC)
        i18n.bind_text(self.file_row.browse, "Open the file's folder", "setToolTip")
        root.addWidget(self.file_row)

        # 2. the type, 3. copy or move
        choices = QHBoxLayout()
        choices.setContentsMargins(0, 0, 0, 0)
        self.choices_layout = choices
        # each column is its heading, the label gap, its control, and nothing below:
        # the two headings on one line, the two controls on one line
        kind_box = QVBoxLayout()
        kind_box.setContentsMargins(0, 0, 0, 0)
        self.kind_box = kind_box
        self.kind_label = section_label("Model Type")
        self.kind_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.kind = OptionCombo([])
        self.kind.setEnabled(False)
        self.kind.currentTextChanged.connect(lambda _t: self._kind_changed())
        self.ctx.hints.topic(self.kind, "install_model_type")
        kind_box.addWidget(self.kind_label)
        kind_box.addWidget(self.kind)
        kind_box.addStretch(1)
        choices.addLayout(kind_box, 1)
        mode_box = QVBoxLayout()
        mode_box.setContentsMargins(0, 0, 0, 0)
        self.mode_box = mode_box
        self.mode_label = section_label("Copy or Move")
        self.mode_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        # the radio buttons stand in a row as tall as the Model Type box, centred on it
        self.modes_row = QWidget()
        modes = QHBoxLayout(self.modes_row)
        modes.setContentsMargins(0, 0, 0, 0)
        self.copy_radio = QRadioButton()
        i18n.bind_text(self.copy_radio, "Copy")
        self.move_radio = QRadioButton()
        i18n.bind_text(self.move_radio, "Move")
        self.copy_radio.setChecked(True)
        group = QButtonGroup(self)
        group.addButton(self.copy_radio)
        group.addButton(self.move_radio)
        self.ctx.hints.topic(self.copy_radio, "install_copy_move")
        self.ctx.hints.topic(self.move_radio, "install_copy_move")
        modes.addWidget(self.copy_radio)
        modes.addWidget(self.move_radio)
        modes.addStretch(1)
        mode_box.addWidget(self.mode_label)
        mode_box.addWidget(self.modes_row)
        mode_box.addStretch(1)
        choices.addLayout(mode_box, 1)
        root.addLayout(choices)

        # the config a config driven network needs (shown only when UVR has to be told)
        self.config_label = section_label("Config")
        self.config_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.config_row = PathRow(tr("Choose Config..."), accept_drops=True)
        i18n.bind_text(self.config_row.button, "Choose Config...")
        self.config_row.button_clicked.connect(self.choose_config)
        self.config_row.browse_clicked.connect(self._open_config_folder)
        self.config_row.path_dropped.connect(lambda paths: self.set_config(paths[0]) if paths else None)
        self.ctx.hints.topic(self.config_row.button, "install_config")
        i18n.bind_text(self.config_row.browse, "Open the config's folder", "setToolTip")
        self._config_source = ""
        self._config_needed = False     # the chosen kind needs a config the user has to supply
        self._config_candidates: list[I.ConfigCandidate] = []
        root.addWidget(self.config_label)
        root.addWidget(self.config_row)
        self.config_label.setVisible(False)
        self.config_row.setVisible(False)

        # what UVR could tell, or what it needs
        self.condition = condition_label("", lines=2)
        # what it says can quote the file (a name its pickle carries, a tensor's name in a loader's
        # error): shown as the characters they are, never read as markup
        self.condition.setTextFormat(Qt.PlainText)
        root.addWidget(self.condition)

        # 4. install
        action = QHBoxLayout()
        action.setContentsMargins(0, 0, 0, 0)
        self.action_layout = action
        self.install_button = QPushButton()
        i18n.bind_text(self.install_button, "Install")
        self.install_button.setProperty("role", "primary")
        self.install_button.setEnabled(False)
        self.install_button.clicked.connect(self.install)
        self.status = hint_label("")
        self.status.setTextFormat(Qt.PlainText)       # it names the file and its config: plain text, as above
        self.status.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        action.addWidget(self.install_button)
        action.addWidget(self.status, 1)
        root.addLayout(action)

        # the result
        self.result_heading = group_heading(tr_noop("Installed Model"))
        root.addWidget(self.result_heading)
        self.info = ModelInfoBlock(ctx)
        root.addWidget(self.info)

        # 5. the alias
        self.alias_heading = group_heading("Alias")
        root.addWidget(self.alias_heading)
        self.alias_hint = hint_label("Give the model your own name: letters, digits, spaces and hyphens, up to 25 characters (20 for Apollo models). The file keeps its name.")
        root.addWidget(self.alias_hint)
        self.alias = AliasRow(ctx)
        self.alias.changed.connect(lambda message: self.status.setText(message))
        root.addWidget(self.alias)

        # 6. the Pre-process Model choice (uvr6.models.preproc_choice), live once the model is installed
        self.pre_proc_heading = group_heading(tr_noop("Pre-process Model"))
        root.addWidget(self.pre_proc_heading)
        self.pre_proc_choice = PreProcChoiceRow(ctx)
        self.pre_proc_choice.changed.connect(lambda message: self.status.setText(message))
        root.addWidget(self.pre_proc_choice)

        root.addStretch(1)
        bottom = QHBoxLayout()
        bottom.addStretch(1)
        self.close_button = QPushButton()
        i18n.bind_text(self.close_button, "Close")
        self.close_button.clicked.connect(self.close)
        bottom.addWidget(self.close_button)
        outer.addLayout(bottom)
        theme.notifier.changed.connect(self.rescale)
        self.rescale()
        from uvr6.ui.windows import fit_minimum, fit_size

        fit_minimum(self, theme.pixel(600), theme.pixel(420))
        fit_size(self, theme.pixel(720), max(theme.pixel(560), self.sizeHint().height()))
        self._show_idle()

    def rescale(self) -> None:
        from uvr6.ui.windows import surface_margins

        t = theme.current()
        side, top = surface_margins()
        # the switch is taller than the title beside it: that extra height comes out of the top
        # margin, so the switch does not push the pages below down (at the largest
        # text the Manual page has no pixel to spare)
        extra = max(0, self.source_tabs.sizeHint().height() - self.title.sizeHint().height())
        self.outer.setContentsMargins(side, max(theme.pixel(6), top - extra), side, top)
        self.outer.setSpacing(t.row_gap)
        self.root.setContentsMargins(0, 0, 0, 0)
        self.root.setSpacing(t.row_gap)
        self.choices_layout.setSpacing(t.column_gap)
        self.kind_box.setSpacing(t.label_gap)
        self.mode_box.setSpacing(t.label_gap)
        self.modes_row.setFixedHeight(self.kind.sizeHint().height())
        # the two radio buttons stand a column gap apart
        self.modes_row.layout().setSpacing(t.column_gap)
        self.action_layout.setSpacing(t.inline_gap)
        self.install_button.setMinimumWidth(theme.pixel(140))
        self.close_button.setMinimumWidth(theme.pixel(110))

    # --- the two tabs -------------------------------------------------------------------------------
    def show_source(self, key: str) -> None:
        """Show the From Hugging Face or the Manual tab. Not while either one is busy moving files."""
        if key not in (SOURCE_HF, SOURCE_MANUAL):
            return
        if self.source_tabs.current() != key:
            self.source_tabs.set_current(key)
        self.pages.setCurrentWidget(self.hf_page if key == SOURCE_HF else self.manual_page)

    def _source_changed(self, key: str) -> None:
        busy = self.is_installing() or self.hf_page.is_busy()
        if busy and self.pages.currentWidget() is not (self.hf_page if key == SOURCE_HF else self.manual_page):
            # the other tab is downloading or installing: stay on it (its Stop is there)
            self.source_tabs.set_current(SOURCE_HF if self.pages.currentWidget() is self.hf_page else SOURCE_MANUAL)
            return
        self.pages.setCurrentWidget(self.hf_page if key == SOURCE_HF else self.manual_page)

    def current_source(self) -> str:
        return SOURCE_HF if self.pages.currentWidget() is self.hf_page else SOURCE_MANUAL

    # --- the file -----------------------------------------------------------------------------------
    def choose_file(self) -> None:
        start = os.path.dirname(self._info.path) if self._info else str(Path.home())
        # I.FILE_FILTER, in the language shown
        file_filter = tr("Model files ({patterns});;All files (*)").format(patterns=" ".join(f"*{ext}" for ext in I.ALL_EXTENSIONS))
        path, _ = QFileDialog.getOpenFileName(self, tr("Select Model File"), start, file_filter)
        if path:
            self.set_source(path)

    def _open_source_folder(self) -> None:
        if self._info and os.path.isfile(self._info.path):
            open_path(os.path.dirname(self._info.path))

    def set_source(self, path: str) -> None:
        """A file was chosen: read what it is (off the GUI thread, the hash can take a moment).
        Nothing changes while an install runs: a file dropped on the row then is not taken, so the
        install keeps its file and Install stays off until it ends."""
        if self.is_installing():
            return
        self.show_source(SOURCE_MANUAL)         # a file in hand: the Manual tab
        self._result = None
        self._target_name = None
        self.file_row.set_text(path)
        self.info.clear()
        self.alias.set_model("", "")
        self.pre_proc_choice.set_model("", "")
        self.install_button.setEnabled(False)
        self.kind.setEnabled(False)
        self._set_config("", [])
        self._show_config_row(False)
        self._set_condition("")
        self.status.setText(tr("Reading the file..."))
        from uvr6.ui.workers import FunctionWorker

        metadata, hint = self.ctx.metadata, self.arch_hint
        # each reading has its number: only the answer for the file chosen last counts. A slow one
        # (a large checkpoint) that ends after another file was chosen is dropped, so Install never
        # installs, or moves, a file other than the one the row shows
        if self._worker is not None:
            self._worker.detach()       # the reading of the file chosen before: it ends on its own, unheard
        self._inspection += 1
        number = self._inspection
        self._worker = FunctionWorker(lambda: I.inspect(path, metadata, hint), self,
                                      on_done=lambda info: self._inspected(info, number),
                                      on_fail=lambda message: self._inspected(I.Inspection(path=path, error=message), number))
        self._worker.start()

    def _inspected(self, info: I.Inspection, number: int | None = None) -> None:
        if number is not None and number != self._inspection:
            return          # the reading of a file chosen before the current one
        self._worker = None
        self._info = info
        self.status.setText("")
        self.kind.blockSignals(True)
        self.kind.clear()
        # the reason the kind was told, under the box's Help Hint: only while it is this file's
        self.ctx.hints.set_detail(self.kind, (lambda reason=info.reason: tr(reason)) if info.kind and not info.error else None)
        if info.error:
            self.kind.setEnabled(False)
            self.kind.blockSignals(False)
            self._set_condition(tr("UVR cannot install this file. {0}").format(tr(info.error)))
            return
        if info.kind:
            self.kind.addItem(I.shown_kind(info.kind))
            self.kind.setCurrentIndex(0)
            self.kind.setEnabled(False)
            self.kind.blockSignals(False)
            self._set_condition("")
            self.status.setText(tr("{0}: {1}").format(info.name, tr(info.reason)))
        else:
            self.kind.addItems([I.shown_kind(kind) for kind in info.candidates])
            self.kind.setCurrentIndex(-1)
            self.kind.setEnabled(True)
            self.kind.blockSignals(False)
            self._set_condition(tr("UVR could not tell what this checkpoint is. {0}").format(tr(info.reason)))
        # the kind's signals were blocked while the list was filled, so the config row is decided
        # here: a kind UVR told with certainty (MDX23C, SCNet, HTDemucs trained in MSST) needs its
        # yaml as much as one the user picks
        if info.kind:
            self._refresh_config()
        else:
            # a checkpoint that could be more than one kind (a Roformer is BS or Mel-Band): when the
            # yaml beside it fits exactly one of them, that kind is chosen for the user, who can
            # still change it
            fitting = [kind for kind in info.candidates
                       if any(cand.sure for cand in I.config_candidates(info.path, kind))]
            if len(fitting) == 1:
                self.kind.setCurrentText(I.shown_kind(fitting[0]))        # the row and the config follow (_kind_changed)
        self._refresh_ready()

    @property
    def chosen_kind(self) -> str:
        """The kind the Model Type box stands on ("" for none), under the name the settings files use."""
        return I.kind_of_shown(self.kind.currentText())

    def _kind_changed(self) -> None:
        """The chosen kind decides whether a config is needed and which yaml beside the model fits."""
        self._refresh_config()
        self._refresh_ready()

    def _refresh_config(self) -> None:
        info = self._info
        kind = self.chosen_kind
        if info is None or info.error or not kind or not I.kind_needs_config(kind):
            self._show_config_row(False)
            return
        if info.known and I.resolved_config(kind, info.params, self.ctx.metadata) and not self._saved_config_unfit(kind, info.params):
            self._show_config_row(False)        # the tables know the model and UVR has its config
            return
        params = self.ctx.metadata.lookup(I.KIND_ARCH[kind], info.hash) if info.hash else None
        unfit = self._saved_config_unfit(kind, params)
        if params and I.resolved_config(kind, params, self.ctx.metadata) and not unfit:
            self._show_config_row(False)
            return
        candidates = I.config_candidates(info.path, kind)
        sure = next((cand for cand in candidates if cand.sure), None)
        self._set_config(sure.path if sure else "", candidates)
        self._show_config_row(True)
        wanted = params.get("config_yaml") if params and not unfit else ""
        if unfit:
            # settings saved earlier name a yaml of another kind (17 December 2026): said, and the
            # yaml beside the model is offered in its place
            self._set_condition(unfit if not sure else "")
            if sure:
                self.status.setText(tr("Config found beside the model: {0} ({1}).").format(os.path.basename(sure.path), tr(sure.reason)))
        elif sure:
            self._set_condition("")
            self.status.setText(tr("Config found beside the model: {0} ({1}).").format(os.path.basename(sure.path), tr(sure.reason)))
        elif candidates:
            self._set_condition(tr("Several yaml files beside the model could be its config. Choose the right one."))
        elif wanted:
            self._set_condition(tr('The model needs its config "{0}", which UVR does not have. Choose the yaml file.').format(wanted))
        else:
            self._set_condition(tr("This kind of model comes with a yaml config. Choose it so UVR can build the network."))

    def _saved_config_unfit(self, kind: str, params: dict | None) -> str:
        """Why the config the model's saved settings name cannot be this kind's ("" when it can, or
        when nothing is saved). A Model Settings window once left at its first yaml paired a Mel-Band
        checkpoint with a BS-Roformer yaml, and the row stayed hidden over it."""
        if not params or not params.get("config_yaml"):
            return ""
        path = I.resolved_config(kind, params, self.ctx.metadata)
        return I.config_mismatch(kind, path) if path else ""

    def _show_config_row(self, shown: bool) -> None:
        self._config_needed = bool(shown)
        if shown == self.config_row.isVisibleTo(self):
            return
        self.config_label.setVisible(shown)
        self.config_row.setVisible(shown)
        # the row needs its height: the window grows for it (and keeps the size when it goes)
        self.layout().activate()
        wanted = self.layout().sizeHint().height()
        if shown and self.height() < wanted:
            from uvr6.ui.windows import room_for

            self.resize(self.width(), min(wanted, room_for(self).height()))     # never past the screen

    def _set_config(self, path: str, candidates: list[I.ConfigCandidate]) -> None:
        self._config_source = path
        self._config_candidates = candidates
        self.config_row.set_text(path)
        self.config_row.setToolTip("\n".join(os.path.basename(cand.path) for cand in candidates) if len(candidates) > 1 else "")

    def config_needed(self) -> bool:
        # the dialog's own word, not the row's visibility: a window that is hidden or not yet laid
        # out when the inspection ends must not read as "no config needed" and enable Install
        return self._config_needed

    def choose_config(self) -> None:
        start = os.path.dirname(self._config_source or (self._info.path if self._info else "")) or str(Path.home())
        path, _ = QFileDialog.getOpenFileName(self, tr("Select Config File"), start, tr("Config files (*.yaml *.yml);;All files (*)"))
        if path:
            self.set_config(path)

    def set_config(self, path: str) -> None:
        """A config chosen by hand: checked against the kind before it counts."""
        kind = self.chosen_kind
        problem = I.check_config(kind, path) if kind else ""
        if problem:
            self._set_condition(tr(problem) if problem.startswith("The config") else problem)
            self._set_config("", self._config_candidates)
        else:
            self._set_config(path, self._config_candidates)
            self._set_condition("")
            self.status.setText(tr("Config: {0}").format(os.path.basename(path)))
        self._refresh_ready()

    def _open_config_folder(self) -> None:
        folder = os.path.dirname(self._config_source) if self._config_source else (os.path.dirname(self._info.path) if self._info else "")
        if folder and os.path.isdir(folder):
            open_path(folder)

    def _refresh_ready(self) -> None:
        ready = bool(self._info and not self._info.error and self.chosen_kind and self._worker is None
                     and self._result is None and not self.is_installing())
        if ready and self.config_needed() and not self._config_source:
            ready = False
        self.install_button.setEnabled(ready)

    def _set_condition(self, text: str) -> None:
        self.condition.setText(text)
        self._fit_condition()

    def _fit_condition(self) -> None:
        """The condition line shows its whole message, never a cut one: two lines at least, more
        when the text needs them, and the window grows for them like for the config row, never
        past the screen."""
        label = getattr(self, "condition", None)
        if label is None:
            return
        width = label.width() if label.isVisibleTo(self) and label.width() > 50 else self.manual_page.width()
        needed = max(2, label.lines_needed(width))
        if needed == label.line_count():
            return
        label.set_line_count(needed)
        if not self.isVisible():
            return
        self.layout().activate()
        wanted = self.layout().sizeHint().height()
        if self.height() < wanted:
            from uvr6.ui.windows import room_for

            self.resize(self.width(), min(wanted, room_for(self).height()))

    def _show_idle(self) -> None:
        self.info.clear()
        self.alias.set_model("", "")
        self.pre_proc_choice.set_model("", "")

    # --- the install ----------------------------------------------------------------------------------
    def install(self) -> None:
        info = self._info
        if info is None or info.error or not self.chosen_kind or self.is_installing():
            return
        kind = self.chosen_kind
        arch = I.KIND_ARCH[kind]
        name = I.install_name(arch, self._target_name or os.path.basename(info.path), info.probe)
        # what is already there, by hash and by name
        existing = I.check_existing(self.ctx.registry, arch, info.path, info.hash, name)
        if existing.status == "installed":
            self._set_condition(existing.message)       # translated by the installer
            self.status.setText(tr("Nothing was copied."))
            if existing.model is not None:
                self._show_installed(existing.model.arch, existing.model.path, I.shown_kind(kind), info.hash)
            return
        if existing.status == "collision":
            folder = I.target_folder(self.ctx.paths, arch, kind, info.probe)
            numbered = I.numbered_name(folder, name)
            if not self._ask_collision(existing.message, numbered):
                self.status.setText(tr("Nothing was copied."))
                return
            self._target_name = name = numbered
        # the model's settings: a config driven kind gets them from its config (imported with the
        # model), the others through the Model Settings window, before anything is copied
        params = None
        config_source = self._config_source if self.config_needed() else None
        spec = I.spec_of(arch)
        if spec.needs_settings:
            params = self.ctx.metadata.lookup(arch, info.hash)
            self._had_override = self.ctx.metadata.has_override(arch, info.hash or "")
            if params is None and not I.kind_needs_config(kind):
                # a model whose file says everything (a MuScriptor model) is installed without asking
                params = spec.probe_params(kind, info.probe) or self._ask_settings(arch, kind, info)
                if not params:
                    self.status.setText(tr("The model's settings were not set, so it was not installed."))
                    return
        self._run_install(info, arch, kind, name, params, config_source)

    def _ask_collision(self, message: str, numbered: str) -> bool:
        """A different model under an installed name: install it as ``numbered`` or not at all."""
        from PySide6.QtWidgets import QMessageBox

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle(tr("Install Model"))
        box.setText(message)
        install_as = box.addButton(tr('Install as "{0}"').format(numbered), QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Cancel)
        box.exec()
        return box.clickedButton() is install_as

    def _ask_settings(self, arch: str, kind: str, info: I.Inspection) -> dict | None:
        from uvr6.ui.dialogs.model_config import ModelConfigDialog

        dialog = ModelConfigDialog(self.ctx, arch, info.hash or "", info.path, {}, self)
        if dialog.exec() and dialog.result_params:
            return dialog.result_params
        return None

    def _run_install(self, info: I.Inspection, arch: str, kind: str, name: str, params: dict | None,
                     config_source: str | None = None) -> None:
        from uvr6.ui.workers import FunctionWorker

        self.install_button.setEnabled(False)
        self.kind.setEnabled(False)
        self.file_row.button.setEnabled(False)
        self.config_row.button.setEnabled(False)
        self._set_condition("")
        self.status.setText(tr("Installing and checking the model, please wait..."))
        move = self.move_radio.isChecked()
        registry, metadata, paths = self.ctx.registry, self.ctx.metadata, self.ctx.paths
        probe = dict(info.probe)

        def work():
            return I.install(info.path, arch, kind, registry, metadata, paths, move=move, target_name=name,
                             params=params, config_source=config_source, probe=probe, load=True)

        self._installing = True
        self._worker = FunctionWorker(work, self, on_done=self._installed,
                                      on_fail=lambda message: self._installed(I.InstallResult(False, reason=message)))
        self._worker.start()

    def is_installing(self) -> bool:
        """Whether files are being copied or moved right now (the main window does not close then)."""
        return bool(getattr(self, "_installing", False))

    def _installed(self, result: I.InstallResult) -> None:
        self._installing = False
        self._worker = None
        self.file_row.button.setEnabled(True)
        self.config_row.button.setEnabled(True)
        self._result = result if result.ok else None
        if not result.ok:
            # the settings written for the attempt go with it (the dialog wrote them before the copy)
            if not self._had_override and self._info and self._info.hash and result.arch and I.spec_of(result.arch).needs_settings:
                override = self.ctx.metadata.override_path(result.arch, self._info.hash)
                if override.is_file():
                    try:
                        override.unlink()
                    except OSError:
                        pass
            # a loader's failure stays English in the result (it goes to the Error Log below): its fixed
            # sentences are translated here, the rest of the reasons come translated from the installer
            self._set_condition(tr("Not installed. {0}").format(tr(result.reason)))
            self.status.setText(tr("Nothing was changed. The details are in the Error Log.") if result.detail else "")
            if result.detail:
                self.error_logged.emit(f"Install Model: {os.path.basename(self._info.path) if self._info else ''}\n"
                                       f"{result.reason}\n\n{result.detail}")
            self.kind.setEnabled(bool(self._info and self._info.ambiguous))
            self.install_button.setEnabled(True)
            return
        said = tr("Model successfully installed.") + (" " + tr("The original was moved.") if result.moved else "")
        if self.move_radio.isChecked() and not result.moved:
            # Move was chosen and the original could not be removed (read only, or in use): say so
            # instead of a plain success
            said += " " + tr("The original could not be removed, so it is still in its folder.")
        if result.notes:
            said += " " + result.notes[0]
        self.status.setText(said)
        if len(result.notes) > 1:
            self._set_condition(" ".join(result.notes[1:]))
        self.ctx.signals.models_changed.emit()
        self._show_installed(result.arch, Path(result.path), result.family or I.shown_kind(result.kind), result.hash)
        if self.alias.field.isEnabled():
            self.alias.field.setFocus()
        self.installed.emit(result.arch, result.path)

    def _show_installed(self, arch: str, path: Path, kind: str, digest: str | None) -> None:
        model = next((m for m in self.ctx.registry.models(arch) if m.path == path), None)
        settings_file = str(self.ctx.metadata.override_path(arch, digest)) if digest and I.spec_of(arch).needs_settings else ""
        self.info.show_model(path.name, kind, digest, settings_file, config_file_of(self.ctx, arch, digest))
        self.alias.set_model(arch, model.model_name if model else "")
        self.pre_proc_choice.set_model(arch, model.model_name if model else "")

    def _drop_reading(self) -> None:
        """Closing while the window only reads a file (no install): the reading ends on its own,
        unheard, as when another file is chosen. A big checkpoint's reading can take minutes and
        must not block the close button or Escape."""
        if self._worker is not None and not self.is_installing():
            self._worker.detach()
            self._worker = None
            self._inspection += 1

    def closeEvent(self, event) -> None:  # noqa: N802
        self._drop_reading()
        self.hf_page.drop_work()
        if self._worker is not None or self.hf_page.is_installing():
            event.ignore()
            self._say_wait()
            return
        super().closeEvent(event)

    def reject(self) -> None:
        """Escape: the same guard as the close button. ``reject`` does not go through closeEvent,
        and hiding the window mid install would delete the worker's thread while it runs."""
        self._drop_reading()
        self.hf_page.drop_work()
        if self._worker is not None or self.hf_page.is_installing():
            self._say_wait()
            return
        super().reject()

    def _say_wait(self) -> None:
        """Closing during an install: say so on the tab that is installing. A download or a check
        on the From Hugging Face tab never holds the window: it stops (keeping what was fetched)."""
        message = tr("Please wait for the install to finish.")
        (self.hf_page.status if self.hf_page.is_installing() else self.status).setText(message)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        # a narrower window wraps the condition onto more lines
        self._fit_condition()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._fit_condition()
        # Enter in the alias field sets the alias and nothing else: no button is the dialog's
        # default (Qt would make Choose Model File the default, which opens a file picker)
        from uvr6.ui.dialogs.settings_dialog import no_auto_defaults

        no_auto_defaults(self)


__all__ = ["InstallModelDialog", "ModelInfoBlock", "AliasRow", "alias_manager"]
