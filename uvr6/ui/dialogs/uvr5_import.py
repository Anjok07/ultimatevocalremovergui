"""Bring Over from UVR5: the window over ``uvr6.settings.uvr5_import``.

Asked once, the first time UVR6 opens on a computer that has UVR5, and open at any time from the
Settings Guide (General, Application). It says which UVR5 folder it found (Change... picks
another), what that folder holds that UVR6 does not have yet, and brings the chosen parts over on
a worker thread with a progress bar and Stop. UVR5 is never changed.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QSize, QThread, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFileDialog, QFrame, QHBoxLayout, QLabel, QLayout, QProgressBar, QPushButton, QScrollArea,
    QSizePolicy, QVBoxLayout, QWidget,
)

from uvr6.settings import uvr5_import as U
from uvr6.ui import theme
from uvr6.ui.i18n import tr
from uvr6.ui.widgets.common import hint_label, section_label, title_label

log = logging.getLogger(__name__)

TOPIC = "uvr5_import"
_running: set = set()          # a running thread keeps a Python reference (see workers.FunctionWorker). The
                               # threads have no parent: closing the window never destroys one that runs


# wide enough that the usual UVR5 folder (C:\Users\<name>\AppData\Local\Programs\Ultimate Vocal Remover) shows on one
# line beside Change...
DIALOG_WIDTH = 580


class _FolderView(QScrollArea):
    """The UVR5 folder on one line. A folder longer than the room gets a thin horizontal scroll bar
    under it instead of a second line, so it is never cut or wrapped. A
    message (no folder found) wraps like any other text."""

    def __init__(self, label: QLabel):
        super().__init__()
        self.setWidget(label)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.viewport().setAutoFillBackground(False)
        label.setAutoFillBackground(False)

    def needed_height(self, width: int) -> int:
        label = self.widget()
        if label.wordWrap():
            return label.heightForWidth(max(1, width))
        height = label.sizeHint().height()
        if label.sizeHint().width() > width:
            height += self.horizontalScrollBar().sizeHint().height()
        return height

    def refit(self) -> None:
        height = self.needed_height(self.width())
        if height != self.height() or self.minimumHeight() != height:
            self.setFixedHeight(height)

    def scrolls(self) -> bool:
        return self.horizontalScrollBar().maximum() > 0

    def sizeHint(self) -> QSize:
        return QSize(theme.pixel(240), self.needed_height(self.width()))

    def minimumSizeHint(self) -> QSize:
        return QSize(theme.pixel(120), self.needed_height(self.width()))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.refit()

class _Job(QThread):
    """Runs ``fn(report)`` off the GUI thread. ``report(done, total, name)`` reaches the GUI thread as
    ``progress``, the result as ``finished_with`` (or the error text as ``failed_with``)."""

    progress = Signal(object, object, str)
    finished_with = Signal(object)
    failed_with = Signal(str)

    def __init__(self, fn, parent: QObject | None = None):
        super().__init__(parent)
        self.fn = fn
        self.finished.connect(self._let_go)

    @Slot()
    def _let_go(self) -> None:
        _running.discard(self)

    def start(self, *args, **kwargs) -> None:
        _running.add(self)
        super().start(*args, **kwargs)

    def run(self) -> None:
        try:
            result = self.fn(lambda done, total, name: self.progress.emit(done, total, name))
        except Exception as e:  # noqa: BLE001 (any failure is said in the window, never a crash)
            log.exception("Bring Over from UVR5 failed")
            self.failed_with.emit(str(e) or type(e).__name__)
            return
        self.finished_with.emit(result)


def _settings_busy_text() -> str:
    """What the window says when the settings must wait for a process: at Bring Over, and again once
    the files are over."""
    return tr("Settings cannot change while UVR is processing. Please wait until it finishes, "
              "or untick Settings.")


class Uvr5ImportDialog(QDialog):
    """Found folder, three choices, Bring Over. ``apply_settings(values)`` and ``models_changed()``
    are the main window's (called on the GUI thread), ``is_busy()`` says a process is running."""

    def __init__(self, ctx, parent: QWidget | None = None, folders: list[Path] | None = None,
                 apply_settings=None, models_changed=None, is_busy=None):
        super().__init__(parent)
        self.ctx = ctx
        self.apply_settings = apply_settings or (lambda values: 0)
        self.models_changed = models_changed or (lambda: None)
        self.is_busy = is_busy or (lambda: False)
        self.folder: Path | None = None
        self.found: U.Survey | None = None
        self.job: _Job | None = None
        self.stop_flag = threading.Event()
        self.state = "idle"                  # idle, looking, ready, running, done
        self.outcome: U.Outcome | None = None
        self._wanted = (False, False)
        self._say_when_ready = ""            # what the status keeps saying over a second look at the folder

        self.setWindowTitle(tr("Bring Over from UVR5"))
        self.setModal(True)
        t = theme.current()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(t.margin, t.margin, t.margin, t.margin)
        layout.setSpacing(t.row_gap)
        layout.addWidget(title_label("Bring Over from UVR5"))
        self.intro = hint_label("UVR6 can bring your models, your settings and your saved settings and ensembles over "
                                "from UVR5, so everything is here just like before. UVR5 stays exactly as it is and "
                                "keeps working.")
        layout.addWidget(self.intro)

        layout.addWidget(section_label("UVR5 Folder"))
        folder_row = QHBoxLayout()
        folder_row.setSpacing(t.inline_gap)
        self.folder_label = QLabel("")
        self.folder_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.folder_view = _FolderView(self.folder_label)
        self.change_button = QPushButton(tr("Change..."))
        self.change_button.setAutoDefault(False)
        self.change_button.clicked.connect(self.choose_folder)
        folder_row.addWidget(self.folder_view, 1)
        folder_row.addWidget(self.change_button, 0, Qt.AlignTop)
        layout.addLayout(folder_row)
        layout.addSpacing(t.inline_gap // 2)  # a folder that still wraps keeps clear of the boxes below

        self.models_box = QCheckBox()
        self.settings_box = QCheckBox()
        self.presets_box = QCheckBox()
        for box in (self.models_box, self.settings_box, self.presets_box):
            box.toggled.connect(self._refresh_buttons)
            layout.addWidget(box)
        self.note = hint_label("")
        layout.addWidget(self.note)

        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setVisible(False)
        layout.addWidget(self.bar)
        self.status = hint_label("", translate=False)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.status)

        buttons = QHBoxLayout()
        buttons.setSpacing(t.panel_gap - 2)
        buttons.addStretch(1)
        self.later_button = QPushButton(tr("Not Now"))
        self.later_button.setAutoDefault(False)
        self.later_button.clicked.connect(self.reject)
        self.go_button = QPushButton(tr("Bring Over"))
        self.go_button.setProperty("role", "primary")
        self.go_button.setDefault(True)
        self.go_button.clicked.connect(self.start)
        buttons.addWidget(self.later_button)
        buttons.addWidget(self.go_button)
        layout.addLayout(buttons)
        # the window's least size is set here (_fit_height), not by the layout: Qt's own least height
        # leaves out the extra lines of the wrapped texts, so a text that wraps would be cut and
        # the texts around it squeezed
        layout.setSizeConstraint(QLayout.SetNoConstraint)
        self._fit_height()

        hints = getattr(ctx, "hints", None)
        if hints is not None:
            for widget in (self.change_button, self.models_box, self.settings_box, self.presets_box, self.go_button):
                try:
                    hints.topic(widget, TOPIC)
                except KeyError:
                    pass

        folders = list(folders or [])
        self.use_folder(folders[0] if folders else None)

    # ------------------------------------------------------------------ the size
    def _fit_height(self) -> None:
        """At least as tall as every text needs at the window's width, wrapped lines included, and never
        taller than the screen has room for (the window grows when a text gets longer)."""
        from uvr6.ui.windows import fit_minimum

        layout = self.layout()
        if layout is None:
            return
        least = layout.totalMinimumSize()
        least_width = max(least.width(), theme.pixel(DIALOG_WIDTH))
        width = max(self.width(), least_width)
        fit_minimum(self, least_width, max(least.height(), layout.totalHeightForWidth(width)))

    def event(self, event) -> bool:
        handled = super().event(event)
        if event.type() == QEvent.LayoutRequest:
            self._fit_height()            # a text changed: the lines it needs now
        return handled

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt name)
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self._fit_height()            # narrower, more lines

    # ------------------------------------------------------------------ the folder
    def choose_folder(self) -> None:
        start = str(self.folder) if self.folder else str(Path.home())
        chosen = QFileDialog.getExistingDirectory(self, tr("Choose the UVR5 Folder"), start)
        if not chosen:
            return
        folder = U.resolve_folder(Path(chosen))
        if folder is None:
            self.status.setText(tr("That folder is not a UVR5 folder. Please choose the folder UVR5 is installed in "
                                   "(the one with UVR.exe and the models folder)."))
            return
        if U._same(folder, self.ctx.paths.base_dir):
            self.status.setText(tr("That is UVR6's own folder. Please choose the folder UVR5 is installed in."))
            return
        self.use_folder(folder)

    def use_folder(self, folder: Path | None, say: str = "") -> None:
        """Look at ``folder``. ``say`` stays in the status while it is looked at and after (what was
        brought over, when the settings had to wait for a process and the folder is looked at again)."""
        self.folder = folder
        self.found = None
        self.outcome = None
        self._say_when_ready = say
        if folder is None:
            self.folder_label.setWordWrap(True)
            self.folder_label.setText(tr("UVR6 did not find UVR5 on this computer. Click Change... to choose its folder."))
            self.folder_view.refit()
            self.state = "idle"
            self._show_choices()
            return
        self.folder_label.setWordWrap(False)
        self.folder_label.setText(str(folder))
        self.folder_view.horizontalScrollBar().setValue(0)
        self.folder_view.refit()
        self.state = "looking"
        self.status.setText(say or tr("Looking at what UVR5 has..."))
        self._show_choices()
        paths = self.ctx.paths
        job = _Job(lambda report: U.survey(folder, paths))
        job.folder = folder
        # bound methods of the dialog only: a lambda would run on the worker thread (workers.FunctionWorker)
        job.finished_with.connect(self._surveyed)
        job.failed_with.connect(self._survey_failed)
        self.job = job
        job.start()

    @Slot(object)
    def _surveyed(self, found: U.Survey) -> None:
        self.job = None
        if found.folder != self.folder:
            return                                   # another folder was chosen meanwhile
        self.found = found
        self.state = "ready"
        say, self._say_when_ready = self._say_when_ready, ""
        self.status.setText(say or ("" if found.has_anything else tr("Everything UVR5 has is already in UVR6. There is nothing to bring over.")))
        self._show_choices()

    @Slot(str)
    def _survey_failed(self, text: str) -> None:
        self.job = None
        self.state = "idle"
        self._say_when_ready = ""
        self.status.setText(tr("UVR6 could not read that folder: {0}").format(text))
        self._show_choices()

    def _show_choices(self) -> None:
        found = self.found
        models = bool(found and found.models)
        settings = bool(found and found.settings)
        presets = bool(found and found.presets)
        if found is None:
            self.models_box.setText(tr("Models"))
            self.settings_box.setText(tr("Settings"))
            self.presets_box.setText(tr("Saved Settings and Ensembles"))
        else:
            if models:
                count = found.model_count or len(found.models)
                self.models_box.setText(tr("Models ({0} new, {1})").format(count, U.human_size(found.model_bytes)))
            else:
                self.models_box.setText(tr("Models (nothing new)"))
            if settings:
                self.settings_box.setText(tr("Settings (your chosen models, options and output folder)"))
            elif found.settings_problem:
                self.settings_box.setText(tr("Settings (UVR5's settings file could not be read)"))
            else:
                self.settings_box.setText(tr("Settings (none found)"))
            self.presets_box.setText(tr("Saved Settings and Ensembles ({0} new)").format(len(found.presets)) if presets
                                     else tr("Saved Settings and Ensembles (nothing new)"))
        for box, available in ((self.models_box, models), (self.settings_box, settings), (self.presets_box, presets)):
            box.blockSignals(True)
            box.setEnabled(available and self.state == "ready")
            box.setChecked(available)
            box.blockSignals(False)
        self.note.setText(tr("Models on the same drive are shared with UVR5, so they take no extra space and stay in "
                             "UVR6 even if UVR5 is uninstalled. Your theme, font, text size and language stay as they "
                             "are in UVR6.") if models or settings else "")
        self.note.setVisible(bool(self.note.text()))
        self._refresh_buttons()

    # ------------------------------------------------------------------ bringing it over
    def _refresh_buttons(self) -> None:
        running = self.state == "running"
        chosen = any(b.isChecked() and b.isEnabled() for b in (self.models_box, self.settings_box, self.presets_box))
        self.change_button.setEnabled(not running)
        if self.state == "done":
            self.go_button.setText(tr("Close"))
            self.go_button.setEnabled(True)
            self.later_button.setVisible(False)
        elif running:
            self.go_button.setText(tr("Stop"))
            self.go_button.setEnabled(not self.stop_flag.is_set())
            self.later_button.setVisible(False)
        else:
            self.go_button.setText(tr("Bring Over"))
            self.go_button.setEnabled(self.state == "ready" and chosen)
            self.later_button.setVisible(True)

    def start(self) -> None:
        if self.state == "done":
            self.accept()
            return
        if self.state == "running":
            self.stop_flag.set()
            self.status.setText(tr("Stopping..."))
            self._refresh_buttons()
            return
        found = self.found
        if found is None or self.state != "ready":
            return
        want_settings = self.settings_box.isChecked() and self.settings_box.isEnabled()
        if want_settings and self.is_busy():
            self.status.setText(_settings_busy_text())
            return
        want_models = self.models_box.isChecked() and self.models_box.isEnabled()
        want_presets = self.presets_box.isChecked() and self.presets_box.isEnabled()
        self.state = "running"
        self.stop_flag.clear()
        for box in (self.models_box, self.settings_box, self.presets_box):
            box.setEnabled(False)
        self.bar.setValue(0)
        self.bar.setVisible(want_models or want_presets)
        self.status.setText(tr("Bringing your things over..."))
        self._refresh_buttons()
        stop = self.stop_flag.is_set
        job = _Job(lambda report: U.bring_over(found, want_models, want_presets, stop, report))
        job.progress.connect(self._progress)
        self._wanted = (want_settings, want_models or want_presets)
        job.finished_with.connect(self._finished)
        job.failed_with.connect(self._failed)
        self.job = job
        job.start()

    @Slot(object, object, str)
    def _progress(self, done, total, name: str) -> None:
        total = max(int(total), 1)
        self.bar.setValue(int(1000 * min(int(done), total) / total))
        if name and not self.stop_flag.is_set():
            self.status.setText(tr("Bringing over {0}").format(name))

    @Slot(object)
    def _finished(self, outcome: U.Outcome) -> None:
        want_settings, files = self._wanted
        self.job = None
        self.outcome = outcome
        settings_due = bool(want_settings and not outcome.stopped and self.found and self.found.settings)
        # asked again here: Bring Over asked before the files came over, and they can take
        # minutes. A process may have begun meanwhile (this window blocks only the one it opened over), and
        # a process reads the settings as it goes. The settings wait, as they do at Bring Over
        held = settings_due and bool(self.is_busy())
        if settings_due and not held:
            try:
                outcome.settings_changed = int(self.apply_settings(dict(self.found.settings)) or 0)
            except Exception as e:  # noqa: BLE001
                log.exception("UVR5 settings could not be applied")
                outcome.failed.append(tr("Settings: {0}").format(e))
        if files and (outcome.models_done or outcome.presets_done):
            try:
                self.models_changed()
            except Exception:  # noqa: BLE001
                log.exception("the model list could not be refreshed after Bring Over from UVR5")
        log.info("Bring Over from UVR5 from %s: %d model file(s) (%d shared), %d saved file(s), settings %s, %d failed%s",
                 self.folder, outcome.models_done, outcome.models_linked, outcome.presets_done,
                 "waiting for the process to finish" if held
                 else "brought over" if want_settings and not outcome.stopped else "not chosen", len(outcome.failed),
                 ", stopped" if outcome.stopped else "")
        said = self.summary(outcome, want_settings, settings_held=held)
        if held and self.isVisible():
            # back to the choices, with what is left to bring (the settings) ticked: Bring Over takes them
            # once the process is over, and says the same again while it still runs
            self.bar.setVisible(False)
            self.use_folder(self.folder, say=said)
            return
        self.state = "done"
        self.bar.setValue(1000)
        self.status.setText(said)
        self._refresh_buttons()

    @Slot(str)
    def _failed(self, text: str) -> None:
        self.job = None
        self.state = "done"
        self.status.setText(tr("Something went wrong while bringing things over: {0}\nUVR5 was not changed.").format(text))
        self._refresh_buttons()

    @staticmethod
    def summary(outcome: U.Outcome, want_settings: bool, settings_held: bool = False) -> str:
        """``settings_held``: the settings were chosen and wait for a process to finish. The lines say
        so and never that everything is done."""
        lines = []
        if outcome.stopped:
            lines.append(tr("Stopped. What was brought over before Stop stays, nothing is left half done."))
        if outcome.models_done:
            lines.append(tr("{0} model file(s) brought over.").format(outcome.models_done))
        if outcome.presets_done:
            lines.append(tr("{0} saved setting(s) and ensemble(s) brought over.").format(outcome.presets_done))
        if want_settings and not outcome.stopped and not settings_held:
            lines.append(tr("Your UVR5 settings are in place."))
        if outcome.failed:
            lines.append(tr("{0} file(s) could not be brought over: {1}").format(len(outcome.failed), "; ".join(outcome.failed[:3])))
        if settings_held:
            lines.append(_settings_busy_text())
            return "\n".join(lines)
        if not lines:
            lines.append(tr("Nothing needed to be brought over."))
        if not outcome.stopped and not outcome.failed:
            lines.append(tr("All done. UVR5 was not changed."))
        return "\n".join(lines)

    # ------------------------------------------------------------------ closing
    def reject(self) -> None:          # Not Now, Escape, the close button
        if self.state == "running":
            self.stop_flag.set()
            self.status.setText(tr("Stopping..."))
            self._refresh_buttons()
            return                     # closes once the worker has let go (see _finished)
        super().reject()

    def done(self, result: int) -> None:  # noqa: A003 (Qt name)
        job = self.job
        if job is not None and job.isRunning():
            self.stop_flag.set()
            job.wait(5000)
        super().done(result)


__all__ = ["Uvr5ImportDialog", "TOPIC"]
