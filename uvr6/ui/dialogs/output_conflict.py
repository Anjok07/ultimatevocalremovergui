"""The questions UVR asks before it touches a file that is already there, or writes a clipped one.

``OutputConflictDialog`` appears only when a final output would land on
an existing file: the name, where it is, and four answers. Replace (the
new file takes the old one's place, written beside it first and moved
over it only when complete), Keep Both (the new file gets UVR's suffix,
Song_(Vocals)_2.wav, shown in the dialog), Skip (this one is not
written) and Cancel (the run stops). Keep Both is the default button,
so Enter never destroys anything. In a batch, "Apply to the remaining
conflicts in this run" turns the answer into Replace All, Keep Both for
All or Skip All, and the dialog is not seen again that run. For a single
file (the Export Mix) there is no Skip and no check box.

``ConflictPrompt`` is the bridge for a run on a worker thread: the
worker asks, the dialog opens on the GUI thread, the worker waits for
the answer (and gives up with Cancel if the run is stopped meanwhile).

``OverloadDialog`` is the Export Mix question when the mix passes full
scale with the limiter off: by how much, what the file would hold, and
Enable Limiter and Export, Export Anyway, or Cancel.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtWidgets import QCheckBox, QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from uvr6.audio.output import Decision, OutputConflict
from uvr6 import constants as c
from uvr6.ui import theme
from uvr6.ui.i18n import tr
from uvr6.ui.widgets.common import hint_label, title_label

log = logging.getLogger(__name__)

ASK_POLL_SECONDS = 0.1


class OutputConflictDialog(QDialog):
    """One existing file, four answers (three for a single file), Keep Both by default."""

    def __init__(self, conflict: OutputConflict, parent: QWidget | None = None):
        super().__init__(parent)
        self.conflict = conflict
        self.decision = Decision.CANCEL
        self.setWindowTitle(tr("File Already Exists"))
        self.setModal(True)
        layout = QVBoxLayout(self)
        t = theme.current()
        layout.setContentsMargins(t.margin, t.margin, t.margin, t.margin)
        layout.setSpacing(t.row_gap)
        layout.addWidget(title_label(tr("File Already Exists"), translate=False))
        self.name_label = QLabel(f"{conflict.name}")
        self.name_label.setProperty("role", "emphasis")
        self.name_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.name_label)
        self.where_label = hint_label(tr("A file with this name is already in {0}.").format(conflict.folder or "."), translate=False)
        self.where_label.setWordWrap(True)
        layout.addWidget(self.where_label)
        self.keep_label = hint_label(tr("Keep Both saves the new file as {0} and leaves the old one untouched. Replace "
                                        "overwrites the old file, but only once the new one is completely written.").format(conflict.keep_both_name), translate=False)
        self.keep_label.setWordWrap(True)
        layout.addWidget(self.keep_label)
        self.apply_box = QCheckBox(tr("Use this answer for the other existing files in this run"))
        self.apply_box.setVisible(not conflict.single)
        layout.addWidget(self.apply_box)

        buttons = QHBoxLayout()
        buttons.setSpacing(t.panel_gap - 2)
        buttons.addStretch(1)
        self.replace_button = QPushButton(tr("Replace"))
        self.replace_button.setProperty("role", "danger")
        self.keep_button = QPushButton(tr("Keep Both"))
        self.keep_button.setProperty("role", "primary")
        self.skip_button = QPushButton(tr("Skip"))
        self.cancel_button = QPushButton(tr("Cancel"))
        for button, decision in ((self.replace_button, Decision.REPLACE), (self.keep_button, Decision.KEEP_BOTH),
                                 (self.skip_button, Decision.SKIP), (self.cancel_button, Decision.CANCEL)):
            button.clicked.connect(lambda _checked=False, d=decision: self._answer(d))
            buttons.addWidget(button)
        self.skip_button.setVisible(not conflict.single)
        self.keep_button.setDefault(True)
        self.keep_button.setAutoDefault(True)
        self.replace_button.setAutoDefault(False)
        self.cancel_button.setAutoDefault(False)
        layout.addLayout(buttons)
        self.setMinimumWidth(theme.pixel(440))

    def _answer(self, decision: Decision) -> None:
        self.decision = decision
        self.conflict.apply_to_rest = bool(self.apply_box.isChecked()) and not self.conflict.single
        self.accept()

    def reject(self) -> None:          # Escape, the window's close button
        self.decision = Decision.CANCEL
        self.conflict.apply_to_rest = False
        super().reject()


def ask_conflict(conflict: OutputConflict, parent: QWidget | None = None) -> Decision:
    """Show the dialog now (on the GUI thread) and return the answer."""
    dialog = OutputConflictDialog(conflict, parent)
    dialog.exec()
    return dialog.decision


@dataclass
class _Request:
    conflict: OutputConflict
    done: threading.Event
    decision: Decision = Decision.CANCEL


class ConflictPrompt(QObject):
    """Asks on the GUI thread on behalf of a worker thread (see the module docstring)."""

    asked = Signal(object)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._parent_widget = parent
        self.asked.connect(self._show)
        self.asked_count = 0
        # called with (conflict, decision) on the GUI thread once the user has answered and before
        # the run goes on: what the window must do first (Finished Results lets go of a file that
        # is about to be replaced)
        self.on_decision = None
        self.is_asking = False      # the question is on the screen, the run waits

    @Slot(object)
    def _show(self, request: _Request) -> None:
        self.is_asking = True
        try:
            request.decision = ask_conflict(request.conflict, self._parent_widget)
            if self.on_decision is not None:
                try:
                    self.on_decision(request.conflict, request.decision)
                except Exception:  # noqa: BLE001 (the answer stands whatever the window could do about it)
                    log.exception("the window's answer to a file conflict decision failed")
        finally:
            self.is_asking = False
            request.done.set()

    def ask(self, conflict: OutputConflict, cancel_token=None) -> Decision:
        """Called on the worker thread: blocks until the user answers, Cancel if the run is stopped."""
        from uvr6.inference import run_clock

        self.asked_count += 1
        request = _Request(conflict, threading.Event())
        began = time.perf_counter()
        self.asked.emit(request)
        try:
            while not request.done.wait(ASK_POLL_SECONDS):
                if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
                    return Decision.CANCEL
            return request.decision
        finally:
            run_clock.note_wait(began, time.perf_counter() - began)     # not part of Time Elapsed


# ------------------------------------------------------------------ a yes or no from the worker
@dataclass
class _Question:
    text: str
    done: threading.Event
    answer: bool = False


class QuestionPrompt(QObject):
    """A yes or no question asked on the GUI thread on behalf of a worker thread (an
    out of memory fallback that would change the result asks before it is taken)."""

    asked = Signal(object)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._parent_widget = parent
        self.asked.connect(self._show)
        self.asked_count = 0
        self.is_asking = False      # the question is on the screen, the run waits

    @Slot(object)
    def _show(self, request: _Question) -> None:
        from PySide6.QtWidgets import QMessageBox

        self.is_asking = True
        try:
            answer = QMessageBox.question(self._parent_widget, tr("Out of Memory"), tr(request.text),
                                          QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            request.answer = answer == QMessageBox.Yes
        finally:
            self.is_asking = False
            request.done.set()

    def ask(self, text: str, cancel_token=None) -> bool:
        """Called on the worker thread: blocks until the user answers, no if the run is stopped."""
        from uvr6.inference import run_clock

        self.asked_count += 1
        request = _Question(text, threading.Event())
        began = time.perf_counter()
        self.asked.emit(request)
        try:
            while not request.done.wait(ASK_POLL_SECONDS):
                if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
                    return False
            return request.answer
        finally:
            run_clock.note_wait(began, time.perf_counter() - began)     # not part of Time Elapsed


# ------------------------------------------------------------------ the Export Mix overload question
EXPORT_LIMITED = "limit"
EXPORT_AS_IS = "as_is"
EXPORT_CANCEL = "cancel"


class OverloadDialog(QDialog):
    """The mix passes full scale and the limiter is off: what the file would hold, and what to do."""

    def __init__(self, peak_db: float, ceiling_db: float, headroom: bool, parent: QWidget | None = None,
                 save_format: str = ""):
        super().__init__(parent)
        self.answer = EXPORT_CANCEL
        self.setWindowTitle(tr("Mix Exceeds Full Scale"))
        self.setModal(True)
        layout = QVBoxLayout(self)
        t = theme.current()
        layout.setContentsMargins(t.margin, t.margin, t.margin, t.margin)
        layout.setSpacing(t.row_gap)
        layout.addWidget(title_label(tr("Mix Exceeds Full Scale"), translate=False))
        self.peak_label = QLabel(tr("This mix exceeds 0 dBFS by {0:+.1f} dB.").format(peak_db))
        self.peak_label.setProperty("role", "emphasis")
        layout.addWidget(self.peak_label)
        if headroom and save_format == c.MP3:
            text = tr("The limiter is off. UVR hands the mix to the MP3 encoder without clipping it, as floating "
                      "point samples. How loud it plays back depends on the player and the output device, and either "
                      "may clip the parts above full scale (0 dBFS).")
        elif headroom:
            text = tr("The limiter is off. A 32 or 64 bit float WAV can hold samples above full scale (0 dBFS), so "
                      "nothing is clipped in the file itself. Players and converters that cannot handle those "
                      "samples will clip them, though.")
        else:
            text = tr("The limiter is off, and this format cannot hold anything above full scale (0 dBFS), so "
                      "exporting the mix as it is would clip those peaks. Enable Limiter and Export keeps the "
                      "peaks at or below {0:+.1f} dB first.").format(ceiling_db)
        self.text_label = hint_label(text, translate=False)
        self.text_label.setWordWrap(True)
        layout.addWidget(self.text_label)
        buttons = QHBoxLayout()
        buttons.setSpacing(t.panel_gap - 2)
        buttons.addStretch(1)
        self.limit_button = QPushButton(tr("Enable Limiter and Export"))
        self.limit_button.setProperty("role", "primary")
        self.as_is_button = QPushButton(tr("Export with Headroom") if headroom else tr("Export Clipped"))
        self.cancel_button = QPushButton(tr("Cancel"))
        for button, answer in ((self.limit_button, EXPORT_LIMITED), (self.as_is_button, EXPORT_AS_IS),
                               (self.cancel_button, EXPORT_CANCEL)):
            button.clicked.connect(lambda _checked=False, a=answer: self._answer(a))
            buttons.addWidget(button)
        self.limit_button.setDefault(True)
        layout.addLayout(buttons)
        self.setMinimumWidth(theme.pixel(440))

    def _answer(self, answer: str) -> None:
        self.answer = answer
        self.accept()

    def reject(self) -> None:
        self.answer = EXPORT_CANCEL
        super().reject()


def ask_overload(peak_db: float, ceiling_db: float, headroom: bool, parent: QWidget | None = None,
                 save_format: str = "") -> str:
    dialog = OverloadDialog(peak_db, ceiling_db, headroom, parent, save_format=save_format)
    dialog.exec()
    return dialog.answer


__all__ = ["OutputConflictDialog", "ask_conflict", "ConflictPrompt", "OverloadDialog", "ask_overload",
           "EXPORT_LIMITED", "EXPORT_AS_IS", "EXPORT_CANCEL"]
