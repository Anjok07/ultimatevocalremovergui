"""The From Hugging Face page of Install Model.

The user pastes a model page link and presses Check. UVR reads the page's ``uvr.json`` (and
nothing else), shows a short summary with "Community model, not checked by UVR.", and Install
downloads exactly the listed files, checks each one and installs through the same staged installer
as the Manual tab. The logic is ``uvr6.models.hf_install`` (no Qt). This page only drives it.

Every text that comes from the page (names, the author, the licence) is shown as plain text, cut to
a line, never read as markup, and never used for anything but showing it.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QApplication, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QProgressBar, QPushButton, QSizePolicy, QVBoxLayout,
    QWidget,
)

from uvr6.ui.widgets.glide_progress import GlideProgressBar
from uvr6.ui import i18n, theme
from uvr6.ui.context import UIContext
from uvr6.ui.i18n import tr, tr_noop
from uvr6.ui.widgets.common import OptionCombo, condition_label, group_heading, hint_label, plain_tooltip, section_label

NOTICE = tr_noop("Community model, not checked by UVR.")
SHOWN_CHARS = 48          # the model list and the status line cut a name longer than this


def _short(text: str, limit: int = SHOWN_CHARS) -> str:
    text = str(text or "")
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


class _ValueLabel(QLabel):
    """A summary value on one line: cut with "..." at the width it really has, the whole value in
    its tooltip when cut. Plain text only."""

    def __init__(self):
        super().__init__("")
        self._full = ""
        self.setTextFormat(Qt.PlainText)
        self.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    def set_value(self, text: str) -> None:
        self._full = str(text or "")
        self._fit()

    def value(self) -> str:
        return self._full

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        room = max(0, self.contentsRect().width() - 2)        # two pixels spare
        shown = self.fontMetrics().elidedText(self._full, Qt.ElideRight, room) if room else self._full
        if shown != self.text():
            QLabel.setText(self, shown)
        self.setToolTip(plain_tooltip(self._full) if shown != self._full else "")


class _Bridge(QObject):
    """Progress from the download thread, delivered on the GUI thread (a queued signal)."""
    progressed = Signal(float, str)


class HuggingFacePage(QWidget):
    """Paste a link, Check, Install."""

    installed = Signal(object)        # installer.InstallResult of a finished install
    error_logged = Signal(str)        # the technical detail of a failure, for the Error Log
    go_manual = Signal()              # the user should use the Manual tab

    def __init__(self, ctx: UIContext, parent: QWidget | None = None):
        super().__init__(parent)
        self.ctx = ctx
        self._fetched = None
        self._model = None
        self._worker = None
        self._job = 0                 # the number of the step whose answer counts
        self._cancel = None
        self._installing = False      # files are being placed in UVR's folders (Close waits then)
        self._downloaded = None
        self._bridge = _Bridge()
        self._bridge.progressed.connect(self._on_progress)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.root = root

        self.intro = hint_label("Paste the link of a model's Hugging Face page. UVR reads the page's uvr.json, "
                                "then downloads and installs the model for you.")
        root.addWidget(self.intro)

        # the link
        link_row = QHBoxLayout()
        link_row.setContentsMargins(0, 0, 0, 0)
        self.link_layout = link_row
        self.link_field = QLineEdit()
        self.link_field.setPlaceholderText("https://huggingface.co/...")
        self.link_field.setMaxLength(500)
        self.link_field.returnPressed.connect(self.check)
        self.link_field.textChanged.connect(lambda _t: self._link_edited())
        i18n.bind_text(self.link_field, "Hugging Face model page link", "setAccessibleName")
        self.ctx.hints.topic(self.link_field, "install_hf_link")
        self.paste_button = QPushButton()
        i18n.bind_text(self.paste_button, "Paste")
        self.paste_button.clicked.connect(self.paste)
        self.ctx.hints.topic(self.paste_button, "install_hf_link")
        self.check_button = QPushButton()
        i18n.bind_text(self.check_button, "Check")
        self.check_button.clicked.connect(self.check)
        self.ctx.hints.topic(self.check_button, "install_hf_check")
        link_row.addWidget(self.link_field, 1)
        link_row.addWidget(self.paste_button)
        link_row.addWidget(self.check_button)
        root.addLayout(link_row)

        # what UVR found, or why not: two lines of fixed height, so nothing below moves
        self.condition = condition_label("", lines=2)
        self.condition.setTextFormat(Qt.PlainText)
        root.addWidget(self.condition)

        # the summary
        self.model_choice = OptionCombo([])
        self.model_choice.currentIndexChanged.connect(lambda _i: self._model_chosen())
        i18n.bind_text(self.model_choice, "Model on this page", "setAccessibleName")
        self.ctx.hints.topic(self.model_choice, "install_hf_check")
        self.model_choice.setVisible(False)
        root.addWidget(self.model_choice)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        self.summary_layout = grid
        self.fields: dict = {}
        cells = (("model", tr_noop("Model")), ("network", tr_noop("Type")), ("author", tr_noop("Author")),
                 ("license", tr_noop("License")), ("stems", tr_noop("Stems")), ("size", tr_noop("Size")))
        for n, (key, label) in enumerate(cells):
            name = section_label(label, inline=True)
            value = _ValueLabel()
            row, col = divmod(n, 2)
            grid.addWidget(name, row, col * 2)
            grid.addWidget(value, row, col * 2 + 1)
            self.fields[key] = (name, value)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        self.summary = QWidget()
        self.summary.setLayout(grid)
        root.addWidget(self.summary)
        self.notice = hint_label(NOTICE)
        self.ctx.hints.topic(self.notice, "install_hf_notice")
        root.addWidget(self.notice)
        self._show_summary(False)

        # the download and the install
        self.progress = GlideProgressBar()
        self.progress.setProperty("role", "download")
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        root.addWidget(self.progress)
        action = QHBoxLayout()
        action.setContentsMargins(0, 0, 0, 0)
        self.action_layout = action
        self.install_button = QPushButton()
        i18n.bind_text(self.install_button, "Install")
        self.install_button.setProperty("role", "primary")
        self.install_button.setEnabled(False)
        self.install_button.clicked.connect(self.install)
        self.ctx.hints.topic(self.install_button, "install_hf_install")
        self.stop_button = QPushButton()
        i18n.bind_text(self.stop_button, "Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)
        self.ctx.hints.topic(self.stop_button, "install_hf_install")
        self.status = hint_label("")
        self.status.setTextFormat(Qt.PlainText)
        self.status.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        action.addWidget(self.install_button)
        action.addWidget(self.stop_button)
        action.addWidget(self.status, 1)
        root.addLayout(action)

        # after the install: the same identity block and alias row as the Manual tab
        from uvr6.ui.dialogs.install_model import AliasRow, ModelInfoBlock

        self.result_heading = group_heading(tr_noop("Installed Model"))
        root.addWidget(self.result_heading)
        self.info = ModelInfoBlock(ctx)
        root.addWidget(self.info)
        self.alias = AliasRow(ctx)
        self.alias.changed.connect(lambda message: self.status.setText(message))
        root.addWidget(self.alias)
        self._show_result(False)
        root.addStretch(1)
        i18n.bind(self, self._retranslate)
        theme.notifier.changed.connect(self.rescale)
        self.rescale()
        self._remove_stale()

    # --- look -----------------------------------------------------------------------------------
    def rescale(self) -> None:
        t = theme.current()
        self.root.setSpacing(t.row_gap)
        self.link_layout.setSpacing(t.inline_gap)
        self.action_layout.setSpacing(t.inline_gap)
        self.summary_layout.setHorizontalSpacing(t.column_gap)
        self.summary_layout.setVerticalSpacing(max(2, t.row_gap // 2))
        self.install_button.setMinimumWidth(theme.pixel(140))

    def _retranslate(self) -> None:
        if self._model is not None:
            self._fill_summary(self._model)

    def _show_summary(self, shown: bool) -> None:
        self.summary.setVisible(shown)
        self.notice.setVisible(shown)

    def _show_result(self, shown: bool) -> None:
        for w in (self.result_heading, self.info, self.alias):
            w.setVisible(shown)

    def _set_condition(self, text: str) -> None:
        self.condition.setText(text)

    # --- the link -------------------------------------------------------------------------------
    def paste(self) -> None:
        text = QApplication.clipboard().text().strip()
        if text:
            self.link_field.setText(text[:500])
            self.check()

    def set_link(self, text: str) -> None:
        self.link_field.setText(text)

    def _link_edited(self) -> None:
        """A new link: what was shown for the last one no longer counts (unless files are moving)."""
        if self.is_busy():
            return
        self._fetched = None
        self._model = None
        self.install_button.setEnabled(False)

    def check(self) -> None:
        """Read the link and fetch the page's card, off the GUI thread."""
        if self.is_busy():
            return
        from uvr6.models import hf_install as H
        from uvr6.models import hf_link
        from uvr6.models.model_card import CardRefused

        text = self.link_field.text()
        self._fetched = None
        self._model = None
        self.install_button.setEnabled(False)
        self._show_summary(False)
        self._show_result(False)
        self.model_choice.setVisible(False)
        self.progress.setValue(0)
        try:
            link = hf_link.read_link(text)
        except hf_link.LinkRefused as refusal:
            self._set_condition(refusal.message)
            self.status.setText("")
            return
        self._set_condition("")
        self.status.setText(tr("Reading the page..."))
        self.check_button.setEnabled(False)

        def work():
            try:
                return H.fetch_card(link)
            except CardRefused as refusal:
                return refusal
            except H.HFInstallError as e:
                return e

        self._start(work, self._checked)

    def _checked(self, answer) -> None:
        from uvr6.models import hf_install as H
        from uvr6.models.model_card import CardRefused

        self.check_button.setEnabled(True)
        self.status.setText("")
        if isinstance(answer, CardRefused):
            self._set_condition(tr("UVR can't use this page's uvr.json. {reason}").format(reason=answer.message))
            self._log("uvr.json refused", f"{answer.code}: {answer.detail}")
            return
        if isinstance(answer, H.HFInstallError):
            self._set_condition(answer.message)
            if answer.detail:
                self._log("Hugging Face", answer.detail)
            return
        if not isinstance(answer, H.FetchedCard):
            self._set_condition(tr("UVR couldn't read the page. {0}").format(str(answer)))
            return
        self._fetched = answer
        models = answer.card.models
        self.model_choice.blockSignals(True)
        self.model_choice.clear()
        for m in models:
            self.model_choice.addItem(_short(m.name, 60))
        chosen = answer.chosen()
        self.model_choice.setCurrentIndex(models.index(chosen) if chosen is not None else 0)
        self.model_choice.blockSignals(False)
        self.model_choice.setVisible(len(models) > 1)
        self._model_chosen()

    def _model_chosen(self) -> None:
        from uvr6.models import hf_install as H

        if self._fetched is None or self.is_busy():
            return
        index = self.model_choice.currentIndex()
        models = self._fetched.card.models
        if not 0 <= index < len(models):
            return
        model = models[index]
        self._model = model
        self._fill_summary(model)
        self._show_summary(True)
        try:
            H.check_model(self._fetched, model, self.ctx.paths)
        except H.HFInstallError as e:
            self._set_condition(e.message)
            self.install_button.setEnabled(False)
            return
        self._set_condition("")
        self.status.setText(tr("Ready to install."))
        self.install_button.setEnabled(True)

    def _fill_summary(self, model) -> None:
        from uvr6.models import hf_install as H

        values = {
            "model": model.name,
            "network": model.network,
            "author": model.author,
            "license": model.license,
            "stems": ", ".join(model.stems) if model.stems else tr("Read from the model"),
            "size": H.human_size(model.total_size),
        }
        for key, (_name, label) in self.fields.items():
            label.set_value(values[key])

    # --- the install ----------------------------------------------------------------------------
    def install(self) -> None:
        if self._fetched is None or self._model is None or self.is_busy():
            return
        from uvr6.inference.progress import CancelToken
        from uvr6.models import download
        from uvr6.models import hf_install as H

        fetched, model, ctx = self._fetched, self._model, self.ctx
        self._cancel = token = CancelToken()
        bridge = self._bridge

        def progressed(p) -> None:
            bridge.progressed.emit(p.overall_fraction, p.file_name)

        def work():
            try:
                downloaded = H.download_model(fetched, model, ctx.paths, cancel=token, progress=progressed)
            except (H.HFInstallError, download.DownloadError) as e:
                return e
            try:
                prepared = H.prepare(downloaded, ctx.registry, ctx.metadata, ctx.paths)
            except H.HFInstallError as e:
                H.discard(downloaded)
                return e
            except BaseException:
                H.discard(downloaded)
                raise
            if token.is_cancelled:
                # stopped, or the window closed, while the files were read: nothing is installed
                H.discard(downloaded)
                return download.DownloadCancelled()
            return prepared

        self._busy_controls(True)
        self.status.setText(tr("Downloading..."))
        self._set_condition("")
        self._start(work, self._downloaded_ready)

    def _on_progress(self, fraction: float, name: str) -> None:
        self.progress.setValue(int(max(0.0, min(1.0, fraction)) * 1000))
        self.status.setText(tr("Downloading {name}...").format(name=_short(name, 40)))

    def _downloaded_ready(self, answer) -> None:
        from uvr6.models import download
        from uvr6.models import hf_install as H
        from uvr6.models import installer as I

        self._cancel = None
        if isinstance(answer, download.DownloadCancelled):
            self._busy_controls(False)
            self.status.setText("")
            self._set_condition(tr(H.REASONS["cancelled"]))
            return
        if isinstance(answer, (H.HFInstallError, download.DownloadError)):
            self._busy_controls(False)
            self.status.setText("")
            self._set_condition(getattr(answer, "message", None) or str(answer))
            self._log("download", getattr(answer, "detail", "") or str(answer))
            return
        if not isinstance(answer, H.Prepared):
            self._busy_controls(False)
            self.status.setText("")
            self._set_condition(tr("Not installed. {0}").format(str(answer)))
            return
        prepared = answer
        self.progress.setValue(1000)
        if prepared.existing.status == "installed":
            H.discard(prepared.downloaded)
            self._busy_controls(False)
            self._set_condition(prepared.existing.message)
            self.status.setText(tr("Nothing was copied."))
            return
        target = None
        if prepared.existing.status == "collision":
            folder = I.target_folder(self.ctx.paths, prepared.arch, prepared.kind, prepared.info.probe)
            numbered = I.numbered_name(folder, prepared.name)
            if not self._ask_collision(prepared.existing.message, numbered):
                H.discard(prepared.downloaded)
                self._busy_controls(False)
                self.status.setText(tr("Nothing was copied."))
                return
            target = numbered
        self.status.setText(tr("Installing and checking the model, please wait..."))
        self._installing = True
        ctx = self.ctx

        def work():
            return H.install_prepared(prepared, ctx.registry, ctx.metadata, ctx.paths, target_name=target)

        self._start(work, self._installed, on_fail=lambda message: self._installed(I.InstallResult(False, reason=message)))

    def _ask_collision(self, message: str, numbered: str) -> bool:
        dialog = self.window()
        ask = getattr(dialog, "_ask_collision", None)
        return bool(ask(message, numbered)) if callable(ask) else False

    def _installed(self, result) -> None:
        from uvr6.models import installer as I

        self._installing = False
        self._busy_controls(False)
        if not result.ok:
            self._set_condition(tr("Not installed. {0}").format(tr(result.reason)))
            self.status.setText(tr("Nothing was changed. The details are in the Error Log.") if result.detail else "")
            if result.detail:
                self._log(result.reason, result.detail)
            return
        said = tr("Model successfully installed.")
        if result.notes:
            said += " " + result.notes[0]
        self.status.setText(said)
        self.install_button.setEnabled(False)
        self.ctx.signals.models_changed.emit()
        path = Path(result.path)
        model = next((m for m in self.ctx.registry.models(result.arch) if m.path == path), None)
        digest = result.hash
        settings_file = str(self.ctx.metadata.override_path(result.arch, digest)) if digest and I.spec_of(result.arch).needs_settings else ""
        from uvr6.ui.dialogs.install_model import config_file_of

        self.info.show_model(path.name, result.family or result.kind, digest, settings_file,
                             config_file_of(self.ctx, result.arch, digest))
        self.alias.set_model(result.arch, model.model_name if model else "")
        self._show_result(True)
        self.installed.emit(result)

    def stop(self) -> None:
        """Stop the download. What was fetched is kept for the next try. The install step itself is
        never interrupted (it is short and rolls back on its own)."""
        if self._cancel is not None and not self._installing:
            self._cancel.cancel()
            self.status.setText(tr("Stopping..."))

    # --- the worker -----------------------------------------------------------------------------
    def _start(self, fn, on_done, on_fail=None) -> None:
        from uvr6.ui.workers import FunctionWorker

        if self._worker is not None:
            self._worker.detach()
        self._job += 1
        number = self._job

        def done(result):
            if number == self._job:
                self._worker = None
                on_done(result)

        def failed(message):
            if number == self._job:
                self._worker = None
                (on_fail or (lambda m: self._failed(m)))(message)

        self._worker = FunctionWorker(fn, self, on_done=done, on_fail=failed)
        self._worker.start()

    def _failed(self, message: str) -> None:
        self._busy_controls(False)
        self.check_button.setEnabled(True)
        self.status.setText("")
        self._set_condition(tr("Something went wrong. The details are in the Error Log."))
        self._log("Hugging Face install", message)

    def _busy_controls(self, busy: bool) -> None:
        self.install_button.setEnabled(not busy and self._model is not None and self._fetched is not None)
        self.stop_button.setEnabled(busy)
        self.check_button.setEnabled(not busy)
        self.paste_button.setEnabled(not busy)
        self.link_field.setReadOnly(busy)
        self.model_choice.setEnabled(not busy)
        if not busy:
            self.stop_button.setEnabled(False)

    def _log(self, what: str, detail: str) -> None:
        self.error_logged.emit(f"Install Model, From Hugging Face: {what}\n{detail}")

    def _remove_stale(self) -> None:
        from uvr6.models import hf_install as H

        try:
            H.remove_stale(self.ctx.paths)
        except OSError:
            pass

    # --- the window's questions -----------------------------------------------------------------
    def is_busy(self) -> bool:
        return self._worker is not None

    def is_installing(self) -> bool:
        """Files are being placed in UVR's folders: the window waits for that."""
        return self._installing

    def is_downloading(self) -> bool:
        """A model is coming down from Hugging Face (its files are read on the same worker afterwards).
        A check of a link is not a download."""
        return self._worker is not None and self._cancel is not None

    def drop_work(self) -> None:
        """The window closes: a check or a download stops (the download keeps its part files) and
        ends on its own, unheard. An install is never dropped (the window waits for it)."""
        if self._installing:
            return
        if self._cancel is not None:
            self._cancel.cancel()
            self._cancel = None
        if self._worker is not None:
            self._worker.detach()
            self._worker = None
            self._job += 1
        self._busy_controls(False)


__all__ = ["HuggingFacePage", "NOTICE"]
