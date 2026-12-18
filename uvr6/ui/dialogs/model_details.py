"""View Details: everything the model catalog records about one model of the Download Center.

The name, the network, the model type, what a community contributor wrote about it (when
anything was written: the tier, what it is best for, the description, its strengths and known
limitations, a suggested workflow), who made it, where it is published, its license and its
files. Nothing is made up: a model without a description says so, and a license nobody
declared is never shown as a permission.

The text can be selected and copied. The three link buttons open a page in the browser, only
on a click, only for an https address, and only after the user said Open to "Open this page in
your browser?" with the address shown (Cancel is the default). The Download Center's menu and
its maintainer link ask the same question through ``confirm_open``.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QScrollArea, QVBoxLayout, QWidget

from uvr6.ui import theme
from uvr6.ui.i18n import tr
from uvr6.ui.widgets.common import hint_label, section_label, title_label

# the note under anything a contributor wrote from listening (the catalog's tier and workflow)
EDITORIAL_NOTE = "Listening impressions and workflow suggestions from a community contributor. These are not measured rankings."
WORKFLOW_NOTE = "This is a suggestion. The model runs without it."
NO_DESCRIPTION = "No description yet."
LICENSE_NONE_DECLARED = "The publisher declared no license."
LICENSE_NOT_RECORDED = "No license information is recorded."
LICENSE_TIP_NONE_DECLARED = "The publisher declared no license."         # the tooltip of a red N/A license tag
LICENSE_TIP_NOT_RECORDED = "No license is recorded for this model."
OPEN_QUESTION = "Open this page in your browser?"
BULLET = chr(0x2022)        # the round bullet that leads a strength or a limitation
# The owners of UVR's own repositories, on GitHub and on Hugging Face (TRvlvr is where the model
# files of UVR are published, Anjok07 is the author's account). A repository of theirs is home,
# so the table shows it as plain text. Any other owner is an outside page, shown as a link.
OWN_OWNERS = ("TRvlvr", "Anjok07")


def is_web_link(url) -> bool:
    """True for an address the buttons may open: https, and nothing else."""
    if not isinstance(url, str) or not url.startswith("https://"):
        return False
    parsed = QUrl(url, QUrl.StrictMode)
    return parsed.isValid() and parsed.scheme() == "https" and bool(parsed.host())


def open_link(url) -> bool:
    """Open ``url`` in the browser when it is an https address. Returns whether it was opened."""
    if not is_web_link(url):
        return False
    QDesktopServices.openUrl(QUrl(url))
    return True


def open_question(url: str, parent: QWidget | None = None) -> QMessageBox:
    """The question asked before an outside page is opened: the address in full, Open and Cancel,
    Cancel the default and what Escape answers. Not shown yet (``ask_open`` shows it)."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Question)
    box.setWindowTitle(tr("Open Page"))
    box.setText(tr(OPEN_QUESTION))
    box.setInformativeText(url)
    box.setTextInteractionFlags(Qt.TextSelectableByMouse)
    box.open_button = box.addButton(tr("Open"), QMessageBox.AcceptRole)
    box.cancel_button = box.addButton(tr("Cancel"), QMessageBox.RejectRole)
    box.setDefaultButton(box.cancel_button)
    box.setEscapeButton(box.cancel_button)
    return box


def ask_open(url: str, parent: QWidget | None = None) -> bool:
    """Ask "Open this page in your browser?" for ``url``. True only for Open."""
    box = open_question(url, parent)
    box.exec()
    return box.clickedButton() is box.open_button


def confirm_open(url, parent: QWidget | None = None) -> bool:
    """Open ``url`` in the browser when it is an https address and the user says Open. Returns
    whether it was opened. Nothing is asked for an address that would not be opened anyway."""
    if not is_web_link(url):
        return False
    if not ask_open(url, parent):
        return False
    return open_link(url)


def is_outside_repository(entry) -> bool:
    """True when the entry's files live on a repository that is not UVR's own: a known
    ``owner/repository`` whose owner is not one of OWN_OWNERS, with an https page."""
    repository = (entry.repository or "").strip()
    if "/" not in repository:
        return False                    # "", "Original UVR"
    owner = repository.split("/", 1)[0].strip().lower()
    if not owner or owner in tuple(name.lower() for name in OWN_OWNERS):
        return False
    return is_web_link(entry.repository_url)


def outside_repository_link(entry) -> str:
    """The page the maintainer cell of the Download Center links to, "" when it is no link."""
    return entry.repository_url if is_outside_repository(entry) else ""


def is_downloadable(entry) -> bool:
    """True when the catalog has a model file for the entry with a web address to fetch it from.
    False is the Download Center's "Not available": there is nothing it could download. It says
    nothing else about the model."""
    primary = entry.primary_file
    if primary is None or not entry.model_files:
        return False
    return str(getattr(primary, "url", "") or "").strip().lower().startswith(("https://", "http://"))


def license_tip(entry) -> str:
    """What the red N/A license tag says on hover: which kind of missing it is. "" for a named license."""
    if entry.license_name:
        return ""
    return tr(LICENSE_TIP_NONE_DECLARED) if entry.license_declared is False else tr(LICENSE_TIP_NOT_RECORDED)


def license_text(entry) -> str:
    """The license line of a model: the name the publisher declared, or which of the two it is
    when there is none (the publisher declared none, or nothing is recorded)."""
    if entry.license_name:
        return entry.license_name
    if entry.license_declared is False:
        return tr(LICENSE_NONE_DECLARED)
    return tr(LICENSE_NOT_RECORDED)


def repository_link(entry) -> str:
    """The page of the model's repository: the model's own page there when the catalog has one."""
    return entry.meta.model_url or entry.repository_url


class ModelDetailsDialog(QDialog):
    """The details of one catalog entry. ``network`` is the family the Download Center shows for it."""

    def __init__(self, ctx, entry, network: str = "", installed: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        from uvr6.ui.windows import fit_minimum, surface_margins

        self.ctx = ctx
        self.entry = entry
        self.fields: dict[str, QLabel] = {}        # what each line says, by its key
        self.headings: dict[str, QLabel] = {}
        self.setWindowTitle(tr("Model Details"))
        self.setModal(True)
        fit_minimum(self, theme.pixel(600), theme.pixel(480))      # never more than the screen has
        t = theme.current()
        side, top = surface_margins()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(side, top, side, top)
        layout.setSpacing(t.row_gap)

        self.name_label = title_label(entry.display_name, translate=False)
        self.name_label.setWordWrap(True)
        self.name_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.name_label)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setAccessibleName(tr("Model details"))
        body = QWidget()
        self.body_layout = QVBoxLayout(body)
        self.body_layout.setContentsMargins(0, 0, t.inline_gap, 0)
        self.body_layout.setSpacing(max(2, t.row_gap // 3))
        self.scroll.setWidget(body)
        layout.addWidget(self.scroll, 1)

        meta = entry.meta
        not_available = tr("N/A")
        gated = bool(getattr(entry, "gated", False))
        if gated and not installed:
            # a model behind a sign-in: how to get it comes first (the Download Center can't download it)
            from uvr6.ui.dialogs.gated_model import how_to_get

            self._field("how_to_get", tr("How to Get It"), how_to_get(entry))
        self._field("network", tr("Network"), network or entry.network_name or not_available)
        self._field("model_type", tr("Model Type"), entry.model_type or not_available)
        if meta.tier:
            self._field("tier", tr("Community Tier"), meta.tier)
        if meta.has_description:
            if meta.best_for:
                self._field("best_for", tr("Best For"), meta.best_for)
            description = meta.details or meta.short
            if description:
                self._field("description", tr("Description"), description)
            if meta.strengths:
                self._field("strengths", tr("Strengths"), self._bullets(meta.strengths))
            if meta.limitations:
                self._field("limitations", tr("Known Limitations"), self._bullets(meta.limitations))
            if meta.workflow:
                self._field("workflow", tr("Suggested Workflow"), meta.workflow)
                self._note("workflow_note", tr(WORKFLOW_NOTE))
            if meta.technical:
                self._field("technical", tr("Technical Notes"), meta.technical)
        else:
            self._field("description", tr("Description"), tr(NO_DESCRIPTION))
        if meta.tier or meta.workflow:
            self._note("editorial_note", tr(EDITORIAL_NOTE))
        self._field("author", tr("Author"), entry.author or not_available)
        self._field("repository", tr("Maintainer / Repository"), entry.repository or not_available)
        if meta.contributor:
            self._field("contributor", tr("Description Contributed By"), meta.contributor)
        self._field("license", tr("License"), license_text(entry))
        if installed:
            status = tr("Installed")
        elif gated:
            from uvr6.ui.dialogs.gated_model import SIGN_IN_FIRST

            status = tr(SIGN_IN_FIRST)
        else:
            status = tr("Not installed")
        self._field("status", tr("Status"), status)
        if gated:
            # the file the user downloads from the model page, as the steps name it
            from uvr6.ui.dialogs.gated_model import file_text

            files = file_text(entry)
        else:
            files = "\n".join(f.name for f in entry.files)
        self._field("files", tr("Files"), files or not_available)
        self.body_layout.addStretch(1)

        buttons = QHBoxLayout()
        buttons.setSpacing(t.inline_gap)
        self.source_button = QPushButton(tr("View Source"))
        self.source_button.setEnabled(is_web_link(entry.source_url))
        self.source_button.clicked.connect(lambda: confirm_open(entry.source_url, self))
        self.repository_button = QPushButton(tr("View Model Repository"))
        self.repository_button.setEnabled(is_web_link(repository_link(entry)))
        self.repository_button.clicked.connect(lambda: confirm_open(repository_link(entry), self))
        self.license_button = QPushButton(tr("View License"))
        self.license_button.setEnabled(is_web_link(entry.license_url))
        self.license_button.clicked.connect(lambda: confirm_open(entry.license_url, self))
        self.close_button = QPushButton(tr("Close"))
        self.close_button.clicked.connect(self.accept)
        for button in (self.source_button, self.repository_button, self.license_button):
            button.setAutoDefault(False)
            buttons.addWidget(button)
        buttons.addStretch(1)
        buttons.addWidget(self.close_button)
        self.close_button.setDefault(True)
        layout.addLayout(buttons)
        hints = getattr(ctx, "hints", None)
        if hints is not None:
            hints.topic(self.source_button, "download_view_source")
            hints.topic(self.repository_button, "download_view_repository")
            hints.topic(self.license_button, "download_view_license")
        self.close_button.setFocus()

    # --- the lines ---------------------------------------------------------------------------------
    @staticmethod
    def _bullets(items) -> str:
        return "\n".join(BULLET + " " + item for item in items)

    def _field(self, key: str, heading: str, text: str) -> QLabel:
        """One line of the dialog: a heading (already translated) and, under it, text that can be selected."""
        head = section_label(heading, translate=False)
        head.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)      # a heading over its own line of text, not over a control
        value = QLabel(text)
        value.setTextFormat(Qt.PlainText)
        value.setWordWrap(True)
        value.setTextInteractionFlags(Qt.TextSelectableByMouse)
        value.setAccessibleName(f"{heading}: {text}")
        if self.fields:
            self.body_layout.addSpacing(theme.current().row_gap // 2)
        self.body_layout.addWidget(head)
        self.body_layout.addWidget(value)
        self.headings[key] = head
        self.fields[key] = value
        return value

    def _note(self, key: str, text: str) -> QLabel:
        note = hint_label(text, translate=False)
        note.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.body_layout.addWidget(note)
        self.fields[key] = note
        return note

    def text_of(self, key: str) -> str:
        """What the line ``key`` says ("" when the dialog has no such line)."""
        label = self.fields.get(key)
        return label.text() if label is not None else ""

    def all_text(self) -> str:
        """Everything the dialog says, a line per field."""
        lines = [self.name_label.text()]
        for key, label in self.fields.items():
            head = self.headings.get(key)
            lines.append(f"{head.text()}: {label.text()}" if head is not None else label.text())
        return "\n".join(lines)


__all__ = ["ModelDetailsDialog", "EDITORIAL_NOTE", "WORKFLOW_NOTE", "NO_DESCRIPTION", "LICENSE_NONE_DECLARED",
           "LICENSE_NOT_RECORDED", "LICENSE_TIP_NONE_DECLARED", "LICENSE_TIP_NOT_RECORDED", "OPEN_QUESTION", "OWN_OWNERS",
           "is_web_link", "open_link", "open_question", "ask_open", "confirm_open", "is_outside_repository",
           "outside_repository_link", "is_downloadable", "license_tip", "license_text", "repository_link"]
