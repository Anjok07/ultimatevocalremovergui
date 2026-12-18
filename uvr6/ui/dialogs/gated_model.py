"""How to get a model whose makers ask every user to sign in first (the model catalog's ``gated``).

MuScriptor's weights are kept behind a sign-in on Hugging Face, and its makers ask every user to
accept their terms, so UVR never downloads the file and never keeps a copy of it (decided 10
December 2026). Since 13 December 2026 the Download Center lists it, grayed out with a Sign in tag,
and the Audio to MIDI tool's model list shows it while its file is missing. Both lead here: what to
do, step by step, a button that opens the model page (after the question every outside page gets)
and one that opens Install Model on its Manual tab.

Nothing here touches the network.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QLayout, QPushButton, QVBoxLayout, QWidget

from uvr6.translate import tr_noop
from uvr6.ui import theme
from uvr6.ui.i18n import tr
from uvr6.ui.widgets.common import hint_label, title_label

# the Status tag of such a model in the Download Center, and the tag beside it in a model list
SIGN_IN_FIRST = tr_noop("Sign in")
# the last line of its hover text, in the Download Center and in a model list
CLICK_FOR_STEPS = tr_noop("This model's makers ask you to sign in to Hugging Face and accept their terms before you "
                          "download it, so UVR can't download it for you. Click it to see the steps and open its page.")
# the Download Center's own: over its Sign in tag and at the end of its row's hover
TAG_HINT = tr_noop("This model's makers ask you to sign in to Hugging Face and accept their terms before you download "
                   "it, so UVR can't download it for you and it has no box to tick. Click it to see the steps: download "
                   "the file from its page, then add it with Install Model on the Manual tab.")
INTRO = tr_noop("This model's makers ask you to sign in to Hugging Face and accept their terms before you download it. "
                "UVR can't do that for you, so here's how to get it yourself:")
STEPS = tr_noop("1. Open the model page and sign in to Hugging Face. Make an account if you don't have one.\n"
                "2. Accept the conditions on that page.\n"
                "3. Open the Files tab and download {file}.\n"
                "4. Back in UVR, choose Install Model, click Manual, press Choose Model File... and pick the file you "
                "downloaded. Then press Install.")
WINDOW_WIDTH = 560          # the least width at scale 1.0: the steps wrap to a comfortable line length
TOPIC = "download_sign_in"


def file_text(entry) -> str:
    """The file the user downloads from the model page, with its size when the catalog has it:
    "model.safetensors (1.1 GB)"."""
    from uvr6.ui.dialogs.download_center import human_size

    meta = entry.meta
    name = meta.gated_file or (entry.primary_file.name if entry.primary_file is not None else "")
    return f"{name} ({human_size(meta.gated_size)})" if meta.gated_size else name


def steps_text(entry) -> str:
    """The four steps for ``entry`` in the language shown."""
    return tr(STEPS).format(file=file_text(entry))


def how_to_get(entry) -> str:
    """Why UVR can't download the model and the steps, as View Details shows them."""
    return tr(INTRO) + "\n" + steps_text(entry)


class GatedModelDialog(QDialog):
    """What to do to get one model behind a sign-in. ``on_install`` opens Install Model (the dialog
    closes first, so the two windows never wait on each other)."""

    def __init__(self, ctx, entry, on_install=None, parent: QWidget | None = None):
        super().__init__(parent)
        from uvr6.ui.windows import surface_margins

        self.ctx = ctx
        self.entry = entry
        self.on_install = on_install
        self.page = entry.meta.gated_page
        self.setWindowTitle(tr("Get This Model"))
        self.setModal(True)
        t = theme.current()
        side, top = surface_margins()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(side, top, side, top)
        layout.setSpacing(t.row_gap)

        self.name_label = title_label(entry.display_name, translate=False)
        self.name_label.setWordWrap(True)
        layout.addWidget(self.name_label)
        self.intro = self._text(tr(INTRO))
        layout.addWidget(self.intro)
        self.steps = self._text(steps_text(entry))
        layout.addWidget(self.steps)
        notes = []
        if entry.license_name:
            notes.append(tr("License: {0}").format(entry.license_name))
        if self.page:
            notes.append(self.page)
        self.notes = hint_label("\n".join(notes), translate=False)
        self.notes.setTextFormat(Qt.PlainText)
        self.notes.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.notes)
        layout.addStretch(1)

        buttons = QHBoxLayout()
        buttons.setSpacing(t.inline_gap)
        self.page_button = QPushButton(tr("Open Model Page"))
        self.page_button.setProperty("role", "primary")
        self.page_button.clicked.connect(self.open_page)
        from uvr6.ui.dialogs.model_details import is_web_link

        self.page_button.setEnabled(is_web_link(self.page))
        self.install_button = QPushButton(tr("Install Model..."))
        self.install_button.clicked.connect(self.install)
        self.install_button.setEnabled(on_install is not None)
        self.close_button = QPushButton(tr("Close"))
        self.close_button.clicked.connect(self.reject)
        for button in (self.page_button, self.install_button, self.close_button):
            button.setAutoDefault(False)
        buttons.addWidget(self.page_button)
        buttons.addWidget(self.install_button)
        buttons.addStretch(1)
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)
        hints = getattr(ctx, "hints", None)
        if hints is not None:
            for widget in (self.page_button, self.install_button):
                try:
                    hints.topic(widget, TOPIC)
                except KeyError:
                    pass
        # the least size is the texts' own, wrapped lines included (Qt's least height leaves those out)
        layout.setSizeConstraint(QLayout.SetNoConstraint)
        self._fit_height()
        self.page_button.setFocus()

    def _text(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setTextFormat(Qt.PlainText)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        return label

    def all_text(self) -> str:
        """Everything the window says, top to bottom."""
        return "\n".join(label.text() for label in (self.name_label, self.intro, self.steps, self.notes))

    # --- the size --------------------------------------------------------------------------------
    def _fit_height(self) -> None:
        """At least as tall as every text needs at the window's width, and never more than the screen has."""
        from uvr6.ui.windows import fit_minimum

        layout = self.layout()
        if layout is None:
            return
        least = layout.totalMinimumSize()
        least_width = max(least.width(), theme.pixel(WINDOW_WIDTH))
        width = max(self.width(), least_width)
        fit_minimum(self, least_width, max(least.height(), layout.totalHeightForWidth(width)))

    def event(self, event) -> bool:
        handled = super().event(event)
        if event.type() == QEvent.LayoutRequest:
            self._fit_height()
        return handled

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt name)
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self._fit_height()

    # --- the two buttons -------------------------------------------------------------------------
    def open_page(self) -> bool:
        """The model page in the browser, after "Open this page in your browser?". The window stays,
        so the steps are still there when the user comes back."""
        from uvr6.ui.dialogs.model_details import confirm_open

        return confirm_open(self.page, self)

    def install(self) -> None:
        """Install Model, on its Manual tab. This window closes first."""
        callback = self.on_install
        self.accept()
        if callback is not None:
            callback(self.entry)


def open_for(ctx, entry, parent: QWidget, on_install=None, previous: "GatedModelDialog | None" = None) -> GatedModelDialog:
    """Show the window for ``entry`` over ``parent``, modal to it. A window still open for the same
    model is brought forward instead of a second one (a double click on a row arrives as two clicks)."""
    if previous is not None:
        try:
            if previous.isVisible() and previous.entry.key == entry.key:
                previous.raise_()
                previous.activateWindow()
                return previous
            previous.close()
            previous.deleteLater()
        except RuntimeError:
            pass
    dialog = GatedModelDialog(ctx, entry, on_install, parent)
    dialog.setAttribute(Qt.WA_DeleteOnClose, False)
    dialog.open()
    return dialog


__all__ = ["GatedModelDialog", "SIGN_IN_FIRST", "CLICK_FOR_STEPS", "TAG_HINT", "INTRO", "STEPS", "TOPIC", "file_text", "steps_text",
           "how_to_get", "open_for"]
