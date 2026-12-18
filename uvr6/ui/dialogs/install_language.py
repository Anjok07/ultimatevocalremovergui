"""The boxes behind More Languages on the General page: installing a language pack, removing one, and
saving the template a translator fills in. uvr6.ui.language_packs checks and keeps the packs.

A pack in use rewords the whole window, so nothing here is ever worded by one: the warning comes from UVR's
own file of warnings, and everything else goes through ``i18n.own_words``."""
from __future__ import annotations

import logging
import os
from pathlib import Path

from PySide6.QtCore import QStandardPaths, Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QWidget

from uvr6.ui import folder_wake, language_packs
from uvr6.ui.i18n import own_words, tr_noop

log = logging.getLogger(__name__)

INSTALL = tr_noop("Install Language...")
REMOVE = tr_noop("Remove {0}...")
TEMPLATE = tr_noop("Save Language Template...")
FILES = tr_noop("Language files (*.ts);;All files (*)")
FAILED = tr_noop("UVR was unable to finish this. Nothing was changed.\n\n{0}")
LEFT_OUT = tr_noop("Texts that didn't pass the check and stay in English: {0}")
SWITCH = tr_noop("{0} is installed. Would you like to switch to it now?")
REMOVE_ASK = tr_noop("Would you like to remove {0} from UVR?\n\nIf UVR is using it, UVR goes back to English.")
SAVED = tr_noop("The template is saved:\n\n{0}\n\nOpen it in Qt Linguist or a text editor. The note at the top of the "
                "file explains how to fill it in.")
NOT_SAVED = tr_noop("UVR could not save {0}.\n\n{1}\n\nPlease choose another location and try again.")
TEMPLATE_NAME = "UVR_language_template.ts"

_last_folder = ""       # where the last language file of this session came from


def _title(text: str, *values) -> str:
    """A menu entry as the title of its box: without the dots."""
    return own_words(text).format(*values).rstrip(".… ")


def _start_folder(place: QStandardPaths.StandardLocation) -> str:
    """The folder a file box opens on, its drive awake."""
    home = str(Path.home())
    return folder_wake.ready(_last_folder or QStandardPaths.writableLocation(place) or home, home)


def install_box(parent: QWidget | None, pack: language_packs.Pack) -> QMessageBox:
    """The warning before a pack is installed, in the language the user's system is set to. The first line is
    the language's name and the share of UVR it translates, which need no translation. Cancel is the default
    and the Escape button. ``install_button`` is the other one."""
    language, words = language_packs.notice()
    right_to_left = language in language_packs.RIGHT_TO_LEFT
    # the mark in front keeps this line on the right with the rest
    share = ("\u200f" if right_to_left else "") + f"{language_packs.language_name(pack.code)}, {pack.percent}%"
    box = QMessageBox(QMessageBox.Warning, words["title"], f"{share}\n\n{words['text']}", QMessageBox.NoButton, parent)
    box.setTextFormat(Qt.PlainText)
    box.install_button = box.addButton(words["install"], QMessageBox.AcceptRole)
    cancel = box.addButton(words["cancel"], QMessageBox.RejectRole)
    box.setDefaultButton(cancel)
    box.setEscapeButton(cancel)
    if right_to_left:
        box.setLayoutDirection(Qt.RightToLeft)
    return box


def _ask_to_install(parent: QWidget, pack: language_packs.Pack) -> bool:
    box = install_box(parent, pack)
    try:
        box.exec()
        return box.clickedButton() is box.install_button
    finally:
        box.deleteLater()


def install(parent: QWidget) -> tuple[str, language_packs.Pack] | None:
    """Choose a file, check it, warn, and keep it. (its ui_language value, the pack), or None."""
    global _last_folder
    title = _title(INSTALL)
    path, _ = QFileDialog.getOpenFileName(parent, title, _start_folder(QStandardPaths.DownloadLocation), own_words(FILES))
    if not path:
        return None
    _last_folder = os.path.dirname(path)
    try:
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            pack = language_packs.check_file(path)
        finally:
            QApplication.restoreOverrideCursor()
        if not _ask_to_install(parent, pack):
            return None
        return language_packs.install(pack), pack
    except language_packs.PackRefused as e:
        log.info("language file refused: %s", e)
        QMessageBox.warning(parent, title, e.shown())
    except (OSError, ValueError, KeyError) as e:        # the file, the packs folder, or UVR's own file of warnings
        log.warning("language file not installed: %s", type(e).__name__)
        QMessageBox.warning(parent, title, own_words(FAILED).format(e))
    return None


def ask_to_switch(parent: QWidget, pack: language_packs.Pack) -> bool:
    """Installed: use it now? With how many texts the check left out, when it did."""
    text = own_words(SWITCH).format(language_packs.language_name(pack.code))
    if pack.failed:
        text = f"{own_words(LEFT_OUT).format(pack.failed)}\n\n{text}"
    return QMessageBox.question(parent, _title(INSTALL), text, QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.Yes) == QMessageBox.Yes


def ask_to_remove(parent: QWidget, code: str) -> bool:
    name = language_packs.language_name(code)
    return QMessageBox.question(parent, _title(REMOVE, name), own_words(REMOVE_ASK).format(name),
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes


def remove(parent: QWidget, code: str) -> None:
    try:
        language_packs.remove(code)
    except OSError as e:
        QMessageBox.warning(parent, _title(REMOVE, language_packs.language_name(code)), own_words(FAILED).format(e))


def save_template(parent: QWidget) -> str | None:
    """UVR's template with its note, written where the user says. The file's path, or None."""
    title = _title(TEMPLATE)
    start = os.path.join(_start_folder(QStandardPaths.DocumentsLocation), TEMPLATE_NAME)
    path, _ = QFileDialog.getSaveFileName(parent, title, start, own_words(FILES))
    if not path:
        return None
    try:
        Path(path).write_text(language_packs.template_for_translators(), encoding="utf-8", newline="\n")
    except (OSError, ValueError) as e:
        QMessageBox.warning(parent, title, own_words(NOT_SAVED).format(path, e))
        return None
    QMessageBox.information(parent, title, own_words(SAVED).format(path))
    return path
