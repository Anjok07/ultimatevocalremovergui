"""Saving the logs as one file (Save Logs for Support), and the question UVR asks at the start that
follows a crash. uvr6.support_logs writes the file, uvr6.crash_notice knows whether there was a crash."""
from __future__ import annotations

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QCheckBox, QFileDialog, QMessageBox, QWidget

from uvr6 import constants as c
from uvr6 import support_logs
from uvr6.ui.i18n import tr


def save_logs(parent: QWidget, logs_dir, offer_page: bool = False, settings_file=None) -> str | None:
    """Ask where, write the zip, say where it is. Returns the file's path, or None when nothing was
    saved. With ``offer_page`` the closing message can also open the page a problem is reported on."""
    title = tr("Save Logs for Support")
    start = support_logs.default_folder() / support_logs.file_name()
    path, _ = QFileDialog.getSaveFileName(parent, title, str(start), tr("Zip files (*.zip)"))
    if not path:
        return None
    try:
        support_logs.write_zip(logs_dir, path, settings_file=settings_file)
    except OSError as e:
        QMessageBox.warning(parent, title, tr("UVR could not save {0}.\n\n{1}\n\nPlease choose another location and try again.").format(path, e))
        return None
    text = tr("Your logs are saved! Send this file when you report a problem:\n\n{0}").format(path)
    if not offer_page:
        QMessageBox.information(parent, title, text)
        return path
    box = QMessageBox(QMessageBox.Information, title, text, QMessageBox.NoButton, parent)
    page = box.addButton(tr("Report a Problem..."), QMessageBox.ActionRole)
    box.addButton(QMessageBox.Ok)
    box.exec()
    if box.clickedButton() is page:
        QDesktopServices.openUrl(QUrl(c.ISSUE_LINK))
    return path


def crash_question(parent: QWidget) -> tuple[QMessageBox, QCheckBox]:
    """The question of the start after a crash, built and not yet shown: Save Report or Not Now, and a
    box that stops UVR asking."""
    box = QMessageBox(QMessageBox.Information, tr("UVR Closed Unexpectedly"),
                      tr("UVR closed unexpectedly the last time it was open.\n\nWould you like to save a report? "
                         "You can send it when you report the problem, and it helps get it fixed."),
                      QMessageBox.NoButton, parent)
    save = box.addButton(tr("Save Report"), QMessageBox.AcceptRole)
    later = box.addButton(tr("Not Now"), QMessageBox.RejectRole)
    box.setDefaultButton(save)
    box.setEscapeButton(later)
    never = QCheckBox(tr("Don't ask again"), box)      # the box owns it: a tick freed before its box ends UVR
    box.setCheckBox(never)
    box.save_button = save
    return box, never
