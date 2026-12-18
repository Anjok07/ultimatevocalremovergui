"""The notice at start on a Windows too old for DirectML: UVR works, but not on the graphics card."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QMessageBox, QWidget

from uvr6.ui.i18n import tr


def notice(parent: QWidget | None, release: str) -> tuple[QMessageBox, QCheckBox]:
    """The box, built and not yet shown, and the tick that stops it from coming back. ``release``: what
    uvr6.inference.device.old_windows answered."""
    box = QMessageBox(QMessageBox.Information, tr("Update Windows to Use Your Graphics Card"),
                      tr("Your version of Windows ({release}) is too old for UVR to use your graphics card.\n\n"
                         "UVR still works, but it runs on your processor (CPU), which is slower.\n\n"
                         "To use your graphics card, update to Windows 10 version 2004 or newer, or to Windows 11. "
                         "UVR looks for your card again every time you open it.").format(release=release),
                      QMessageBox.Ok, parent)
    box.setTextFormat(Qt.PlainText)
    never = QCheckBox(tr("Don't show this again"), box)      # the box owns it: a tick freed before its box ends UVR
    box.setCheckBox(never)
    return box, never
