"""Downloading the newest version from inside UVR6 (Check for Updates, when the update notice names a patch
for this build): a small window with a progress bar while the patch downloads, then Install Now.

uvr6.app_update downloads and checks the patch on a thread of its own. A stopped download picks up where it
stopped the next time. Install Now is the main window's: it starts the patch installer for this install and
closes UVR, and the installer's last page opens UVR again."""
from __future__ import annotations

import logging
import threading
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QTimer, QUrl, Qt, Signal, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLayout, QMessageBox, QPushButton, QVBoxLayout, QWidget

from uvr6 import app_update
from uvr6.ui import theme
from uvr6.ui.i18n import tr
from uvr6.ui.widgets.common import hint_label, title_label
from uvr6.ui.widgets.glide_progress import GlideProgressBar

log = logging.getLogger(__name__)

DIALOG_WIDTH = 480
BAR_RANGE = 1000
_RUNNING: set = set()       # a download lives here until its thread ends, whatever happens to its window
WAIT_FOR_OLD_MS = 150       # how often a new download looks whether the one before it has stopped


def megabytes(count) -> str:
    return f"{(count or 0) / (1024 * 1024):.1f}"


class PatchWorker(QObject):
    """Downloads and checks one patch on a thread of its own. ``failed`` carries what went wrong
    (connection, not_found, space, check, cancelled or other) and the message of the error.

    The thread is a plain daemon thread, not a QThread: a download stopped while its connection hangs
    can take up to the network timeout to notice, and UVR closed in that time must not wait for it or
    end in Qt's "QThread: Destroyed while thread is still running". What it leaves is a .part file that
    the next try picks up. The signals reach the window on its own thread (Qt queues them)."""

    progress = Signal(object)
    finished_ok = Signal(str)
    failed = Signal(str, str)
    ended = Signal()

    def __init__(self, offer, folder, download=None):
        super().__init__(None)
        from uvr6.inference.progress import CancelToken

        self.offer, self.folder = offer, folder
        self.download = download or app_update.download_patch
        self.cancel_token = CancelToken()
        self.thread = threading.Thread(target=self.run, name="uvr6-update-download", daemon=True)
        # let go of on the window's thread, after the signals sent before it: the object stays alive until
        # they are delivered
        self.ended.connect(self._on_ended)

    def start(self) -> None:
        _RUNNING.add(self)
        self.thread.start()

    def run(self) -> None:
        from uvr6.models import download as D

        try:
            path = self.download(self.offer, self.folder, cancel=self.cancel_token, progress=self.progress.emit)
            self.finished_ok.emit(str(path))
        except D.DownloadCancelled as e:
            self.failed.emit("cancelled", str(e))
        except D.DownloadNotFound as e:
            self.failed.emit("not_found", str(e))
        except D.DownloadConnectionError as e:
            self.failed.emit("connection", str(e))
        except D.DownloadNoSpace as e:
            self.failed.emit("space", str(e))
        except D.DownloadVerificationError as e:
            self.failed.emit("check", str(e))
        except Exception as e:  # noqa: BLE001 (any other failure is said in the window)
            log.warning("update download failed: %s: %s", type(e).__name__, e)
            self.failed.emit("other", f"{type(e).__name__}: {e}")
        finally:
            self.ended.emit()

    @Slot()
    def _on_ended(self) -> None:
        _RUNNING.discard(self)

    def stop(self) -> None:
        self.cancel_token.cancel()

    def is_running(self) -> bool:
        return self.thread.is_alive()


def failure_note(kind: str, size: int) -> str:
    """What the window says when the download stopped, in words for everyone."""
    if kind == "connection":
        return tr("The connection was lost before the download finished. Please check your internet connection "
                  "and press Try Again. It picks up where it stopped.")
    if kind == "not_found":
        return tr("The update could not be found online. Please open the download page to get it.")
    if kind == "space":
        return tr("There is not enough free space on the drive for the update ({size} MB). Please free up some "
                  "space and press Try Again.").format(size=megabytes(size))
    if kind == "check":
        return tr("The downloaded file did not match the update, so it was deleted. Please press Try Again.")
    return tr("The update could not be downloaded. Please press Try Again, or open the download page to get it.")


class UpdateDownloadDialog(QDialog):
    """The download of ``offer`` into ``folder``. ``install(path, offer)`` starts the patch and closes UVR
    (the main window's, it raises OSError when the patch can't be started). ``blocker()`` says why UVR
    can't close now, as (title, text), or None. ``page`` is the release's download page."""

    def __init__(self, offer, folder, page: str, install, blocker=None, parent: QWidget | None = None, download=None,
                 later=None, said=None):
        super().__init__(parent)
        self.offer, self.folder, self.page = offer, folder, page
        self.install = install
        # later(path, offer): the update waits for UVR's close (Later, or a download that finished behind the
        # window after Keep Working). said(text): a line on UVR's console
        self.later = later
        self.said = said
        self.blocker = blocker or (lambda: None)
        self._download = download
        self.worker: PatchWorker | None = None
        self.path = None
        self.state = "idle"                 # downloading, background (Keep Working), ready, failed, closed

        self.setWindowTitle(tr("Update UVR"))
        self.setModal(True)
        t = theme.current()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(t.margin, t.margin, t.margin, t.margin)
        layout.setSpacing(t.row_gap)
        self.heading = title_label("", translate=False)
        layout.addWidget(self.heading)
        self.note = hint_label("", translate=False)
        layout.addWidget(self.note)
        self.bar = GlideProgressBar()
        self.bar.setRange(0, BAR_RANGE)
        self.bar.setTextVisible(False)
        layout.addWidget(self.bar)
        self.status = hint_label("", translate=False)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.status)

        buttons = QHBoxLayout()
        buttons.setSpacing(t.panel_gap - 2)
        self.page_button = QPushButton(tr("Open Download Page"))
        self.page_button.clicked.connect(self.open_page)
        buttons.addWidget(self.page_button)
        buttons.addStretch(1)
        self.cancel_button = QPushButton(tr("Cancel"))
        self.cancel_button.clicked.connect(self.reject)
        self.close_button = QPushButton(tr("Close"))
        self.close_button.clicked.connect(self.reject)
        self.later_button = QPushButton(tr("Later"))
        self.later_button.clicked.connect(self.later_now)
        self.keep_button = QPushButton(tr("Keep Working"))
        self.keep_button.clicked.connect(self.keep_working)
        self.retry_button = QPushButton(tr("Try Again"))
        self.retry_button.setProperty("role", "primary")
        self.retry_button.clicked.connect(self.start)
        self.install_button = QPushButton(tr("Restart to Update"))
        self.install_button.setProperty("role", "primary")
        self.install_button.clicked.connect(self.install_now)
        for button in (self.cancel_button, self.keep_button, self.close_button, self.later_button, self.retry_button,
                       self.install_button):
            button.setAutoDefault(False)
            buttons.addWidget(button)
        self.page_button.setAutoDefault(False)
        layout.addLayout(buttons)
        # the least size is set by _fit_height, as in the Bring Over window: Qt's own least height leaves
        # out the extra lines of a wrapped text
        layout.setSizeConstraint(QLayout.SetNoConstraint)
        self._show_state("idle")

    # ------------------------------------------------------------------ the size
    def _fit_height(self) -> None:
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
            self._fit_height()
        return handled

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt name)
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self._fit_height()

    # ------------------------------------------------------------------ the states
    def _show_state(self, state: str, kind: str = "", message: str = "") -> None:
        self.state = state
        version = self.offer.version
        shown = {
            "idle": (self.cancel_button, self.keep_button),
            "downloading": (self.cancel_button, self.keep_button),
            "ready": (self.later_button, self.install_button),
            "failed": (self.page_button, self.close_button, self.retry_button),
        }.get(state, ())
        for button in (self.page_button, self.cancel_button, self.keep_button, self.close_button, self.later_button,
                       self.retry_button, self.install_button):
            button.setVisible(button in shown)
        if state in ("idle", "downloading"):
            self.heading.setText(tr("Downloading the Newest Version"))
            self.note.setText(tr("UVR {version} is downloading. Press Keep Working to hide this window and go on with "
                                 "what you were doing. If you cancel, it picks up where it stopped the next "
                                 "time.").format(version=version))
            self.status.setText(tr("{done} MB of {total} MB").format(done=megabytes(0), total=megabytes(self.offer.size)))
            self.bar.setVisible(True)
        elif state == "ready":
            self.heading.setText(tr("The Update Is Ready"))
            self.note.setText(tr("Restart to Update closes UVR, installs the update and opens UVR again. Your settings "
                                 "and models stay just as they are. Or press Later to keep working, and it installs "
                                 "when you close UVR."))
            self.status.setText(tr("{done} MB of {total} MB").format(done=megabytes(self.offer.size),
                                                                       total=megabytes(self.offer.size)))
            self.bar.set_progress(BAR_RANGE)
            self.install_button.setDefault(True)
            self.install_button.setFocus()
        elif state == "failed":
            self.heading.setText(tr("The Download Stopped"))
            self.note.setText(failure_note(kind, self.offer.size))
            self.status.setText(message)
            self.bar.setVisible(False)
            self.retry_button.setDefault(True)
            self.retry_button.setFocus()
        self._fit_height()

    # ------------------------------------------------------------------ the download
    def start(self) -> None:
        """Downloads the patch (again, after a failure: from where it stopped)."""
        if self.state == "downloading" or self.state == "closed":
            return
        self.bar.setValue(0)
        self._show_state("downloading")
        self._start_when_free()

    def _start_when_free(self) -> None:
        """A download stopped a moment ago may still be writing its last piece to the same file: the new
        one starts once it has let go."""
        if self.state not in ("downloading", "background") or self.worker is not None:
            return
        if any(old.is_running() for old in list(_RUNNING)):
            for old in list(_RUNNING):
                old.stop()
            QTimer.singleShot(WAIT_FOR_OLD_MS, self._start_when_free)
            return
        worker = PatchWorker(self.offer, self.folder, download=self._download)
        worker.progress.connect(self._on_progress)
        worker.finished_ok.connect(self._on_done)
        worker.failed.connect(self._on_failed)
        self.worker = worker
        worker.start()

    def keep_working(self) -> None:
        """Keep Working: the window goes away and the download goes on behind it. Once it is checked, the update
        waits for UVR's close (and Restart to Update in the Settings Guide). A failure is a line on the console."""
        if self.state != "downloading":
            return
        self.state = "background"
        self.hide()
        if self.said is not None:
            from uvr6.inference import messages

            self.said(messages.UPDATE_KEEP_WORKING_TEXT(self.offer.version))

    def show_again(self) -> None:
        """Check for Updates while the download goes on behind: the window comes back."""
        if self.state != "background":
            return
        self.state = "downloading"
        self.show()
        self.raise_()
        self.activateWindow()

    def _finish_behind(self) -> None:
        """A download that ended behind the window: the window is done with."""
        self.state = "closed"
        self.deleteLater()

    @Slot(object)
    def _on_progress(self, sample) -> None:
        if self.state not in ("downloading", "background") or self.sender() is not self.worker:
            return
        total = sample.bytes_total or self.offer.size
        done = min(int(sample.bytes_done or 0), total)
        self.bar.set_progress(BAR_RANGE * done / max(1, total))
        self.status.setText(tr("{done} MB of {total} MB").format(done=megabytes(done), total=megabytes(total)))

    @Slot(str)
    def _on_done(self, path: str) -> None:
        if self.sender() is not self.worker:
            return
        self.worker = None
        self.path = path
        log.info("update downloaded and checked: %s", path)
        if self.state == "downloading":
            self._show_state("ready")
        elif self.state == "background":
            if self.later is not None:
                self.later(path, self.offer)
            self._finish_behind()

    @Slot(str, str)
    def _on_failed(self, kind: str, message: str) -> None:
        if self.sender() is not self.worker:
            return
        self.worker = None
        if self.state == "background":
            if kind != "cancelled" and self.said is not None:
                from uvr6.inference import messages

                log.info("update download stopped behind the window (%s): %s", kind, message)
                self.said(messages.UPDATE_DOWNLOAD_FAILED_TEXT(self.offer.version))
            self._finish_behind()
            return
        if kind == "cancelled" or self.state != "downloading":
            return
        log.info("update download stopped (%s): %s", kind, message)
        # the downloader's own words for a missing file speak of models: the note says it for the update
        self._show_state("failed", kind, "" if kind == "not_found" else message)

    # ------------------------------------------------------------------ the buttons
    def open_page(self) -> None:
        QDesktopServices.openUrl(QUrl(self.page))
        self.reject()

    def later_now(self) -> None:
        """Later: the update installs when UVR closes, and the Settings Guide offers Restart to Update."""
        if self.state == "ready" and self.path and self.later is not None:
            self.later(self.path, self.offer)
        self.reject()

    def install_now(self) -> None:
        """Restart to Update: UVR closes, the update installs and UVR opens again (``install``)."""
        if self.state != "ready" or not self.path:
            return
        title = tr("Update UVR")
        blocked = self.blocker()
        if blocked:
            # the patch installer needs UVR closed, so whatever keeps UVR open is said now, before it starts
            QMessageBox.information(self, blocked[0], blocked[1] + "\n\n" + tr("Then press Restart to Update."))
            return
        try:
            self.install(self.path, self.offer)
        except OSError as e:
            log.warning("the update could not be started: %s", e)
            if not self.path or not Path(self.path).is_file():
                self.path = None
                self._show_state("failed", "check", str(e))       # deleted as changed: Try Again downloads it again
                return
            QMessageBox.warning(self, title, tr("UVR could not start the update.\n\n{error}\n\nPlease open the download "
                                                "page to get it.").format(error=e))
            return
        self.state = "closed"
        self.accept()

    def reject(self) -> None:
        """Cancel, Later, Close and the window's own close: a download going on stops, and what it got so far
        stays for the next time."""
        if self.worker is not None:
            self.worker.stop()
            self.worker = None
        self.state = "closed"
        super().reject()
