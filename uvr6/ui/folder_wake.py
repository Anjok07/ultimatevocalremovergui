"""A folder on a sleeping drive is woken before Windows' own file box opens on it.

The file box is Windows' own, opened on the window's thread, and it waits there until the disk answers.
When the last folder is on a hard disk that Windows has turned off after a time without use, the box takes
seconds to open and the window stands as Not Responding meanwhile. A disk cannot be made to start faster.
What this module does:

``nudge(folder)``  starts the drive in the background, with no wait. The main window does this when it
                   becomes the active window, so the disk is usually turning by the time a Select button is
                   clicked.
``ready(folder)``  is asked right before a file box opens. A drive that is awake answers at once and nothing
                   is seen. A drive that sleeps is waited for with the busy pointer while the window keeps
                   drawing and answering Windows, so it never stands as Not Responding. Clicks and keys in
                   that wait are dropped, never kept for later. A drive or a share that has not answered in
                   ``MOST_S`` is not waited for: the box then opens where Windows puts it.

A listing kept in memory answers while the disk sleeps, so the drive is really read: 64 KB of one file of the
folder, past Windows' file cache. Nothing is ever written. The file is an audio file where there is one, never an
installer or an archive (``_rank``). A drive that took a second or more to answer is written in the log with its
drive letter, so a report of a file box that froze the PC shows whether a drive was asleep.

Off on the offscreen platform, and with ``UVR6_FOLDER_WAKE=off``.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import time

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QApplication

QUICK_S = 0.12          # an awake drive has answered by now: nothing is shown
MOST_S = 20.0           # a drive or a share that has not answered by now is not waited for
NUDGE_EVERY_S = 60.0    # the same folder is not started more often than this
LOOK_AT = 48            # the folder's first entries, among which a file to read is picked
CLOUD_ONLY = 0x1000 | 0x40000 | 0x400000    # offline, recall on open, recall on data access
WAKE_BYTES = 65536      # one read of the drive itself
SLOW_S = 1.0            # a drive slower than this to answer is written in the log (a sleeping disk, a share)
# installers, archives and disk images: an antivirus opens them up and reads them whole when they are opened,
# which can keep the disk and the processor busy for many seconds. Never the file that is read.
PACKED = frozenset((".exe", ".msi", ".msix", ".msixbundle", ".appx", ".appxbundle", ".dll", ".sys", ".scr", ".com",
                    ".cab", ".zip", ".7z", ".rar", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".zst", ".lzh", ".arj",
                    ".jar", ".apk", ".iso", ".img", ".vhd", ".vhdx", ".vmdk", ".dmg", ".pkg", ".wim", ".esd"))

log = logging.getLogger(__name__)

_enabled: "bool | None" = None      # None: by the platform, True or False overrides it
_under_way: set[str] = set()        # folders whose drive is being read now
_nudged: dict[str, float] = {}      # when each folder was last started (monotonic)
_lock = threading.Lock()


def active() -> bool:
    if os.environ.get("UVR6_FOLDER_WAKE", "").strip().lower() == "off":
        return False
    if _enabled is not None:
        return _enabled
    return QApplication.instance() is not None and QApplication.platformName() != "offscreen"


def _audio_kinds() -> frozenset:
    try:
        from uvr6.inference.job import INPUT_EXT

        return frozenset(INPUT_EXT)
    except Exception:       # noqa: BLE001
        return frozenset((".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".aif", ".aiff", ".wma"))


def _rank(name: str, size: int, audio: frozenset):
    """How fit a file is to be read, the lowest first. None: never read. An audio file before any other, and of
    each the smallest that fills one read: a large file can be an installer or an archive, which an antivirus
    reads whole when it is opened."""
    kind = os.path.splitext(name)[1].lower()
    if size <= 0 or kind in PACKED:
        return None
    return (0 if kind in audio else 1, 0 if size >= WAKE_BYTES else 1, size if size >= WAKE_BYTES else -size)


def _a_file_of(folder: str) -> str:
    """One file to read among the folder's first entries, or among those of a folder above it (see ``_rank``)."""
    audio = _audio_kinds()
    place = folder
    for _up in range(4):
        best, rank = "", None
        try:
            with os.scandir(place) as entries:
                for count, entry in enumerate(entries):
                    if count >= LOOK_AT:
                        break
                    try:
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        told = entry.stat(follow_symlinks=False)
                        if getattr(told, "st_file_attributes", 0) & CLOUD_ONLY:
                            continue            # kept online only (OneDrive): a read would fetch it
                        fit = _rank(entry.name, told.st_size, audio)
                        if fit is not None and (rank is None or fit < rank):
                            best, rank = entry.path, fit
                    except OSError:
                        continue
        except OSError:
            return ""
        if best:
            return best
        above = os.path.dirname(place.rstrip("\\/"))
        if not above or above == place:
            return ""
        place = above
    return ""


def _read_past_the_cache(path: str) -> None:
    """Read 64 KB of ``path`` from the drive itself (Windows, FILE_FLAG_NO_BUFFERING). Read only."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                                   wintypes.DWORD, wintypes.HANDLE]
    kernel.VirtualAlloc.restype = ctypes.c_void_p
    kernel.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
    kernel.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
    kernel.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    size = 65536
    # GENERIC_READ, shared with every reader and writer, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING
    handle = kernel.CreateFileW(path, 0x80000000, 0x1 | 0x2 | 0x4, None, 3, 0x20000000, None)
    if handle is None or handle == wintypes.HANDLE(-1).value:
        return
    try:
        block = kernel.VirtualAlloc(None, size, 0x1000 | 0x2000, 0x04)     # whole pages: as the read needs them
        if not block:
            return
        try:
            got = wintypes.DWORD(0)
            kernel.ReadFile(handle, block, size, ctypes.byref(got), None)
        finally:
            kernel.VirtualFree(block, 0, 0x8000)
    finally:
        kernel.CloseHandle(handle)


def touch(folder: str) -> bool:
    """Whether ``folder`` is there, asked of the drive itself. Blocks for as long as the drive takes."""
    if not os.path.isdir(folder):
        return False
    if sys.platform == "win32":
        try:
            path = _a_file_of(folder)
            if path:
                _read_past_the_cache(path)
        except Exception:       # noqa: BLE001  a courtesy: it must never stand in a file box's way
            pass
    return True


def _start(folder: str) -> "threading.Event | None":
    """Read the folder's drive on a thread of its own. None when one is at it already."""
    with _lock:
        if folder in _under_way:
            return None
        _under_way.add(folder)
        _nudged[folder] = time.monotonic()
    done = threading.Event()

    def work() -> None:
        began = time.monotonic()
        try:
            touch(folder)
        except Exception:       # noqa: BLE001
            pass
        finally:
            took = time.monotonic() - began
            if took >= SLOW_S:
                log.info("the drive %s took %.1f s to answer", drive_of(folder), took)
            with _lock:
                _under_way.discard(folder)
            done.set()

    threading.Thread(target=work, name="uvr6-folder-wake", daemon=True).start()
    return done


def nudge(folder) -> None:
    """Start the drive under ``folder`` in the background. Never waits."""
    folder = str(folder or "")
    if not folder or not active():
        return
    with _lock:
        last = _nudged.get(folder)
    if last is not None and time.monotonic() - last < NUDGE_EVERY_S:
        return
    _start(folder)


class _Hold(QObject):
    """While a drive is waited for, clicks, keys, the wheel and a close are dropped: none is kept for later,
    so nothing happens behind the file box that opens next."""

    DROPPED = (QEvent.MouseButtonPress, QEvent.MouseButtonRelease, QEvent.MouseButtonDblClick, QEvent.Wheel,
               QEvent.KeyPress, QEvent.KeyRelease, QEvent.Shortcut, QEvent.ShortcutOverride, QEvent.ContextMenu,
               QEvent.TouchBegin, QEvent.TouchUpdate, QEvent.TouchEnd, QEvent.Drop, QEvent.DragEnter)

    def __init__(self, done: "threading.Event", end: float):
        super().__init__()
        self._done, self._end = done, end
        self._modal = QApplication.activeModalWidget()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        kind = event.type()
        if kind != QEvent.Close and kind not in self.DROPPED:
            return False
        if self._done.is_set() or time.monotonic() > self._end or QApplication.activeModalWidget() is not self._modal:
            # the wait is over, or a box of UVR's own came up meanwhile (a run that failed, a question about a
            # file): it runs inside this wait and must be answered before the wait can end
            return False
        if kind == QEvent.Close:
            if not event.spontaneous():
                return False        # UVR6 itself closes a window, or Windows ends the session: never refused
            event.ignore()
        return True


def ready(folder, fallback: str = "") -> str:
    """The folder a file box may open on now: ``folder`` once its drive has answered, ``fallback`` when it
    never did. Called on the window's thread right before the box opens."""
    folder = str(folder or "")
    if not folder or not active():
        return folder
    done = _start(folder)
    if done is None:                    # a nudge is at it: wait for the drive with a watcher thread
        done = threading.Event()

        def watch() -> None:
            end = time.monotonic() + MOST_S + 1.0
            while time.monotonic() < end:
                with _lock:
                    if folder not in _under_way:
                        break
                time.sleep(0.01)
            done.set()

        threading.Thread(target=watch, name="uvr6-folder-wake-watch", daemon=True).start()
    if done.wait(QUICK_S):
        return folder
    app = QApplication.instance()
    if app is None:
        return folder if done.wait(MOST_S) else fallback
    end = time.monotonic() + MOST_S
    hold = _Hold(done, end)
    app.installEventFilter(hold)
    app.setOverrideCursor(Qt.BusyCursor)
    began = time.monotonic()
    try:
        while not done.is_set() and time.monotonic() < end:
            app.processEvents()
            done.wait(0.012)
    finally:
        app.restoreOverrideCursor()
        app.removeEventFilter(hold)
    if done.is_set():
        log.info("a file box waited %.1f s for the drive %s", time.monotonic() - began, drive_of(folder))
        return folder
    log.info("the drive %s did not answer in %.0f s: the file box opens elsewhere", drive_of(folder), MOST_S)
    return fallback


def drive_of(folder: str) -> str:
    """The drive letter or the share of ``folder`` (no folder names in the log)."""
    try:
        return os.path.splitdrive(os.path.abspath(folder))[0] or "?"
    except (OSError, ValueError):
        return "?"
