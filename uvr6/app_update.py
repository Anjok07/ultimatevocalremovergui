"""Downloading the newest patch from inside UVR6 and starting it, on Windows, the way UVR5 did.

UVR5 read the newest version from its notice, downloaded the patch from its update repository into its
own folder and started it. UVR6 does the same, with these rules:

- The build is known. The full installer writes it to gpu_build.txt beside UVR.exe (cu126 the regular
  build, cu128 the RTX 50 series, amd AMD Radeon, directml DirectML), the same word every patch
  installer checks before it changes anything. Only the patch of the same build is ever offered.
- The update notice names each build's patch: its link on one of UVR's own GitHub releases, its
  SHA-256 and its size. The patch is downloaded into the user data folder (temp/updates), resumed when
  it stopped, and kept only when its size and SHA-256 match.
- Nothing starts without the user's yes, and the patch installer is what changes the files. It shows
  its own window, refuses a folder that holds no UVR6 and a build that is not its own, and its last
  page starts UVR6 again.

The notice's entry for Windows, with the patches (uvr6/update_check.py reads the rest):

    "windows": {"version": "v6.0.3",
                "page": "https://github.com/Anjok07/ultimatevocalremovergui/releases/tag/v6.0.3",
                "patch_from": "v6.0.0",
                "patches": {"cu126": {"url": "https://github.com/Anjok07/ultimatevocalremovergui/releases/download/v6.0.3/UVR_v6.0.3_patch.exe",
                                      "sha256": "67a5...", "size": 121514408},
                            "cu128": {...}, "amd": {...}, "directml": {...}}}

``patch_from`` (optional) is the oldest version the patches can update. An older install is offered
the download page, as is the dev build, a build the notice has no patch for, Mac and Linux.

Nothing in this module touches Qt.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from uvr6 import constants as c
from uvr6.update_check import parse_version

log = logging.getLogger(__name__)

BUILD_FILE = "gpu_build.txt"
# each build, as gpu_build.txt names it, and the part of its release file names that says which it is
BUILDS = {"cu126": "", "cu128": "_RTX50", "amd": "_AMD", "directml": "_DirectML"}
PATCH_LARGEST = 1024 * 1024 * 1024      # a patch is about 120 MB: a notice that names more is not believed
DOWNLOADS = ("temp", "updates")         # in the user data folder
_HEX = re.compile(r"^[0-9a-fA-F]{64}$")
_TAG = re.compile(r"^[A-Za-z0-9._-]{1,60}$")
_FILE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.exe$")
_FILE_VERSION = re.compile(r"^UVR_v(\d{1,4}\.\d{1,4}(?:\.\d{1,4}){0,2})", re.I)
# where Windows keeps the record of the install (the AppId of the installers in WindowsInstallerExe)
UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\{744FA7A0-2DC3-4C20-96A6-211B09B8E5DC}_is1"


def patch_link(version: str, build: str) -> str:
    """The one link a build's patch of ``version`` can have: the file the installer tool names, on the
    release of that very version."""
    return f"{c.UVR_GITHUB_LINK}/releases/download/{version}/UVR_{version}{BUILDS[build]}_patch.exe"


@dataclass(frozen=True)
class PatchOffer:
    """The patch of this build that the update notice offers."""

    version: str        # as the notice writes it, "v6.0.3"
    build: str          # cu126, cu128, amd or directml
    url: str            # a file of one of UVR's own GitHub releases
    sha256: str         # lower case
    size: int           # bytes

    @property
    def file_name(self) -> str:
        return self.url.rsplit("/", 1)[-1]


def install_folder() -> Path | None:
    """The folder of the installed UVR.exe. None for the dev build, which is updated by its own tree."""
    if not getattr(sys, "frozen", False):
        return None
    return Path(sys.executable).resolve().parent


def installed_build(folder) -> str:
    """The build of the install in ``folder`` as gpu_build.txt names it, "" when it can't be told."""
    if folder is None:
        return ""
    try:
        text = (Path(folder) / BUILD_FILE).read_text(encoding="ascii", errors="replace").strip().lower()
    except (OSError, ValueError):
        return ""
    return text if text in BUILDS else ""


def release_link_ok(url) -> bool:
    """A link to a file of one of UVR's own GitHub releases, and nothing else."""
    if not isinstance(url, str) or len(url) > 300:
        return False
    prefix = c.UVR_GITHUB_LINK + "/releases/download/"
    if not url.startswith(prefix):
        return False
    parts = url[len(prefix):].split("/")
    return (len(parts) == 2 and parts[0] not in (".", "..") and _TAG.match(parts[0]) is not None
            and _FILE.match(parts[1]) is not None)


def read_patch(entry, version: str, build: str, current: str) -> PatchOffer | None:
    """The patch an entry of the notice offers this build, or None (then the download page is offered).
    Anything that can't be read whole and believed offers nothing."""
    if not build or not isinstance(entry, dict):
        return None
    if "patch_from" in entry:
        oldest, running = parse_version(entry.get("patch_from")), parse_version(current)
        if oldest is None or running is None or running < oldest:
            return None
    patches = entry.get("patches")
    patch = patches.get(build) if isinstance(patches, dict) else None
    if not isinstance(patch, dict):
        return None
    url, sha, size = patch.get("url"), patch.get("sha256"), patch.get("size")
    version = str(version).strip()
    if build not in BUILDS or not version.startswith("v") or _TAG.match(version) is None:
        return None
    # only this version's own patch for this build: never another release's file, an older patch or a
    # full installer, whatever the notice says
    if not release_link_ok(url) or url != patch_link(version, build):
        return None
    if not isinstance(sha, str) or _HEX.match(sha.strip()) is None:
        return None
    if type(size) is not int or not 0 < size <= PATCH_LARGEST:
        return None
    return PatchOffer(version=version, build=build, url=url, sha256=sha.strip().lower(), size=size)


def downloads_folder(user_data_dir) -> Path:
    return Path(user_data_dir).joinpath(*DOWNLOADS)


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_patch(offer: PatchOffer, folder, cancel=None, progress=None) -> Path:
    """The patch in ``folder``: downloaded, or resumed from what an earlier try left, then checked. A file
    already there that passes the checks is used as it is. Raises the errors of uvr6.models.download."""
    from uvr6.models import download as D

    folder = Path(folder)
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise D.DownloadError(str(e)) from e
    dest = folder / offer.file_name
    if dest.is_file():
        try:
            if dest.stat().st_size == offer.size and file_sha256(dest) == offer.sha256:
                if progress is not None:
                    progress(D.DownloadProgress(offer.file_name, offer.size, offer.size, 0.0, 0.0))
                return dest
            dest.unlink()
        except OSError as e:
            raise D.DownloadError(str(e)) from e
    return D.download_file(offer.url, dest, cancel=cancel, progress=progress, expected_size=offer.size,
                           checksum=("sha256", offer.sha256))


def clean_downloads(folder, current: str) -> None:
    """Removes the patches of this version and older (installed by now) from the downloads folder, and
    anything there that is not a patch. A newer patch, or part of one, stays for the next try."""
    folder = Path(folder)
    if not folder.is_dir():
        return
    running = parse_version(current)
    for path in folder.iterdir():
        found = _FILE_VERSION.match(path.name)
        version = parse_version(found.group(1)) if found else None
        if version is not None and running is not None and version > running:
            continue
        try:
            if path.is_file():
                path.unlink()
        except OSError:
            pass


def folder_writable(folder) -> bool:
    """Whether this user can write in ``folder`` (an install for every user, in Program Files, is not)."""
    probe = Path(folder) / ".uvr6_write_check"
    try:
        with open(probe, "wb") as f:
            f.write(b"1")
        probe.unlink()
        return True
    except OSError:
        return False


def _same_folder(a, b) -> bool:
    try:
        return os.path.normcase(os.path.abspath(str(a))).rstrip("\\/") == os.path.normcase(os.path.abspath(str(b))).rstrip("\\/")
    except (TypeError, ValueError):
        return False


def install_record(folder) -> str:
    """How Windows has this install on record: "machine" (installed for every user), "user" (for this
    user only) or "" when no record names ``folder``."""
    if sys.platform != "win32":
        return ""
    import winreg

    for hive, kind in ((winreg.HKEY_CURRENT_USER, "user"), (winreg.HKEY_LOCAL_MACHINE, "machine")):
        for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
            try:
                with winreg.OpenKey(hive, UNINSTALL_KEY, 0, winreg.KEY_READ | view) as key:
                    location, _ = winreg.QueryValueEx(key, "InstallLocation")
            except OSError:
                continue
            if isinstance(location, str) and location.strip() and _same_folder(location.strip(), folder):
                return kind
    return ""


SILENT = ("/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/SP-")
# Restart to Update: the patch shows only its progress (no questions, and no Cancel once it copies) and opens
# UVR again when it is done, through its [Run] entry for /RELAUNCH=1 (patches from v6.0.3 on)
RESTART = ("/SILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/SP-", "/RELAUNCH=1")


def patch_command(patch, folder, record=None, silent: bool = False, log_file=None,
                  relaunch: bool = False) -> tuple[list[str], bool]:
    """The patch installer told to update ``folder`` (this very install) the way it was installed, and
    whether it must be started with administrator rights: an install on record for every user, or a
    folder this user can't write in (an install made with Run as administrator in Program Files).
    ``silent``: no window at all (an update installed as UVR closes, Update UVR Automatically). The
    patch then does not open UVR again either. ``relaunch``: Restart to Update, the patch shows its progress
    only and opens UVR again when it is done. Both write what they did to ``log_file``."""
    record = install_record(folder) if record is None else record
    command = [str(patch), f"/DIR={Path(folder)}", "/ALLUSERS" if record == "machine" else "/CURRENTUSER"]
    if relaunch:
        command += list(RESTART)
    elif silent:
        command += list(SILENT)
    if (silent or relaunch) and log_file:
        command.append(f"/LOG={Path(log_file)}")
    return command, record == "machine" or not folder_writable(folder)


def needs_rights(folder) -> bool:
    """Whether a patch for the install in ``folder`` must ask for administrator rights."""
    return patch_command("patch.exe", folder)[1]


class PatchStartError(OSError):
    """The patch could not be started. str() is fit for the window."""


def check_patch(patch, offer) -> None:
    """The downloaded patch is still the one the notice named, read again right before it starts: a file
    changed while it waited is deleted and never started."""
    from uvr6.translate import tr

    patch = Path(patch)
    try:
        good = patch.stat().st_size == offer.size and file_sha256(patch) == offer.sha256
    except OSError as e:
        raise PatchStartError(str(e)) from e
    if not good:
        try:
            patch.unlink()
        except OSError:
            pass
        raise PatchStartError(tr("The downloaded update changed after it was checked, so it was deleted. "
                                 "Please download it again."))


def _start_elevated(command, cwd) -> None:
    """Starts the patch with administrator rights through Windows' own prompt. Declining the prompt is
    an error, so UVR stays open."""
    import ctypes

    from uvr6.translate import tr

    params = subprocess.list2cmdline(command[1:])
    code = ctypes.windll.shell32.ShellExecuteW(None, "runas", command[0], params, str(cwd), 1)   # SW_SHOWNORMAL
    if code <= 32:
        if code == 5:         # SE_ERR_ACCESSDENIED: the prompt was declined
            raise PatchStartError(tr("The update needs administrator rights, and Windows did not give them."))
        raise PatchStartError(tr("Windows could not start the update (error {code}).").format(code=code))


def start_patch(patch, folder, offer=None, silent: bool = False, log_file=None, relaunch: bool = False) -> None:
    """Starts the patch installer in its own window (``silent``: with none), checked again first when
    ``offer`` is given. Raises OSError (PatchStartError) when it can't be started, and UVR stays open. A
    silent patch never asks for administrator rights: nobody would be there to see the prompt."""
    from uvr6.platform import subprocess_no_window_flags

    patch = Path(patch)
    if not patch.is_file():
        raise FileNotFoundError(str(patch))
    if offer is not None:
        check_patch(patch, offer)
    command, elevate = patch_command(patch, folder, silent=silent, log_file=log_file, relaunch=relaunch)
    if elevate and (silent or relaunch):
        raise PatchStartError("a silent update can't ask for administrator rights")
    if elevate and sys.platform == "win32":
        _start_elevated(command, patch.parent)
        return
    subprocess.Popen(command, cwd=str(patch.parent), close_fds=True,
                     creationflags=subprocess_no_window_flags() | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))


# ------------------------------------------------------------------ installed as UVR closes
# Update UVR Automatically: the patch downloaded in the background waits here and is started, silently,
# once UVR's window has closed and its threads have ended (uvr6.app.main). Nothing is installed while UVR
# is open, so a run is never interrupted. A restart of UVR and Install Now take it off again.
_AT_CLOSE = None
_RELAUNCH = False                       # Restart to Update: UVR opens again once the patch is done
RUNNING_MUTEX = "UVR6_Running"          # held by UVR while it runs, for the installers (AppMutex)
_MUTEX = None


def hold_running_mutex() -> None:
    """UVR says it is running with a named mutex for as long as it runs (Windows), so an installer can see
    it. Never raises."""
    global _MUTEX
    if sys.platform != "win32" or _MUTEX:
        return
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        kernel32.CreateMutexW.restype = wintypes.HANDLE
        kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        _MUTEX = kernel32.CreateMutexW(None, False, RUNNING_MUTEX) or None
    except Exception as e:  # noqa: BLE001
        log.info("the running mutex could not be made: %s", e)


def release_running_mutex() -> None:
    global _MUTEX
    handle, _MUTEX = _MUTEX, None
    if handle and sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        ctypes.windll.kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        ctypes.windll.kernel32.CloseHandle(handle)


def install_at_close(patch, offer, relaunch: bool = False) -> None:
    """The patch waits for UVR's close. ``relaunch``: Restart to Update, UVR opens again when it is done."""
    global _AT_CLOSE, _RELAUNCH
    _AT_CLOSE = (Path(patch), offer)
    _RELAUNCH = bool(relaunch)


def cancel_install_at_close() -> None:
    global _AT_CLOSE, _RELAUNCH
    _AT_CLOSE = None
    _RELAUNCH = False


def relaunch_at_close() -> bool:
    """Whether the waiting patch opens UVR again (Restart to Update)."""
    return _AT_CLOSE is not None and _RELAUNCH


def pending_at_close():
    """(patch, offer) waiting for UVR to close, or None."""
    return _AT_CLOSE


APP_EXES = ("uvr.exe", "uvr_cli.exe")    # what the patch replaces and what would hold it up
OTHERS_WAIT_S = 8.0                     # UVR's own short helpers (the splash, the console host) end in this time


def _running_images() -> list[tuple[int, str]]:
    """(pid, full path of the program) of every process this user can look at. Windows only."""
    import ctypes
    from ctypes import wintypes

    psapi, kernel32 = ctypes.windll.psapi, ctypes.windll.kernel32
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                    ctypes.POINTER(wintypes.DWORD)]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    count = 4096
    while True:
        pids = (wintypes.DWORD * count)()
        used = wintypes.DWORD()
        if not psapi.EnumProcesses(pids, ctypes.sizeof(pids), ctypes.byref(used)):
            raise OSError("the running programs could not be listed")
        if used.value < ctypes.sizeof(pids):
            break
        count *= 2
    found = []
    for pid in pids[:used.value // ctypes.sizeof(wintypes.DWORD)]:
        handle = kernel32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            continue
        try:
            size = wintypes.DWORD(1024)
            buf = ctypes.create_unicode_buffer(1024)
            if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                found.append((int(pid), buf.value))
        finally:
            kernel32.CloseHandle(handle)
    return found


def other_copies(folder, own_pid: int | None = None) -> list[int]:
    """The pids of UVR.exe and UVR_CLI.exe started from ``folder`` other than this process: another UVR
    window, a command line run. The silent patch would try to close them, and one that refuses (a run going
    on) makes the installer stop half way, so the patch never starts while one is there."""
    own = os.getpid() if own_pid is None else own_pid
    try:
        where = os.path.normcase(str(Path(folder).resolve()))
    except OSError:
        return []
    others = []
    for pid, image in _running_images():
        if pid == own or Path(image).name.lower() not in APP_EXES:
            continue
        if os.path.normcase(str(Path(image).parent)) == where:
            others.append(pid)
    return others


def run_install_at_close(wait_s: float = OTHERS_WAIT_S, log_file=None) -> bool:
    """Starts the waiting patch with no window, for this install. True when it started. Never raises: a
    patch that can't start stays downloaded, and the next start offers it again. Another UVR or a command
    line run of this install still running: nothing is installed (it waits for the next close)."""
    global _AT_CLOSE, _RELAUNCH
    waiting, _AT_CLOSE = _AT_CLOSE, None
    relaunch, _RELAUNCH = _RELAUNCH, False
    if waiting is None:
        return False
    folder = install_folder()
    if folder is None:
        return False
    patch, offer = waiting
    if sys.platform == "win32":
        import time

        try:
            end = time.monotonic() + wait_s
            others = other_copies(folder)
            while others and time.monotonic() < end:
                time.sleep(0.25)
                others = other_copies(folder)
        except Exception as e:  # noqa: BLE001 (when in doubt, install nothing)
            log.warning("the update was not installed as UVR closed: the running programs could not be checked (%s)", e)
            return False
        if others:
            log.info("the update waits: another UVR of this install is still running (%s)", others)
            return False
    release_running_mutex()             # this UVR is ending: the installer must not wait for it
    try:
        if relaunch:
            start_patch(patch, folder, offer, relaunch=True, log_file=log_file)
        else:
            start_patch(patch, folder, offer, silent=True, log_file=log_file)
    except Exception as e:  # noqa: BLE001 (UVR is closing: a log line, never an error box)
        log.warning("the update could not be installed as UVR closed: %s", e)
        return False
    log.info("update %s started as UVR closed%s", offer.version, ", UVR opens again after it" if relaunch else "")
    return True


__all__ = ["PatchOffer", "BUILDS", "install_folder", "installed_build", "release_link_ok", "read_patch",
           "downloads_folder", "download_patch", "clean_downloads", "patch_command", "start_patch", "file_sha256",
           "patch_link", "install_record", "check_patch", "PatchStartError", "needs_rights", "install_at_close",
           "cancel_install_at_close", "pending_at_close", "relaunch_at_close", "run_install_at_close", "other_copies",
           "hold_running_mutex", "release_running_mutex"]
