"""Add UVR to the command line: the folder of UVR_CLI.exe on the user's PATH.

The command line tool is meant to be usable like FFmpeg or SoX: type ``UVR_CLI`` in any
command window, or call it from a script or a server. This module puts the application folder on
the user's own PATH (``HKEY_CURRENT_USER\\Environment``, no admin rights needed) and takes it off
again, then tells Windows the environment changed (WM_SETTINGCHANGE), so command windows opened
afterwards see it.

Three places change it, and they share one record of the user's choice in the registry:

    the full installers   a check box on the Additional Tasks page, off by default
    the Settings Guide    the same choice on the General page, at any time
    a patch installer     keeps the entry right when the choice is on (the folder still there,
                          still pointing at this install), never adds it when the choice is off

The record is ``HKEY_CURRENT_USER\\Software\\Ultimate Vocal Remover 6``: ``CommandLineOnPath``
(1 on, 0 off) and ``CommandLineFolder`` (the folder that was put on the PATH, so a later install
in another folder can take the old one off). The installers write the same two values.

Nothing here starts a process (no ``setx``, no ``reg.exe``): the registry is written through
winreg, and the broadcast is a SendMessageTimeout call. No command window can show.

Only Windows, and only the installed application (UVR_CLI.exe beside UVR.exe). Running from the
source tree there is no UVR_CLI.exe to put on the PATH, and the option is not shown.
"""
from __future__ import annotations

import os
import sys
import threading

from uvr6.constants import IS_WINDOWS

CLI_EXE = "UVR_CLI.exe"
REG_KEY = r"Software\Ultimate Vocal Remover 6"
REG_ON = "CommandLineOnPath"
REG_FOLDER = "CommandLineFolder"
ENV_KEY = "Environment"
ENV_VALUE = "Path"


def cli_folder(executable: str | None = None) -> str | None:
    """The folder that holds UVR_CLI.exe, or None where the option does not apply (not Windows,
    or not the installed application)."""
    if not IS_WINDOWS:
        return None
    if executable is None:
        if not getattr(sys, "frozen", False):
            return None
        executable = sys.executable
    folder = os.path.dirname(os.path.abspath(executable))
    return folder if os.path.isfile(os.path.join(folder, CLI_EXE)) else None


# ---------------------------------------------------------------- the PATH text, no registry
def _same_folder(entry: str, folder: str) -> bool:
    """True when a PATH entry names ``folder``: case, quotes, a trailing backslash and
    environment variables (%LOCALAPPDATA%) do not matter."""
    def norm(text: str) -> str:
        text = os.path.expandvars(text.strip().strip('"').strip())
        return os.path.normcase(os.path.normpath(text)) if text else ""

    a, b = norm(entry), norm(folder)
    return bool(a) and a == b


def path_entries(value: str) -> list[str]:
    """The entries of a PATH value, empty ones dropped."""
    return [e for e in (value or "").split(";") if e.strip()]


def path_has(value: str, folder: str) -> bool:
    return any(_same_folder(e, folder) for e in path_entries(value))


def path_without(value: str, *folders: str) -> str:
    """The PATH with every entry that names one of ``folders`` taken out. The other entries stay
    exactly as they were, in their order."""
    folders = tuple(f for f in folders if f)
    kept = [e for e in path_entries(value) if not any(_same_folder(e, f) for f in folders)]
    return ";".join(kept)


def path_with(value: str, folder: str, *old_folders: str) -> str:
    """The PATH with ``folder`` once, at the end (so a program the user installed with the same
    name, an ffmpeg.exe for one, still comes first), and the ``old_folders`` of an earlier install
    taken out."""
    rest = path_without(value, folder, *old_folders)
    return f"{rest};{folder}" if rest else folder


# ---------------------------------------------------------------- the registry
class RegistryStore:
    """The user's PATH and the record of the choice, in HKEY_CURRENT_USER. Any object with the
    same four methods can stand in for it (the ``store`` argument of the functions below)."""

    def read_path(self) -> tuple[str, int | None]:
        """The user's own PATH and its registry type (None when there is no value yet)."""
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, ENV_KEY) as key:
                value, kind = winreg.QueryValueEx(key, ENV_VALUE)
                return str(value or ""), kind
        except FileNotFoundError:
            return "", None

    def write_path(self, value: str, kind: int | None) -> None:
        import winreg

        # REG_EXPAND_SZ unless it was a plain string: Windows writes the user PATH that way, and it
        # keeps entries like %USERPROFILE%\bin working
        kind = winreg.REG_SZ if kind == winreg.REG_SZ else winreg.REG_EXPAND_SZ
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, ENV_KEY, 0, winreg.KEY_SET_VALUE) as key:
            winreg.SetValueEx(key, ENV_VALUE, 0, kind, value)

    def read_choice(self) -> tuple[bool, str]:
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, REG_KEY) as key:
                try:
                    on = bool(winreg.QueryValueEx(key, REG_ON)[0])
                except FileNotFoundError:
                    on = False
                try:
                    folder = str(winreg.QueryValueEx(key, REG_FOLDER)[0] or "")
                except FileNotFoundError:
                    folder = ""
                return on, folder
        except FileNotFoundError:
            return False, ""

    def write_choice(self, on: bool, folder: str) -> None:
        import winreg

        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, REG_KEY, 0, winreg.KEY_SET_VALUE) as key:
            winreg.SetValueEx(key, REG_ON, 0, winreg.REG_DWORD, 1 if on else 0)
            winreg.SetValueEx(key, REG_FOLDER, 0, winreg.REG_SZ, folder)


def _store(store):
    return store if store is not None else RegistryStore()


def is_on(folder: str, store=None) -> bool:
    """True when the folder is on the user's PATH right now (what the check box shows: the user
    may have changed the PATH by hand since)."""
    value, _kind = _store(store).read_path()
    return path_has(value, folder)


def enable(folder: str, store=None, broadcast: bool = True) -> bool:
    """Put ``folder`` on the user's PATH and record the choice. Returns True when the PATH changed."""
    store = _store(store)
    value, kind = store.read_path()
    _on, old = store.read_choice()
    old_folders = (old,) if old and not _same_folder(old, folder) else ()
    new = path_with(value, folder, *old_folders)
    changed = new != value
    if changed:
        store.write_path(new, kind)
    store.write_choice(True, folder)
    if changed and broadcast:
        broadcast_environment_change()
    return changed


def disable(folder: str, store=None, broadcast: bool = True) -> bool:
    """Take ``folder`` (and the folder an earlier install recorded) off the user's PATH and
    record the choice. Returns True when the PATH changed."""
    store = _store(store)
    value, kind = store.read_path()
    _on, old = store.read_choice()
    new = path_without(value, folder, old)
    changed = new != value
    if changed:
        store.write_path(new, kind)
    store.write_choice(False, folder)
    if changed and broadcast:
        broadcast_environment_change()
    return changed


def set_on(folder: str, on: bool, store=None, broadcast: bool = True) -> bool:
    return enable(folder, store, broadcast) if on else disable(folder, store, broadcast)


# ---------------------------------------------------------------- telling Windows
HWND_BROADCAST = 0xFFFF
WM_SETTINGCHANGE = 0x001A
SMTO_ABORTIFHUNG = 0x0002


def _broadcast() -> None:
    try:
        import ctypes
        from ctypes import wintypes

        result = wintypes.DWORD(0)
        ctypes.windll.user32.SendMessageTimeoutW(  # type: ignore[attr-defined]
            wintypes.HWND(HWND_BROADCAST), WM_SETTINGCHANGE, wintypes.WPARAM(0), ctypes.c_wchar_p(ENV_KEY),
            SMTO_ABORTIFHUNG, 5000, ctypes.byref(result))
    except Exception:  # noqa: BLE001 (the PATH is written: a new sign in picks it up anyway)
        pass


def broadcast_environment_change(wait: bool = False) -> None:
    """Tell Windows (Explorer, and the programs that listen) that the environment changed, so a
    command window opened from now on sees the new PATH. It runs on a thread of its own: a window
    that does not answer could hold the call for up to five seconds, and the UVR window never
    waits for that."""
    if not IS_WINDOWS:
        return
    if wait:
        _broadcast()
        return
    threading.Thread(target=_broadcast, name="uvr6-path-broadcast", daemon=True).start()
