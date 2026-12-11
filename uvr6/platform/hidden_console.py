"""A console with no window for the windowed UVR.exe, so no program it starts can show one.

Why: UVR.exe is a windowed program and has no console. When a windowed program starts a console
program (a command line tool) without asking for "no window", Windows opens a new console window
for it: the black window that flashes up and is gone. UVR's own calls ask for no window
(``uvr6.platform.subprocess_no_window_flags``) and the launcher makes that the default for every
``subprocess`` call, but libraries written in C or C++ can start programs directly, where Python
cannot reach. AMD's ROCm runtime does carry such code (``amdhip64``, ``amd_comgr`` and ``hiprtc``
all import ``CreateProcess``).

How: a console program inherits the console of the program that starts it. So UVR.exe gets a
console of its own that has no window. Windows cannot make one directly before Windows 11 24H2
(``AllocConsole`` shows a window, which would be the very flash this is meant to stop). Instead a
small console program is started with ``CREATE_NO_WINDOW``, which gives it a console with no window,
UVR.exe joins that console (``AttachConsole``) and the small program is ended at once. From then
on every console program UVR.exe or its libraries start shares that windowless console and opens
no window of its own.

Only the windowed executable does this (``WindowsInstallerExe/Assets/uvr6_launch.py``). The
console executable ``UVR_CLI.exe`` already has a console, and runs from source are left alone.
"""
from __future__ import annotations

import os
import subprocess
import time

ATTACH_PARENT_PROCESS = -1
DEFAULT_TIMEOUT_SECONDS = 3.0
ENV_RESULT = "UVR6_HIDDEN_CONSOLE"       # what happened, for the logs
ENV_OPT_OUT = "UVR6_KEEP_CONSOLES"       # set it to see what this would have hidden (diagnosis)


def _kernel32():
    import ctypes
    from ctypes import wintypes

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.AttachConsole.argtypes = [wintypes.DWORD]
    k.AttachConsole.restype = wintypes.BOOL
    k.GetConsoleWindow.restype = wintypes.HWND
    k.GetConsoleCP.restype = wintypes.UINT
    k.SetConsoleCtrlHandler.argtypes = [ctypes.c_void_p, wintypes.BOOL]
    k.SetConsoleCtrlHandler.restype = wintypes.BOOL
    return k


def has_console() -> bool:
    """True when this process is attached to a console (with or without a window)."""
    if os.name != "nt":
        return False
    return bool(_kernel32().GetConsoleCP())


def console_window() -> int:
    """The window of this process's console, 0 when it has none (no console, or a hidden one)."""
    if os.name != "nt":
        return 0
    return int(_kernel32().GetConsoleWindow() or 0)


def attach_hidden_console(host_command: list[str], timeout: float = DEFAULT_TIMEOUT_SECONDS) -> str:
    """Give this windowed process a console that has no window. ``host_command`` starts a console
    program that waits a few seconds (``UVR_CLI.exe --uvr6-console-host``). Returns what happened,
    also kept in the UVR6_HIDDEN_CONSOLE environment variable:

    "attached"          the process now has a windowless console
    "already"           it had a console already (UVR_CLI.exe, or started from a command prompt)
    "off"               not Windows, or UVR6_KEEP_CONSOLES is set
    "no host"           the console program is not there
    "failed: ..."       anything else. Nothing is changed then, and UVR runs without it.

    Never raises: a failure here must not stop UVR from starting."""
    result = _attach(host_command, timeout)
    os.environ[ENV_RESULT] = result
    return result


def _attach(host_command: list[str], timeout: float) -> str:
    if os.name != "nt" or os.environ.get(ENV_OPT_OUT):
        return "off"
    try:
        kernel32 = _kernel32()
        if kernel32.GetConsoleCP():
            return "already"
        if not host_command or not os.path.isfile(host_command[0]):
            return "no host"
        host = subprocess.Popen(host_command, creationflags=subprocess.CREATE_NO_WINDOW, close_fds=True,
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:  # noqa: BLE001
        return f"failed: {type(e).__name__}: {e}"
    try:
        import ctypes

        deadline = time.monotonic() + timeout
        error = 0
        while True:
            # the host's console exists once its process has started up: try until it does
            if kernel32.AttachConsole(host.pid):
                # nobody can press Ctrl+C in a console without a window, and a Ctrl+C event sent
                # to the whole console by some program must not end UVR in the middle of a run
                kernel32.SetConsoleCtrlHandler(None, True)
                return "attached"
            error = ctypes.get_last_error()
            if host.poll() is not None or time.monotonic() > deadline:
                return f"failed: AttachConsole error {error}"
            time.sleep(0.01)
    except Exception as e:  # noqa: BLE001
        return f"failed: {type(e).__name__}: {e}"
    finally:
        # the console stays while UVR is attached to it: the host is no longer needed
        try:
            host.kill()
            host.wait(timeout=5)
        except Exception:  # noqa: BLE001
            pass


def host_main(seconds: float = 10.0) -> int:
    """What the console host does: wait until UVR has joined its console and ends it. It ends on
    its own after ``seconds`` if that never happens."""
    time.sleep(seconds)
    return 0
