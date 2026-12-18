"""Knowing, at a start, that the last session ended in a crash.

A crash inside a native library ends the process at once: no error window, nothing in the console. The
interpreter leaves a report in logs/uvr6_crash.log (uvr6.app), which is what finds the cause, but a user
who does not know of that file has nothing to send. At the next start UVR says, once, that it closed
unexpectedly and offers to save the report (the main window does the asking).

A false alarm is worse than a missed crash, so two things must both be true:

- the last session did not end properly: the marker it wrote when it started is still there, and the
  process that wrote it is gone;
- the crash log grew since that session started, and what was added is a real crash (an access
  violation, a fatal interpreter error), not one of the harmless exception codes Windows reports from
  inside a file dialog.

A power cut, a forced shutdown, Windows ending UVR for an update or the Task Manager all leave the marker
and no crash, so none of them asks anything. A crash UVR survived leaves no marker.

Nothing here touches Qt, nothing is sent anywhere, and nothing here can stop a start: every function
swallows its own errors and answers "no crash".
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

log = logging.getLogger(__name__)

MARKER_NAME = "session_running.json"
CRASH_LOG_NAME = "uvr6_crash.log"
READ_LIMIT = 512 * 1024         # the most of the crash log read at a start (its tail)

# What faulthandler writes for a crash that ends the process. On Windows it also writes "Windows fatal
# exception: code 0x..." for exceptions a library raises and handles itself (a file dialog's COM errors):
# those are not crashes and are never counted.
FATAL_WINDOWS = ("access violation", "stack overflow", "illegal instruction", "int divide by zero",
                 "integer overflow", "float divide by zero", "float overflow", "page error")
FATAL_PREFIXES = ("Fatal Python error:",) + tuple(f"Windows fatal exception: {name}" for name in FATAL_WINDOWS)

_own_marker: Path | None = None


def marker_path(paths) -> Path:
    return Path(paths.user_data_dir) / MARKER_NAME


def crash_log_path(paths) -> Path:
    return Path(paths.logs_dir) / CRASH_LOG_NAME


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))    # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        alive = bool(ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        ctypes.windll.kernel32.CloseHandle(handle)
        return alive
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def fatal_lines(text: str) -> list[str]:
    """The lines of a crash log's text that name a real crash."""
    return [line.strip() for line in text.splitlines() if line.strip().startswith(FATAL_PREFIXES)]


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _added_text(path: Path, start: int) -> str:
    """What the crash log holds past ``start`` (all of it when it is shorter than that: it was replaced)."""
    size = _size(path)
    if size <= 0:
        return ""
    if start > size:
        start = 0
    start = max(start, size - READ_LIMIT)
    with open(path, "rb") as f:
        f.seek(start)
        return f.read(READ_LIMIT).decode("utf-8", errors="replace")


def begin_session(paths, pid_alive=_pid_alive) -> str | None:
    """Call once at the application's start, before the crash log is opened. Returns the line that names
    the crash when the last session ended in one, None otherwise, and marks this session as running."""
    global _own_marker
    crash = None
    try:
        marker = marker_path(paths)
        crash_log = crash_log_path(paths)
        if marker.is_file():
            try:
                before = json.loads(marker.read_text(encoding="utf-8"))
                pid = int(before.get("pid", 0))
                seen = int(before.get("crash_log_size", 0))
            except (OSError, ValueError, TypeError, AttributeError):
                pid, seen = 0, -1               # an unreadable marker judges nothing
            if pid and pid != os.getpid() and pid_alive(pid):
                return None                     # another UVR is running: its marker, left alone
            if seen >= 0:
                found = fatal_lines(_added_text(crash_log, seen))
                crash = found[-1] if found else None
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"pid": os.getpid(), "started": int(time.time()),
                                      "crash_log_size": _size(crash_log)}), encoding="utf-8")
        _own_marker = marker
    except Exception as e:  # noqa: BLE001 (never a reason not to start)
        log.debug("the session marker was skipped: %s", e)
        return None
    return crash


def end_session() -> None:
    """Call when the application closes properly: the marker of this session goes."""
    global _own_marker
    marker, _own_marker = _own_marker, None
    if marker is None:
        return
    try:
        if int(json.loads(marker.read_text(encoding="utf-8")).get("pid", 0)) == os.getpid():
            marker.unlink()
    except Exception as e:  # noqa: BLE001
        log.debug("the session marker stays: %s", e)
