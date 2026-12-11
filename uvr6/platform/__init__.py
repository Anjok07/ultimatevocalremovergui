"""Platform specific helpers, collected in one place.

UVR5 spread these across UVR.py, separate.py, spec_utils.py and pyrb.py.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from uvr6.constants import IS_LINUX, IS_MACOS, IS_WINDOWS

APPLICATION_EXTENSION = ".exe" if IS_WINDOWS else ".dmg" if IS_MACOS else ".zip"


def open_path(path: str | os.PathLike) -> None:
    """Open a file or folder with the desktop's default handler."""
    path = str(path)
    if IS_WINDOWS:
        os.startfile(path)  # type: ignore[attr-defined]
    elif IS_MACOS:
        subprocess.Popen(["open", path], creationflags=subprocess_no_window_flags())
    else:
        subprocess.Popen(["xdg-open", path], creationflags=subprocess_no_window_flags())


def subprocess_no_window_flags() -> int:
    """creationflags that stop a console window flashing up on Windows. Every process UVR starts
    passes this. 0 on macOS and Linux."""
    if IS_WINDOWS:
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


def _candidate_dirs() -> list[Path]:
    """Places to look for bundled or user installed binaries."""
    dirs: list[Path] = []
    if getattr(sys, "frozen", False):
        dirs.append(Path(sys.executable).parent)
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            dirs.append(Path(meipass))
        if IS_MACOS:
            # Inside the .app (Contents/MacOS holds the executable): PyInstaller puts data files in
            # Contents/Resources and libraries in Contents/Frameworks, and _MEIPASS may be either.
            # UVR5's Mac build ships rubberband at its _MEIPASS root, UVR6 bundles it the same way
            # so the bundled one is found before any Homebrew copy.
            contents = Path(sys.executable).resolve().parent.parent
            dirs += [contents / "Resources", contents / "Frameworks"]
    dirs.append(Path(__file__).resolve().parent.parent.parent)  # repo or install root
    dirs.append(Path(__file__).resolve().parent.parent / "bin")  # uvr6/bin
    if IS_MACOS:
        # Apps launched from Finder do not inherit the shell PATH (issue #1829).
        dirs += [Path("/opt/homebrew/bin"), Path("/usr/local/bin"), Path("/opt/local/bin")]
    if IS_LINUX:
        dirs += [Path("/usr/bin"), Path("/usr/local/bin"), Path.home() / ".local" / "bin"]
    return dirs


FOUND_KEEP_S = 10.0     # how long an answer of find_binary is kept
_found: dict[str, tuple[float, "str | None"]] = {}      # name -> (when it was looked for, the path or None)


def find_binary(name: str) -> str | None:
    """Full path of an external tool (ffmpeg, ffprobe, rubberband) or None.

    Each answer is kept for FOUND_KEEP_S seconds. The look itself walks UVR's own folders and then
    the whole PATH, and a page may ask dozens of times in a row (the Time Stretch and Pitch page
    asks once per Rubber Band row through ``pyrb.supports_option_cached``).
    A tool installed or removed while UVR runs is seen within those seconds. ``forget_found``
    drops what is kept (after an install)."""
    import time

    now = time.monotonic()
    kept = _found.get(name)
    if kept is not None and 0.0 <= now - kept[0] < FOUND_KEEP_S:
        return kept[1]
    path = _find_binary(name)
    _found[name] = (now, path)
    return path


def forget_found(name: str | None = None) -> None:
    """Drop the kept answer for ``name``, or every kept answer: the next ``find_binary`` looks again."""
    if name is None:
        _found.clear()
    else:
        _found.pop(name, None)


def _find_binary(name: str) -> str | None:
    """The look itself: UVR's own folders, then the PATH."""
    exe = f"{name}.exe" if IS_WINDOWS else name
    for folder in _candidate_dirs():
        candidate = folder / exe
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return _which_on_path(name, exe)


def _which_on_path(name: str, exe: str) -> str | None:
    """``shutil.which``, minus the current folder. On Windows it looks there before the PATH, so
    an ``ffmpeg.exe`` lying in whatever folder UVR was started from (a folder of downloaded audio,
    say) would be run in place of the installed one. A result from the current folder is only
    taken when the PATH itself names that folder."""
    found = shutil.which(name)
    if not found or not IS_WINDOWS:
        return found
    here = os.path.normcase(os.path.abspath(os.getcwd()))
    if os.path.normcase(os.path.dirname(os.path.abspath(found))) != here:
        return found
    for folder in os.environ.get("PATH", "").split(os.pathsep):
        if not folder or not os.path.isabs(folder):
            continue
        candidate = Path(folder) / exe
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def find_ffmpeg() -> str | None:
    return find_binary("ffmpeg")


def find_rubberband() -> str | None:
    return find_binary("rubberband")


def set_dpi_awareness() -> None:
    """Set per monitor v2 DPI awareness through user32, before the window is created (as UVR5 does)."""
    if not IS_WINDOWS:
        return
    try:
        from ctypes import windll, wintypes  # type: ignore[attr-defined]

        windll.user32.SetThreadDpiAwarenessContext(wintypes.HANDLE(-4))
    except Exception:
        pass
