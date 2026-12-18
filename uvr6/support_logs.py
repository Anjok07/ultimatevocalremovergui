"""The logs as one file a user can send with a problem report.

UVR keeps its logs in the user data folder (logs): the running log, the last error and the crash
report a hard crash leaves behind. A user asked for them had to find that folder. Save Logs for
Support on the General page writes them all into one zip file where the user chooses.

Nothing here touches Qt, and nothing is sent anywhere: the file is the user's to send or not.
"""
from __future__ import annotations

import json
import os
import platform
import re
import sys
import time
import zipfile
from pathlib import Path

from uvr6.version import PATCH, VERSION

LOG_NAMES = (".log", ".txt")            # what a logs folder holds that belongs in the report
EACH_LIMIT = 16 * 1024 * 1024           # the tail of a log larger than this is kept, not the whole file
INFO_NAME = "about_this_report.txt"
SETTINGS_NAME = "settings.txt"
PRIVATE_SETTINGS = ("user_code",)       # never in a report (the Error Log leaves it out too)
NO_NAME = "~"                           # what stands where the user's name was in a path

# "C:\Users\<name>" however its separators are written: a backslash, a slash, or the doubled
# backslash of JSON text and of a Python repr
_USER_FOLDER = re.compile(r'(?i)\b([a-z]:(?:\\\\|\\|/)users(?:\\\\|\\|/))[^\\/:*?"<>|\r\n]+')


def file_name(now: float | None = None) -> str:
    return time.strftime("UVR6_logs_%Y-%m-%d_%H-%M.zip", time.localtime(now))


def default_folder() -> Path:
    """Where the save box opens: the Desktop when there is one, the home folder otherwise."""
    home = Path.home()
    desktop = home / "Desktop"
    return desktop if desktop.is_dir() else home


def log_files(logs_dir) -> list[Path]:
    """The log files of ``logs_dir``, by name. A folder that is not there has none."""
    folder = Path(logs_dir)
    try:
        found = [p for p in folder.iterdir() if p.is_file() and (p.suffix.lower() in LOG_NAMES or ".log." in p.name.lower())]
    except OSError:
        return []
    return sorted(found, key=lambda p: p.name.lower())


def about_text() -> str:
    return (f"Ultimate Vocal Remover {VERSION} ({PATCH})\n"
            f"System: {platform.platform()}\n"
            f"Python: {sys.version.split()[0]}\n"
            f"Saved: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            "\n"
            f"In this report: UVR's logs, its crash report and its settings ({SETTINGS_NAME}).\n"
            f"The name of the Windows user is replaced by {NO_NAME} in every path.\n"
            "The logs and the settings still name the files and folders that were processed.\n")


def scrub(text: str, home: str | None = None) -> str:
    """``text`` without the user's name: the folder of the user in any path becomes ``NO_NAME``
    ("C:\\Users\\Name\\Music\\song.flac" reads "C:\\Users\\~\\Music\\song.flac"). A home folder that is
    somewhere else (a moved profile) is replaced whole. File names stay: they can be the cause."""
    text = _USER_FOLDER.sub(lambda m: m.group(1) + NO_NAME, text)
    try:
        home = str(Path.home()) if home is None else home
    except (OSError, RuntimeError):
        home = ""
    if home and len(home) > 3 and not _USER_FOLDER.match(home):
        for form in (home, home.replace("\\", "/"), home.replace("\\", "\\\\")):
            text = text.replace(form, NO_NAME)
    return text


def settings_text(settings_file) -> str | None:
    """The settings as UVR last saved them, for the report: without the private ones and without the
    user's name. None when there is no settings file or it cannot be read."""
    try:
        raw = Path(settings_file).read_text(encoding="utf-8", errors="replace")
    except (OSError, TypeError):
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        data = None
    if isinstance(data, dict):
        for key in PRIVATE_SETTINGS:
            data.pop(key, None)
        raw = json.dumps(data, indent=2, ensure_ascii=False)
    else:
        for key in PRIVATE_SETTINGS:        # a settings file that is not whole: the line of the key goes
            raw = "\n".join(line for line in raw.splitlines() if f'"{key}"' not in line)
    return scrub(raw)


def write_zip(logs_dir, dest, settings_file=None) -> int:
    """Write the logs of ``logs_dir`` into the zip file ``dest``. Returns how many logs went in (a
    report with none still says which UVR made it). Raises OSError when ``dest`` cannot be written.
    A log that cannot be read (in use, gone since it was listed) is left out, never an error.
    With ``settings_file`` the settings go in too (settings_text). Every text is scrubbed of the
    user's name on its way in (scrub): the files on the disk are not changed."""
    dest = Path(dest)
    part = dest.with_name(dest.name + ".part")
    count = 0
    try:
        with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(INFO_NAME, about_text())
            settings = settings_text(settings_file) if settings_file is not None else None
            if settings is not None:
                archive.writestr(SETTINGS_NAME, settings)
            for path in log_files(logs_dir):
                try:
                    with open(path, "rb") as f:
                        size = os.fstat(f.fileno()).st_size
                        if size > EACH_LIMIT:
                            f.seek(size - EACH_LIMIT)
                        data = f.read(EACH_LIMIT)
                except OSError:
                    continue
                archive.writestr(path.name, scrub(data.decode("utf-8", errors="replace")))
                count += 1
        os.replace(part, dest)
    except BaseException:
        try:
            part.unlink()
        except OSError:
            pass
        raise
    return count


__all__ = ["file_name", "default_folder", "log_files", "about_text", "scrub", "settings_text", "write_zip", "INFO_NAME",
           "SETTINGS_NAME"]
