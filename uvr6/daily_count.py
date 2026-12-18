"""The anonymous daily count: once a day, an installed UVR adds one to a public count of the copies
opened that day. It fetches a tiny file from a release of UVR6's data repository on GitHub, the same
kind of request as the update check, and GitHub counts the downloads of every release file. Nothing
else is sent: no name, no ID for this copy, no settings, nothing about the computer or the files.
The request carries only UVR's usual User-Agent (its version), like every other request UVR makes.
The day is kept on this computer only (daily_count.txt in the user data folder), so a copy counts at
most once a day. One file per platform, so Windows and Mac are counted apart.

The count is read from the release's download totals by a scheduled job in the data repository
(Release_Prep/Daily_Count), which writes each day's difference down.

Off with "Count this copy" on the General page (is_daily_count). A copy run from the
source (a test, a developer's run) never counts."""

from __future__ import annotations

import datetime
import logging
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)

COUNT_LINK = "https://github.com/Anjok07/uvr6_application_data/releases/download/daily-count/"
FILES = {"windows": "daily_windows.txt", "mac": "daily_mac.txt", "linux": "daily_linux.txt"}
DAY_FILE = "daily_count.txt"
READ_LIMIT = 4096
RETRY_S = 3600.0            # UVR left open past midnight counts for the new day too

_LOCK = threading.Lock()
_STARTED = threading.Event()


def count_url(platform: str | None = None) -> str:
    from uvr6.update_check import platform_key

    return COUNT_LINK + FILES[platform_key(platform)]


def today() -> str:
    """This computer's own date: a day is the user's day."""
    return datetime.date.today().isoformat()


def is_due(user_data_dir, day: str | None = None) -> bool:
    try:
        return (Path(user_data_dir) / DAY_FILE).read_text(encoding="utf-8").strip() != (day or today())
    except OSError:
        return True


def mark(user_data_dir, day: str) -> None:
    try:
        (Path(user_data_dir) / DAY_FILE).write_text(day, encoding="utf-8")
    except OSError as e:
        log.info("the daily count's day could not be kept: %s", e)


def send(url: str, timeout: float = 10.0) -> bool:
    """One fetch of the count file. True when GitHub answered (an answer of any kind: the count is
    GitHub's), False when it could not be reached, so the next try comes later the same day."""
    from uvr6 import tls
    from uvr6.models.download import USER_AGENT

    tls.install()
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Cache-Control": "no-cache"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read(READ_LIMIT)
        return True
    except urllib.error.HTTPError as e:
        log.info("the daily count answered with HTTP %s", e.code)
        return True
    except Exception as e:  # noqa: BLE001 (no connection, a time out: tried again later)
        log.info("the daily count could not be sent: %s", e)
        return False


def count_today(user_data_dir, enabled: bool = True, day: str | None = None, sender=None,
                frozen: bool | None = None) -> bool:
    """Counts this copy once for today, when it is on, installed and not counted yet today. True when a
    count was sent now. Never raises."""
    try:
        if not enabled:
            return False
        if not (getattr(sys, "frozen", False) if frozen is None else frozen):
            return False            # run from the source: never counted
        day = day or today()
        with _LOCK:
            if not is_due(user_data_dir, day):
                return False
            if not (sender or send)(count_url()):
                return False
            mark(user_data_dir, day)
        log.info("added to today's anonymous daily count")
        return True
    except Exception as e:  # noqa: BLE001 (a count, never an error of its own)
        log.info("the daily count was skipped: %s", e)
        return False


def start(user_data_dir, enabled) -> bool:
    """Counts today on a thread of its own, then once an hour checks whether a new day began. ``enabled``
    is a callable read at every try, so unticking the option stops it. A daemon thread: a close never
    waits for it. Started once per process."""
    if _STARTED.is_set():
        return False
    _STARTED.set()

    def loop():
        while True:
            try:
                count_today(user_data_dir, enabled=bool(enabled()))
            except Exception:  # noqa: BLE001
                pass
            threading.Event().wait(RETRY_S)

    threading.Thread(target=loop, name="uvr6-daily-count", daemon=True).start()
    return True


__all__ = ["COUNT_LINK", "FILES", "DAY_FILE", "count_url", "today", "is_due", "mark", "send", "count_today", "start"]
