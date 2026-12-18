"""The application update check.

UVR5 compared its patch name with a notice kept online and wrote "New update found" to the console
at every start. UVR6 does the same with a notice of its own, so a change to UVR5's notice never
reaches a UVR6 install and a change to this one never reaches UVR5.

The notice is one small JSON file (constants.UPDATE_NOTICE_LINK):

    {
      "windows": {"version": "v6.0.1",
                  "page": "https://github.com/Anjok07/ultimatevocalremovergui/releases/tag/v6.0.1",
                  "message": "An optional line shown with the notice."},
      "mac":     {"version": "v6.0.0"},
      "linux":   {"version": "v6.0.0"}
    }

A platform's entry can also be the version alone ("windows": "v6.0.1"). A platform that is missing
has no update. Only a version higher than the running one counts, so an older notice never offers
a downgrade. Only a page of UVR's own repository is opened.

The Windows entry can also name each build's patch, with its SHA-256 and size (uvr6/app_update.py).
Then the installed UVR6 offers to download that patch itself and start it, on the user's yes.

Nothing in this module touches Qt, so it can be tested and used from the command line.
"""
from __future__ import annotations

import json
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass

from uvr6 import constants as c
from uvr6.version import VERSION

NOTICE_LIMIT = 64 * 1024            # the notice is a few hundred bytes: anything larger is not one
MESSAGE_LIMIT = 300                 # the optional line of a notice, as shown
_VERSION = re.compile(r"^\s*[vV]?(\d{1,4})\.(\d{1,4})(?:\.(\d{1,4}))?(?:\.(\d{1,4}))?\s*$")


class UpdateCheckError(Exception):
    """The notice could not be read (no connection, not there, not a notice)."""


@dataclass(frozen=True)
class UpdateNotice:
    version: str        # as the notice writes it, "v6.0.1"
    page: str           # the download page, always one of UVR's own repository
    message: str = ""   # an optional plain line of the notice
    patch: object = None    # the patch of this build it offers (app_update.PatchOffer), None when there is none


def parse_version(text) -> tuple[int, int, int, int] | None:
    """"v6.0.1" as (6, 0, 1, 0). None for anything that is not a version."""
    if not isinstance(text, str):
        return None
    found = _VERSION.match(text)
    if found is None:
        return None
    return tuple(int(part) if part else 0 for part in found.groups())      # type: ignore[return-value]


def platform_key(platform: str | None = None) -> str:
    platform = sys.platform if platform is None else platform
    if platform == "darwin":
        return "mac"
    if platform.startswith("linux"):
        return "linux"
    return "windows"


def safe_page(page) -> str:
    """The page a notice names when it is one of UVR's own repository, the releases page otherwise."""
    if isinstance(page, str):
        page = page.strip()
        if page.startswith(c.UVR_GITHUB_LINK + "/") and not re.search(r"[\s\"'<>\\]", page) and len(page) <= 300:
            return page
    return c.UVR_RELEASES_LINK


def clean_message(message) -> str:
    """A notice's optional line as plain text: no control characters, one paragraph, a fair length."""
    if not isinstance(message, str):
        return ""
    text = "".join(ch if ch.isprintable() else " " for ch in message)
    text = " ".join(text.split())
    return text[:MESSAGE_LIMIT].rstrip()


def read_notice(data, current: str = VERSION, platform: str | None = None, build: str = "") -> UpdateNotice | None:
    """The update a notice offers this install, or None when it offers none. ``build``: the installed
    Windows build (app_update.installed_build), whose patch the notice may name.

    Raises UpdateCheckError when ``data`` is not a notice at all. An entry that cannot be read
    (no version, a version that is not one) offers nothing."""
    if not isinstance(data, dict):
        raise UpdateCheckError("the update notice is not a JSON object")
    entry = data.get(platform_key(platform))
    if isinstance(entry, str):
        entry = {"version": entry}
    if not isinstance(entry, dict):
        return None
    offered = parse_version(entry.get("version"))
    running = parse_version(current)
    if offered is None or running is None or offered <= running:
        return None
    version = str(entry["version"]).strip()
    patch = None
    if build and platform_key(platform) == "windows":
        from uvr6 import app_update

        patch = app_update.read_patch(entry, version, build, current)
    return UpdateNotice(version=version, page=safe_page(entry.get("page")), message=clean_message(entry.get("message")),
                        patch=patch)


def fetch_notice(url: str | None = None, timeout: float = 10.0):
    """The notice as parsed JSON. Raises UpdateCheckError on any failure."""
    from uvr6 import tls
    from uvr6.models.download import USER_AGENT

    tls.install()
    request = urllib.request.Request(url or c.UPDATE_NOTICE_LINK, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(NOTICE_LIMIT + 1)
    except urllib.error.HTTPError as e:
        raise UpdateCheckError(f"the update notice answered with HTTP {e.code}") from e
    except Exception as e:  # noqa: BLE001 (no connection, a time out, a refused certificate: all one answer)
        raise UpdateCheckError(f"the update notice could not be reached: {e}") from e
    if len(raw) > NOTICE_LIMIT:
        raise UpdateCheckError("the update notice is larger than a notice")
    try:
        return json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as e:
        raise UpdateCheckError(f"the update notice is not JSON: {e}") from e


def check(current: str = VERSION, platform: str | None = None, fetch=None, timeout: float = 10.0,
          build: str | None = None) -> UpdateNotice | None:
    """One check: the update offered to this install, or None. Raises UpdateCheckError when the
    notice could not be read. ``fetch``: a callable that returns the parsed notice (for tests).
    ``build``: the installed build, read beside UVR.exe when not given ("" for the dev build)."""
    data = fetch() if fetch is not None else fetch_notice(timeout=timeout)
    if build is None:
        from uvr6 import app_update

        build = app_update.installed_build(app_update.install_folder())
    return read_notice(data, current=current, platform=platform, build=build)


def fetch_bulletin(timeout: float = 10.0, urls: tuple[str, ...] | None = None) -> str:
    """The bulletin text: UVR6's own, or the one shared with UVR5 while UVR6's is not there. "" when
    neither can be read."""
    from uvr6 import tls
    from uvr6.models.download import USER_AGENT

    tls.install()
    for url in urls or (c.UVR6_BULLETIN_LINK, c.BULLETIN_CHECK):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                text = response.read(1024 * 1024).decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001 (this one is not there or cannot be reached: the next one)
            continue
        if text.strip():
            return text.replace("~", "•")
    return ""


__all__ = ["UpdateNotice", "UpdateCheckError", "parse_version", "platform_key", "read_notice", "fetch_notice",
           "check", "fetch_bulletin", "safe_page", "clean_message"]
