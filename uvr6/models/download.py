"""Resumable, verified downloads for model files.

UVR5 used wget.download straight to the final path: no temp file, no
resume, no checks, and a stopped download left a partial model that the
next list refresh counted as installed. This module writes to
<file>.part, resumes with HTTP Range requests, retries connection errors
with backoff, verifies size and checksum, and only then renames the
.part onto the final name. The final file is never partially written.

Pure Python, urllib only. Nothing here knows about Qt: the window runs
download_file or ModelDownloader on a worker thread, turns the
DownloadProgress callback into a signal and cancels through the
CancelToken it shares with the worker.
"""
from __future__ import annotations

import errno
import hashlib
import http.client
import logging
import os
import socket
import ssl
import time
import re
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from uvr6 import constants as c
from uvr6.inference.progress import CancelledError, CancelToken
from uvr6.translate import tr
from uvr6.version import VERSION
from uvr6 import tls

tls.install()     # the system's roots plus certifi's for every download (github.com's newer roots)

if TYPE_CHECKING:
    from uvr6.models.catalog import CatalogEntry, CatalogFile

log = logging.getLogger(__name__)

USER_AGENT = f"UVR6/{VERSION} (+https://github.com/Anjok07/ultimatevocalremovergui)"
PART_SUFFIX = ".part"
DEFAULT_CHUNK_SIZE = 256 * 1024


def file_has_content(path: Path) -> bool:
    """A model file is there: a file with at least one byte. An empty one (a copy cut short, a sync
    program's stand in) does not count as installed, so it is fetched again."""
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False
DEFAULT_TIMEOUT = 30.0
DEFAULT_RETRIES = 3
DEFAULT_BACKOFF = 0.5
SPEED_WINDOW_SECONDS = 2.0
PROGRESS_INTERVAL = 0.1

ProgressCallback = Callable[["DownloadProgress"], None]


# ---------------------------------------------------------------- errors
class DownloadError(Exception):
    """A download failed. str(error) is a message fit for the window."""

    def __init__(self, message: str, *, url: str = "", file_name: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.url = url
        self.file_name = file_name

    def __str__(self) -> str:
        return self.message


class DownloadNotFound(DownloadError):
    """The server answered 404."""


class DownloadConnectionError(DownloadError):
    """DNS failure, refused or reset connection, timeout, after the retries."""


class DownloadVerificationError(DownloadError):
    """The finished file has the wrong size or checksum."""


class DownloadNoSpace(DownloadError):
    """The disk filled up while writing. The .part is kept for a resume."""


class DownloadCancelled(DownloadError):
    """The cancel token was set. The .part is kept for a resume."""

    def __init__(self) -> None:
        super().__init__(c.DOWNLOAD_STOPPED)


# ---------------------------------------------------------------- progress
@dataclass
class DownloadProgress:
    """One progress sample. bytes_total and eta_seconds are None when unknown."""

    file_name: str
    bytes_done: int
    bytes_total: int | None
    speed_bps: float
    eta_seconds: float | None
    file_index: int = 0
    file_count: int = 1
    resumed_from: int = 0

    @property
    def fraction(self) -> float | None:
        """Progress of this file from 0 to 1, None when the total is unknown."""
        if not self.bytes_total:
            return None
        return min(1.0, self.bytes_done / self.bytes_total)

    @property
    def percent(self) -> int | None:
        fraction = self.fraction
        return None if fraction is None else int(fraction * 100)

    @property
    def overall_fraction(self) -> float:
        """Progress across every file of the job, 0 to 1. Unknown totals count as 0."""
        count = max(self.file_count, 1)
        return min(1.0, (self.file_index + (self.fraction or 0.0)) / count)


class _SpeedMeter:
    """Bytes per second averaged over the last SPEED_WINDOW_SECONDS."""

    def __init__(self, window: float = SPEED_WINDOW_SECONDS) -> None:
        self.window = window
        self.samples: deque[tuple[float, int]] = deque()

    def update(self, done: int, now: float) -> float:
        self.samples.append((now, done))
        while len(self.samples) > 2 and now - self.samples[0][0] > self.window:
            self.samples.popleft()
        first_time, first_done = self.samples[0]
        elapsed = now - first_time
        if elapsed <= 0:
            return 0.0
        return max(0.0, (done - first_done) / elapsed)


# ---------------------------------------------------------------- helpers
GOOGLE_DRIVE_HOSTS = ("drive.google.com", "docs.google.com", "drive.usercontent.google.com")


def is_google_drive_url(url: str) -> bool:
    return host_of(url).lower() in GOOGLE_DRIVE_HOSTS


def google_drive_file_id(url: str) -> str | None:
    """The file id of a Google Drive link in any of its forms (file/d/<id>/view, open?id=, uc?id=)."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.hostname is None or parsed.hostname.lower() not in GOOGLE_DRIVE_HOSTS:
        return None
    query = urllib.parse.parse_qs(parsed.query)
    if query.get("id"):
        return query["id"][0]
    match = re.search(r"/file/d/([A-Za-z0-9_-]+)", parsed.path)
    return match.group(1) if match else None


def google_drive_download_url(url: str) -> str:
    """The direct download form of a Google Drive link (uc?export=download&id=...), the link itself
    when it is not a Drive link."""
    file_id = google_drive_file_id(url)
    if not file_id:
        return url
    return f"https://drive.google.com/uc?export=download&id={urllib.parse.quote(file_id)}"


def google_drive_confirm_url(page: str, url: str) -> str | None:
    """The download URL inside Google Drive's "cannot scan this file" page: the form's action with
    its hidden inputs (id, export, confirm, uuid ...). None when the page has no such form."""
    form = re.search(r"<form[^>]*id=[\"']download-form[\"'][^>]*>(.*?)</form>", page, re.IGNORECASE | re.DOTALL)
    action = None
    inputs: dict[str, str] = {}
    if form:
        opening = re.search(r"<form[^>]*id=[\"']download-form[\"'][^>]*>", page, re.IGNORECASE)
        action_match = re.search(r"action=[\"']([^\"']+)[\"']", opening.group(0), re.IGNORECASE) if opening else None
        action = action_match.group(1) if action_match else None
        for tag in re.finditer(r"<input[^>]+>", form.group(1), re.IGNORECASE):
            name = re.search(r"name=[\"']([^\"']+)[\"']", tag.group(0), re.IGNORECASE)
            value = re.search(r"value=[\"']([^\"']*)[\"']", tag.group(0), re.IGNORECASE)
            if name:
                inputs[name.group(1)] = value.group(1) if value else ""
    if not action:
        # the older page: a plain link with confirm=
        link = re.search(r"href=[\"']([^\"']*confirm=[^\"']*)[\"']", page, re.IGNORECASE)
        if not link:
            return None
        href = link.group(1).replace("&amp;", "&")
        return urllib.parse.urljoin(url, href)
    action = action.replace("&amp;", "&")
    if "id" not in inputs:
        file_id = google_drive_file_id(url)
        if file_id:
            inputs["id"] = file_id
    inputs.setdefault("export", "download")
    inputs.setdefault("confirm", "t")
    joined = urllib.parse.urljoin(url, action)
    separator = "&" if urllib.parse.urlsplit(joined).query else "?"
    return joined + separator + urllib.parse.urlencode(inputs)


def _is_html(response) -> bool:
    content_type = ""
    try:
        content_type = response.headers.get("Content-Type", "") or ""
    except Exception:
        return False
    return content_type.split(";")[0].strip().lower() in ("text/html", "application/xhtml+xml")


def part_path(dest: str | os.PathLike) -> Path:
    """The temporary file next to dest: model.onnx -> model.onnx.part"""
    dest = Path(dest)
    return dest.with_name(dest.name + PART_SUFFIX)


def secure_connection_message(host: str, error) -> str:
    """What to tell the user when the secure connection to ``host`` was refused. The connection
    is never retried without the check. A certificate that has expired is the server's fault and
    nothing the user can repair, so the message says so and points at Manual Downloads."""
    text = str(error)
    # the messages of a failed download are shown in the Download Center only (never logged): they
    # are translated here, where they are written
    if "certificate has expired" in text:
        return tr("The security certificate of {host} has expired, so UVR did not download from it. This is a "
                  "problem on that server, not in UVR or on your computer. It works again when the owner of "
                  "{host} renews the certificate. If the date and time of this computer are wrong, correct them "
                  "and try again. ({text})").format(host=host, text=text)
    return tr("Secure connection to {host} failed: {text}").format(host=host, text=text)


def host_of(url: str) -> str:
    try:
        return urllib.parse.urlsplit(url).hostname or url
    except ValueError:
        return url


def _parse_content_range(value: str | None) -> tuple[int | None, int | None, int | None]:
    """'bytes 100-199/200' -> (100, 199, 200). '*' parts become None."""
    if not value:
        return None, None, None
    text = value.strip()
    if text.lower().startswith("bytes"):
        text = text[5:].strip()
    span, _, total_text = text.partition("/")
    total = None
    if total_text.strip().isdigit():
        total = int(total_text.strip())
    start = end = None
    if "-" in span:
        start_text, _, end_text = span.partition("-")
        if start_text.strip().isdigit():
            start = int(start_text.strip())
        if end_text.strip().isdigit():
            end = int(end_text.strip())
    return start, end, total


def _content_length(headers) -> int | None:
    value = headers.get("Content-Length") if headers is not None else None
    if value is None:
        return None
    value = value.strip()
    return int(value) if value.isdigit() else None


def _close_quietly(response) -> None:
    try:
        response.close()
    except Exception:
        pass


class _Retry(Exception):
    """A transient failure of one attempt. kind picks the final message."""

    def __init__(self, kind: str, detail: str, cause: BaseException | None = None) -> None:
        super().__init__(detail)
        self.kind = kind
        self.detail = detail
        self.cause = cause


def _classify(exc: BaseException) -> str:
    """unreachable, timeout or interrupted, for a socket or urllib failure."""
    reason: object = exc
    if isinstance(exc, urllib.error.URLError) and not isinstance(exc, urllib.error.HTTPError):
        reason = exc.reason
    if isinstance(reason, (socket.timeout, TimeoutError)):
        return "timeout"
    if isinstance(reason, (socket.gaierror, ConnectionRefusedError)):
        return "unreachable"
    if isinstance(reason, OSError) and reason.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN):
        return "unreachable"
    if isinstance(reason, str):
        text = reason.lower()
        if "timed out" in text:
            return "timeout"
        if "name or service" in text or "nodename" in text or "refused" in text or "unreachable" in text:
            return "unreachable"
    return "interrupted"


_TRANSIENT = (http.client.HTTPException, ConnectionError, TimeoutError, socket.timeout, OSError)

WEB_SCHEMES = ("https", "http")


def _scheme(url: str) -> str:
    try:
        return (urllib.parse.urlsplit(url).scheme or "").lower()
    except ValueError:
        return ""


# The host families a download may be redirected to when the caller names none: the
# catalog's own hosts and the storage hosts they hand their files out from (Hugging Face sends
# large files to us.aws.cdn.hf.co, GitHub release files go to
# release-assets.githubusercontent.com, Google Drive to drive.usercontent.google.com).
DEFAULT_REDIRECT_HOSTS = ("huggingface.co", "hf.co", "github.com", "githubusercontent.com", "google.com",
                          "googleusercontent.com", "fbaipublicfiles.com", "zenodo.org")
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def host_matches(host: str, allowed) -> bool:
    """Whether ``host`` is one of ``allowed`` or a subdomain of one (on a dot boundary, any case)."""
    host = (host or "").lower().rstrip(".")
    return bool(host) and any(host == a or host.endswith("." + a) for a in (h.lower() for h in allowed))


_HOST_TEXT = re.compile(r"^[a-z0-9.-]+$|^\[::1\]$")


def address_shape_problem(url) -> str:
    """Why an address is not plain enough to trust its host, "" when it is: no backslash anywhere and
    a host of ASCII letters, digits, dots and hyphens only. Python reads "https://evil.com\\.github.com/x"
    as the host evil.com\\.github.com, which ends in .github.com, while a browser reads the backslash
    as a path."""
    if not isinstance(url, str) or "\\" in url:
        return tr("the address holds a backslash")
    try:
        netloc = urllib.parse.urlsplit(url).netloc
    except ValueError:
        return tr("the address cannot be read")
    host = netloc.rpartition("@")[2].lower()
    host = host.rsplit(":", 1)[0] if host.count(":") == 1 else host
    if not host or not _HOST_TEXT.match(host):
        return tr("the address's host is not plain letters and digits")
    return ""


def url_problem(url: str, allowed_hosts=None, *, started_on: str = "") -> str:
    """Why a download may not go to ``url``, "" when it may. https only, except a plain http address
    on this machine (a local test server), no user name or password in the address, no port but
    https's own on a remote host, and the host one of ``allowed_hosts`` (the default families when
    None). A loopback address is accepted only when the download started on one."""
    shape = address_shape_problem(url)
    if shape:
        return shape
    try:
        parts = urllib.parse.urlsplit(url)
        port = parts.port
    except ValueError:
        return tr("the address cannot be read")
    scheme = (parts.scheme or "").lower()
    host = (parts.hostname or "").lower()
    local = host in LOOPBACK_HOSTS
    if parts.username or parts.password:
        return tr("the address carries a user name or password")
    if scheme == "http" and not local:
        return tr("plain http is not secure")
    if scheme not in WEB_SCHEMES:
        return tr("it is not a web address")
    if local:
        return "" if (not started_on or (urllib.parse.urlsplit(started_on).hostname or "").lower() in LOOPBACK_HOSTS) \
            else tr("a download from the internet may not be sent to this computer")
    if port not in (None, 443):
        return tr("the address uses an unusual port")
    if not host_matches(host, DEFAULT_REDIRECT_HOSTS if allowed_hosts is None else allowed_hosts):
        return tr("downloads from {host} are not accepted").format(host=host)
    return ""


class _SecureRedirects(urllib.request.HTTPRedirectHandler):
    """A download that started on https stays on https. urllib follows a redirect to any address,
    plain http included, and a file fetched over plain http can be replaced on the way by anyone
    on the network. A redirect to another https host is fine (GitHub and Hugging Face hand their
    files out from storage hosts)."""

    allowed_hosts = None          # set per transfer (``_opener``): None is the default families
    started_on = ""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        newurl = urllib.parse.urljoin(req.full_url, newurl)     # a relative Location (Hugging Face's small files)
        why = url_problem(newurl, self.allowed_hosts, started_on=self.started_on)
        if why:
            raise DownloadError(tr("{host} sent the download to {new_host}, which UVR does not accept ({why}), "
                                   "so UVR did not follow it.").format(host=host_of(req.full_url), new_host=host_of(newurl),
                                                                       why=why), url=req.full_url)
        target = _scheme(newurl)
        if target not in WEB_SCHEMES or (_scheme(req.full_url) == "https" and target != "https"):
            raise DownloadError(tr("{host} sent the download to an address that is not secure "
                                   "({new_host}, {scheme}), so UVR did not follow it.").format(
                                       host=host_of(req.full_url), new_host=host_of(newurl), scheme=target or tr("no scheme")),
                                url=req.full_url)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _opener(allowed_hosts=None, started_on: str = ""):
    """urllib's opener with the redirect rule for one transfer. The transfer itself checks its first
    address before it asks (``_FileTransfer.run``)."""
    handler = _SecureRedirects()
    handler.allowed_hosts = allowed_hosts
    handler.started_on = started_on
    return urllib.request.build_opener(handler)


# ---------------------------------------------------------------- one file
class _FileTransfer:
    """Fetches one URL into a .part file with resume, retries and verification."""

    def __init__(self, url: str, dest: Path, *, cancel: CancelToken | None, progress: ProgressCallback | None,
                 expected_size: int | None, checksum: tuple[str, str] | None, retries: int, timeout: float,
                 chunk_size: int, headers: dict[str, str] | None, file_index: int, file_count: int,
                 backoff: float, progress_interval: float, allowed_hosts=None, max_bytes: int | None = None) -> None:
        self.url = url
        self.first_url = url
        self.allowed_hosts = tuple(allowed_hosts) if allowed_hosts is not None else None
        self.max_bytes = int(max_bytes) if max_bytes is not None else None
        self.dest = Path(dest)
        self.part = part_path(self.dest)
        self.name = self.dest.name
        self.host = host_of(url)
        self.cancel = cancel
        self.progress = progress
        self.expected_size = expected_size
        self.checksum = checksum
        self.retries = max(0, int(retries))
        self.timeout = timeout
        self.chunk_size = max(1, int(chunk_size))
        self.file_index = file_index
        self.file_count = max(1, file_count)
        self.backoff = backoff
        self.progress_interval = progress_interval
        self.base_headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
        if headers:
            self.base_headers.update(headers)
        self.total: int | None = None  # what the server announced
        self.resumed_from = 0
        self.meter = _SpeedMeter()
        self.last_report = 0.0

    # --- small utilities -------------------------------------------------------------
    def _error(self, cls: type[DownloadError], message: str) -> DownloadError:
        return cls(message, url=self.url, file_name=self.name)

    def _check_cancel(self) -> None:
        if self.cancel is None:
            return
        try:
            self.cancel.check()
        except CancelledError:
            raise DownloadCancelled() from None

    def _sleep(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while True:
            self._check_cancel()
            remaining = end - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(remaining, 0.05))

    def _part_size(self) -> int:
        try:
            return self.part.stat().st_size
        except OSError:
            return 0

    def _discard_part(self) -> None:
        try:
            self.part.unlink()
        except FileNotFoundError:
            pass
        except OSError as e:
            log.warning("could not remove %s: %s", self.part, e)

    def _report(self, done: int, force: bool = False) -> None:
        if self.progress is None:
            return
        now = time.monotonic()
        if not force and now - self.last_report < self.progress_interval:
            return
        self.last_report = now
        speed = self.meter.update(done, now)
        total = self.total if self.total is not None else self.expected_size
        eta = None
        if total is not None and speed > 0:
            eta = max(0.0, (total - done) / speed)
        self.progress(DownloadProgress(
            file_name=self.name, bytes_done=done, bytes_total=total, speed_bps=speed, eta_seconds=eta,
            file_index=self.file_index, file_count=self.file_count, resumed_from=self.resumed_from,
        ))

    def _check_total(self, total: int | None) -> None:
        """A total the server announced must agree with expected_size, and stay under max_bytes."""
        if total is not None and self.max_bytes is not None and total > self.max_bytes:
            self._discard_part()
            raise self._error(DownloadVerificationError,
                              tr("{name} is larger than UVR accepts for it ({total} bytes, at most {limit}).").format(
                                  name=self.name, total=total, limit=self.max_bytes))
        if total is not None and self.expected_size is not None and total != self.expected_size:
            self._discard_part()
            raise self._error(DownloadVerificationError,
                              tr("{name} has an unexpected size: expected {expected_size} bytes, "
                                 "the server offers {total} bytes").format(name=self.name, expected_size=self.expected_size,
                                                                           total=total))

    # --- the transfer -----------------------------------------------------------------
    def run(self) -> Path:
        if _scheme(self.url) not in WEB_SCHEMES:
            # urllib would also open file and ftp addresses: a download is a web address
            raise self._error(DownloadError, tr("{name} has no web address to download from.").format(name=self.name))
        why = url_problem(self.url, self.allowed_hosts)
        if why:
            # the first address obeys the same rules as a redirect
            raise self._error(DownloadError, tr("UVR did not download {name} ({why}).").format(name=self.name, why=why))
        try:
            self.dest.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise self._error(DownloadError, tr("Cannot create the folder {parent}: {error}").format(
                parent=self.dest.parent, error=e.strerror or e)) from e
        attempt = 0
        while True:
            self._check_cancel()
            try:
                self._attempt()
                break
            except _Retry as retry:
                attempt += 1
                log.info("download of %s attempt %d failed: %s", self.name, attempt, retry.detail)
                if attempt > self.retries:
                    raise self._final_error(retry) from retry.cause
                self._sleep(self.backoff * (2 ** (attempt - 1)))
        self._verify()
        return self.part

    def _final_error(self, retry: _Retry) -> DownloadError:
        tries = self.retries + 1
        if retry.kind == "unreachable":
            return self._error(DownloadConnectionError, tr("Could not reach {host}").format(host=self.host))
        if retry.kind == "timeout":
            return self._error(DownloadConnectionError,
                               tr("Timed out while downloading {name} from {host} (tried {tries} times)").format(
                                   name=self.name, host=self.host, tries=tries))
        if retry.kind == "http":
            return self._error(DownloadError, tr("{host} answered with {detail} while downloading {name} "
                                                 "(tried {tries} times)").format(host=self.host, detail=retry.detail,
                                                                                 name=self.name, tries=tries))
        return self._error(DownloadConnectionError,
                           tr("The connection to {host} was interrupted while downloading {name} "
                              "(tried {tries} times): {detail}").format(host=self.host, name=self.name, tries=tries,
                                                                        detail=retry.detail))

    def _open(self, have: int):
        """Send the request. Returns the response, or None when the .part is already complete."""
        request_headers = dict(self.base_headers)
        if have > 0:
            request_headers["Range"] = f"bytes={have}-"
        request = urllib.request.Request(self.url, headers=request_headers, method="GET")
        opener = _opener(self.allowed_hosts, self.first_url)
        try:
            response = opener.open(request, timeout=self.timeout)
            if is_google_drive_url(self.url) and _is_html(response):
                # Google Drive answers a file it cannot scan for viruses with a confirmation page
                # instead of the bytes: read the page, follow its form once, then download.
                page = response.read(256 * 1024)
                _close_quietly(response)
                resolved = google_drive_confirm_url(page.decode("utf-8", "replace"), self.url)
                if not resolved:
                    raise self._error(DownloadError, tr("Google Drive did not offer {name} for download "
                                                        "(the file may be private, removed or over quota)").format(name=self.name))
                if _scheme(resolved) not in WEB_SCHEMES or (_scheme(self.url) == "https" and _scheme(resolved) != "https"):
                    raise self._error(DownloadError, tr("Google Drive offered {name} from an address that is not secure, "
                                                        "so UVR did not download it.").format(name=self.name))
                why = url_problem(resolved, self.allowed_hosts, started_on=self.first_url)
                if why:
                    raise self._error(DownloadError, tr("Google Drive offered {name} from an address UVR does not accept "
                                                        "({why}).").format(name=self.name, why=why))
                self.url = resolved
                self.host = host_of(resolved)
                request = urllib.request.Request(resolved, headers=request_headers, method="GET")
                response = opener.open(request, timeout=self.timeout)
                if _is_html(response):
                    _close_quietly(response)
                    raise self._error(DownloadError, tr("Google Drive did not offer {name} for download "
                                                        "(the file may be private, removed or over quota)").format(name=self.name))
            return response
        except urllib.error.HTTPError as e:
            code = e.code
            if code == 416 and have > 0:
                _, _, total = _parse_content_range(e.headers.get("Content-Range") if e.headers else None)
                _close_quietly(e)
                if total is not None and have > total:
                    self._discard_part()
                    raise _Retry("interrupted", "the saved part is longer than the file, starting over", e)
                self._check_total(total)
                self.total = total if total is not None else have
                return None
            _close_quietly(e)
            if code == 404:
                raise self._error(DownloadNotFound, tr("{name} was not found in the model repository").format(name=self.name)) from e
            if 500 <= code < 600:
                raise _Retry("http", f"HTTP {code}", e)
            raise self._error(DownloadError, tr("{host} answered with HTTP {code} ({reason}) "
                                                "while downloading {name}").format(host=self.host, code=code, reason=e.reason,
                                                                                   name=self.name)) from e
        except urllib.error.URLError as e:
            if isinstance(e.reason, ssl.SSLError):
                raise self._error(DownloadConnectionError, secure_connection_message(self.host, e.reason)) from e
            raise _Retry(_classify(e), str(e.reason), e)
        except ssl.SSLError as e:
            raise self._error(DownloadConnectionError, secure_connection_message(self.host, e)) from e
        except _TRANSIENT as e:
            raise _Retry(_classify(e), str(e), e)

    def _attempt(self) -> None:
        have = self._part_size()
        response = self._open(have)
        if response is None:
            # 416: the .part already holds the whole file
            self.resumed_from = have
            self.meter = _SpeedMeter()
            self._report(have, force=True)
            return
        with response:
            status = response.status
            if status == 206:
                start, _, total = _parse_content_range(response.headers.get("Content-Range"))
                if start != have:
                    self._discard_part()
                    raise _Retry("interrupted", f"{self.host} resumed from byte {start} instead of {have}")
                mode = "ab"
                if total is not None:
                    self.total = total
                elif self.total is None:
                    length = _content_length(response.headers)
                    self.total = have + length if length is not None else None
            else:
                # 200: the whole file, whether or not a Range was asked for
                mode = "wb"
                have = 0
                self.total = _content_length(response.headers)
            self._check_total(self.total)
            self.resumed_from = have
            self.meter = _SpeedMeter()
            done = have
            self._report(done, force=True)
            try:
                handle = open(self.part, mode, buffering=0)
            except OSError as e:
                raise self._error(DownloadError, tr("Cannot write {part}: {error}").format(part=self.part, error=e.strerror or e)) from e
            too_big = False
            with handle:
                while True:
                    self._check_cancel()
                    try:
                        chunk = response.read(self.chunk_size)
                    except _TRANSIENT as e:
                        raise _Retry(_classify(e), str(e) or type(e).__name__, e)
                    if not chunk:
                        break
                    if self.max_bytes is not None and done + len(chunk) > self.max_bytes:
                        # the ceiling for a server that sends no length. The .part is
                        # removed after this loop, once its handle is closed (Windows keeps an open
                        # file from being deleted)
                        too_big = True
                        break
                    self._write(handle, chunk)
                    done += len(chunk)
                    if self.total is not None and done > self.total:
                        self._discard_part()
                        raise _Retry("interrupted", f"{self.host} sent more data than announced")
                    self._report(done)
            if too_big:
                self._discard_part()
                raise self._error(DownloadVerificationError,
                                  tr("{name} is larger than UVR accepts for it (more than {limit} bytes).").format(
                                      name=self.name, limit=self.max_bytes))
            if self.total is not None and done < self.total:
                raise _Retry("interrupted", f"the connection closed after {done} of {self.total} bytes")
            if self.total is None:
                self.total = done
            self._report(done, force=True)

    def _write(self, handle, chunk: bytes) -> None:
        view = memoryview(chunk)
        while len(view):
            try:
                written = handle.write(view)
            except OSError as e:
                if e.errno == errno.ENOSPC:
                    raise self._error(DownloadNoSpace,
                                      tr("Not enough disk space to save {name} in {parent}").format(
                                          name=self.name, parent=self.dest.parent)) from e
                raise self._error(DownloadError, tr("Could not write {name}: {error}").format(name=self.name, error=e.strerror or e)) from e
            if not written:
                raise self._error(DownloadError, tr("Could not write {name}: the write returned nothing").format(name=self.name))
            view = view[written:]

    # --- verification -----------------------------------------------------------------
    def _verify(self) -> None:
        size = self._part_size()
        expected = self.expected_size if self.expected_size is not None else self.total
        if expected is not None and size != expected:
            self._discard_part()
            raise self._error(DownloadVerificationError,
                              tr("{name} has an unexpected size: expected {expected} bytes, got {size} bytes").format(
                                  name=self.name, expected=expected, size=size))
        if not self.checksum:
            return
        algorithm, expected_hex = self.checksum
        try:
            digest = hashlib.new(algorithm)
        except (ValueError, TypeError) as e:
            raise self._error(DownloadError, tr("Unknown checksum algorithm {algorithm} for {name}").format(
                algorithm=repr(algorithm), name=self.name)) from e
        try:
            with open(self.part, "rb") as f:
                while True:
                    self._check_cancel()
                    block = f.read(1024 * 1024)
                    if not block:
                        break
                    digest.update(block)
        except OSError as e:
            raise self._error(DownloadError, tr("Could not read {part}: {error}").format(part=self.part, error=e.strerror or e)) from e
        actual = digest.hexdigest()
        if actual.lower() != str(expected_hex).strip().lower():
            self._discard_part()
            raise self._error(DownloadVerificationError,
                              tr("{name} failed verification: {algorithm} checksum {actual} does not match "
                                 "the expected {expected_hex}").format(name=self.name, algorithm=algorithm, actual=actual,
                                                                       expected_hex=expected_hex))


# ---------------------------------------------------------------- public functions
def download_to_part(url: str, dest: str | os.PathLike, *, cancel: CancelToken | None = None,
                     progress: ProgressCallback | None = None, expected_size: int | None = None,
                     checksum: tuple[str, str] | None = None, retries: int = DEFAULT_RETRIES,
                     timeout: float = DEFAULT_TIMEOUT, chunk_size: int = DEFAULT_CHUNK_SIZE,
                     headers: dict[str, str] | None = None, file_index: int = 0, file_count: int = 1,
                     backoff: float = DEFAULT_BACKOFF, progress_interval: float = PROGRESS_INTERVAL,
                     allowed_hosts=None, max_bytes: int | None = None) -> Path:
    """Fetch url into dest.part, resuming and verifying, and return the .part path.

    ``allowed_hosts``: the hosts the address and every redirect may use (a host or any subdomain of
    it), None for the default families (``DEFAULT_REDIRECT_HOSTS``). ``max_bytes``: the most the file
    may hold, announced or not, past it DownloadVerificationError.

    The caller installs it with install_part. ModelDownloader uses this to
    fetch every file of a model before renaming any of them.
    """
    transfer = _FileTransfer(url, Path(dest), cancel=cancel, progress=progress, expected_size=expected_size,
                             checksum=checksum, retries=retries, timeout=timeout, chunk_size=chunk_size,
                             headers=headers, file_index=file_index, file_count=file_count, backoff=backoff,
                             progress_interval=progress_interval, allowed_hosts=allowed_hosts, max_bytes=max_bytes)
    return transfer.run()


def check_pack_part(part: str | os.PathLike, dest: str | os.PathLike) -> None:
    """Every check of the network pack loader on a downloaded pack, nothing of it run. A refused pack
    is removed and the download fails with the loader's plain reason."""
    from uvr6.packs import loader
    from uvr6.packs.manifest import PackRefused

    part, dest = Path(part), Path(dest)
    try:
        loader.verify_pack(loader.read_pack_file(part))
    except PackRefused as refusal:
        try:
            part.unlink()
        except OSError:
            pass
        raise DownloadError(tr("UVR did not accept the network pack {name}: {reason}").format(name=dest.name, reason=tr(refusal.reason)),
                            file_name=dest.name) from refusal


def install_part(part: str | os.PathLike, dest: str | os.PathLike) -> Path:
    """Atomically move a verified .part onto its final name."""
    part, dest = Path(part), Path(dest)
    try:
        os.replace(part, dest)
    except OSError as e:
        raise DownloadError(tr("Could not move {part} onto {dest}: {error}").format(part=part.name, dest=dest.name,
                                                                                    error=e.strerror or e),
                            file_name=dest.name) from e
    return dest


def download_file(url: str, dest: str | os.PathLike, *, cancel: CancelToken | None = None,
                  progress: ProgressCallback | None = None, expected_size: int | None = None,
                  checksum: tuple[str, str] | None = None, retries: int = DEFAULT_RETRIES,
                  timeout: float = DEFAULT_TIMEOUT, chunk_size: int = DEFAULT_CHUNK_SIZE,
                  headers: dict[str, str] | None = None, file_index: int = 0, file_count: int = 1,
                  backoff: float = DEFAULT_BACKOFF, progress_interval: float = PROGRESS_INTERVAL) -> Path:
    """Download url to dest and return dest.

    Writes to dest.part and resumes it when present (Range request, 206
    appends, 200 restarts, 416 means it was already complete). Connection
    errors are retried with exponential backoff (0.5, 1, 2 s by default),
    resuming from the .part each time. Cancellation is checked per chunk
    and keeps the .part. The size (when known) and checksum (when given)
    are verified before the atomic rename, so dest is never half written.

    Raises DownloadNotFound, DownloadConnectionError,
    DownloadVerificationError, DownloadNoSpace, DownloadCancelled or
    DownloadError, each with a message fit for the window.
    """
    part = download_to_part(url, dest, cancel=cancel, progress=progress, expected_size=expected_size,
                            checksum=checksum, retries=retries, timeout=timeout, chunk_size=chunk_size,
                            headers=headers, file_index=file_index, file_count=file_count, backoff=backoff,
                            progress_interval=progress_interval)
    return install_part(part, dest)


# ---------------------------------------------------------------- catalog entries
class ModelDownloader:
    """Downloads every file of a catalog entry, all or nothing.

    Every file is fetched and verified into its .part first. Only when all
    of them are complete are they renamed into place, so a multi file
    Demucs bag never appears half installed. If any file fails nothing is
    renamed and the finished .part files stay for the next attempt.
    """

    def __init__(self, *, retries: int = DEFAULT_RETRIES, timeout: float = DEFAULT_TIMEOUT,
                 chunk_size: int = DEFAULT_CHUNK_SIZE, headers: dict[str, str] | None = None,
                 backoff: float = DEFAULT_BACKOFF, progress_interval: float = PROGRESS_INTERVAL) -> None:
        self.retries = retries
        self.timeout = timeout
        self.chunk_size = chunk_size
        self.headers = headers
        self.backoff = backoff
        self.progress_interval = progress_interval

    @staticmethod
    def pending_files(entry: CatalogEntry, skip_existing: bool = True) -> list[CatalogFile]:
        """The files download() would fetch."""
        files = list(entry.files)
        if skip_existing:
            # an empty file in its place is fetched again
            files = [f for f in files if not file_has_content(Path(f.dest))]
        return files

    def download(self, entry: CatalogEntry, *, cancel: CancelToken | None = None,
                 progress: ProgressCallback | None = None, skip_existing: bool = True) -> list[Path]:
        """Fetch the entry's files and return the installed paths (empty when nothing was missing)."""
        files = self.pending_files(entry, skip_existing)
        for skipped in entry.files:
            if skipped not in files:
                # a leftover .part next to an installed file is of no use
                leftover = part_path(skipped.dest)
                if leftover.is_file():
                    try:
                        leftover.unlink()
                    except OSError:
                        pass
        staged: list[tuple[Path, Path]] = []
        for index, item in enumerate(files):
            dest = Path(item.dest)
            part = download_to_part(
                item.url, dest, cancel=cancel, progress=progress,
                expected_size=getattr(item, "expected_size", None), checksum=getattr(item, "checksum", None),
                retries=self.retries, timeout=self.timeout, chunk_size=self.chunk_size, headers=self.headers,
                file_index=index, file_count=len(files), backoff=self.backoff,
                progress_interval=self.progress_interval,
            )
            staged.append((part, dest))
        # a network pack is checked in full (signature, files, version, code) before anything of the
        # entry is put in place: a pack UVR does not accept leaves the model out too
        for item, (part, dest) in zip(files, staged):
            if getattr(item, "kind", "") == "pack":
                check_pack_part(part, dest)
        installed: list[Path] = []
        for part, dest in staged:
            installed.append(install_part(part, dest))
        return installed
