"""Install a model from its Hugging Face page.

The user pastes a model page link. This module, with no Qt, does the rest:

1. ``fetch_card`` asks for ``uvr.json`` in that page's folder and nowhere else: one GET, a byte
   ceiling, redirects only to Hugging Face's own hosts, and the commit the answer came from
   (``X-Repo-Commit``) kept so every later file comes from the same state of the page.
2. ``check_model`` says whether this UVR can install the chosen model from its card (the network,
   the disk space) before a byte of the weights is fetched.
3. ``download_model`` fetches exactly the card's files, small ones first, each through the
   download module's resumable transfer with the card's size as a hard ceiling and its SHA-256
   checked, into a private folder.
4. ``install_downloaded`` reads the weights with the installer's own inspection (which never runs a
   file), refuses a card the files contradict, and installs through ``installer.install``, the
   staged install that rolls back on any failure.

Nothing a card says is believed over the files, and no field of it is run, evaluated or used as a
path outside UVR's own folders. A page without a card is not guessed at: the user is sent to the
Manual tab.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from uvr6 import tls
from uvr6.models import hf_link
from uvr6.models import model_card as M
from uvr6.translate import tr, tr_noop

CARD_TIMEOUT = 15.0
HEAD_TIMEOUT = 15.0
DOWNLOADS_FOLDER = "hf_downloads"          # in the user data folder: part files and private install folders
STALE_DAYS = 14                            # part files older than this are removed when the tab opens
SPACE_MARGIN = 1024 ** 3                   # free space wanted on top of twice the model's size
USER_AGENT = "UVR6 model installer"        # no version, no machine, nothing about the user
COMMIT_HEADER = "X-Repo-Commit"
SIZE_HEADER = "X-Linked-Size"
ETAG_HEADER = "X-Linked-ETag"
ERROR_HEADER = "X-Error-Code"

REASONS = {
    "no_card": tr_noop("This page has no UVR card yet (a file named uvr.json), so UVR can't install from it by itself. "
                       "Download the model in your browser, then use the Manual tab."),
    "not_found": tr_noop("UVR can't open that page. Check the link. If the page is private, UVR can't sign in to "
                         "Hugging Face for you: download the files in your browser and use the Manual tab."),
    "gated": tr_noop("This model asks you to sign in and accept its terms on Hugging Face. UVR can't do that for you. "
                     "Download the files in your browser and use the Manual tab."),
    "slow_down": tr_noop("Hugging Face is asking UVR to slow down. Try again in a few minutes."),
    "off_host": tr_noop("Hugging Face sent the download to an address this UVR doesn't know ({host}), so UVR didn't "
                        "follow it. Update UVR, or download the files in your browser and use the Manual tab."),
    "too_big": tr_noop("The page's uvr.json is larger than a card can be, so UVR didn't read it."),
    "connection": tr_noop("UVR couldn't reach Hugging Face. Check your internet connection and try again."),
    "server": tr_noop("Hugging Face answered with an error ({status}). Try again in a few minutes."),
    "hf_disagrees": tr_noop("The file {name} on the page doesn't match the page's uvr.json, so nothing was downloaded. "
                            "The page may be changing right now. Try again later, or tell the model's developer."),
    "unknown_network": tr_noop("This model uses a network this UVR doesn't have. Update UVR and try again."),
    "no_space": tr_noop("This model needs {needed} free on the drive of your models folder, and {free} is free."),
    "files_disagree": tr_noop("The downloaded model doesn't match its uvr.json ({what}), so it wasn't installed. "
                              "Tell the model's developer, or use the Manual tab."),
    "rate_disagrees": tr_noop("The model's uvr.json and its config name different sample rates, so it wasn't installed."),
    "cancelled": tr_noop("Stopped. Nothing was installed. What was downloaded is kept, so the next try goes on from there."),
}


class _Blank(dict):
    """A value a sentence names and the caller did not give reads as "?" (never a KeyError)."""

    def __missing__(self, key):
        return "?"


class HFInstallError(Exception):
    """A step that stopped. ``message`` is the one translated line for the user, ``code`` the short
    stable name (for the log), ``detail`` what exactly happened, for the log only."""

    def __init__(self, code: str, detail: str = "", **values):
        self.code = code
        self.detail = detail
        text = tr(REASONS.get(code, REASONS["server"]))
        self.message = text.format_map(_Blank(values))
        super().__init__(self.message)


@dataclass
class FetchedCard:
    link: hf_link.HFLink
    card: M.Card
    commit: str | None            # the commit the card came from, None when Hugging Face did not say
    url: str                      # the address the card was read from (the log)
    folder_link: hf_link.HFLink   # the link of the folder the card was found in (top or the link's folder)

    @property
    def revision(self) -> str:
        return self.commit or self.folder_link.revision

    def chosen(self) -> M.CardModel | None:
        """The model the link named a file of, or the only model of the card."""
        if self.link.file_name:
            found = self.card.model_for_file(self.link.file_name)
            if found is not None:
                return found
        return self.card.models[0] if len(self.card.models) == 1 else None


@dataclass
class Downloaded:
    folder: Path                  # the private folder holding the verified files under their card names
    model: M.CardModel
    files: dict = field(default_factory=dict)   # card name -> Path

    @property
    def model_path(self) -> Path:
        return self.files[self.model.model_file.name]

    @property
    def config_path(self) -> Path | None:
        f = self.model.config_file
        return self.files[f.name] if f is not None else None


# ==================================================================================================
# the strict fetch of the card
# ==================================================================================================
class _HuggingFaceRedirects(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to Hugging Face's own hosts (``hf_link.redirect_problem``), at most
    ``hf_link.MAX_REDIRECTS`` times, and remember the commit any answer named."""

    max_redirections = hf_link.MAX_REDIRECTS

    def __init__(self):
        super().__init__()
        self.commit: str | None = None

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _remember_commit(self, headers)
        target = hf_link.next_hop(req.full_url, newurl)
        why = hf_link.redirect_problem(target)
        if why:
            raise HFInstallError("off_host", f"{req.full_url} -> {target}: {why}", host=_host(target))
        new = super().redirect_request(req, fp, code, msg, headers, target)
        if new is not None:
            new.remove_header("Cookie")
            new.remove_header("Authorization")
        return new


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _host(url: str) -> str:
    from urllib.parse import urlsplit

    try:
        host = urlsplit(url).hostname or "?"
    except ValueError:
        host = "?"
    return re.sub(r"[^a-z0-9.-]", "?", host.lower())[:80]


def _remember_commit(holder, headers) -> None:
    value = (headers.get(COMMIT_HEADER) if headers is not None else None) or ""
    value = value.strip().lower()
    if hf_link.is_commit(value):
        holder.commit = value


def _request(url: str, method: str = "GET") -> urllib.request.Request:
    return urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"})


def _http_error(e: urllib.error.HTTPError, missing: str = "no_card") -> HFInstallError:
    error_code = (e.headers.get(ERROR_HEADER, "") if e.headers is not None else "") or ""
    detail = f"HTTP {e.code} {error_code} {e.url}"
    if e.code == 404:
        return HFInstallError(missing, detail)
    if error_code == "GatedRepo" or e.code == 403:
        return HFInstallError("gated", detail)
    if e.code == 401:
        return HFInstallError("not_found", detail)
    if e.code == 429:
        return HFInstallError("slow_down", detail)
    return HFInstallError("server", detail, status=e.code)


def open_url(url: str, handler, timeout: float, method: str = "GET"):
    """One request through ``handler``'s redirect rule (the one place a request is sent from)."""
    tls.install()     # the system's roots plus certifi's
    opener = urllib.request.build_opener(handler)
    return opener.open(_request(url, method), timeout=timeout)


def _read_card_bytes(url: str, timeout: float) -> tuple[bytes, str | None]:
    """The card's bytes and the commit, or HFInstallError. Never reads past the card's ceiling."""
    handler = _HuggingFaceRedirects()
    try:
        response = open_url(url, handler, timeout)
    except HFInstallError:
        raise
    except urllib.error.HTTPError as e:
        raise _http_error(e) from None
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise HFInstallError("connection", f"{url}: {e}") from None
    with response:
        if hf_link.redirect_problem(response.geturl()):
            raise HFInstallError("off_host", response.geturl(), host=_host(response.geturl()))
        _remember_commit(handler, response.headers)
        length = response.headers.get("Content-Length")
        if length and length.strip().isdigit() and int(length) > M.MAX_CARD_BYTES:
            raise HFInstallError("too_big", f"Content-Length {length}")
        raw = response.read(M.MAX_CARD_BYTES + 1)
    if len(raw) > M.MAX_CARD_BYTES:
        raise HFInstallError("too_big", f"more than {M.MAX_CARD_BYTES} bytes")
    return raw, handler.commit


def fetch_card(text_or_link, timeout: float = CARD_TIMEOUT, tables: M.Tables | None = None) -> FetchedCard:
    """Read the pasted link, fetch its folder's ``uvr.json`` (and the top folder's once, when the
    link pointed into a folder that has none), parse it. Raises hf_link.LinkRefused,
    M.CardRefused or HFInstallError, each with a plain sentence."""
    link = text_or_link if isinstance(text_or_link, hf_link.HFLink) else hf_link.read_link(text_or_link)
    places = [link]
    if link.subfolder:
        places.append(link.top())
    last: HFInstallError | None = None
    for place in places:
        url = hf_link.card_url(place)
        try:
            raw, commit = _read_card_bytes(url, timeout)
        except HFInstallError as e:
            if e.code == "no_card":
                last = e
                continue
            raise
        card = M.parse_card(raw, tables)
        return FetchedCard(link=link, card=card, commit=commit, url=url, folder_link=place)
    raise last if last is not None else HFInstallError("no_card")


# ==================================================================================================
# before the download
# ==================================================================================================
def human_size(n: int) -> str:
    size = float(n)
    for unit in ("bytes", "KB", "MB", "GB"):
        if size < 1000 or unit == "GB":
            return f"{int(size)} {unit}" if unit == "bytes" else f"{size:.1f} {unit}"
        size /= 1000
    return f"{size:.1f} GB"


def check_model(fetched: FetchedCard, model: M.CardModel, paths, *, free_space: Callable[[Path], int] | None = None) -> None:
    """Whether this UVR can install ``model`` from its card, before any weights are fetched.
    Raises HFInstallError with a plain sentence.

    Network packs are not offered from here. A card
    that names one is only read: a network UVR does not have is the same plain sentence either way."""
    from uvr6.models import installer as I

    if model.problem is not None or not model.installable_now:
        if model.group is None:
            raise HFInstallError("unknown_network", model.network)
        raise _model_refusal(model)
    I.kind_needs_config(model.network)          # registers a community kind the installer reads late
    if model.network not in I.KINDS:
        raise HFInstallError("unknown_network", model.network)
    folder = Path(paths.user_data_dir)
    needed = 2 * model.total_size + SPACE_MARGIN
    try:
        free = (free_space or _free_space)(Path(paths.mdx_models_dir) if hasattr(paths, "mdx_models_dir") else folder)
    except OSError:
        free = None
    if free is not None and free < needed:
        raise HFInstallError("no_space", f"{free} < {needed}", needed=human_size(needed), free=human_size(free))


class _ModelRefused(HFInstallError):
    def __init__(self, model: M.CardModel):
        Exception.__init__(self, model.message)
        self.code = "not_installable"
        self.detail = model.problem or model.group or ""
        self.message = model.message


def _model_refusal(model: M.CardModel) -> HFInstallError:
    return _ModelRefused(model)


def _free_space(folder: Path) -> int:
    folder = Path(folder)
    while not folder.exists() and folder.parent != folder:
        folder = folder.parent
    return shutil.disk_usage(folder).free


def early_check(fetched: FetchedCard, f: M.CardFile, timeout: float = HEAD_TIMEOUT) -> None:
    """Hugging Face's own size and, for a large file, SHA-256 (``X-Linked-Size`` and
    ``X-Linked-ETag`` on the first answer) against the card's, before a byte is downloaded. Only an
    early warning: a missing header or a failed ask lets the download go on, where the size and the
    SHA-256 are checked for real."""
    url = hf_link.resolve_url(fetched.folder_link, f.name, fetched.revision)
    headers = None
    try:
        response = open_url(url, _NoRedirects(), timeout, method="HEAD")
        headers = response.headers
        response.close()
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307, 308):
            headers = e.headers
        else:
            raise _http_error(e, missing="hf_disagrees") from None
    except (urllib.error.URLError, OSError, ValueError):
        return
    if headers is None:
        return
    size = (headers.get(SIZE_HEADER) or "").strip()
    if size.isdigit() and int(size) != f.size:
        raise HFInstallError("hf_disagrees", f"{f.name}: size {size} != {f.size}", name=f.name)
    etag = (headers.get(ETAG_HEADER) or "").strip().strip('"').lower()
    if etag.startswith("w/"):
        return
    if re.fullmatch(r"[0-9a-f]{64}", etag) and etag != f.sha256:
        raise HFInstallError("hf_disagrees", f"{f.name}: sha256 {etag} != {f.sha256}", name=f.name)


# ==================================================================================================
# the download
# ==================================================================================================
def downloads_root(paths) -> Path:
    return Path(paths.user_data_dir) / DOWNLOADS_FOLDER


def remove_stale(paths, days: int = STALE_DAYS, now: float | None = None) -> int:
    """Remove part files and leftover private folders older than ``days``. Returns how many."""
    root = downloads_root(paths)
    if not root.is_dir():
        return 0
    limit = (now or time.time()) - days * 86400
    removed = 0
    for entry in root.iterdir():
        try:
            if entry.is_symlink():
                continue
            if entry.stat().st_mtime >= limit:
                continue
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink()
            removed += 1
        except OSError:
            continue
    return removed


def _download(url, dest, **kwargs):
    from uvr6.models import download

    return download.download_to_part(url, dest, **kwargs)


def download_model(fetched: FetchedCard, model: M.CardModel, paths, *, cancel=None, progress=None,
                   check_early: bool = True, transfer: Callable | None = None) -> Downloaded:
    """Fetch every file of ``model``, smallest first, into a fresh private folder. Each file is a
    resumable part named by its SHA-256 (so a stopped download goes on after a restart and a part is
    never taken for another file), checked for its exact size and SHA-256, then moved under its card
    name. Raises HFInstallError or the download module's errors."""
    from uvr6.models import catalog, download

    root = downloads_root(paths)
    root.mkdir(parents=True, exist_ok=True)
    folder = root / f"install-{uuid.uuid4().hex[:12]}"
    folder.mkdir()
    fetch = transfer or _download
    files = sorted(model.files, key=lambda f: f.size)
    done: dict = {}
    try:
        for index, f in enumerate(files):
            if check_early:
                early_check(fetched, f)
            url = hf_link.resolve_url(fetched.folder_link, f.name, fetched.revision)
            part_dest = root / f"{f.sha256}.bin"
            part = fetch(url, part_dest, cancel=cancel, progress=progress, expected_size=f.size,
                         checksum=("sha256", f.sha256), allowed_hosts=catalog.HUGGING_FACE_HOSTS,
                         max_bytes=f.size, file_index=index, file_count=len(files))
            final = folder / f.name
            download.install_part(part, final)
            done[f.name] = final
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return Downloaded(folder=folder, model=model, files=done)


# ==================================================================================================
# the install
# ==================================================================================================
@dataclass
class Prepared:
    """What the install will do, decided from the files themselves."""
    downloaded: Downloaded
    info: object                  # installer.Inspection of the model file
    arch: str
    kind: str
    name: str                     # the file name in UVR's folder
    params: dict | None
    existing: object              # installer.Existing


def _config_rate(path: Path) -> int | None:
    """The sample rate a config states (``audio.sample_rate``), None when it states none. Read with
    the same safe loader every config gets."""
    import yaml

    from uvr6.models.metadata import _YAML_LOADER

    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.load(fh, Loader=_YAML_LOADER)
    except Exception:
        return None
    audio = data.get("audio") if isinstance(data, dict) else None
    rate = audio.get("sample_rate") if isinstance(audio, dict) else None
    return rate if isinstance(rate, int) and not isinstance(rate, bool) else None


def prepare(downloaded: Downloaded, registry, metadata, paths) -> Prepared:
    """Read the downloaded weights with the installer's inspection and check them against the card.
    Raises HFInstallError("files_disagree") where they differ."""
    from uvr6.models import installer as I

    model = downloaded.model
    path = str(downloaded.model_path)
    refused = I.scan_refusal(path)
    if refused:
        raise HFInstallError("files_disagree", refused, what=refused)
    info = I.inspect(path, metadata)
    if info.error:
        raise HFInstallError("files_disagree", info.error, what=info.error)
    kind = model.network
    if info.kind is not None and info.kind != kind:
        raise HFInstallError("files_disagree", f"card {kind}, file {info.kind}",
                             what=tr("the file is a {found} model, the card says {said}").format(found=info.kind, said=kind))
    if info.kind is None and info.candidates and kind not in info.candidates:
        raise HFInstallError("files_disagree", f"card {kind}, file one of {info.candidates}",
                             what=tr("the file can't be a {said} model").format(said=kind))
    arch = I.KIND_ARCH.get(kind)
    if arch is None:
        raise HFInstallError("unknown_network", kind)
    config = downloaded.config_path
    if I.kind_needs_config(kind):
        if config is None:
            raise HFInstallError("files_disagree", "no config", what=tr("the model needs a config and the card lists none"))
        problem = I.check_config(kind, str(config))
        if problem:
            raise HFInstallError("files_disagree", problem, what=problem)
        stated = _config_rate(config)
        if model.sample_rate_given and stated is not None and stated != model.sample_rate:
            raise HFInstallError("rate_disagrees", f"card {model.sample_rate}, config {stated}")
    name = I.install_name(arch, os.path.basename(path), info.probe)
    existing = I.check_existing(registry, arch, path, info.hash, name)
    # settings: UVR's own tables win for a model they know (a card never rewrites a known model's
    # settings), a config driven model otherwise gets the card's
    params = None
    if I.spec_of(arch).needs_settings:
        params = metadata.lookup(arch, info.hash) if info.hash else None
        if params is None:
            params = M.card_params(model, config_name=config.name if config is not None else None)
    return Prepared(downloaded=downloaded, info=info, arch=arch, kind=kind, name=name, params=params, existing=existing)


def install_prepared(prepared: Prepared, registry, metadata, paths, *, target_name: str | None = None,
                     progress: Callable[[str], None] | None = None, load: bool = True):
    """The staged, transactional install of the verified files (``installer.install`` with Move:
    the private folder empties only after the model is in place). The private folder goes either way."""
    from uvr6.models import installer as I

    d = prepared.downloaded
    try:
        return I.install(str(d.model_path), prepared.arch, prepared.kind, registry, metadata, paths, move=True,
                         target_name=target_name or prepared.name, probe=dict(prepared.info.probe),
                         config_source=str(d.config_path) if d.config_path is not None else None,
                         params=prepared.params, progress=progress, load=load)
    finally:
        shutil.rmtree(d.folder, ignore_errors=True)


def discard(downloaded: Downloaded | None) -> None:
    """Remove a private folder that will not be installed (already installed, refused, cancelled)."""
    if downloaded is not None:
        shutil.rmtree(downloaded.folder, ignore_errors=True)


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


__all__ = ["REASONS", "HFInstallError", "FetchedCard", "Downloaded", "Prepared", "fetch_card", "check_model",
           "early_check", "download_model", "prepare", "install_prepared", "discard", "remove_stale",
           "downloads_root", "human_size", "open_url"]
