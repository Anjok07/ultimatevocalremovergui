"""The Hugging Face link reader: what a person pastes, read as an owner, a repository, a revision and
a folder. A pure module, no network: UVR builds every address it asks for itself, from these parts
and the bare file names of a model card (``uvr6.models.model_card``).

Accepted, all read the same way:

    https://huggingface.co/owner/repo                      revision main, top folder
    the same with a trailing slash, a query or a fragment  (both dropped)
    https://huggingface.co/owner/repo/tree/<rev>           revision <rev>
    https://huggingface.co/owner/repo/tree/<rev>/<folder>  and that folder
    https://huggingface.co/owner/repo/blob/<rev>/<file>    and the file is remembered
    https://huggingface.co/owner/repo/resolve/<rev>/<sub>/<file>
    hf.co, www., http:// (made https), no scheme at all, owner/repo, spaces and quotes around it

Refused: datasets and Spaces, other hosts, a user name, a port, percent encoding (an encoded
slash is how a path climbs), ``..``, names outside Hugging Face's rules, a revision with a slash.

``redirect_problem`` is the rule a download follows a redirect by. It only
judges an address, it never opens one.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import quote, urljoin, urlsplit

from uvr6.models.model_card import CARD_NAME, plain_name_problem
from uvr6.translate import tr, tr_noop

HOST = "huggingface.co"
HOSTS = ("huggingface.co", "www.huggingface.co", "hf.co", "www.hf.co")
# where Hugging Face sends a download: its own two domains, and nothing that only looks like them
REDIRECT_DOMAINS = ("huggingface.co", "hf.co")
MAX_LINK_CHARS = 500
MAX_FOLDER_PARTS = 4
MAX_REDIRECTS = 5
DEFAULT_REVISION = "main"

REPO_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
REVISION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")
COMMIT = re.compile(r"[0-9a-f]{40}")
# Hugging Face's own pages, never an owner of a model
NOT_OWNERS = frozenset({"datasets", "spaces", "models", "api", "docs", "blog", "settings", "login", "join",
                        "organizations", "collections", "papers", "tasks", "learn", "new", "search", "posts",
                        "pricing", "enterprise", "chat", "notifications"})
QUOTES = " \t\r\n\"'`<>“”‘’«»"

REASONS = {
    "empty": tr_noop("Paste the link of a model's Hugging Face page."),
    "not_hf": tr_noop("That isn't a Hugging Face link. Paste the link of the model's page on huggingface.co."),
    "dataset": tr_noop("That link is a dataset or a Space, not a model page."),
    "not_model_page": tr_noop("That link isn't a model page. Paste the link of the model's page, or of a folder or a file in it."),
    "branch": tr_noop("UVR installs from a model's main page or a plain branch."),
    "bad_link": tr_noop("UVR can't read this link. Copy it again from the model's page."),
}


class LinkRefused(Exception):
    """A link UVR will not read. ``reason`` is the one line for the user (English, translated where
    it is shown, or read ``message``), ``code`` its short stable name, ``detail`` for the log."""

    def __init__(self, code: str, detail: str = ""):
        self.code = code if code in REASONS else "bad_link"
        self.reason = REASONS[self.code]
        self.detail = detail
        super().__init__(self.reason)

    @property
    def message(self) -> str:
        return tr(self.reason)


@dataclass(frozen=True)
class HFLink:
    owner: str
    repo: str
    revision: str = DEFAULT_REVISION
    subfolder: str = ""           # "" for the top of the repository, else parts joined by "/"
    file_name: str = ""           # the file a blob or resolve link named: it selects a model, it is never fetched

    @property
    def repo_id(self) -> str:
        return f"{self.owner}/{self.repo}"

    @property
    def page(self) -> str:
        """The page as the summary shows it, plain ASCII: ``huggingface.co/owner/repo``."""
        return f"{HOST}/{self.owner}/{self.repo}"

    @property
    def page_url(self) -> str:
        return f"https://{HOST}/{self.owner}/{self.repo}"

    def top(self) -> "HFLink":
        """The same page and revision at the top folder (where UVR looks once more for a card)."""
        return HFLink(self.owner, self.repo, self.revision)


def _show(value, limit: int = 80) -> str:
    text = ascii(value)
    return text if len(text) <= limit else text[:limit] + "..."


def repo_name_problem(name: str) -> str:
    """"" when ``name`` is an owner or a repository name by Hugging Face's rules, else why not."""
    if not REPO_NAME.fullmatch(name):
        return "not letters, digits, dot, underscore and hyphen, starting with a letter or a digit"
    if ".." in name or "--" in name:
        return "it holds .. or --"
    if name.endswith((".", "-")):
        return "it ends with a dot or a hyphen"
    return ""


def revision_problem(revision: str) -> str:
    if not isinstance(revision, str) or not REVISION.fullmatch(revision):
        return "not a plain branch, tag or commit"
    if ".." in revision or revision.endswith((".", ".lock")):
        return "not a plain branch, tag or commit"
    return ""


def is_commit(text) -> bool:
    """Whether ``text`` is a full commit hash (what ``X-Repo-Commit`` carries)."""
    return isinstance(text, str) and COMMIT.fullmatch(text) is not None


def _strip(text: str) -> str:
    previous = None
    while previous != text:
        previous = text
        text = text.strip(QUOTES)
    return text


def read_link(text) -> HFLink:
    """Read a pasted link. Raises LinkRefused with the reason."""
    if not isinstance(text, str):
        raise LinkRefused("empty", "no text")
    text = _strip(text)
    if not text:
        raise LinkRefused("empty", "the link is empty")
    if len(text) > MAX_LINK_CHARS:
        raise LinkRefused("bad_link", f"the link is {len(text)} characters, at most {MAX_LINK_CHARS}")
    if not text.isascii() or any(not ("\x21" <= ch <= "\x7e") for ch in text):
        raise LinkRefused("bad_link", f"the link holds a space or a character outside ASCII: {_show(text)}")
    if "\\" in text:
        raise LinkRefused("bad_link", "the link holds a backslash")

    low = text.lower()
    if low.startswith("http://"):
        text = "https://" + text[len("http://"):]          # never asked over http: made https first
    elif "://" in low:
        if not low.startswith("https://"):
            raise LinkRefused("not_hf", f"the scheme of {_show(text)} is not https")
    elif low.startswith("//") or ":" in text.split("/", 1)[0]:
        raise LinkRefused("not_hf", f"{_show(text)} is not a web address")
    else:
        first = text.split("/", 1)[0].lower()
        if first in HOSTS:
            text = "https://" + text
        elif "." not in first and text.count("/") == 1:
            text = f"https://{HOST}/{text}"                  # owner/repo
        else:
            raise LinkRefused("not_hf", f"{_show(text)} is not on huggingface.co")

    try:
        parts = urlsplit(text)
    except ValueError:
        raise LinkRefused("bad_link", f"{_show(text)} is not a readable address") from None
    netloc = parts.netloc
    if "@" in netloc:
        raise LinkRefused("bad_link", "the link carries a user name")
    if ":" in netloc:
        raise LinkRefused("bad_link", "the link names a port")
    host = netloc.lower()
    if host not in HOSTS:
        raise LinkRefused("not_hf", f"the host {_show(host)} is not Hugging Face")
    path = parts.path
    if "%" in path:
        raise LinkRefused("bad_link", "the link's path is percent encoded")

    segments = path.split("/")
    if segments and segments[0] == "":
        segments = segments[1:]
    while segments and segments[-1] == "":
        segments = segments[:-1]                            # trailing slashes
    if not segments:
        raise LinkRefused("not_model_page", "the link is Hugging Face's home page")
    if any(s == "" for s in segments):
        raise LinkRefused("bad_link", "the link's path has an empty part (//)")
    if any(s in (".", "..") for s in segments):
        raise LinkRefused("bad_link", "the link's path climbs (. or ..)")
    if segments[0].lower() in ("datasets", "spaces"):
        raise LinkRefused("dataset", f"the link is under /{segments[0]}/")
    if segments[0].lower() in NOT_OWNERS or len(segments) < 2:
        raise LinkRefused("not_model_page", f"{_show(path)} is not a model page")

    owner, repo = segments[0], segments[1]
    for label, name in (("owner", owner), ("repository", repo)):
        problem = repo_name_problem(name)
        if problem:
            raise LinkRefused("bad_link", f"the {label} {_show(name)}: {problem}")
    rest = segments[2:]
    if not rest:
        return HFLink(owner, repo)

    action = rest[0]
    if action not in ("tree", "blob", "resolve") or len(rest) < 2:
        raise LinkRefused("not_model_page", f"the link goes to /{_show(action)} of the page")
    revision = rest[1]
    if revision == "refs":
        raise LinkRefused("branch", "the revision is a ref with a slash (refs/...)")
    problem = revision_problem(revision)
    if problem:
        raise LinkRefused("branch", f"the revision {_show(revision)}: {problem}")
    tail = rest[2:]
    file_name = ""
    if action in ("blob", "resolve"):
        if not tail:
            raise LinkRefused("not_model_page", f"the {action} link names no file")
        file_name = tail[-1]
        tail = tail[:-1]
        problem = plain_name_problem(file_name)
        if problem:
            raise LinkRefused("bad_link", f"the file {_show(file_name)}: {problem}")
    if len(tail) > MAX_FOLDER_PARTS:
        raise LinkRefused("bad_link", f"the folder is more than {MAX_FOLDER_PARTS} levels deep")
    for part in tail:
        problem = plain_name_problem(part)
        if problem:
            raise LinkRefused("bad_link", f"the folder {_show(part)}: {problem}")
    return HFLink(owner, repo, revision, "/".join(tail), file_name)


def resolve_url(link: HFLink, name: str, revision: str | None = None) -> str:
    """The address of the file ``name`` in the link's folder, at ``revision`` (the commit read from
    the card's answer) or the link's own revision. Every part is checked again and percent encoded,
    so nothing in it can add a part to the path. Raises ValueError for a part that is not plain."""
    rev = link.revision if revision is None else revision
    if not is_commit(rev) and revision_problem(rev):
        raise ValueError(f"the revision {_show(rev)} is not a plain branch, tag or commit")
    for label, value in (("owner", link.owner), ("repository", link.repo)):
        if repo_name_problem(value):
            raise ValueError(f"the {label} {_show(value)} is not a Hugging Face name")
    folder = [p for p in link.subfolder.split("/") if p] if link.subfolder else []
    if len(folder) > MAX_FOLDER_PARTS or any(plain_name_problem(p) for p in folder):
        raise ValueError(f"the folder {_show(link.subfolder)} is not plain")
    if plain_name_problem(name):
        raise ValueError(f"the file {_show(name)} is not a plain file name")
    parts = [link.owner, link.repo, "resolve", rev, *folder, name]
    return f"https://{HOST}/" + "/".join(quote(p, safe="") for p in parts)


def card_url(link: HFLink, revision: str | None = None) -> str:
    """The address of the folder's ``uvr.json``."""
    return resolve_url(link, CARD_NAME, revision)


def redirect_problem(url: str) -> str:
    """"" when a download may follow a redirect to ``url`` (already made absolute), else why not:
    https only, no user name, no port but 443, a host of Hugging Face's own domains, never an IP
    address, localhost or a name outside ASCII."""
    if not isinstance(url, str) or not url.isascii() or any(ch.isspace() for ch in url) or "\\" in url:
        return "the address is not plain ASCII"
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return "the address is not readable"
    if parts.scheme != "https":
        return "the address is not https"
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        return "the address carries a user name"
    if port not in (None, 443):
        return f"the address names the port {port}"
    host = (parts.hostname or "").lower()
    if not host or host == "localhost" or re.fullmatch(r"[0-9.]+", host) or ":" in host:
        return f"the host {_show(host)} is an address, not a name"
    if not re.fullmatch(r"[a-z0-9.-]+", host) or host.endswith("."):
        return f"the host {_show(host)} is not a plain name"
    if not any(host == domain or host.endswith("." + domain) for domain in REDIRECT_DOMAINS):
        return f"the host {host} is not Hugging Face's"
    return ""


def next_hop(current: str, location: str) -> str:
    """The absolute address a redirect's ``Location`` names. Hugging Face sends small files a
    relative one, so it is resolved against the current address before its host is checked."""
    return urljoin(current, str(location).strip())


__all__ = ["HOST", "HOSTS", "REDIRECT_DOMAINS", "MAX_REDIRECTS", "REASONS", "LinkRefused", "HFLink", "read_link",
           "resolve_url", "card_url", "redirect_problem", "next_hop", "is_commit", "repo_name_problem",
           "revision_problem"]
