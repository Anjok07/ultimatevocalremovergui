"""The manifest of a network pack: what the pack says about itself, and the checks on it.

A pack is one ``.uvrpack`` file, a zip that holds, flat and with no folders:

    manifest.json    this description, as canonical JSON (sorted keys, no spaces, UTF-8)
    manifest.sig     the 64 byte Ed25519 signature of the manifest
    <name>.py        the module or modules of the network
    <name>.txt/.md   optional notes (a licence text), never run

The signature covers the manifest and the manifest covers every other file by its SHA-256, so one
signature vouches for the whole pack. The manifest must be stored exactly in its canonical form:
there is then only one way to write a given manifest, and nothing can hide in a second spelling.

Nothing here imports torch or runs pack code. This module only reads and judges text.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

from uvr6.translate import tr_noop


FORMAT = 1
PACK_SUFFIX = ".uvrpack"
MANIFEST_NAME = "manifest.json"
SIGNATURE_NAME = "manifest.sig"

# What is signed is this line followed by the manifest's bytes. The line ties a signature to its
# purpose: a signature made for a pack can never pass as one for anything else the signing key may
# sign later (a revocation file), and the other way round.
SIGN_PREFIX = b"UVR6 network pack v1\n"

MAX_PACK_BYTES = 16 * 1024 * 1024          # the whole .uvrpack file (code only, the weights are a model file)
MAX_FILE_BYTES = 4 * 1024 * 1024           # one file inside it, unpacked
MAX_MANIFEST_BYTES = 256 * 1024
MAX_FILES = 64

# The libraries a pack may ask for. Every one is bundled with UVR6 and is what the built in variant
# modules use themselves. beartype is bundled too but is left out on purpose: it evaluates
# annotation strings as code, which is a way around the code check.
ALLOWED_LIBRARIES = frozenset({"torch", "numpy", "einops", "rotary_embedding_torch"})

FILE_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]{0,63}$")
MODULE_STEM = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,47}$")
PACK_ID = re.compile(r"^[a-z][a-z0-9_]{1,39}$")
VARIANT_NAME = re.compile(r"^[a-z][a-z0-9_]{1,47}$")
# Every check uses fullmatch: "$" alone also matches before a final newline, so "1.0.0\n" would
# pass as a second spelling of 1.0.0.
KIND_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ()._+\-]{0,47}$")
VERSION_TEXT = re.compile(r"^[0-9]{1,6}(\.[0-9]{1,6}){0,3}$")
SHA256_TEXT = re.compile(r"^[0-9a-f]{64}$")
FILE_SUFFIXES = (".py", ".txt", ".md")

FIELDS = ("format", "id", "name", "version", "provides", "entry", "modules", "min_uvr", "max_uvr", "requires",
          "source", "licence", "credits", "parity", "files")

# One plain sentence per reason a pack is refused. The loader logs the detail beside it.
REASONS = {
    "unreadable": tr_noop("The network pack could not be read. Download it again."),
    "too_big": tr_noop("The file is far larger than a network pack is, so UVR did not open it."),
    "not_a_pack": tr_noop("The file is not a UVR network pack."),
    "unsafe_name": tr_noop("The network pack holds a file with an unsafe name, so UVR did not load it."),
    "unsigned": tr_noop("The network pack is not signed, so UVR did not load it."),
    "no_trusted_keys": tr_noop("This UVR has no signing key for network packs yet, so no pack can be loaded."),
    "bad_signature": tr_noop("The network pack's signature does not match, so UVR did not load it. Download it again."),
    "bad_manifest": tr_noop("The network pack's description is not in the form UVR knows, so UVR did not load it."),
    "file_list": tr_noop("The files in the network pack are not the ones its description lists, so UVR did not load it."),
    "bad_hash": tr_noop("A file in the network pack was changed after it was signed, so UVR did not load it."),
    "needs_newer_uvr": tr_noop("The network pack needs a newer UVR. Update UVR first."),
    "needs_older_uvr": tr_noop("The network pack was made for an older UVR and does not run on this one."),
    "older_than_installed": tr_noop("A newer version of this network pack was already used here, so UVR did not load the older one."),
    "same_version_differs": tr_noop("This network pack differs from the one with the same version used here before, so UVR did not load it."),
    "builtin_name": tr_noop("UVR already has this network built in, so the pack is not needed and was not loaded."),
    "name_taken": tr_noop("Another network pack already provides this network, so UVR did not load the second one."),
    "library": tr_noop("The network pack asks for a library UVR does not include, so UVR did not load it."),
    "forbidden_code": tr_noop("The network pack's code does something a network has no need to do, so UVR did not load it."),
    "revoked_key": tr_noop("The key that signed this network pack was withdrawn, so UVR did not load it."),
    "revoked_pack": tr_noop("This network pack was withdrawn, so UVR did not load it."),
    "load_failed": tr_noop("The network pack was verified but its code failed to start, so UVR did not load it."),
    "wrong_variants": tr_noop("The network pack does not provide what its description says, so UVR did not load it."),
    "unrecorded": tr_noop("UVR could not write down which network packs it used, so it did not load the pack."),
}


class PackRefused(Exception):
    """A pack UVR will not load. ``reason`` is the one line for the user, ``code`` the short name
    of the reason (stable, for the log), ``detail`` what exactly was found."""

    def __init__(self, code: str, detail: str = ""):
        self.code = code
        self.reason = REASONS.get(code, REASONS["not_a_pack"])
        self.detail = detail
        super().__init__(self.reason)


@dataclass(frozen=True)
class Provided:
    variant: str                         # the ModelVariant name the pack registers
    kind: str                            # its installer kind (the metadata model type)


@dataclass(frozen=True)
class Manifest:
    id: str
    name: str
    version: str
    provides: tuple[Provided, ...]
    entry: str                           # the module file that holds PACK_VARIANTS
    modules: tuple[str, ...]             # every module file, in the order they are loaded (the entry last)
    min_uvr: str
    max_uvr: str
    requires: tuple[str, ...]
    source: str
    licence: str
    credits: str
    parity: str
    files: dict                          # file name -> sha256 (hexadecimal)
    sha256: str                          # of the manifest's own bytes: the pack's identity

    @property
    def version_tuple(self) -> tuple[int, ...]:
        return parse_version(self.version)

    @property
    def variant_names(self) -> tuple[str, ...]:
        return tuple(p.variant for p in self.provides)

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(p.kind for p in self.provides)


def canonical_bytes(data: dict) -> bytes:
    """The one way a manifest is written: sorted keys, no spaces, UTF-8."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def signing_message(manifest_bytes: bytes) -> bytes:
    return SIGN_PREFIX + bytes(manifest_bytes)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_version(text: str) -> tuple[int, ...]:
    """A version such as "6.0.1" as four numbers. Only digits and dots are accepted."""
    if not isinstance(text, str) or not VERSION_TEXT.fullmatch(text):
        raise ValueError(f"not a version: {text!r}")
    parts = [int(p) for p in text.split(".")]
    return tuple(parts + [0] * (4 - len(parts)))


def app_version_tuple(text: str) -> tuple[int, ...]:
    """The numbers of UVR's own version string ("v6.0.0-dev" is 6.0.0)."""
    found = re.match(r"^v?([0-9]+(?:\.[0-9]+){0,3})", str(text).strip())
    if not found:
        raise ValueError(f"not a UVR version: {text!r}")
    return parse_version(found.group(1))


def safe_file_name(name) -> bool:
    """Whether a name inside a pack is a plain file name: no folder, no drive, no dots that climb."""
    if not isinstance(name, str) or not FILE_NAME.fullmatch(name):
        return False
    if ".." in name or name.startswith(".") or name.endswith("."):
        return False
    return True


def _text(data: dict, key: str, limit: int, required: bool = True) -> str:
    value = data.get(key)
    if not isinstance(value, str) or len(value) > limit or (required and not value.strip()):
        raise PackRefused("bad_manifest", f"the field {key!r} is missing, empty, too long or not text")
    return value


def parse_manifest(raw: bytes) -> Manifest:
    """Read and judge the manifest's bytes. Raises PackRefused with the reason. The caller has
    already checked the signature over these same bytes."""
    if len(raw) > MAX_MANIFEST_BYTES:
        raise PackRefused("bad_manifest", "the manifest is larger than any manifest needs to be")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as e:
        raise PackRefused("bad_manifest", f"the manifest is not JSON ({type(e).__name__})") from None
    if not isinstance(data, dict):
        raise PackRefused("bad_manifest", "the manifest is not a JSON object")
    try:
        canonical = canonical_bytes(data)
    except (TypeError, ValueError, RecursionError):
        raise PackRefused("bad_manifest", "the manifest cannot be written back as JSON") from None
    if canonical != raw:
        raise PackRefused("bad_manifest", "the manifest is not stored in its canonical form")
    if set(data) != set(FIELDS):
        odd = sorted(set(data) ^ set(FIELDS))
        raise PackRefused("bad_manifest", f"fields missing or not known: {', '.join(map(str, odd))}")
    # the plain int 1 and nothing else: 1.0 and true compare equal to 1 and would be a second spelling
    if type(data["format"]) is not int or data["format"] != FORMAT:
        raise PackRefused("bad_manifest", f"pack format {data['format']!r}, this UVR reads format {FORMAT}")

    pack_id = _text(data, "id", 40)
    if not PACK_ID.fullmatch(pack_id):
        raise PackRefused("bad_manifest", f"the pack id {pack_id!r} is not lower case letters, digits and underscores")
    name = _text(data, "name", 80)
    version = _text(data, "version", 32)
    min_uvr = _text(data, "min_uvr", 32)
    max_uvr = _text(data, "max_uvr", 32)
    for label, value in (("version", version), ("min_uvr", min_uvr), ("max_uvr", max_uvr)):
        if not VERSION_TEXT.fullmatch(value):
            raise PackRefused("bad_manifest", f"{label} {value!r} is not a version of digits and dots")
    if parse_version(min_uvr) > parse_version(max_uvr):
        raise PackRefused("bad_manifest", "min_uvr is above max_uvr")
    source = _text(data, "source", 300)
    if not source.startswith("https://") or any(ch.isspace() for ch in source):
        raise PackRefused("bad_manifest", "the source must be an https address")
    licence = _text(data, "licence", 200)
    credits = _text(data, "credits", 2000)
    parity = _text(data, "parity", 4000)

    files = data["files"]
    if not isinstance(files, dict) or not files or len(files) > MAX_FILES:
        raise PackRefused("bad_manifest", "the file list is missing, empty or too long")
    seen = set()
    for file_name, digest in files.items():
        if not safe_file_name(file_name) or not file_name.lower().endswith(FILE_SUFFIXES):
            raise PackRefused("unsafe_name", f"the manifest lists the file name {file_name!r}")
        if file_name.lower() in (MANIFEST_NAME, SIGNATURE_NAME) or file_name.lower() in seen:
            raise PackRefused("bad_manifest", f"the file name {file_name!r} is taken or listed twice")
        seen.add(file_name.lower())
        if not isinstance(digest, str) or not SHA256_TEXT.fullmatch(digest):
            raise PackRefused("bad_manifest", f"the sha256 of {file_name!r} is not 64 lower case hexadecimal characters")

    modules = data["modules"]
    if not isinstance(modules, list) or not modules or not all(isinstance(m, str) for m in modules):
        raise PackRefused("bad_manifest", "the module list is missing or empty")
    if len(set(modules)) != len(modules):
        raise PackRefused("bad_manifest", "a module is listed twice")
    for module in modules:
        if module not in files or not module.endswith(".py") or not MODULE_STEM.fullmatch(module[:-3]):
            raise PackRefused("bad_manifest", f"the module {module!r} is not a listed .py file with a plain name")
    python_files = sorted(f for f in files if f.lower().endswith(".py"))
    if python_files != sorted(modules):
        raise PackRefused("bad_manifest", "every .py file of the pack must be in the module list")
    entry = _text(data, "entry", 64)
    if entry != modules[-1]:
        raise PackRefused("bad_manifest", "the entry must be the last module of the module list")

    provides = data["provides"]
    if not isinstance(provides, list) or not provides or len(provides) > 16:
        raise PackRefused("bad_manifest", "the pack must say which networks it provides")
    provided = []
    for item in provides:
        if not isinstance(item, dict) or set(item) != {"variant", "kind"}:
            raise PackRefused("bad_manifest", "each provided network needs a variant and a kind, nothing else")
        variant, kind = item["variant"], item["kind"]
        if not isinstance(variant, str) or not VARIANT_NAME.fullmatch(variant):
            raise PackRefused("bad_manifest", f"the variant name {variant!r} is not lower case letters, digits and underscores")
        if not isinstance(kind, str) or not KIND_NAME.fullmatch(kind) or kind != kind.strip():
            raise PackRefused("bad_manifest", f"the kind {kind!r} is not a plain name")
        provided.append(Provided(variant, kind))
    if len({p.variant for p in provided}) != len(provided) or len({p.kind.lower() for p in provided}) != len(provided):
        raise PackRefused("bad_manifest", "a variant or a kind is provided twice")

    requires = data["requires"]
    if not isinstance(requires, list) or not all(isinstance(r, str) for r in requires) or len(set(requires)) != len(requires):
        raise PackRefused("bad_manifest", "the required libraries are not a list of names")

    return Manifest(id=pack_id, name=name, version=version, provides=tuple(provided), entry=entry,
                    modules=tuple(modules), min_uvr=min_uvr, max_uvr=max_uvr, requires=tuple(requires),
                    source=source, licence=licence, credits=credits, parity=parity,
                    files=dict(files), sha256=sha256_hex(raw))


def check_version_range(manifest: Manifest, app_version: str) -> None:
    """Refuse a pack this UVR is too old or too new for. Both ends of the range are allowed."""
    try:
        app = app_version_tuple(app_version)
    except ValueError:
        raise PackRefused("needs_newer_uvr", f"UVR's own version {app_version!r} could not be read") from None
    if app < parse_version(manifest.min_uvr):
        raise PackRefused("needs_newer_uvr", f"the pack needs UVR {manifest.min_uvr} or newer, this is {app_version}")
    if app > parse_version(manifest.max_uvr):
        raise PackRefused("needs_older_uvr", f"the pack runs up to UVR {manifest.max_uvr}, this is {app_version}")


def check_libraries(manifest: Manifest) -> None:
    extra = sorted(set(manifest.requires) - ALLOWED_LIBRARIES)
    if extra:
        raise PackRefused("library", f"the pack requires {', '.join(extra)}, UVR allows {', '.join(sorted(ALLOWED_LIBRARIES))}")


__all__ = ["FORMAT", "PACK_SUFFIX", "MANIFEST_NAME", "SIGNATURE_NAME", "SIGN_PREFIX", "ALLOWED_LIBRARIES", "FIELDS",
           "REASONS", "PackRefused", "Provided", "Manifest", "canonical_bytes", "signing_message", "sha256_hex",
           "parse_version", "app_version_tuple", "safe_file_name", "parse_manifest", "check_version_range",
           "check_libraries", "MAX_PACK_BYTES", "MAX_FILE_BYTES", "MAX_MANIFEST_BYTES", "MAX_FILES", "FILE_SUFFIXES"]
