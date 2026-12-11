"""Loading a network pack: every check first, then the code, from memory.

The order, and nothing of the pack runs before the last step:

    1. the file is read once into memory (a size limit applies), must be a zip and nothing else
       (no bytes in front of it or after it), and is opened as one
    2. every name in the zip must be a plain file name (no folders, no "..", no drive)
    3. the signature over the manifest's bytes must match a trusted key
    4. the manifest must be in the form UVR knows, in its canonical spelling
    5. the files in the zip must be exactly the ones the manifest lists, each with its SHA-256
    6. neither the signing key (by fingerprint or as the key itself) nor the pack may be revoked
    7. this UVR's version must be inside the pack's range
    8. the pack must not be older than one already used here (see ``Replay`` below)
    9. the pack must not claim the name of a built in network, or of another pack
    10. its libraries must be on the allow list, and its code must pass ``scan.scan_source``
    11. the modules are compiled from the checked syntax trees and run under a private name, and
        the namespaces other models share (UVR's variant module, torch, numpy, einops) must come
        out of that run unchanged
    12. what ``PACK_VARIANTS`` declares must be exactly ModelVariant objects with plain fields,
        and UVR registers fresh copies of them as pack variants, which never override a built in
        network (``resolve`` asks a pack only for a model no built in network takes)
    13. the version is recorded (read again and compared under a lock, never lowered), and a
        record that cannot be written refuses the pack

The bytes that are checked are the bytes that run. The file on disk is read once, at step 1, and
never again: swapping it after the check changes nothing.

Replay: an attacker who cannot sign may still hold an old pack that was signed and later fixed.
So the highest version of each pack id that loaded here is written to ``installed.json`` beside
the packs, and a pack with a lower version is refused. The same version with different content is
refused too (a signed pack never changes without a new version). The record lives in the user's
own folder and is not signed: it stops a replay through a download, not someone who can already
write to that folder. It is written under a lock file beside it, read again and compared before
each write, so two UVR windows never lower it, and a load that cannot write it is refused.

Trusted keys come from ``uvr6.packs.trust``: the code keys built into ``uvr6.packs.keys``, changed by
the signed key change file when one passed its checks. Any one code key may sign a pack. A key
that was retired or revoked refuses every pack it signed. The ``trusted_keys`` parameter
replaces the built in list with the caller's own keys.
"""
from __future__ import annotations

import contextlib
import dataclasses
import importlib
import io
import json
import logging
import os
import secrets
import struct
import sys
import threading
import time
import types
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from uvr6.packs import ed25519, keys, scan, trust
from uvr6.packs.manifest import (ALLOWED_LIBRARIES, MANIFEST_NAME, MAX_FILE_BYTES, MAX_FILES, MAX_MANIFEST_BYTES,
                                 MAX_PACK_BYTES, PACK_SUFFIX, SIGNATURE_NAME, Manifest, PackRefused,
                                 check_libraries, check_version_range, parse_manifest, parse_version,
                                 safe_file_name, sha256_hex, signing_message)

log = logging.getLogger(__name__)

STATE_NAME = "installed.json"
REVOCATIONS_NAME = "revocations.json"          # reserved for the signed revocation file (see signed_revocations)
EXPORT_NAME = "PACK_VARIANTS"                  # what a pack's entry module must define

_lock = threading.RLock()
_packs_dir: Path | None = None
_LOADED: dict = {}                             # manifest sha256 -> LoadedPack, for this process
_REGISTERED: dict = {}                         # variant name -> (LoadedPack, ModelVariant)
_REFUSALS: dict = {}                           # asked name -> the last PackRefused for it
_PEEKS: dict = {}                              # (path, size, mtime) -> what the file claims, or None
_ASKED: dict = {}                              # (name, settings, folder listing) -> the refusal of a provide() that found nothing
_ALL_DONE: dict = {}                           # settings -> the folder listing after the last provide_all
_CACHE_LIMIT = 512

LOCK_WAIT = 5.0                                # seconds to wait for another UVR window that writes the record
LOCK_STALE = 30.0                              # a lock file older than this was left by a UVR that stopped


# ----------------------------------------------------------------------------------------------- revocation


@dataclass(frozen=True)
class Revocations:
    """What must no longer load: key fingerprints, and packs as (id, version, manifest sha256)
    where ``"*"`` matches any version or any sha256."""

    keys: frozenset = frozenset()
    packs: tuple = ()

    def key_revoked(self, fingerprint: str, public_key: bytes | None = None) -> bool:
        """True for the key's fingerprint, and also for the key itself in hexadecimal: both are 64
        hexadecimal characters, so pasting the key in place of its fingerprint must revoke it too."""
        listed = {str(k).strip().lower() for k in self.keys}
        if fingerprint.lower() in listed:
            return True
        return public_key is not None and bytes(public_key).hex().lower() in listed

    def pack_revoked(self, manifest: Manifest) -> bool:
        for entry in self.packs:
            try:
                pack_id, version, digest = entry
            except (TypeError, ValueError):
                continue
            if pack_id != manifest.id:
                continue
            if version not in ("*", manifest.version):
                continue
            if digest in ("*", manifest.sha256):
                return True
        return False

    def merged(self, other: "Revocations") -> "Revocations":
        return Revocations(keys=frozenset(self.keys) | frozenset(other.keys), packs=tuple(self.packs) + tuple(other.packs))


def builtin_revocations(keys_dir=None) -> Revocations:
    """What this build revokes, plus every key a key change retired (``uvr6.packs.trust``). The key
    change file is looked for in ``keys_dir`` (the packs folder when left out), and only while
    this build has a recovery key."""
    retired = trust.current(keys_dir).retired
    return Revocations(keys=frozenset(keys.REVOKED_KEYS) | retired, packs=tuple(keys.REVOKED_PACKS))


def signed_revocations(packs_dir=None, trusted_keys=None) -> Revocations:
    """The hook for a revocation list that reaches users without a new release. It returns an
    empty list: revoking means a release with ``keys.REVOKED_KEYS`` or ``keys.REVOKED_PACKS``
    filled in.

    The format it is reserved for: ``revocations.json`` beside the packs, downloaded like the model
    tables, in canonical JSON with a serial number, and ``revocations.sig`` over
    ``b"UVR6 pack revocations v1\\n"`` plus its bytes. The different first line means a pack
    signature can never pass as a revocation signature. A file with a lower serial than the last
    one seen would be ignored, so an old list cannot bring a revoked pack back. A list can only
    ever add refusals, so a forged or broken one can do no worse than be ignored."""
    return Revocations()


# ----------------------------------------------------------------------------------------------- what a load returns


@dataclass
class VerifiedPack:
    """A pack that passed every check, held in memory. Nothing of it has run."""

    manifest: Manifest
    files: dict                                  # file name -> bytes
    trees: dict                                  # module file name -> the checked syntax tree
    key_fingerprint: str
    signer_label: str = ""                       # the role label of the signing key ("code-1"), "" when not known


@dataclass
class LoadedPack:
    manifest: Manifest
    path: str
    key_fingerprint: str
    module: object = None                        # the entry module
    variants: tuple = ()                         # the ModelVariant objects it registered
    module_names: tuple = field(default_factory=tuple)
    signer_label: str = ""                       # the role label of the signing key ("code-1"), "" when not known


# ----------------------------------------------------------------------------------------------- folders and state


def set_packs_dir(path) -> None:
    """Tell the loader where the packs are (the application calls this with ``paths.packs_dir``
    when the user data folder is not the default one)."""
    global _packs_dir
    _packs_dir = Path(path) if path else None


def packs_dir() -> Path:
    if _packs_dir is not None:
        return _packs_dir
    from uvr6.paths import AppPaths

    return AppPaths().packs_dir


def read_state(path) -> dict:
    """The highest version of each pack id that loaded here: ``{id: {"version", "sha256"}}``.
    A missing or damaged record reads as empty (and is logged), so a broken file never locks the
    user out of every pack."""
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return {}
    try:
        data = json.loads(raw.decode("utf-8"))
        packs = data["packs"]
        clean = {}
        for pack_id, entry in packs.items():
            parse_version(entry["version"])
            clean[str(pack_id)] = {"version": str(entry["version"]), "sha256": str(entry["sha256"])}
        return clean
    except Exception as e:  # noqa: BLE001 (any shape of damage reads as empty)
        log.warning("The network pack record %s could not be read (%s), starting it again.", path, type(e).__name__)
        return {}


@contextlib.contextmanager
def _state_lock(target: Path):
    """One writer of the record at a time, across UVR windows: a lock file made with O_EXCL beside
    the record and removed afterwards. A lock left by a UVR that stopped is taken over once stale.
    A lock that cannot be had refuses the load (``unrecorded``), it is never skipped."""
    lock = target.with_name(target.name + ".lock")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise PackRefused("unrecorded", f"the folder of {target} could not be made ({e})") from None
    deadline = time.monotonic() + LOCK_WAIT
    while True:
        try:
            handle = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except (FileExistsError, PermissionError):
            try:
                if time.time() - os.stat(lock).st_mtime > LOCK_STALE:
                    os.remove(lock)
                    continue
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise PackRefused("unrecorded", f"{lock} is held by another UVR window") from None
            time.sleep(0.05)
        except OSError as e:
            raise PackRefused("unrecorded", f"{lock} could not be made ({e})") from None
    try:
        os.close(handle)
        yield
    finally:
        try:
            os.remove(lock)
        except OSError:
            pass


def _record(path, manifest: Manifest) -> None:
    """Remember the pack's version as used here. Under the lock the record is read again and
    compared, so a version is never lowered (another UVR window may have recorded a newer one since
    this load's check), and it is written whole to a temporary file that then replaces the record.
    Raises PackRefused when the record is newer (``older_than_installed``, ``same_version_differs``)
    or cannot be written (``unrecorded``): with no record the replay rule would be off for good."""
    target = Path(path)
    entry = {"version": manifest.version, "sha256": manifest.sha256}
    with _lock, _state_lock(target):
        state = read_state(target)
        _check_replay(manifest, state)            # raises when the record is newer than this pack
        if state.get(manifest.id) == entry:
            return
        state[manifest.id] = entry
        text = json.dumps({"format": 1, "packs": state}, sort_keys=True, indent=1)
        partial = target.with_name(f"{target.name}.{os.getpid()}.{secrets.token_hex(4)}.part")
        try:
            with open(partial, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(partial, target)
        except OSError as e:
            try:
                os.remove(partial)
            except OSError:
                pass
            raise PackRefused("unrecorded", f"the network pack record {target} could not be written ({e})") from None


def _check_replay(manifest: Manifest, state: dict) -> None:
    seen = state.get(manifest.id)
    if not seen:
        return
    try:
        seen_version = parse_version(seen["version"])
    except (KeyError, ValueError):
        return
    if manifest.version_tuple < seen_version:
        raise PackRefused("older_than_installed", f"{manifest.id} {manifest.version} after {seen['version']} was used here")
    if manifest.version_tuple == seen_version and seen.get("sha256") != manifest.sha256:
        raise PackRefused("same_version_differs", f"{manifest.id} {manifest.version} has another manifest than the one used here before")


# ----------------------------------------------------------------------------------------------- reading the file


def read_pack_file(path) -> bytes:
    """The whole pack file, read once. Everything after this works on these bytes."""
    try:
        with open(path, "rb") as handle:
            data = handle.read(MAX_PACK_BYTES + 1)
    except OSError as e:
        raise PackRefused("unreadable", f"{path}: {e}") from None
    if len(data) > MAX_PACK_BYTES:
        raise PackRefused("too_big", f"{path} is over {MAX_PACK_BYTES} bytes")
    return data


def _read_entry(archive: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int) -> bytes:
    try:
        with archive.open(info) as handle:
            data = handle.read(limit + 1)
    except PackRefused:
        raise
    except Exception as e:  # noqa: BLE001 (a damaged zip fails in many ways, all of them mean unreadable)
        raise PackRefused("unreadable", f"{info.filename} could not be unpacked ({type(e).__name__})") from None
    if len(data) > limit:
        raise PackRefused("too_big", f"{info.filename} unpacks to more than {limit} bytes")
    return data


_LOCAL_HEADER = b"PK\x03\x04"
_END_RECORD = b"PK\x05\x06"
_END_RECORD_BYTES = 22


def _check_zip_bounds(data: bytes) -> None:
    """A pack is the zip and nothing else. zipfile accepts bytes in front of the archive (a program,
    say) and after it, and none of them is covered by the signature. So the first local header
    must be the first byte, the central directory must end exactly where the end record starts,
    and the end record (with its comment) must be the last bytes of the file. A zip64 archive has
    an extra record in between and is refused the same way (a pack is far below its sizes)."""
    if data[:4] != _LOCAL_HEADER:
        raise PackRefused("not_a_pack", "the file does not start with a zip entry")
    end = data.rfind(_END_RECORD)
    if end < 0 or len(data) - end < _END_RECORD_BYTES:
        raise PackRefused("not_a_pack", "the zip has no end record")
    _disk, _cd_disk, _here, _total, cd_size, cd_offset, comment_length = struct.unpack(
        "<HHHHIIH", data[end + 4:end + _END_RECORD_BYTES])
    if end + _END_RECORD_BYTES + comment_length != len(data):
        raise PackRefused("not_a_pack", "the file holds bytes after the end of the zip")
    if cd_offset + cd_size != end:
        raise PackRefused("not_a_pack", "the file holds bytes in front of the zip or between its parts")


def _key_bytes(key) -> bytes | None:
    if isinstance(key, (bytes, bytearray)):
        raw = bytes(key)
    elif isinstance(key, str):
        try:
            raw = bytes.fromhex(key.strip())
        except ValueError:
            return None
    else:
        return None
    return raw if len(raw) == ed25519.KEY_BYTES else None


def _trusted(trusted_keys, keys_dir=None) -> list:
    if trusted_keys is None:
        # every code key a signature is tried against. A retired or revoked one is still found
        # here, so its pack is refused by name (revoked_key) at the revocation step
        return [raw for _label, raw in trust.current(keys_dir).code]
    source = trusted_keys
    found = []
    for key in source:
        raw = _key_bytes(key)
        if raw is None:
            log.error("A network pack key in the trusted list is not 32 bytes of hexadecimal and was ignored.")
            continue
        found.append(raw)
    return found


# ----------------------------------------------------------------------------------------------- names


def _builtin_names() -> set:
    """Every name a built in variant answers to, in lower case: its name, its installer kind and
    its metadata model type. A variant a pack registered is not built in."""
    from uvr6.inference import variants as V

    V.load_catalog()
    names = set()
    for variant in V.VARIANTS:
        entry = _REGISTERED.get(variant.name)
        if (entry is not None and entry[1] is variant) or V.is_pack_variant(variant):
            continue
        names.add(str(variant.name).lower())
        names.add(str(variant.install_kind).lower())
        if variant.model_type:
            names.add(str(variant.model_type).lower())
    return names


def _check_names(manifest: Manifest) -> None:
    builtin = _builtin_names()
    for provided in manifest.provides:
        if provided.variant.lower() in builtin or provided.kind.lower() in builtin:
            raise PackRefused("builtin_name", f"{manifest.id} provides {provided.variant} ({provided.kind}), which UVR has built in")
    for name, (loaded, variant) in list(_REGISTERED.items()):
        if loaded.manifest.id == manifest.id:
            continue
        for provided in manifest.provides:
            if provided.variant == name or provided.kind.lower() == str(variant.install_kind).lower():
                raise PackRefused("name_taken", f"{manifest.id} provides {provided.variant} ({provided.kind}), "
                                                f"which the pack {loaded.manifest.id} already provides")


# ----------------------------------------------------------------------------------------------- the checks


class _Archive:
    """A pack's zip after steps 1 and 2: opened from the bytes in memory, every name judged, a
    manifest known to be there. Nothing of it has been unpacked yet. Every check of a pack
    starts here."""

    def __init__(self, archive: zipfile.ZipFile, infos: list, by_name: dict):
        self.archive = archive
        self.infos = infos
        self.by_name = by_name                   # lower case name -> its entry

    @property
    def has_signature(self) -> bool:
        return SIGNATURE_NAME in self.by_name

    def check_spelling(self) -> None:
        """manifest.json, and manifest.sig when there is one, must be written in lower case."""
        for name in (MANIFEST_NAME, SIGNATURE_NAME):
            if name in self.by_name and self.by_name[name].filename != name:
                raise PackRefused("not_a_pack", "manifest.json and manifest.sig must be written in lower case")

    def read_manifest(self) -> bytes:
        return _read_entry(self.archive, self.by_name[MANIFEST_NAME], MAX_MANIFEST_BYTES)

    def read_signature(self) -> bytes:
        return _read_entry(self.archive, self.by_name[SIGNATURE_NAME], 4096)

    def close(self) -> None:
        self.archive.close()


def _open_archive(data: bytes) -> _Archive:
    """Steps 1 and 2 on a pack's bytes: the size, a zip and nothing else, plain file names only,
    no name twice, a manifest present. Raises PackRefused. The caller closes what it gets."""
    if len(data) > MAX_PACK_BYTES:
        raise PackRefused("too_big", f"the pack is over {MAX_PACK_BYTES} bytes")
    _check_zip_bounds(data)
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except Exception as e:  # noqa: BLE001
        raise PackRefused("not_a_pack", f"not a zip file ({type(e).__name__})") from None
    try:
        infos = archive.infolist()
        if len(infos) > MAX_FILES + 2:
            raise PackRefused("not_a_pack", f"{len(infos)} files, a pack holds at most {MAX_FILES + 2}")
        by_name = {}
        for info in infos:
            raw_name = getattr(info, "orig_filename", info.filename)
            if raw_name != info.filename or not safe_file_name(info.filename) or info.is_dir():
                raise PackRefused("unsafe_name", f"the zip holds the name {raw_name!r}")
            if info.flag_bits & 0x1:
                raise PackRefused("not_a_pack", f"{info.filename} is encrypted")
            if info.filename.lower() in by_name:
                raise PackRefused("file_list", f"the zip holds {info.filename!r} twice")
            if info.file_size > MAX_FILE_BYTES:
                raise PackRefused("too_big", f"{info.filename} declares {info.file_size} bytes")
            by_name[info.filename.lower()] = info
        if MANIFEST_NAME not in by_name:
            raise PackRefused("not_a_pack", "the zip holds no manifest.json")
    except BaseException:
        archive.close()
        raise
    return _Archive(archive, infos, by_name)


def _listed_files(opened: _Archive, manifest: Manifest) -> dict:
    """Step 5: the files in the zip must be exactly the ones the manifest lists, each with its
    SHA-256. Returns file name -> bytes."""
    present = {info.filename for info in opened.infos if info.filename not in (MANIFEST_NAME, SIGNATURE_NAME)}
    if present != set(manifest.files):
        odd = sorted(present ^ set(manifest.files))
        raise PackRefused("file_list", f"not in both the zip and the manifest: {', '.join(odd)}")
    files = {}
    for name, digest in manifest.files.items():
        content = _read_entry(opened.archive, opened.by_name[name.lower()], MAX_FILE_BYTES)
        if sha256_hex(content) != digest:
            raise PackRefused("bad_hash", f"{name} does not have the sha256 the manifest states")
        files[name] = content
    return files


def _check_contents(manifest: Manifest, files: dict, *, app_version: str | None = None, replay_state: dict | None = None) -> dict:
    """Steps 7 to 10 on a parsed manifest and its checked files: UVR's version, the replay record
    (``replay_state``, the signed path always hands one in), the names, the libraries and the code
    check. Returns module file name -> the checked syntax tree. Nothing of the pack is run."""
    if app_version is None:
        from uvr6.version import VERSION as app_version
    check_version_range(manifest, app_version)
    if replay_state is not None:
        _check_replay(manifest, replay_state)
    _check_names(manifest)
    check_libraries(manifest)
    stems = frozenset(name[:-3] for name in manifest.modules)
    trees = {}
    for name in manifest.modules:
        trees[name] = scan.scan_source(name, files[name], frozenset(manifest.requires), stems)
    return trees


def verify_pack(data: bytes, *, trusted_keys=None, revocations: Revocations | None = None, app_version: str | None = None,
                state: dict | None = None, keys_dir=None) -> VerifiedPack:
    """Run every check on a pack's bytes. Returns the verified pack, or raises PackRefused.
    Nothing of the pack is imported or run here. ``keys_dir`` is the folder that holds the key
    change file (the packs folder when left out)."""
    opened = _open_archive(data)
    try:
        if not opened.has_signature:
            raise PackRefused("unsigned", "the zip holds no manifest.sig")
        opened.check_spelling()
        manifest_bytes = opened.read_manifest()
        signature = opened.read_signature()

        # the signature, before the manifest is even parsed
        trusted = _trusted(trusted_keys, keys_dir)
        if not trusted:
            raise PackRefused("no_trusted_keys", "the list of trusted pack keys is empty")
        if len(signature) != ed25519.SIGNATURE_BYTES:
            raise PackRefused("bad_signature", f"manifest.sig is {len(signature)} bytes, a signature is {ed25519.SIGNATURE_BYTES}")
        message = signing_message(manifest_bytes)
        signer = next((key for key in trusted if ed25519.verify(key, message, signature)), None)
        if signer is None:
            raise PackRefused("bad_signature", "no trusted key made this signature over this manifest")
        fingerprint = ed25519.fingerprint(signer)

        manifest = parse_manifest(manifest_bytes)

        # the files: exactly the listed ones, each with its hash
        files = _listed_files(opened, manifest)
    finally:
        opened.close()

    # revocation before anything else is looked at (the code check imports UVR's own modules to
    # judge what a pack takes from them)
    revoked = builtin_revocations(keys_dir).merged(signed_revocations())
    if revocations is not None:
        revoked = revoked.merged(revocations)
    if revoked.key_revoked(fingerprint, signer):
        raise PackRefused("revoked_key", f"the key {fingerprint[:16]} is on the revocation list")
    if revoked.pack_revoked(manifest):
        raise PackRefused("revoked_pack", f"{manifest.id} {manifest.version} ({manifest.sha256[:16]}) is on the revocation list")

    trees = _check_contents(manifest, files, app_version=app_version, replay_state=state or {})
    label = trust.role_label(fingerprint, keys_dir) if trusted_keys is None else ""
    return VerifiedPack(manifest=manifest, files=files, trees=trees, key_fingerprint=fingerprint, signer_label=label)


# ----------------------------------------------------------------------------------------------- the load


def _whole_catalog() -> None:
    """The built in variants, all of them, before this module's lock is taken. A thread that held
    the lock here while it waited for the catalog's lock could meet one that holds that lock and
    waits for this one."""
    from uvr6.inference import variants as V

    V.load_catalog()


def _module_prefix(manifest: Manifest) -> str:
    return f"uvr6_pack_{manifest.id}_{manifest.sha256[:16]}"


def _forget(names) -> None:
    for name in names:
        sys.modules.pop(name, None)


def _import_modules(verified: VerifiedPack):
    """Compile and run the pack's modules from the checked syntax trees, under a private package
    name, with the guarded builtins. Returns (entry module, the module names put in sys.modules)."""
    manifest = verified.manifest
    package = _module_prefix(manifest)
    stems = [name[:-3] for name in manifest.modules]
    table = scan.guarded_builtins(manifest.requires, package, stems)
    holder = types.ModuleType(package)
    holder.__path__ = []
    holder.__package__ = package
    created = [package]
    sys.modules[package] = holder
    module = None
    try:
        for file_name in manifest.modules:
            stem = file_name[:-3]
            full = f"{package}.{stem}"
            shown = f"<uvrpack {manifest.id} {manifest.version}>/{file_name}"
            code = compile(verified.trees[file_name], shown, "exec", dont_inherit=True)
            module = types.ModuleType(full)
            module.__package__ = package
            module.__file__ = shown
            module.__dict__["__builtins__"] = table
            sys.modules[full] = module
            created.append(full)
            exec(code, module.__dict__)          # the one place pack code starts, after every check
            setattr(holder, stem, module)
    except KeyboardInterrupt:
        _forget(created)
        raise
    except BaseException as e:  # noqa: BLE001 (SystemExit too: a pack may name it, and on a worker thread it ends the thread without a word)
        _forget(created)
        raise PackRefused("load_failed", f"{manifest.id} {manifest.version}: {_safe_text(e)}") from None
    return module, tuple(created)


def _safe_text(error) -> str:
    """The name and message of an exception the pack raised. Both can be pack code (a metaclass, a
    __str__), so they are guarded too."""
    try:
        return f"{type(error).__name__}: {str(error)[:300]}"
    except KeyboardInterrupt:
        raise
    except BaseException:  # noqa: BLE001
        return "an exception that could not be shown"


def _guarded_namespaces(manifest: Manifest) -> list:
    """The modules and classes a pack's code could change for every other model: UVR's variant
    module and its classes, and the libraries the pack asks for with their most shared parts.
    Their namespaces are compared before and after the pack's modules run."""
    from uvr6.inference import variants as V

    owners = [V, V.ModelVariant, V.Signals]
    for name in sorted(ALLOWED_LIBRARIES & set(manifest.requires)):
        try:
            owners.append(importlib.import_module(name))
        except Exception:  # noqa: BLE001 (a library that is missing fails the pack's own import later)
            continue
        if name == "torch":
            for extra in ("torch.nn", "torch.nn.functional", "torch.fft"):
                try:
                    owners.append(importlib.import_module(extra))
                except Exception:  # noqa: BLE001
                    pass
            torch = sys.modules["torch"]
            owners.extend([torch.Tensor, torch.nn.Module])
    return owners


def _snapshot(owners) -> list:
    return [(owner, dict(vars(owner))) for owner in owners]


def _restore(snapshots) -> list:
    """Put every namespace back as it was and return what had changed. A submodule imported for the
    first time (``from torch.nn import attention``) adds itself to its parent: that is not a change."""
    changed = []
    for owner, before in snapshots:
        after = dict(vars(owner))
        label = getattr(owner, "__name__", None) or repr(owner)
        for key, value in after.items():
            if key in before:
                continue
            if isinstance(value, types.ModuleType) and getattr(value, "__name__", None) == f"{label}.{key}":
                continue
            changed.append(f"{label}.{key}")
            try:
                delattr(owner, key)
            except Exception:  # noqa: BLE001
                pass
        for key, value in before.items():
            if key not in after or after[key] is not value:
                changed.append(f"{label}.{key}")
                try:
                    setattr(owner, key, value)
                except Exception:  # noqa: BLE001
                    pass
    return changed


def _declared_variants(verified: VerifiedPack, module) -> tuple:
    """The pack's ``PACK_VARIANTS``, checked against what its manifest promised."""
    from uvr6.inference import variants as V

    manifest = verified.manifest
    declared = vars(module).get(EXPORT_NAME)     # not getattr: a module level __getattr__ is pack code
    if (type(declared) is not list and type(declared) is not tuple) or not declared:
        raise PackRefused("wrong_variants", f"{manifest.entry} defines no {EXPORT_NAME} list")
    promised = {p.variant: p.kind for p in manifest.provides}
    allowed = ALLOWED_LIBRARIES & set(manifest.requires)
    seen = set()
    fresh = []
    for variant in list(declared):
        # exactly ModelVariant: a subclass can answer one name while it is checked and another later
        if type(variant) is not V.ModelVariant:
            raise PackRefused("wrong_variants", f"{EXPORT_NAME} holds something that is not exactly a ModelVariant")
        fields = vars(variant)
        name = fields.get("name")
        # exactly str: a str subclass can lie about equality and empty the registry
        if type(name) is not str or name not in promised or name in seen:
            raise PackRefused("wrong_variants", f"the variant {name!r} is not in the manifest, or is there twice, "
                                                "or its name is not plain text")
        name = next(p for p in promised if p == name)          # the manifest's own string from here on
        seen.add(name)
        kind = fields.get("kind")
        if type(kind) is not str or kind != promised[name]:
            raise PackRefused("wrong_variants", f"the variant {name!r} has the kind {kind!r}, "
                                                f"the manifest says {promised[name]!r}")
        if fields.get("legacy") is not False or fields.get("model_type") is not None:
            raise PackRefused("wrong_variants", f"the variant {name!r} poses as one of UVR's own model types")
        family, label, priority = fields.get("family"), fields.get("label"), fields.get("priority")
        if type(family) is not str or type(label) is not str or type(priority) is not int:
            raise PackRefused("wrong_variants", f"the variant {name!r} has a family, label or priority of another type")
        requires = fields.get("requires")
        # exactly a tuple of str: anything else could read one way for this check and another later
        if type(requires) is not tuple or any(type(r) is not str for r in requires):
            raise PackRefused("wrong_variants", f"the variant {name!r} has requires that is not a tuple of names")
        extra = sorted(set(requires) - allowed)
        if extra:
            raise PackRefused("library", f"the variant {name!r} requires {', '.join(extra)}")
        functions = {key: fields.get(key) for key in ("detect", "build", "state_dict", "channels", "stems", "inference")}
        if not all(callable(value) for value in functions.values()):
            raise PackRefused("wrong_variants", f"the variant {name!r} lacks one of its functions")
        claims = fields.get("claims_state_dict")
        if claims is not None and not callable(claims):
            raise PackRefused("wrong_variants", f"the variant {name!r} has a claims_state_dict that is not a function")
        # a fresh variant from plain copies, so nothing the pack still holds can change what UVR checked
        fresh.append(dataclasses.replace(
            variant, name=name, kind=promised[name], family=str(family), label=str(label), model_type=None,
            legacy=False, priority=int(priority), requires=tuple(str(r) for r in requires), claims_state_dict=claims,
            **functions))
    if seen != set(promised):
        raise PackRefused("wrong_variants", f"the manifest promises {', '.join(sorted(set(promised) - seen))}, the code does not have it")
    return tuple(fresh)


def _register(loaded: LoadedPack) -> None:
    """Register the pack's variants as pack variants: a pack never replaces a built in one."""
    from uvr6.inference import variants as V

    for variant in loaded.variants:
        try:
            V._register_pack(variant)
        except (TypeError, ValueError) as e:
            raise PackRefused("builtin_name", f"{loaded.manifest.id}: {e}") from None
        _REGISTERED[variant.name] = (loaded, variant)


def load_pack_file(path, *, trusted_keys=None, revocations: Revocations | None = None, app_version: str | None = None,
                   state_path=None, register: bool = True) -> LoadedPack:
    """Check a pack file and load it. Returns the loaded pack, or raises PackRefused with a plain
    ``reason``. Every call checks the file again, also for a pack this process already loaded:
    only the running of its code is not repeated, because the same bytes are already running."""
    path = Path(path)
    state_file = Path(state_path) if state_path is not None else path.parent / STATE_NAME
    _whole_catalog()
    with _lock:
        try:
            if path.suffix.lower() != PACK_SUFFIX:
                raise PackRefused("not_a_pack", f"{path.name} is not a {PACK_SUFFIX} file")
            data = read_pack_file(path)
            verified = verify_pack(data, trusted_keys=trusted_keys, revocations=revocations,
                                   app_version=app_version, state=read_state(state_file), keys_dir=path.parent)
            loaded = _LOADED.get(verified.manifest.sha256)
            fresh = loaded is None
            if fresh:
                loaded = _run(verified, str(path))
            try:
                if register:
                    _check_names(verified.manifest)
                # before the variants are registered: a record that is newer now (another UVR
                # window) or that cannot be written refuses the pack
                _record(state_file, verified.manifest)
            except PackRefused:
                if fresh:
                    _LOADED.pop(verified.manifest.sha256, None)
                    _forget(loaded.module_names)
                raise
            if register:
                _register(loaded)
            return loaded
        except PackRefused as refusal:
            log.warning("Network pack refused (%s): %s. %s", refusal.code, path, refusal.detail)
            raise


def _run(verified: VerifiedPack, path: str) -> LoadedPack:
    """Run a verified pack's code once and check what it declared. The registry of variants must
    come out of it untouched: registering is the loader's job."""
    from uvr6.inference import variants as V

    V.load_catalog()
    before = list(V.VARIANTS)
    # the namespaces a pack could reach under a second name (W = V, a parameter) are compared
    # around its run and put back when anything changed
    snapshots = _snapshot(_guarded_namespaces(verified.manifest))
    try:
        module, names = _import_modules(verified)
    finally:
        changed = _restore(snapshots)
        now = V.VARIANTS
        if len(now) != len(before) or any(a is not b for a, b in zip(now, before)):
            V.VARIANTS = before
            changed.append("the list of variants")
    if changed:
        _forget(names)
        shown = ", ".join(changed[:5])
        raise PackRefused("forbidden_code", f"{verified.manifest.id} changed what other models use ({shown})")
    try:
        variants = _declared_variants(verified, module)
    except PackRefused:
        _forget(names)
        raise
    loaded = LoadedPack(manifest=verified.manifest, path=path, key_fingerprint=verified.key_fingerprint,
                        module=module, variants=variants, module_names=names, signer_label=verified.signer_label)
    _LOADED[verified.manifest.sha256] = loaded
    return loaded


# ----------------------------------------------------------------------------------------------- on demand


def _remember(cache: dict, key, value) -> None:
    if len(cache) >= _CACHE_LIMIT:
        cache.clear()
    cache[key] = value


def _settings(trusted_keys, revocations, app_version, folder=None) -> str:
    """Everything besides the files that decides whether a pack loads, as one text, so a cached
    answer is only reused while all of it is the same. The keys in effect and the serial of the
    key change are part of it, so a cached answer is dropped when the keys change."""
    in_effect = trust.current(folder).token
    if trusted_keys is None:
        listed = ()
    else:
        try:
            listed = tuple(trusted_keys)
        except TypeError:
            listed = (trusted_keys,)
    return repr((listed, in_effect, repr(revocations), app_version, tuple(keys.REVOKED_KEYS), tuple(keys.REVOKED_PACKS)))


def _listing(folder) -> tuple:
    """The packs folder as names, sizes and times of change (the record too). Nothing is read."""
    where = Path(folder) if folder is not None else packs_dir()
    entries = []
    try:
        with os.scandir(where) as found:
            for entry in found:
                try:
                    info = entry.stat()
                except OSError:
                    continue
                entries.append((entry.name, info.st_size, info.st_mtime_ns))
    except OSError:
        return (str(where), None)
    return (str(where), tuple(sorted(entries)))


def _peek(path) -> tuple | None:
    """What a pack file claims, remembered while the file keeps its size and time of change: a
    model nobody has is asked for again and again (``families.family_of`` asks for every model in a
    list), and the file is not read again each time. The claim only picks candidates, the full
    check decides."""
    try:
        info = os.stat(path)
    except OSError:
        return None
    token = (str(path), info.st_size, info.st_mtime_ns)
    if token not in _PEEKS:
        _remember(_PEEKS, token, _peek_file(path))
    return _PEEKS[token]


def _peek_file(path) -> tuple | None:
    """What a pack file CLAIMS to provide: (version, names). Nothing here is trusted. It only
    picks which files are worth the full check, and the full check then decides."""
    try:
        data = read_pack_file(path)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            raw = _read_entry(archive, archive.getinfo(MANIFEST_NAME), MAX_MANIFEST_BYTES)
        claimed = json.loads(raw.decode("utf-8"))
        version = parse_version(claimed["version"])
        names = set()
        for item in claimed["provides"]:
            names.add(str(item["variant"]))
            names.add(str(item["kind"]))
        return version, names
    except Exception:  # noqa: BLE001 (a file that cannot even be peeked at is not a candidate)
        return None


def installed_pack_files(folder=None) -> list:
    folder = Path(folder) if folder is not None else packs_dir()
    try:
        return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == PACK_SUFFIX)
    except OSError:
        return []


def provide(name: str, *, folder=None, trusted_keys=None, revocations: Revocations | None = None,
            app_version: str | None = None) -> bool:
    """Find the installed pack that provides the variant or installer kind ``name``, check it and
    register its variants. True when the name is now registered by a pack.

    A built in network of that name always wins: no pack is even opened for it. When several
    files claim the name, the highest version that passes every check is the one loaded.
    ``last_refusal(name)`` tells why, when the answer is False and a pack was refused."""
    name = str(name)
    _whole_catalog()
    with _lock:
        _REFUSALS.pop(name, None)
        if name.lower() in _builtin_names():
            return False
        # a name no pack had, asked again with the same folder and the same settings: the same
        # answer, without reading and checking every pack again
        asked = (name, _settings(trusted_keys, revocations, app_version, folder), _listing(folder))
        if asked in _ASKED:
            if _ASKED[asked] is not None:
                _REFUSALS[name] = _ASKED[asked]
            return False
        candidates = []
        for path in installed_pack_files(folder):
            peeked = _peek(path)
            if peeked is not None and name in peeked[1]:
                candidates.append((peeked[0], path))
        candidates.sort(key=lambda item: item[0], reverse=True)
        for _version, path in candidates:
            try:
                loaded = load_pack_file(path, trusted_keys=trusted_keys, revocations=revocations, app_version=app_version)
            except PackRefused as refusal:
                _REFUSALS.setdefault(name, refusal)
                continue
            if name in loaded.manifest.variant_names or name in loaded.manifest.kinds:
                _REFUSALS.pop(name, None)
                return True
        _remember(_ASKED, (asked[0], asked[1], _listing(folder)), _REFUSALS.get(name))
        return False


def _provided_by_pack(name: str) -> bool:
    for registered, (_loaded, variant) in _REGISTERED.items():
        if registered == name or str(variant.install_kind) == name:
            return True
    return False


def provide_all(*, folder=None, trusted_keys=None, revocations: Revocations | None = None,
                app_version: str | None = None) -> int:
    """Check and register every installed pack, for a model no built in network claims (a pack's
    network is found by its own detect, like PhantomSplit's extra options, not only by a declared
    name). Each file passes every check, a refused one is skipped and logged. Returns how many packs
    are loaded now. With no pack installed this only lists an empty folder.

    Per name the files that claim it are tried from the highest claimed version down until one
    passes: the claim is read before any check, so a junk file that claims a higher version must
    not hide the true pack. A folder unchanged since the last call (same names, sizes and times,
    same settings) is not checked again."""
    _whole_catalog()
    with _lock:
        settings = _settings(trusted_keys, revocations, app_version, folder)
        if _ALL_DONE.get(settings) == _listing(folder):
            return len(_LOADED)
        builtin = _builtin_names()
        claims: dict = {}
        for path in installed_pack_files(folder):
            peeked = _peek(path)
            if peeked is None:
                continue
            for name in peeked[1]:
                if name.lower() not in builtin:
                    claims.setdefault(name, []).append((peeked[0], str(path), path))
        refused: set = set()
        for name in sorted(claims):
            if _provided_by_pack(name):
                continue
            for _version, _text, path in sorted(claims[name], reverse=True):
                if path in refused:
                    continue
                try:
                    loaded = load_pack_file(path, trusted_keys=trusted_keys, revocations=revocations, app_version=app_version)
                except PackRefused as refusal:
                    refused.add(path)
                    log.warning("network pack %s refused: %s", Path(path).name, refusal)
                    continue
                if name in loaded.manifest.variant_names or name in loaded.manifest.kinds:
                    break
        _remember(_ALL_DONE, settings, _listing(folder))
        return len(_LOADED)


def last_refusal(name: str) -> PackRefused | None:
    """Why the last ``provide(name)`` found a pack and did not load it (the newest one's reason)."""
    return _REFUSALS.get(str(name))


def loaded_packs() -> list:
    return list(_LOADED.values())


def forget_all() -> None:
    """Drop every pack variant and module of this process."""
    from uvr6.inference import variants as V

    with _lock:
        for _name, (_loaded, variant) in list(_REGISTERED.items()):
            V._unregister_pack(variant)
        for loaded in _LOADED.values():
            _forget(loaded.module_names)
        _REGISTERED.clear()
        _LOADED.clear()
        _REFUSALS.clear()
        _PEEKS.clear()
        _ASKED.clear()
        _ALL_DONE.clear()
        trust.forget()


__all__ = ["Revocations", "VerifiedPack", "LoadedPack", "PackRefused", "verify_pack", "load_pack_file", "provide",
           "last_refusal", "read_pack_file", "read_state", "set_packs_dir", "packs_dir", "installed_pack_files",
           "builtin_revocations", "signed_revocations", "loaded_packs", "forget_all", "STATE_NAME", "EXPORT_NAME"]
