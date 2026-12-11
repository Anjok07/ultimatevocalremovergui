"""Which keys may sign a network pack right now: the built in keys by role, and the key change file.

UVR6 carries a short list of public keys in ``uvr6.packs.keys``. A code key signs packs. A
recovery key signs the key change file, a small signed file that can retire a code key or add a
new one between releases, so signing never hangs on one key or one holder. Keys carry role labels
such as ``code-1`` and ``recovery-2``, never a name.

The key change is two files beside the packs:

    key_changes.json   canonical JSON (sorted keys, no spaces, UTF-8), at most 64 KiB:
                       {"add":[{"key":"<64 hex>","label":"code-3","role":"code"}],"format":1,
                        "issued":"2027-02-01","retire":["<fingerprint, 64 hex>"],"serial":3}
    key_changes.sig    one to four signatures of 64 bytes each, one after the other, over
                       b"UVR6 key change v1\\n" plus the bytes of key_changes.json

The file is cumulative: it states every retirement and every added key since the beginning, so
only the newest file matters. ``key_state.json`` beside them remembers the highest serial accepted
here and every fingerprint ever retired here.

The checks, in order (``verify_key_change``). Any failure means the file is ignored: UVR keeps the
built in keys, and what was retired here before stays retired. One line goes to the log.

    1. both files are read once with size limits. The signature file is 64, 128, 192 or 256 bytes
    2. every signature must verify over the labelled bytes under a built in recovery key, or a
       built in code key that is not revoked. A key an earlier key change added never counts.
       Two signatures by the same key count as one
    3. at least one recovery signature, or the JSON is not even parsed
    4. the JSON is parsed with closed rules
    5. enough signatures: a file that only retires needs one recovery signature. A file that adds
       a key needs two different keys, at least one of them a recovery key, and a code key the
       file itself retires does not count
    6. rollback: the serial is at least ``keys.KEY_CHANGE_FLOOR`` and at least the serial seen
       here, the same serial has the same bytes, and nothing retired here before is left out
    7. sense: no recovery key is retired, no added key is retired, revoked, a recovery key or a
       key the verifier refuses, and at most ``keys.MAX_CODE_KEYS`` code keys are in effect
    8. ``key_state.json`` is written first. If it cannot be written the file is not applied

Retire means refuse: a signature carries no date UVR could believe, so every pack signed by a
retired key is refused.

No Qt, no torch, no network. The functions take the built in lists as parameters with the
``keys.py`` values as defaults, so other keys can be used without editing ``keys.py``.
"""
from __future__ import annotations

import json
import logging
import os
import re
import secrets
import threading
from dataclasses import dataclass
from pathlib import Path

from uvr6.packs import ed25519, keys
from uvr6.packs.manifest import PackRefused, canonical_bytes, sha256_hex

log = logging.getLogger(__name__)

KEY_CHANGE_NAME = "key_changes.json"
KEY_CHANGE_SIG_NAME = "key_changes.sig"
KEY_STATE_NAME = "key_state.json"

# What is signed is this line followed by the file's bytes. A pack signature starts with another
# line (manifest.SIGN_PREFIX), so neither can ever pass as the other.
SIGN_PREFIX = b"UVR6 key change v1\n"

FORMAT = 1
MAX_CHANGE_BYTES = 64 * 1024
MAX_SIGNATURES = 4
MAX_SIG_BYTES = MAX_SIGNATURES * ed25519.SIGNATURE_BYTES
MAX_RETIRED = 16
MAX_ADDED = 6
MAX_SERIAL = 999999
FIELDS = ("add", "format", "issued", "retire", "serial")
ADD_FIELDS = ("key", "label", "role")
ADD_ROLES = ("code",)                              # never "recovery": those change only with a release
ROLES = ("code", "recovery")

_HEX_64 = re.compile(r"^[0-9a-f]{64}$")
_ISSUED = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_LABEL = re.compile(r"^(code|recovery)-[0-9]{1,3}$")
_NEVER = 10 ** 9                                   # a floor no serial reaches

_cache_lock = threading.Lock()
_CACHE: dict = {}                                  # (folder, built in keys, the three files' sizes and times) -> Trust
_CACHE_LIMIT = 64


class KeyChangeRefused(Exception):
    """A key change file UVR ignores. ``code`` is the short name of the reason (stable, for
    the log), ``detail`` what exactly was found. Never shown to the user: a broken file
    on a server is nothing they can fix."""

    def __init__(self, code: str, detail: str = ""):
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail else code)


@dataclass(frozen=True)
class BuiltIn:
    """The keys of this build after the rules were applied: one key has one role."""

    code: tuple = ()                               # (label, 32 bytes), every built in code key
    recovery: tuple = ()                           # (label, 32 bytes), revoked ones left out
    revoked: frozenset = frozenset()               # keys.REVOKED_KEYS, lower case
    floor: int = 0
    max_code: int = 6


@dataclass(frozen=True)
class KeyChange:
    """A key change file that passed its form check (``parse_key_change``)."""

    serial: int
    issued: str
    retire: tuple                                  # fingerprints, 64 lower case hexadecimal characters each
    add: tuple                                     # (label, role, 32 bytes)
    sha256: str                                    # of the file's own bytes


@dataclass(frozen=True)
class KeyState:
    """What ``key_state.json`` remembers: the highest serial accepted here, the SHA-256 of that
    file, and every fingerprint ever retired here."""

    serial: int = 0
    sha256: str = ""
    retired: frozenset = frozenset()


@dataclass(frozen=True)
class Trust:
    """The keys in effect. ``code`` holds every key a pack signature is tried against (built in
    and added). ``retired`` holds what must be refused on top of ``keys.REVOKED_KEYS``."""

    code: tuple = ()                               # (label, 32 bytes)
    retired: frozenset = frozenset()
    serial: int = 0                                # of the key change in effect, 0 when none is
    sha256: str = ""
    added: tuple = ()                              # the labels a key change added

    @property
    def token(self) -> tuple:
        """Everything here that decides whether a pack loads, for the loader's cache keys."""
        return (tuple(raw.hex() for _label, raw in self.code), tuple(sorted(self.retired)), self.serial, self.sha256)


# ----------------------------------------------------------------------------------------------- the built in keys


def key_bytes(key) -> bytes | None:
    """A public key from the spellings a list may hold: 32 bytes, or 64 hexadecimal characters in
    either letter case with spaces around or inside. None for anything else."""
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


def _listed(raw: bytes, listed) -> bool:
    """Whether a key is on a list of fingerprints. The key itself in hexadecimal counts too: both
    are 64 characters, so pasting the key in place of its fingerprint must still work."""
    return ed25519.fingerprint(raw) in listed or raw.hex() in listed


def _lowered(values) -> frozenset:
    try:
        return frozenset(str(value).strip().lower() for value in values)
    except TypeError:
        return frozenset()


def _entries(source, role: str) -> list:
    """(label, 32 bytes) from a list of (label, key) pairs or of bare keys. An entry that is not a
    key is logged and left out. A label that is not ``<role>-<number>`` is replaced by the role
    word, so no other text ever reaches a log line or the screen as a label."""
    found = []
    seen = set()
    try:
        items = list(source)
    except TypeError:
        log.error("The list of %s keys for network packs is not a list and was ignored.", role)
        return found
    for item in items:
        label, key = role, item
        if isinstance(item, (tuple, list)) and len(item) == 2:
            label, key = item
        raw = key_bytes(key)
        if raw is None:
            log.error("A network pack key in the %s list is not 32 bytes of hexadecimal and was ignored.", role)
            continue
        if raw in seen:
            continue
        seen.add(raw)
        if not isinstance(label, str) or not _LABEL.fullmatch(label) or not label.startswith(role + "-"):
            label = role
        found.append((label, raw))
    return found


def built_in(code_keys=None, recovery_keys=None, revoked_keys=None, floor=None, max_code=None) -> BuiltIn:
    """The keys of this build. With no parameters they are read from ``uvr6.packs.keys`` at the
    time of the call: ``CODE_KEYS`` and, after it, whatever ``TRUSTED_KEYS`` holds beyond that (the
    old name, which code may still set).

    A key listed under both roles is ignored in both. A recovery key on the revocation list is
    left out. A revoked code key stays listed, so its packs are refused as ``revoked_key`` by the
    loader, but it can no longer vouch for a key change."""
    if code_keys is None:
        code_keys = tuple(keys.CODE_KEYS) + tuple(keys.TRUSTED_KEYS)
    if recovery_keys is None:
        recovery_keys = keys.RECOVERY_KEYS
    if revoked_keys is None:
        revoked_keys = keys.REVOKED_KEYS
    if floor is None:
        floor = keys.KEY_CHANGE_FLOOR
    if max_code is None:
        max_code = keys.MAX_CODE_KEYS
    if type(floor) is not int or floor < 0:
        log.error("The key change floor of this build is not a whole number, so no key change is accepted.")
        floor = _NEVER
    if type(max_code) is not int or max_code < 1:
        max_code = 1
    code = _entries(code_keys, "code")
    recovery = _entries(recovery_keys, "recovery")
    both = {raw for _label, raw in code} & {raw for _label, raw in recovery}
    if both:
        log.error("A network pack key is listed as a code key and as a recovery key. It was ignored in both roles.")
        code = [entry for entry in code if entry[1] not in both]
        recovery = [entry for entry in recovery if entry[1] not in both]
    revoked = _lowered(revoked_keys)
    recovery = [entry for entry in recovery if not _listed(entry[1], revoked)]
    return BuiltIn(code=tuple(code), recovery=tuple(recovery), revoked=revoked, floor=floor, max_code=max_code)


def built_in_problems(code_keys=None, recovery_keys=None, trusted_keys=None, floor=None) -> list:
    """What is wrong with the key lists of a build, as plain lines. Empty when a release may ship
    with them."""
    code_keys = keys.CODE_KEYS if code_keys is None else code_keys
    recovery_keys = keys.RECOVERY_KEYS if recovery_keys is None else recovery_keys
    trusted_keys = keys.TRUSTED_KEYS if trusted_keys is None else trusted_keys
    floor = keys.KEY_CHANGE_FLOOR if floor is None else floor
    problems = []
    seen_labels, by_role = set(), {}
    for role, entries in (("code", code_keys), ("recovery", recovery_keys)):
        by_role[role] = set()
        for entry in entries:
            if not isinstance(entry, tuple) or len(entry) != 2:
                problems.append(f"an entry of the {role} keys is not a (label, key) pair")
                continue
            label, key = entry
            if not isinstance(label, str) or not _LABEL.fullmatch(label) or not label.startswith(role + "-"):
                problems.append(f"a {role} key has a label that is not {role}-<number>")
            elif label in seen_labels:
                problems.append(f"the label {label} is used twice")
            else:
                seen_labels.add(label)
            if not isinstance(key, str) or not _HEX_64.fullmatch(key):
                problems.append(f"a {role} key is not 64 lower case hexadecimal characters")
                continue
            raw = bytes.fromhex(key)
            if not ed25519.usable_key(raw):
                problems.append(f"a {role} key is not a key the signature check accepts")
            if raw in by_role[role]:
                problems.append(f"a {role} key is listed twice")
            by_role[role].add(raw)
    if by_role["code"] & by_role["recovery"]:
        problems.append("a key is listed under two roles")
    if bool(by_role["code"]) != bool(by_role["recovery"]):
        problems.append("the code keys and the recovery keys must both be filled or both be empty")
    if len(by_role["code"]) > keys.MAX_CODE_KEYS:
        problems.append(f"more than {keys.MAX_CODE_KEYS} code keys")
    try:
        derived = tuple(key for _label, key in code_keys)
    except (TypeError, ValueError):
        derived = None
    if derived is not None and tuple(trusted_keys) != derived:
        problems.append("TRUSTED_KEYS is not the keys of CODE_KEYS")
    if type(floor) is not int or floor < 0:
        problems.append("KEY_CHANGE_FLOOR is not a whole number from 0 up")
    return problems


# ----------------------------------------------------------------------------------------------- the key change file


def signing_message(json_bytes: bytes) -> bytes:
    return SIGN_PREFIX + bytes(json_bytes)


def _bad(detail: str) -> KeyChangeRefused:
    return KeyChangeRefused("bad_form", detail)


def parse_key_change(raw: bytes) -> KeyChange:
    """Read and judge the bytes of ``key_changes.json`` with closed rules. Raises KeyChangeRefused.
    This checks the form only. ``verify_key_change`` checks the signatures first and calls this."""
    if not isinstance(raw, (bytes, bytearray)):
        raise _bad("the key change is not bytes")
    raw = bytes(raw)
    if len(raw) > MAX_CHANGE_BYTES:
        raise KeyChangeRefused("too_big", f"the key change is over {MAX_CHANGE_BYTES} bytes")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as e:
        raise _bad(f"the key change is not JSON ({type(e).__name__})") from None
    if not isinstance(data, dict):
        raise _bad("the key change is not a JSON object")
    try:
        canonical = canonical_bytes(data)
    except (TypeError, ValueError, RecursionError):
        raise _bad("the key change cannot be written back as JSON") from None
    if canonical != raw:
        raise _bad("the key change is not stored in its canonical form")
    if set(data) != set(FIELDS):
        odd = sorted(str(name) for name in set(data) ^ set(FIELDS))
        raise _bad(f"fields missing or not known: {', '.join(odd)}")
    # the plain int 1 and nothing else: 1.0 and true compare equal to 1 and would be a second spelling
    if type(data["format"]) is not int or data["format"] != FORMAT:
        raise _bad(f"key change format {data['format']!r}, this UVR reads format {FORMAT}")
    serial = data["serial"]
    if type(serial) is not int or not 1 <= serial <= MAX_SERIAL:
        raise _bad(f"the serial is not a whole number from 1 to {MAX_SERIAL}")
    issued = data["issued"]
    if not isinstance(issued, str) or not _ISSUED.fullmatch(issued):
        raise _bad("the issued date is not written as YYYY-MM-DD")

    retire = data["retire"]
    if type(retire) is not list or len(retire) > MAX_RETIRED:
        raise _bad(f"the retired keys are not a list of at most {MAX_RETIRED}")
    for fingerprint in retire:
        if not isinstance(fingerprint, str) or not _HEX_64.fullmatch(fingerprint):
            raise _bad("a retired key is not a fingerprint of 64 lower case hexadecimal characters")
    if len(set(retire)) != len(retire):
        raise _bad("a key is retired twice")

    add = data["add"]
    if type(add) is not list or len(add) > MAX_ADDED:
        raise _bad(f"the added keys are not a list of at most {MAX_ADDED}")
    added = []
    for item in add:
        if type(item) is not dict or set(item) != set(ADD_FIELDS):
            raise _bad("each added key needs a key, a label and a role, nothing else")
        key, label, role = item["key"], item["label"], item["role"]
        if not isinstance(role, str) or role not in ADD_ROLES:
            raise _bad(f"a key change cannot add a key with the role {role!r}")
        if not isinstance(label, str) or not _LABEL.fullmatch(label) or not label.startswith(role + "-"):
            raise _bad(f"the label of an added key is not {role}-<number>")
        if not isinstance(key, str) or not _HEX_64.fullmatch(key):
            raise _bad("an added key is not 64 lower case hexadecimal characters")
        added.append((label, role, bytes.fromhex(key)))
    if len({entry[0] for entry in added}) != len(added) or len({entry[2] for entry in added}) != len(added):
        raise _bad("a key or a label is added twice")
    return KeyChange(serial=serial, issued=issued, retire=tuple(retire), add=tuple(added), sha256=sha256_hex(raw))


def _check_rollback(change: KeyChange, state: KeyState, built: BuiltIn) -> None:
    if change.serial < built.floor:
        raise KeyChangeRefused("rollback", f"serial {change.serial} is below this build's floor {built.floor}")
    if change.serial < state.serial:
        raise KeyChangeRefused("rollback", f"serial {change.serial} after {state.serial} was accepted here")
    if change.serial == state.serial and state.sha256 and state.sha256 != change.sha256:
        raise KeyChangeRefused("rollback", f"serial {change.serial} has other bytes than the file accepted here before")
    dropped = sorted(state.retired - set(change.retire))
    if dropped:
        raise KeyChangeRefused("rollback", f"the file leaves out {len(dropped)} key(s) that were retired here before")


def _check_sense(change: KeyChange, built: BuiltIn) -> None:
    retired = frozenset(change.retire)
    recovery = {raw for _label, raw in built.recovery}
    for _label, raw in built.recovery:
        if _listed(raw, retired):
            raise KeyChangeRefused("no_sense", "the file retires a recovery key, which only a release can do")
    built_labels = {label: raw for label, raw in built.code + built.recovery}
    for label, _role, raw in change.add:
        if not ed25519.usable_key(raw):
            raise KeyChangeRefused("no_sense", f"the added key {label} is not a key the signature check accepts")
        if _listed(raw, retired):
            raise KeyChangeRefused("no_sense", f"the added key {label} is also retired by the same file")
        if _listed(raw, built.revoked):
            raise KeyChangeRefused("no_sense", f"the added key {label} is on this build's revocation list")
        if raw in recovery:
            raise KeyChangeRefused("no_sense", f"the added key {label} is a recovery key")
        if label in built_labels and built_labels[label] != raw:
            raise KeyChangeRefused("no_sense", f"the label {label} already belongs to another key of this build")
    in_effect = {raw for _label, raw in built.code} | {raw for _label, _role, raw in change.add}
    in_effect = {raw for raw in in_effect if not _listed(raw, retired) and not _listed(raw, built.revoked)}
    if len(in_effect) > built.max_code:
        raise KeyChangeRefused("no_sense", f"{len(in_effect)} code keys would be in effect, at most {built.max_code} may be")


def verify_key_change(json_bytes, sig_bytes, *, built: BuiltIn | None = None, state: KeyState | None = None) -> KeyChange:
    """Every check on a key change, on its bytes. Returns the change, or raises KeyChangeRefused.
    Nothing is written here. ``state`` is what ``key_state.json`` holds (nothing when left out)."""
    built = built if built is not None else built_in()
    state = state if state is not None else KeyState()
    if not built.recovery:
        raise KeyChangeRefused("no_recovery_keys", "this build has no recovery key, so no key change can be believed")
    if not isinstance(json_bytes, (bytes, bytearray)) or not isinstance(sig_bytes, (bytes, bytearray)):
        raise KeyChangeRefused("unreadable", "the key change or its signatures are not bytes")
    json_bytes, sig_bytes = bytes(json_bytes), bytes(sig_bytes)
    if len(json_bytes) > MAX_CHANGE_BYTES:
        raise KeyChangeRefused("too_big", f"the key change is over {MAX_CHANGE_BYTES} bytes")
    size = ed25519.SIGNATURE_BYTES
    if not sig_bytes or len(sig_bytes) % size or len(sig_bytes) > MAX_SIG_BYTES:
        raise KeyChangeRefused("bad_signature", f"the signature file is {len(sig_bytes)} bytes, "
                                                f"it holds one to {MAX_SIGNATURES} signatures of {size}")

    # the signatures, before the JSON is even parsed. Only keys built into this release can vouch
    message = signing_message(json_bytes)
    recovery = [raw for _label, raw in built.recovery]
    code = [raw for _label, raw in built.code if not _listed(raw, built.revoked)]
    by_recovery, by_code = set(), set()
    for start in range(0, len(sig_bytes), size):
        signature = sig_bytes[start:start + size]
        signer = next((raw for raw in recovery if ed25519.verify(raw, message, signature)), None)
        if signer is not None:
            by_recovery.add(signer)
            continue
        signer = next((raw for raw in code if ed25519.verify(raw, message, signature)), None)
        if signer is None:
            raise KeyChangeRefused("bad_signature", "a signature was made by no built in key over these bytes")
        by_code.add(signer)
    if not by_recovery:
        raise KeyChangeRefused("too_few_signatures", "no recovery key signed the key change")

    change = parse_key_change(json_bytes)

    # a code key the file itself retires cannot be one of its signers
    retired = frozenset(change.retire)
    signers = len(by_recovery) + len([raw for raw in by_code if not _listed(raw, retired)])
    if change.add and signers < 2:
        raise KeyChangeRefused("too_few_signatures", "adding a key needs two different keys, one of them a recovery key")

    _check_rollback(change, state, built)
    _check_sense(change, built)
    return change


# ----------------------------------------------------------------------------------------------- what UVR keeps


def _default_dir() -> Path:
    from uvr6.packs import loader

    return loader.packs_dir()


def read_key_state(path) -> KeyState:
    """``key_state.json``. A missing record reads as empty. A damaged one too, and is logged."""
    try:
        with open(path, "rb") as handle:
            raw = handle.read(MAX_CHANGE_BYTES + 1)
    except OSError:
        return KeyState()
    try:
        data = json.loads(raw.decode("utf-8"))
        serial, digest, retired = data["serial"], data["sha256"], data["retired"]
        if type(serial) is not int or not 0 <= serial <= MAX_SERIAL:
            raise ValueError("serial")
        if not isinstance(digest, str) or (digest and not _HEX_64.fullmatch(digest)):
            raise ValueError("sha256")
        if type(retired) is not list or not all(isinstance(f, str) and _HEX_64.fullmatch(f) for f in retired):
            raise ValueError("retired")
        return KeyState(serial=serial, sha256=digest, retired=frozenset(retired))
    except Exception as e:  # noqa: BLE001 (any shape of damage reads as empty)
        log.warning("The key change record %s could not be read (%s), starting it again.", path, type(e).__name__)
        return KeyState()


def _write_whole(target: Path, data: bytes) -> None:
    """Write a file whole: to a temporary file beside it, which then replaces it."""
    partial = target.with_name(f"{target.name}.{os.getpid()}.{secrets.token_hex(4)}.part")
    try:
        with open(partial, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(partial, target)
    except OSError:
        try:
            os.remove(partial)
        except OSError:
            pass
        raise


def _record(folder: Path, change: KeyChange, built: BuiltIn) -> KeyState:
    """Remember the change's serial and its retirements, under the same lock file rule as the pack
    record. The record is read again and compared under the lock (another UVR window may have
    accepted a newer file since). Raises KeyChangeRefused when it is newer or cannot be written:
    a change that cannot be remembered is not applied."""
    from uvr6.packs import loader

    target = Path(folder) / KEY_STATE_NAME
    try:
        with loader._state_lock(target):
            state = read_key_state(target)
            _check_rollback(change, state, built)
            wanted = KeyState(serial=change.serial, sha256=change.sha256, retired=state.retired | frozenset(change.retire))
            if wanted == state:
                return state
            text = json.dumps({"format": 1, "serial": wanted.serial, "sha256": wanted.sha256,
                               "retired": sorted(wanted.retired)}, sort_keys=True, indent=1)
            try:
                _write_whole(target, text.encode("utf-8"))
            except OSError as e:
                raise KeyChangeRefused("unrecorded", f"the key change record {target} could not be written ({e})") from None
            return wanted
    except PackRefused as refusal:
        raise KeyChangeRefused("unrecorded", refusal.detail) from None


def _read_bounded(path: Path, limit: int):
    """(present, bytes). A file that is not there is (False, None). One that is there and cannot
    be read is (True, None). At most ``limit + 1`` bytes are read, so a file that is too long is
    seen as too long and never read whole."""
    try:
        with open(path, "rb") as handle:
            return True, handle.read(limit + 1)
    except FileNotFoundError:
        return False, None
    except OSError:
        return True, None


def _stat(path: Path):
    try:
        info = os.stat(path)
    except OSError:
        return None
    return (info.st_size, info.st_mtime_ns)


def _with_change(built: BuiltIn, change: KeyChange, state: KeyState) -> Trust:
    code = list(built.code)
    known = {raw for _label, raw in code}
    added = []
    for label, role, raw in change.add:
        if role != "code" or raw in known:
            continue
        known.add(raw)
        code.append((label, raw))
        added.append(label)
    return Trust(code=tuple(code), retired=state.retired | frozenset(change.retire), serial=change.serial,
                 sha256=change.sha256, added=tuple(added))


def _compute(folder: Path, built: BuiltIn) -> Trust:
    if not built.recovery:
        # no recovery key in this build: no key change can be believed, so none is even read
        return Trust(code=built.code)
    state = read_key_state(folder / KEY_STATE_NAME)
    plain = Trust(code=built.code, retired=state.retired)
    json_there, json_bytes = _read_bounded(folder / KEY_CHANGE_NAME, MAX_CHANGE_BYTES)
    sig_there, sig_bytes = _read_bounded(folder / KEY_CHANGE_SIG_NAME, MAX_SIG_BYTES)
    if not json_there and not sig_there:
        return plain
    try:
        if json_bytes is None or sig_bytes is None:
            raise KeyChangeRefused("unreadable", "the key change or its signature file is missing or could not be read")
        change = verify_key_change(json_bytes, sig_bytes, built=built, state=state)
        known = state.serial == change.serial and state.sha256 == change.sha256 and set(change.retire) <= state.retired
        if not known:
            # the record first: a change that cannot be remembered is not applied
            state = _record(folder, change, built)
    except KeyChangeRefused as refusal:
        log.warning("Key change ignored (%s): %s. %s UVR keeps the keys it had.", refusal.code,
                    folder / KEY_CHANGE_NAME, refusal.detail)
        return plain
    return _with_change(built, change, state)


def current(packs_dir=None, built: BuiltIn | None = None) -> Trust:
    """The keys in effect: the built in ones, changed by the key change file kept in ``packs_dir``
    when that file passes every check. The kept copy is checked again whenever it, its signatures
    or the record changed on disk, so editing it does nothing. The answer is remembered while the
    three files keep their sizes and times of change."""
    built = built if built is not None else built_in()
    if not built.recovery:
        return Trust(code=built.code)
    folder = Path(packs_dir) if packs_dir is not None else _default_dir()
    names = (KEY_CHANGE_NAME, KEY_CHANGE_SIG_NAME, KEY_STATE_NAME)
    token = (str(folder), built, tuple(_stat(folder / name) for name in names))
    with _cache_lock:
        if token in _CACHE:
            return _CACHE[token]
    found = _compute(folder, built)
    # the record may have been written just now: remember the answer under what is on disk after
    after = (str(folder), built, tuple(_stat(folder / name) for name in names))
    with _cache_lock:
        if len(_CACHE) >= _CACHE_LIMIT:
            _CACHE.clear()
        if after[2][:2] == token[2][:2]:
            _CACHE[after] = found
    return found


def effective_code_keys(packs_dir=None, built: BuiltIn | None = None) -> tuple:
    """The code keys in effect as (label, 64 hex): built in, plus added, minus retired, minus
    revoked. Any one of them may sign a pack."""
    built = built if built is not None else built_in()
    trust = current(packs_dir, built)
    refused = trust.retired | built.revoked
    return tuple((label, raw.hex()) for label, raw in trust.code if not _listed(raw, refused))


def role_label(fingerprint: str, packs_dir=None, built: BuiltIn | None = None) -> str:
    """The role label of a key by its fingerprint ("code-2"), or "" for a key UVR does not know."""
    built = built if built is not None else built_in()
    wanted = str(fingerprint).strip().lower()
    for label, raw in tuple(built.recovery) + tuple(current(packs_dir, built).code):
        if ed25519.fingerprint(raw) == wanted:
            return label
    return ""


def added_notice(change: KeyChange) -> list:
    """The lines UVR says once when a key change that adds a key was accepted, so a signing key
    never appears without a trace."""
    return [f"UVR's developer added a signing key for network packs ({label})." for label, _role, _raw in change.add]


def apply_downloaded(json_bytes, sig_bytes, packs_dir=None, built: BuiltIn | None = None) -> KeyChange | None:
    """Check a key change that was just fetched and keep it when it passes: the record first, then
    the two files beside the packs. Returns the change, or None when it was ignored (one log line
    says why, and UVR keeps what it had)."""
    built = built if built is not None else built_in()
    try:
        folder = Path(packs_dir) if packs_dir is not None else _default_dir()
        before = read_key_state(folder / KEY_STATE_NAME)
        change = verify_key_change(json_bytes, sig_bytes, built=built, state=before)
        _record(folder, change, built)
        try:
            _write_whole(folder / KEY_CHANGE_SIG_NAME, bytes(sig_bytes))
            _write_whole(folder / KEY_CHANGE_NAME, bytes(json_bytes))
        except OSError as e:
            raise KeyChangeRefused("unrecorded", f"the key change could not be kept in {folder} ({e})") from None
    except KeyChangeRefused as refusal:
        log.warning("Downloaded key change ignored (%s): %s UVR keeps the keys it had.", refusal.code, refusal.detail)
        return None
    forget()
    if change.serial > before.serial:
        for line in added_notice(change):
            log.warning("%s", line)
    return change


def forget() -> None:
    """Drop the remembered answers (after a new key change was kept)."""
    with _cache_lock:
        _CACHE.clear()


__all__ = ["KEY_CHANGE_NAME", "KEY_CHANGE_SIG_NAME", "KEY_STATE_NAME", "SIGN_PREFIX", "MAX_CHANGE_BYTES", "MAX_SIG_BYTES",
           "KeyChangeRefused", "BuiltIn", "KeyChange", "KeyState", "Trust", "key_bytes", "built_in", "built_in_problems",
           "signing_message", "parse_key_change", "verify_key_change", "read_key_state", "current",
           "effective_code_keys", "role_label", "added_notice", "apply_downloaded", "forget"]
