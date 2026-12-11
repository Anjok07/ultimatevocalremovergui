"""The keys UVR6 trusts for network packs, by role, and what has been revoked.

Every key here is an Ed25519 PUBLIC key, 64 hexadecimal characters, listed with a role label such
as ``code-1`` or ``recovery-2``. A label names a role and a number, never a person. The lists are
EMPTY until the keys are made, and while ``CODE_KEYS`` is empty UVR6 refuses every pack. Only public keys ever belong in this file. The
private halves stay offline with their holders.

``CODE_KEYS`` may sign network packs and nothing else. Any one of them is enough for a pack.

``RECOVERY_KEYS`` may sign the key change file and nothing else (``uvr6.packs.trust``). A key
change can retire a code key or add one between releases. A pack signed with a recovery key is
refused. One key has one role: a key listed under both is ignored in both.
A build ships with both lists filled or both empty.

``TRUSTED_KEYS`` is the old name of the code keys, kept so code that reads it still works. It is
derived from ``CODE_KEYS``. Fill ``CODE_KEYS``, never this.

``REVOKED_KEYS`` holds fingerprints (``uvr6.packs.ed25519.fingerprint``: the SHA-256 of the public
key, as hexadecimal) of keys that must no longer be believed. A pack signed with one is refused
even when the key is still listed above.

``REVOKED_PACKS`` holds ``(pack id, version, manifest sha256)`` for single packs that must no
longer load. ``"*"`` in the version or the sha256 place matches any.

``REVOKED_UNSIGNED`` is reserved for Developer Mode: SHA-256 values of unsigned
pack files that must never load.

``KEY_CHANGE_FLOOR`` is the lowest serial of a key change file this build accepts. Each release
folds the current key change into the lists above and raises the floor, so an old file cannot be
served to a fresh install.

Other keys are handed to the loader through its ``trusted_keys`` parameter, or to
``uvr6.packs.trust`` through its parameters, without editing this file.
"""
from __future__ import annotations

CODE_KEYS: tuple[tuple[str, str], ...] = ()            # (label, 64 hex), for example ("code-1", "ab12...")

RECOVERY_KEYS: tuple[tuple[str, str], ...] = ()        # (label, 64 hex), for example ("recovery-1", "cd34...")

TRUSTED_KEYS: tuple[str, ...] = tuple(key for _label, key in CODE_KEYS)

REVOKED_KEYS: tuple[str, ...] = ()

REVOKED_PACKS: tuple[tuple[str, str, str], ...] = ()

REVOKED_UNSIGNED: tuple[str, ...] = ()

KEY_CHANGE_FLOOR: int = 0

MAX_CODE_KEYS = 6
