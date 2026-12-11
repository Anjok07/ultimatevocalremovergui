"""Ed25519 signatures in plain Python (RFC 8032), for the network packs.

UVR6 bundles no cryptography library, and a pack must be checked before a single line of it runs,
so the check is written here with nothing but ``hashlib``. ``verify`` is what the application uses.
``sign`` and ``public_key`` are for the offline signing tool only.

``verify`` follows RFC 8032 section 5.1.7 with the cofactorless equation ``[S]B = R + [k]A``, and
it is strict about encodings: a signature whose S is not below the group order is refused (the
same signature could otherwise be written in two ways), and so is a point whose y is not below the
field prime or whose x is zero with the sign bit set. A public key of small order is refused too.
"""
from __future__ import annotations

import hashlib

P = 2 ** 255 - 19                                                    # the field prime
L = 2 ** 252 + 27742317777372353535851937790883648493                # the order of the base point
D = (-121665 * pow(121666, P - 2, P)) % P                            # the curve constant
SQRT_M1 = pow(2, (P - 1) // 4, P)                                    # a square root of -1

KEY_BYTES = 32
SIGNATURE_BYTES = 64

_MASK_255 = (1 << 255) - 1
_IDENTITY = (0, 1, 1, 0)


def _recover_x(y: int, sign: int):
    """The x of a point from its y and the sign bit, None when no such point exists or the
    encoding is not the canonical one."""
    if y >= P:
        return None
    x2 = (y * y - 1) * pow(D * y * y + 1, P - 2, P) % P
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (P + 3) // 8, P)
    if (x * x - x2) % P != 0:
        x = x * SQRT_M1 % P
    if (x * x - x2) % P != 0:
        return None
    if (x & 1) != sign:
        x = P - x
    return x


_BASE_Y = 4 * pow(5, P - 2, P) % P
_BASE_X = _recover_x(_BASE_Y, 0)
_BASE = (_BASE_X, _BASE_Y, 1, _BASE_X * _BASE_Y % P)


def _add(p, q):
    """Point addition in extended coordinates (RFC 8032 section 5.1.4). The formula is complete,
    so it also doubles a point."""
    a = (p[1] - p[0]) * (q[1] - q[0]) % P
    b = (p[1] + p[0]) * (q[1] + q[0]) % P
    c = 2 * p[3] * q[3] * D % P
    d = 2 * p[2] * q[2] % P
    e, f, g, h = b - a, d - c, d + c, b + a
    return (e * f % P, g * h % P, f * g % P, e * h % P)


def _multiply(scalar: int, point):
    result = _IDENTITY
    while scalar > 0:
        if scalar & 1:
            result = _add(result, point)
        point = _add(point, point)
        scalar >>= 1
    return result


def _same_point(p, q) -> bool:
    return (p[0] * q[2] - q[0] * p[2]) % P == 0 and (p[1] * q[2] - q[1] * p[2]) % P == 0


def _encode(point) -> bytes:
    z_inverse = pow(point[2], P - 2, P)
    x = point[0] * z_inverse % P
    y = point[1] * z_inverse % P
    return (y | ((x & 1) << 255)).to_bytes(32, "little")


def _decode(data: bytes):
    """A point from its 32 bytes, None when the bytes are not the canonical encoding of a point."""
    if len(data) != 32:
        return None
    value = int.from_bytes(data, "little")
    sign = value >> 255
    y = value & _MASK_255
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, x * y % P)


def _hash_to_scalar(*parts: bytes) -> int:
    digest = hashlib.sha512()
    for part in parts:
        digest.update(part)
    return int.from_bytes(digest.digest(), "little") % L


def verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    """Whether ``signature`` is the Ed25519 signature of ``message`` under ``public_key``.

    Never raises: anything malformed is simply not a valid signature."""
    try:
        public_key = bytes(public_key)
        message = bytes(message)
        signature = bytes(signature)
    except (TypeError, ValueError):
        return False
    if len(public_key) != KEY_BYTES or len(signature) != SIGNATURE_BYTES:
        return False
    a_point = _decode(public_key)
    if a_point is None:
        return False
    if _same_point(_multiply(8, a_point), _IDENTITY):
        # one of the eight points of small order: as a key it would accept signatures nobody made
        return False
    r_bytes = signature[:32]
    r_point = _decode(r_bytes)
    if r_point is None:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= L:
        return False
    k = _hash_to_scalar(r_bytes, public_key, message)
    left = _multiply(s, _BASE)
    right = _add(r_point, _multiply(k, a_point))
    return _same_point(left, right)


def usable_key(public_key) -> bool:
    """Whether ``verify`` would even consider this public key: 32 bytes, the canonical encoding of
    a point, and not one of the eight points of small order. Never raises."""
    try:
        public_key = bytes(public_key)
    except (TypeError, ValueError):
        return False
    if len(public_key) != KEY_BYTES:
        return False
    point = _decode(public_key)
    if point is None:
        return False
    return not _same_point(_multiply(8, point), _IDENTITY)


def _expand_seed(seed: bytes):
    if len(seed) != KEY_BYTES:
        raise ValueError("an Ed25519 private key is 32 bytes")
    digest = hashlib.sha512(seed).digest()
    a = int.from_bytes(digest[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return a, digest[32:]


def public_key(seed: bytes) -> bytes:
    """The public key of a 32 byte private key (the seed of RFC 8032)."""
    a, _prefix = _expand_seed(bytes(seed))
    return _encode(_multiply(a, _BASE))


def sign(seed: bytes, message: bytes) -> bytes:
    """The Ed25519 signature of ``message`` with the 32 byte private key ``seed``.

    For the offline signing tool only. It is NOT constant time: the time it takes
    depends on the key, which is fine on an offline signing machine and nowhere else. The
    application itself never signs anything and never holds a private key."""
    seed = bytes(seed)
    message = bytes(message)
    a, prefix = _expand_seed(seed)
    a_bytes = _encode(_multiply(a, _BASE))
    r = _hash_to_scalar(prefix, message)
    r_bytes = _encode(_multiply(r, _BASE))
    k = _hash_to_scalar(r_bytes, a_bytes, message)
    s = (r + k * a) % L
    return r_bytes + s.to_bytes(32, "little")


def fingerprint(key: bytes) -> str:
    """A short name for a public key (the SHA-256 of its bytes), used by the revocation list."""
    return hashlib.sha256(bytes(key)).hexdigest()


__all__ = ["verify", "usable_key", "sign", "public_key", "fingerprint", "KEY_BYTES", "SIGNATURE_BYTES", "L", "P"]
