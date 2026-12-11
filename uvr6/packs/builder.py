"""Writing a network pack file. Used by the offline signing tool. The application itself never
builds or signs a pack.

The zip is written the same way every time (sorted names, one fixed date), so the same files and
the same manifest always give the same pack, byte for byte.
"""
from __future__ import annotations

import io
import zipfile

from uvr6.packs import ed25519, scan
from uvr6.packs.manifest import (FORMAT, MANIFEST_NAME, SIGNATURE_NAME, canonical_bytes, check_libraries,
                                 parse_manifest, sha256_hex, signing_message)

_FIXED_DATE = (1980, 1, 1, 0, 0, 0)


def write_zip(entries) -> bytes:
    """A zip from ``(name, bytes)`` pairs, in the order given. No checks at all."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries:
            info = zipfile.ZipInfo(name, date_time=_FIXED_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, data)
    return buffer.getvalue()


def manifest_dict(*, pack_id: str, name: str, version: str, provides, modules, min_uvr: str, max_uvr: str,
                  requires, source: str, licence: str, credits: str, parity: str, files: dict) -> dict:
    """The manifest of a pack as a plain dict. ``provides`` is a list of (variant, kind) pairs,
    ``modules`` the module files in load order (the entry last), ``files`` maps every file name of
    the pack to its bytes."""
    return {
        "format": FORMAT,
        "id": pack_id,
        "name": name,
        "version": version,
        "provides": [{"variant": variant, "kind": kind} for variant, kind in provides],
        "entry": list(modules)[-1],
        "modules": list(modules),
        "min_uvr": min_uvr,
        "max_uvr": max_uvr,
        "requires": list(requires),
        "source": source,
        "licence": licence,
        "credits": credits,
        "parity": parity,
        "files": {file_name: sha256_hex(data) for file_name, data in files.items()},
    }


def signed_pack(manifest: dict, files: dict, private_key: bytes) -> bytes:
    """The bytes of a signed ``.uvrpack``: the manifest in canonical form, its signature, the files."""
    manifest_bytes = canonical_bytes(manifest)
    signature = ed25519.sign(private_key, signing_message(manifest_bytes))
    entries = [(MANIFEST_NAME, manifest_bytes), (SIGNATURE_NAME, signature)]
    entries += [(file_name, files[file_name]) for file_name in sorted(files)]
    return write_zip(entries)


def check_before_signing(manifest: dict, files: dict):
    """What UVR would refuse without even looking at the signature: the manifest's form, the
    libraries, the code check. Raises PackRefused, so a pack that cannot load is never signed.
    Returns the parsed manifest."""
    parsed = parse_manifest(canonical_bytes(manifest))
    check_libraries(parsed)
    stems = frozenset(module[:-3] for module in parsed.modules)
    for module in parsed.modules:
        scan.scan_source(module, files[module], frozenset(parsed.requires), stems)
    return parsed


__all__ = ["write_zip", "manifest_dict", "signed_pack", "check_before_signing"]
