"""File helpers: content hashing for cache invalidation, safe names."""
from __future__ import annotations

import hashlib
import os

SUPPORTED_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".aiff", ".aif")


def file_hash(path: str, block: int = 1 << 20) -> str:
    """Hash file size + mtime + first/last blocks.

    Full-content hashing of large audio files is slow; size+mtime plus head
    and tail blocks is a practical fingerprint for cache invalidation.
    """
    h = hashlib.sha1()
    st = os.stat(path)
    h.update(f"{st.st_size}:{int(st.st_mtime)}".encode())
    with open(path, "rb") as f:
        h.update(f.read(block))
        if st.st_size > 2 * block:
            f.seek(-block, os.SEEK_END)
            h.update(f.read(block))
    return h.hexdigest()


def is_supported_audio(path: str) -> bool:
    return path.lower().endswith(SUPPORTED_EXTENSIONS)


def collect_audio_files(paths) -> list[str]:
    """Expand a mix of files and folders into a deduplicated, ordered list of
    supported audio file paths.  Folders are scanned recursively; hidden
    files and directories are skipped."""
    out: list[str] = []
    seen: set[str] = set()

    def add(p: str) -> None:
        ap = os.path.abspath(p)
        if ap not in seen and is_supported_audio(ap) and os.path.isfile(ap):
            seen.add(ap)
            out.append(ap)

    for p in paths:
        if os.path.isdir(p):
            for root, dirs, files in os.walk(p):
                dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                for name in sorted(files):
                    if not name.startswith("."):
                        add(os.path.join(root, name))
        else:
            add(p)
    return out


def safe_stem(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    return "".join(c if c.isalnum() or c in "-_ " else "_" for c in stem).strip()
