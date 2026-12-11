"""Model Favorites.

A favorite is remembered by what does not change when a model is renamed in
the window: its architecture and its file name (without extension), with
the model's hash beside it when the registry already knows it (the hash
cache, never computed for this). A file that moved or was renamed on disk is
still found by that hash once it has been hashed for any other reason.

favorites.json in the user data folder:

    {"version": 1, "favorites": [{"arch": "MDX-Net", "basename": "UVR-MDX-NET-Inst_HQ_5",
                                  "hash": "...", "added": 1700000000}]}
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

VERSION = 1


@dataclass(frozen=True)
class Favorite:
    arch: str
    basename: str
    hash: str | None = None
    added: float = 0.0

    @property
    def key(self) -> str:
        return f"{self.arch}|{self.basename}"


def identity(arch: str, basename: str) -> str:
    return f"{arch}|{basename}"


class FavoriteStore:
    """The favorites, loaded once and written on every change (atomically)."""

    def __init__(self, path: Path | str, hash_lookup: Callable[[str, str], str | None] | None = None):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._by_key: dict[str, Favorite] = {}
        self._hash_lookup = hash_lookup      # (arch, basename) -> cached hash or None
        self.changed: list[Callable[[], None]] = []
        self._load()

    # --- persistence ---------------------------------------------------------------------------
    def _load(self) -> None:
        # read at every start: no content of the file may stop the application (a file nested a
        # hundred thousand lists deep raises RecursionError, which is not a ValueError)
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except Exception:  # noqa: BLE001
            return
        items = data.get("favorites", []) if isinstance(data, dict) else []
        for item in items if isinstance(items, list) else []:
            try:
                fav = Favorite(str(item["arch"]), str(item["basename"]), item.get("hash") or None, float(item.get("added", 0)))
            except (KeyError, TypeError, ValueError):
                continue
            self._by_key[fav.key] = fav

    def save(self) -> None:
        data = {"version": VERSION, "favorites": [
            {"arch": f.arch, "basename": f.basename, "hash": f.hash, "added": f.added}
            for f in sorted(self._by_key.values(), key=lambda f: f.added)]}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            pass

    def _notify(self) -> None:
        for callback in list(self.changed):
            callback()

    # --- queries ---------------------------------------------------------------------------------
    def is_favorite(self, arch: str, basename: str, model_hash: str | None = None) -> bool:
        with self._lock:
            if not self._by_key:
                return False          # no favorites: nothing to look up, and no file stat per row
            if identity(arch, basename) in self._by_key:
                return True
            if model_hash:
                return any(f.hash == model_hash and f.arch == arch for f in self._by_key.values())
            lookup = self._hash_lookup
        if lookup is not None:
            known = lookup(arch, basename)
            if known:
                with self._lock:
                    return any(f.hash == known and f.arch == arch for f in self._by_key.values())
        return False

    def favorites(self) -> list[Favorite]:
        with self._lock:
            return sorted(self._by_key.values(), key=lambda f: f.added)

    def count(self) -> int:
        with self._lock:
            return len(self._by_key)

    # --- changes ----------------------------------------------------------------------------------
    def add(self, arch: str, basename: str, model_hash: str | None = None) -> None:
        key = identity(arch, basename)
        with self._lock:
            if key in self._by_key:
                return
            if model_hash is None and self._hash_lookup is not None:
                model_hash = self._hash_lookup(arch, basename)
            self._by_key[key] = Favorite(arch, basename, model_hash, time.time())
        self.save()
        self._notify()

    def remove(self, arch: str, basename: str, model_hash: str | None = None) -> None:
        key = identity(arch, basename)
        if model_hash is None and self._hash_lookup is not None and key not in self._by_key:
            # the same file under another name shows a star through its hash: the star is removed
            # the way it is shown
            model_hash = self._hash_lookup(arch, basename)
        with self._lock:
            removed = self._by_key.pop(key, None) is not None
            if not removed and model_hash:
                for k, f in list(self._by_key.items()):
                    if f.hash == model_hash and f.arch == arch:
                        del self._by_key[k]
                        removed = True
        if removed:
            self.save()
            self._notify()

    def toggle(self, arch: str, basename: str, model_hash: str | None = None) -> bool:
        """Flip a model's favorite state; returns the new state."""
        if self.is_favorite(arch, basename, model_hash):
            self.remove(arch, basename, model_hash)
            return False
        self.add(arch, basename, model_hash)
        return True

    def prune(self, present: Iterable[tuple[str, str]]) -> int:
        """Forget favorites whose model is gone (called from a model folder clean up, never on its own)."""
        keep = {identity(a, b) for a, b in present}
        with self._lock:
            gone = [k for k in self._by_key if k not in keep]
            for k in gone:
                del self._by_key[k]
        if gone:
            self.save()
            self._notify()
        return len(gone)


__all__ = ["Favorite", "FavoriteStore", "identity", "VERSION"]
