"""The catalog of model variants (uvr6.inference.variants.ModelVariant declarations).

One module per community variant: it holds or imports the network, declares how the model is
detected, built, loaded and run, and registers itself. ``load_catalog`` imports every module in
this package once, so adding a variant means adding a file here and nothing else.
"""
from __future__ import annotations

import importlib
import pkgutil
import threading

_loaded = False
_lock = threading.RLock()


def load_catalog() -> None:
    """Import every variant module once. The flag is set after the imports and under a lock: the
    window's warm up thread and the GUI thread both ask at start, and a flag set first would let
    the second caller go on with a half loaded catalog. The lock is reentrant because a variant
    module may ask for the catalog while it is being imported."""
    global _loaded
    if _loaded:
        return
    with _lock:
        if _loaded:
            return
        for module in pkgutil.iter_modules(__path__):
            if module.name.startswith("_"):
                continue
            importlib.import_module(f"{__name__}.{module.name}")
        _loaded = True


def load_pack(name: str) -> bool:
    """Ask the network packs (``uvr6.packs``) for a variant or an installer kind that no module of
    this package has. True when a signed pack in the user data folder provides it and passed every
    check, and its variant is now registered like any other.

    The whole catalog is loaded first and the pack is loaded under the catalog's own lock. So a
    built in variant of the same name always wins, and two threads that ask at once never see a
    half loaded catalog or load one pack twice. Nothing is looked at until a model asks: a start
    without packs costs nothing."""
    load_catalog()
    with _lock:
        from uvr6.packs import loader

        return loader.provide(name)
