"""A stand in for a heavy module, imported the first time one of its names is used.

The DSP modules (spec_utils, alignment, levels, key_tempo) name librosa and scipy at the top, as
any module would, and the window imports them for their option names and constants. Importing
scipy.signal, librosa with numba, and torch costs seconds and hundreds of megabytes: paid on
the GUI thread before the first paint, that would be most of the time the window takes to
appear. With a stand in, the window's import
stays light and the real import happens on the first call that needs the module, which is on
the worker thread that does the work.

Usage, at the top of a module, in place of the import::

    librosa = LazyModule("librosa")
    sps = LazyModule("scipy.signal")

Every ``librosa.stft(...)`` in that module then reads unchanged. The first attribute read imports
the module and the attribute is kept on the stand in, so later reads cost a normal attribute
lookup. Python's import lock makes a first use from two threads safe.
"""
from __future__ import annotations

import importlib


class LazyModule:
    def __init__(self, name: str):
        self.__dict__["_name"] = name

    def __getattr__(self, attr: str):
        module = importlib.import_module(self._name)
        value = getattr(module, attr)
        self.__dict__[attr] = value
        return value

    def __repr__(self) -> str:
        return f"<lazy module {self._name!r}>"


__all__ = ["LazyModule"]
