"""Dynamic Band Splitting separators adapted from JusperLee/Dynamic-Band-Splitting.

Vendored for UVR6 from ``models/dynamic_band_splitting/__init__.py`` of Music-Source-Separation-Training
by Roman Solovyev (ZFTurbo), https://github.com/ZFTurbo/Music-Source-Separation-Training, commit
10b47380c0941226a7f1d5ba0cda63957429b7c2, MIT License (Copyright (c) 2024 Roman Solovyev (ZFTurbo)).
MSST adapted the networks from Dynamic Band Splitting by JusperLee (Apache License 2.0),
https://github.com/JusperLee/Dynamic-Band-Splitting (paper: arXiv 2610.14993). The MSST files
carry no separate licence notice for the upstream repository.

The code is the reference's, unchanged apart from this note and reworded comments.
"""

from .bsrnn import DBSBSRNN
from .bs_roformer import DBSBSRoformer
from .mel_roformer import DBSMelRoformer

__all__ = ["DBSBSRNN", "DBSBSRoformer", "DBSMelRoformer"]
