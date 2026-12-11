"""VitMel RoFormer, a Vision Transformer style Mel band RoFormer for music source separation.

The network of MSST's model type ``vit_mel_roformer``, vendored from ``models/VitMelRoFormer`` of
Music-Source-Separation-Training by Roman Solovyev (ZFTurbo),
https://github.com/ZFTurbo/Music-Source-Separation-Training, at commit
10b47380c0941226a7f1d5ba0cda63957429b7c2, MIT License (Copyright (c) 2024 Roman Solovyev
(ZFTurbo)). MSST took it from Qiuqiang Kong's music_source_separation,
https://github.com/qiuqiangkong/music_source_separation, MIT License (Copyright 2025 CUHK
(Qiuqiang Kong)).

``transformer1d.py`` of the reference folder (a single axis variant that MSST's model type does
not build) is not vendored.
"""
from .bsroformer import BSRoformer

# The ViT-style mel roformer is exposed under this name.
VitMelRoformer = BSRoformer

__all__ = ["VitMelRoformer", "BSRoformer"]
