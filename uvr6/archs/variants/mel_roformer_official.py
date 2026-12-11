"""Mel-Band Roformer (Official): the mel RoFormer by asriverwang, MSST's ``mel_roformer_official``.

The network is ``uvr6.archs.roformer_official.MelRoFormer``, vendored from
``models/BSRoFormer_official/melroformer.py`` of Music-Source-Separation-Training (ZFTurbo, MIT)
at commit 10b47380, which names https://github.com/asriverwang/BS-RoFormer as its source. Licence
of the network code: none stated in the files or upstream (see the package docstring).

It is not the lucidrains Mel-Band Roformer that UVR already has: other module names
(``multi_band_transform.mel_band_transforms``, ``transformer_stack``,
``mask_estimation.mask_estimations``), a torchaudio STFT, band edges from a librosa mel table at
``n_fft = window_size - 1``, one stem per model, and a yaml with ``num_feature``, ``window_size``,
``hop_size`` and ``mel_bands``. No trained weights are known to be public. The variant
exists so that a model is recognised, installed and run as MSST runs it when one appears.
``_official.py`` holds what it shares with the band split variant.
"""
from __future__ import annotations

from uvr6.archs.roformer_official import MelRoFormer
from uvr6.archs.variants import _official as O
from uvr6.inference import variants as V

FAMILY = "Mel-Band Roformer"
LABEL = "Mel-Band Roformer (Official), MSST mel_roformer_official"
KIND = "Mel-Band Roformer (Official)"
MSST_TYPE = O.MSST_MEL_TYPE
MARKERS = O.MEL_MARKERS


class MelRoFormerOfficial(O.HopAligned, MelRoFormer):
    """The vendored network. Only an input that is not a multiple of the hop is treated differently."""


def claims_state_dict(keys) -> bool:
    """The installer's probe: the official heads with the mel names inside."""
    return O.claims(keys, MARKERS)


def detect(signals: V.Signals) -> bool:
    return O.detect(signals, MARKERS, True, KIND, MSST_TYPE)


def build(config, device):
    return O.build(MelRoFormerOfficial, config, KIND)


V.register(V.ModelVariant(
    name="mel_roformer_official",
    family=FAMILY,
    label=LABEL,
    model_type=None,
    kind=KIND,
    detect=detect,
    build=build,
    channels=O.channels,
    inference=O.inference,
    priority=10,
    claims_state_dict=claims_state_dict,
))
