"""BS-Roformer (Official): the band split RoFormer by asriverwang, MSST's ``bs_roformer_official``.

The network is ``uvr6.archs.roformer_official.BSRoFormer``, vendored from
``models/BSRoFormer_official/bsroformer.py`` of Music-Source-Separation-Training (ZFTurbo, MIT) at
commit 10b47380, which names https://github.com/asriverwang/BS-RoFormer as its source. Licence of
the network code: none stated in the files or upstream (see the package docstring).

It is not the lucidrains BS-Roformer that UVR already has: other module names
(``multi_band_transform``, ``transformer_stack``, ``mask_estimation``), a torchaudio STFT, one stem
per model, and a yaml with ``num_feature``, ``window_size``, ``hop_size`` and the optional
``subspec_idxs`` and ``n_band_per_subspec``. No trained weights were public when this was written.
The variant exists so that a model is recognised, installed and run as MSST runs it when one
appears. ``_official.py`` holds what it shares with the mel variant.
"""
from __future__ import annotations

from uvr6.archs.roformer_official import BSRoFormer
from uvr6.archs.variants import _official as O
from uvr6.inference import variants as V

FAMILY = "BS-Roformer"
LABEL = "BS-Roformer (Official), MSST bs_roformer_official"
KIND = "BS-Roformer (Official)"
MSST_TYPE = O.MSST_BS_TYPE
MARKERS = O.BS_MARKERS


class BSRoFormerOfficial(O.HopAligned, BSRoFormer):
    """The vendored network. Only an input that is not a multiple of the hop is treated differently."""


def claims_state_dict(keys) -> bool:
    """The installer's probe: the official heads with the band split names inside."""
    return O.claims(keys, MARKERS)


def detect(signals: V.Signals) -> bool:
    return O.detect(signals, MARKERS, False, KIND, MSST_TYPE)


def build(config, device):
    return O.build(BSRoFormerOfficial, config, KIND)


V.register(V.ModelVariant(
    name="bs_roformer_official",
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
