"""What the two official RoFormer variants share (``bs_roformer_official``, ``mel_roformer_official``).

The networks are vendored in ``uvr6.archs.roformer_official`` (MSST ``models/BSRoFormer_official``
at commit 10b47380, the code of https://github.com/asriverwang/BS-RoFormer). This module holds the
parts that are the same for both variants: how they are told apart from every other network, how
the yaml is read, and how MSST runs them.

Detection. Both networks have the top level modules ``multi_band_transform``,
``transformer_stack`` and ``mask_estimation`` (beside ``stft``, ``istft``, ``rotary_emb_t`` and
``rotary_emb_k``), which no other network in UVR has: the stock Roformers and their community
flavours have ``band_split``, ``layers`` and ``mask_estimators``, SCNet has ``encoder`` and
``separation_net``, SubRoformer has ``sb_filter``, VitMel has ``bandsplit`` and ``t_blocks``,
SCNet Roformer has ``first_conv``, Dynamic Band Splitting has ``chunkers`` or ``router``. The
two are told apart by the names inside: ``multi_band_transform.band_transforms`` and
``mask_estimation.mask_estimators`` for the band split network,
``multi_band_transform.mel_band_transforms`` and ``mask_estimation.mask_estimations`` for the
mel network. The yaml says the same thing with ``mel_bands`` (mel) or without it (band split)
beside ``num_feature``, ``window_size`` and ``hop_size``, keys no other config uses together.

How MSST runs them (``utils/model_utils.py`` ``demix`` at 10b47380): the generic mode, which is
UVR's fade window chunking (reflect padded borders, a linear fade of a tenth of the chunk, no
fade in on the first chunk and no fade out on the last), the chunk from ``audio.chunk_size`` and
``inference.normalize`` only when the yaml sets it to true. The network returns one stem as
``(batch, channels, samples)``. With a ``target_instrument`` that is the one output and the other
stem is the mixture minus it. Without a target MSST adds the same output into every instrument
of ``training.instruments`` (the broadcast in its overlap add), and UVR's overlap add does the
same, so the result is the same there too.

One addition outside the reference. The iSTFT of the reference returns ``floor(samples / hop) *
hop`` samples, so a chunk that is not a multiple of the hop comes back shorter than it went in.
MSST's ``demix`` cannot run such a chunk at all (its overlap add fails on the shapes), and the
example configs use multiples (131584 = 257 * 512). UVR lets the user choose a segment size,
which can give such a chunk, and its overlap add would then count the window where no audio was
added. ``HopAligned`` pads such an input with zeros to the next multiple and cuts the output
back. An input that is a multiple of the hop goes through the reference forward untouched.
"""
from __future__ import annotations

import dataclasses

import torch.nn.functional as F

from uvr6.inference import variants as V

HEADS = frozenset({"multi_band_transform", "transformer_stack", "mask_estimation"})
BS_MARKERS = ("multi_band_transform.band_transforms.0.ff.weight", "mask_estimation.mask_estimators.0.ff_1.weight")
MEL_MARKERS = ("multi_band_transform.mel_band_transforms.0.ff.weight", "mask_estimation.mask_estimations.0.ff_1.weight")

# the keys every config of these two networks has in its model section, and no other config has together
CONFIG_KEYS = frozenset({"input_channels", "output_channels", "depth", "num_feature", "window_size", "hop_size"})
MEL_KEY = "mel_bands"

MSST_BS_TYPE = "bs_roformer_official"
MSST_MEL_TYPE = "mel_roformer_official"


class HopAligned:
    """A mixin in front of the vendored network: an input whose length is not a multiple of the
    hop is padded with zeros to the next multiple and the output is cut back to the input's
    length. A multiple of the hop reaches the reference forward as it is."""

    def forward(self, mix):
        extra = (-mix.shape[-1]) % self.stft.hop_length
        if not extra:
            return super().forward(mix)
        return super().forward(F.pad(mix, (0, extra)))[..., :mix.shape[-1]]


def claims(keys, markers) -> bool:
    """Whether the tensor names are an official RoFormer's with the given flavour's markers."""
    keys = frozenset(keys)
    return HEADS <= {k.split(".")[0] for k in keys} and all(marker in keys for marker in markers)


def config_is_official(signals: V.Signals) -> bool:
    return CONFIG_KEYS <= signals.model_keys


def detect(signals: V.Signals, markers, mel: bool, kind: str, msst_type: str) -> bool:
    """The checkpoint decides when its tensor names are known. Without them the metadata's kind
    (UVR's or MSST's name for it) or the yaml's model section does."""
    if signals.state_keys:
        return claims(signals.state_keys, markers)
    if signals.model_type in (kind, msst_type):
        return True
    return config_is_official(signals) and (MEL_KEY in signals.model_keys) == mel


def build(cls, config, kind: str):
    """``cls(**dict(config.model))`` as MSST's ``get_model_from_config`` does, with the names of
    options the network does not have in place of the constructor's TypeError."""
    kwargs = V.network_kwargs(cls, V.config_section(config, "model"))
    bad = V.unsupported_options(cls, kwargs.keys())
    if bad:
        raise V.UnsupportedModelOptions(kind, bad)
    return cls(**kwargs)


def channels(config) -> V.ChannelSpec:
    """The network's own ``input_channels`` (the config's audio section when the model does not say)."""
    n = V.section_value(V.config_section(config, "model"), "input_channels", None)
    if n is None:
        return V.channel_spec(config)
    n = 1 if int(n) == 1 else 2
    return V.ChannelSpec(input_channels=n, output_channels=n)


def inference(config) -> V.InferenceSpec:
    """MSST's generic demix: fade windows, and ``inference.normalize`` only when it is true.
    ``inference.chunk_size`` is what MSST prefers over ``audio.chunk_size`` when a yaml has it."""
    section = V.config_section(config, "inference")
    normalize = V.section_value(section, "normalize", False) is True
    chunk = V.section_value(section, "chunk_size", None)
    # the yaml's own declarations first (inference.resample), as for every yaml model
    return dataclasses.replace(V.yaml_inference_spec(config), chunk_mode=V.CHUNK_FADES, normalize=normalize,
                               chunk_size=int(chunk) if chunk else None)
