"""VitMel RoFormer: MSST's model type ``vit_mel_roformer`` as a model variant.

The network is ``uvr6.archs.vit_mel_roformer`` (vendored from Music-Source-Separation-Training by
Roman Solovyev (ZFTurbo), MIT, which took it from Qiuqiang Kong's music_source_separation, MIT):
a mel band split of the complex STFT, a Vision Transformer style patch embedding over time and
bands, Transformer blocks that alternate between the time and the frequency axis with rotary
positions, and one complex mask per stem. It shares no module with UVR's Mel-Band Roformer (other
band split, norms, attention and rotary table), so nothing of ``uvr6.archs.roformer`` is reused.

No trained model of this type is published at the time of writing. The variant
exists so that one is recognized, installed and run the way MSST runs it when it appears.

How a model is told apart, from the checkpoint's tensor names: the mel tables of the band split
(``bandsplit.melbanks``), the rotary table (``rope.w``), the patch layers (``patch.weight``,
``unpatch.weight``) and the two stacks of blocks (``t_blocks.0.attn.qkv_linear.weight``,
``f_blocks.0.attn.qkv_linear.weight``). SubRoformer also has ``rope.w`` and ``qkv_linear`` layers,
but under ``blocks.N.time_block`` beside ``sb_filter.w``, and it has no ``bandsplit``: it is never
taken for this network. The stock Roformers have ``mask_estimators`` and no ``rope.w``. Without
tensor names the metadata's own kind, MSST's model type name, or a yaml whose ``model:`` section
has this network's options claims the model.

How it is run, which is MSST's ``demix`` in its generic mode (``utils/model_utils.py`` at commit
10b47380): chunks of ``audio.chunk_size`` stepped by the chunk divided by the overlap, a reflected
border, linear fades of a tenth of the chunk built per chunk, overlap add divided by the window
sum. That is UVR's own loop for yaml models (``CHUNK_FADES``). From MSST's ``inference.py`` around
it: ``inference.normalize`` is honoured when the yaml asks for it, and a model whose
``audio.sample_rate`` is not 44100 listens at its own rate. The overlap and the batch size are
UVR's settings, as for every yaml model.

One addition for UVR's segment size setting: the network returns ``hop_length * (frames - 1)``
samples, which is the input's length only when that is a multiple of the hop (MSST's configs
choose such a chunk, and MSST fails on any other). ``VitMelRoformerPadded`` pads a chunk of another
length with zeros to the next multiple and cuts the result back, so every chunk length UVR can
produce gives an output of the input's length. A chunk that is a multiple of the hop goes through
the reference's forward untouched.
"""
from __future__ import annotations

import dataclasses

import torch.nn.functional as F

from uvr6.archs.vit_mel_roformer import VitMelRoformer
from uvr6.inference import variants as V

FAMILY = "Mel-Band Roformer"
LABEL = "VitMel RoFormer, MSST vit_mel_roformer"
KIND = "VitMel RoFormer"
MSST_MODEL_TYPE = "vit_mel_roformer"

MARKERS = ("bandsplit.melbanks", "rope.w", "patch.weight", "unpatch.weight",
           "t_blocks.0.attn.qkv_linear.weight", "f_blocks.0.attn.qkv_linear.weight")
HEADS = frozenset({"bandsplit", "patch", "unpatch", "rope", "t_blocks", "f_blocks"})
# heads of the networks this one must never be taken for
FOREIGN_HEADS = frozenset({"sb_filter", "blocks", "mask_estimators", "band_split", "layers", "separation_net", "encoder"})
# options of the yaml's model section that only this network has together
CONFIG_KEYS = frozenset({"n_bands", "band_dim", "patch_size", "rope_len"})


class VitMelRoformerPadded(VitMelRoformer):
    """The vendored network (same modules, same tensor names) for any input length."""

    def forward(self, audio):
        length = audio.shape[-1]
        pad = -length % self.hop_length
        if pad == 0:
            return super().forward(audio)
        return super().forward(F.pad(audio, (0, pad)))[..., :length]


def claims_state_dict(keys) -> bool:
    """The installer's probe: the mel band split, the patch layers, the rotary table and both
    stacks of blocks, and no head of another network."""
    keys = frozenset(keys)
    heads = {k.split(".")[0] for k in keys}
    if not HEADS <= heads or heads & FOREIGN_HEADS:
        return False
    return all(marker in keys for marker in MARKERS)


def _yaml_model_type(config) -> str | None:
    """``training.model_type`` when the yaml carries it."""
    value = V.section_value(V.config_section(config, "training"), "model_type", None)
    return str(value) if value else None


def detect(signals: V.Signals) -> bool:
    """The checkpoint decides when its tensor names are known. Without them: the metadata's kind,
    MSST's model type name (in the metadata or in the yaml), or the yaml's own options."""
    if signals.state_keys:
        return claims_state_dict(signals.state_keys)
    if signals.model_type in (KIND, MSST_MODEL_TYPE):
        return True
    if _yaml_model_type(signals.config) == MSST_MODEL_TYPE:
        return True
    return CONFIG_KEYS <= signals.model_keys


def build(config, device):
    """MSST's ``get_model_from_config``: ``VitMelRoformer(**dict(config.model))``. The class takes
    and ignores options it does not know (``**kwargs``), as in MSST."""
    section = V.config_section(config, "model")
    model = VitMelRoformerPadded(**dict(section or {}))
    outputs = V.stem_spec(config).count
    if outputs and outputs != model.num_stems:
        raise ValueError(f"The config names {outputs} stem(s) in its training section but the network predicts "
                         f"{model.num_stems} (model.num_stems). MSST cannot run such a config either.")
    return model


def inference(config) -> V.InferenceSpec:
    """How MSST runs the model. Its generic demix is UVR's fades mode. MSST's ``inference.py`` loads
    every file at ``audio.sample_rate``, so a model of another rate than 44100 listens at its own
    rate here too (UVR resamples the mixture in and the stems back, with or without the yaml's
    ``inference.resample``). This model type has no UVR5 history to keep. MSST's input
    normalization applies when ``inference.normalize`` is true."""
    spec = V.yaml_inference_spec(config)
    rate = spec.sample_rate
    if rate is None:
        try:
            declared = int(V.section_value(V.config_section(config, "audio"), "sample_rate", V.DEFAULT_SAMPLE_RATE))
        except (TypeError, ValueError):
            declared = V.DEFAULT_SAMPLE_RATE
        if declared > 0 and declared != V.DEFAULT_SAMPLE_RATE:
            rate = declared
    normalize = V.section_value(V.config_section(config, "inference"), "normalize", False) is True
    return dataclasses.replace(spec, chunk_mode=V.CHUNK_FADES, normalize=normalize, sample_rate=rate)


V.register(V.ModelVariant(
    name="vit_mel_roformer",
    family=FAMILY,
    label=LABEL,
    model_type=None,
    kind=KIND,
    detect=detect,
    build=build,
    inference=inference,
    priority=10,
    claims_state_dict=claims_state_dict,
))
