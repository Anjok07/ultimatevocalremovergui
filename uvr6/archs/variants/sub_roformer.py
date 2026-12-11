"""SubRoformer: ArchiMickey's RoFormer over a waveform subband filter bank.

MSST model type ``sub_roformer``, class ``SBRoformer``. The mixture is split by a bank of FIR
filters into complex subbands (118 mel spaced bands in the yaml, 128 once the upper bands are made
linear), each band is demodulated to the baseband and decimated, and a short STFT of every subband
(``n_fft`` 32, hop 8) gives the features. A RoFormer (time and frequency attention with rotary
embeddings, RMS norms, SwiGLU) predicts one complex mask per stem, and the masked subbands are
synthesized back through the bank. The published models are trained at 48 kHz for four stems
(vocals, bass, drums, other).

The network is the vendored ``uvr6.archs.sub_roformer`` (MSST commit 10b47380, MIT License,
Copyright (c) 2026 ArchiMickey, https://github.com/ArchiMickey/SubRoformer, see that package for
the licence text and for what was left out: compiled kernels and flash_attn). Weights:
https://huggingface.co/archimickey/SubRoformer.

Detection. The checkpoint tells the model apart: the rotary table ``rope.w`` and
``blocks.0.time_block.attn.qkv_linear.weight`` (this network's attention layout, which no other
Roformer of UVR has) beside the filter bank's buffers ``sb_filter.w`` and ``sb_filter.f_center``
(or the ``global_frontend`` of the class's STFT front ends). Without tensor names the metadata's
kind or MSST's key claims the model, or a yaml whose ``model`` section is named ``SBRoformer`` or
carries the class's own options.

Inference. MSST's ``demix`` runs the model in its generic mode (reflect padded borders, a fade
window per chunk since MSST PR 265), which is UVR's ``CHUNK_FADES`` loop sample for sample. The
model listens at ``audio.sample_rate`` (48000): the variant states that rate, so UVR resamples the
mixture to it and the stems back (librosa soxr_hq on both sides, the call MSST's
``librosa.load`` makes), whatever else the yaml says. Nothing depends on a file name.

Two options are set by UVR and not by the yaml. ``attn_backend`` is always ``torch``
(``scaled_dot_product_attention``): the flash_attn backend needs half precision, which UVR never
computes in. ``name`` (the author's configs carry ``name: SBRoformer``) is not an option of the
class and is dropped. A ``model`` key the class does not know is refused by name instead of being
swallowed by the constructor's ``**kwargs``.
"""
from __future__ import annotations

import inspect

from uvr6.archs.sub_roformer import SBRoformer
from uvr6.inference import variants as V

FAMILY = "SubRoformer"
LABEL = "SubRoformer: RoFormer over a subband filter bank, MSST sub_roformer"
KIND = "SubRoformer"
MSST_KEY = "sub_roformer"
CLASS_NAME = "SBRoformer"

# the tensors every SBRoformer has (the attention layout and the rotary table of this network)
TRUNK_MARKERS = ("rope.w", "blocks.0.time_block.attn.qkv_linear.weight", "down.weight", "up.weight")
# the waveform subband front end (the published models) ...
SUBBAND_MARKERS = ("sb_filter.w", "sb_filter.f_center")
# ... or one of the class's global STFT front ends
GLOBAL_MARKER = "global_frontend.band_split.proj.weight"

# yaml keys that are not constructor options: the author's configs name the class
IGNORED_OPTIONS = frozenset({"name", "band_dim"}) | V.RUNTIME_ONLY_OPTIONS
# options only this class has: a yaml carrying two of them is a SubRoformer config
YAML_MARKERS = frozenset({"analysis_type", "dim_sp", "subband_n_bands", "max_half_bandwidth", "dsp_backend", "frontend_type"})


def claims_state_dict(keys) -> bool:
    """The installer's probe: the SBRoformer trunk with one of its front ends."""
    keys = frozenset(keys)
    if not all(marker in keys for marker in TRUNK_MARKERS):
        return False
    return all(marker in keys for marker in SUBBAND_MARKERS) or GLOBAL_MARKER in keys


def _yaml_says_so(signals: V.Signals) -> bool:
    section = V.config_section(signals.config, "model")
    if str(V.section_value(section, "name", "") or "") == CLASS_NAME:
        return True
    return len(signals.model_keys & YAML_MARKERS) >= 2


def detect(signals: V.Signals) -> bool:
    """The checkpoint decides when its tensor names are known. Without them the metadata's own
    kind (or MSST's key) claims the model, or a yaml that is a SubRoformer config when the
    metadata names no type."""
    if signals.state_keys:
        return claims_state_dict(signals.state_keys)
    if signals.model_type in (KIND, MSST_KEY):
        return True
    if signals.model_type:
        return False
    return _yaml_says_so(signals)


def accepted_options() -> set[str]:
    """The constructor's named options (it also takes ``**kwargs``, which UVR does not pass)."""
    names = set()
    for p in inspect.signature(SBRoformer.__init__).parameters.values():
        if p.kind in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL) or p.name == "self":
            continue
        names.add(p.name)
    return names


def model_kwargs(config) -> dict:
    """``config.model`` as the constructor's arguments, with UVR's two fixed choices."""
    section = V.config_section(config, "model")
    kwargs = dict(section or {})
    for key in IGNORED_OPTIONS:
        kwargs.pop(key, None)
    bad = sorted(k for k in kwargs if k not in accepted_options())
    if bad:
        raise V.UnsupportedModelOptions(KIND, bad)
    # the same attention arithmetic in float32 (see the module note)
    kwargs["attn_backend"] = "torch"
    kwargs.pop("use_flash_attention", None)
    return kwargs


def build(config, device):
    return SBRoformer(**model_kwargs(config))


def channels(config) -> V.ChannelSpec:
    """``audio.num_channels`` first, else the class's own ``model.audio_channels`` (stereo by default)."""
    audio = V.config_section(config, "audio")
    model = V.config_section(config, "model")
    num = V.section_value(audio, "num_channels", None)
    if num is None:
        num = V.section_value(model, "audio_channels", 2)
    num = 1 if int(num) == 1 else 2
    return V.ChannelSpec(input_channels=num, output_channels=num)


def inference(config) -> V.InferenceSpec:
    """MSST's generic chunk loop at the rate the yaml states (``audio.sample_rate``, which is what
    MSST's inference loads the mixture at). 44100 or no rate means no resampling."""
    audio = V.config_section(config, "audio")
    try:
        rate = int(V.section_value(audio, "sample_rate", V.DEFAULT_SAMPLE_RATE) or V.DEFAULT_SAMPLE_RATE)
    except (TypeError, ValueError):
        rate = V.DEFAULT_SAMPLE_RATE
    return V.InferenceSpec(chunk_mode=V.CHUNK_FADES, sample_rate=rate if rate != V.DEFAULT_SAMPLE_RATE else None)


V.register(V.ModelVariant(
    name="sub_roformer",
    family=FAMILY,
    label=LABEL,
    model_type=None,
    kind=KIND,
    detect=detect,
    build=build,
    channels=channels,
    inference=inference,
    priority=10,
    claims_state_dict=claims_state_dict,
))
