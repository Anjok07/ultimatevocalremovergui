"""DeFormer: Meta AI's twelve stem latent separator (facebook/DeFormer).

One pass gives drums, bass, vocals, piano, acoustic guitar, electric guitar, wind, pitched
percussion, keys, sitar, sound effects and strings. The mixture's STFT is encoded by band split
convolutions into one latent, De-Mix (axial joint attention over twelve slot streams) splits it into
one latent per stem, and one shared decoder with joint fusion attention turns every slot back into a
spectrogram. 44.1 kHz stereo.

The network is the vendored ``uvr6.archs.deformer`` (CC-BY-NC 4.0, see that package). Weights:
https://huggingface.co/facebook/DeFormer (deformer_s, deformer_m, deformer_paper, deformer_paper_adv).

Detection. The release checkpoints are ``{"format_version", "config", "model"}``: UVR's unwrap finds
the tensors under ``model``. They are told apart by the De-Mix bottleneck (``bottleneck.expand``,
``bottleneck.affine_scale``) beside the fusion layers' projection, which no other network of UVR has.
Without tensor names the metadata's kind claims the model, or a yaml whose ``model`` section has
DeFormer's own options.

Build. ``config.model`` holds the fields of ``DeFormerConfig`` (the checkpoint's own ``config``,
written out in the yaml). ``sources`` comes from ``training.instruments``: only its length is part of
the network, so the yaml can name the stems the way UVR shows them.

Inference. The window is part of the architecture (``segment_samples``, 4 s: the attention's rotary
ids are built for that latent grid), so the chunk is always that, whatever the Segment Size says.
Chunks follow the reference ``Separator``: stepped by the overlap, the last one flush with the end of
the song, each weighted by a Hann window floored at 1e-2 and divided by the summed weights
(``CHUNK_HANN``). Overlap 2 is the reference's default (half a window).
"""
from __future__ import annotations

import dataclasses

from uvr6.inference import variants as V

FAMILY = "DeFormer"
LABEL = "DeFormer: twelve stem latent separator (Meta AI)"
KIND = "DeFormer"

BOTTLENECK_MARKERS = ("bottleneck.expand.weight", "bottleneck.affine_scale", "bottleneck.contract.weight")
FUSION_MARKER = "fusions.0.proj.weight"
# options only DeFormerConfig has: a yaml carrying two of them is a DeFormer config
YAML_MARKERS = frozenset({"slot_width", "n_demix_layers", "band_ratios", "band_compress", "segment_samples"})
# training only fields (activation checkpointing): no weights, no change to the outputs
TRAINING_ONLY = frozenset({"n_checkpointed", "checkpoint_fusion"})


def claims_state_dict(keys) -> bool:
    keys = frozenset(keys)
    return all(marker in keys for marker in BOTTLENECK_MARKERS) and FUSION_MARKER in keys


def detect(signals: V.Signals) -> bool:
    if signals.state_keys:
        return claims_state_dict(signals.state_keys)
    if signals.model_type == KIND:
        return True
    if signals.model_type:
        return False
    return len(signals.model_keys & YAML_MARKERS) >= 2


def _fields() -> set[str]:
    from uvr6.archs.deformer import DeFormerConfig

    return {f.name for f in dataclasses.fields(DeFormerConfig)}


def model_config(config):
    """``DeFormerConfig`` from the yaml: ``config.model`` with the stem count of ``training.instruments``."""
    from uvr6.archs.deformer import DeFormerConfig

    kwargs = dict(V.config_section(config, "model") or {})
    for key in TRAINING_ONLY:
        kwargs.pop(key, None)
    kwargs.pop("sources", None)
    bad = sorted(k for k in kwargs if k not in _fields())
    if bad:
        raise V.UnsupportedModelOptions(FAMILY, bad)
    instruments = list(V.section_value(V.config_section(config, "training"), "instruments", ()) or ())
    if instruments:
        kwargs["sources"] = [str(s) for s in instruments]
    return DeFormerConfig(**kwargs)


def build(config, device):
    from uvr6.archs.deformer import DeFormer

    return DeFormer(model_config(config))


def channels(config) -> V.ChannelSpec:
    n = int(V.section_value(V.config_section(config, "model"), "audio_channels", 2))
    n = 1 if n == 1 else 2
    return V.ChannelSpec(input_channels=n, output_channels=n)


def inference(config) -> V.InferenceSpec:
    model = V.config_section(config, "model")
    segment = int(V.section_value(model, "segment_samples", 176400))
    try:
        rate = int(V.section_value(model, "sample_rate", V.DEFAULT_SAMPLE_RATE) or V.DEFAULT_SAMPLE_RATE)
    except (TypeError, ValueError):
        rate = V.DEFAULT_SAMPLE_RATE
    return V.InferenceSpec(chunk_mode=V.CHUNK_HANN, chunk_size=segment,
                           sample_rate=rate if rate != V.DEFAULT_SAMPLE_RATE else None)


V.register(V.ModelVariant(
    name="deformer",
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
