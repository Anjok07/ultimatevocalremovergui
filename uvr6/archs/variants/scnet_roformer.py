"""SCNet Roformer: MSST's model type ``scnet_roformer`` as a model variant.

The network is ``uvr6.archs.scnet_roformer`` (vendored from Music-Source-Separation-Training by
Roman Solovyev (ZFTurbo), MIT, where it arrived with pull request 271 by lucellent on 8 November
2026). It shares SCNet's outline (sparse down sampling per band, a dual path separation network,
sparse up sampling) but none of its modules: ConvNeXt blocks in the encoder, Transformers with
rotary embeddings in the separation network, one decoder per source, complex masks over the
mixture's spectrogram. So it is a network of its own and not a subclass of the stock SCNet.

No trained model of this type is published at the time of writing. The variant
exists so that one is recognized, installed and run the way MSST runs it when it appears.

How a model is told apart, from the checkpoint's tensor names:

* ``first_conv.weight`` (the input projection, which no SCNet has),
* ``decoders.<source>...`` (one decoder per source in a ModuleDict, where SCNet has ``decoder``),
* ``separation_net.dp_modules.0.freq_layer.layers.0.0.to_qkv.weight`` (a Transformer where SCNet
  has an LSTM),

beside the heads ``encoder`` and ``separation_net``. A stock SCNet and a masked SCNet have a
``decoder`` head and no ``first_conv``, MDX23C has ``first_conv`` with ``encoder_blocks``, the
Roformers have ``mask_estimators``: none of them has this set. Without tensor names the metadata's
own kind, MSST's model type name, or a yaml whose ``model:`` section has this network's options
claims the model.

How it is run, which is MSST's ``demix`` in its generic mode (``utils/model_utils.py`` at commit
10b47380): chunks of ``audio.chunk_size`` stepped by the chunk divided by the overlap, a reflected
border, linear fades of a tenth of the chunk built per chunk (no fade in for the first chunk, no
fade out for the last), overlap add divided by the window sum. That is UVR's own loop for yaml
models (``CHUNK_FADES``), so nothing is special here. Two things come from MSST's ``inference.py``
around it: ``inference.normalize`` (the mean and standard deviation of the mono mix, taken out
before the model and put back after) is honoured when the yaml asks for it, and a model whose
``audio.sample_rate`` is not 44100 listens at its own rate, as MSST loads every file at that rate.
The overlap and the batch size are UVR's settings, as for every yaml model (MSST reads them from
``inference.num_overlap`` and ``inference.batch_size``).
"""
from __future__ import annotations

import dataclasses

from uvr6.archs.scnet_roformer import SCNetRoformer
from uvr6.inference import variants as V

FAMILY = "SCNet"
LABEL = "SCNet Roformer, MSST scnet_roformer"
KIND = "SCNet Roformer"
MSST_MODEL_TYPE = "scnet_roformer"

MARKERS = ("first_conv.weight", "separation_net.dp_modules.0.freq_layer.layers.0.0.to_qkv.weight")
HEADS = frozenset({"first_conv", "encoder", "decoders", "separation_net"})
# heads of the networks this one must never be taken for
FOREIGN_HEADS = frozenset({"decoder", "encoder_blocks", "mask_estimators", "mask_layer", "sb_filter", "bandsplit"})
# options of the yaml's model section that only this network has together
CONFIG_KEYS = frozenset({"band_SR", "conv_expansion", "dim_head", "ff_mult"})


def claims_state_dict(keys) -> bool:
    """The installer's probe: the input projection, a Transformer separation network and one
    decoder per source, and no head of another network."""
    keys = frozenset(keys)
    heads = {k.split(".")[0] for k in keys}
    if not HEADS <= heads or heads & FOREIGN_HEADS:
        return False
    return all(marker in keys for marker in MARKERS)


def _yaml_model_type(config) -> str | None:
    """``training.model_type`` when the yaml carries it (MSST's example config does)."""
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
    """MSST's ``get_model_from_config``: ``SCNetRoformer(**dict(config.model))``. An option the
    network does not have fails with its name (MSST fails with a TypeError there)."""
    section = V.config_section(config, "model")
    kwargs = V.network_kwargs(SCNetRoformer, section)
    bad = V.unsupported_options(SCNetRoformer, kwargs.keys())
    if bad:
        raise V.UnsupportedModelOptions(KIND, bad)
    model = SCNetRoformer(**kwargs)
    outputs = V.stem_spec(config).count
    if outputs and outputs != len(model.sources):
        raise ValueError(f"The config names {outputs} stem(s) in its training section but the network predicts "
                         f"{len(model.sources)} (model.sources). MSST cannot run such a config either.")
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
    name="scnet_roformer",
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
