"""What the three Dynamic Band Splitting variants share (``dbs_bsrnn``, ``dbs_bs_roformer``,
``dbs_mel_roformer``): reading ``config.model``, the channel spec and the checkpoint markers.

The networks are the vendored ``uvr6.archs.dynamic_band_splitting`` package (MSST's
``models/dynamic_band_splitting`` at commit 10b47380, MIT, adapted by MSST from
https://github.com/JusperLee/Dynamic-Band-Splitting). MSST builds each of them with
``Class(**dict(config.model))`` and runs them through its generic ``demix`` (reflect padded
borders, fade windows), which is UVR's ``CHUNK_FADES``.

Tensor names that tell the three apart, and apart from every other network UVR knows:

* ``chunkers.0.boundary_temperature``: the DBS front end (one ``BoundaryTokenizer`` per coarse
  region) of DBS-BSRNN and DBS BS-Roformer.
* ``separator.layers.0.0.rnn.weight_ih_l0``: the BSRNN separator.
* ``separator.layers.0.0.to_qkv.weight``: the axial Roformer separator.
* ``router.static_boundaries`` and ``band_split.static_fine``: DBS Mel-Roformer's coarse boundary
  router and its routed band split (both persistent buffers).
"""
from __future__ import annotations

from uvr6.inference import variants as V

FRONT_END_MARKER = "chunkers.0.boundary_temperature"
RNN_MARKER = "separator.layers.0.0.rnn.weight_ih_l0"
ATTENTION_MARKER = "separator.layers.0.0.to_qkv.weight"
MEL_MARKERS = ("router.static_boundaries", "band_split.static_fine")

# heads of the state dicts (the first part of every tensor name)
REGION_HEADS = frozenset({"chunkers", "dechunkers", "separator"})
MEL_HEADS = frozenset({"layers", "router", "band_split", "mask_estimators"})

# MSST's own model type keys: a metadata entry or a yaml written for MSST may carry them
MSST_KEYS = ("dbs_bsrnn", "dbs_bs_roformer", "dbs_mel_roformer")

ROFORMER_ONLY = frozenset({"heads", "dim_head", "ff_mult"})
RNN_ONLY = frozenset({"rnn_hidden_size", "rnn_type", "bidirectional"})


def heads_of(keys) -> set[str]:
    return {str(k).split(".")[0] for k in keys}


def model_kwargs(config) -> dict:
    """``dict(config.model)``, as MSST's ``get_model_from_config`` passes it to the class."""
    section = V.config_section(config, "model")
    return dict(section) if section is not None and hasattr(section, "keys") else {}


def check_options(kind: str, kwargs: dict, accepted: set[str]) -> None:
    bad = sorted(k for k in kwargs if k not in accepted)
    if bad:
        raise V.UnsupportedModelOptions(kind, bad)


def channels_for(default_stereo: bool):
    """The channel spec from ``model.stereo`` (the network's own switch, with the class default
    when the yaml leaves it out): a mono model takes a stereo file one channel at a time."""

    def channels(config) -> V.ChannelSpec:
        stereo = V.section_value(V.config_section(config, "model"), "stereo", None)
        stereo = default_stereo if stereo is None else bool(stereo)
        count = 2 if stereo else 1
        return V.ChannelSpec(input_channels=count, output_channels=count, mono_policy=V.MONO_PER_CHANNEL)

    return channels


def stems(config) -> V.StemSpec:
    """The stems as the yaml names them: ``training.instruments``, or the target alone (renamed to
    UVR's stem names when the config is read, as for every yaml model)."""
    return V.stem_spec(config)


def inference(config) -> V.InferenceSpec:
    """MSST's generic ``demix`` mode at 10b47380 (every model type but htdemucs): fade windows over
    reflect padded borders, the chunk of ``audio.chunk_size``. No normalization unless the yaml
    declares a sample rate to resample to (``inference.resample``)."""
    return V.yaml_inference_spec(config)
