"""DBS-BSRNN: a band split RNN whose bands are chosen from the audio (Dynamic Band Splitting).

MSST model type ``dbs_bsrnn``, class ``DBSBSRNN``. The spectrum is cut into coarse regions
(``region_configs``). In each region a ``BoundaryTokenizer`` scores every STFT bin as a band
boundary, keeps a fixed number of them with a hard Top-K, and pools each band of variable width
into one token. One shared separator (BiLSTMs along time and along the bands) works on the tokens
of all regions, and a ``TokenMaskDecoder`` per region expands them back to complex masks.

The network is the vendored ``uvr6.archs.dynamic_band_splitting`` (MSST commit 10b47380, MIT,
Copyright (c) 2024 Roman Solovyev, adapted by MSST from Kai Li's
https://github.com/JusperLee/Dynamic-Band-Splitting). The one published model is DBS-BSRNN for
Divide and Remaster (https://huggingface.co/JusperLee/DBS-BSRNN-DnR): 44.1 kHz, mono, three stems.

The checkpoint tells the model apart: ``chunkers.0.boundary_temperature`` (the DBS front end)
beside ``separator.layers.0.0.rnn.weight_ih_l0`` (the RNN separator). The yaml of such a model has
``region_configs`` in its ``model`` section, which no other network of UVR has.

One option is set by UVR and not by the yaml: ``squeeze_mono_output``. It only decides whether a
mono model returns ``[batch, stems, samples]`` or ``[batch, stems, 1, samples]``. MSST's ``demix``
and UVR's chunker both add the result into ``(stems, channels, samples)``, which needs the channel
axis, so the network is always built with ``squeeze_mono_output=False``. The samples are the same.
"""
from __future__ import annotations

from uvr6.archs.dynamic_band_splitting.bsrnn import DBSBSRNN
from uvr6.archs.variants import _dbs
from uvr6.inference import variants as V

FAMILY = "DBS-BSRNN"
LABEL = "DBS-BSRNN: band split RNN with Dynamic Band Splitting, MSST dbs_bsrnn"
KIND = "DBS-BSRNN"
MSST_KEY = "dbs_bsrnn"


def claims_state_dict(keys) -> bool:
    """The installer's probe: the DBS front end and decoder with the RNN separator."""
    keys = frozenset(keys)
    return (_dbs.FRONT_END_MARKER in keys and _dbs.RNN_MARKER in keys
            and _dbs.REGION_HEADS <= _dbs.heads_of(keys))


def detect(signals: V.Signals) -> bool:
    """The checkpoint decides when its tensor names are known. Without them the metadata's own
    kind (or MSST's key) claims the model, or a yaml with ``region_configs`` and no Roformer
    option."""
    if signals.state_keys:
        return claims_state_dict(signals.state_keys)
    if signals.model_type in (KIND, MSST_KEY):
        return True
    if signals.model_type:
        return False
    keys = signals.model_keys
    return "region_configs" in keys and not (keys & _dbs.ROFORMER_ONLY)


def build(config, device):
    kwargs = _dbs.model_kwargs(config)
    _dbs.check_options(KIND, kwargs, V.accepted_kwargs(DBSBSRNN) or set())
    kwargs["squeeze_mono_output"] = False       # the channel axis the chunker adds into (see the module note)
    return DBSBSRNN(**kwargs)


V.register(V.ModelVariant(
    name="dbs_bsrnn",
    family=FAMILY,
    label=LABEL,
    model_type=None,
    kind=KIND,
    detect=detect,
    build=build,
    channels=_dbs.channels_for(False),
    stems=_dbs.stems,
    inference=_dbs.inference,
    priority=10,
    claims_state_dict=claims_state_dict,
))
