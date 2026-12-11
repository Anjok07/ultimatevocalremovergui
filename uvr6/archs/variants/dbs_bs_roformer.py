"""DBS BS-Roformer: the Dynamic Band Splitting front end and decoder around an axial Roformer.

MSST model type ``dbs_bs_roformer``, class ``DBSBSRoformer``. It keeps the tokenizer, the hard
Top-K band choice and the mask decoder of DBS-BSRNN and replaces the shared separator with
alternating time and band attention blocks (RMSNorm, gated attention with rotary positions, a
feed forward). The blocks are the network's own (``RotaryAxisBlock``), not the Transformer of
MSST's stock ``bs_roformer.py``, so nothing of ``uvr6.archs.roformer`` is reused.

The network is the vendored ``uvr6.archs.dynamic_band_splitting`` (MSST commit 10b47380, MIT,
Copyright (c) 2024 Roman Solovyev, adapted by MSST from Kai Li's
https://github.com/JusperLee/Dynamic-Band-Splitting). No weights are published for this class:
the variant matches MSST with random weights.

The checkpoint tells the model apart: ``chunkers.0.boundary_temperature`` beside
``separator.layers.0.0.to_qkv.weight``. A stock BS-Roformer has neither (its heads are
``band_split``, ``layers``, ``mask_estimators``), so it keeps the legacy path.

``squeeze_mono_output`` is set by UVR as for DBS-BSRNN (the class default is already False).
"""
from __future__ import annotations

from uvr6.archs.dynamic_band_splitting.bs_roformer import DBSBSRoformer
from uvr6.archs.dynamic_band_splitting.bsrnn import DBSBSRNN
from uvr6.archs.variants import _dbs
from uvr6.inference import variants as V

FAMILY = "BS-Roformer"
LABEL = "DBS BS-Roformer: axial Roformer with Dynamic Band Splitting, MSST dbs_bs_roformer"
KIND = "DBS BS-Roformer"
MSST_KEY = "dbs_bs_roformer"


def accepted_options() -> set[str]:
    """The class takes ``**kwargs`` for its DBS-BSRNN base: the options are the base's without the
    RNN ones (which the class refuses) plus its own three."""
    base = V.accepted_kwargs(DBSBSRNN) or set()
    return (set(base) - _dbs.RNN_ONLY) | set(_dbs.ROFORMER_ONLY)


def claims_state_dict(keys) -> bool:
    """The installer's probe: the DBS front end and decoder with the attention separator."""
    keys = frozenset(keys)
    return (_dbs.FRONT_END_MARKER in keys and _dbs.ATTENTION_MARKER in keys
            and _dbs.REGION_HEADS <= _dbs.heads_of(keys))


def detect(signals: V.Signals) -> bool:
    """The checkpoint decides when its tensor names are known. Without them the metadata's own
    kind (or MSST's key) claims the model, or a yaml with ``region_configs`` and a Roformer
    option (``heads``, ``dim_head`` or ``ff_mult``)."""
    if signals.state_keys:
        return claims_state_dict(signals.state_keys)
    if signals.model_type in (KIND, MSST_KEY):
        return True
    if signals.model_type:
        return False
    keys = signals.model_keys
    return "region_configs" in keys and bool(keys & _dbs.ROFORMER_ONLY)


def build(config, device):
    kwargs = _dbs.model_kwargs(config)
    _dbs.check_options(KIND, kwargs, accepted_options())
    kwargs["squeeze_mono_output"] = False
    return DBSBSRoformer(**kwargs)


V.register(V.ModelVariant(
    name="dbs_bs_roformer",
    family=FAMILY,
    label=LABEL,
    model_type=None,
    kind=KIND,
    detect=detect,
    build=build,
    channels=_dbs.channels_for(True),
    stems=_dbs.stems,
    inference=_dbs.inference,
    priority=10,
    claims_state_dict=claims_state_dict,
))
