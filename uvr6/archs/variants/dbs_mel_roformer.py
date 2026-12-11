"""DBS Mel-Band Roformer: a Mel-Band Roformer trunk over 128 bands whose edges follow the audio.

MSST model type ``dbs_mel_roformer``, class ``DBSMelRoformer``. A small router reads the mixture's
log magnitude (averaged over time and channels) and shifts the interior coarse region boundaries
by at most ``max_shift_bins``. The 128 fine band edges follow that route, bins are pooled into the
bands and scattered back with soft (sigmoid) memberships and a cosine basis, so the token count is
fixed and nothing here is a hard choice. The trunk is axial time and band Transformers with
rotary positions and a learned value residual.

The Transformer is the network's own (the reference notes that its value residual is mixed the way
the paper's models were trained, ``v.lerp(mix, value_residual)``, and not the way the upstream
BS-RoFormer code mixes it), so nothing of ``uvr6.archs.roformer`` is reused. ``rotary_embedding_torch`` is the package UVR's Roformers
already use.

The network is the vendored ``uvr6.archs.dynamic_band_splitting`` (MSST commit 10b47380, MIT,
Copyright (c) 2024 Roman Solovyev, adapted by MSST from Kai Li's
https://github.com/JusperLee/Dynamic-Band-Splitting). No published weights are known for this
class: the variant matches MSST with random weights.

The checkpoint tells the model apart: the persistent buffers ``router.static_boundaries`` and
``band_split.static_fine``. A stock Mel-Band Roformer has neither. The yaml has ``num_bands`` like
a stock Mel-Band Roformer yaml, and ``coarse_boundaries`` which only this network has.
"""
from __future__ import annotations

from uvr6.archs.dynamic_band_splitting.mel_roformer import DBSMelRoformer
from uvr6.archs.variants import _dbs
from uvr6.inference import variants as V

FAMILY = "Mel-Band Roformer"
LABEL = "DBS Mel-Band Roformer: Mel-Band Roformer with Dynamic Band Splitting, MSST dbs_mel_roformer"
KIND = "DBS Mel-Band Roformer"
MSST_KEY = "dbs_mel_roformer"
YAML_ONLY = frozenset({"coarse_boundaries", "max_shift_bins", "router_hidden_dim", "basis_order"})


def claims_state_dict(keys) -> bool:
    """The installer's probe: the router's and the band split's buffers beside the trunk's heads."""
    keys = frozenset(keys)
    return all(marker in keys for marker in _dbs.MEL_MARKERS) and _dbs.MEL_HEADS <= _dbs.heads_of(keys)


def detect(signals: V.Signals) -> bool:
    """The checkpoint decides when its tensor names are known. Without them the metadata's own
    kind (or MSST's key) claims the model, or a yaml with one of the options only this network
    has (``coarse_boundaries``, ``max_shift_bins``, ``router_hidden_dim``, ``basis_order``)."""
    if signals.state_keys:
        return claims_state_dict(signals.state_keys)
    if signals.model_type in (KIND, MSST_KEY):
        return True
    if signals.model_type:
        return False
    return bool(signals.model_keys & YAML_ONLY)


def build(config, device):
    kwargs = _dbs.model_kwargs(config)
    _dbs.check_options(KIND, kwargs, V.accepted_kwargs(DBSMelRoformer) or set())
    return DBSMelRoformer(**kwargs)


V.register(V.ModelVariant(
    name="dbs_mel_roformer",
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
