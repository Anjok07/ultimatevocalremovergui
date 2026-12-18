"""SpatialFormer (PhantomSplit), gilliaan's BS-Roformer with a spatial head, as a built in variant.

The network (uvr6.archs.phantomsplit.bs_roformer) is the code of the PhantomSplit network pack, which
is bit identical per chunk to gilliaan's own code on the CPU with the published v4 model
(gilliaan_bsspatialroformer_centerwide_v4). A built in variant always wins over a pack.

The variant claims a BS-Roformer that the stock network cannot take: a yaml whose model section has
gilliaan's options (spatial_head, spatial_head_gain, stem_exchange, exchange_passes and their
companions), or a checkpoint with his spatial head or stem exchange tensors beside a BS-Roformer
trunk. An ordinary BS-Roformer never matches.
"""
from __future__ import annotations

from uvr6.archs.phantomsplit.bs_roformer import BSRoformer
from uvr6.inference import variants as V

VARIANT = "bs_roformer_phantomsplit"
# the kind is written in the settings file of every installed model: it keeps its first name
KIND = "BS-Roformer PhantomSplit"
# the name people know the network by, in every list and tag
FAMILY = "SpatialFormer"
LABEL = "SpatialFormer: gilliaan's BS-Roformer with a spatial head and a stem exchange (PhantomSplit)"

# the options only this network has: a BS-Roformer config with one of them is a PhantomSplit config
PHANTOM_OPTIONS = frozenset({"spatial_head", "spatial_head_channels", "spatial_head_depth", "spatial_head_gain",
                             "stem_exchange", "exchange_channels", "exchange_passes"})

# every option of the constructor a yaml can hold
ACCEPTED_OPTIONS = frozenset({
    "dim", "depth", "stereo", "num_stems", "time_transformer_depth", "freq_transformer_depth",
    "linear_transformer_depth", "freqs_per_bands", "dim_head", "heads", "attn_dropout", "ff_dropout", "flash_attn",
    "dim_freqs_in", "stft_n_fft", "stft_hop_length", "stft_win_length", "stft_normalized", "mask_estimator_depth",
    "multi_stft_resolution_loss_weight", "multi_stft_resolutions_window_sizes", "multi_stft_hop_size",
    "multi_stft_normalized", "mlp_expansion_factor", "use_torch_checkpoint", "skip_connection",
} | PHANTOM_OPTIONS)

# the options the source required as tuples (a yaml list becomes a tuple here)
TUPLE_OPTIONS = ("freqs_per_bands", "multi_stft_resolutions_window_sizes")

# a BS-Roformer trunk (band split, final norm, first mask estimator) ...
TRUNK_MARKERS = ("band_split.to_features.0.0.gamma", "final_norm.gamma", "mask_estimators.0.to_freqs.0.0.0.weight")
# ... with gilliaan's spatial head or stem exchange beside it
HEAD_MARKERS = ("spatial_head.band_proj.weight", "spatial_head.out.weight")
EXCHANGE_MARKERS = ("exchange.0.band_proj.weight", "exchange.0.route_head.weight")


def claims_state_dict(keys) -> bool:
    """Install Model's probe: a BS-Roformer trunk with a spatial head or a stem exchange."""
    keys = frozenset(keys)
    if not all(marker in keys for marker in TRUNK_MARKERS):
        return False
    return all(marker in keys for marker in HEAD_MARKERS) or all(marker in keys for marker in EXCHANGE_MARKERS)


def _config_says_so(config) -> bool:
    section = V.config_section(config, "model")
    if section is None or not hasattr(section, "keys"):
        return False
    keys = set(section.keys())
    return "freqs_per_bands" in keys and "num_bands" not in keys and bool(keys & PHANTOM_OPTIONS)


def detect(signals: V.Signals) -> bool:
    """The metadata's own kind, the checkpoint's tensor names, or a BS-Roformer config with the
    options only this network has."""
    if signals.model_type == KIND:
        return True
    if signals.state_keys and claims_state_dict(signals.state_keys):
        return True
    return _config_says_so(signals.config)


def model_kwargs(config) -> dict:
    """``config.model`` as the constructor's arguments. An option the network does not have is
    refused by name instead of failing inside the constructor."""
    section = V.config_section(config, "model")
    kwargs = dict(section or {})
    bad = sorted(k for k in kwargs if k not in ACCEPTED_OPTIONS)
    if bad:
        raise V.UnsupportedModelOptions(KIND, bad)
    for key in TUPLE_OPTIONS:
        if kwargs.get(key) is not None:
            kwargs[key] = tuple(kwargs[key])
    return kwargs


def build(config, device):
    return BSRoformer(**model_kwargs(config))


V.register(V.ModelVariant(
    name=VARIANT,
    family=FAMILY,
    label=LABEL,
    model_type=None,
    kind=KIND,
    detect=detect,
    build=build,
    priority=10,
    claims_state_dict=claims_state_dict,
))
