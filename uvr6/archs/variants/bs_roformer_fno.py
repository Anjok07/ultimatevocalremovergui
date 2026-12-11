"""BS-Roformer (FNO): pcunwa's BS-Roformer whose mask estimator heads are Fourier neural operators.

The BS-Roformer Instrumental FNO model (``bs_roformer_fno.ckpt``) was trained with MSST's
``bs_roformer.py`` and one change the author publishes as a recipe (the repository's README): the
per band MLP of ``MaskEstimator`` is replaced by neuraloperator's ``FNO1d`` followed by a GLU over
the channel axis::

    nn.Sequential(FNO1d(n_modes_height=64, hidden_channels=dim, in_channels=dim, out_channels=dim_in * 2,
                        lifting_channels=dim, projection_channels=dim, n_layers=3, separable=True),
                  nn.GLU(dim=-2))

applied to each band's features as ``(batch, channels, time)``. The trunk (band split, the axial
Transformer stack, the final norm) is the stock BS-Roformer that UVR already vendors, tensor for
tensor. The yaml is a plain BS-Roformer config, so the checkpoint alone tells the model apart:
each band carries ``mask_estimators.N.to_freqs.B.0.fno_blocks.convs.*``, ``lifting.*`` and
``projection.*`` tensors (32 per band) that a stock BS-Roformer never has. ``_fno.py`` is the
library's ``FNO1d`` on its default path, ported as plain torch so UVR needs no neuraloperator (and
none of its tensorly, wandb or torch-harmonics dependencies).

The author loads the checkpoint with ``strict=False`` because the file also carries a
``_metadata`` entry (torch's own state dict metadata, saved as a key) that is not a tensor; the
variant drops that entry and loads every tensor strictly.

Ported from: pcunwa, BS-Roformer-FNO, https://huggingface.co/pcunwa/BS-Roformer-FNO (the README
recipe over the MSST BS-Roformer by lucidrains / ZFTurbo, and neuraloperator 1.0.2, MIT).
Licence of the weights: the repository has no LICENSE file and no licence tag (no licence stated).
"""
from __future__ import annotations

import torch
from einops import rearrange
from torch import nn
from torch.nn import ModuleList

from uvr6.archs.roformer.bs_roformer import BSRoformer, MaskEstimator
from uvr6.archs.variants._fno import FNO1d
from uvr6.inference import variants as V

FAMILY = "BS-Roformer"
LABEL = "BS-Roformer (FNO): Fourier neural operator mask estimator heads"
KIND = "BS-Roformer (FNO)"

# the recipe's constants (not in the yaml)
FNO_MODES = 64
FNO_LAYERS = 3

MARKER = "mask_estimators.0.to_freqs.0.0.fno_blocks.convs.0.weight.tensor"
TRUNK_HEADS = frozenset({"band_split", "layers", "final_norm", "mask_estimators"})


class FnoMaskEstimator(MaskEstimator):
    """The author's MaskEstimator: an FNO1d and a GLU over the channels per band."""

    def __init__(self, dim, dim_inputs, depth, mlp_expansion_factor=4):
        nn.Module.__init__(self)
        self.dim_inputs = dim_inputs
        self.to_freqs = ModuleList([])
        for dim_in in dim_inputs:
            self.to_freqs.append(nn.Sequential(
                FNO1d(n_modes=FNO_MODES, hidden_channels=dim, in_channels=dim, out_channels=dim_in * 2, n_layers=FNO_LAYERS),
                nn.GLU(dim=-2),
            ))

    def forward(self, x):
        x = x.unbind(dim=-2)
        outs = []
        for band_features, mlp in zip(x, self.to_freqs):
            band_features = rearrange(band_features, 'b t c -> b c t')
            # the recipe runs the operator in float32 whatever autocast says; UVR never autocasts
            freq_out = mlp(band_features).float()
            freq_out = rearrange(freq_out, 'b c t -> b t c')
            outs.append(freq_out)
        return torch.cat(outs, dim=-1)


class BSRoformerFNO(BSRoformer):
    """The vendored BS-Roformer with ``FnoMaskEstimator`` in place of each mask estimator."""

    def __init__(self, dim, **kwargs):
        # the model was trained with MSST's class, which zeroes the DC bin by
        # default (zero_dc): that is the network's own behaviour unless the
        # yaml says otherwise (the stock class defaults to off for the UVR5 era models)
        kwargs.setdefault("zero_dc", True)
        super().__init__(dim, **kwargs)
        depth = kwargs.get("mask_estimator_depth", 2)
        mlp_expansion_factor = kwargs.get("mlp_expansion_factor", 4)
        dim_inputs = tuple(self.band_split.dim_inputs)
        self.mask_estimators = nn.ModuleList([
            FnoMaskEstimator(dim=dim, dim_inputs=dim_inputs, depth=depth, mlp_expansion_factor=mlp_expansion_factor)
            for _ in range(len(self.mask_estimators))
        ])


def claims_state_dict(keys) -> bool:
    """A BS-Roformer trunk whose first mask estimator's first band is a Fourier neural operator."""
    keys = frozenset(keys)
    heads = {k.split(".")[0] for k in keys}
    return TRUNK_HEADS <= heads and MARKER in keys


def detect(signals: V.Signals) -> bool:
    """The checkpoint's tensor names decide (the yaml is a plain BS-Roformer config). A Mel-Band
    config (``num_bands``) is not this network."""
    if not signals.state_keys or not claims_state_dict(signals.state_keys):
        return False
    if "num_bands" in signals.model_keys:
        return False
    return True


def build(config, device):
    return BSRoformerFNO(**V.network_kwargs(BSRoformerFNO, V.config_section(config, "model")))


def tensors_only(obj):
    """The checkpoint's tensors: the file also carries torch's ``_metadata`` as a plain key, which
    the author loads around with strict=False and which is dropped here."""
    sd = V.unwrap_state_dict(obj)
    if isinstance(sd, dict):
        return {k: v for k, v in sd.items() if isinstance(v, torch.Tensor)}
    return sd


V.register(V.ModelVariant(
    name="bs_roformer_fno",
    family=FAMILY,
    label=LABEL,
    model_type=None,
    kind=KIND,
    detect=detect,
    build=build,
    state_dict=tensors_only,
    priority=10,
    claims_state_dict=claims_state_dict,
))
