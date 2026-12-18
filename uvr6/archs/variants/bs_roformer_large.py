"""BS-Roformer (Large): pcunwa's BS-Roformer with four axial Transformer blocks in the mask estimator.

The BS-Roformer-Large-Inst model (bs_large_v2_inst.ckpt) was trained with a modified MSST
``bs_roformer.py``. Its trunk (band split, the depth 12 axial Transformer stack, the final norm)
is the stock BS-Roformer that UVR already vendors, tensor for tensor. The one difference is the
mask estimator: before the per band MLP heads it runs four more axial blocks, each a time
Transformer and a frequency Transformer of depth 1 with their own rotary embeddings (heads 8,
dim_head 64, no dropout, flash attention on, no output norm, all hard coded in the script), then
an RMSNorm. The script does not read these numbers from the yaml, so the config of such a model
is a plain BS-Roformer config and the checkpoint alone tells it apart: it carries
``mask_estimators.N.layers.*`` and ``mask_estimators.N.norm.gamma``, which a stock BS-Roformer
never has. That is what ``detect`` and ``claims_state_dict`` look for. The depth of the extra
stack is the script's constant (4) and is kept here as a constant for the same reason.

The network reuses the vendored modules by import (``Transformer``, ``RMSNorm``, the
``MaskEstimator`` heads and ``BSRoformer`` itself) and only swaps the mask estimators, so every
parameter and buffer name matches the reference and the checkpoint loads strictly. The mask
estimator runs entirely on the transformer's device, so the vendored forward's device handling
(``cpu_for`` around the STFT, mask multiply and iSTFT) covers this variant unchanged.

Ported from: pcunwa, BS-Roformer-Large-Inst, https://huggingface.co/pcunwa/BS-Roformer-Large-Inst
(``bs_roformer.py``, itself the MSST BS-Roformer by lucidrains / ZFTurbo with the mask estimator
change). Licence: the repository has no LICENSE file and no licence tag (no licence stated).
"""
from __future__ import annotations

from einops import pack, rearrange, unpack
from uvr6.archs.rotary_mps import RotaryEmbedding  # the package's class, with a guard for Apple's MPS
from torch import nn
from torch.nn import ModuleList

from uvr6.archs.roformer.bs_roformer import BSRoformer, MaskEstimator, RMSNorm, Transformer
from uvr6.inference import variants as V

FAMILY = "BS-Roformer"
LABEL = "BS-Roformer (Large): axial Transformer blocks in the mask estimator"
KIND = "BS-Roformer (Large)"

# the reference script's constants for the mask estimator's Transformer stack (not in the yaml)
MASK_TRANSFORMER_DEPTH = 4
MASK_HEADS = 8
MASK_DIM_HEAD = 64

# tensor names a stock BS-Roformer never has
MARKER_NORM = "mask_estimators.0.norm.gamma"
MARKER_LAYERS = "mask_estimators.0.layers."
TRUNK_HEADS = frozenset({"band_split", "layers", "final_norm", "mask_estimators"})


class LargeMaskEstimator(MaskEstimator):
    """The vendored mask estimator (per band MLP + GLU heads) behind four axial Transformer
    blocks and an RMSNorm, as in the reference script."""

    def __init__(self, dim, dim_inputs, depth, mlp_expansion_factor=4, transformer_depth=MASK_TRANSFORMER_DEPTH):
        super().__init__(dim, dim_inputs, depth, mlp_expansion_factor=mlp_expansion_factor)

        transformer_kwargs = dict(
            dim=dim,
            heads=MASK_HEADS,
            dim_head=MASK_DIM_HEAD,
            attn_dropout=0.,
            ff_dropout=0.,
            flash_attn=True,
            norm_output=False,
        )

        time_rotary_embed = RotaryEmbedding(dim=MASK_DIM_HEAD)
        freq_rotary_embed = RotaryEmbedding(dim=MASK_DIM_HEAD)

        self.layers = ModuleList([])
        for _ in range(transformer_depth):
            self.layers.append(nn.ModuleList([
                Transformer(depth=1, rotary_embed=time_rotary_embed, **transformer_kwargs),
                Transformer(depth=1, rotary_embed=freq_rotary_embed, **transformer_kwargs),
            ]))

        self.norm = RMSNorm(dim)

    def forward(self, x):
        for time_transformer, freq_transformer in self.layers:
            x = rearrange(x, 'b t f d -> b f t d')
            x, ps = pack([x], '* t d')

            x = time_transformer(x)

            x, = unpack(x, ps, '* t d')
            x = rearrange(x, 'b f t d -> b t f d')
            x, ps = pack([x], '* f d')

            x = freq_transformer(x)

            x, = unpack(x, ps, '* f d')

        x = self.norm(x)

        # the unchanged per band heads: unbind, MLP + GLU per band, concatenate
        return super().forward(x)


class BSRoformerLarge(BSRoformer):
    """The vendored BS-Roformer with ``LargeMaskEstimator`` in place of each mask estimator."""

    def __init__(self, dim, *, mask_transformer_depth=MASK_TRANSFORMER_DEPTH, **kwargs):
        super().__init__(dim, **kwargs)
        depth = kwargs.get("mask_estimator_depth", 2)
        mlp_expansion_factor = kwargs.get("mlp_expansion_factor", 4)
        dim_inputs = tuple(self.band_split.dim_inputs)
        self.mask_estimators = nn.ModuleList([
            LargeMaskEstimator(dim=dim, dim_inputs=dim_inputs, depth=depth, mlp_expansion_factor=mlp_expansion_factor,
                               transformer_depth=mask_transformer_depth)
            for _ in range(len(self.mask_estimators))
        ])


def claims_state_dict(keys) -> bool:
    """A BS-Roformer trunk whose first mask estimator carries the extra Transformer stack."""
    keys = frozenset(keys)
    heads = {k.split(".")[0] for k in keys}
    if not TRUNK_HEADS <= heads or MARKER_NORM not in keys:
        return False
    return any(k.startswith(MARKER_LAYERS) for k in keys)


def detect(signals: V.Signals) -> bool:
    """The checkpoint's tensor names decide (the yaml is a plain BS-Roformer config). A Mel-Band
    config (``num_bands``) is not this network even when its mask estimator looks the same."""
    if not signals.state_keys or not claims_state_dict(signals.state_keys):
        return False
    if "num_bands" in signals.model_keys:
        return False
    return True


def build(config, device):
    # the same call the stock builder makes for a BS-Roformer, on the subclass
    return BSRoformerLarge(**V.network_kwargs(BSRoformerLarge, V.config_section(config, "model")))


V.register(V.ModelVariant(
    name="bs_roformer_large",
    family=FAMILY,
    label=LABEL,
    model_type=None,
    kind=KIND,
    detect=detect,
    build=build,
    priority=10,
    claims_state_dict=claims_state_dict,
))
