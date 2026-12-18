# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The DeFormer building blocks around the band-split encoder/decoder (`sparse.py`).

* `JointFusionLayer` - Fusion: merges each decoder stage with its encoder skip by
  joint attention over (decoder stream, encoder skip) along time.
* `AxialJointBlock`  - one De-Mix layer: joint attention over the K slot streams
  along time, then along frequency, then an MLP.
* `DeMixBottleneck`  - expands the deepest latent into K slot streams and runs
  the axial blocks; the K streams then share one decoder (K folded on batch).
* `PerSlotReadout`   - the last decoder up-sampling, one band-split up-sampler per slot.
"""
from __future__ import annotations

import math
import typing as tp

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .layers import ResidualAttention, ResidualMLP
from .sparse import BandSpec, BandSplitUp


class JointFusionLayer(nn.Module):
    """Fuse the decoder stream with its encoder skip by joint attention along time.

    The two streams [B, C, Fr, T] are concatenated along time (Fr folded into
    the batch), attended jointly, their channels stacked and projected back to C.
    At init the residual branches are zero and `proj` is scaled by 1/sqrt(2), so
    the output starts at the scale of a 2C -> C linear merge of the two streams.
    """

    def __init__(self, channels: int, n_time: int, mlp_ratio: float = 4.0, checkpointed: bool = False):
        super().__init__()
        self.checkpointed = checkpointed   # recompute activations in backward (memory only)
        self.attn = ResidualAttention(channels, n_streams=2, n_tokens=n_time, zero_init=True)
        self.mlp = ResidualMLP(channels, mlp_ratio, zero_init=True)
        self.proj = nn.Linear(2 * channels, channels)
        with torch.no_grad():
            self.proj.weight.mul_(1 / math.sqrt(2))
            self.proj.bias.mul_(1 / math.sqrt(2))

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """x, skip [B, C, Fr, T] -> [B, C, Fr, T]."""
        if self.training and self.checkpointed:
            return checkpoint(self._fuse, x, skip, use_reentrant=False)
        return self._fuse(x, skip)

    def _fuse(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        B, C, Fr, T = x.shape
        h = torch.stack([x, skip], dim=1).permute(0, 3, 1, 4, 2).reshape(B * Fr, 2 * T, C)
        h = self.mlp(self.attn(h))                                       # [B*Fr, 2T, C]
        h = h.view(B * Fr, 2, T, C).permute(0, 2, 1, 3).reshape(B * Fr, T, 2 * C)
        return self.proj(h).view(B, Fr, T, C).permute(0, 3, 1, 2)


class AxialJointBlock(nn.Module):
    """One De-Mix layer over K slot streams: time attention, frequency attention, MLP."""

    def __init__(self, dim: int, n_slots: int, n_freq: int, n_time: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.time_attn = ResidualAttention(dim, n_slots, n_time, zero_init=True)
        self.freq_attn = ResidualAttention(dim, n_slots, n_freq, zero_init=True)
        self.mlp = ResidualMLP(dim, mlp_ratio, zero_init=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, K, Fr, T, C] -> same shape."""
        B, K, Fr, T, C = x.shape
        h = self.time_attn(x.permute(0, 2, 1, 3, 4).reshape(B * Fr, K * T, C))
        x = h.view(B, Fr, K, T, C).permute(0, 2, 1, 3, 4)
        h = self.freq_attn(x.permute(0, 3, 1, 2, 4).reshape(B * T, K * Fr, C))
        x = h.view(B, T, K, Fr, C).permute(0, 2, 3, 1, 4)
        return self.mlp(x)


class DeMixBottleneck(nn.Module):
    """Expand the latent into K slot streams and separate them with axial joint attention.

    Each slot gets a learned additive embedding at the input and a per-slot
    channel affine (FiLM) at the output, so the shared decoder sees K distinct
    tensors from the first step.

    Args:
        channels: trunk width (dims[-1]).
        n_slots: K.
        width: per-slot width of the attention blocks.
        n_freq, n_time: latent (Fr, T); fixed because the RoPE ids are built once.
        n_layers: number of axial blocks.
        n_checkpointed: activation-checkpoint the first N blocks while training.
    """

    def __init__(self, channels: int, n_slots: int, width: int, n_freq: int, n_time: int,
                 n_layers: int, mlp_ratio: float = 4.0, embed_std: float = 0.02,
                 affine_std: float = 0.5, n_checkpointed: int = 0):
        super().__init__()
        self.n_slots, self.width, self.n_checkpointed = n_slots, width, n_checkpointed
        self.expand = nn.Linear(channels, n_slots * width)
        self.embed = nn.Parameter(torch.randn(n_slots, 1, 1, width) * embed_std)
        self.affine_scale = nn.Parameter(1.0 + affine_std * torch.randn(n_slots, 1, 1, channels))
        self.affine_shift = nn.Parameter(torch.zeros(n_slots, 1, 1, channels))
        self.blocks = nn.ModuleList([
            AxialJointBlock(width, n_slots, n_freq, n_time, mlp_ratio) for _ in range(n_layers)])
        self.contract = nn.Linear(width, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, C, Fr, T] -> per-slot latents [B, K, Fr, T, C]."""
        B, C, Fr, T = x.shape
        # Expand every latent position into K slot streams and mark each stream with its slot embedding.
        h = self.expand(x.permute(0, 2, 3, 1)).view(B, Fr, T, self.n_slots, self.width)
        h = h.permute(0, 3, 1, 2, 4) + self.embed                       # [B, K, Fr, T, width]
        # Separate the streams with axial joint attention; the first blocks recompute their
        # activations in the backward pass to save memory (training only).
        for i, block in enumerate(self.blocks):
            if self.training and i < self.n_checkpointed:
                h = checkpoint(block, h, use_reentrant=False)
            else:
                h = block(h)
        # Back to the trunk width, with a per-slot channel affine (FiLM) for the shared decoder.
        return self.contract(h) * self.affine_scale + self.affine_shift


class PerSlotReadout(nn.Module):
    """K independent band-split up-samplers for the last decoder stage (K folded on batch).

    Weights are scaled by 1/sqrt(K) at init so the readout starts at the scale
    of a single `dims[0] * K`-channel readout.
    """

    def __init__(self, channels_in: int, channels_out: int, bands: tp.Sequence[BandSpec], n_slots: int):
        super().__init__()
        self.slots = nn.ModuleList([BandSplitUp(channels_in, channels_out, bands)
                                    for _ in range(n_slots)])
        with torch.no_grad():
            for param in self.slots.parameters():
                param.mul_(1 / math.sqrt(n_slots))

    def forward(self, x: torch.Tensor, sizes: list, sizes_out: list) -> torch.Tensor:
        """x [B*K, Cin, Fr', T] -> [B*K, Cout, Fr, T]."""
        xs = x.view(-1, len(self.slots), *x.shape[1:])
        out = [up(xs[:, k], sizes, sizes_out) for k, up in enumerate(self.slots)]
        return torch.stack(out, dim=1).flatten(0, 1)

    def forward_summed(self, x: torch.Tensor, sizes: list, sizes_out: list) -> torch.Tensor:
        """Sum of all K readouts of one tensor: x [B, Cin, Fr', T] -> [B, Cout, Fr, T]."""
        return sum(up(x, sizes, sizes_out) for up in self.slots)
