# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Band-split sparse down- and up-sampling: the convolutional encoder/decoder levels of DeFormer.

These layers implement the sparse down/up-sampling layers of SCNet (Tong et al., "SCNet: Sparse
Compression Network for Music Source Separation", ICASSP 2024).

A spectrogram [B, C, F, T] is cut along frequency into three bands (low, mid, high) with
their own share of bins. Each band is down-sampled along frequency by its own strided
convolution, so low frequencies keep more resolution than high ones, then refined by a
stack of gated 1-D convolutions over time. The up-sampling path inverts the split with one
transposed convolution per band and trims each band back to its original bin count.

The SCNet comparisons in the paper were made with ZFTurbo's code and open-source checkpoints:
https://github.com/ZFTurbo/Music-Source-Separation-Training
"""
from __future__ import annotations

import math
import typing as tp

import torch
import torch.nn.functional as F
from torch import nn


class BandSpec(tp.NamedTuple):
    """One frequency band: its share of the bins, frequency stride and kernel."""

    ratio: float
    stride: int
    kernel: int


def band_sizes(n_freq: int, ratios: tp.Sequence[float]) -> tp.List[int]:
    """Bins per band for `n_freq` bins; band edges are rounded up (low, low+mid)."""
    low_end = math.ceil(n_freq * ratios[0])
    mid_end = math.ceil(n_freq * (ratios[0] + ratios[1]))
    return [low_end, mid_end - low_end, n_freq - mid_end]


def band_padding(n_bins: int, stride: int, kernel: int) -> tp.Tuple[int, int]:
    """(before, after) frequency padding of one band before its strided convolution."""
    total = kernel - 1 if stride == 1 else -n_bins % stride
    return total // 2, total - total // 2


def downsampled_size(n_bins: int, stride: int, kernel: int) -> int:
    """Bins left in a band after its padded strided convolution."""
    before, after = band_padding(n_bins, stride, kernel)
    return (n_bins + before + after - kernel) // stride + 1


class GatedConvLayer(nn.Module):
    """Residual branch over time: norm, GLU expansion, depthwise conv, norm, SiLU, projection."""

    def __init__(self, channels: int, hidden: int, kernel: int):
        super().__init__()
        assert kernel % 2 == 1, "the time kernel must be odd to keep the length"
        self.norm_in = nn.GroupNorm(1, channels)
        self.expand = nn.Conv1d(channels, 2 * hidden, kernel, padding=kernel // 2)
        self.depthwise = nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2, groups=hidden)
        self.norm_hidden = nn.GroupNorm(1, hidden)
        self.project = nn.Conv1d(hidden, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [N, C, T] -> residual update [N, C, T]."""
        h = F.glu(self.expand(self.norm_in(x)), dim=1)
        h = self.norm_hidden(self.depthwise(h))
        return self.project(h * torch.sigmoid(h))


class GatedConvStack(nn.Module):
    """`depth` residual gated-conv layers with hidden width `channels / compress`."""

    def __init__(self, channels: int, depth: int, compress: float, kernel: int):
        super().__init__()
        hidden = int(channels / compress)
        self.layers = nn.ModuleList([GatedConvLayer(channels, hidden, kernel) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [N, C, T] -> [N, C, T]."""
        for layer in self.layers:
            x = x + layer(x)
        return x


class BandSplitDown(nn.Module):
    """One encoder level: per-band strided conv over frequency, per-band gated convs over time, merge conv.

    Args:
        channels_in, channels_out: widths before and after the level.
        bands: (ratio, stride, kernel) for the low, mid and high band.
        depths, compress: gated-conv stack depth and channel compression per band.
        kernel: time kernel of the gated convs.
        merge_kernel: size of the square conv applied to the re-assembled bands.
    """

    def __init__(self, channels_in: int, channels_out: int, bands: tp.Sequence[BandSpec],
                 depths: tp.Sequence[int], compress: tp.Sequence[float], kernel: int = 3,
                 merge_kernel: int = 3):
        super().__init__()
        self.bands = list(bands)
        self.band_convs = nn.ModuleList([
            nn.Conv2d(channels_in, channels_out, (b.kernel, 1), (b.stride, 1)) for b in self.bands])
        self.band_mixers = nn.ModuleList([
            GatedConvStack(channels_out, depth, c, kernel) for depth, c in zip(depths, compress)])
        self.merge = nn.Conv2d(channels_out, channels_out, merge_kernel, padding=(merge_kernel - 1) // 2)

    def _mix_over_time(self, mixer: GatedConvStack, band: torch.Tensor) -> torch.Tensor:
        """Run a gated-conv stack on every frequency row of band [B, C, f, T] independently."""
        B, C, f, T = band.shape
        rows = mixer(band.transpose(1, 2).reshape(B * f, C, T))
        return F.gelu(rows.view(B, f, C, T).transpose(1, 2))

    def forward(self, x: torch.Tensor):
        """x [B, Cin, F, T] -> (out [B, Cout, F', T], skip [B, Cout, F', T], sizes after, sizes before)."""
        sizes_in = band_sizes(x.shape[2], [b.ratio for b in self.bands])
        outs = []
        for spec, conv, mixer, band in zip(self.bands, self.band_convs, self.band_mixers,
                                           torch.split(x, sizes_in, dim=2)):
            band = F.pad(band, (0, 0, *band_padding(band.shape[2], spec.stride, spec.kernel)))
            outs.append(self._mix_over_time(mixer, conv(band)))
        skip = torch.cat(outs, dim=2)
        return self.merge(skip), skip, [o.shape[2] for o in outs], sizes_in


class BandSplitUp(nn.Module):
    """One decoder up-sampling: per-band transposed conv over frequency, trimmed to the original band size."""

    def __init__(self, channels_in: int, channels_out: int, bands: tp.Sequence[BandSpec]):
        super().__init__()
        self.band_convs = nn.ModuleList([
            nn.ConvTranspose2d(channels_in, channels_out, (b.kernel, 1), (b.stride, 1)) for b in bands])

    def forward(self, x: torch.Tensor, sizes: tp.Sequence[int], sizes_out: tp.Sequence[int]) -> torch.Tensor:
        """x [B, Cin, sum(sizes), T] -> [B, Cout, sum(sizes_out), T]."""
        outs = []
        for conv, band, target in zip(self.band_convs, torch.split(x, list(sizes), dim=2), sizes_out):
            up = conv(band)
            start = abs(target - up.shape[2]) // 2                     # centred trim
            outs.append(up[:, :, start:start + target])
        return torch.cat(outs, dim=2)
