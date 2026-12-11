"""A one dimensional Fourier neural operator, as neuraloperator 1.0.2 builds ``FNO1d``.

Only the path the BS-Roformer FNO model takes is here: a real valued input ``(batch, channels,
length)``, a grid positional embedding (one channel of coordinates 0 .. 1 appended), a two layer
lifting MLP, ``n_layers`` Fourier blocks with a dense separable spectral weight, a linear (1 x 1
convolution, no bias) skip around the spectral convolution, a soft gating skip around the channel
MLP, GELU between the blocks and inside the MLPs, then a two layer projection MLP. No domain
padding, no resolution scaling, no normalisation, no stabiliser, no factorisation, no dropout:
those are neuraloperator's defaults for ``FNO1d`` and the author's call did not change them.

Every parameter and buffer keeps neuraloperator's name (``fno_blocks.convs.0.weight.tensor``,
``fno_blocks.fno_skips.0.conv.weight``, ``fno_blocks.channel_mlp.0.fcs.1.bias``,
``fno_blocks.channel_mlp_skips.0.weight``, ``lifting.fcs.0.weight``, ``projection.fcs.1.bias``), so
a checkpoint saved from the library loads strictly. The arithmetic follows the library line by
line (``torch.fft.rfftn`` / ``irfftn`` with the ``forward`` norm, the truncated modes multiplied by
the complex weight, the bias added after the inverse transform).

Ported from: neuraloperator 1.0.2 (https://github.com/neuraloperator/neuraloperator, MIT licence):
``neuralop/models/fno.py``, ``neuralop/layers/fno_block.py``, ``spectral_convolution.py``,
``channel_mlp.py``, ``skip_connections.py`` and ``embeddings.py``.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class GridEmbedding1D(nn.Module):
    """neuraloperator's ``GridEmbeddingND`` for one dimension: the coordinate of every sample on a
    regular grid from 0 (inclusive) to 1 (exclusive), appended as one more channel."""

    def __init__(self, in_channels: int, start: float = 0.0, stop: float = 1.0):
        super().__init__()
        self.in_channels = in_channels
        self.start = float(start)
        self.stop = float(stop)

    @property
    def out_channels(self) -> int:
        return self.in_channels + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[-1]
        grid = torch.linspace(self.start, self.stop, length + 1)[:-1].to(x.device).to(x.dtype)
        grid = grid.reshape(1, 1, length).repeat(x.shape[0], 1, 1)
        return torch.cat((x, grid), dim=1)


class ChannelMLP(nn.Module):
    """neuraloperator's ``ChannelMLP``: 1 x 1 convolutions over the channels with GELU between."""

    def __init__(self, in_channels: int, out_channels: int | None = None, hidden_channels: int | None = None,
                 n_layers: int = 2):
        super().__init__()
        self.n_layers = n_layers
        self.in_channels = in_channels
        self.out_channels = in_channels if out_channels is None else out_channels
        self.hidden_channels = in_channels if hidden_channels is None else hidden_channels
        self.fcs = nn.ModuleList()
        for i in range(n_layers):
            if i == 0 and i == n_layers - 1:
                self.fcs.append(nn.Conv1d(self.in_channels, self.out_channels, 1))
            elif i == 0:
                self.fcs.append(nn.Conv1d(self.in_channels, self.hidden_channels, 1))
            elif i == n_layers - 1:
                self.fcs.append(nn.Conv1d(self.hidden_channels, self.out_channels, 1))
            else:
                self.fcs.append(nn.Conv1d(self.hidden_channels, self.hidden_channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, fc in enumerate(self.fcs):
            x = fc(x)
            if i < self.n_layers - 1:
                x = F.gelu(x)
        return x


class SoftGating(nn.Module):
    """neuraloperator's ``SoftGating`` without a bias: the channels weighted by ``weight``."""

    def __init__(self, channels: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x


class LinearSkip(nn.Module):
    """neuraloperator's ``Flattened1dConv``: a 1 x 1 convolution without a bias (``conv.weight``)."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class DenseSpectralWeight(nn.Module):
    """tensorly-torch's ``DenseTensor`` as neuraloperator stores a spectral weight: one complex
    parameter named ``tensor``."""

    def __init__(self, shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.zeros(*shape, dtype=torch.cfloat))

    def forward(self):
        return self.tensor


class SpectralConv1d(nn.Module):
    """neuraloperator's ``SpectralConv`` for one dimension, real data, separable weight.

    ``n_modes`` is the number of modes the library is told to keep (64 for the FNO Roformer); the
    real transform keeps ``n_modes // 2 + 1`` of them, so the weight is ``(channels, 33)``. Separable:
    the kept modes of every channel are multiplied by that channel's weights (no channel mixing).
    """

    def __init__(self, channels: int, n_modes: int, bias: bool = True):
        super().__init__()
        self.in_channels = channels
        self.out_channels = channels
        self.kept_modes = n_modes // 2 + 1
        self.weight = DenseSpectralWeight((channels, self.kept_modes))
        self.bias = nn.Parameter(torch.zeros(channels, 1)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, length = x.shape
        fft_size = length // 2 + 1
        spec = torch.fft.rfftn(x, norm="forward", dim=[-1])
        out = torch.zeros([batch, self.out_channels, fft_size], device=x.device, dtype=torch.cfloat)
        modes = min(fft_size, self.kept_modes)
        weight = self.weight.tensor
        if modes < self.kept_modes:
            weight = weight[:, :modes]
        # the library's einsum "abc,bc->abc": every kept mode of every channel times its weight
        out[:, :, :modes] = spec[:, :, :modes] * weight
        y = torch.fft.irfftn(out, s=(length,), dim=[-1], norm="forward")
        if self.bias is not None:
            y = y + self.bias
        return y


class FNOBlocks(nn.Module):
    """neuraloperator's ``FNOBlocks`` with post activation: for block ``i`` the spectral
    convolution plus a linear skip, GELU (not after the last block), the channel MLP plus a soft
    gating skip, GELU (not after the last block)."""

    def __init__(self, channels: int, n_modes: int, n_layers: int, channel_mlp_expansion: float = 0.5):
        super().__init__()
        self.n_layers = n_layers
        self.convs = nn.ModuleList([SpectralConv1d(channels, n_modes) for _ in range(n_layers)])
        self.fno_skips = nn.ModuleList([LinearSkip(channels, channels) for _ in range(n_layers)])
        self.channel_mlp = nn.ModuleList([
            ChannelMLP(channels, channels, hidden_channels=round(channels * channel_mlp_expansion), n_layers=2)
            for _ in range(n_layers)])
        self.channel_mlp_skips = nn.ModuleList([SoftGating(channels) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor, index: int) -> torch.Tensor:
        x_skip_fno = self.fno_skips[index](x)
        x_skip_channel_mlp = self.channel_mlp_skips[index](x)
        x_fno = self.convs[index](x)
        x = x_fno + x_skip_fno
        if index < self.n_layers - 1:
            x = F.gelu(x)
        x = self.channel_mlp[index](x) + x_skip_channel_mlp
        if index < self.n_layers - 1:
            x = F.gelu(x)
        return x


class FNO1d(nn.Module):
    """neuraloperator's ``FNO1d(n_modes_height, hidden_channels, in_channels, out_channels,
    lifting_channels, projection_channels, n_layers, separable=True)`` on its default path.

    The library's ``FNO1d`` hands ``lifting_channels`` and ``projection_channels`` to ``FNO`` as
    extra keywords, which ``FNO`` does not read: its lifting and projection widths are
    ``lifting_channel_ratio`` and ``projection_channel_ratio`` (both 2) times ``hidden_channels``.
    The author's call passes them equal to ``dim``, so the real widths are ``2 * dim``, which is
    what the checkpoint holds (512 for dim 256). This class takes the ratios, as the library does.
    """

    def __init__(self, n_modes: int, hidden_channels: int, in_channels: int, out_channels: int, n_layers: int = 4,
                 lifting_channel_ratio: int = 2, projection_channel_ratio: int = 2, channel_mlp_expansion: float = 0.5):
        super().__init__()
        self.n_modes = n_modes
        self.hidden_channels = hidden_channels
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.n_layers = n_layers
        self.positional_embedding = GridEmbedding1D(in_channels)
        self.fno_blocks = FNOBlocks(hidden_channels, n_modes, n_layers, channel_mlp_expansion)
        self.lifting = ChannelMLP(in_channels + 1, hidden_channels, hidden_channels=lifting_channel_ratio * hidden_channels,
                                  n_layers=2)
        self.projection = ChannelMLP(hidden_channels, out_channels, hidden_channels=projection_channel_ratio * hidden_channels,
                                     n_layers=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.positional_embedding(x)
        x = self.lifting(x)
        for index in range(self.n_layers):
            x = self.fno_blocks(x, index)
        return self.projection(x)
