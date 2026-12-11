"""The two stage denoising U-Net of Moliner and Valimaki (ICASSP 2022), the author's PyTorch
port (``models/denoiser.py`` of ``eloimoliner/bwe_historical_recordings``, MIT), line for line.

The network takes a complex spectrogram as two channels (real, imaginary) over (time, frequency)
and returns the denoised spectrogram of its second stage and the first stage's estimate. Blocks:
densely connected 3x3 convolutions with ELU (``DenseBlock``), an intermediate block with a 1x1
residual projection (``IBlock``), strided 4x4 encoder convolutions with reflect padding
(``EBlock``), transposed 4x4 decoder convolutions summed with a nearest upsampling and
concatenated with the skip connection (``DBlock``), a supervised attention module between the two
stages (``SAM``), and ten cosine frequency positional channels (``AddFreqEncoding``, a learned
parameter in the checkpoint). The hyperparameters are read from a state dict by
``describe_state_dict``: the depth, the dense block length, the number of stages, the frequency
bins (and from those the STFT size).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

CHANNELS = (64, 64, 64, 128, 128, 256, 512)         # the author's Ns
STRIDES = ((2, 2), (2, 2), (2, 2), (2, 2), (2, 2), (2, 2))   # the author's Ss
FREQ_CHANNELS = 10                                   # cosine positional channels added to the two of the spectrogram


def _conv_same(n_in: int, n_out: int, ksize) -> nn.Conv2d:
    return nn.Conv2d(n_in, n_out, kernel_size=ksize, stride=1, padding="same", padding_mode="reflect")


class DenseBlock(nn.Module):
    """``num_layers`` densely connected convolutions, each fed every earlier output."""

    def __init__(self, num_layers: int, n0: int, n: int, ksize):
        super().__init__()
        self.H = nn.ModuleList()
        self.num_layers = num_layers
        for i in range(num_layers):
            n_in = n0 if i == 0 else n0 + i * n
            self.H.append(nn.Sequential(_conv_same(n_in, n, ksize), nn.ELU()))

    def forward(self, x):
        x_ = self.H[0](x)
        if self.num_layers > 1:
            for h in self.H[1:]:
                x = torch.cat((x_, x), 1)
                x_ = h(x)
        return x_


class FinalBlock(nn.Module):
    """A 3x3 convolution from the features to the two channels of the output spectrogram."""

    def __init__(self, n0: int):
        super().__init__()
        self.conv2 = _conv_same(n0, 2, (3, 3))

    def forward(self, inputs):
        return self.conv2(inputs)


class SAM(nn.Module):
    """Supervised attention module: the first stage's estimate (input plus a predicted residual)
    gates the features passed to the second stage."""

    def __init__(self, n_feat: int):
        super().__init__()
        self.conv1 = _conv_same(n_feat, n_feat, (3, 3))
        self.conv2 = _conv_same(n_feat, 2, (3, 3))
        self.conv3 = _conv_same(2, n_feat, (3, 3))

    def forward(self, inputs, input_spectrogram):
        x1 = self.conv1(inputs)
        x = self.conv2(inputs)
        pred = torch.add(x, input_spectrogram)
        m = torch.sigmoid(self.conv3(pred))
        x1 = torch.multiply(x1, m)
        x1 = torch.add(x1, inputs)
        return x1, pred


class AddFreqEncoding(nn.Module):
    """Ten cosine channels over the frequency axis, concatenated to the spectrogram. The author
    saved them as a parameter, so the checkpoint's values are the ones used."""

    def __init__(self, f_dim: int):
        super().__init__()
        self.f_dim = f_dim
        n = torch.arange(start=0, end=f_dim) / (f_dim - 1)
        pi = torch.acos(torch.zeros(1)).item() * 2      # the author's float32 pi, only an initial value
        channels = [torch.unsqueeze(torch.cos(pi * n), -1)]
        for k in range(1, FREQ_CHANNELS):
            channels.append(torch.unsqueeze(torch.cos(2 ** k * pi * n), -1))
        self.fembeddings = nn.Parameter(torch.cat(channels, -1))

    def forward(self, input_tensor):
        batch = input_tensor.shape[0]
        time_dim = input_tensor.shape[2]
        emb = torch.broadcast_to(self.fembeddings, [batch, time_dim, self.f_dim, FREQ_CHANNELS])
        emb = emb.permute(0, 3, 1, 2)
        return torch.cat((input_tensor, emb), 1)


class IBlock(nn.Module):
    """A dense block with a 1x1 residual projection."""

    def __init__(self, n0: int, n: int, num_tfc: int):
        super().__init__()
        self.tfc = DenseBlock(num_tfc, n0, n, (3, 3))
        self.conv2d_res = _conv_same(n0, n, (1, 1))

    def forward(self, inputs):
        return torch.add(self.tfc(inputs), self.conv2d_res(inputs))


class EBlock(nn.Module):
    def __init__(self, layer_idx: int, n0: int, n01: int, n: int, s, num_tfc: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.i_block = IBlock(n0, n01, num_tfc)
        self.conv2d_2 = nn.Sequential(
            nn.Conv2d(n01, n, kernel_size=(s[0] + 2, s[1] + 2), padding=(2, 2), stride=s, padding_mode="reflect"),
            nn.ELU())

    def forward(self, inputs):
        x = self.i_block(inputs)
        return self.conv2d_2(x), x


class CropAddBlock(nn.Module):
    def forward(self, down_layer, x):
        h = (down_layer.shape[2] - x.shape[2]) // 2
        w = (down_layer.shape[3] - x.shape[3]) // 2
        cropped = down_layer[:, :, h:(x.shape[2] + h), w:(x.shape[3] + w)]
        return torch.add(cropped, x)


class CropConcatBlock(nn.Module):
    def forward(self, down_layer, x):
        h = (down_layer.shape[2] - x.shape[2]) // 2
        w = (down_layer.shape[3] - x.shape[3]) // 2
        cropped = down_layer[:, :, h:(x.shape[2] + h), w:(x.shape[3] + w)]
        return torch.cat((cropped, x), 1)


class DBlock(nn.Module):
    def __init__(self, layer_idx: int, n0: int, n: int, s, num_tfc: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.tconv_1 = nn.Sequential(
            nn.ConvTranspose2d(n0, n, kernel_size=(s[0] + 2, s[1] + 2), stride=s, padding_mode="zeros"), nn.ELU())
        self.upsampling = nn.Upsample(scale_factor=s, mode="nearest")
        self.projection = _conv_same(n0, n, (1, 1))
        self.cropadd = CropAddBlock()
        self.cropconcat = CropConcatBlock()
        self.i_block = IBlock(2 * n, n, num_tfc)

    def forward(self, inputs, bridge):
        x = self.tconv_1(inputs)
        x2 = self.upsampling(inputs)
        if x2.shape[-1] != x.shape[-1]:
            # the author's test (an upsampled width different from the transposed convolution's,
            # which is always the case here) decides whether the channels are projected
            x2 = self.projection(x2)
        x = self.cropadd(x, x2)
        x = self.cropconcat(x, bridge)
        return self.i_block(x)


class Encoder(nn.Module):
    def __init__(self, n0: int, ns, ss, depth: int, num_tfc: int):
        super().__init__()
        self.depth = depth
        self.eblocks = nn.ModuleList()
        for i in range(depth):
            n_in = n0 if i == 0 else ns[i]
            self.eblocks.append(EBlock(i, n_in, ns[i], ns[i + 1], ss[i], num_tfc))
        self.i_block = IBlock(ns[depth], ns[depth], num_tfc)

    def forward(self, inputs):
        x = inputs
        skips = []
        for block in self.eblocks:
            x, skip = block(x)
            skips.append(skip)
        return self.i_block(x), skips


class Decoder(nn.Module):
    def __init__(self, ns, ss, depth: int, num_tfc: int):
        super().__init__()
        self.depth = depth
        self.dblocks = nn.ModuleList()
        for i in range(depth):
            self.dblocks.append(DBlock(i, ns[i + 1], ns[i], ss[i], num_tfc))

    def forward(self, inputs, skips):
        x = inputs
        for i in range(self.depth, 0, -1):
            x = self.dblocks[i - 1](x, skips[i - 1])
        return x


@dataclass(frozen=True)
class DenoiserShape:
    """What a checkpoint says about its network."""
    depth: int
    num_tfc: int
    num_stages: int
    f_dim: int
    use_fencoding: bool

    @property
    def n_fft(self) -> int:
        return 2 * (self.f_dim - 1)

    @property
    def hop_length(self) -> int:
        return self.n_fft // 4            # the author's 1024 / 256 and 2048 / 512


class MultiStageDenoiser(nn.Module):
    """``MultiStage_denoise``: (batch, 2, time, freq) in, the second stage's spectrogram and the
    first stage's out (or one spectrogram for a single stage network)."""

    def __init__(self, shape: DenoiserShape):
        super().__init__()
        self.shape = shape
        self.depth = shape.depth
        n_in = 2
        self.use_fencoding = shape.use_fencoding
        if shape.use_fencoding:
            self.freq_encoding = AddFreqEncoding(shape.f_dim)
            n_in = 2 + FREQ_CHANNELS
        self.num_stages = shape.num_stages
        ns, ss = list(CHANNELS), list(STRIDES)
        self.conv2d_1 = nn.Sequential(_conv_same(n_in, ns[0], (7, 7)), nn.ELU())
        self.encoder_s1 = Encoder(ns[0], ns, ss, shape.depth, shape.num_tfc)
        self.decoder_s1 = Decoder(ns, ss, shape.depth, shape.num_tfc)
        self.finalblock = FinalBlock(ns[0])
        if shape.num_stages > 1:
            self.sam_1 = SAM(ns[0])
            self.conv2d_2 = nn.Sequential(_conv_same(n_in, ns[0], (7, 7)), nn.ELU())
            self.encoder_s2 = Encoder(2 * ns[0], ns, ss, shape.depth, shape.num_tfc)
            self.decoder_s2 = Decoder(ns, ss, shape.depth, shape.num_tfc)

    def forward(self, inputs):
        x_w_freq = self.freq_encoding(inputs) if self.use_fencoding else inputs
        x = self.conv2d_1(x_w_freq)
        x, skips_s1 = self.encoder_s1(x)
        feats_s1 = self.decoder_s1(x, skips_s1)
        if self.num_stages > 1:
            fout, pred_stage_1 = self.sam_1(feats_s1, inputs)
            x = self.conv2d_2(x_w_freq)
            x = torch.cat((x, fout), 1)
            x, skips_s2 = self.encoder_s2(x)
            feats_s2 = self.decoder_s2(x, skips_s2)
            return self.finalblock(feats_s2), pred_stage_1
        return self.finalblock(feats_s1)


# ------------------------------------------------------------------------------ the checkpoint
def is_denoiser_state_dict(keys) -> bool:
    """The tensor names the author's port saves: the first stage encoder and its final block."""
    keys = set(keys)
    return any(k.startswith("encoder_s1.eblocks.0.i_block.tfc.H.0.0.") for k in keys) and "finalblock.conv2.weight" in keys


def describe_state_dict(state: dict) -> DenoiserShape:
    """The network's shape from the tensor names and sizes of a checkpoint."""
    keys = list(state.keys())
    if not is_denoiser_state_dict(keys):
        raise ValueError("not a historical denoiser state dict")
    depth = 1 + max(int(k.split(".")[2]) for k in keys if k.startswith("encoder_s1.eblocks."))
    num_tfc = 1 + max(int(k.split(".")[6]) for k in keys if k.startswith("encoder_s1.eblocks.0.i_block.tfc.H."))
    num_stages = 2 if any(k.startswith("encoder_s2.") for k in keys) else 1
    use_fencoding = "freq_encoding.fembeddings" in state
    if use_fencoding:
        f_dim = int(state["freq_encoding.fembeddings"].shape[0])
    else:
        raise ValueError("the checkpoint has no frequency encoding, so its STFT size cannot be read")
    return DenoiserShape(depth=depth, num_tfc=num_tfc, num_stages=num_stages, f_dim=f_dim, use_fencoding=use_fencoding)


def build_from_state(state: dict) -> MultiStageDenoiser:
    """The network a checkpoint describes, with its weights loaded strictly."""
    shape = describe_state_dict(state)
    model = MultiStageDenoiser(shape)
    model.load_state_dict(state, strict=True)
    return model
