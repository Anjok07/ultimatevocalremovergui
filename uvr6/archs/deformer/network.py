"""DeFormer: a latent separator for twelve stems (Meta, 2026), written for UVR6.

This is an independent implementation from a written description of what the network computes
(the band split encoder, the slot bottleneck with time and frequency attention, the fused decoder).
No code of the original project is in this file. The published weights load into it by their own
tensor names, and with random weights it matches the original to within 1e-5 on the CPU.

Shapes: a mixture ``[B, 2, L]`` (L is the segment the network was trained on, exactly) in,
``[B, K, 2, L]`` out, one stereo wave per stem. Between the two Fourier transforms an NVIDIA card that
computes bfloat16 itself runs in bfloat16, as the original does (2.5 times quicker, a third less memory).
Every other device runs in float32.
"""
from __future__ import annotations


import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DeFormerConfig, band_sizes, heads_for, padded_length

ROPE_BASE = 10000.0
RMS_EPS = 1e-6


# ------------------------------------------------------------------------------------------- attention
class HeadRMSNorm(nn.Module):
    """RMS norm over the head axis, in float32, times a learned scale."""

    def __init__(self, head_dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(head_dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + RMS_EPS)
        return (x * self.scale.float()).to(dtype)


def _rotate(x, ids, base=ROPE_BASE):
    """Rotary embedding of ``x`` (..., S, d) by the positions ``ids`` (S,). Neighbours (a, b) turn by
    one angle each, angle = id / base^(2i/d)."""
    d = x.shape[-1]
    freqs = 1.0 / (base ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
    angles = ids.to(device=x.device, dtype=torch.float32)[:, None] * freqs[None, :]
    cos, sin = angles.cos(), angles.sin()
    pair = x.float().unflatten(-1, (d // 2, 2))
    a, b = pair[..., 0], pair[..., 1]
    out = torch.stack((a * cos - b * sin, b * cos + a * sin), dim=-1)
    return out.flatten(-2).to(x.dtype)


def axial_rope(x, ids0, ids1):
    """Two axes, half of the head each: the first half by ``ids0``, the second by ``ids1``."""
    half = x.shape[-1] // 2
    return torch.cat((_rotate(x[..., :half], ids0), _rotate(x[..., half:], ids1)), dim=-1)


class Attention(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.heads = heads_for(dim)
        self.head_dim = dim // self.heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.q_norm = HeadRMSNorm(self.head_dim)
        self.k_norm = HeadRMSNorm(self.head_dim)

    def forward(self, x, ids0, ids1):
        n, s, d = x.shape
        q, k, v = self.qkv(x).view(n, s, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q = axial_rope(self.q_norm(q), ids0, ids1)
        k = axial_rope(self.k_norm(k), ids0, ids1)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.out(y.transpose(1, 2).reshape(n, s, d))


class PreNormAttention(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = Attention(dim)

    def forward(self, x, ids0, ids1):
        return x + self.attn(self.norm(x), ids0, ids1)


class PreNormMLP(nn.Module):
    def __init__(self, dim: int, ratio: float):
        super().__init__()
        hidden = int(round(dim * ratio))
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x):
        return x + self.mlp(self.norm(x))


# ------------------------------------------------------------------------------------------- encoder
class MixerLayer(nn.Module):
    """x + f(x) over time, one frequency row at a time."""

    def __init__(self, channels: int, hidden: int, kernel: int):
        super().__init__()
        self.norm_in = nn.GroupNorm(1, channels)
        self.expand = nn.Conv1d(channels, 2 * hidden, kernel, padding="same")
        self.depthwise = nn.Conv1d(hidden, hidden, kernel, padding="same", groups=hidden)
        self.norm_hidden = nn.GroupNorm(1, hidden)
        self.project = nn.Conv1d(hidden, channels, 1)

    def forward(self, x):
        h = F.glu(self.expand(self.norm_in(x)), dim=1)
        h = F.silu(self.norm_hidden(self.depthwise(h)))
        return x + self.project(h)


class BandMixer(nn.Module):
    def __init__(self, channels: int, depth: int, compress: float, kernel: int):
        super().__init__()
        hidden = int(channels / compress)
        self.layers = nn.ModuleList(MixerLayer(channels, hidden, kernel) for _ in range(depth))

    def forward(self, x):
        b, ch, f, t = x.shape
        y = x.permute(0, 2, 1, 3).reshape(b * f, ch, t)
        for layer in self.layers:
            y = layer(y)
        return y.reshape(b, f, ch, t).permute(0, 2, 1, 3)


def _band_pad(bins: int, kernel: int, stride: int) -> tuple[int, int]:
    total = kernel - 1 if stride == 1 else (-bins) % stride
    return total // 2, total - total // 2


class EncoderLevel(nn.Module):
    def __init__(self, cfg: DeFormerConfig, c_in: int, c_out: int):
        super().__init__()
        self.cfg = cfg
        self.band_convs = nn.ModuleList(
            nn.Conv2d(c_in, c_out, (k, 1), stride=(s, 1)) for k, s in zip(cfg.band_kernels, cfg.band_strides))
        self.band_mixers = nn.ModuleList(
            BandMixer(c_out, d, cp, cfg.conv_kernel) for d, cp in zip(cfg.band_depths, cfg.band_compress))
        self.merge = nn.Conv2d(c_out, c_out, 3, padding=1)

    def forward(self, x):
        before = band_sizes(x.shape[2], self.cfg.band_ratios)
        outs, after = [], []
        start = 0
        for size, conv, mixer, k, s in zip(before, self.band_convs, self.band_mixers,
                                           self.cfg.band_kernels, self.cfg.band_strides):
            part = x[:, :, start:start + size]
            start += size
            lo, hi = _band_pad(size, k, s)
            part = F.pad(part, (0, 0, lo, hi))
            part = F.gelu(mixer(conv(part)))
            outs.append(part)
            after.append(part.shape[2])
        skip = torch.cat(outs, dim=2)
        return self.merge(skip), skip, before, after


# Every sequence (and every token of an MLP) is computed on its own, so the rows can go through in
# pieces: the same arithmetic per row, with a fraction of the memory. On CUDA one matrix product over
# millions of rows also took cuBLAS 300 times longer than the same product in pieces (measured on an
# RTX A6000, 21 s against 70 ms), so the pieces are what makes the network usable on a card.
TOKEN_BUDGET = 1 << 18
# Before macOS 15 Apple's matmul stops over 2**32 entries (tokens x row length x heads), which the published
# sizes reach with the budget above. This one stays under it with room to spare and is as quick there.
TOKEN_BUDGET_MPS = 1 << 16


def in_pieces(fn, y, tokens_per_row: int):
    """``fn`` over the rows of ``y`` (dim 0) in pieces of at most TOKEN_BUDGET tokens (TOKEN_BUDGET_MPS on a Mac's GPU)."""
    budget = TOKEN_BUDGET_MPS if y.device.type == "mps" else TOKEN_BUDGET
    rows = max(1, budget // max(1, tokens_per_row))
    if y.shape[0] <= rows:
        return fn(y)
    return torch.cat([fn(part) for part in torch.split(y, rows, dim=0)], dim=0)


# ------------------------------------------------------------------------------------------- bottleneck
class DemixBlock(nn.Module):
    def __init__(self, width: int, ratio: float):
        super().__init__()
        self.time_attn = PreNormAttention(width)
        self.freq_attn = PreNormAttention(width)
        self.mlp = PreNormMLP(width, ratio)

    def forward(self, x):
        b, k, f, t, w = x.shape
        dev = x.device
        ids0, ids1 = torch.arange(k * t, device=dev), torch.arange(t, device=dev).repeat(k)
        y = x.permute(0, 2, 1, 3, 4).reshape(b * f, k * t, w)
        y = in_pieces(lambda part: self.time_attn(part, ids0, ids1), y, k * t)
        x = y.reshape(b, f, k, t, w).permute(0, 2, 1, 3, 4)
        ids0, ids1 = torch.arange(k * f, device=dev), torch.arange(f, device=dev).repeat(k)
        y = x.permute(0, 3, 1, 2, 4).reshape(b * t, k * f, w)
        y = in_pieces(lambda part: self.freq_attn(part, ids0, ids1), y, k * f)
        x = y.reshape(b, t, k, f, w).permute(0, 2, 3, 1, 4).contiguous()
        return in_pieces(self.mlp, x.reshape(-1, w), 1).reshape(x.shape)


class Bottleneck(nn.Module):
    def __init__(self, cfg: DeFormerConfig):
        super().__init__()
        k, c, w = cfg.num_sources, cfg.dims[-1], cfg.slot_width
        self.num_sources, self.width = k, w
        self.expand = nn.Linear(c, k * w)
        self.embed = nn.Parameter(torch.zeros(k, 1, 1, w))
        self.blocks = nn.ModuleList(DemixBlock(w, cfg.mlp_ratio) for _ in range(cfg.n_demix_layers))
        self.contract = nn.Linear(w, c)
        self.affine_scale = nn.Parameter(torch.ones(k, 1, 1, c))
        self.affine_shift = nn.Parameter(torch.zeros(k, 1, 1, c))

    def forward(self, x):
        b, c, f, t = x.shape
        k, w = self.num_sources, self.width
        y = self.expand(x.permute(0, 2, 3, 1)).reshape(b, f, t, k, w).permute(0, 3, 1, 2, 4) + self.embed
        for block in self.blocks:
            y = block(y)
        y = in_pieces(self.contract, y.reshape(-1, w), 1).reshape(b, k, f, t, -1) * self.affine_scale + self.affine_shift          # [B, K, F, T, C]
        return y.permute(0, 1, 4, 2, 3).reshape(b * k, c, f, t)


# ------------------------------------------------------------------------------------------- decoder
class Fusion(nn.Module):
    def __init__(self, dim: int, ratio: float):
        super().__init__()
        self.attn = PreNormAttention(dim)
        self.mlp = PreNormMLP(dim, ratio)
        self.proj = nn.Linear(2 * dim, dim)

    def forward(self, x, skip):
        n, c, f, t = x.shape
        dev = x.device
        ids0, ids1 = torch.arange(2 * t, device=dev), torch.arange(t, device=dev).repeat(2)
        y = torch.cat((x.permute(0, 2, 3, 1), skip.permute(0, 2, 3, 1)), dim=2).reshape(n * f, 2 * t, c)

        def rows(part):
            part = self.mlp(self.attn(part, ids0, ids1))
            return self.proj(torch.cat((part[:, :t], part[:, t:]), dim=-1))

        y = in_pieces(rows, y, 2 * t)
        return y.reshape(n, f, t, c).permute(0, 3, 1, 2)


class BandUpsampler(nn.Module):
    def __init__(self, cfg: DeFormerConfig, c_in: int, c_out: int):
        super().__init__()
        self.band_convs = nn.ModuleList(
            nn.ConvTranspose2d(c_in, c_out, (k, 1), stride=(s, 1)) for k, s in zip(cfg.band_kernels, cfg.band_strides))

    def forward(self, x, after, before):
        outs = []
        for part, conv, target in zip(torch.split(x, list(after), dim=2), self.band_convs, before):
            y = conv(part)
            start = abs(target - y.shape[2]) // 2
            outs.append(y[:, :, start:start + target])
        return torch.cat(outs, dim=2)


class SlotUpsampler(nn.Module):
    """The last upsampler: one set of band convolutions per stem."""

    def __init__(self, cfg: DeFormerConfig, c_in: int, c_out: int):
        super().__init__()
        self.slots = nn.ModuleList(BandUpsampler(cfg, c_in, c_out) for _ in range(cfg.num_sources))


# ------------------------------------------------------------------------------------------- network
def half_precision(device) -> bool:
    """Whether the network's body runs in bfloat16: on an NVIDIA card that has it in hardware. An older
    card only imitates it, and on an AMD card it is untested, so those stay in float32."""
    if getattr(device, "type", str(device)) != "cuda" or getattr(torch.version, "hip", None):
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except Exception:  # noqa: BLE001 (a torch that cannot say: the exact way)
        return False


def body_precision(device):
    if half_precision(device):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


class DeFormer(nn.Module):
    def __init__(self, cfg: DeFormerConfig):
        super().__init__()
        self.cfg = cfg
        dims = cfg.dims
        levels = len(dims) - 1
        self.encoder = nn.ModuleList(EncoderLevel(cfg, dims[i], dims[i + 1]) for i in range(levels))
        self.bottleneck = Bottleneck(cfg)
        self.fusions = nn.ModuleList(Fusion(dims[levels - j], cfg.mlp_ratio) for j in range(levels))
        ups = [BandUpsampler(cfg, dims[levels - j], dims[levels - j - 1]) for j in range(levels - 1)]
        ups.append(SlotUpsampler(cfg, dims[1], dims[0]))
        self.upsamplers = nn.ModuleList(ups)
        self.register_buffer("window", torch.ones(cfg.nfft), persistent=False)

    @property
    def segment(self) -> int:
        return self.cfg.segment_samples

    def _stft(self, wave):
        b, ch, n = wave.shape
        z = torch.stft(wave.reshape(b * ch, n).float(), n_fft=self.cfg.nfft, hop_length=self.cfg.hop_size,
                       win_length=self.cfg.nfft, window=self.window.float(), center=True, pad_mode="reflect",
                       normalized=True, return_complex=True)
        z = torch.view_as_real(z)                                   # [B*ch, F, T, 2]
        f, t = z.shape[1], z.shape[2]
        return z.reshape(b, ch, f, t, 2).permute(0, 1, 4, 2, 3).reshape(b, ch * 2, f, t)

    def _istft(self, spec, length):
        b, k, c4, f, t = spec.shape
        z = spec.float().reshape(b * k * (c4 // 2), 2, f, t).permute(0, 2, 3, 1).contiguous()
        wave = torch.istft(torch.view_as_complex(z), n_fft=self.cfg.nfft, hop_length=self.cfg.hop_size,
                           win_length=self.cfg.nfft, window=self.window.float(), center=True, normalized=True,
                           length=length)
        return wave.reshape(b, k, c4 // 2, length)

    def _body(self, x):
        skips = []
        for level in self.encoder:
            x, skip, before, after = level(x)
            skips.append((skip, before, after))
        x = self.bottleneck(x)
        # The stems share one decoder and never meet in it, so they go through one after the other:
        # the same arithmetic per stem, without holding all of them at full size at once.
        k = self.cfg.num_sources
        return torch.stack([self._decode(x[i::k], skips, i) for i in range(k)], dim=1)

    def _decode(self, x, skips, stem: int):
        for fusion, upsampler, (skip, before, after) in zip(self.fusions, self.upsamplers, reversed(skips)):
            x = fusion(x, skip)
            x = (upsampler.slots[stem] if isinstance(upsampler, SlotUpsampler) else upsampler)(x, after, before)
        return x

    def forward(self, mix):
        length = mix.shape[-1]
        if length != self.cfg.segment_samples:
            raise ValueError(f"DeFormer takes exactly {self.cfg.segment_samples} samples, not {length}")
        total = padded_length(length, self.cfg.hop_size)
        x = self._stft(F.pad(mix.float(), (0, total - length)))
        with body_precision(x.device):
            x = self._body(x)
        return self._istft(x, total)[..., :length]


def build(config) -> DeFormer:
    """The network for a checkpoint's config (a mapping, checked first)."""
    cfg = config if isinstance(config, DeFormerConfig) else DeFormerConfig.from_mapping(config)
    return DeFormer(cfg)


__all__ = ["DeFormer", "build", "axial_rope"]
