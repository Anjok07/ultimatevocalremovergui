"""The UniverSR vector field network: ``ConvNeXtUNetCond`` of ``universr/models/unet.py`` (commit
d8636623) in plain torch.

A ConvNeXt V2 U-Net over the amplitude compressed complex STFT of the high band (432 of 512 bins),
conditioned on the low band through a small ConvNeXt encoder pooled over frequency, on the input
sample rate through an embedding, and on the flow time through a learnable sinusoidal embedding
added to every block. The only two timm pieces the original imports are replaced: ``DropPath`` by
an identity at inference (every published config has ``drop_path: 0`` and stochastic depth is a
training device) and ``trunc_normal_`` by torch's own (an initialisation the checkpoint overwrites).
einops rearranges are written as permutes. The arithmetic is otherwise the original's, line for
line, so a checkpoint produces the same values (the parity records say how closely).
"""
from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn

# the module heads every ConvNeXtUNetCond state dict carries (the installer's probe)
HEADS = ("conditioning_encoder", "decoders", "encoders", "film_generator", "final_conv", "freq_pos_enc", "init_conv",
         "midcoder", "sr_embedder", "sr_projector", "time_embedder", "uncond_emb")
MODEL_KEYS = ("in_channels", "out_channels", "dims", "depths", "drop_path", "time_dim", "cond_dim", "total_freq_bins",
              "hr_freq_bins", "feature_enc_layers", "cond_dropout_prob", "sr_to_lr_bins")


def is_universr_state_dict(keys: Iterable[str]) -> bool:
    """Whether the tensor names are a ConvNeXtUNetCond's (every head present, nothing else)."""
    heads = {k.split(".")[0] for k in keys}
    return bool(heads) and heads == set(HEADS)


class DropPath(nn.Module):
    """timm's stochastic depth: a sample's residual branch is dropped with probability ``drop_prob``
    while training, and the branch passes unchanged in eval. Only eval runs here."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


class SinusoidalTimeEmbedding(nn.Module):
    """The learnable mode of the original (its published checkpoints): random frequencies times the
    flow time, sine and cosine, scaled by the square root of two."""

    def __init__(self, dim: int = 128, mode: str = "learnable", time_scale: float = 1):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("the time embedding dimension must be even")
        if mode not in ("fixed", "learnable"):
            raise ValueError("the time embedding mode is fixed or learnable")
        self.dim = dim
        self.half_dim = dim // 2
        self.mode = mode
        self.time_scale = time_scale
        if self.mode == "learnable":
            self.weights = nn.Parameter(torch.randn(1, self.half_dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.view(-1, 1)
        if self.mode == "fixed":
            pos = torch.arange(self.half_dim, device=t.device).unsqueeze(0)
            freqs = self.time_scale * t * 10.0 ** (pos * 4.0 / (self.half_dim - 1))
            return torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1)
        freqs = t * self.weights * 2 * math.pi
        return torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1) * math.sqrt(2)


class GRN(nn.Module):
    """Global response normalisation (ConvNeXt V2), channels last."""

    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x):
        gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class LayerNorm(nn.Module):
    """LayerNorm over the channel axis, channels last (``F.layer_norm``) or channels first (the
    original's hand written mean and variance)."""

    def __init__(self, normalized_shape: int, eps: float = 1e-6, data_format: str = "channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        if data_format not in ("channels_last", "channels_first"):
            raise NotImplementedError(data_format)
        self.data_format = data_format
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class Block(nn.Module):
    """A ConvNeXt V2 block: a reflect padded 7x7 depthwise convolution, LayerNorm, a 4x MLP with
    GELU and GRN, a residual."""

    def __init__(self, dim: int, drop_path: float = 0.0):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, padding_mode="reflect")
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.grn = GRN(4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x):
        inp = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2)
        return inp + self.drop_path(x)


class BlockWithEmbedding(nn.Module):
    """A block with the time embedding added to every channel first."""

    def __init__(self, dim: int, drop_path: float = 0.0, time_embed_dim: int = 128):
        super().__init__()
        self.block = Block(dim, drop_path)
        self.time_adapter = nn.Sequential(nn.Linear(time_embed_dim, time_embed_dim), nn.SiLU(), nn.Linear(time_embed_dim, dim))

    def forward(self, x, t_embed):
        t_embed = self.time_adapter(t_embed).unsqueeze(-1).unsqueeze(-1)
        return self.block(x + t_embed)


class EncoderBlock(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, num_blocks: int, drop_path: float, time_embed_dim: int):
        super().__init__()
        self.blocks = nn.ModuleList([BlockWithEmbedding(dim_in, drop_path, time_embed_dim) for _ in range(num_blocks)])
        self.downsampler = nn.Sequential(LayerNorm(dim_in, eps=1e-6, data_format="channels_first"),
                                         nn.Conv2d(dim_in, dim_out, kernel_size=2, stride=2))

    def forward(self, x, t_emb):
        for block in self.blocks:
            x = block(x, t_emb)
        return self.downsampler(x)


class Midcoder(nn.Module):
    def __init__(self, dim: int, num_blocks: int, drop_path: float, time_embed_dim: int):
        super().__init__()
        self.blocks = nn.ModuleList([BlockWithEmbedding(dim, drop_path, time_embed_dim) for _ in range(num_blocks)])

    def forward(self, x, t_emb):
        for block in self.blocks:
            x = block(x, t_emb)
        return x


class DecoderBlock(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, num_blocks: int, drop_path: float, time_embed_dim: int):
        super().__init__()
        self.upsampler = nn.ConvTranspose2d(dim_in, dim_out, kernel_size=2, stride=2)
        self.blocks = nn.ModuleList([BlockWithEmbedding(dim_out, drop_path, time_embed_dim) for _ in range(num_blocks)])

    def forward(self, x, t_emb):
        x = self.upsampler(x)
        for block in self.blocks:
            x = block(x, t_emb)
        return x


class ConditioningEncoder2D(nn.Module):
    """The low band encoder: a FiLM over the frequency positions, a 1x1 head, a FiLM from the sample
    rate embedding, ConvNeXt blocks, an average over frequency: [B, 2, F1, T] to [B, D, T]."""

    def __init__(self, cond_dim: int, num_blocks: int = 3):
        super().__init__()
        self.cond_dim = cond_dim
        self.film_generator = nn.Linear(cond_dim, 4)
        self.head = nn.Conv2d(2, cond_dim, kernel_size=1)
        self.sr_adapter = nn.Sequential(nn.Linear(cond_dim, cond_dim), nn.GELU(), nn.Linear(cond_dim, cond_dim * 2))
        self.blocks = nn.Sequential(*[Block(dim=cond_dim) for _ in range(num_blocks)])
        self.freq_pool = nn.AdaptiveAvgPool2d((1, None))

    def forward(self, y_lr, f_emb_lr, sr_emb):
        film_params = self.film_generator(f_emb_lr)                      # [F1, 4]
        gamma, beta = torch.chunk(film_params, chunks=2, dim=-1)          # [F1, 2] each
        gamma = gamma.transpose(0, 1)[None, :, :, None]                   # 'f c -> 1 c f 1'
        beta = beta.transpose(0, 1)[None, :, :, None]
        z = y_lr * gamma + beta
        z = self.head(z)
        sr_film_params = self.sr_adapter(sr_emb)                          # [B, 2D]
        sr_gamma, sr_beta = torch.chunk(sr_film_params, 2, dim=-1)
        z = z * sr_gamma.unsqueeze(-1).unsqueeze(-1) + sr_beta.unsqueeze(-1).unsqueeze(-1)
        z = self.blocks(z)
        return self.freq_pool(z).squeeze(2)                               # [B, D, T]


class FrequencyPositionalEmbedding(nn.Module):
    """A fixed sinusoidal table over the frequency bins, saved in the checkpoint as a buffer."""

    def __init__(self, num_bins: int, emb_dim: int):
        super().__init__()
        pe = torch.zeros(num_bins, emb_dim)
        position = torch.arange(num_bins, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, emb_dim, 2, dtype=torch.float32) * -(math.log(10000.0) / emb_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self):
        return self.pe


class ConvNeXtUNetCond(nn.Module):
    """The conditional vector field ``u_t(x | y, sr)`` over the high band spectrogram."""

    def __init__(self, in_channels: int = 2, out_channels: int = 2, dims=(64, 128, 256, 512), depths=(2, 2, 2, 4),
                 drop_path: float = 0.0, time_dim: int = 128, cond_dim: int = 256, total_freq_bins: int = 512,
                 hr_freq_bins: int = 432, feature_enc_layers: int = 10, cond_dropout_prob: float = 0.1,
                 sr_to_lr_bins: dict | None = None):
        super().__init__()
        dims, depths = list(dims), list(depths)
        sr_to_lr_bins = {int(k): int(v) for k, v in (sr_to_lr_bins or {8: 80, 12: 128, 16: 170, 24: 256}).items()}
        if len(dims) != len(depths) or not dims:
            raise ValueError("dims and depths must be lists of the same length")
        self.strides = 2 ** len(dims)
        self.time_embedder = SinusoidalTimeEmbedding(dim=time_dim)
        self.total_freq_bins = int(total_freq_bins)
        self.hr_freq_bins = int(hr_freq_bins)
        self.sr_to_lr_bins = sr_to_lr_bins
        self.sr_values_list = sorted(sr_to_lr_bins.keys())
        self.sr_to_idx = {sr: i for i, sr in enumerate(self.sr_values_list)}
        self.sr_embedder = nn.Embedding(len(self.sr_values_list), cond_dim)
        self.cond_dropout_prob = cond_dropout_prob
        self.cond_dim = cond_dim
        self.uncond_emb = nn.Parameter(torch.randn(cond_dim))
        self.sr_projector = nn.Linear(cond_dim, time_dim)
        self.freq_pos_enc = FrequencyPositionalEmbedding(num_bins=self.total_freq_bins, emb_dim=cond_dim)
        self.film_generator = nn.Linear(cond_dim, cond_dim * 2)
        self.conditioning_encoder = ConditioningEncoder2D(cond_dim=cond_dim, num_blocks=feature_enc_layers)
        self.init_conv = nn.Sequential(nn.Conv2d(in_channels + cond_dim, dims[0], kernel_size=1),
                                       LayerNorm(dims[0], eps=1e-6, data_format="channels_first"))
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for i in range(len(depths)):
            dim_in = dims[i]
            dim_out = dims[i + 1] if i + 1 < len(dims) else dims[i]
            self.encoders.append(EncoderBlock(dim_in, dim_out, depths[i], drop_path, time_dim))
        self.midcoder = Midcoder(dims[-1], depths[-1], drop_path, time_dim)
        for i in reversed(range(len(depths))):
            dim_in = dims[i + 1] if i + 1 < len(dims) else dims[i]
            dim_out = dims[i]
            self.decoders.append(DecoderBlock(dim_in, dim_out, depths[i], drop_path, time_dim))
        self.final_conv = nn.Conv2d(dims[0], out_channels, kernel_size=1)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.constant_(m.bias, 0)

    def _pad_frames(self, x):
        num_frames = x.shape[-1]
        pad_len = (self.strides - num_frames % self.strides) % self.strides
        if pad_len:
            x = F.pad(x, [0, pad_len, 0, 0], mode="reflect")
        return x, pad_len

    def forward(self, x, t, y, sr_values):
        """``x`` the noisy high band [B, 2, F2, T], ``t`` the flow time ([B], [B, 1] or a scalar), ``y``
        the low band [B, 2, F1, T] or None for the unconditional field, ``sr_values`` the input rate
        in kHz (an int, or a tensor whose first value is read)."""
        x, pad_len = self._pad_frames(x)
        if pad_len > 0 and y is not None:
            y = F.pad(y, [0, pad_len, 0, 0], mode="reflect")
        B, _, _F, T = x.shape
        if isinstance(sr_values, int):
            current_sr = sr_values
        else:
            current_sr = sr_values[0].item() if hasattr(sr_values[0], "item") else sr_values[0]
        current_sr = int(current_sr)
        lr_bin_count = self.sr_to_lr_bins[current_sr]

        pe_full = self.freq_pos_enc()
        pe_low = pe_full[:lr_bin_count, :]
        hf_start_bin = self.total_freq_bins - self.hr_freq_bins
        pe_high = pe_full[hf_start_bin:, :]

        t_embed = self.time_embedder(t)
        sr_idx = self.sr_to_idx[current_sr]
        sr_emb = self.sr_embedder(torch.tensor([sr_idx], device=x.device)).expand(B, -1)
        t_embed = t_embed + self.sr_projector(sr_emb)

        if y is not None:
            y_cond_real = self.conditioning_encoder(y, pe_low, sr_emb)
            if self.training and self.cond_dropout_prob > 0:
                mask = torch.rand(B, device=x.device) < self.cond_dropout_prob
                uncond = self.uncond_emb.reshape(1, self.cond_dim, 1).expand(B, self.cond_dim, T)
                y_cond = torch.where(mask.reshape(B, 1, 1), uncond, y_cond_real)
            else:
                y_cond = y_cond_real
        else:
            y_cond = self.uncond_emb.reshape(1, self.cond_dim, 1).expand(B, self.cond_dim, T)
        y_cond = y_cond.unsqueeze(2)                                      # [B, D, 1, T]

        film_params = self.film_generator(pe_high)                        # [F2, 2D]
        gamma_high, beta_high = torch.chunk(film_params, chunks=2, dim=-1)
        gamma_high = gamma_high.transpose(0, 1)[None, :, :, None]         # 'f d -> 1 d f 1'
        beta_high = beta_high.transpose(0, 1)[None, :, :, None]
        spatial_cond = y_cond * gamma_high + beta_high                    # [B, D, F2, T]

        x = torch.cat([x, spatial_cond], dim=1)
        x = self.init_conv(x)
        skips = [x]
        for encoder in self.encoders:
            x = encoder(x, t_embed)
            skips.append(x)
        x = self.midcoder(x, t_embed)
        for decoder in self.decoders:
            skip = skips.pop()
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:])
            x = x + skip
            x = decoder(x, t_embed)
        skip = skips.pop()
        x = x + skip
        x = self.final_conv(x)
        if pad_len:
            x = x[..., :-pad_len]
        return x


def build_network(model_config: dict) -> ConvNeXtUNetCond:
    """``ConvNeXtUNetCond(**config["model"])`` with the keys checked first (anything the original's
    constructor does not take raises here with its name instead of a TypeError)."""
    unknown = sorted(set(model_config) - set(MODEL_KEYS))
    if unknown:
        raise ValueError(f"the model section has keys UniverSR does not take: {', '.join(unknown)}")
    return ConvNeXtUNetCond(**model_config)


def unwrap_state_dict(state) -> dict:
    """The network's tensors out of a training checkpoint (``model_state_dict``) or a clean state
    dict (``pytorch_model.bin``): the two forms ``UniverSR.from_local`` and ``from_pretrained`` read."""
    if not isinstance(state, dict):
        raise ValueError("the UniverSR checkpoint is not a state dict")
    if "model_state_dict" in state and isinstance(state["model_state_dict"], dict):
        return state["model_state_dict"]
    return state
