# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""DeFormer: a band-split sparse encoder/decoder with De-Mix and Fusion attention.

Data flow for a batch of stereo mixtures:

    mix [B, 2, L] --STFT--> [B, 4, F, T] --band-split down x levels--> latent [B, C, Fr, T]
      --De-Mix--> slots [B, K, Fr, T, C] --fold K on batch--> [B*K, C, Fr, T]
      --(JointFusion + band-split up) x levels, shared by all slots--> [B*K, 4, F, T]
      --iSTFT--> stems [B, K, 2, L]

The window length is part of the architecture: the attention blocks bake the
latent (Fr, T) into their rotary ids, so the model only runs on
`segment_samples`-long inputs. `deformer.inference.Separator` covers whole
songs with overlap-add.
"""
from __future__ import annotations

import dataclasses
import typing as tp

import torch
import torch.nn.functional as F
from torch import nn

from .blocks import DeMixBottleneck, JointFusionLayer, PerSlotReadout
from .sparse import BandSpec, BandSplitDown, BandSplitUp, band_sizes, downsampled_size

_BF16_CACHE: tp.Dict[int, bool] = {}


def _native_bf16(device: torch.device) -> bool:
    """Whether a CUDA device computes bf16 natively (UVR6 addition, see DeFormer._body_autocast)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _BF16_CACHE:
        try:
            major, _ = torch.cuda.get_device_capability(index)
            _BF16_CACHE[index] = bool(torch.version.hip) or major >= 8
        except Exception:  # noqa: BLE001 (a card that will not say: float32 is always right)
            _BF16_CACHE[index] = False
    return _BF16_CACHE[index]


SLOT_NAMES = ("drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar",
              "wind", "pitched_perc", "keys", "sitar", "sfx", "strings")


@dataclasses.dataclass
class DeFormerConfig:
    """Architecture hyper-parameters (everything needed to rebuild the weights' module tree).

    `dims[0]` is 2 * audio_channels (re/im per channel); `len(dims) - 1` is the
    number of down/up-sampling levels. Each level splits frequency into three bands
    (low, mid, high) with their own share of bins, stride, kernel and conv depth.
    """

    sources: tp.List[str] = dataclasses.field(default_factory=lambda: list(SLOT_NAMES))
    sample_rate: int = 44100
    audio_channels: int = 2
    segment_samples: int = 176400                       # 4.0 s at 44.1 kHz
    dims: tp.List[int] = dataclasses.field(default_factory=lambda: [4, 240, 480, 960])
    nfft: int = 4096
    hop_size: int = 1024
    band_ratios: tp.List[float] = dataclasses.field(default_factory=lambda: [0.175, 0.392, 0.433])
    band_strides: tp.List[int] = dataclasses.field(default_factory=lambda: [1, 4, 16])
    band_kernels: tp.List[int] = dataclasses.field(default_factory=lambda: [3, 4, 16])
    band_depths: tp.List[int] = dataclasses.field(default_factory=lambda: [3, 2, 1])
    band_compress: tp.List[float] = dataclasses.field(default_factory=lambda: [4, 4, 4])
    conv_kernel: int = 3
    slot_width: int = 896                                # per-slot width in De-Mix
    n_demix_layers: int = 6
    mlp_ratio: float = 4.0
    n_checkpointed: int = 0                              # De-Mix blocks to activation-checkpoint
    checkpoint_fusion: bool = False                      # activation-checkpoint the fusion layers

    def __post_init__(self):
        """Store plain Python lists (configs may arrive as OmegaConf containers)."""
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            if not isinstance(value, (str, int, float, bool)):
                setattr(self, f.name, list(value))

    @property
    def bands(self) -> tp.List[BandSpec]:
        """(ratio, stride, kernel) of the low, mid and high band."""
        return [BandSpec(*b) for b in zip(self.band_ratios, self.band_strides, self.band_kernels)]

    def stft_padding(self) -> int:
        """Right-padding that makes the STFT frame count odd."""
        pad = self.hop_size - self.segment_samples % self.hop_size
        if (self.segment_samples + pad) // self.hop_size % 2 == 0:
            pad += self.hop_size
        return pad

    def latent_shape(self) -> tp.Tuple[int, int]:
        """(Fr, T) at the bottleneck: the band-split arithmetic of every encoder level."""
        n_time = (self.segment_samples + self.stft_padding()) // self.hop_size + 1
        n_freq = self.nfft // 2 + 1
        for _ in range(len(self.dims) - 1):
            n_freq = sum(downsampled_size(n, b.stride, b.kernel)
                         for n, b in zip(band_sizes(n_freq, self.band_ratios), self.bands))
        return n_freq, n_time


class DeFormer(nn.Module):
    """Separates a mixture [B, C, L] into K stems [B, K, C, L] (L = cfg.segment_samples)."""

    def __init__(self, cfg: DeFormerConfig):
        super().__init__()
        self.cfg = cfg
        self.n_slots = len(cfg.sources)
        n_freq, n_time = cfg.latent_shape()
        dims, bands = cfg.dims, cfg.bands
        self.encoder = nn.ModuleList([
            BandSplitDown(dims[i], dims[i + 1], bands, cfg.band_depths, cfg.band_compress, cfg.conv_kernel)
            for i in range(len(dims) - 1)])
        self.bottleneck = DeMixBottleneck(
            dims[-1], self.n_slots, cfg.slot_width, n_freq, n_time, cfg.n_demix_layers,
            cfg.mlp_ratio, n_checkpointed=cfg.n_checkpointed)
        # Decoder stages run deepest-first; the last one reads out each slot separately.
        self.fusions = nn.ModuleList([JointFusionLayer(dims[i], n_time, cfg.mlp_ratio, cfg.checkpoint_fusion)
                                      for i in reversed(range(1, len(dims)))])
        self.upsamplers = nn.ModuleList([BandSplitUp(dims[i], dims[i - 1], bands)
                                         for i in reversed(range(2, len(dims)))])
        self.upsamplers.append(PerSlotReadout(dims[1], dims[0], bands, self.n_slots))

    # ------------------------------------------------------------------ STFT boundary (fp32)
    def _window(self, ref: torch.Tensor) -> torch.Tensor:
        """Rectangular analysis/synthesis window."""
        return torch.ones(self.cfg.nfft, device=ref.device)

    def _stft(self, wav: torch.Tensor) -> torch.Tensor:
        """wav [B, C, L] -> packed spectrogram [B, 2C, F, T] (channel-major, re/im fastest)."""
        B, C, L = wav.shape
        spec = torch.stft(wav.reshape(B * C, L).float(), self.cfg.nfft, self.cfg.hop_size,
                          window=self._window(wav), normalized=True, return_complex=True)
        spec = torch.view_as_real(spec).permute(0, 3, 1, 2)            # [B*C, 2, F, T]
        return spec.reshape(B, 2 * C, *spec.shape[-2:])

    def _istft(self, spec: torch.Tensor, n_rows: int) -> torch.Tensor:
        """packed spectrogram [N, 2C, F, T] -> wav [n_rows, N // n_rows, C, L_padded]."""
        F_, T = spec.shape[-2:]
        spec = spec.float().reshape(-1, 2, F_, T).permute(0, 2, 3, 1).contiguous()
        wav = torch.istft(torch.view_as_complex(spec), self.cfg.nfft, self.cfg.hop_size,
                          window=self._window(spec), normalized=True)
        return wav.view(n_rows, -1, self.cfg.audio_channels, wav.shape[-1])

    # ------------------------------------------------------------------ body (bf16 on GPU)
    def _body_autocast(self, x: torch.Tensor):
        """bf16 autocast for everything between the STFT and the iSTFT (GPU only).

        UVR6: only on a card with native bf16 (Ampere and later, RDNA3). Older cards (GTX 900 / 1000,
        RTX 20) run the body in float32, which the weights are stored in."""
        return torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda and _native_bf16(x.device))

    def _encode(self, spec: torch.Tensor) -> tp.Tuple[torch.Tensor, list]:
        """spec [B, 2C, F, T] -> (latent [B, dims[-1], Fr, T], per-level (skip, band sizes after, before))."""
        x, levels = spec, []
        for block in self.encoder:
            x, skip, sizes, sizes_in = block(x)
            levels.append((skip, sizes, sizes_in))
        return x, levels

    def _decode(self, x: torch.Tensor, levels: list, rows_per_item: int, summed_readout: bool = False):
        """Shared decoder. x [B*r, C, Fr, T]; each skip [B, ...] is repeated r times along the batch."""
        for fusion, upsample, (skip, sizes, sizes_in) in zip(
                self.fusions, self.upsamplers, reversed(levels)):
            x = fusion(x, skip.repeat_interleave(rows_per_item, dim=0))
            if summed_readout and isinstance(upsample, PerSlotReadout):
                x = upsample.forward_summed(x, sizes, sizes_in)
            else:
                x = upsample(x, sizes, sizes_in)
        return x                                                        # [B*r, 2C, F, T]

    def _decode_per_slot(self, slots: torch.Tensor, levels: list) -> torch.Tensor:
        """UVR6 addition: ``_decode`` one slot at a time, for inference. Every slot goes through the
        shared decoder on its own (the last stage is that slot's readout), so the result is the
        same as decoding all K folded on the batch, with a twelfth of the decoder's peak memory.
        slots [B, K, Fr, T, C] -> [B*K, 2C, F, T] in the order ``_decode`` returns."""
        B, K = slots.shape[:2]
        outs = []
        for k in range(K):
            x = slots[:, k].permute(0, 3, 1, 2)                         # [B, C, Fr, T]
            for fusion, upsample, (skip, sizes, sizes_in) in zip(
                    self.fusions, self.upsamplers, reversed(levels)):
                x = fusion(x, skip)
                if isinstance(upsample, PerSlotReadout):
                    x = upsample.slots[k](x, sizes, sizes_in)
                else:
                    x = upsample(x, sizes, sizes_in)
            outs.append(x)
        return torch.stack(outs, dim=1).flatten(0, 1)

    def forward(self, mix: torch.Tensor, additivity_mask: tp.Optional[torch.Tensor] = None):
        """Separate a batch of fixed-length mixtures.

        Args:
            mix: [B, C, L] waveform, L == cfg.segment_samples.
            additivity_mask: optional [B, K] {0,1}. If given, the masked slot
                latents are also summed and decoded once (the latent-additivity
                probe), and the call returns (stems, probe [B, C, L]).
        Returns:
            stems [B, K, C, L] (and the probe when requested).
        """
        B, _, L = mix.shape
        assert L == self.cfg.segment_samples, f"expected {self.cfg.segment_samples} samples, got {L}"
        # STFT in fp32, padded so the frame count matches the latent grid the attention expects.
        pad = self.cfg.stft_padding()
        spec = self._stft(F.pad(mix, (0, pad)))
        with self._body_autocast(spec):
            # Encode the mixture once, split the latent into K slot latents (De-Mix), then decode all
            # slots with the one shared decoder: K is folded onto the batch axis.
            latent, levels = self._encode(spec)
            slots = self.bottleneck(latent)                             # [B, K, Fr, T, C]
            if self.training or additivity_mask is not None:
                stems_spec = self._decode(slots.permute(0, 1, 4, 2, 3).flatten(0, 1), levels, self.n_slots)
            else:
                stems_spec = self._decode_per_slot(slots, levels)
        stems = self._istft(stems_spec, B)[..., :L]
        if additivity_mask is None:
            return stems
        # Additivity probe (training only): decode the sum of the selected slot latents once; the
        # objective asks this to match the mixture, which keeps the latents additive.
        with self._body_autocast(spec):
            summed = (slots * additivity_mask.to(slots.dtype)[:, :, None, None, None]).sum(1)
            probe_spec = self._decode(summed.permute(0, 3, 1, 2), levels, 1, summed_readout=True)
        return stems, self._istft(probe_spec, B)[:, 0, :, :L]


def compile_attention_blocks(model: DeFormer) -> None:
    """torch.compile the De-Mix bottleneck and the fusion layers in place (state_dict keys unchanged).

    The fusion layers share one `forward` and each runs at two batch sizes (slots, and
    the additivity probe), so Dynamo's per-function recompile limit is raised to keep
    every variant compiled instead of silently falling back to eager.
    """
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
    model.bottleneck.compile(dynamic=False)
    for fusion in model.fusions:
        fusion.compile(dynamic=False)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
