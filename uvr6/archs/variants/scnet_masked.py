"""SCNet (masked): MSST's ``scnet_masked`` flavour of SCNet.

Ported from ``models/scnet/scnet_masked.py`` of Music-Source-Separation-Training by Roman
Solovyev (ZFTurbo), https://github.com/ZFTurbo/Music-Source-Separation-Training, MIT License
(Copyright (c) 2024 Roman Solovyev). The SCNet blocks themselves are the vendored
``uvr6.archs.scnet`` modules (the same code as MSST's ``scnet.py``), reused by subclassing.

What the masked flavour adds to the stock SCNet, in the order the forward meets it:

* a Hann window (``torch.hann_window(nfft, periodic=True)``, a non persistent buffer) for the
  STFT and the iSTFT, where the stock network uses no window;
* a learned positional embedding over frequency, ``pos_embed_f`` of shape
  ``(1, dims[0], nfft // 2 + 1, 1)``, added to the spectrogram before the encoder;
* a mask head, ``mask_layer`` (Conv2d 3x3 to 64 channels, GELU, Conv2d 1x1 back, Tanh), on the
  decoder output. The network returns the iSTFT of ``mixture * mask`` (a complex mask applied to
  the input spectrogram repeated per source) instead of the decoder output directly.

The yaml of such a model is a plain SCNet yaml (same ``model:`` keys), so the variant is told
apart by the checkpoint: ``pos_embed_f`` and ``mask_layer.0.weight`` beside the SCNet heads. A
plain SCNet checkpoint has neither and keeps the legacy path.

The device handling is the vendored SCNet's: the STFT, the complex arithmetic and the iSTFT take
the CPU detour (``uvr6.archs.device_ops.cpu_for``) when the device cannot run them, and the
window and the repeated mixture follow the same moves. Nothing in the math changes.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque

from uvr6.archs.device_ops import cpu_for
from uvr6.archs.scnet.scnet import SCNet
from uvr6.inference import variants as V

FAMILY = "SCNet"
LABEL = "SCNet (masked), MSST scnet_masked"
KIND = "SCNet (masked)"

MARKERS = ("pos_embed_f", "mask_layer.0.weight")
HEADS = frozenset({"encoder", "decoder", "separation_net"})


class SCNetMasked(SCNet):
    """MSST's scnet_masked network: the vendored SCNet plus the positional embedding, the Hann
    window and the mask head. The constructor arguments are SCNet's (``config.model``)."""

    def __init__(self,
                 sources=['drums', 'bass', 'other', 'vocals'],
                 audio_channels=2,
                 dims=[4, 32, 64, 128],
                 nfft=4096,
                 hop_size=1024,
                 win_size=4096,
                 normalized=True,
                 band_SR=[0.175, 0.392, 0.433],
                 band_stride=[1, 4, 16],
                 band_kernel=[3, 4, 16],
                 conv_depths=[3, 2, 1],
                 compress=4,
                 conv_kernel=3,
                 num_dplayer=6,
                 expand=1,
                 ):
        super().__init__(sources=sources, audio_channels=audio_channels, dims=dims, nfft=nfft, hop_size=hop_size,
                         win_size=win_size, normalized=normalized, band_SR=band_SR, band_stride=band_stride,
                         band_kernel=band_kernel, conv_depths=conv_depths, compress=compress, conv_kernel=conv_kernel,
                         num_dplayer=num_dplayer, expand=expand)

        self.embed_dim = dims[0]
        self.max_f = nfft // 2 + 1
        self.pos_embed_f = nn.Parameter(torch.zeros(1, self.embed_dim, self.max_f, 1))
        nn.init.trunc_normal_(self.pos_embed_f, std=.02)

        window = torch.hann_window(window_length=nfft, periodic=True)
        self.register_buffer('window', window, persistent=False)

        self.mask_layer = nn.Sequential(
            nn.Conv2d(
                4 * len(self.sources),
                64,
                kernel_size=3,
                padding="same"
            ),
            nn.GELU(),
            nn.Conv2d(
                64,
                4 * len(self.sources),
                kernel_size=1,
                padding="same",
            ),
            nn.Tanh()
        )

    def forward(self, x):

        original_device = x.device
        is_other_gpu = cpu_for(original_device, "stft", "complex")

        if is_other_gpu:
            x = x.cpu()

        # B, C, L = x.shape
        B = x.shape[0]
        # In the initial padding, ensure that the number of frames after the STFT (the length of the T dimension) is even,
        # so that the RFFT operation can be used in the separation network.
        padding = self.hop_length - x.shape[-1] % self.hop_length
        if (x.shape[-1] + padding) // self.hop_length % 2 == 0:
            padding += self.hop_length
        x = F.pad(x, (0, padding))

        # STFT
        L = x.shape[-1]
        x = x.reshape(-1, L)
        stft_opts = {**self.stft_config, 'window': self.window.to(x.device)}
        x = torch.stft(x, **stft_opts, return_complex=True)
        x = torch.view_as_real(x)
        x = x.permute(0, 3, 1, 2).reshape(x.shape[0] // self.audio_channels, x.shape[3] * self.audio_channels,
                                          x.shape[1], x.shape[2])

        if is_other_gpu:
            x = x.to(original_device)

        B, C, Fr, T = x.shape

        assert C == self.embed_dim, f"Input channel dimension {C} after STFT/reshape doesn't match self.embed_dim {self.embed_dim}"
        # the input spectrogram, once per source: the mask is applied to it at the end
        mixture = x.repeat(1, len(self.sources), 1, 1)

        if Fr > self.max_f:
            # more bins than the embedding was trained for: the reference repeats it (and warns)
            repeats = math.ceil(Fr / self.max_f)
            pos_f = self.pos_embed_f.repeat(1, 1, repeats, 1)[:, :, :Fr, :]
        else:
            pos_f = self.pos_embed_f[:, :, :Fr, :]
        x = x + pos_f

        save_skip = deque()
        save_lengths = deque()
        save_original_lengths = deque()
        # encoder
        for sd_layer in self.encoder:
            x, skip, lengths, original_lengths = sd_layer(x)
            save_skip.append(skip)
            save_lengths.append(lengths)
            save_original_lengths.append(original_lengths)

        # separation
        x = self.separation_net(x)

        # decoder
        for fusion_layer, su_layer in self.decoder:
            x = fusion_layer(x, save_skip.pop())
            x = su_layer(x, save_lengths.pop(), save_original_lengths.pop())

        mask = self.mask_layer(x)

        is_other_gpu = cpu_for(original_device, "complex", "istft")
        if is_other_gpu:
            mask = mask.cpu()
            mixture = mixture.cpu()

        # output
        n = self.dims[0]

        mixture = mixture.view(B, n, -1, Fr, T)
        mixture = mixture.reshape(-1, 2, Fr, T).permute(0, 2, 3, 1)
        mixture = torch.view_as_complex(mixture.contiguous())

        mask = mask.view(B, n, -1, Fr, T)
        mask = mask.reshape(-1, 2, Fr, T).permute(0, 2, 3, 1)
        mask = torch.view_as_complex(mask.contiguous())

        x = mixture * mask

        stft_opts = {**self.stft_config, 'window': self.window.to(x.device)}
        x = torch.istft(x, **stft_opts)
        x = x.reshape(B, len(self.sources), self.audio_channels, -1)

        x = x[:, :, :, :-padding]

        if is_other_gpu:
            x = x.to(original_device)

        return x


# ----------------------------------------------------------------------------------------------- the variant


def claims_state_dict(keys) -> bool:
    """The installer's probe: SCNet heads plus the two tensors only the masked flavour has."""
    keys = set(keys)
    return all(marker in keys for marker in MARKERS) and HEADS <= {k.split(".")[0] for k in keys}


def detect(signals: V.Signals) -> bool:
    """The checkpoint decides: a plain SCNet has no ``pos_embed_f`` and no ``mask_layer``, so it
    stays on the legacy path. Without tensor names only the metadata's own kind claims it."""
    if signals.state_keys:
        return claims_state_dict(signals.state_keys)
    return signals.model_type == KIND


def build(config, device):
    section = V.config_section(config, "model")
    kwargs = V.network_kwargs(SCNetMasked, section)
    bad = V.unsupported_options(SCNetMasked, kwargs.keys())
    if bad:
        raise V.UnsupportedModelOptions(KIND, bad)
    return SCNetMasked(**kwargs)


V.register(V.ModelVariant(
    name="scnet_masked",
    family=FAMILY,
    label=LABEL,
    model_type=None,
    kind=KIND,
    detect=detect,
    build=build,
    priority=10,
    claims_state_dict=claims_state_dict,
))
