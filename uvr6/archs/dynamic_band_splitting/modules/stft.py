"""STFT helpers shared by the band-split models.

Vendored for UVR6 from ``models/dynamic_band_splitting/modules/stft.py`` of Music-Source-Separation-Training
by Roman Solovyev (ZFTurbo), https://github.com/ZFTurbo/Music-Source-Separation-Training, commit
10b47380c0941226a7f1d5ba0cda63957429b7c2, MIT License (Copyright (c) 2024 Roman Solovyev (ZFTurbo)).
MSST adapted the networks from Dynamic Band Splitting by JusperLee (Apache License 2.0),
https://github.com/JusperLee/Dynamic-Band-Splitting (paper: arXiv 2610.14993). The MSST files
carry no separate licence notice for the upstream repository.

Changes for UVR6, none of them in the math: the STFT and the iSTFT take the CPU detour
(``uvr6.archs.device_ops.cpu_for``) on a device that cannot run them, and the complex spectrum then stays
on the CPU. Parameter and buffer names are the
reference's, so published state dicts load strictly.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from einops import rearrange

from uvr6.archs.device_ops import cpu_for


class STFT(nn.Module):
    """Multichannel STFT / iSTFT with a Hann window.

    ``forward`` maps audio ``[B, C, T]`` to a complex spectrum ``[B, C, F, frames]``,
    ``inverse`` maps ``[B, N, C, F, frames]`` back to ``[B, N, C, T]``.
    """

    def __init__(self, n_fft: int = 2048, hop_length: int = 512, win_length: int | None = None,
                 normalized: bool = False):
        super().__init__()
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.win_length = int(win_length or n_fft)
        self.normalized = bool(normalized)
        self.num_freqs = self.n_fft // 2 + 1

    def _kwargs(self, device) -> dict:
        return dict(n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length,
                    normalized=self.normalized, window=torch.hann_window(self.win_length, device=device))

    def forward(self, audio: Tensor) -> Tensor:
        channels = audio.shape[1]
        if cpu_for(audio.device, "stft", "complex"):
            # UVR6: the spectrum is made, and stays, on the CPU for such a device
            audio = audio.cpu()
        spec = torch.stft(rearrange(audio, "b c t -> (b c) t"), return_complex=True, **self._kwargs(audio.device))
        return rearrange(spec, "(b c) f t -> b c f t", c=channels)

    def inverse(self, spec: Tensor, length: int) -> Tensor:
        lead = spec.shape[:-2]
        if spec.device.type != "cpu" and cpu_for(spec.device, "complex", "istft"):
            spec = spec.cpu()
        audio = torch.istft(spec.reshape(-1, *spec.shape[-2:]), length=length, return_complex=False,
                            **self._kwargs(spec.device))
        return audio.reshape(*lead, length)


def multi_resolution_stft_loss(estimate: Tensor, target: Tensor, window_sizes, hop_length: int,
                               n_fft_floor: int) -> Tensor:
    """Sum of complex-STFT L1 distances over several window sizes (MSST recipe)."""
    estimate = rearrange(estimate, "... t -> (...) t")
    target = rearrange(target, "... t -> (...) t")
    losses = []
    for window in window_sizes:
        if window <= 1 or window > estimate.shape[-1]:
            continue
        kwargs = dict(n_fft=max(window, n_fft_floor), hop_length=hop_length, win_length=window,
                      window=torch.hann_window(window, device=estimate.device), return_complex=True)
        losses.append(F.l1_loss(torch.stft(estimate, **kwargs), torch.stft(target, **kwargs)))
    return torch.stack(losses).sum() if losses else estimate.new_zeros(())
