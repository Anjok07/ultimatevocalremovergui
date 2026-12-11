"""The amplitude compressed complex STFT of ``universr/utils/spectral_ops.py``: a centred torch STFT
with a window from ``torch.signal.windows`` (``hann`` there is the symmetric window, the default of
that module, not ``torch.hann_window``'s periodic one), a small real epsilon added before the
magnitude is raised to ``alpha`` with the phase kept, then a scale ``beta``. The inverse undoes
the scale, raises the magnitude to ``1/alpha`` and runs ``torch.istft`` with no length argument,
as the original's ``invert`` does at inference (the output is a whole number of hops long).
"""
from __future__ import annotations

import math

import torch
from torch import nn

TRANSFORM_KEYS = ("window_fn", "n_fft", "sampling_rate", "alpha", "beta", "comp_eps", "hop_length", "n_hops", "learnable_window")


def make_window(window_fn: str, n_fft: int) -> torch.Tensor:
    """``getattr(torch.signal.windows, window_fn)(n_fft)``: the original's window, its defaults."""
    try:
        fn = getattr(torch.signal.windows, window_fn)
    except AttributeError:
        raise ValueError(f"torch.signal.windows has no window named {window_fn}") from None
    return fn(int(n_fft))


class ComplexSTFT(nn.Module):
    def __init__(self, window_fn: str, n_fft: int, sampling_rate: int, hop_length: int | None = None,
                 n_hops: int | None = None, learnable_window: bool = False):
        super().__init__()
        if (hop_length is None) == (n_hops is None):
            raise ValueError("exactly one of hop_length and n_hops must be given")
        if hop_length is None:
            hop_length = int(math.ceil(n_fft / n_hops))
        self.register_buffer("window", make_window(window_fn, n_fft), persistent=False)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.sampling_rate = int(sampling_rate)
        self.center = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, C, T] to [B, C, F, T_frames] complex (or [B, T] to [B, F, T_frames])."""
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        spec = torch.stft(flat, n_fft=self.n_fft, hop_length=self.hop_length, window=self.window.to(x.device),
                          center=self.center, onesided=True, return_complex=True)
        return spec.reshape(*shape[:-1], *spec.shape[-2:])

    def invert(self, spec: torch.Tensor, orig_length: int | None = None) -> torch.Tensor:
        """[B, C, F, T_frames] to [B, C, T] (or [B, F, T_frames] to [B, T])."""
        shape = spec.shape
        flat = spec.reshape(-1, shape[-2], shape[-1])
        x = torch.istft(flat, n_fft=self.n_fft, hop_length=self.hop_length, window=self.window.to(spec.device),
                        center=self.center, onesided=True, return_complex=False, length=orig_length)
        return x.reshape(*shape[:-2], x.shape[-1])


class CompressAmplitudesAndScale(nn.Module):
    def __init__(self, compression_exponent: float, scale_factor: float, comp_eps: float):
        super().__init__()
        self.compression_exponent = compression_exponent
        self.scale_factor = scale_factor
        self.comp_eps = comp_eps

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        alpha, beta = self.compression_exponent, self.scale_factor
        if alpha != 1:
            spec = spec + self.comp_eps
            spec = spec.abs() ** alpha * torch.exp(1j * spec.angle())
        return spec * beta

    def invert(self, spec: torch.Tensor) -> torch.Tensor:
        alpha, beta = self.compression_exponent, self.scale_factor
        spec = spec / beta
        if alpha != 1:
            spec = spec.abs() ** (1 / alpha) * torch.exp(1j * spec.angle())
        return spec


class AmplitudeCompressedComplexSTFT(nn.Module):
    """``AmplitudeCompressedComplexSTFT(**config["transform"])``."""

    def __init__(self, window_fn: str, n_fft: int, sampling_rate: int, alpha: float, beta: float, comp_eps: float,
                 hop_length: int | None = None, n_hops: int | None = None, learnable_window: bool = False):
        super().__init__()
        self.complex_stft = ComplexSTFT(window_fn, n_fft, sampling_rate, hop_length=hop_length, n_hops=n_hops,
                                        learnable_window=learnable_window)
        self.compress = CompressAmplitudesAndScale(compression_exponent=alpha, scale_factor=beta, comp_eps=comp_eps)

    @property
    def n_fft(self) -> int:
        return self.complex_stft.n_fft

    @property
    def hop_length(self) -> int:
        return self.complex_stft.hop_length

    @property
    def sampling_rate(self) -> int:
        return self.complex_stft.sampling_rate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.compress(self.complex_stft(x))

    def invert(self, spec: torch.Tensor, orig_length: int | None = None) -> torch.Tensor:
        return self.complex_stft.invert(self.compress.invert(spec), orig_length=orig_length)


def build_transform(transform_config: dict) -> AmplitudeCompressedComplexSTFT:
    unknown = sorted(set(transform_config) - set(TRANSFORM_KEYS))
    if unknown:
        raise ValueError(f"the transform section has keys UniverSR does not take: {', '.join(unknown)}")
    return AmplitudeCompressedComplexSTFT(**transform_config)
