"""asteroid-filterbanks 0.4.0 ``TorchSTFTFB`` with its ``Encoder`` and ``Decoder``, as MedleyVox builds
them (``make_enc_dec("torch_stft", n_filters=nfft, kernel_size=nfft, stride=nhop)``): a square root
Hann window, centered frames with reflect padding, the scale corrections that make the pair equal
``torch.stft`` and ``torch.istft``, and the squared window overlap add division on synthesis."""
from __future__ import annotations

import warnings

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def stft_filters(n_filters: int, kernel_size: int, stride: int) -> tuple:
    """The (filters, window) buffers of ``STFTFB`` for the default square root Hann window."""
    window = np.hanning(kernel_size + 1)[:-1] ** 0.5
    filters = np.fft.fft(np.eye(n_filters))
    filters /= 0.5 * np.sqrt(kernel_size * n_filters / stride)
    cutoff = int(n_filters / 2 + 1)
    lpad = int((n_filters - kernel_size) // 2)
    rpad = int(n_filters - kernel_size - lpad)
    indexes = list(range(lpad, n_filters - rpad))
    filters = np.vstack([np.real(filters[:cutoff, indexes]), np.imag(filters[:cutoff, indexes])])
    filters[0, :] /= np.sqrt(2)
    filters[n_filters // 2, :] /= np.sqrt(2)
    filters = torch.from_numpy(filters * window).unsqueeze(1).float()
    return filters, torch.from_numpy(window).float()


class TorchSTFTFB(nn.Module):
    """The filterbank: ``_filters`` and ``torch_window`` are buffers, as in the checkpoints."""

    def __init__(self, n_filters: int, kernel_size: int, stride: int, sample_rate: float = 8000.0,
                 center: bool = True, pad_mode: str = "reflect"):
        super().__init__()
        if n_filters != kernel_size:
            raise NotImplementedError("TorchSTFTFB needs n_filters == kernel_size")
        if n_filters % 2 != 0:
            raise ValueError(f"n_filters must be even, got {n_filters}")
        self.n_filters = n_filters
        self.kernel_size = kernel_size
        self.stride = stride if stride else kernel_size // 2
        self.sample_rate = sample_rate
        self.center = center
        self.pad_mode = pad_mode
        self.cutoff = int(n_filters / 2 + 1)
        self.n_feats_out = 2 * self.cutoff
        filters, window = stft_filters(n_filters, kernel_size, self.stride)
        self.register_buffer("_filters", filters)
        self.register_buffer("torch_window", window)

    def filters(self):
        return self._filters

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        # asteroid: the window is a convenience, a checkpoint without it is complete
        for key in [k for k in missing_keys if k.endswith("torch_window")]:
            missing_keys.remove(key)

    # --- analysis ----------------------------------------------------------------------------------
    def pre_analysis(self, wav):
        if not self.center:
            return wav
        pad_shape = (self.kernel_size // 2, self.kernel_size // 2)
        return pad_all_shapes(wav, pad_shape, self.pad_mode)

    def post_analysis(self, spec):
        spec = _restore_freqs_an(spec, self.n_filters)
        return spec * 0.5 * (self.kernel_size * self.n_filters / self.stride) ** 0.5

    # --- synthesis ---------------------------------------------------------------------------------
    def pre_synthesis(self, spec):
        spec = spec.clone()
        spec = _restore_freqs_syn(spec, self.n_filters)
        return spec / ((self.stride * self.n_filters / self.kernel_size) ** 0.5)

    def post_synthesis(self, wav):
        return ola_with_wdiv(wav, self.torch_window, self.kernel_size, self.stride, self.center)


def _restore_freqs_an(spec, n_filters: int):
    spec[..., 0, :] *= 2 ** 0.5
    spec[..., n_filters // 2, :] *= 2 ** 0.5
    return spec


def _restore_freqs_syn(spec, n_filters: int):
    spec[..., 0, :] /= 2 ** 0.5
    spec[..., n_filters // 2, :] /= 2 ** 0.5
    return spec


def ola_with_wdiv(wav, window, kernel_size: int, stride: int, center: bool = True):
    n_frame = 1 + (wav.shape[-1] - kernel_size) // stride
    wsq_ola = square_ola(window, kernel_size, stride, n_frame)
    view_shape = [1 for _ in wav.shape[:-1]] + [-1]
    wsq_ola = wsq_ola.view(view_shape)
    start = kernel_size // 2 if center else 0
    wav = wav[..., start:]
    wsq_ola = wsq_ola[..., start:].expand_as(wav)
    min_mask = wsq_ola.abs() < 1e-11
    if min_mask.any():
        warnings.warn(f"Minimum NOLA should be above 1e-11, Found {wsq_ola.abs().min()}. Dividing only where possible.",
                      RuntimeWarning)
    wav[~min_mask] = wav[~min_mask] / wsq_ola[~min_mask]
    return wav


def square_ola(window, kernel_size: int, stride: int, n_frame: int):
    window_sq = window.pow(2).view(1, -1, 1).repeat(1, 1, n_frame)
    return F.fold(window_sq, (1, (n_frame - 1) * stride + kernel_size), (1, kernel_size), stride=(1, stride)).squeeze(2)


def pad_all_shapes(x, pad_shape, mode: str = "reflect"):
    if x.ndim == 1:
        return F.pad(x[None, None], pad=pad_shape, mode=mode).squeeze(0).squeeze(0)
    if x.ndim == 2:
        return F.pad(x[None], pad=pad_shape, mode=mode).squeeze(0)
    if x.ndim == 3:
        return F.pad(x, pad=pad_shape, mode=mode)
    pad_shape = (pad_shape[0],) + (0,) * (x.ndim - 1)
    return F.pad(x, pad=pad_shape, mode=mode)


class Encoder(nn.Module):
    """asteroid ``Encoder`` (not a pseudo inverse, ``as_conv1d``)."""

    def __init__(self, filterbank: TorchSTFTFB, padding: int = 0):
        super().__init__()
        self.filterbank = filterbank
        self.stride = filterbank.stride
        self.n_feats_out = filterbank.n_feats_out
        self.padding = padding

    def forward(self, waveform):
        filters = self.filterbank.filters()
        waveform = self.filterbank.pre_analysis(waveform)
        spec = multishape_conv1d(waveform, filters, self.stride, self.padding)
        return self.filterbank.post_analysis(spec)


def multishape_conv1d(waveform, filters, stride: int, padding: int = 0):
    if waveform.ndim == 1:
        return F.conv1d(waveform[None, None], filters, stride=stride, padding=padding).squeeze()
    if waveform.ndim == 2:
        return F.conv1d(waveform.unsqueeze(1), filters, stride=stride, padding=padding)
    if waveform.ndim == 3:
        batch, channels, _time_len = waveform.shape
        if channels == 1:
            return F.conv1d(waveform, filters, stride=stride, padding=padding)
        return batch_packed_1d_conv(waveform, filters, stride, padding)
    return batch_packed_1d_conv(waveform, filters, stride, padding)


def batch_packed_1d_conv(inp, filters, stride: int = 1, padding: int = 0):
    batched_conv = F.conv1d(inp.view(-1, 1, inp.shape[-1]), filters, stride=stride, padding=padding)
    output_shape = inp.shape[:-1] + batched_conv.shape[-2:]
    return batched_conv.view(output_shape)


class Decoder(nn.Module):
    """asteroid ``Decoder`` (not a pseudo inverse)."""

    def __init__(self, filterbank: TorchSTFTFB, padding: int = 0, output_padding: int = 0):
        super().__init__()
        self.filterbank = filterbank
        self.stride = filterbank.stride
        self.padding = padding
        self.output_padding = output_padding

    def forward(self, spec, length=None):
        filters = self.filterbank.filters()
        spec = self.filterbank.pre_synthesis(spec)
        wav = multishape_conv_transpose1d(spec, filters, self.stride, self.padding, self.output_padding)
        wav = self.filterbank.post_synthesis(wav)
        if length is not None:
            length = min(length, wav.shape[-1])
            return wav[..., :length]
        return wav


def multishape_conv_transpose1d(spec, filters, stride: int = 1, padding: int = 0, output_padding: int = 0):
    if spec.ndim == 2:
        return F.conv_transpose1d(spec.unsqueeze(0), filters, stride=stride, padding=padding, output_padding=output_padding).squeeze()
    if spec.ndim == 3:
        return F.conv_transpose1d(spec, filters, stride=stride, padding=padding, output_padding=output_padding)
    view_as = (-1,) + spec.shape[-2:]
    out = F.conv_transpose1d(spec.reshape(view_as), filters, stride=stride, padding=padding, output_padding=output_padding)
    return out.view(spec.shape[:-2] + (-1,))


def make_enc_dec(n_filters: int, kernel_size: int, stride: int, sample_rate: float) -> tuple:
    """``make_enc_dec("torch_stft", ...)`` without a pseudo inverse: two filterbanks of the same
    arguments (asteroid builds the encoder's and the decoder's separately, each with its buffers)."""
    enc = Encoder(TorchSTFTFB(n_filters, kernel_size, stride, sample_rate))
    dec = Decoder(TorchSTFTFB(n_filters, kernel_size, stride, sample_rate))
    return enc, dec
