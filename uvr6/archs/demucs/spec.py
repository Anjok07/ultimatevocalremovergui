# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Conveniance wrapper to perform STFT and iSTFT"""

import torch as th

from uvr6.archs.device_ops import cpu_for

# The STFT windows depend only on their size, the device and the dtype, and every chunk of a
# track asks for the same ones: a few are kept instead of being rebuilt and, on a GPU, uploaded
# with a blocking copy twice per chunk forward. th.stft and th.istft only read the window.
WINDOW_CACHE_SIZE = 8
_windows: dict = {}


def hann_window_like(n: int, like: th.Tensor) -> th.Tensor:
    """th.hann_window(n).to(like), built once per (size, device, dtype)."""
    key = (n, like.device, like.dtype)
    window = _windows.get(key)
    if window is None:
        window = th.hann_window(n).to(like)
        if len(_windows) >= WINDOW_CACHE_SIZE:
            del _windows[next(iter(_windows))]
        _windows[key] = window
    return window


def spectro(x, n_fft=512, hop_length=None, pad=0):
    *other, length = x.shape
    x = x.reshape(-1, length)

    # UVR5 ran the STFT on the CPU for every device that was not CUDA. UVR6
    # asks the device whether it can run it (uvr6.inference.capabilities).
    # When it cannot, z stays on the CPU exactly as before and the callers
    # bring the magnitude back to the device.
    is_other_gpu = cpu_for(x.device, "stft", "complex")

    if is_other_gpu:
        x = x.cpu()
    z = th.stft(x,
                n_fft * (1 + pad),
                hop_length or n_fft // 4,
                window=hann_window_like(n_fft, x),
                win_length=n_fft,
                normalized=True,
                center=True,
                return_complex=True,
                pad_mode='reflect')
    _, freqs, frame = z.shape
    return z.view(*other, freqs, frame)


def ispectro(z, hop_length=None, length=None, pad=0):
    *other, freqs, frames = z.shape
    n_fft = 2 * freqs - 2
    z = z.view(-1, freqs, frames)
    win_length = n_fft // (1 + pad)

    is_other_gpu = cpu_for(z.device, "istft")

    if is_other_gpu:
        z = z.cpu()
    x = th.istft(z,
                 n_fft,
                 hop_length,
                 window=hann_window_like(win_length, z.real),
                 win_length=win_length,
                 normalized=True,
                 length=length,
                 center=True)
    _, length = x.shape
    return x.view(*other, length)
