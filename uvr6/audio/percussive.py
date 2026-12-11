"""A song with its drums thinned, without a model (AutoMashup's Remix Drums fallback).

Harmonic and percussive separation by median filtering (Fitzgerald 2010): in the spectrogram, sustained
notes are smooth along time, drum hits are smooth along frequency. A soft mask keeps what is more
harmonic than percussive. It is used only when no 4 stem model is installed, so some drum sound stays.
numpy and scipy only.
"""
from __future__ import annotations

import numpy as np

FRAME = 4096
HOP = 1024
TIME_SPAN = 17          # frames: how long a sound must last to count as a note
FREQ_SPAN = 17          # bins: how wide a sound must be to count as a hit
POWER = 2.0             # the soft mask's sharpness


def without_drums(samples: np.ndarray, sample_rate: int, check=None) -> np.ndarray:
    """``samples`` ((n, channels) float32) with the percussive part taken out, the same shape."""
    from scipy.ndimage import median_filter
    from scipy.signal import istft, stft

    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    n = x.shape[0]
    if n < FRAME:
        return x.copy()
    out = np.empty_like(x)
    for ch in range(x.shape[1]):
        if check is not None:
            check()
        _f, _t, spec = stft(x[:, ch], fs=sample_rate, nperseg=FRAME, noverlap=FRAME - HOP, window="hann")
        mag = np.abs(spec)
        harmonic = median_filter(mag, size=(1, TIME_SPAN), mode="reflect")
        if check is not None:
            check()
        percussive = median_filter(mag, size=(FREQ_SPAN, 1), mode="reflect")
        h, p = harmonic ** POWER, percussive ** POWER
        mask = h / np.maximum(h + p, 1e-12)
        _t2, y = istft(spec * mask, fs=sample_rate, nperseg=FRAME, noverlap=FRAME - HOP, window="hann")
        y = y[:n]
        if y.shape[0] < n:
            y = np.pad(y, (0, n - y.shape[0]))
        out[:, ch] = y.astype(np.float32)
    return out
