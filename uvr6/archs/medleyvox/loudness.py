"""The loudness normalisation of MedleyVox's inference: pyloudnorm's BS.1770-4 meter (K weighting
as two RBJ biquads, 400 ms blocks at 75 percent overlap, the -70 LUFS absolute and -10 LU relative
gates) and the repository's ``loudnorm`` / ``db2linear``. numpy and scipy only, the same arithmetic
in the same order as pyloudnorm 0.2.0 so the gain matches to floating point rounding."""
from __future__ import annotations

import numpy as np
from scipy import signal

TARGET_LUFS = -24.0        # svs/inference.py normalises the mixture to -24 LUFS


def _biquad(G: float, Q: float, fc: float, rate: float, kind: str) -> tuple:
    """pyloudnorm.IIRfilter.generate_coefficients for the two K weighting stages."""
    A = 10 ** (G / 40.0)
    w0 = 2.0 * np.pi * (fc / rate)
    alpha = np.sin(w0) / (2.0 * Q)
    if kind == "high_shelf":
        b0 = A * ((A + 1) + (A - 1) * np.cos(w0) + 2 * np.sqrt(A) * alpha)
        b1 = -2 * A * ((A - 1) + (A + 1) * np.cos(w0))
        b2 = A * ((A + 1) + (A - 1) * np.cos(w0) - 2 * np.sqrt(A) * alpha)
        a0 = (A + 1) - (A - 1) * np.cos(w0) + 2 * np.sqrt(A) * alpha
        a1 = 2 * ((A - 1) - (A + 1) * np.cos(w0))
        a2 = (A + 1) - (A - 1) * np.cos(w0) - 2 * np.sqrt(A) * alpha
    elif kind == "high_pass":
        b0 = (1 + np.cos(w0)) / 2
        b1 = -(1 + np.cos(w0))
        b2 = (1 + np.cos(w0)) / 2
        a0 = 1 + alpha
        a1 = -2 * np.cos(w0)
        a2 = 1 - alpha
    else:
        raise ValueError(kind)
    return np.array([b0, b1, b2]) / a0, np.array([a0, a1, a2]) / a0


def k_weighting(rate: float) -> list:
    return [_biquad(4.0, 1 / np.sqrt(2), 1500.0, rate, "high_shelf"), _biquad(0.0, 0.5, 38.0, rate, "high_pass")]


def integrated_loudness(audio: np.ndarray, rate: int, block_size: float = 0.400, overlap: float = 0.75) -> float:
    """pyloudnorm ``Meter(rate).integrated_loudness`` for ``(samples,)`` or ``(samples, channels)``
    data (up to five channels, the BS.1770 channel gains). -inf for a silent or too short signal."""
    # the input's own dtype is kept, as pyloudnorm keeps it (a float32 signal is filtered and
    # squared in float32 there), so the gain comes out the same to the last bit
    data = np.array(audio, copy=True)
    if data.ndim == 1:
        data = np.reshape(data, (data.shape[0], 1))
    num_channels, num_samples = data.shape[1], data.shape[0]
    if num_samples < block_size * rate:
        raise ValueError("Audio must have length greater than the block size")
    for b, a in k_weighting(rate):
        for ch in range(num_channels):
            data[:, ch] = signal.lfilter(b, a, data[:, ch])
    gains = [1.0, 1.0, 1.0, 1.41, 1.41]
    T_g = block_size
    gamma_a = -70.0
    step = 1.0 - overlap
    T = num_samples / rate
    num_blocks = int(np.round(((T - T_g) / (T_g * step))) + 1)
    z = np.zeros((num_channels, num_blocks))
    for i in range(num_channels):
        for j in range(num_blocks):
            lo = int(T_g * (j * step) * rate)
            hi = int(T_g * (j * step + 1) * rate)
            z[i, j] = (1.0 / (T_g * rate)) * np.sum(np.square(data[lo:hi, i]))
    with np.errstate(divide="ignore", invalid="ignore"):
        loud = [-0.691 + 10.0 * np.log10(np.sum([gains[i] * z[i, j] for i in range(num_channels)])) for j in range(num_blocks)]
        gated = [j for j, l_j in enumerate(loud) if l_j >= gamma_a]
        z_avg = [np.mean([z[i, j] for j in gated]) for i in range(num_channels)]
        gamma_r = -0.691 + 10.0 * np.log10(np.sum([gains[i] * z_avg[i] for i in range(num_channels)])) - 10.0
        gated = [j for j, l_j in enumerate(loud) if (l_j > gamma_r and l_j > gamma_a)]
        z_avg = np.nan_to_num(np.array([np.mean([z[i, j] for j in gated]) for i in range(num_channels)]))
        lufs = -0.691 + 10.0 * np.log10(np.sum([gains[i] * z_avg[i] for i in range(num_channels)]))
    return float(lufs)


def db2linear(x: float, eps: float = 1e-5, scale: float = 20) -> float:
    """svs.utils.loudness_utils.db2linear: a gain in dB as a factor, less a small epsilon."""
    return 10 ** (x / scale) - eps


def loudnorm(audio: np.ndarray, target_lufs: float, rate: int) -> tuple:
    """svs.utils.loudness_utils.loudnorm: the audio scaled to the target and the gain applied in dB
    (0 for a signal whose loudness is -inf)."""
    lufs = integrated_loudness(audio, rate)
    if np.isinf(lufs):
        return audio, 0.0
    adjusted_gain = target_lufs - lufs
    # pyloudnorm hands the reference a numpy float64 loudness, so its float32 audio times the
    # float64 gain is a float64 product (NumPy 2 scalar promotion). Reproduce that exactly: the
    # caller rounds to float32 once, as torch.as_tensor(dtype=float32) does in the reference.
    return np.asarray(audio, dtype=np.float64) * db2linear(adjusted_gain), adjusted_gain
