"""Core DSP helpers built on numpy/scipy only."""
from __future__ import annotations

from fractions import Fraction
from typing import Tuple

import numpy as np
from scipy import signal


def to_mono(x: np.ndarray) -> np.ndarray:
    """(n, ch) or (n,) -> (n,) mono float32."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        return x
    return x.mean(axis=1).astype(np.float32)


def resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """Polyphase resampling. Works on (n,) or (n, ch)."""
    if sr_from == sr_to:
        return np.asarray(x, dtype=np.float32)
    frac = Fraction(sr_to, sr_from).limit_denominator(1000)
    y = signal.resample_poly(x, frac.numerator, frac.denominator, axis=0)
    return y.astype(np.float32)


def rate_change(x: np.ndarray, rate: float) -> np.ndarray:
    """Change playback rate via pure resampling: tempo scales by ``rate`` and
    pitch shifts by ``12*log2(rate)`` semitones together, artifact-free, the
    vinyl/varispeed way. Works on (n,) or (n, ch)."""
    if abs(rate - 1.0) < 1e-6:
        return np.asarray(x, dtype=np.float32)
    if rate <= 0:
        raise ValueError("rate must be positive")
    frac = Fraction(rate).limit_denominator(2000)
    y = signal.resample_poly(x, frac.denominator, frac.numerator, axis=0)
    return y.astype(np.float32)


def peak_normalize(x: np.ndarray, peak_dbfs: float = -1.0) -> np.ndarray:
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak <= 1e-9:
        return x
    target = 10.0 ** (peak_dbfs / 20.0)
    return (x * (target / peak)).astype(np.float32)


def rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def rms_frames(y: np.ndarray, frame: int, hop: int) -> np.ndarray:
    """Frame-wise RMS of a mono signal."""
    if len(y) < frame:
        return np.array([rms(y)], dtype=np.float32)
    n = 1 + (len(y) - frame) // hop
    strides = np.lib.stride_tricks.as_strided(
        y, shape=(n, frame), strides=(y.strides[0] * hop, y.strides[0]))
    return np.sqrt(np.mean(np.square(strides, dtype=np.float64), axis=1)).astype(np.float32)


def stft(y: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """Complex STFT, shape (n_fft//2 + 1, n_frames). Hann window, centered."""
    y = np.asarray(y, dtype=np.float32)
    pad = n_fft // 2
    ypad = np.pad(y, (pad, pad), mode="reflect") if len(y) > pad else np.pad(y, (pad, pad))
    win = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + (len(ypad) - n_fft) // hop
    if n_frames < 1:
        return np.zeros((n_fft // 2 + 1, 0), dtype=np.complex64)
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = ypad[idx] * win[None, :]
    return np.fft.rfft(frames, axis=1).T.astype(np.complex64)


def istft(D: np.ndarray, n_fft: int, hop: int, length: int | None = None) -> np.ndarray:
    """Inverse STFT via windowed overlap-add (matches ``stft`` above)."""
    win = np.hanning(n_fft).astype(np.float32)
    n_frames = D.shape[1]
    out_len = n_fft + hop * (n_frames - 1)
    out = np.zeros(out_len, dtype=np.float64)
    wsum = np.zeros(out_len, dtype=np.float64)
    frames = np.fft.irfft(D.T, n=n_fft, axis=1).real
    for i in range(n_frames):
        s = i * hop
        out[s:s + n_fft] += frames[i] * win
        wsum[s:s + n_fft] += win ** 2
    out = out / np.maximum(wsum, 1e-8)
    pad = n_fft // 2
    out = out[pad:]
    if length is not None:
        out = out[:length] if len(out) >= length else np.pad(out, (0, length - len(out)))
    return out.astype(np.float32)


def spectral_centroid_bandwidth(mag: np.ndarray, sr: int, n_fft: int) -> Tuple[np.ndarray, np.ndarray]:
    """Per-frame spectral centroid and bandwidth from a magnitude spectrogram."""
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)[:, None]
    denom = np.maximum(mag.sum(axis=0, keepdims=True), 1e-9)
    centroid = (freqs * mag).sum(axis=0, keepdims=True) / denom
    bw = np.sqrt(((freqs - centroid) ** 2 * mag).sum(axis=0) / denom[0])
    return centroid[0].astype(np.float32), bw.astype(np.float32)


def find_zero_crossing(y: np.ndarray, index: int, search: int = 512) -> int:
    """Nearest zero crossing to ``index`` in mono signal (for click-free cuts)."""
    lo = max(1, index - search)
    hi = min(len(y) - 1, index + search)
    if hi <= lo:
        return int(np.clip(index, 0, max(0, len(y) - 1)))
    seg = y[lo:hi]
    signs = np.signbit(seg[:-1]) != np.signbit(seg[1:])
    zc = np.nonzero(signs)[0]
    if len(zc) == 0:
        return index
    best = zc[np.argmin(np.abs(zc + lo - index))]
    return int(best + lo)


def micro_fade(x: np.ndarray, sr: int, ms: float = 5.0, fade_in: bool = True, fade_out: bool = True) -> np.ndarray:
    """Apply tiny edge fades in-place-safe fashion to prevent clicks."""
    x = np.array(x, copy=True)
    n = min(int(sr * ms / 1000.0), x.shape[0] // 2)
    if n < 2:
        return x
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    shape = (n,) + (1,) * (x.ndim - 1)
    if fade_in:
        x[:n] *= ramp.reshape(shape)
    if fade_out:
        x[-n:] *= ramp[::-1].reshape(shape)
    return x


def remove_dc(x: np.ndarray) -> np.ndarray:
    return (x - np.mean(x, axis=0, keepdims=True)).astype(np.float32)


def trim_silence_bounds(y: np.ndarray, sr: int, threshold_db: float = -45.0,
                        frame_ms: float = 25.0) -> Tuple[int, int]:
    """Return (start, end) sample indices excluding leading/trailing silence."""
    mono = to_mono(y)
    frame = max(64, int(sr * frame_ms / 1000.0))
    hop = frame // 2
    env = rms_frames(mono, frame, hop)
    peak = float(env.max()) if env.size else 0.0
    if peak <= 1e-9:
        return 0, len(mono)
    thr = peak * (10.0 ** (threshold_db / 20.0))
    active = np.nonzero(env >= thr)[0]
    if len(active) == 0:
        return 0, len(mono)
    start = active[0] * hop
    end = min(len(mono), active[-1] * hop + frame)
    return int(start), int(end)
