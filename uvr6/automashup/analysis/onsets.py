"""Onset strength envelope from band-wise log-magnitude spectral flux.

Deterministic, classical technique: half-wave rectified frame-to-frame
increase of log power, summed across frequency bands, lightly smoothed and
locally mean-subtracted for robust peaks on both percussive and softer
material.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from ..audio import dsp


def onset_envelope(y: np.ndarray, sr: int, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    """Return non-negative onset strength per STFT frame."""
    mag = np.abs(dsp.stft(y, n_fft, hop))
    logmag = np.log1p(1000.0 * mag)
    flux = np.diff(logmag, axis=1)
    flux = np.maximum(flux, 0.0)
    env = flux.sum(axis=0)
    env = np.concatenate([[0.0], env]).astype(np.float32)
    # Local mean subtraction removes slow loudness trends
    local_mean = uniform_filter1d(env, size=max(3, int(round(sr / hop))))  # ~1 s
    env = np.maximum(env - local_mean, 0.0)
    # Light smoothing to merge double-triggers
    env = uniform_filter1d(env, size=3)
    m = env.max()
    return (env / m).astype(np.float32) if m > 0 else env


def onset_peaks(env: np.ndarray, sr: int, hop: int,
                min_separation_s: float = 0.05) -> np.ndarray:
    """Frame indices of onset peaks (local maxima above adaptive threshold)."""
    if env.size == 0:
        return np.zeros(0, dtype=int)
    size = max(1, int(round(min_separation_s * sr / hop)) * 2 + 1)
    localmax = env == maximum_filter1d(env, size=size)
    thresh = 0.1 + 0.5 * uniform_filter1d(env, size=size * 4)
    return np.nonzero(localmax & (env > thresh))[0]


def onset_density_per_beat(env: np.ndarray, sr: int, hop: int,
                           beat_times: list[float]) -> np.ndarray:
    """Mean onset strength within each beat interval (per-beat rhythm density)."""
    if not beat_times:
        return np.zeros(0, dtype=np.float32)
    frames = np.round(np.asarray(beat_times) * sr / hop).astype(int)
    frames = np.clip(frames, 0, max(0, len(env) - 1))
    out = np.zeros(len(beat_times), dtype=np.float32)
    for i in range(len(frames)):
        a = frames[i]
        b = frames[i + 1] if i + 1 < len(frames) else min(len(env), a + int(sr / hop))
        if b > a:
            out[i] = float(env[a:b].mean())
    m = out.max()
    return out / m if m > 0 else out
