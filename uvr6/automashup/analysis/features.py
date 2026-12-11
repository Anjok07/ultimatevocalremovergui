"""Per-frame and beat-synchronous descriptors: energy, brightness, texture."""
from __future__ import annotations

from typing import List

import numpy as np

from ..audio import dsp
from ..models.core import BeatGrid


def frame_features(y: np.ndarray, sr: int, n_fft: int = 2048, hop: int = 512):
    """Return dict of per-frame features computed from one STFT pass."""
    mag = np.abs(dsp.stft(y, n_fft, hop))
    centroid, bandwidth = dsp.spectral_centroid_bandwidth(mag, sr, n_fft)
    energy = np.sqrt(np.mean(mag ** 2, axis=0))
    return {
        "magnitude": mag,
        "centroid": centroid,
        "bandwidth": bandwidth,
        "energy": energy.astype(np.float32),
    }


def beat_sync(values: np.ndarray, sr: int, hop: int, beat_times: List[float],
              agg=np.mean) -> np.ndarray:
    """Aggregate a per-frame series (1D or 2D [dims, frames]) per beat interval."""
    if not beat_times:
        return np.zeros(0, dtype=np.float32)
    arr = np.atleast_2d(values)
    n_frames = arr.shape[1]
    frames = np.round(np.asarray(beat_times) * sr / hop).astype(int)
    frames = np.clip(frames, 0, max(0, n_frames - 1))
    out = np.zeros((arr.shape[0], len(beat_times)), dtype=np.float32)
    for i in range(len(frames)):
        a = frames[i]
        b = frames[i + 1] if i + 1 < len(frames) else n_frames
        b = max(b, a + 1)
        out[:, i] = agg(arr[:, a:b], axis=1)
    return out[0] if values.ndim == 1 else out


def normalize_curve(x: np.ndarray) -> np.ndarray:
    """Scale to 0..1 by max (keeps relative dynamics)."""
    x = np.asarray(x, dtype=np.float32)
    m = float(x.max()) if x.size else 0.0
    return x / m if m > 1e-9 else x


def energy_similarity(ea: np.ndarray, eb: np.ndarray) -> float:
    """Similarity (0..1) of two energy trajectories, resampled to equal length."""
    ea, eb = np.asarray(ea, np.float64), np.asarray(eb, np.float64)
    if ea.size < 2 or eb.size < 2:
        return 0.5
    n = 32
    ai = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, ea.size), ea)
    bi = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, eb.size), eb)
    # Compare both mean level and shape
    level = 1.0 - min(1.0, abs(ai.mean() - bi.mean()))
    ac, bc = ai - ai.mean(), bi - bi.mean()
    denom = np.sqrt((ac * ac).sum() * (bc * bc).sum())
    shape = 0.5 + 0.5 * float((ac * bc).sum() / denom) if denom > 1e-12 else 0.5
    return float(np.clip(0.6 * level + 0.4 * shape, 0.0, 1.0))


def bar_windows(grid: BeatGrid, bars: int) -> List[tuple[float, float]]:
    """(start, end) time windows of ``bars`` bars, hopped by half a window."""
    dbs = grid.downbeats()
    out: List[tuple[float, float]] = []
    hop = max(1, bars // 2)
    for i in range(0, len(dbs) - bars, hop):
        out.append((dbs[i], dbs[i + bars]))
    return out
