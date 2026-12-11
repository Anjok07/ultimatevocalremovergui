"""Filtering used in transitions: static filters, time-varying sweeps, limiter.

Time-varying filters are approximated block-wise: the cutoff is interpolated
per short block, filter state (zi) carries across blocks for continuity, and
tiny inter-block crossfades keep artifacts inaudible.  Simple, robust,
deterministic.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

_BLOCK = 2048


def _butter_sos(kind: str, cutoff: float, sr: int, order: int = 2):
    nyq = sr * 0.5
    c = float(np.clip(cutoff, 20.0, nyq * 0.95))
    return signal.butter(order, c / nyq, btype=kind, output="sos")


def highpass(x: np.ndarray, sr: int, cutoff: float, order: int = 2) -> np.ndarray:
    sos = _butter_sos("highpass", cutoff, sr, order)
    return signal.sosfilt(sos, x, axis=0).astype(np.float32)


def lowpass(x: np.ndarray, sr: int, cutoff: float, order: int = 2) -> np.ndarray:
    sos = _butter_sos("lowpass", cutoff, sr, order)
    return signal.sosfilt(sos, x, axis=0).astype(np.float32)


def sweep(x: np.ndarray, sr: int, kind: str,
          cutoff_from: float, cutoff_to: float) -> np.ndarray:
    """Apply a filter whose cutoff glides log-linearly across the buffer.

    kind: 'highpass' or 'lowpass'.  Works on (n,) or (n, ch).
    """
    x = np.asarray(x, dtype=np.float32)
    n = x.shape[0]
    if n == 0:
        return x
    out = np.empty_like(x)
    n_blocks = max(1, int(np.ceil(n / _BLOCK)))
    log_from, log_to = np.log(cutoff_from), np.log(cutoff_to)

    zi = None
    prev_tail = None
    xfade = 64
    for bi in range(n_blocks):
        a, b = bi * _BLOCK, min(n, (bi + 1) * _BLOCK)
        frac = (bi + 0.5) / n_blocks
        cutoff = float(np.exp(log_from + (log_to - log_from) * frac))
        sos = _butter_sos(kind, cutoff, sr)
        if zi is None:
            zi0 = signal.sosfilt_zi(sos)
            if x.ndim == 2:
                zi = np.repeat(zi0[:, :, None], x.shape[1], axis=2) * x[0]
            else:
                zi = zi0 * x[0]
        yblk, zi = signal.sosfilt(sos, x[a:b], axis=0, zi=zi)
        yblk = yblk.astype(np.float32)
        # Tiny crossfade with the previous block's tail re-filtered edge
        if prev_tail is not None and yblk.shape[0] >= xfade:
            ramp = np.linspace(0, 1, xfade, dtype=np.float32)
            r = ramp.reshape(-1, 1) if x.ndim == 2 else ramp
            yblk[:xfade] = yblk[:xfade] * r + prev_tail * (1 - r)
        out[a:b] = yblk
        prev_tail = yblk[-xfade:].copy() if yblk.shape[0] >= xfade else None
        if prev_tail is not None and b < n:
            prev_tail = out[b - xfade:b].copy()
    return out


def soft_limiter(x: np.ndarray, ceiling: float = 0.98) -> np.ndarray:
    """Transparent below the ceiling; tanh-shaped soft clip above it."""
    x = np.asarray(x, dtype=np.float32)
    over = np.abs(x) > ceiling
    if not over.any():
        return x
    out = x.copy()
    excess = out[over]
    out[over] = np.sign(excess) * (ceiling + (1.0 - ceiling)
                                   * np.tanh((np.abs(excess) - ceiling) / (1.0 - ceiling)))
    return out


def prevent_clipping(x: np.ndarray, target_peak_dbfs: float = -1.0,
                     normalize: bool = True) -> np.ndarray:
    """Final safety chain: optional peak normalize, then soft limit, hard clip."""
    x = np.asarray(x, dtype=np.float32)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    target = 10.0 ** (target_peak_dbfs / 20.0)
    if peak > 1e-9:
        if normalize:
            x = x * (target / peak)
        elif peak > target:
            x = x * (target / peak)  # only reduce, never boost
    x = soft_limiter(x, ceiling=min(0.995, target + 0.02))
    return np.clip(x, -1.0, 1.0)
