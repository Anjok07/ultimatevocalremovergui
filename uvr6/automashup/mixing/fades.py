"""Fade curves and gain utilities."""
from __future__ import annotations

import numpy as np


def equal_power_curves(n: int) -> tuple[np.ndarray, np.ndarray]:
    """(fade_out, fade_in) curves such that out^2 + in^2 == 1 everywhere."""
    t = np.linspace(0.0, 1.0, max(n, 2), dtype=np.float32)
    fade_in = np.sin(0.5 * np.pi * t)
    fade_out = np.cos(0.5 * np.pi * t)
    return fade_out, fade_in


def linear_curves(n: int) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, max(n, 2), dtype=np.float32)
    return (1.0 - t).astype(np.float32), t


def apply_gain_db(x: np.ndarray, db: float) -> np.ndarray:
    return (x * (10.0 ** (db / 20.0))).astype(np.float32)


def duck_curve(n: int, depth_db: float = -4.5, attack_frac: float = 0.15,
               release_frac: float = 0.25) -> np.ndarray:
    """Gain curve dipping to depth_db with smooth attack/release edges."""
    n = max(n, 4)
    depth = 10.0 ** (depth_db / 20.0)
    curve = np.full(n, depth, dtype=np.float32)
    na = max(2, int(n * attack_frac))
    nr = max(2, int(n * release_frac))
    curve[:na] = np.linspace(1.0, depth, na)
    curve[-nr:] = np.linspace(depth, 1.0, nr)
    return curve


def match_rms(x: np.ndarray, reference_rms: float) -> np.ndarray:
    """Scale x so its RMS matches reference (bounded to avoid extreme gains)."""
    cur = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0
    if cur < 1e-9 or reference_rms < 1e-9:
        return x
    gain = float(np.clip(reference_rms / cur, 0.25, 4.0))
    return (x * gain).astype(np.float32)


def as_column(curve: np.ndarray, ndim: int) -> np.ndarray:
    """Reshape a 1-D gain curve so it broadcasts over (n, ch) audio."""
    if ndim == 1:
        return curve
    return curve.reshape(-1, 1)
