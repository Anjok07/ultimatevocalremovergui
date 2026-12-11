"""Adaptive level riding for layered stems (vocal rider).

Instead of ducking the backing track under a vocal, this computes a slowly
varying gain curve for the *vocal itself* so it sits at a consistent level
relative to the bed, the way an engineer rides a vocal fader:

* the vocal is measured against the base in ~250 ms blocks
* a deadband means nothing changes while the balance is already good
  (no constant micro-adjustment, no pumping)
* corrections are clamped (default ±6 dB) and smoothed over ~1 s
* blocks where the base or the vocal is effectively silent are left alone

Deterministic, transparent, numpy-only.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..audio import dsp


def ride_gain(base: np.ndarray, vocal: np.ndarray, sr: int,
              target_db: float = -1.0,
              deadband_db: float = 2.0,
              max_db: float = 6.0,
              block_s: float = 0.25,
              smooth_s: float = 1.0,
              max_up_db: float = None,
              max_down_db: float = None) -> np.ndarray:
    """Per-sample gain curve for ``vocal`` so it rides ``target_db`` relative
    to ``base``. Returns shape (n,), float32, all ones when balance is fine.

    ``max_up_db`` / ``max_down_db`` allow asymmetric limits (e.g. lift a
    buried vocal by at most 6 dB but cut an overpowering one by up to 9 dB;
    ``max_up_db=0`` turns the rider into a pure balance ceiling)."""
    up = max_db if max_up_db is None else max_up_db
    down = max_db if max_down_db is None else max_down_db
    b = dsp.to_mono(np.asarray(base))
    v = dsp.to_mono(np.asarray(vocal))
    n = min(len(b), len(v))
    if n < 64:
        return np.ones(n, dtype=np.float32)
    b, v = b[:n], v[:n]

    block = max(64, int(block_s * sr))
    n_blocks = int(np.ceil(n / block))
    pad = n_blocks * block - n
    bb = np.pad(b, (0, pad)).reshape(n_blocks, block)
    vv = np.pad(v, (0, pad)).reshape(n_blocks, block)
    b_rms = np.sqrt(np.mean(np.square(bb, dtype=np.float64), axis=1))
    v_rms = np.sqrt(np.mean(np.square(vv, dtype=np.float64), axis=1))

    eps = 1e-9
    ratio_db = 20.0 * np.log10((v_rms + eps) / (b_rms + eps))
    err = target_db - ratio_db                      # + means "vocal too quiet"

    # Deadband: leave the balance alone while it's already close.
    err = np.sign(err) * np.maximum(0.0, np.abs(err) - deadband_db)
    err = np.clip(err, -abs(down), abs(up))

    # Don't ride against silence (base breakdowns, vocal rests).
    b_floor = max(1e-5, 0.05 * float(np.median(b_rms[b_rms > 1e-6]))
                  if (b_rms > 1e-6).any() else 1e-5)
    v_floor = max(1e-5, 0.05 * float(np.median(v_rms[v_rms > 1e-6]))
                  if (v_rms > 1e-6).any() else 1e-5)
    err[(b_rms < b_floor) | (v_rms < v_floor)] = 0.0

    gains = np.power(10.0, err / 20.0)
    smooth_blocks = max(1, int(round(smooth_s / block_s)))
    gains = uniform_filter1d(gains, size=smooth_blocks, mode="nearest")

    centers = (np.arange(n_blocks) + 0.5) * block
    curve = np.interp(np.arange(n, dtype=np.float64), centers, gains)
    return curve.astype(np.float32)
