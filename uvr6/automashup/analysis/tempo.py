"""Tempo (BPM) estimation.

Autocorrelation of the onset envelope, weighted by a log-normal tempo prior,
plus explicit handling of the classic half-time / double-time ambiguity.
Returns a confidence value based on the prominence of the winning lag.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..utils.config import AnalysisConfig


@dataclass
class TempoEstimate:
    bpm: float
    confidence: float          # 0..1
    alternates: list[float]    # other plausible BPMs (octave relatives etc.)


def estimate_tempo(onset_env: np.ndarray, sr: int, hop: int,
                   cfg: Optional[AnalysisConfig] = None) -> TempoEstimate:
    cfg = cfg or AnalysisConfig()
    fps = sr / hop
    env = onset_env - onset_env.mean()
    n = len(env)
    if n < int(fps * 4):  # need at least ~4 seconds
        return TempoEstimate(bpm=cfg.bpm_prior_center, confidence=0.0, alternates=[])

    # Autocorrelation (biased) over lags corresponding to bpm range
    ac = np.correlate(env, env, mode="full")[n - 1:]
    ac = ac / max(ac[0], 1e-9)

    lag_min = int(round(60.0 * fps / cfg.bpm_max))
    lag_max = min(n - 1, int(round(60.0 * fps / cfg.bpm_min)))
    if lag_max <= lag_min + 2:
        return TempoEstimate(bpm=cfg.bpm_prior_center, confidence=0.0, alternates=[])

    lags = np.arange(lag_min, lag_max + 1)
    bpms = 60.0 * fps / lags
    prior = np.exp(-0.5 * (np.log2(bpms / cfg.bpm_prior_center) / cfg.bpm_prior_width) ** 2)
    weighted = ac[lags] * prior

    order = np.argsort(weighted)[::-1]
    best_lag = lags[order[0]]
    bpm = 60.0 * fps / best_lag

    # Octave-error check: compare autocorrelation support at half/double tempo
    bpm = _resolve_octave(bpm, ac, fps, cfg)

    # Confidence: normalized autocorrelation support at the chosen tempo.
    # Periodic material (clicks, steady grooves) scores high; noise ~0.
    confidence = float(np.clip(_acf_at_bpm(ac, fps, bpm) * 0.75, 0.0, 1.0))

    alternates = sorted({round(b, 1) for b in (bpm * 2, bpm / 2)
                         if cfg.bpm_min <= b <= cfg.bpm_max})
    return TempoEstimate(bpm=float(round(bpm, 2)), confidence=confidence, alternates=list(alternates))


def _acf_at_bpm(ac: np.ndarray, fps: float, bpm: float) -> float:
    """Autocorrelation support at a BPM, summed over harmonics 1,2 of the lag."""
    total = 0.0
    for mult in (1, 2):
        lag = int(round(60.0 * fps / bpm)) * mult
        if 0 < lag < len(ac):
            lo, hi = max(1, lag - 1), min(len(ac), lag + 2)
            total += float(ac[lo:hi].max())
    return total


def _resolve_octave(bpm: float, ac: np.ndarray, fps: float, cfg: AnalysisConfig) -> float:
    """Prefer the octave whose beat lag has strongest harmonic ACF support,
    with a mild pull toward the prior center."""
    candidates = [bpm]
    if bpm * 2 <= cfg.bpm_max:
        candidates.append(bpm * 2)
    if bpm / 2 >= cfg.bpm_min:
        candidates.append(bpm / 2)
    best, best_score = bpm, -np.inf
    for c in candidates:
        prior = np.exp(-0.5 * (np.log2(c / cfg.bpm_prior_center) / cfg.bpm_prior_width) ** 2)
        score = _acf_at_bpm(ac, fps, c) * (0.7 + 0.3 * prior)
        if score > best_score:
            best, best_score = c, score
    return best
