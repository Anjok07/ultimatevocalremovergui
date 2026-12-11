"""Beat tracking via the classic dynamic-programming formulation (Ellis 2007)
and heuristic downbeat phase estimation.

Given a tempo estimate, the tracker picks beat frames that maximize
(onset strength at beats) minus (penalty for deviating from the ideal
inter-beat interval).  Deterministic, no ML.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..models.core import BeatGrid
from ..utils.config import AnalysisConfig
from .tempo import TempoEstimate


def track_beats(onset_env: np.ndarray, sr: int, hop: int, tempo: TempoEstimate,
                cfg: Optional[AnalysisConfig] = None) -> BeatGrid:
    cfg = cfg or AnalysisConfig()
    fps = sr / hop
    period = 60.0 * fps / max(tempo.bpm, 1e-3)

    if len(onset_env) < int(period * 2):
        return BeatGrid(bpm=tempo.bpm, bpm_confidence=tempo.confidence,
                        beat_times=[], beats_per_bar=cfg.beats_per_bar)

    localscore = gaussian_filter1d(onset_env.astype(np.float64), sigma=period / 32.0)

    n = len(localscore)
    backlink = np.full(n, -1, dtype=int)
    cumscore = localscore.copy()
    tightness = cfg.beat_tightness / 100.0

    prange_lo = -int(round(2.0 * period))
    prange_hi = -int(round(period / 2.0))
    window = np.arange(prange_lo, prange_hi + 1)
    txcost = -tightness * (np.log(-window / period) ** 2)

    first_beat = True
    for i in range(-prange_hi, n):
        idx = i + window
        valid = idx >= 0
        if not valid.any():
            continue
        scores = txcost[valid] + cumscore[idx[valid]]
        k = int(np.argmax(scores))
        best = scores[k]
        if first_beat and localscore[i] < 0.01 * localscore.max():
            continue  # don't start tracking in silence
        first_beat = False
        cumscore[i] = localscore[i] + best
        backlink[i] = idx[valid][k]

    # Backtrace from the best cumulative score near the end
    tail = cumscore[max(0, n - int(round(period))):]
    end = int(np.argmax(tail)) + max(0, n - int(round(period)))
    beats = [end]
    while backlink[beats[-1]] >= 0:
        beats.append(backlink[beats[-1]])
    beats = np.array(beats[::-1])

    beat_times = (beats * hop / sr).tolist()
    grid = BeatGrid(
        bpm=tempo.bpm,
        bpm_confidence=tempo.confidence,
        beat_times=[float(t) for t in beat_times],
        beats_per_bar=cfg.beats_per_bar,
    )
    grid.downbeat_phase = estimate_downbeat_phase(onset_env, sr, hop, grid)
    # Refine BPM from the beats themselves. The median inter-beat interval is a whole number of
    # analysis frames (23 ms at 22050 Hz and hop 512), which puts the tempo on a coarse grid
    # (86.13, 89.10, 172.27 BPM...). The slope of a straight line through every beat has no
    # such grid. The median stays as the answer when the line is not sound.
    if len(beat_times) >= 8:
        ibis = np.diff(beat_times)
        med = float(np.median(ibis))
        if med > 0:
            grid.bpm = float(round(60.0 / med, 2))
            slope = float(np.polyfit(np.arange(len(beat_times)), np.asarray(beat_times, dtype=np.float64), 1)[0])
            if slope > 0 and abs(slope / med - 1.0) < 0.05:
                grid.bpm = float(round(60.0 / slope, 2))
    return grid


def estimate_downbeat_phase(onset_env: np.ndarray, sr: int, hop: int,
                            grid: BeatGrid) -> int:
    """Choose the beat phase (0..beats_per_bar-1) with strongest average onset
    energy plus a low-frequency emphasis, downbeats usually carry accents."""
    bpb = grid.beats_per_bar
    if grid.n_beats < bpb * 2:
        return 0
    frames = np.round(np.asarray(grid.beat_times) * sr / hop).astype(int)
    frames = np.clip(frames, 0, len(onset_env) - 1)
    best_phase, best_score = 0, -1.0
    for phase in range(bpb):
        sel = frames[phase::bpb]
        if len(sel) == 0:
            continue
        score = float(onset_env[sel].mean())
        if score > best_score:
            best_phase, best_score = phase, score
    return best_phase


def beats_between(grid: BeatGrid, start: float, end: float) -> List[float]:
    return [t for t in grid.beat_times if start <= t < end]


def snap_to_beat(grid: BeatGrid, t: float) -> float:
    if not grid.beat_times:
        return t
    return min(grid.beat_times, key=lambda b: abs(b - t))
