"""Structural segmentation.

Classic novelty-based approach (Foote): build a beat-synchronous feature
matrix (chroma + energy + brightness), compute the self-similarity matrix,
convolve a checkerboard kernel along the diagonal to get a novelty curve,
peak-pick boundaries, then snap them to downbeats and enforce minimum
segment length.  Labels are heuristic and approximate by design.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
from scipy.ndimage import maximum_filter1d

from ..models.core import BeatGrid, Segment
from ..utils.config import AnalysisConfig


def build_feature_matrix(chroma_sync: np.ndarray, energy_sync: np.ndarray,
                         centroid_sync: np.ndarray) -> np.ndarray:
    """Stack normalized beat-synced features into (dims, n_beats)."""
    def norm_rows(x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        rng = x.max(axis=1, keepdims=True) - x.min(axis=1, keepdims=True)
        return (x - x.min(axis=1, keepdims=True)) / np.maximum(rng, 1e-9)

    parts = [np.atleast_2d(chroma_sync),
             norm_rows(energy_sync) * 2.0,      # weight dynamics a bit higher
             norm_rows(centroid_sync)]
    n = min(p.shape[1] for p in parts)
    return np.vstack([p[:, :n] for p in parts]).astype(np.float32)


def novelty_curve(features: np.ndarray, kernel_beats: int) -> np.ndarray:
    """Checkerboard-kernel novelty along the SSM diagonal."""
    F = np.asarray(features, dtype=np.float64)
    norms = np.linalg.norm(F, axis=0, keepdims=True)
    Fn = F / np.maximum(norms, 1e-9)
    S = Fn.T @ Fn                                     # cosine SSM, (n, n)
    n = S.shape[0]
    L = max(4, min(kernel_beats, n // 2))
    half = L // 2

    # Gaussian-tapered checkerboard kernel
    g = np.exp(-0.5 * (np.arange(-half, half) / (half / 2.0)) ** 2)
    kernel = np.outer(g, g)
    sign = np.sign(np.arange(-half, half))
    kernel *= np.outer(sign, sign)

    nov = np.zeros(n)
    for i in range(half, n - half):
        patch = S[i - half:i + half, i - half:i + half]
        nov[i] = float((patch * kernel).sum())
    nov = np.maximum(nov, 0.0)
    m = nov.max()
    return (nov / m) if m > 1e-12 else nov


def pick_boundaries(nov: np.ndarray, min_gap_beats: int, max_boundaries: int) -> List[int]:
    """Local maxima above an adaptive threshold, at least min_gap apart."""
    n = len(nov)
    if n == 0:
        return []
    size = max(3, min_gap_beats)
    localmax = nov == maximum_filter1d(nov, size=size * 2 + 1)
    thr = max(0.15, float(nov.mean() + 0.5 * nov.std()))
    cand = [int(i) for i in np.nonzero(localmax & (nov >= thr))[0]]
    cand.sort(key=lambda i: -nov[i])
    chosen: List[int] = []
    for i in cand:
        if all(abs(i - j) >= min_gap_beats for j in chosen):
            chosen.append(i)
        if len(chosen) >= max_boundaries:
            break
    return sorted(chosen)


def segment_track(grid: BeatGrid,
                  chroma_sync: np.ndarray,
                  energy_sync: np.ndarray,
                  centroid_sync: np.ndarray,
                  onset_density: np.ndarray,
                  duration: float,
                  cfg: Optional[AnalysisConfig] = None) -> List[Segment]:
    cfg = cfg or AnalysisConfig()
    n_beats = grid.n_beats
    if n_beats < cfg.min_segment_beats * 2:
        return [_make_segment(0.0, duration, 0, "section", energy_sync,
                              centroid_sync, onset_density, chroma_sync, None, None)]

    F = build_feature_matrix(chroma_sync, energy_sync, centroid_sync)
    nov = novelty_curve(F, cfg.novelty_kernel_beats)
    bounds_beats = pick_boundaries(nov, cfg.min_segment_beats, cfg.max_segments)

    # Snap to downbeats
    dbs = set(range(grid.downbeat_phase, n_beats, grid.beats_per_bar))
    snapped: List[int] = []
    for b in bounds_beats:
        nearest = min(dbs, key=lambda d: abs(d - b)) if dbs else b
        if not snapped or nearest - snapped[-1] >= cfg.min_segment_beats:
            snapped.append(nearest)

    # Build [0, b1, b2, ..., end] beat-index boundaries
    edges = [0] + [b for b in snapped if 0 < b < n_beats - cfg.min_segment_beats // 2] + [n_beats]
    edges = sorted(set(edges))

    segments: List[Segment] = []
    for i in range(len(edges) - 1):
        b0, b1 = edges[i], edges[i + 1]
        start = grid.beat_times[b0] if b0 < n_beats else duration
        end = grid.beat_times[b1] if b1 < n_beats else duration
        seg = _make_segment(start, end, i, "section", energy_sync, centroid_sync,
                            onset_density, chroma_sync, b0, b1)
        segments.append(seg)

    _label_segments(segments)
    return segments


def _make_segment(start: float, end: float, index: int, label: str,
                  energy_sync, centroid_sync, onset_density, chroma_sync,
                  b0, b1) -> Segment:
    def span(x):
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if x.shape[1] == 0:
            return np.zeros(x.shape[0])
        if b0 is None:
            return x.mean(axis=1)
        return x[:, b0:max(b1, b0 + 1)].mean(axis=1)

    e = float(span(energy_sync)[0]) if np.asarray(energy_sync).size else 0.0
    c = float(span(centroid_sync)[0]) if np.asarray(centroid_sync).size else 0.0
    d = float(span(onset_density)[0]) if np.asarray(onset_density).size else 0.0
    ch = span(chroma_sync).tolist() if np.asarray(chroma_sync).size else []
    return Segment(start=start, end=end, label=label, energy=e, brightness=c,
                   density=d, chroma_mean=ch, index=index)


def _label_segments(segments: List[Segment]) -> None:
    """Heuristic labels from position + relative energy. Approximate on purpose."""
    if not segments:
        return
    energies = np.array([s.energy for s in segments])
    e_hi = float(np.quantile(energies, 0.75))
    e_lo = float(np.quantile(energies, 0.25))
    for i, s in enumerate(segments):
        if i == 0:
            s.label = "intro"
        elif i == len(segments) - 1:
            s.label = "outro"
        elif s.energy >= e_hi:
            s.label = "chorus/drop"
        elif s.energy <= e_lo:
            s.label = "break"
        else:
            s.label = "verse"
