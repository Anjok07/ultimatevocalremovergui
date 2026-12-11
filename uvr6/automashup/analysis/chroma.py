"""Chroma (pitch-class) features and key estimation.

Chroma: STFT magnitude folded onto 12 pitch classes with gaussian weighting
around each bin's fractional pitch.  Key: correlation of the averaged chroma
against Krumhansl–Schmuckler major/minor profiles over all 24 keys.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ..audio import dsp
from ..models.core import KeyEstimate
from ..utils.config import AnalysisConfig

# Krumhansl & Kessler (1982) probe-tone profiles
_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                           2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                           2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def chromagram(y: np.ndarray, sr: int, n_fft: int = 2048, hop: int = 512,
               cfg: Optional[AnalysisConfig] = None) -> np.ndarray:
    """Return (12, n_frames) chroma, columns L2-normalized."""
    cfg = cfg or AnalysisConfig()
    mag = np.abs(dsp.stft(y, n_fft, hop)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    usable = (freqs >= cfg.chroma_min_freq) & (freqs <= cfg.chroma_max_freq)
    pitches = 12.0 * np.log2(np.maximum(freqs, 1e-6) / 440.0) + 69.0

    # Soft assignment of each bin to its nearest pitch class
    W = np.zeros((12, len(freqs)), dtype=np.float32)
    pc = pitches % 12.0
    for c in range(12):
        d = np.minimum(np.abs(pc - c), 12.0 - np.abs(pc - c))
        W[c] = np.exp(-0.5 * (d / 0.6) ** 2)
    W[:, ~usable] = 0.0

    chroma = W @ mag
    norms = np.linalg.norm(chroma, axis=0, keepdims=True)
    return (chroma / np.maximum(norms, 1e-9)).astype(np.float32)


def estimate_key(chroma: np.ndarray) -> KeyEstimate:
    """Global key estimate from a chromagram (or a (12,) mean chroma)."""
    mean = chroma.mean(axis=1) if chroma.ndim == 2 else np.asarray(chroma, dtype=np.float64)
    if mean.sum() <= 1e-9:
        return KeyEstimate(tonic=0, mode="major", confidence=0.0)

    scores: list[Tuple[float, int, str]] = []
    for tonic in range(12):
        rotated = np.roll(mean, -tonic)
        for mode, profile in (("major", _MAJOR_PROFILE), ("minor", _MINOR_PROFILE)):
            r = _pearson(rotated, profile)
            scores.append((r, tonic, mode))
    scores.sort(reverse=True)
    best, second = scores[0], scores[1]
    confidence = float(np.clip((best[0] - second[0]) * 5.0 + best[0] * 0.3, 0.0, 1.0))
    return KeyEstimate(tonic=best[1], mode=best[2], confidence=confidence)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom > 1e-12 else 0.0


# ---------------------------------------------------------------------------
# Key compatibility (circle-of-fifths / relative-key heuristics)
# ---------------------------------------------------------------------------

def key_distance(a: KeyEstimate, b: KeyEstimate) -> float:
    """0 (same key) .. 1 (maximally clashing), Camelot-wheel style heuristic."""
    if a.mode == b.mode:
        # Steps around the circle of fifths
        steps = _fifths_steps(a.tonic, b.tonic)
        return {0: 0.0, 1: 0.15, 2: 0.45}.get(steps, min(1.0, 0.45 + 0.18 * (steps - 2)))
    # Relative major/minor (e.g. C major <-> A minor)
    if a.mode == "major" and (a.tonic - 3) % 12 == b.tonic % 12:
        return 0.1
    if b.mode == "major" and (b.tonic - 3) % 12 == a.tonic % 12:
        return 0.1
    # Parallel major/minor (C major <-> C minor)
    if a.tonic % 12 == b.tonic % 12:
        return 0.3
    steps = _fifths_steps(a.tonic, b.tonic)
    return min(1.0, 0.5 + 0.15 * steps)


def _fifths_steps(t1: int, t2: int) -> int:
    """Minimal steps between tonics on the circle of fifths."""
    pos = {(7 * i) % 12: i for i in range(12)}  # pitch class -> circle position
    d = abs(pos[t1 % 12] - pos[t2 % 12])
    return min(d, 12 - d)


def best_transposition(a: KeyEstimate, b: KeyEstimate, max_semitones: float,
                       per_semitone_penalty: float = 0.12) -> Tuple[int, float]:
    """Find semitone shift of B minimizing key distance + shift penalty.

    Returns (shift_semitones, resulting_compatibility 0..1 where 1 is best).
    """
    best_shift, best_score = 0, -1.0
    max_s = int(max_semitones)
    for shift in range(-max_s, max_s + 1):
        shifted = KeyEstimate(tonic=(b.tonic + shift) % 12, mode=b.mode,
                              confidence=b.confidence)
        compat = 1.0 - key_distance(a, shifted)
        score = compat - per_semitone_penalty * abs(shift)
        if score > best_score:
            best_shift, best_score = shift, score
    final = 1.0 - key_distance(a, KeyEstimate(tonic=(b.tonic + best_shift) % 12, mode=b.mode))
    return best_shift, float(np.clip(final, 0.0, 1.0))


def chroma_similarity(ca: np.ndarray, cb: np.ndarray) -> float:
    """Cosine similarity of two mean chroma vectors, 0..1."""
    ca = np.asarray(ca, dtype=np.float64)
    cb = np.asarray(cb, dtype=np.float64)
    na, nb = np.linalg.norm(ca), np.linalg.norm(cb)
    if na < 1e-9 or nb < 1e-9:
        return 0.5
    return float(np.clip((ca @ cb) / (na * nb), 0.0, 1.0))
