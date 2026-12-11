"""Compatibility scoring between candidate song regions.

A transparent weighted model: every component contributes a 0..1 value, a
weight, and a human-readable reason. The breakdown surfaces in the UI so a
user can always see *why* a pairing scored the way it did.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ..analysis import chroma as chroma_mod
from ..analysis import features as features_mod
from ..models.core import (AnalysisResult, CompatibilityScore, ScoreComponent,
                           Segment)
from ..utils.config import MatchWeights

# Section pairings that historically transition well (exit label -> entry label)
_SECTION_AFFINITY = {
    ("outro", "intro"): 1.0,
    ("break", "intro"): 0.9,
    ("break", "break"): 0.85,
    ("outro", "verse"): 0.8,
    ("chorus/drop", "chorus/drop"): 0.7,   # only good for overlays
    ("verse", "verse"): 0.7,
    ("verse", "chorus/drop"): 0.75,
    ("chorus/drop", "verse"): 0.6,
}


def stretch_ratio(bpm_from: float, bpm_to: float) -> float:
    """Ratio applied to the *incoming* track so its tempo becomes bpm_to."""
    if bpm_from <= 0 or bpm_to <= 0:
        return 1.0
    return bpm_to / bpm_from


RESAMPLE_TOLERANCE_ST = 0.35     # max acceptable varispeed detune


def _shift_key(k, semitones: int):
    return type(k)(tonic=(k.tonic + int(semitones)) % 12,
                   mode=k.mode, confidence=k.confidence)


def resample_consistent_shift(tempo_ratio: float, target_key, source_key,
                              max_pitch_semitones: float,
                              tolerance_st: float = RESAMPLE_TOLERANCE_ST,
                              max_sacrifice: float = 0.10):
    """Integer semitone shift consistent with a pure resample of
    ``tempo_ratio``, i.e. within ``tolerance_st`` of ``12*log2(ratio)`` , 
    provided it costs at most ``max_sacrifice`` of key compatibility versus
    the theoretically best transposition.  Returns the shift or None."""
    if tempo_ratio <= 0 or abs(tempo_ratio - 1.0) < 1e-4:
        return None
    p = 12.0 * float(np.log2(tempo_ratio))
    s = int(round(p))
    if abs(p - s) > tolerance_st or abs(s) > max_pitch_semitones + 1e-9:
        return None
    best_s, best_compat = chroma_mod.best_transposition(
        target_key, source_key, max_pitch_semitones)
    if s == int(round(best_s)):
        return s
    compat_s = 1.0 - chroma_mod.key_distance(target_key,
                                             _shift_key(source_key, s))
    return s if compat_s >= best_compat - max_sacrifice else None


def scan_resample_alignment(target_bpm: float, source_bpm: float,
                            target_key, source_key,
                            max_stretch_pct: float,
                            max_pitch_semitones: float,
                            tolerance_st: float = RESAMPLE_TOLERANCE_ST,
                            max_sacrifice: float = 0.10):
    """Search MANY candidate resampling ratios for a clean varispeed match.

    A resample by ratio ``r`` moves tempo by ``r`` and pitch by
    ``12*log2(r)`` semitones together.  This scans every tempo folding
    (half-, straight-, and double-time lock) and, for each, checks whether
    the incidental pitch lands within ``tolerance_st`` of an integer
    semitone that is harmonically acceptable (within ``max_sacrifice`` of
    the best transposition).  The total rate change may spend both the
    stretch budget and the pitch budget (|log2 r| <= stretch + pitch/12).

    Returns ``(ratio, pitch_shift_semitones, detune_st)`` for the best
    candidate, or None when no clean varispeed match exists.
    """
    if target_bpm <= 0 or source_bpm <= 0:
        return None
    stretch_budget = abs(np.log2(1.0 + max_stretch_pct / 100.0))
    rate_budget = stretch_budget + max(0.0, max_pitch_semitones) / 12.0
    best = None
    best_s, best_compat = chroma_mod.best_transposition(
        target_key, source_key, max(max_pitch_semitones, 0.0))
    for fold in (0.5, 1.0, 2.0):
        r = target_bpm / (source_bpm * fold)
        if r <= 0 or abs(np.log2(r)) > rate_budget + 1e-9:
            continue
        p = 12.0 * float(np.log2(r))
        s = int(round(p))
        detune = abs(p - s)
        if detune > tolerance_st or abs(s) > max_pitch_semitones + 1e-9:
            continue
        if abs(r - 1.0) < 1e-4 and s == 0:
            continue                        # nothing to align
        compat_s = 1.0 - chroma_mod.key_distance(target_key,
                                                 _shift_key(source_key, s))
        if compat_s < best_compat - max_sacrifice:
            continue
        score = compat_s - 0.3 * detune - (0.02 if fold != 1.0 else 0.0)
        if best is None or score > best[0]:
            best = (score, float(r), float(s), float(detune))
    return None if best is None else (best[1], best[2], best[3])


def choose_target_bpm(bpm_a: float, bpm_b: float, max_stretch_pct: float) -> Tuple[float, float]:
    """Pick target BPM (incoming track B is stretched toward A's tempo).

    Also resolves double/half-time relationships: if B is close to 2x or
    0.5x of A, match at the closer octave.  Returns (target_bpm, ratio_for_b)
    with the ratio clamped to the allowed stretch range.
    """
    if bpm_a <= 0 or bpm_b <= 0:
        return (bpm_a or bpm_b or 120.0), 1.0
    # Fold B's BPM to the octave nearest A
    b_folded = bpm_b
    for cand in (bpm_b / 2.0, bpm_b * 2.0):
        if abs(np.log2(cand / bpm_a)) < abs(np.log2(b_folded / bpm_a)):
            b_folded = cand
    ratio = bpm_a / b_folded
    limit = 1.0 + max_stretch_pct / 100.0
    ratio_clamped = float(np.clip(ratio, 1.0 / limit, limit))
    target = b_folded * ratio_clamped
    # The audio stretch is relative to the *folded* tempo: a track at 2x the
    # target BPM already beat-matches at half-time and needs no stretching.
    return float(target), float(ratio_clamped)


def score_pair(a: AnalysisResult, b: AnalysisResult,
               seg_a: Segment, seg_b: Segment,
               weights: MatchWeights,
               max_stretch_pct: float = 8.0,
               max_pitch_semitones: float = 2.0,
               allow_pitch: bool = True,
               overlay: bool = False) -> Tuple[CompatibilityScore, float, float]:
    """Score a candidate pairing.

    Returns (score, stretch_ratio_for_b, pitch_shift_semitones_for_b).
    """
    comps: list[ScoreComponent] = []
    bpm_a, bpm_b = a.effective_bpm, b.effective_bpm

    # --- tempo closeness --------------------------------------------------
    target, ratio = choose_target_bpm(bpm_a, bpm_b, max_stretch_pct)
    octaves = abs(np.log2(max(bpm_b, 1e-3) / max(bpm_a, 1e-3)))
    octaves_folded = min(octaves, abs(octaves - 1.0))
    tempo_val = float(np.clip(1.0 - octaves_folded / 0.25, 0.0, 1.0))
    comps.append(ScoreComponent(
        "tempo closeness", tempo_val, weights.tempo,
        f"{bpm_a:.0f} vs {bpm_b:.0f} BPM (target {target:.0f})"))

    # --- stretch penalty ----------------------------------------------------
    needed = abs(np.log2(ratio))
    budget = abs(np.log2(1.0 + max_stretch_pct / 100.0))
    stretch_val = float(np.clip(1.0 - needed / max(budget, 1e-6), 0.0, 1.0))
    residual = abs((bpm_b * ratio if octaves_folded == octaves else bpm_b * ratio) - target)
    reason = f"stretch x{ratio:.3f}"
    if needed >= budget * 0.999 and octaves_folded > 0.02:
        reason += " (hit stretch limit, beats won't fully lock)"
    comps.append(ScoreComponent("stretch penalty", stretch_val,
                                weights.stretch_penalty, reason))

    # --- harmonic compatibility --------------------------------------------
    pitch_shift = 0.0
    resample_aligned = False
    if allow_pitch and max_pitch_semitones > 0:
        shift, key_compat = chroma_mod.best_transposition(
            a.effective_key, b.effective_key, max_pitch_semitones)
        pitch_shift = float(shift)
        # Prefer a pitch shift consistent with the tempo ratio: then the
        # whole alignment collapses into one clean resample (varispeed).
        s_cons = resample_consistent_shift(ratio, a.effective_key,
                                           b.effective_key,
                                           max_pitch_semitones)
        if s_cons is not None:
            if s_cons != int(round(pitch_shift)):
                key_compat = 1.0 - chroma_mod.key_distance(
                    a.effective_key, _shift_key(b.effective_key, s_cons))
            pitch_shift = float(s_cons)
            resample_aligned = True
    else:
        key_compat = 1.0 - chroma_mod.key_distance(a.effective_key, b.effective_key)
        resample_aligned = abs(ratio - 1.0) >= 1e-4 \
            and abs(12.0 * np.log2(ratio)) <= RESAMPLE_TOLERANCE_ST
    ch_sim = chroma_mod.chroma_similarity(
        seg_a.chroma_mean or a.chroma_mean, seg_b.chroma_mean or b.chroma_mean)
    # Blend key-theory compatibility and raw chroma similarity; downweight
    # key theory when key confidence is poor.
    key_trust = min(a.effective_key.confidence, b.effective_key.confidence)
    harmonic = key_trust * key_compat + (1.0 - key_trust) * ch_sim
    reason = f"{a.effective_key.name} vs {b.effective_key.name}"
    if abs(pitch_shift) > 0:
        reason += f", shift B {pitch_shift:+.0f} st"
    if resample_aligned:
        reason += " (clean resample alignment)"
    if key_trust < 0.3:
        reason += " (low key confidence; using chroma similarity)"
    comps.append(ScoreComponent("harmonic", float(np.clip(harmonic, 0, 1)),
                                weights.harmonic, reason))

    # --- phrase-length compatibility ----------------------------------------
    bars_a = seg_a.duration / max(a.beat_grid.beat_period * a.beat_grid.beats_per_bar, 1e-6)
    bars_b = seg_b.duration / max(b.beat_grid.beat_period * b.beat_grid.beats_per_bar, 1e-6)
    phrase_val = _phrase_score(bars_a) * 0.5 + _phrase_score(bars_b) * 0.5
    comps.append(ScoreComponent(
        "phrase alignment", phrase_val, weights.phrase,
        f"segments ≈ {bars_a:.0f} and {bars_b:.0f} bars"))

    # --- energy compatibility ----------------------------------------------
    if overlay:
        # Overlays like *contrast*: sparse over dense
        e_val = float(np.clip(1.0 - abs((seg_a.energy - seg_b.energy) - 0.25) / 0.6, 0, 1))
        e_reason = f"energy {seg_a.energy:.2f} under {seg_b.energy:.2f} (overlay contrast)"
    else:
        e_val = float(np.clip(1.0 - abs(seg_a.energy - seg_b.energy) / 0.5, 0, 1))
        e_reason = f"energy {seg_a.energy:.2f} vs {seg_b.energy:.2f}"
    # Trajectory similarity across the segments
    traj = features_mod.energy_similarity(
        _segment_curve(a, seg_a), _segment_curve(b, seg_b))
    energy_val = 0.6 * e_val + 0.4 * traj
    comps.append(ScoreComponent("energy match", energy_val, weights.energy, e_reason))

    # --- spectral complementarity -------------------------------------------
    if overlay:
        spec_val = float(np.clip(abs(seg_a.brightness - seg_b.brightness) / 0.4, 0, 1))
        spec_reason = "brightness contrast favored for overlay"
    else:
        spec_val = float(np.clip(1.0 - abs(seg_a.brightness - seg_b.brightness) / 0.5, 0, 1))
        spec_reason = f"brightness {seg_a.brightness:.2f} vs {seg_b.brightness:.2f}"
    comps.append(ScoreComponent("spectral fit", spec_val, weights.spectral, spec_reason))

    # --- rhythm confidence ---------------------------------------------------
    conf = min(a.beat_grid.bpm_confidence, b.beat_grid.bpm_confidence)
    comps.append(ScoreComponent(
        "beat-grid confidence", float(np.clip(conf * 1.5, 0, 1)),
        weights.rhythm_confidence,
        "weak beat grid" if conf < 0.25 else ""))

    # --- artifact risk --------------------------------------------------------
    risk = needed / max(budget, 1e-6) * 0.6 + (abs(pitch_shift) / max(max_pitch_semitones, 1e-6)) * 0.4
    comps.append(ScoreComponent("artifact risk", float(np.clip(1.0 - risk, 0, 1)),
                                weights.artifact_risk,
                                "aggressive processing needed" if risk > 0.8 else ""))

    # --- section affinity (multiplier-style bonus folded into total) ---------
    affinity = _SECTION_AFFINITY.get((seg_a.label, seg_b.label), 0.5)
    total_w = sum(c.weight for c in comps)
    base = sum(c.weighted for c in comps) / max(total_w, 1e-9)
    total = float(np.clip(base * (0.85 + 0.3 * affinity), 0.0, 1.0))
    comps.append(ScoreComponent("section affinity", affinity, 0.0,
                                f"{seg_a.label} → {seg_b.label}"))

    return CompatibilityScore(total=total, components=comps), ratio, pitch_shift


def _phrase_score(bars: float) -> float:
    """How close a segment is to a musically round 4/8/16/32-bar length."""
    if bars <= 0:
        return 0.0
    best = min(abs(bars - t) / t for t in (4, 8, 16, 32))
    return float(np.clip(1.0 - best, 0.0, 1.0))


def _segment_curve(res: AnalysisResult, seg: Segment) -> np.ndarray:
    """Per-beat energy curve restricted to a segment."""
    bt = res.beat_grid.beat_times
    curve = np.asarray(res.energy_curve, dtype=np.float64)
    if not bt or curve.size == 0:
        return np.array([seg.energy])
    idx = [i for i, t in enumerate(bt) if seg.start <= t < seg.end and i < curve.size]
    return curve[idx] if idx else np.array([seg.energy])
