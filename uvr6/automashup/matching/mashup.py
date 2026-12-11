"""Mashup (Combine Tracks) mode planning.

This is a *separate* workflow from transition matching.  Instead of finding a
handoff point, it plans sustained layering: one track becomes the **base**
(the continuous backbone), the other the **overlay**, and compatible
phrase-aligned sections of the overlay are placed on top of the base.

Pipeline:
    1. Try both role assignments (A over B, B over A) and keep the better.
    2. Global alignment targets: target BPM = base BPM (overlay stretched,
       with half/double-time folding), overlay pitch shift chosen for key
       compatibility within the allowed semitone budget.
    3. Slice both tracks into downbeat-aligned N-bar windows; score every
       (base window, overlay window) pair for *vertical* compatibility: 
       harmonic agreement, energy/density complementarity (sparse over
       dense layers cleanly), and spectral complementarity.
    4. Greedy placement along the base timeline with a continuity bonus so
       consecutive layered sections use *contiguous* overlay audio (keeps
       vocal phrases coherent), coverage and breather constraints, and a
       minimum score gate.
    5. Merge adjacent sections with contiguous audio into long spans.

All scores are transparent; each section carries a human-readable reason.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..analysis import chroma as chroma_mod
from ..models.core import (STEM_BASS, STEM_DRUMS, STEM_INSTRUMENTAL,
                           STEM_MIXTURE, STEM_OTHER, STEM_UNASSIGNED,
                           STEM_VOCALS, AnalysisResult, MashupLayerPlan,
                           MashupSection, MashupSettings, RenderSettings,
                           Track)
from ..utils.logging_setup import get_logger
from ..utils.stems import is_assigned
from . import compat
from .variation import VariantPicker

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Stem-aware affinities (Mashup mode only).
#
# Both functions are the IDENTITY when stems are unassigned, so unlabeled
# files are planned exactly as without stem awareness.
# ---------------------------------------------------------------------------

def stem_role_prior(base_stem: str, overlay_stem: str) -> float:
    """Multiplier on a role assignment's rank (which track becomes the base).

    Applied per side, so a single labeled file already steers roles: vocals
    or bass should almost never be the backbone; instrumentals and mixtures
    make natural bases; vocals make natural toplines.
    """
    prior = 1.0
    # Base-side suitability
    if base_stem == STEM_VOCALS:
        prior *= 0.45          # a vocal stem is a poor continuous backbone
    elif base_stem == STEM_BASS:
        prior *= 0.55
    elif base_stem == STEM_OTHER:
        prior *= 0.85
    elif base_stem == STEM_DRUMS:
        prior *= 0.95          # a groove backbone works, but harmony is better
    elif base_stem in (STEM_INSTRUMENTAL, STEM_MIXTURE):
        prior *= 1.10
    # Overlay-side suitability
    if overlay_stem == STEM_VOCALS:
        prior *= 1.20          # vocals are the classic topline layer
    elif overlay_stem == STEM_OTHER:
        prior *= 1.05
    elif overlay_stem == STEM_DRUMS:
        prior *= 1.05          # drums drive a harmonic base nicely
    elif overlay_stem == STEM_MIXTURE:
        prior *= 0.85          # a full mix on top already contains everything
    elif overlay_stem == STEM_INSTRUMENTAL:
        prior *= 0.95
    # Preferred pairings get an extra nudge
    pair = (base_stem, overlay_stem)
    if pair in ((STEM_INSTRUMENTAL, STEM_VOCALS), (STEM_MIXTURE, STEM_VOCALS),
                (STEM_INSTRUMENTAL, STEM_OTHER), (STEM_INSTRUMENTAL, STEM_BASS),
                (STEM_INSTRUMENTAL, STEM_DRUMS), (STEM_DRUMS, STEM_OTHER)):
        prior *= 1.15
    return prior


def stem_pair_multiplier(base_stem: str, overlay_stem: str) -> Tuple[float, str]:
    """(multiplier, note) applied to each section score.

    Pair rules need BOTH stems known; with any side unassigned the multiplier
    is exactly 1.0 and no note is added.
    """
    if not (is_assigned(base_stem) and is_assigned(overlay_stem)):
        return 1.0, ""
    pair = (base_stem, overlay_stem)
    # Preferred combinations
    if pair == (STEM_INSTRUMENTAL, STEM_VOCALS):
        return 1.15, "vocals over instrumental"
    if pair == (STEM_MIXTURE, STEM_VOCALS):
        return 1.08, "vocals over full mix"
    if pair == (STEM_INSTRUMENTAL, STEM_OTHER):
        return 1.10, "supporting layer over instrumental"
    if pair == (STEM_INSTRUMENTAL, STEM_BASS):
        return 1.05, "bass layer over instrumental"
    if pair == (STEM_INSTRUMENTAL, STEM_DRUMS):
        return 1.10, "drums driving instrumental"
    if pair in ((STEM_DRUMS, STEM_OTHER), (STEM_DRUMS, STEM_VOCALS),
                (STEM_DRUMS, STEM_BASS)):
        return 1.05, "layer over groove backbone"
    # Avoid / heavily penalize
    if base_stem == STEM_BASS and overlay_stem == STEM_BASS:
        return 0.35, "bass-on-bass clash"
    if base_stem == STEM_DRUMS and overlay_stem == STEM_DRUMS:
        return 0.60, "competing drum grooves"
    if base_stem == STEM_MIXTURE and overlay_stem == STEM_MIXTURE:
        return 0.75, "two full mixes stacked"
    if base_stem == STEM_VOCALS and overlay_stem == STEM_VOCALS:
        return 0.55, "competing vocal lines"
    # Dense-on-dense caution
    if STEM_MIXTURE in pair and STEM_INSTRUMENTAL in pair:
        return 0.92, "dense layers stacked"
    if pair == (STEM_INSTRUMENTAL, STEM_INSTRUMENTAL):
        return 0.90, "two instrumentals stacked"
    if base_stem == STEM_MIXTURE and overlay_stem == STEM_DRUMS:
        return 0.95, "drums over a full mix"
    return 1.0, ""


# ---------------------------------------------------------------------------
# Window extraction
# ---------------------------------------------------------------------------

@dataclass
class _Window:
    start: float            # seconds (original domain)
    end: float
    beat_i0: int            # inclusive beat index
    beat_i1: int            # exclusive
    energy: float
    density: float
    brightness: float
    chroma: np.ndarray      # (12,)


def _curve(res: AnalysisResult, name: str) -> np.ndarray:
    return np.asarray(getattr(res, name), dtype=np.float64)


def _window_chroma(res: AnalysisResult, mid_time: float) -> np.ndarray:
    for seg in res.segments:
        if seg.start <= mid_time < seg.end and seg.chroma_mean:
            return np.asarray(seg.chroma_mean, dtype=np.float64)
    return np.asarray(res.chroma_mean or [1.0 / 12] * 12, dtype=np.float64)


def extract_windows(res: AnalysisResult, bars: int, hop_bars: int) -> List[_Window]:
    """Downbeat-aligned windows of ``bars`` bars, hopped by ``hop_bars``."""
    grid = res.beat_grid
    bpb = grid.beats_per_bar
    db_idx = list(range(grid.downbeat_phase, grid.n_beats, bpb))
    if len(db_idx) <= bars:
        return []
    energy = _curve(res, "energy_curve")
    density = _curve(res, "onset_density_curve")
    bright = _curve(res, "centroid_curve")

    def mean_of(curve: np.ndarray, i0: int, i1: int) -> float:
        if curve.size == 0:
            return 0.0
        i1c = min(i1, curve.size)
        return float(curve[i0:i1c].mean()) if i1c > i0 else 0.0

    out: List[_Window] = []
    for w in range(0, len(db_idx) - bars, max(1, hop_bars)):
        i0, i1 = db_idx[w], db_idx[w + bars]
        start, end = grid.beat_times[i0], grid.beat_times[min(i1, grid.n_beats - 1)]
        if end - start <= 0:
            continue
        out.append(_Window(
            start=start, end=end, beat_i0=i0, beat_i1=i1,
            energy=mean_of(energy, i0, i1),
            density=mean_of(density, i0, i1),
            brightness=mean_of(bright, i0, i1),
            chroma=_window_chroma(res, (start + end) / 2.0),
        ))
    return out


# ---------------------------------------------------------------------------
# Vertical (simultaneous) compatibility of a window pair
# ---------------------------------------------------------------------------

def score_vertical(base: _Window, over: _Window, harmonic_global: float,
                   over_pitch_shift: float) -> Tuple[float, str]:
    """0..1 score for how well ``over`` layers ON TOP of ``base``.

    Unlike transition scoring, this rewards *complementarity*: an overlay
    that is sparser, sits in a different spectral region, and shares harmony
    with the base stacks into one coherent song instead of mud.
    """
    # Harmonic: global key agreement blended with local chroma agreement
    # (chroma rotated by the planned pitch shift).
    shift = int(round(over_pitch_shift)) % 12
    over_chroma = np.roll(over.chroma, shift)
    local = chroma_mod.chroma_similarity(base.chroma, over_chroma)
    harmonic = 0.5 * harmonic_global + 0.5 * local

    # Density complement: overlay should not out-busy the base.
    excess = max(0.0, over.density - base.density)
    density = float(np.clip(1.0 - 2.0 * excess, 0.0, 1.0))

    # Energy: overlay somewhat below the base reads as a layer, not a fight.
    diff = base.energy - over.energy
    energy = float(np.clip(1.0 - abs(diff - 0.20) / 0.55, 0.0, 1.0))

    # Spectral complement: some brightness separation reduces masking.
    sep = abs(base.brightness - over.brightness)
    spectral = float(np.clip(0.35 + sep / 0.45, 0.0, 1.0))

    # Base solidity: layering on top of near-silence sounds like a hard edit.
    solid = float(np.clip(base.energy / 0.25, 0.0, 1.0))

    total = float(np.clip(
        0.34 * harmonic + 0.22 * density + 0.20 * energy
        + 0.14 * spectral + 0.10 * solid, 0.0, 1.0))

    bits = []
    bits.append(f"harmony {harmonic:.2f}")
    bits.append("overlay sparser" if excess <= 0.02 else f"overlay busier (+{excess:.2f})")
    if sep > 0.15:
        bits.append("spectra complement")
    reason = ", ".join(bits)
    return total, reason


# ---------------------------------------------------------------------------
# Plan construction
# ---------------------------------------------------------------------------

def plan_mashup(track_a: Track, track_b: Track,
                render_settings: RenderSettings,
                msettings: Optional[MashupSettings] = None,
                variation: int = 0) -> MashupLayerPlan:
    """Plan a full mashup of two analyzed tracks (roles chosen automatically).

    ``variation`` > 0 explores different near-best section choices
    (see matching.variation.VariantPicker); 0 is the canonical plan.
    """
    msettings = msettings or MashupSettings()
    if not (track_a.analyzed and track_b.analyzed):
        raise ValueError("Both tracks must be analyzed before creating a mashup.")

    plan_ab = _plan_with_roles(track_a, track_b, render_settings, msettings,
                               variation)
    plan_ba = _plan_with_roles(track_b, track_a, render_settings, msettings,
                               variation)

    def rank(p: Optional[MashupLayerPlan]) -> float:
        if p is None or not p.sections:
            return -1.0
        base = p.quality * (0.5 + 0.5 * min(1.0, p.coverage / max(msettings.layer_coverage, 1e-6)))
        # Stem-aware role steering; exactly 1.0 for unassigned files.
        return base * stem_role_prior(p.base_stem, p.overlay_stem)

    best = plan_ab if rank(plan_ab) >= rank(plan_ba) else plan_ba
    if best is None or not best.sections:
        raise ValueError(
            "No compatible sections found for layering. Try lowering the "
            "minimum section score or shortening the section length in "
            "Mashup settings.")
    log.info("Mashup roles: base=%s overlay=%s (quality %.2f, coverage %.0f%%)",
             best.base_path, best.overlay_path, best.quality, best.coverage * 100)
    return best


def _plan_with_roles(base_t: Track, over_t: Track,
                     rs: RenderSettings, ms: MashupSettings,
                     variation: int = 0
                     ) -> Optional[MashupLayerPlan]:
    base, over = base_t.analysis, over_t.analysis
    assert base is not None and over is not None
    notes: List[str] = []

    # Stem awareness: multiplier is exactly 1.0 unless BOTH files are labeled.
    base_stem = getattr(base_t, "stem_type", STEM_UNASSIGNED) or STEM_UNASSIGNED
    over_stem = getattr(over_t, "stem_type", STEM_UNASSIGNED) or STEM_UNASSIGNED
    stem_mult, stem_note = stem_pair_multiplier(base_stem, over_stem)
    if is_assigned(base_stem) or is_assigned(over_stem):
        notes.append(f"Stem-aware mode: base={base_stem}, overlay={over_stem}"
                     + (f" ({stem_note})" if stem_note else ""))

    # ---- global alignment targets ----------------------------------------
    target_bpm, ratio = compat.choose_target_bpm(
        base.effective_bpm, over.effective_bpm, rs.max_stretch_pct)
    residual = abs(np.log2(max(over.effective_bpm * ratio, 1e-6) / target_bpm))
    folded = min(residual, abs(residual - 1.0))
    if folded > 0.01:
        notes.append(f"Tempos differ beyond the stretch budget "
                     f"({base.effective_bpm:.0f} vs {over.effective_bpm:.0f} BPM); "
                     "layers won't fully beat-lock.")

    pitch = 0.0
    if rs.allow_pitch_shift and rs.max_pitch_semitones > 0:
        shift, _ = chroma_mod.best_transposition(base.effective_key,
                                                 over.effective_key,
                                                 rs.max_pitch_semitones)
        pitch = float(shift)
    # Scan candidate resampling ratios (tempo foldings x integer-semitone
    # consistency): a clean varispeed beats stretch+shift processing.
    alt = compat.scan_resample_alignment(
        target_bpm, over.effective_bpm, base.effective_key,
        over.effective_key, rs.max_stretch_pct,
        rs.max_pitch_semitones if rs.allow_pitch_shift else 0.0)
    if alt is not None and abs(np.log2(alt[0])) <= abs(np.log2(max(ratio, 1e-9))) + 0.06:
        ratio, pitch, detune = alt
        notes.append(f"Overlay aligned by CLEAN RESAMPLING (varispeed "
                     f"x{ratio:.4f}, {pitch:+.0f} st, detune {detune:.2f} st) "
                     "instead of stretch+pitch processing.")
    over_key = over.effective_key
    harmonic_global = 1.0 - chroma_mod.key_distance(
        base.effective_key,
        type(over_key)(tonic=(over_key.tonic + int(pitch)) % 12,
                       mode=over_key.mode, confidence=over_key.confidence))
    key_trust = min(base.effective_key.confidence, over_key.confidence)
    harmonic_global = key_trust * harmonic_global + (1.0 - key_trust) * 0.6

    # ---- windows -----------------------------------------------------------
    bars = ms.section_bars
    base_wins: List[_Window] = []
    over_wins: List[_Window] = []
    while bars >= 2:
        base_wins = extract_windows(base, bars, hop_bars=bars)      # tiling
        over_wins = extract_windows(over, bars, hop_bars=max(1, bars // 2))
        if base_wins and over_wins:
            break
        bars //= 2
    if not base_wins or not over_wins:
        return None
    if bars != ms.section_bars:
        notes.append(f"Tracks are short; section length reduced to {bars} bars.")

    # Overlay windows must survive stretching inside the overlay track
    over_wins = [w for w in over_wins if w.end <= over.duration - 0.25]
    if not over_wins:
        return None

    # ---- greedy placement along the base timeline ---------------------------
    from .linear import (LinearCursors, continuation_bonus, is_linear_vocal,
                         linear_candidate_windows)
    linear = is_linear_vocal(over_t)
    cursors = LinearCursors()
    if linear:
        notes.append("Linear Vocal Mode: overlay progresses through the "
                     "vocal chronologically, following its own structure.")
    picker = VariantPicker(variation)
    n_base = len(base_wins)
    target_layered = int(round(ms.layer_coverage * n_base))
    sections: List[MashupSection] = []
    consecutive = 0
    prev_over_end_i1: Optional[int] = None
    layered = 0

    for bi, bw in enumerate(base_wins):
        # Breathing space: keep the very first and last base windows clean,
        # and force a rest after too many consecutive layers.
        if bi == 0 or bi == n_base - 1 or consecutive >= ms.max_consecutive_sections:
            consecutive = 0
            prev_over_end_i1 = None
            continue
        if layered >= target_layered:
            break

        cand_wins = over_wins
        if linear:
            cand_wins = linear_candidate_windows(
                over_t, over_wins, None, cursors.get(over_t.path))
        scored: List[tuple] = []
        for ow in cand_wins:
            j = over_wins.index(ow)
            s, reason = score_vertical(bw, ow, harmonic_global, pitch)
            if linear:
                b = continuation_bonus(ow, cursors.get(over_t.path))
                if b:
                    s = min(1.0, s + b)
                    reason += ", linear vocal continues"
            if stem_mult != 1.0:
                s = float(np.clip(s * stem_mult, 0.0, 1.0))
                if stem_note:
                    reason += f", {stem_note}"
            if ms.prefer_continuity and prev_over_end_i1 is not None \
                    and ow.beat_i0 == prev_over_end_i1:
                s = min(1.0, s + 0.12)
                reason += ", continues previous phrase"
            scored.append((s, j, reason))

        if not scored:
            consecutive = 0
            prev_over_end_i1 = None
            continue
        best_score, best_j, best_reason = picker.choose(
            scored, score_of=lambda x: x[0])
        if best_score < ms.min_section_score:
            consecutive = 0
            prev_over_end_i1 = None
            continue

        ow = over_wins[best_j]
        sections.append(MashupSection(
            base_start=bw.start, base_end=bw.end,
            overlay_start=ow.start, overlay_end=ow.end,
            bars=bars, score=float(best_score), reason=best_reason))
        layered += 1
        consecutive += 1
        prev_over_end_i1 = ow.beat_i1
        if linear:
            cursors.advance(over_t.path, ow.beat_i1)

    if not sections:
        return None

    merged = merge_contiguous(sections)
    coverage = layered / max(n_base, 1)
    quality = float(np.mean([s.score for s in sections]))
    if coverage < ms.layer_coverage * 0.5:
        notes.append(f"Only {coverage:.0%} of the base could be layered at the "
                     "current minimum score; consider lowering it.")

    return MashupLayerPlan(
        base_path=base_t.path, overlay_path=over_t.path,
        base_stem=base_stem, overlay_stem=over_stem,
        target_bpm=float(target_bpm), overlay_stretch_ratio=float(ratio),
        overlay_pitch_shift=float(pitch), sections=merged,
        coverage=float(coverage), quality=quality, notes=notes)


def merge_contiguous(sections: Sequence[MashupSection],
                     tol: float = 0.08) -> List[MashupSection]:
    """Merge adjacent sections whose base AND overlay audio are contiguous,
    so a run of consecutive placements renders as one uninterrupted span."""
    out: List[MashupSection] = []
    for s in sections:
        if out:
            p = out[-1]
            if (abs(s.base_start - p.base_end) <= tol
                    and abs(s.overlay_start - p.overlay_end) <= tol):
                out[-1] = MashupSection(
                    base_start=p.base_start, base_end=s.base_end,
                    overlay_start=p.overlay_start, overlay_end=s.overlay_end,
                    bars=p.bars + s.bars,
                    score=(p.score * p.bars + s.score * s.bars) / (p.bars + s.bars),
                    reason=p.reason)
                continue
        out.append(MashupSection(**s.to_dict()))
    return out
