"""Song Builder (Arrangement) mode planning.

A third, separate workflow.  Instead of handing off between songs
(transitions) or layering one song on another (mashup), it composes a
**brand-new song** from the best material across all input tracks:

    1. Pick an *anchor* track (best backbone by stem type, then duration);
       its tempo and key become the global targets.  Every other track gets
       a global stretch ratio (clamped) and pitch shift toward the anchor.
    2. Walk a song-structure template (intro → verse → chorus → …).  For
       every slot, choose the base window, across ALL tracks, that best
       matches the slot's target energy, suits the base role by stem type,
       flows from the previous slot, and hasn't been overused.
    3. Repetition makes it a song, not a collage: the first time a repeating
       label (verse, chorus) is filled, its choice is locked and reused for
       every later occurrence of that label.
    4. Inside layer-friendly slots (chorus/drop/bridge, and verses only for
       exceptional matches), add mashup-style overlays from OTHER tracks
       using the mashup vertical-compatibility scorer and stem pair rules.
       Choruses may stack a second overlay (e.g. drums + vocals over an
       instrumental) when stems differ and the score clears a higher bar.

Reuses ``matching.mashup`` scoring so stem behavior stays consistent, and
degrades gracefully to pure energy/harmony heuristics when stems are
unassigned.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from ..analysis import chroma as chroma_mod
from ..models.core import (STEM_BASS, STEM_DRUMS, STEM_INSTRUMENTAL,
                           STEM_MIXTURE, STEM_OTHER, STEM_UNASSIGNED,
                           STEM_VOCALS, KeyEstimate, RenderSettings,
                           SongBuilderSettings, SongOverlay, SongPlan,
                           SongSection, Track)
from ..utils.logging_setup import get_logger
from ..utils.stems import is_assigned
from . import compat
from .linear import (LinearCursors, continuation_bonus, is_linear_vocal,
                     linear_candidate_windows)
from .mashup import _Window, extract_windows, score_vertical, stem_pair_multiplier
from .variation import VariantPicker

log = get_logger(__name__)

# Target relative energy per structural label (against each track's own 0..1
# normalized energy curve).
_ENERGY_TARGETS = {
    "intro": 0.30, "verse": 0.55, "chorus": 0.90, "drop": 0.90,
    "break": 0.35, "bridge": 0.50, "outro": 0.25,
}
_LAYER_LABELS = {"chorus", "drop", "bridge"}          # overlays welcome
_SOFT_LAYER_LABELS = {"verse"}                        # overlays only if excellent
_REPEATING_LABELS = {"verse", "chorus", "drop"}       # lock & reuse choices

# How well each stem suits the BASE role of a section (unassigned = neutral).
_BASE_STEM_FIT = {
    STEM_INSTRUMENTAL: 1.00, STEM_MIXTURE: 0.90, STEM_DRUMS: 0.85,
    STEM_UNASSIGNED: 0.70, STEM_OTHER: 0.60, STEM_BASS: 0.35,
    STEM_VOCALS: 0.25,
}


def plan_song(tracks: List[Track], rs: RenderSettings,
              ss: Optional[SongBuilderSettings] = None,
              progress=lambda p, t="": None,
              variation: int = 0) -> SongPlan:
    """Build a full-song arrangement plan from analyzed tracks.

    ``variation`` > 0 explores different near-best choices (VariantPicker).
    When ``ss.base_track_path`` is set, that track is preserved as the
    backbone of every section: the arrangement walks the base's own timeline
    (a chronology bias keeps its identity intact) and other tracks contribute
    layers only, especially vocals, placed where they fit naturally.
    """
    ss = ss or SongBuilderSettings()
    analyzed = [t for t in tracks if t.analyzed]
    if len(analyzed) < 2:
        raise ValueError("Song Builder needs at least two analyzed tracks.")
    labels = ss.labels()
    if not labels:
        raise ValueError("The song structure is empty. Check Song Builder settings.")

    notes: List[str] = []
    picker = VariantPicker(variation)

    # ---- preserved base (optional) -----------------------------------------
    preserve: Optional[Track] = None
    if ss.base_track_path:
        preserve = next((t for t in analyzed if t.path == ss.base_track_path),
                        None)
        if preserve is None:
            notes.append("Configured base track is not loaded/analyzed; "
                         "building freely instead.")
        else:
            notes.append("Preserving base track: sections come from it in "
                         "order; other tracks contribute layers only.")

    # ---- 1. anchor, global tempo/key targets ------------------------------
    if preserve is not None:
        anchor = preserve
    else:
        anchor = max(analyzed, key=lambda t: (
            _BASE_STEM_FIT.get(t.stem_type, 0.7), t.analysis.duration))
    target_bpm = anchor.analysis.effective_bpm
    ratios: Dict[str, float] = {}
    pitches: Dict[str, float] = {}
    for t in analyzed:
        _, ratio = compat.choose_target_bpm(target_bpm, t.analysis.effective_bpm,
                                            rs.max_stretch_pct)
        shift = 0.0
        if rs.allow_pitch_shift and rs.max_pitch_semitones > 0 and t is not anchor:
            s, _ = chroma_mod.best_transposition(anchor.analysis.effective_key,
                                                 t.analysis.effective_key,
                                                 rs.max_pitch_semitones)
            shift = float(s)
        if t is not anchor:
            alt = compat.scan_resample_alignment(
                target_bpm, t.analysis.effective_bpm,
                anchor.analysis.effective_key, t.analysis.effective_key,
                rs.max_stretch_pct,
                rs.max_pitch_semitones if rs.allow_pitch_shift else 0.0)
            if alt is not None and abs(np.log2(alt[0])) \
                    <= abs(np.log2(max(ratio, 1e-9))) + 0.06:
                ratio, shift, detune = alt
                notes.append(f"{t.display_name}: aligned by CLEAN RESAMPLING "
                             f"(varispeed x{ratio:.4f}, {shift:+.0f} st, "
                             f"detune {detune:.2f} st).")
        ratios[t.path] = float(ratio)
        pitches[t.path] = float(shift)
        eff = t.analysis.effective_bpm * ratio
        if abs(np.log2(max(eff, 1e-6) / target_bpm)) > 0.015:
            notes.append(f"{t.display_name}: tempo beyond stretch budget; "
                         "its sections won't fully beat-lock.")
    progress(0.1, f"Anchor: {anchor.display_name} @ {target_bpm:.0f} BPM")

    # ---- 2. windows per (track, bars) with graceful shrinking --------------
    win_cache: Dict[Tuple[str, int], List[_Window]] = {}

    def windows_of(t: Track, bars: int) -> Tuple[List[_Window], int]:
        b = bars
        while b >= 2:
            key = (t.path, b)
            if key not in win_cache:
                win_cache[key] = extract_windows(t.analysis, b,
                                                 hop_bars=max(1, b // 2))
            if win_cache[key]:
                return win_cache[key], b
            b //= 2
        return [], bars

    # ---- 3. fill the structure ----------------------------------------------
    sections: List[SongSection] = []
    group_choice: Dict[str, tuple] = {}    # label -> (section, bw, base_t, bars)
    use_count: Dict[Tuple[str, int, int], int] = {}   # (path, beat_i0, bars)
    prev_base_path: Optional[str] = None
    cursors = LinearCursors()
    linear_tracks = [t for t in analyzed if is_linear_vocal(t)]
    if linear_tracks:
        notes.append("Linear Vocal Mode: "
                     + ", ".join(t.display_name for t in linear_tracks)
                     + " flows chronologically, verses progress, the chorus "
                       "hook repeats.")

    for li, label in enumerate(labels):
        progress(0.15 + 0.75 * li / len(labels), f"Arranging {label}…")
        if label in group_choice:
            src, src_bw, src_base_t, src_bars = group_choice[label]
            clone = SongSection.from_dict(src.to_dict())
            clone.reason += " (repeat of earlier " + label + ")"
            if label not in ("chorus", "drop") and linear_tracks \
                    and ss.enable_layering:
                # Verse-type repeats: the linear vocal ADVANCES to its next
                # matching phrase instead of repeating verse 1's line.
                linear_paths = {t.path for t in linear_tracks}
                clone.overlays = [o for o in clone.overlays
                                  if o.path not in linear_paths]
                gate = ss.layer_min_score + 0.10
                _add_overlays(clone, src_bw, src_base_t, linear_tracks,
                              pitches, src_bars, windows_of, gate, 1, label,
                              picker, cursors)
            else:
                # Chorus/drop repeats keep the exact hook; still move the
                # linear cursor past it so later verses continue onward.
                for o in clone.overlays:
                    t = next((x for x in analyzed if x.path == o.path), None)
                    if t is not None and is_linear_vocal(t):
                        wins, _ = windows_of(t, clone.bars)
                        for w in wins:
                            if abs(w.start - o.start) < 1e-6:
                                cursors.advance(t.path, w.beat_i1)
                                break
            sections.append(clone)
            prev_base_path = clone.base_path
            continue

        bars = ss.bars_for(label)
        target_e = _ENERGY_TARGETS.get(label, 0.5)

        # Base eligibility: with a preserved base, EVERY section comes from
        # it.  Otherwise vocal/bass stems are toplines and low-end support,
        # not backbones, exclude them whenever any better-suited track
        # exists (unassigned tracks always qualify).
        if preserve is not None:
            base_pool = [preserve]
        else:
            base_pool = [t for t in analyzed
                         if _BASE_STEM_FIT.get(t.stem_type, 0.7) >= 0.5]
            if not base_pool:
                base_pool = analyzed

        # -- base choice across all eligible tracks --
        expected_pos = li / max(1, len(labels) - 1)
        scored_bases: List[Tuple[float, Track, _Window, int, str]] = []
        for t in base_pool:
            wins, eff_bars = windows_of(t, bars)
            fit_stem = _BASE_STEM_FIT.get(t.stem_type, 0.7)
            dur = max(t.analysis.duration, 1e-6)
            for w in wins:
                energy_fit = float(np.clip(1.0 - abs(w.energy - target_e) / 0.6,
                                           0.0, 1.0))
                solidity = float(np.clip(w.energy / 0.20, 0.0, 1.0)) \
                    if label not in ("intro", "outro", "break") else 1.0
                flow = 1.0 if t.path == prev_base_path else 0.0
                reuse_pen = 0.20 * use_count.get((t.path, w.beat_i0, eff_bars), 0)
                score = (0.45 * energy_fit + 0.20 * fit_stem + 0.15 * flow
                         + 0.20 * solidity - reuse_pen)
                if preserve is not None:
                    # Chronology bias keeps the preserved song's own shape:
                    # section i of the new song favors material around the
                    # same relative position in the base.
                    pos = ((w.start + w.end) / 2.0) / dur
                    score += 0.35 * float(np.clip(
                        1.0 - abs(pos - expected_pos) / 0.5, 0.0, 1.0))
                reason = (f"energy {w.energy:.2f} vs target {target_e:.2f}"
                          + (f", {t.stem_type} base" if is_assigned(t.stem_type) else ""))
                scored_bases.append((score, t, w, eff_bars, reason))
        if not scored_bases:
            raise ValueError("Could not find usable sections; tracks may be "
                             "too short for the configured bar lengths.")
        score, base_t, bw, eff_bars, reason = picker.choose(
            scored_bases, score_of=lambda x: x[0])
        use_count[(base_t.path, bw.beat_i0, eff_bars)] = \
            use_count.get((base_t.path, bw.beat_i0, eff_bars), 0) + 1

        section = SongSection(
            label=label, bars=eff_bars, base_path=base_t.path,
            base_stem=base_t.stem_type, base_start=bw.start, base_end=bw.end,
            score=float(np.clip(score, 0.0, 1.0)), reason=reason)
        if eff_bars != bars:
            section.reason += f" (shortened to {eff_bars} bars)"

        # -- overlays (mashup-style) inside layer-friendly slots --
        if ss.enable_layering and (label in _LAYER_LABELS
                                   or label in _SOFT_LAYER_LABELS):
            gate = ss.layer_min_score + (0.10 if label in _SOFT_LAYER_LABELS else 0.0)
            n_slots = ss.max_chorus_overlays if label in ("chorus", "drop") else 1
            _add_overlays(section, bw, base_t, analyzed, pitches, eff_bars,
                          windows_of, gate, n_slots, label, picker, cursors)

        if label in _REPEATING_LABELS:
            group_choice[label] = (section, bw, base_t, eff_bars)
        sections.append(section)
        prev_base_path = base_t.path

    layered = sum(1 for s in sections if s.overlays)
    if ss.enable_layering and layered == 0:
        notes.append("No sections cleared the layering score gate; the song "
                     "is stitched without overlaps. Consider lowering the "
                     "layer minimum score.")
    plan = SongPlan(target_bpm=float(target_bpm), anchor_path=anchor.path,
                    track_ratios=ratios, track_pitches=pitches,
                    sections=sections, notes=notes)
    log.info("Song plan: %s (%d/%d sections layered)",
             " → ".join(labels), layered, len(sections))
    progress(0.95, "Arrangement complete")
    return plan


def _add_overlays(section: SongSection, bw: _Window, base_t: Track,
                  analyzed: List[Track], pitches: Dict[str, float],
                  bars: int, windows_of, gate: float, n_slots: int,
                  label: str, picker: Optional[VariantPicker] = None,
                  cursors: Optional[LinearCursors] = None) -> None:
    """Attach up to ``n_slots`` overlays from other tracks to a section."""
    picker = picker or VariantPicker(0)
    cursors = cursors or LinearCursors()
    used_paths = {base_t.path}
    used_stems: set = set()
    for slot in range(n_slots):
        slot_gate = gate + (0.05 * slot)      # each extra layer must earn more
        scored: List[Tuple[float, Track, _Window, str]] = []
        for t in analyzed:
            if t.path in used_paths:
                continue
            if is_assigned(t.stem_type) and t.stem_type in used_stems:
                continue                       # stack different roles, not twins
            wins, _ = windows_of(t, bars)
            if not wins:
                continue
            linear = is_linear_vocal(t)
            if linear:
                wins = linear_candidate_windows(t, wins, label,
                                                cursors.get(t.path))
            harmonic = _pair_harmonic(base_t, t, pitches)
            rel_shift = pitches.get(t.path, 0.0) - pitches.get(base_t.path, 0.0)
            mult, note = stem_pair_multiplier(base_t.stem_type, t.stem_type)
            for w in wins:
                s, why = score_vertical(bw, w, harmonic, rel_shift)
                s = float(np.clip(s * mult, 0.0, 1.0))
                if note:
                    why += f", {note}"
                if t.stem_type == STEM_VOCALS and label in ("chorus", "drop"):
                    s = min(1.0, s + 0.10)
                    why += ", vocal hook slot"
                if linear:
                    b = continuation_bonus(w, cursors.get(t.path))
                    if b:
                        s = min(1.0, s + b)
                        why += ", linear vocal continues"
                scored.append((s, t, w, why))
        if not scored:
            break
        s, t, w, why = picker.choose(scored, score_of=lambda x: x[0])
        if s < slot_gate:
            break
        section.overlays.append(SongOverlay(
            path=t.path, stem=t.stem_type, start=w.start, end=w.end,
            score=s, reason=why))
        used_paths.add(t.path)
        if is_assigned(t.stem_type):
            used_stems.add(t.stem_type)
        if is_linear_vocal(t):
            cursors.advance(t.path, w.beat_i1)


def _pair_harmonic(base_t: Track, over_t: Track,
                   pitches: Dict[str, float]) -> float:
    """Global harmonic agreement between two tracks AFTER their planned
    per-track pitch shifts toward the anchor key."""
    kb = _shifted_key(base_t.analysis.effective_key,
                      pitches.get(base_t.path, 0.0))
    ko = _shifted_key(over_t.analysis.effective_key,
                      pitches.get(over_t.path, 0.0))
    h = 1.0 - chroma_mod.key_distance(kb, ko)
    trust = min(kb.confidence, ko.confidence)
    return trust * h + (1.0 - trust) * 0.6


def _shifted_key(k: KeyEstimate, semitones: float) -> KeyEstimate:
    return KeyEstimate(tonic=(k.tonic + int(round(semitones))) % 12,
                       mode=k.mode, confidence=k.confidence)
