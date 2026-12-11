"""Remix mode planning.

The fourth workflow.  One chosen **base** track keeps its full structure and
identity; the app enhances it by layering compatible elements from any
number of **donor** tracks/stems where they fit best:

    * chorus/drop sections are the primary enhancement targets (hooks,
      vocal toplines, driving drums, supporting parts)
    * verses can optionally receive lighter additions
    * intros, outros, and breaks are left alone so the song still breathes
      and clearly remains *the base song*

Donors are globally stretched/pitch-shifted toward the base.  Placement uses
the same vertical-compatibility scorer and stem pair rules as Mashup and
Song Builder (stems make choices cleaner; unassigned tracks fall back to
careful full-track scoring).  "Swaps" are approximated the honest no-ML way:
a bass donor carves the base's low end out underneath it, drums keep their
kick and duck the base, see ``mixing.mashup_render.layer_overlay``.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from ..analysis import chroma as chroma_mod
from ..models.core import (STEM_UNASSIGNED, STEM_VOCALS, RemixPlacement,
                           RemixPlan, RemixSettings, RenderSettings, Track)
from ..utils.logging_setup import get_logger
from ..utils.stems import is_assigned
from . import compat
from .mashup import _Window, extract_windows, score_vertical, stem_pair_multiplier
from .linear import (LinearCursors, continuation_bonus, is_linear_vocal,
                     linear_candidate_windows)
from .songbuilder import _pair_harmonic
from .variation import VariantPicker

log = get_logger(__name__)

_STRONG_LABELS = {"chorus/drop", "drop", "chorus"}
_MEDIUM_LABELS = {"verse", "section", "bridge"}
_SKIP_LABELS = {"intro", "outro", "break"}


def plan_remix(base_track: Track, donor_tracks: List[Track],
               rs: RenderSettings,
               rxs: Optional[RemixSettings] = None,
               variation: int = 0) -> RemixPlan:
    """Plan a remix: keep ``base_track`` intact, enhance with donor parts."""
    rxs = rxs or RemixSettings()
    if not base_track.analyzed:
        raise ValueError("The base track must be analyzed first.")
    donors = [t for t in donor_tracks if t.analyzed and t.path != base_track.path]
    if not donors:
        raise ValueError("Remix needs at least one other analyzed track "
                         "to draw material from.")

    base = base_track.analysis
    base_stem = base_track.stem_type or STEM_UNASSIGNED
    picker = VariantPicker(variation)
    notes: List[str] = ["Base structure preserved EXACTLY: the original "
                        "timeline plays start to finish; sections are never "
                        "rearranged or rebuilt, donor parts are only "
                        "layered into it."]
    target_bpm = base.effective_bpm

    # ---- global donor alignment toward the base ----------------------------
    ratios: Dict[str, float] = {}
    pitches: Dict[str, float] = {base_track.path: 0.0}
    for d in donors:
        _, ratio = compat.choose_target_bpm(target_bpm,
                                            d.analysis.effective_bpm,
                                            rs.max_stretch_pct)
        shift = 0.0
        if rs.allow_pitch_shift and rs.max_pitch_semitones > 0:
            s, _ = chroma_mod.best_transposition(base.effective_key,
                                                 d.analysis.effective_key,
                                                 rs.max_pitch_semitones)
            shift = float(s)
        alt = compat.scan_resample_alignment(
            target_bpm, d.analysis.effective_bpm, base.effective_key,
            d.analysis.effective_key, rs.max_stretch_pct,
            rs.max_pitch_semitones if rs.allow_pitch_shift else 0.0)
        if alt is not None and abs(np.log2(alt[0])) \
                <= abs(np.log2(max(ratio, 1e-9))) + 0.06:
            ratio, shift, detune = alt
            notes.append(f"{d.display_name}: aligned by CLEAN RESAMPLING "
                         f"(varispeed x{ratio:.4f}, {shift:+.0f} st, "
                         f"detune {detune:.2f} st).")
        ratios[d.path] = float(ratio)
        pitches[d.path] = float(shift)
        eff = d.analysis.effective_bpm * ratio
        # half and double time lock too
        off = min(abs(np.log2(max(eff * m, 1e-6) / target_bpm)) for m in (0.5, 1.0, 2.0))
        if off > 0.015:
            notes.append(f"{d.display_name}: tempo beyond the stretch budget; "
                         "its parts won't fully beat-lock.")

    # ---- base windows with their structural labels ------------------------
    bars = rxs.section_bars
    base_wins: List[_Window] = []
    while bars >= 2:
        base_wins = extract_windows(base, bars, hop_bars=bars)   # tiled
        if base_wins:
            break
        bars //= 2
    if not base_wins:
        raise ValueError("The base track is too short for remix sections.")
    if bars != rxs.section_bars:
        notes.append(f"Base is short; enhancement sections reduced to {bars} bars.")

    def label_of(w: _Window) -> str:
        if not rxs.whole_song:
            mid = (w.start + w.end) / 2.0
            for seg in base.segments:
                if seg.start <= mid < seg.end:
                    return seg.label
            return "section"
        # A tile takes the label of the section it mostly overlaps, and a short chorus keeps a
        # tile of its own (the tile that holds at least half of it). The label under the tile's
        # midpoint alone would lose choruses shorter than a tile.
        length = max(w.end - w.start, 1e-9)
        share: Dict[str, float] = {}
        for seg in base.segments:
            over = min(w.end, seg.end) - max(w.start, seg.start)
            if over <= 0:
                continue
            share[seg.label] = share.get(seg.label, 0.0) + over
            if seg.label in _STRONG_LABELS and (
                    over >= 0.4 * length
                    or (over >= 0.5 * (seg.end - seg.start) and over >= 0.25 * length)):
                return seg.label
        if not share:
            return "section"
        return max(share, key=lambda k: share[k])

    linear_donors = [d for d in donors if is_linear_vocal(d)]
    if linear_donors:
        notes.append("Linear Vocal Mode: "
                     + ", ".join(d.display_name for d in linear_donors)
                     + " runs as an ongoing lead, verses are eligible for "
                       "it and its phrases progress in order.")

    labeled = [(w, label_of(w)) for w in base_wins]
    allow_medium = rxs.enhance_verses or bool(linear_donors)
    eligible = [(i, w, lab) for i, (w, lab) in enumerate(labeled)
                if lab in _STRONG_LABELS
                or (allow_medium and lab in _MEDIUM_LABELS)]
    if not eligible:
        # No strong sections detected, fall back to medium sections so a
        # remix is still possible on flat material.
        eligible = [(i, w, lab) for i, (w, lab) in enumerate(labeled)
                    if lab not in _SKIP_LABELS]
        if eligible:
            notes.append("No chorus/drop sections detected; enhancing "
                         "mid-energy sections instead.")
    if not eligible:
        raise ValueError("The base track has no sections eligible for "
                         "enhancement (only intro/outro/break detected).")

    budget = max(1, int(round(rxs.intensity * len(eligible))))
    # The sections that get a part are spread over the whole song, choruses and drops first,
    # so the last chorus is never the one left empty.
    chosen = _spread(eligible, budget) if rxs.whole_song else None
    spare = 0
    # where each chorus tile's parts came from, by the tile's place in its chorus, so a later
    # chorus is given the same material (the hook comes back, as it does in a song)
    runs = _chorus_places(eligible)
    hooks: Dict[Tuple[int, int], Tuple[str, int]] = {}

    # ---- donor windows -----------------------------------------------------
    donor_wins: Dict[str, List[_Window]] = {}
    for d in donors:
        wins = extract_windows(d.analysis, bars, hop_bars=max(1, bars // 2))
        wins = [w for w in wins if w.end <= d.analysis.duration - 0.25]
        if wins:
            donor_wins[d.path] = wins
    if not donor_wins:
        raise ValueError("No donor track is long enough for remix sections.")
    donors = [d for d in donors if d.path in donor_wins]

    # ---- placement ---------------------------------------------------------
    placements: List[RemixPlacement] = []
    placed_windows = 0
    prev: Dict[str, Optional[int]] = {d.path: None for d in donors}
    cursors = LinearCursors()
    parts_of: Dict[str, int] = {}

    for pos, (_i, bw, lab) in enumerate(eligible):
        if placed_windows >= budget:
            break
        if chosen is not None and pos not in chosen:
            if spare <= 0:
                continue
            spare -= 1          # a chosen section found no part: this one takes its turn
        strong = lab in _STRONG_LABELS
        place = runs.get(pos)
        # A medium window opened only by Linear Vocal Mode is reserved for
        # the linear vocal(s); other donors keep the user's verse setting.
        medium_linear_only = (not strong) and (not rxs.enhance_verses)
        n_layers = rxs.max_layers_strong if strong else 1
        used_paths: set = set()
        used_stems: set = set()
        placed_here = False
        for layer in range(n_layers):
            gate = rxs.min_score + 0.05 * layer
            scored: List[Tuple[float, Track, _Window, str]] = []
            for d in donors:
                if d.path in used_paths:
                    continue
                if is_assigned(d.stem_type) and d.stem_type in used_stems:
                    continue
                linear = is_linear_vocal(d)
                if medium_linear_only and not linear:
                    continue
                harmonic = _pair_harmonic(base_track, d, pitches)
                rel_shift = pitches.get(d.path, 0.0)
                mult, note = stem_pair_multiplier(base_stem, d.stem_type)
                d_wins = donor_wins[d.path]
                if linear:
                    d_wins = linear_candidate_windows(d, d_wins, lab,
                                                      cursors.get(d.path))
                for w in d_wins:
                    s, why = score_vertical(bw, w, harmonic, rel_shift)
                    s = float(np.clip(s * mult, 0.0, 1.0))
                    if note:
                        why += f", {note}"
                    if d.stem_type == STEM_VOCALS and strong:
                        s = min(1.0, s + 0.10)
                        why += ", vocal hook slot"
                    if rxs.prefer_continuity and prev.get(d.path) is not None \
                            and w.beat_i0 == prev[d.path]:
                        s = min(1.0, s + 0.10)
                        why += ", continues previous phrase"
                    if linear:
                        b = continuation_bonus(w, cursors.get(d.path))
                        if b:
                            s = min(1.0, s + b)
                            why += ", linear vocal continues"
                    elif rxs.repeat_choruses and place is not None \
                            and hooks.get((place, layer)) == (d.path, w.beat_i0):
                        s = min(1.0, s + 0.20) + 0.001
                        why += ", same part as the earlier chorus"
                    if rxs.whole_song and placed_windows and not parts_of.get(d.path):
                        # A song that has no part yet is favoured more with every section
                        # that went to the others, so every song the user added is heard.
                        s = min(1.0, s + min(0.10 + 0.05 * placed_windows, 0.35)) + 0.002
                        why += ", this song's first part"
                    scored.append((s, d, w, why))
            if not scored:
                break
            s, d, w, why = picker.choose(scored, score_of=lambda x: x[0])
            if s < gate:
                break
            placements.append(RemixPlacement(
                base_start=bw.start, base_end=bw.end, bars=bars,
                section_label=lab, donor_path=d.path, donor_stem=d.stem_type,
                donor_start=w.start, donor_end=w.end,
                score=float(min(s, 1.0)), reason=why))
            if place is not None and not is_linear_vocal(d):
                hooks.setdefault((place, layer), (d.path, w.beat_i0))
            used_paths.add(d.path)
            parts_of[d.path] = parts_of.get(d.path, 0) + 1
            if is_assigned(d.stem_type):
                used_stems.add(d.stem_type)
            prev[d.path] = w.beat_i1
            if is_linear_vocal(d):
                cursors.advance(d.path, w.beat_i1)
            placed_here = True
        if placed_here:
            placed_windows += 1
        else:
            spare += 1
            for d in donors:
                prev[d.path] = None

    if not placements:
        raise ValueError(
            "No donor parts cleared the compatibility gate. Try lowering the "
            "minimum score or enabling verse enhancement in Remix settings.")

    placements = merge_contiguous_placements(placements)
    quality = float(np.mean([p.score for p in placements]))
    return RemixPlan(base_path=base_track.path, base_stem=base_stem,
                     target_bpm=float(target_bpm), donor_ratios=ratios,
                     donor_pitches=pitches, placements=placements,
                     quality=quality, notes=notes)


def _spread(eligible, budget: int) -> set:
    """Which of the eligible sections get a part: ``budget`` of them, evenly over the song, the
    choruses and drops before the verses. Positions in ``eligible``."""
    strong = [pos for pos, (_i, _w, lab) in enumerate(eligible) if lab in _STRONG_LABELS]
    medium = [pos for pos, (_i, _w, lab) in enumerate(eligible) if lab not in _STRONG_LABELS]

    def evenly(group, count):
        count = min(max(count, 0), len(group))
        return {group[int((j + 0.5) * len(group) / count)] for j in range(count)}

    picked = evenly(strong, budget)
    return picked | evenly(medium, budget - len(picked))


def _chorus_places(eligible) -> Dict[int, int]:
    """For every chorus or drop section, its place in its own chorus (0 for the chorus's first
    tile, 1 for the next...), by position in ``eligible``. Tiles that follow each other in the
    song are one chorus."""
    places: Dict[int, int] = {}
    last_tile, place = None, 0
    for pos, (i, _w, lab) in enumerate(eligible):
        if lab not in _STRONG_LABELS:
            last_tile = None
            continue
        place = place + 1 if last_tile is not None and i == last_tile + 1 else 0
        places[pos] = place
        last_tile = i
    return places


def merge_contiguous_placements(placements: List[RemixPlacement],
                                tol: float = 0.08) -> List[RemixPlacement]:
    """Merge adjacent placements when the same donor's audio continues
    contiguously across contiguous base regions."""
    out: List[RemixPlacement] = []
    for p in placements:
        if out:
            q = out[-1]
            if (q.donor_path == p.donor_path
                    and abs(p.base_start - q.base_end) <= tol
                    and abs(p.donor_start - q.donor_end) <= tol):
                out[-1] = RemixPlacement(
                    base_start=q.base_start, base_end=p.base_end,
                    bars=q.bars + p.bars, section_label=q.section_label,
                    donor_path=q.donor_path, donor_stem=q.donor_stem,
                    donor_start=q.donor_start, donor_end=p.donor_end,
                    score=(q.score * q.bars + p.score * p.bars)
                          / (q.bars + p.bars),
                    reason=q.reason)
                continue
        out.append(RemixPlacement(**p.to_dict()))
    return out
