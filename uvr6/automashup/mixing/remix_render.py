"""Rendering for Remix mode.

The base track is rendered start-to-finish, untouched except where donor
placements layer onto it via the same stem-aware ``layer_overlay`` used by
Mashup and Song Builder.  Each donor is prepared once (resampled, globally
stretched and pitch-shifted toward the base).  The output is exactly the
base's length: a remix of the song, not a reconstruction of it.
"""
from __future__ import annotations

import os
from typing import Callable, Dict, Optional

import numpy as np

from ..audio import dsp, stretch
from ..audio.io import load_audio
from ..models.core import (ExportMetadata, MashupSettings, RemixPlan,
                           RenderSettings, Track)
from ..utils.config import APP_VERSION
from ..utils.logging_setup import get_logger, timed
from . import filters
from .mashup_render import layer_overlay
from .render import RenderResult, _prepare, _stretch_track

log = get_logger(__name__)

ProgressFn = Callable[[float, str], None]


def _noop(_p: float, _t: str = "") -> None:
    pass


def _prepare_donors(plan: RemixPlan, tracks_by_path: Dict[str, Track],
                    rs: RenderSettings, needed, progress: ProgressFn,
                    p0: float, p1: float, donor_audio=None, donor_stretch=None) -> Dict[str, np.ndarray]:
    prepared: Dict[str, np.ndarray] = {}
    methods: Dict[str, str] = {}
    needed = sorted(needed)
    for i, path in enumerate(needed):
        t = tracks_by_path.get(path)
        if t is None:
            raise ValueError(f"Remix plan references a removed track: {path}")
        progress(p0 + (p1 - p0) * i / max(len(needed), 1),
                 f"Preparing {t.display_name}…")
        # UVR6: a remix track's own audio may be given (Remix Drums off: the song without its drums)
        given = (donor_audio or {}).get(path)
        x = _prepare(given if given is not None else load_audio(path), rs)
        ratio = plan.donor_ratios.get(path, 1.0)
        pitch = plan.donor_pitches.get(path, 0.0) if rs.allow_pitch_shift else 0.0
        done = None
        # UVR6: the caller may stretch a remix track itself (Stem-aware). Only where Rubber
        # Band would run: a clean resample stays a clean resample
        if (donor_stretch is not None and rs.stretch_backend != "builtin" and stretch.rubberband_available()
                and stretch.predict_alignment(ratio, pitch).startswith("time-stretch")):
            low = p0 + (p1 - p0) * i / max(len(needed), 1)
            high = p0 + (p1 - p0) * (i + 1) / max(len(needed), 1)
            with timed(log, f"prepare {t.display_name} x{ratio:.3f} {pitch:+.0f}st (stem-aware)"):
                done = donor_stretch(path, x, rs.output_sr, ratio, pitch,
                                     lambda f, low=low, high=high: progress(low + (high - low) * min(max(float(f), 0.0), 1.0), ""))
        if done is not None:
            x, method = np.ascontiguousarray(done, dtype=np.float32), "rubberband (stem-aware)"
        else:
            with timed(log, f"prepare {t.display_name} x{ratio:.3f} {pitch:+.0f}st"):
                x, method = _stretch_track(x, rs.output_sr, ratio, pitch,
                                           rs.allow_pitch_shift,
                                           backend=rs.stretch_backend)
        prepared[path] = x
        methods[path] = method
    return prepared, methods


SEAMLESS_LONGEST_FADE_S = 2.5     # a fade out longer than this (a slow song's bar) is half a bar
SEAMLESS_TOUCH_S = 0.05           # two parts this close count as one after the other


def join_continuous(ordered, ratios: Dict[str, float]):
    """Seamless edges: parts from the same song (and stem) where the second carries on its audio exactly
    where the first stops, joined into one part, so nothing fades out and back in where the music simply
    goes on."""
    import dataclasses

    joined = []
    for pl in ordered:
        last = joined[-1] if joined else None
        if last is not None and last.donor_path == pl.donor_path and last.donor_stem == pl.donor_stem:
            ratio = max(float(ratios.get(pl.donor_path, 1.0)), 1e-9)
            touches = abs(pl.base_start - last.base_end) <= SEAMLESS_TOUCH_S
            carries_on = abs(pl.donor_start / ratio - (last.donor_start / ratio + (last.base_end - last.base_start))) \
                <= SEAMLESS_TOUCH_S
            if touches and carries_on:
                joined[-1] = dataclasses.replace(last, base_end=pl.base_end, donor_end=pl.donor_end,
                                                 bars=int(last.bars) + int(pl.bars))
                continue
        joined.append(pl)
    return joined


def _beats_per_bar(track) -> int:
    grid = getattr(getattr(track, "analysis", None), "beat_grid", None)
    return max(1, int(getattr(grid, "beats_per_bar", 4) or 4))


def seamless_edges(ordered, i, pl, b0: int, b1: int, o0: int, sr: int, bar_period: float, beats_per_bar: int):
    """Seamless edges (UVR6), so that no seam is heard where a layered track starts or stops:
    (pre roll, fade in, fade out) in samples for placement ``i``.

    The part comes in over the beat before its start (its own audio from just before), so its first
    downbeat lands whole, and leaves over its last bar (half a bar when a bar is longer than
    SEAMLESS_LONGEST_FADE_S), equal power, ending on the bar line where it ends. When another part starts
    right where this one ends, this one leaves over its last beat instead, while the next one comes in over
    that same beat: an equal power crossfade before the bar line, never a dip between them. The pre roll
    never reaches before the song, before the remix track's own audio, or into a part from the same song
    still playing there. Every fade out ends on this part's end, so it never cuts into the next one."""
    beat = bar_period / max(1, beats_per_bar)
    near = int(round(SEAMLESS_TOUCH_S * sr))
    pre = int(round(beat * sr))
    pre = min(pre, b0, o0)
    for q in ordered[:i]:
        if q.donor_path == pl.donor_path and int(round(q.base_end * sr)) > b0 + near:
            pre = 0                 # the same song is still playing there: no second copy of it
    pre = max(0, pre)
    span = b1 - b0
    out_s = bar_period if bar_period <= SEAMLESS_LONGEST_FADE_S else bar_period / 2.0
    if any(abs(int(round(q.base_start * sr)) - b1) <= near for q in ordered[i + 1:]):
        out_s = beat                # the next part takes over here: a crossfade over the last beat
    fade_out_n = int(min(round(out_s * sr), span // 2))
    # with no room before the part, it comes in over its own first beat
    fade_in_n = pre if pre >= 32 else int(min(round(beat * sr), span // 4))
    return pre, fade_in_n, fade_out_n


def render_remix(plan: RemixPlan, tracks_by_path: Dict[str, Track],
                 rs: RenderSettings, ms: Optional[MashupSettings] = None,
                 progress: ProgressFn = _noop,
                 donor_gain_db: Optional[Dict[str, float]] = None,
                 donor_audio: Optional[Dict[str, object]] = None,
                 donor_stretch=None) -> RenderResult:
    """``donor_gain_db`` (UVR6): a remix track's level in dB, applied to every part placed from it
    after AutoMashup's own leveling (0 or missing: AutoMashup's own level). ``donor_audio`` (UVR6): the
    audio to place for a remix track instead of its file (a LoadedAudio), the plan unchanged.
    ``donor_stretch`` (UVR6): ``(path, audio, rate, ratio, semitones, progress)`` that returns the remix
    track stretched and shifted, or None to leave it to the usual render."""
    ms = ms or MashupSettings()
    donor_gain_db = donor_gain_db or {}
    sr = rs.output_sr
    base_t = tracks_by_path.get(plan.base_path)
    if base_t is None:
        raise ValueError("Remix plan references a removed base track.")
    if not plan.placements:
        raise ValueError("Remix plan has no placements.")

    progress(0.03, f"Loading base: {base_t.display_name}…")
    out = _prepare(load_audio(base_t.path), rs).copy()

    donor_paths = {p.donor_path for p in plan.placements}
    prepared, methods = _prepare_donors(plan, tracks_by_path, rs, donor_paths,
                                        progress, 0.10, 0.50, donor_audio=donor_audio,
                                        donor_stretch=donor_stretch)

    meta = ExportMetadata(render_settings={**rs.to_dict(),
                                           "mashup": ms.to_dict(),
                                           "mode": "remix"},
                          app_version=APP_VERSION)
    meta.source_files = [plan.base_path] + sorted(donor_paths)
    for path in meta.source_files:
        t = tracks_by_path[path]
        if t.analysis:
            meta.bpm_estimates[t.display_name] = round(t.analysis.effective_bpm, 2)
            meta.key_estimates[t.display_name] = t.analysis.key.name
        meta.stretch_ratios[t.display_name] = round(
            plan.donor_ratios.get(path, 1.0), 4)
        meta.stretch_methods[t.display_name] = methods.get(path, "none")
        meta.pitch_shifts[t.display_name] = round(
            plan.donor_pitches.get(path, 0.0), 2)

    bar_period = 4 * 60.0 / max(plan.target_bpm, 1e-3)
    if base_t.analysis:
        bar_period = (base_t.analysis.beat_grid.beats_per_bar
                      * base_t.analysis.beat_grid.beat_period) or bar_period

    ordered = sorted(plan.placements, key=lambda p: p.base_start)
    if getattr(ms, "seamless_edges", False):
        ordered = join_continuous(ordered, plan.donor_ratios)
    for i, pl in enumerate(ordered):
        progress(0.5 + 0.4 * i / len(ordered),
                 f"Enhancing {pl.section_label} "
                 f"({pl.base_start:.0f}s–{pl.base_end:.0f}s)…")
        b0 = int(round(pl.base_start * sr))
        b1 = min(int(round(pl.base_end * sr)), out.shape[0])
        if b1 - b0 < 32:
            continue
        ratio = plan.donor_ratios.get(pl.donor_path, 1.0)
        o0 = int(round(pl.donor_start / max(ratio, 1e-9) * sr))
        pre, fade_in_n, fade_out_n = 0, None, None
        if getattr(ms, "seamless_edges", False):
            pre, fade_in_n, fade_out_n = seamless_edges(ordered, i, pl, b0, b1, o0, sr, bar_period,
                                                        _beats_per_bar(base_t))
        seg = prepared[pl.donor_path][o0 - pre:o0 + (b1 - b0)]
        if seg.shape[0] < (b1 - b0) + pre:
            pad = [(0, (b1 - b0) + pre - seg.shape[0])] + [(0, 0)] * (seg.ndim - 1)
            seg = np.pad(seg, pad)
        out[b0 - pre:b1] = layer_overlay(out[b0 - pre:b1], seg, sr, ms, bar_period,
                                         base_stem=plan.base_stem,
                                         overlay_stem=pl.donor_stem,
                                         level_db=float(donor_gain_db.get(pl.donor_path, 0.0)),
                                         fade_in_n=fade_in_n, fade_out_n=fade_out_n)
        meta.transition_timings.append({
            "index": i, "type": "remix_placement",
            "section": pl.section_label,
            "base_start_s": round(pl.base_start, 3),
            "base_end_s": round(pl.base_end, 3),
            "donor": os.path.basename(pl.donor_path),
            "donor_stem": pl.donor_stem,
            "donor_start_s": round(pl.donor_start, 3),
            "bars": pl.bars,
            "score": round(pl.score, 3),
            "reason": pl.reason,
        })
    meta.chosen_segments.append({
        "mode": "remix",
        "base": base_t.display_name,
        "base_stem": plan.base_stem,
        "target_bpm": round(plan.target_bpm, 2),
        "donors": [os.path.basename(p) for p in sorted(donor_paths)],
        "placements": len(plan.placements),
    })

    if rs.trim_silence:
        s, e = dsp.trim_silence_bounds(out, sr)
        out = out[s:e]
    progress(0.94, "Final mixdown…")
    out = dsp.micro_fade(out, sr, ms=10.0)
    if rs.normalize_output:
        out = filters.prevent_clipping(out, rs.target_peak_dbfs, normalize=True)
    else:
        # UVR6: prevent_clipping turns the whole remix down until its single loudest peak sits
        # at the ceiling, so a few loud layered moments would make the remix much quieter than
        # its main track. UVR's own look ahead limiter holds the peaks at the same ceiling
        # instead: the main track keeps its level wherever nothing is layered.
        from uvr6.audio.levels import limit

        out, _ = limit(np.ascontiguousarray(out, dtype=np.float32), sr, ceiling_db=rs.target_peak_dbfs)
    progress(1.0, "Remix render complete")
    return RenderResult(samples=out, sample_rate=sr, metadata=meta)


def render_remix_section_preview(plan: RemixPlan,
                                 tracks_by_path: Dict[str, Track],
                                 placement_index: int,
                                 rs: RenderSettings,
                                 ms: Optional[MashupSettings] = None,
                                 context_bars: float = 1.0,
                                 progress: ProgressFn = _noop) -> RenderResult:
    """Render one placement (with a bar of base context on each side)."""
    ms = ms or MashupSettings()
    sr = rs.output_sr
    if not (0 <= placement_index < len(plan.placements)):
        raise ValueError("Invalid placement index.")
    pl = plan.placements[placement_index]
    base_t = tracks_by_path.get(plan.base_path)
    donor_t = tracks_by_path.get(pl.donor_path)
    if base_t is None or donor_t is None:
        raise ValueError("Remix plan references removed tracks.")

    progress(0.05, "Loading preview audio…")
    base = _prepare(load_audio(base_t.path), rs)
    donor = _prepare(load_audio(donor_t.path), rs)

    bar_period = 4 * 60.0 / max(plan.target_bpm, 1e-3)
    if base_t.analysis:
        bar_period = (base_t.analysis.beat_grid.beats_per_bar
                      * base_t.analysis.beat_grid.beat_period) or bar_period
    ctx = int(context_bars * bar_period * sr)

    b0 = int(round(pl.base_start * sr))
    b1 = min(int(round(pl.base_end * sr)), base.shape[0])
    n = b1 - b0
    if n < 32:
        raise ValueError("Placement too short to preview.")

    ratio = plan.donor_ratios.get(pl.donor_path, 1.0)
    pitch = plan.donor_pitches.get(pl.donor_path, 0.0) \
        if rs.allow_pitch_shift else 0.0
    o0_orig = int(round(pl.donor_start * sr))
    need = int(n * ratio) + sr
    d_slice = donor[max(0, o0_orig):o0_orig + need]
    progress(0.4, "Aligning donor slice…")
    d_slice, _ = _stretch_track(d_slice, sr, ratio, pitch,
                                rs.allow_pitch_shift,
                                backend=rs.stretch_backend)
    seg = d_slice[:n]
    if seg.shape[0] < n:
        pad = [(0, n - seg.shape[0])] + [(0, 0)] * (seg.ndim - 1)
        seg = np.pad(seg, pad)

    progress(0.7, "Layering preview…")
    layered = layer_overlay(base[b0:b1], seg, sr, ms, bar_period,
                            base_stem=plan.base_stem,
                            overlay_stem=pl.donor_stem)
    out = np.concatenate([base[max(0, b0 - ctx):b0], layered,
                          base[b1:min(base.shape[0], b1 + ctx)]], axis=0)
    out = dsp.micro_fade(out, sr, ms=15.0)
    out = filters.prevent_clipping(out, rs.target_peak_dbfs, normalize=True)
    progress(1.0, "Preview ready")
    return RenderResult(samples=out, sample_rate=sr)
