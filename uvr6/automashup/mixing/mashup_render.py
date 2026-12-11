"""Rendering for Mashup (Combine Tracks) mode.

The base track is the continuous backbone; overlay spans from the plan are
stretched/pitched to the global targets, band-limited, level-matched, edge-
faded, and summed on top while the base ducks slightly underneath.  The
result is one combined song, not a handoff.

This module is independent of the transition renderer in ``render.py``.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np

from ..audio import dsp, stretch
from ..audio.io import load_audio
from ..models.core import (STEM_BASS, STEM_DRUMS, STEM_MIXTURE,
                           STEM_UNASSIGNED, STEM_VOCALS, ExportMetadata,
                           MashupLayerPlan, MashupSection, MashupSettings,
                           RenderSettings, Track)
from ..utils.config import APP_VERSION
from ..utils.logging_setup import get_logger, timed
from . import fades, filters, leveling
from .render import RenderResult, _prepare, _stretch_track

log = get_logger(__name__)

ProgressFn = Callable[[float, str], None]


def _noop(_p: float, _t: str = "") -> None:
    pass


# ---------------------------------------------------------------------------
# Core layering of one span
# ---------------------------------------------------------------------------

def _edge_fade_samples(seg: np.ndarray, sr: int, full_n: int,
                       edge: str) -> int:
    """Selective fade length for one edge of an overlay span.

    If the overlay's own material is already strong right at the edge (a
    confident downbeat entry or a held exit), a long automatic ramp only
    dulls it, use a short click-safe fade instead.  Quiet or ramping
    material keeps the full musical fade.
    """
    click_n = max(32, int(0.030 * sr))
    mono = seg if seg.ndim == 1 else seg.mean(axis=1)
    probe = min(len(mono), max(256, int(0.10 * sr)))
    if probe < 64:
        return click_n
    chunk = mono[:probe] if edge == "in" else mono[-probe:]
    edge_rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))
    overall = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
    if overall < 1e-6:
        return full_n
    if edge_rms >= 0.8 * overall:      # material arrives/leaves confidently
        return click_n
    return full_n


def layer_overlay(base_seg: np.ndarray, over_seg: np.ndarray, sr: int,
                  ms: MashupSettings, bar_period: float,
                  base_stem: str = STEM_UNASSIGNED,
                  overlay_stem: str = STEM_UNASSIGNED,
                  level_db: float = 0.0, fade_in_n: Optional[int] = None,
                  fade_out_n: Optional[int] = None) -> np.ndarray:
    """Sum an overlay segment on top of a base segment with clash control.

    ``fade_in_n`` and ``fade_out_n`` (UVR6, seamless edges): the overlay's fade lengths in samples, given
    by the caller (musical lengths on the beat grid). The base's dip then follows the same lengths.
    None: Smart Fades decides.

    ``level_db`` (UVR6): the user's level for this overlay, applied last, after the vocal rider
    and the fades, so it moves a vocal too (the rider would undo an earlier gain).

    Steps: high-pass the overlay out of the base's low end, RMS-match it to
    the base (then trim by ``overlay_gain_db``), fade its edges over
    ``edge_fade_bars``, duck the base slightly, and sum.

    With ``overlay_stem`` unassigned this is exactly the default behavior.
    When a stem type is known, the EQ/gain/duck strategy adapts:

    * vocals  , the music stays strong: base ducking is capped at a gentle
                 -1.5 dB, and instead the vocal is *ridden*, a smoothed,
                 deadbanded gain curve nudges it up or down only when it
                 would get buried or overpower the bed (no pumping)
    * bass    , owns the low end: overlay is low-passed instead of
                 high-passed, and the base's lows are carved out under it
    * drums   , keep the kick (low HP floor), duck the base a touch more
    * mixture , careful layer: higher HP, -1 dB, gentler footprint
    * other / instrumental, default treatment
    """
    n = min(base_seg.shape[0], over_seg.shape[0])
    if n < 32:
        return base_seg.copy()
    base_seg = base_seg[:n].astype(np.float32, copy=True)
    over_seg = over_seg[:n].astype(np.float32, copy=True)
    ndim = base_seg.ndim

    # Effective strategy (identical to defaults when stem is unassigned)
    hp_hz = ms.overlay_hp_hz
    gain_db = ms.overlay_gain_db
    duck_db = ms.duck_db
    bass_mode = False
    vocal_ride = False
    if overlay_stem == STEM_VOCALS:
        hp_hz = max(hp_hz, 180.0)
        # Keep the music strong: cap the duck at a gentle -1.5 dB and let
        # the vocal rider do the balancing instead.
        duck_db = max(duck_db, -1.5)
        gain_db = ms.overlay_gain_db         # anchor level with the bed
        vocal_ride = True
    elif overlay_stem == STEM_MIXTURE:
        hp_hz = max(hp_hz, 200.0)
        gain_db -= 1.0
        duck_db -= 0.5
    elif overlay_stem == STEM_BASS:
        bass_mode = True
        gain_db -= 0.5
    elif overlay_stem == STEM_DRUMS:
        # Drums lead rhythm: keep the kick (low HP floor) and duck the base
        # a touch more so transients cut through.
        hp_hz = min(hp_hz, 70.0)
        duck_db -= 0.5

    if bass_mode:
        # The bass stem takes over the low end: keep its lows, carve the
        # base's out with a steep (4th-order) high-pass.
        over_seg = filters.lowpass(over_seg, sr, 2500.0)
        base_seg = filters.highpass(base_seg, sr, 130.0, order=4)
    else:
        over_seg = filters.highpass(over_seg, sr, hp_hz)
    base_rms = float(np.sqrt(np.mean(np.square(base_seg, dtype=np.float64))))
    over_seg = fades.match_rms(over_seg, base_rms)
    over_seg = fades.apply_gain_db(over_seg, gain_db)

    fade_full = int(np.clip(ms.edge_fade_bars * bar_period * sr, 32, n // 2))

    # Duck the base first so the vocal rider balances against the real bed.
    frac = fade_full / n
    if fade_in_n is not None and fade_out_n is not None:
        duck = fades.duck_curve(n, depth_db=duck_db,
                                attack_frac=min(0.4, max(int(fade_in_n), 2) / n),
                                release_frac=min(0.4, max(int(fade_out_n), 2) / n))
    else:
        duck = fades.duck_curve(n, depth_db=duck_db,
                                attack_frac=min(0.4, frac),
                                release_frac=min(0.4, frac * 1.5))
    base_seg *= fades.as_column(duck, ndim)

    if vocal_ride:
        # Pass 1, ride the vocal toward sitting slightly UNDER the bed:
        # lift it when buried (max +6 dB) and pull it back harder when hot
        # (max -9 dB), leaving a comfortable deadband untouched.
        g = leveling.ride_gain(base_seg, over_seg, sr,
                               target_db=-2.5, deadband_db=1.5,
                               max_up_db=6.0, max_down_db=9.0)
        if g.shape[0] == n:
            over_seg *= fades.as_column(g, ndim)
        # Pass 2, a balance ceiling: whatever remains, the vocal is not
        # allowed to sit obviously ABOVE the instrumental (cut-only).
        cap = leveling.ride_gain(base_seg, over_seg, sr,
                                 target_db=0.5, deadband_db=0.25,
                                 max_up_db=0.0, max_down_db=9.0)
        if cap.shape[0] == n:
            over_seg *= fades.as_column(np.minimum(cap, 1.0), ndim)

    # Edge fades: optional, and selective when enabled.
    if fade_in_n is not None and fade_out_n is not None:
        fade_in_n, fade_out_n = max(32, int(fade_in_n)), max(32, int(fade_out_n))
    elif ms.edge_fades:
        fade_in_n = _edge_fade_samples(over_seg, sr, fade_full, "in")
        fade_out_n = _edge_fade_samples(over_seg, sr, fade_full, "out")
    else:
        fade_in_n = fade_out_n = max(32, int(0.012 * sr))  # click safety only
    fade_in_n = min(fade_in_n, n // 2)
    fade_out_n = min(fade_out_n, n // 2)
    env = np.ones(n, dtype=np.float32)
    _, ramp_in = fades.equal_power_curves(fade_in_n)
    ramp_out, _ = fades.equal_power_curves(fade_out_n)
    env[:fade_in_n] = ramp_in
    env[-fade_out_n:] = ramp_out
    over_seg *= fades.as_column(env, ndim)
    if level_db:
        over_seg *= np.float32(10.0 ** (float(level_db) / 20.0))

    return (base_seg + over_seg).astype(np.float32)


# ---------------------------------------------------------------------------
# Full mashup render
# ---------------------------------------------------------------------------

def render_mashup(plan: MashupLayerPlan, tracks_by_path: Dict[str, Track],
                  rs: RenderSettings, ms: Optional[MashupSettings] = None,
                  progress: ProgressFn = _noop) -> RenderResult:
    ms = ms or MashupSettings()
    sr = rs.output_sr
    base_t = tracks_by_path.get(plan.base_path)
    over_t = tracks_by_path.get(plan.overlay_path)
    if base_t is None or over_t is None:
        raise ValueError("Mashup plan references tracks that are not loaded.")
    if not plan.sections:
        raise ValueError("Mashup plan has no sections.")

    meta = ExportMetadata(render_settings={**rs.to_dict(), "mashup": ms.to_dict()},
                          app_version=APP_VERSION)
    meta.source_files = [plan.base_path, plan.overlay_path]
    for t in (base_t, over_t):
        if t.analysis:
            meta.bpm_estimates[t.display_name] = round(t.analysis.effective_bpm, 2)
            meta.key_estimates[t.display_name] = t.analysis.key.name
    meta.stretch_ratios[base_t.display_name] = 1.0
    meta.stretch_ratios[over_t.display_name] = round(plan.overlay_stretch_ratio, 4)
    meta.pitch_shifts[base_t.display_name] = 0.0
    meta.pitch_shifts[over_t.display_name] = round(plan.overlay_pitch_shift, 2)

    progress(0.03, f"Loading base: {base_t.display_name}…")
    base = _prepare(load_audio(base_t.path), rs)
    progress(0.18, f"Loading overlay: {over_t.display_name}…")
    over = _prepare(load_audio(over_t.path), rs)

    ratio = plan.overlay_stretch_ratio
    pitch = plan.overlay_pitch_shift if rs.allow_pitch_shift else 0.0
    with timed(log, f"stretch overlay x{ratio:.3f}"):
        progress(0.30, f"Aligning {over_t.display_name} "
                       f"(x{ratio:.3f}, {pitch:+.0f} st)…")
        over, method = _stretch_track(over, sr, ratio, pitch,
                                      rs.allow_pitch_shift,
                                      backend=rs.stretch_backend)
    meta.stretch_methods[over_t.display_name] = method

    out = base.copy()
    bar_period = 4 * 60.0 / max(plan.target_bpm, 1e-3)
    if base_t.analysis:
        bar_period = (base_t.analysis.beat_grid.beats_per_bar
                      * base_t.analysis.beat_grid.beat_period) or bar_period

    n_secs = len(plan.sections)
    for i, sec in enumerate(plan.sections):
        progress(0.35 + 0.5 * i / n_secs,
                 f"Layering section {i + 1}/{n_secs} "
                 f"({sec.base_start:.0f}s–{sec.base_end:.0f}s)…")
        b0 = int(round(sec.base_start * sr))
        b1 = min(int(round(sec.base_end * sr)), out.shape[0])
        if b1 - b0 < 32:
            continue
        o0 = int(round(sec.overlay_start / max(ratio, 1e-9) * sr))
        o_seg = over[o0:o0 + (b1 - b0)]
        if o_seg.shape[0] < (b1 - b0):
            pad = [(0, (b1 - b0) - o_seg.shape[0])] + [(0, 0)] * (o_seg.ndim - 1)
            o_seg = np.pad(o_seg, pad)
        out[b0:b1] = layer_overlay(out[b0:b1], o_seg, sr, ms, bar_period,
                                   base_stem=plan.base_stem,
                                   overlay_stem=plan.overlay_stem)

        meta.transition_timings.append({
            "index": i, "type": "mashup_section",
            "base_start_s": round(sec.base_start, 3),
            "base_end_s": round(sec.base_end, 3),
            "overlay_start_s": round(sec.overlay_start, 3),
            "bars": sec.bars,
            "score": round(sec.score, 3),
            "reason": sec.reason,
        })
    meta.chosen_segments.append({
        "mode": "mashup",
        "base": base_t.display_name,
        "overlay": over_t.display_name,
        "base_stem": plan.base_stem,
        "overlay_stem": plan.overlay_stem,
        "target_bpm": round(plan.target_bpm, 2),
        "coverage": round(plan.coverage, 3),
    })

    if rs.trim_silence:
        s, e = dsp.trim_silence_bounds(out, sr)
        out = out[s:e]
    progress(0.92, "Final mixdown…")
    out = dsp.micro_fade(out, sr, ms=10.0)
    out = filters.prevent_clipping(out, rs.target_peak_dbfs,
                                   normalize=rs.normalize_output)
    progress(1.0, "Mashup render complete")
    return RenderResult(samples=out, sample_rate=sr, metadata=meta)


# ---------------------------------------------------------------------------
# Section preview (fast: only the needed overlay slice is stretched)
# ---------------------------------------------------------------------------

def render_mashup_section_preview(plan: MashupLayerPlan,
                                  tracks_by_path: Dict[str, Track],
                                  section_index: int,
                                  rs: RenderSettings,
                                  ms: Optional[MashupSettings] = None,
                                  context_bars: float = 1.0,
                                  progress: ProgressFn = _noop) -> RenderResult:
    ms = ms or MashupSettings()
    sr = rs.output_sr
    if not (0 <= section_index < len(plan.sections)):
        raise ValueError("Invalid section index.")
    sec: MashupSection = plan.sections[section_index]
    base_t = tracks_by_path.get(plan.base_path)
    over_t = tracks_by_path.get(plan.overlay_path)
    if base_t is None or over_t is None:
        raise ValueError("Mashup plan references tracks that are not loaded.")

    progress(0.05, "Loading preview audio…")
    base = _prepare(load_audio(base_t.path), rs)
    over = _prepare(load_audio(over_t.path), rs)

    bar_period = 4 * 60.0 / max(plan.target_bpm, 1e-3)
    if base_t.analysis:
        bar_period = (base_t.analysis.beat_grid.beats_per_bar
                      * base_t.analysis.beat_grid.beat_period) or bar_period
    ctx = int(context_bars * bar_period * sr)

    ratio = plan.overlay_stretch_ratio
    pitch = plan.overlay_pitch_shift if rs.allow_pitch_shift else 0.0

    b0 = int(round(sec.base_start * sr))
    b1 = min(int(round(sec.base_end * sr)), base.shape[0])
    n = b1 - b0
    if n < 32:
        raise ValueError("Section too short to preview.")

    # Stretch only the overlay slice this section needs (+ safety margin)
    o0_orig = int(round(sec.overlay_start * sr))
    need = int(n * ratio) + sr
    o_slice = over[max(0, o0_orig):o0_orig + need]
    progress(0.4, "Aligning overlay slice…")
    o_slice, _ = _stretch_track(o_slice, sr, ratio, pitch,
                                rs.allow_pitch_shift,
                                backend=rs.stretch_backend)
    o_seg = o_slice[:n]
    if o_seg.shape[0] < n:
        pad = [(0, n - o_seg.shape[0])] + [(0, 0)] * (o_seg.ndim - 1)
        o_seg = np.pad(o_seg, pad)

    progress(0.7, "Layering preview…")
    layered = layer_overlay(base[b0:b1], o_seg, sr, ms, bar_period,
                            base_stem=plan.base_stem,
                            overlay_stem=plan.overlay_stem)
    out = np.concatenate([base[max(0, b0 - ctx):b0], layered,
                          base[b1:min(base.shape[0], b1 + ctx)]], axis=0)
    out = dsp.micro_fade(out, sr, ms=15.0)
    out = filters.prevent_clipping(out, rs.target_peak_dbfs, normalize=True)
    progress(1.0, "Preview ready")
    return RenderResult(samples=out, sample_rate=sr)
