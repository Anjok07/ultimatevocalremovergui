"""Whether two drum kits playing at once lock together or clash (AutoMashup's Remix Drums Auto:
it detects whether the drums or the percussion of the two songs overlap too much).

From the two drum stems (the main song's, and the remix track's drums as they are placed in the remix), per
section:

- onsets of each kit (spectral flux on the stem, peaks above a local median, silent stretches ignored),
- locked hits: a remix hit within LOCK_S of a main hit (they fuse into one),
- flams: a remix hit LOCK_S to FLAM_S away from the nearest main hit (two hits too close to be two notes,
  too far apart to be one), the clearest sign of a clash,
- groove agreement: how alike the two kits' hit patterns are across a bar, folded onto 48 steps (so straight
  16ths and triplets fall on different steps), each hit spread a little onto its neighbours for timing.

numpy and scipy only, no Qt.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FRAME = 1024
HOP = 256
LOCK_S = 0.012           # hits closer than this fuse into one
FLAM_S = 0.045           # hits this far apart, but further than LOCK_S, are heard as a flam
MIN_GAP_S = 0.05         # one kit's hits closer than this count once
SILENCE_DB = -50.0       # a frame of the stem quieter than this has no hits
STEPS = 48               # positions in a bar for the groove agreement (16ths and triplets both land on it)


@dataclass
class SectionClash:
    start: float
    end: float
    main_hits: int
    remix_hits: int
    locked: int
    flams: int
    agreement: float     # 0 (the patterns share nothing) to 1 (the same pattern)
    offset_ms: float = 0.0   # the middle of (remix hit minus nearest main hit) over the hits within FLAM_S:
                             # steady and away from 0, the remix track sits off the main beat
    spread_ms: float = 0.0   # how much those differences scatter (half the range of their middle half)

    @property
    def flam_rate(self) -> float:
        return self.flams / float(self.flams + self.locked + 1)

    @property
    def both_play(self) -> bool:
        return self.main_hits >= 4 and self.remix_hits >= 4


def _mono(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x if x.ndim == 1 else x.mean(axis=1)


def onsets(samples, sample_rate: int) -> np.ndarray:
    """The hits of a drum stem, in seconds."""
    from scipy.ndimage import maximum_filter1d, median_filter

    y = _mono(samples)
    if y.size < FRAME * 2:
        return np.zeros(0)
    count = 1 + (y.size - FRAME) // HOP
    index = np.arange(FRAME)[None, :] + HOP * np.arange(count)[:, None]
    frames = y[index] * np.hanning(FRAME).astype(np.float32)[None, :]
    mag = np.abs(np.fft.rfft(frames, axis=1))
    level = 10.0 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    flux = np.maximum(0.0, np.diff(np.log1p(10.0 * mag), axis=0)).sum(axis=1)
    flux = np.concatenate([[0.0], flux])
    flux[level < SILENCE_DB] = 0.0
    if not np.any(flux > 0):
        return np.zeros(0)
    span = max(3, int(round(0.25 * sample_rate / HOP)) | 1)
    threshold = median_filter(flux, size=span, mode="nearest") + 0.1 * float(np.percentile(flux[flux > 0], 95))
    gap = max(1, int(round(MIN_GAP_S * sample_rate / HOP)))
    peaks = (flux > threshold) & (flux >= maximum_filter1d(flux, size=2 * gap + 1, mode="nearest"))
    return (np.flatnonzero(peaks) * HOP + FRAME / 2) / float(sample_rate)


def _pattern(hits: np.ndarray, edges) -> np.ndarray:
    pattern = np.zeros(STEPS)
    for a, b in zip(edges[:-1], edges[1:]):
        inside = hits[(hits >= a) & (hits < b)]
        if b > a and inside.size:
            steps = np.floor((inside - a) / (b - a) * STEPS + 0.5).astype(int) % STEPS
            np.add.at(pattern, steps, 1.0)
    # a hit a little early or late still counts near its step
    return 0.5 * pattern + 0.25 * np.roll(pattern, 1) + 0.25 * np.roll(pattern, -1)


def section_clash(main_hits: np.ndarray, remix_hits: np.ndarray, start: float, end: float, edges) -> SectionClash:
    """The clash numbers of one section (seconds), ``edges`` its bar lines."""
    m = main_hits[(main_hits >= start) & (main_hits < end)]
    r = remix_hits[(remix_hits >= start) & (remix_hits < end)]
    locked = flams = 0
    offset_ms = spread_ms = 0.0
    if m.size and r.size:
        where = np.searchsorted(m, r)
        before = r - m[np.clip(where - 1, 0, m.size - 1)]          # positive: the remix hit is later
        after = r - m[np.clip(where, 0, m.size - 1)]               # negative: the remix hit is earlier
        signed = np.where(np.abs(before) <= np.abs(after), before, after)
        nearest = np.abs(signed)
        locked = int(np.sum(nearest < LOCK_S))
        flams = int(np.sum((nearest >= LOCK_S) & (nearest <= FLAM_S)))
        close = signed[nearest <= FLAM_S]
        if close.size >= 4:
            offset_ms = float(np.median(close) * 1000.0)
            q1, q3 = np.percentile(close, [25, 75])
            spread_ms = float((q3 - q1) * 500.0)
    bars = [e for e in edges if start - 1e-6 <= e <= end + 1e-6]
    pm, pr = _pattern(m, bars), _pattern(r, bars)
    norm = float(np.linalg.norm(pm) * np.linalg.norm(pr))
    agreement = float(np.dot(pm, pr) / norm) if norm > 0 else 0.0
    return SectionClash(start=float(start), end=float(end), main_hits=int(m.size), remix_hits=int(r.size),
                        locked=locked, flams=flams, agreement=agreement, offset_ms=offset_ms, spread_ms=spread_ms)


def placed_hits(donor_hits: np.ndarray, placements, donor_path: str, ratio: float) -> np.ndarray:
    """The remix track's hits (seconds in the remix track) where they land in the remix: each part puts its
    stretch of the song at its place in the main track (the stretch is ``ratio``, as the renderer does it)."""
    ratio = max(float(ratio), 1e-9)
    out = []
    for pl in placements:
        if pl.donor_path != donor_path:
            continue
        stretched = donor_hits / ratio - pl.donor_start / ratio
        at = pl.base_start + stretched
        out.append(at[(at >= pl.base_start) & (at < pl.base_end)])
    return np.sort(np.concatenate(out)) if out else np.zeros(0)


def sections(spans, edges, bars_per_section: int = 4) -> list:
    """Each span (a remix part, start and end in seconds) cut into sections of ``bars_per_section`` bars on
    the bar lines, the last one taking what is left."""
    out = []
    for start, end in spans:
        lines = [start] + [e for e in edges if start + 1e-3 < e < end - 1e-3] + [end]
        for i in range(0, len(lines) - 1, bars_per_section):
            out.append((lines[i], lines[min(i + bars_per_section, len(lines) - 1)]))
    return out


# ------------------------------------------------------------------ beat lock
LOCK_WINDOW_S = 0.06     # a remix hit this close to a main hit is the same beat, for the fit
LOCK_MIN_HITS = 12       # fewer close hits in a part than this: its timing is left as planned
LOCK_MAX_SHIFT_S = 0.06  # never move a part further than this
LOCK_MAX_DRIFT = 0.005   # never correct the tempo by more than 0.5 %


def _close_offsets(main_hits: np.ndarray, at: np.ndarray, window: float) -> tuple:
    """For each remix hit time ``at``: its signed distance to the nearest main hit, kept where within
    ``window``. Returns (times, offsets)."""
    if main_hits.size == 0 or at.size == 0:
        return np.zeros(0), np.zeros(0)
    where = np.searchsorted(main_hits, at)
    before = at - main_hits[np.clip(where - 1, 0, main_hits.size - 1)]
    after = at - main_hits[np.clip(where, 0, main_hits.size - 1)]
    signed = np.where(np.abs(before) <= np.abs(after), before, after)
    keep = np.abs(signed) <= window
    return at[keep], signed[keep]


def fit_part(main_hits, donor_hits, base_start: float, base_end: float, donor_start: float, ratio: float,
             window: float = LOCK_WINDOW_S):
    """How one part's remix hits sit against the main hits: (offset at the part's start in seconds, drift in
    seconds per second, hits used), or None with too few hits. A straight line through the offsets, the hits
    far from it dropped twice (a fill, a stray hit)."""
    main_hits = np.asarray(main_hits, dtype=np.float64)
    ratio = max(float(ratio), 1e-9)
    at = base_start + (np.asarray(donor_hits, dtype=np.float64) - donor_start) / ratio
    at = at[(at >= base_start) & (at < base_end)]
    t, o = _close_offsets(main_hits, at, window)
    if t.size < LOCK_MIN_HITS:
        return None
    x = t - base_start
    keep = np.ones(t.size, dtype=bool)
    for _ in range(3):
        if keep.sum() < LOCK_MIN_HITS:
            return None
        b, a = np.polyfit(x[keep], o[keep], 1) if np.ptp(x[keep]) > 1.0 else (0.0, float(np.median(o[keep])))
        residual = np.abs(o - (a + b * x))
        mad = float(np.median(residual[keep])) + 1e-4
        keep = residual <= 3.0 * mad
    return float(a), float(b), int(keep.sum())


def lock_donor(main_hits, donor_hits, placements, donor_path: str, ratio: float):
    """Beat lock for one remix track: (its corrected stretch ratio, {placement index: corrected donor start},
    report dict). The tempo is corrected from the drift its parts share (their middle), within
    LOCK_MAX_DRIFT, then each part is moved by what is left of its offset, within LOCK_MAX_SHIFT_S. A part
    with too few hits keeps its planned start."""
    fits = {}
    for i, pl in enumerate(placements):
        if pl.donor_path != donor_path:
            continue
        found = fit_part(main_hits, donor_hits, pl.base_start, pl.base_end, pl.donor_start, ratio)
        if found is not None:
            fits[i] = found
    report = {"parts": len([p for p in placements if p.donor_path == donor_path]), "locked": 0,
              "drift": 0.0, "shifts_ms": []}
    if not fits:
        return float(ratio), {}, report
    long_parts = [b for i, (a, b, n) in fits.items() if placements[i].base_end - placements[i].base_start >= 8.0]
    drift = float(np.median(long_parts)) if long_parts else 0.0
    drift = float(np.clip(drift, -LOCK_MAX_DRIFT, LOCK_MAX_DRIFT))
    new_ratio = float(ratio) * (1.0 + drift)
    starts = {}
    for i in fits:
        pl = placements[i]
        again = fit_part(main_hits, donor_hits, pl.base_start, pl.base_end, pl.donor_start, new_ratio)
        if again is None:
            continue
        a, b, _n = again
        # the offset across the part with the tempo corrected: its middle, so a part is centred on the beat
        shift = a + b * 0.5 * (pl.base_end - pl.base_start)
        shift = float(np.clip(shift, -LOCK_MAX_SHIFT_S, LOCK_MAX_SHIFT_S))
        starts[i] = float(pl.donor_start + shift * new_ratio)
        report["shifts_ms"].append(round(shift * 1000.0, 1))
    report["locked"] = len(starts)
    report["drift"] = drift
    return new_ratio, starts, report
