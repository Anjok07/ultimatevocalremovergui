"""Align Inputs: the alignment engine.

Track B is aligned to Track A. The result is a copy of Track B that sits on
Track A's time axis (same sample rate, channel count and length as A) and,
when asked, the difference A minus B: the inverted track UVR has always
written.

The whole engine works in samples of whichever rate Track A has. Nothing
assumes 44.1 kHz, nothing shifts with a circular roll, nothing is clipped,
and every channel gets the same time curve (a stereo track is one event).

Pipeline (the Standard mode):

1. Reconcile. B is resampled to A's rate when the rates differ (polyphase,
   exact ratio). A mono B against a stereo A is duplicated, a stereo B
   against a mono A is downmixed, so the output has A's channel count.
2. Global offset. Generalized cross correlation of the mono downmixes over
   the full length, within the maximum offset: PHAT weighted (sharp, the
   bass does not fool it) and plain (best for broadband material), the
   candidate that stands out more wins. Long tracks are searched at a
   decimated rate first and the integer offset is confirmed at the full
   rate in a narrow window. With polarity on Automatic the search looks at
   both signs of the correlation, so an inverted B is found at the right
   offset instead of at a side lobe.
3. Sub-sample refinement. The weighted phase slope of a Welch averaged
   cross spectrum (coherence weighting, the classic maximum likelihood time
   delay estimate) gives the fractional part; short inputs use the phase
   slope of the plain cross spectrum.
4. Clock drift. Offsets measured in short windows along the track, a robust
   line fit with outlier rejection; above the threshold the slope becomes a
   slowly varying time warp, refitted once on the corrected pair.
5. Local timing. Residual per block offsets (PHAT whitened, tracked, median
   filtered and slew limited) ride on top of the global offset and drift.
6. Application. One interpolation pass: integer offsets by exact slicing
   (bit exact, zero filled, never wrapped), anything fractional with a
   Kaiser windowed sinc of the chosen length, the same curve for every
   channel.
7. Matching. Polarity (from the sign of the correlation), level (a robust
   projection gain per channel, a per block adaptive gain, a manual gain or
   none) and optional EQ matching (a per bin transfer function estimated on
   the frames with the least foreign content, applied as a filter: global
   or crossfaded per segment).
8. Difference and diagnostics: A minus the matched B, the match
   confidence, the cancellation depth and a hard echo check.

The ideas follow the generalized cross correlation and time delay
estimation literature (Knapp and Carter 1976 for PHAT and the coherence
weighting, Welch 1967 for the averaged spectra); the thresholds are UVR's
own.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable

import numpy as np

from uvr6.lazy import LazyModule
from uvr6.translate import tr, tr_noop

# scipy is imported on first use: the Audio Tools panel imports this module for its option names
ndimage = LazyModule("scipy.ndimage")
sps = LazyModule("scipy.signal")
sfft = LazyModule("scipy.fft")

EPS = 1e-12

# --- option names (stored in the settings, shown in the Advanced Controls) ----------------
# The values stay English (they are stored): tr_noop only marks the ones a translation shows.
MODE_STANDARD = "Standard"
MODE_PRECISE = "Precise"
MODE_QUICK = "Quick"
MODE_LEGACY = tr_noop("Legacy (UVR5)")
MODE_CUSTOM = "Custom"
ALIGN_MODES = (MODE_STANDARD, MODE_PRECISE, MODE_QUICK, MODE_LEGACY, MODE_CUSTOM)

GLOBAL_AUTO = "Automatic"
GLOBAL_XCORR = tr_noop("Cross Correlation")
GLOBAL_PHAT = tr_noop("Phase Correlation")
GLOBAL_OFF = "Off"
GLOBAL_METHODS = (GLOBAL_AUTO, GLOBAL_XCORR, GLOBAL_PHAT, GLOBAL_OFF)

LOCAL_AUTO = "Automatic"
LOCAL_MANUAL = tr_noop("Manual Range")
LOCAL_OFF = "Off"
LOCAL_MODES = (LOCAL_AUTO, LOCAL_MANUAL, LOCAL_OFF)

INTERP_STANDARD = "Standard"
INTERP_HIGH = "High"
INTERP_BEST = "Best"
INTERPOLATIONS = (INTERP_STANDARD, INTERP_HIGH, INTERP_BEST)
INTERP_TAPS = {INTERP_STANDARD: 16, INTERP_HIGH: 32, INTERP_BEST: 64}   # windowed sinc taps

POLARITY_AUTO = "Automatic"
POLARITY_NORMAL = "Normal"
POLARITY_INVERTED = "Inverted"
POLARITIES = (POLARITY_AUTO, POLARITY_NORMAL, POLARITY_INVERTED)

LEVEL_AUTO = "Automatic"
LEVEL_ADAPTIVE = "Adaptive"
LEVEL_MANUAL = "Manual"
LEVEL_NONE = "None"
LEVEL_MODES = (LEVEL_AUTO, LEVEL_ADAPTIVE, LEVEL_MANUAL, LEVEL_NONE)

EQ_OFF = "Off"
EQ_GLOBAL = "Global"
EQ_SEGMENTED = "Segmented"
EQ_MODES = (EQ_OFF, EQ_GLOBAL, EQ_SEGMENTED)

# How EQ Matching measures the tone difference. Best Matches is the estimate UVR had up to v6.0.2
# and the default: it keeps the third of the track where the two tracks already match best. Whole
# Track is the estimate of 14 and 15 December 2026: every moment both tracks play, and the fit
# turned over when the sound the other track lacks (the vocal) is in Track B.
EQ_FIT_MATCHES = tr_noop("Best Matches")
EQ_FIT_WHOLE = tr_noop("Whole Track")
EQ_FITS = (EQ_FIT_MATCHES, EQ_FIT_WHOLE)

# The rate the coarse offset search runs at: enough for a few samples of precision at any
# music sample rate, and an FFT of a ten minute track stays small.
COARSE_RATE = 8000
# An offset this close to a whole number of samples is one: the shift is then an exact copy (the
# estimate's own precision is coarser than this on real material).
SNAP_SAMPLES = 0.01
# Welch refinement: the number of segments and the smallest input (in samples per segment) it needs.
WELCH_SEGMENTS = 8
WELCH_MIN_SEGMENT = 4096
# Drift: the shortest track that gets a drift estimate, the anchor window and the span the anchors must cover.
DRIFT_MIN_SECONDS = 60.0
DRIFT_WINDOW_SECONDS = 6.0
DRIFT_SPAN_SECONDS = 45.0
DRIFT_MIN_ANCHORS = 5
DRIFT_RANGE_SECONDS = 0.060
# A big drift leaves the anchor search (the range above): the anchors the line predicts beyond this
# share of the range (where the first search no longer accepts a peak) are searched again around
# the line, in at most this many passes, once the first search found at least this many anchors.
DRIFT_TRACK_FROM = 0.8
DRIFT_TRACK_PASSES = 4
DRIFT_TRACK_MIN_FOUND = 4
# The refit after the drift correction may move the slope by this much, or by this share of the
# slope when that is more (a first estimate from one side of a big drift can be off by more).
DRIFT_REFIT_PPM = 50.0
DRIFT_REFIT_SHARE = 0.15
# Polarity: windows along the track overrule the whole track's correlation peak (which a drift
# smears over many lags, so a side lobe of the other sign can win) when at least this many windows
# agree and their weight is at least this many times the other sign's.
POLARITY_VOTE_WINDOWS = 3
POLARITY_VOTE_RATIO = 2.0
# only windows with a peak this clear vote (noise rarely passes 7, related music gives 10 to 40)
POLARITY_VOTE_PROMINENCE = 10.0
# EQ estimation never builds the spectrogram of a whole track: at most this many frames per estimate.
EQ_MAX_FRAMES = 2048
# A frame where a track's energy (150 Hz to 8 kHz) is below this share of its mean (-50 dB) is
# silence for the EQ estimate and left out of it.
EQ_SILENT_SHARE = 1e-5
# EQ Matching works out which track holds the sound the other one lacks (the vocal). Block of frames
# by block of frames, 150 Hz to 8 kHz, it asks how the level of Track A against Track B moves with
# how badly the two match: -1.0 when the extra sound is all in Track B, +1.0 when it is all in
# Track A, 0.0 when nothing says. The estimate is the fit of A from B as long as the answer is
# above EQ_SIDE_FROM (the song in Track A, two instrumentals, anything unclear), and it is fully
# the fit of B from A turned over at EQ_SIDE_FULL and below (the song in Track B).
EQ_SIDE_BLOCKS = 128            # the track's frames are looked at in about this many blocks
EQ_SIDE_BLOCK_FRAMES = 8        # and never fewer frames than this in a block
EQ_SIDE_MIN_BLOCKS = 12         # fewer usable blocks than this say nothing
EQ_SIDE_MIN_SPREAD_DB = 0.1     # the match must move by this much (dB, RMS) for an answer
EQ_SIDE_FROM = -0.4
EQ_SIDE_FULL = -0.7
# Turned over, a bin is lifted by what of it does not match, never by more than 18 dB.
EQ_MATCH_FLOOR = 1.0 / 64.0
# The drift and local timing stages need related material: this much windowed match (percent),
# or the confidence threshold when it is lower, is the least they run on.
RELATED_FLOOR = 10.0
# When the narrow confirmation fails, the windows are matched again within a drift this large over
# the whole track (a film transfer runs 1000 ppm slow).
RELATED_WIDE_PPM = 1500.0
# Hard echo: a residual that still correlates this much with the aligned B at another lag.
ECHO_LEVEL = 0.32
ECHO_RANGE_SECONDS = 0.060
ECHO_EXCLUDE_SECONDS = 0.002


class AlignmentRefused(Exception):
    """Strict mode: the result would mislead (unrelated inputs, a hard echo), so nothing is written."""


STRICT_REFUSED_TEXT = tr_noop("Strict Mode saved nothing: the two tracks match poorly or an echo was found, so the "
                              "result would be misleading. The warnings in the console say why. Turn Strict Mode "
                              "off to save the files with a warning instead.")


class AlignmentCancelled(Exception):
    """Raised by the cancel callback (any exception it raises propagates)."""


@dataclass
class AlignmentSettings:
    """Everything the engine needs, with the Standard mode's values."""

    # TIMING
    global_method: str = GLOBAL_AUTO
    max_offset_s: float = 30.0
    subsample: bool = True
    drift_correction: bool = True
    drift_min_ppm: float = 3.0
    local_timing: str = LOCAL_AUTO
    local_range_ms: float = 15.0
    block_ms: float = 100.0
    interpolation: str = INTERP_HIGH
    # MATCHING
    polarity: str = POLARITY_AUTO
    level: str = LEVEL_AUTO
    manual_gain_db: float = 0.0
    eq_match: str = EQ_OFF
    eq_segment_s: float = 30.0
    eq_fit: str = EQ_FIT_MATCHES
    # QUALITY
    min_confidence: float = 25.0     # percent
    strict: bool = False
    # OUTPUT
    difference: bool = True

    @property
    def taps(self) -> int:
        return INTERP_TAPS.get(self.interpolation, 32)


# The presets. Only the timing and matching values belong to a preset; the quality gate and the
# outputs are the user's whatever the mode.
MODE_VALUES: dict[str, dict] = {
    MODE_STANDARD: dict(global_method=GLOBAL_AUTO, max_offset_s=30.0, subsample=True, drift_correction=True,
                        local_timing=LOCAL_AUTO, local_range_ms=15.0, block_ms=100.0, interpolation=INTERP_HIGH,
                        polarity=POLARITY_AUTO, level=LEVEL_AUTO, manual_gain_db=0.0, eq_match=EQ_OFF,
                        eq_segment_s=30.0),
    MODE_PRECISE: dict(global_method=GLOBAL_AUTO, max_offset_s=30.0, subsample=True, drift_correction=True,
                       local_timing=LOCAL_AUTO, local_range_ms=15.0, block_ms=80.0, interpolation=INTERP_BEST,
                       polarity=POLARITY_AUTO, level=LEVEL_AUTO, manual_gain_db=0.0, eq_match=EQ_GLOBAL,
                       eq_segment_s=30.0),
    MODE_QUICK: dict(global_method=GLOBAL_AUTO, max_offset_s=30.0, subsample=True, drift_correction=False,
                     local_timing=LOCAL_OFF, local_range_ms=15.0, block_ms=100.0, interpolation=INTERP_HIGH,
                     polarity=POLARITY_AUTO, level=LEVEL_AUTO, manual_gain_db=0.0, eq_match=EQ_OFF,
                     eq_segment_s=30.0),
}


@dataclass
class AlignmentReport:
    """What the engine measured and did, for the console and the result details."""

    sample_rate: int = 0
    duration_s: float = 0.0
    channels: int = 0
    resampled_from: int = 0            # B's own rate when it was resampled to A's
    # timing
    method: str = ""
    offset_samples: float = 0.0        # how far B's content sits behind A's (positive: B is late)
    offset_ms: float = 0.0
    fractional_offset: float = 0.0     # the sub-sample part of the offset
    peak_prominence: float = 0.0       # the correlation peak against the median of the search window
    drift_ppm: float = 0.0
    drift_applied: bool = False
    drift_anchors: int = 0
    local_applied: bool = False
    max_residual_ms: float = 0.0       # the largest local correction
    # matching
    polarity_inverted: bool = False
    gain_db: list = field(default_factory=list)
    level_mode: str = ""
    eq_match: str = ""
    eq_fit: str = ""
    # quality
    confidence: float = 0.0            # percent: how much of A the matched B explains, block median
    correlation: float = 0.0           # the same as a coefficient, signed
    cancellation_depth_db: float = 0.0
    hard_echo: bool = False
    hard_echo_lag_ms: float = 0.0
    hard_echo_level: float = 0.0
    poor_match: bool = False
    output_peak_dbfs: float = -120.0
    warnings: list = field(default_factory=list)          # English (Strict mode raises them, the Error Log keeps them)
    warnings_shown: list = field(default_factory=list)    # the same warnings as the console shows them
    elapsed_s: float = 0.0

    def offset_text(self) -> str:
        ms = self.offset_ms
        if abs(self.offset_samples) < 0.005:
            return tr("Track B is in time with Track A")
        side = tr("late") if ms > 0 else tr("early")
        return tr("Track B is {ms:.3f} ms {side} ({samples:.2f} samples)").format(ms=abs(ms), side=side,
                                                                                  samples=abs(self.offset_samples))

    def lines(self) -> list[str]:
        """The compact report, one fact per line."""
        # the option values in it (the method, the level mode, the EQ mode) are stored values and stay English
        out = [tr("Offset: {offset}").format(offset=self.offset_text())]
        if self.method and self.method != GLOBAL_OFF:
            if abs(self.fractional_offset) >= 0.0005:
                out.append(tr("Offset method: {method}, fraction {fraction:+.3f}").format(method=self.method,
                                                                                         fraction=self.fractional_offset))
            else:
                out.append(tr("Offset method: {method}").format(method=self.method))
        if self.peak_prominence:
            out.append(tr("Confidence: {confidence:.0f}% (peak {peak_prominence:.1f}x)").format(
                confidence=self.confidence, peak_prominence=self.peak_prominence))
        else:
            out.append(tr("Confidence: {confidence:.0f}%").format(confidence=self.confidence))
        if self.drift_applied:
            out.append(tr("Drift: {drift_ppm:+.1f} ppm, corrected ({drift_anchors} anchors)").format(
                drift_ppm=self.drift_ppm, drift_anchors=self.drift_anchors))
        elif self.drift_anchors:
            out.append(tr("Drift: {drift_ppm:+.1f} ppm, not applied").format(drift_ppm=self.drift_ppm))
        if self.local_applied:
            out.append(tr("Local timing: corrected up to {max_residual_ms:.2f} ms").format(max_residual_ms=self.max_residual_ms))
        out.append(tr("Polarity: inverted") if self.polarity_inverted else tr("Polarity: normal"))
        if self.gain_db:
            if len(self.gain_db) == 1 or max(self.gain_db) - min(self.gain_db) < 0.005:
                out.append(tr("Level: {gain_db:+.2f} dB ({level_mode})").format(gain_db=self.gain_db[0],
                                                                               level_mode=self.level_mode))
            else:
                parts = ", ".join(f"{g:+.2f} dB" for g in self.gain_db)
                out.append(tr("Level: {parts} ({level_mode})").format(parts=parts, level_mode=self.level_mode))
        elif self.level_mode:
            out.append(tr("Level: {level_mode}").format(level_mode=self.level_mode))
        if self.eq_match and self.eq_match != EQ_OFF:
            if self.eq_fit == EQ_FIT_WHOLE:
                out.append(tr("EQ matching: {eq_match}, {eq_fit}").format(eq_match=self.eq_match, eq_fit=self.eq_fit))
            else:
                out.append(tr("EQ matching: {eq_match}").format(eq_match=self.eq_match))
        if self.cancellation_depth_db or self.correlation:
            out.append(tr("Cancellation depth: {cancellation_depth_db:.1f} dB").format(
                cancellation_depth_db=self.cancellation_depth_db))
        for warning in self.shown_warnings():
            out.append(tr("Warning: {warning}").format(warning=warning))
        return out

    def shown_warnings(self) -> list:
        """The warnings as the console shows them (a report filled by hand has its English ones)."""
        return self.warnings_shown if len(self.warnings_shown) == len(self.warnings) else self.warnings

    def format(self) -> str:
        return "\n".join(self.lines())

    def summary(self) -> str:
        """One line for a result's details."""
        bits = [self.offset_text(), tr("confidence {confidence:.0f}%").format(confidence=self.confidence)]
        if self.drift_applied:
            bits.append(tr("drift {drift_ppm:+.1f} ppm").format(drift_ppm=self.drift_ppm))
        if self.polarity_inverted:
            bits.append(tr("polarity inverted"))
        if self.cancellation_depth_db:
            bits.append(tr("cancellation {cancellation_depth_db:.1f} dB").format(cancellation_depth_db=self.cancellation_depth_db))
        if self.poor_match:
            bits.append(tr("poor match"))
        return ", ".join(bits)


def _warn(report: AlignmentReport, template: str, shown: dict | None = None, **values) -> None:
    """A warning of the report: English in ``warnings`` (Strict mode raises them, so the Error Log
    reads them in English), translated in ``warnings_shown`` for the console. ``template`` is a
    tr_noop marked literal, ``shown`` the values that differ on screen (a translated word)."""
    report.warnings.append(template.format(**values))
    report.warnings_shown.append(tr(template).format(**dict(values, **(shown or {}))))


# --- helpers ---------------------------------------------------------------------------------
def to_mono(x: np.ndarray) -> np.ndarray:
    """(n, ch) -> (n,) float32 (the analysis works on single precision copies: a ten minute track
    stays in a few hundred megabytes, and every reduction that needs double runs on its slice)."""
    x = np.asarray(x)
    if x.ndim == 1:
        return np.ascontiguousarray(x, dtype=np.float32)
    if x.shape[1] == 1:
        return np.ascontiguousarray(x[:, 0], dtype=np.float32)
    return x.mean(axis=1, dtype=np.float64).astype(np.float32)


def resample_to(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """Polyphase resampling by the exact ratio (frames, channels)."""
    if sr_from == sr_to:
        return x
    ratio = Fraction(int(sr_to), int(sr_from))
    return sps.resample_poly(x, ratio.numerator, ratio.denominator, axis=0).astype(np.float32)


def reconcile_channels(a: np.ndarray, b: np.ndarray, log: Callable[[str], None] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """B gets A's channel count: a mono B is duplicated, a stereo B downmixed, more channels are kept as they are."""
    ca, cb = a.shape[1], b.shape[1]
    if ca == cb:
        return a, b
    if cb == 1:
        if log:
            log(tr("Track B is mono: using it for every channel of Track A"))
        return a, np.repeat(b, ca, axis=1)
    if ca == 1:
        if log:
            log(tr("Track A is mono: downmixing Track B"))
        return a, b.mean(axis=1, keepdims=True).astype(np.float32)
    if cb > ca:
        return a, b[:, :ca]
    return a, np.concatenate([b, np.repeat(b[:, -1:], ca - cb, axis=1)], axis=1)


def shift_integer(x: np.ndarray, advance: int, n_out: int) -> np.ndarray:
    """out[t] = x[t + advance] for whole samples, zero filled, never wrapped. Works on (n,) and (n, ch)."""
    n_in = x.shape[0]
    out = np.zeros((n_out,) + x.shape[1:], dtype=x.dtype)
    src_start = max(0, advance)
    dst_start = max(0, -advance)
    count = min(n_in - src_start, n_out - dst_start)
    if count > 0:
        out[dst_start:dst_start + count] = x[src_start:src_start + count]
    return out


def _kaiser(u: np.ndarray, beta: float, i0b: float) -> np.ndarray:
    v = 1.0 - u * u
    w = np.zeros_like(u)
    ok = v > 0
    w[ok] = np.i0(beta * np.sqrt(v[ok])) / i0b
    return w


_KERNELS: dict[tuple[int, float], np.ndarray] = {}
KERNEL_STEPS = 1024      # fractional positions tabulated per sample (interpolated between)


def _kernel_table(taps: int, beta: float) -> np.ndarray:
    """The windowed sinc weights for every tabulated fraction: (KERNEL_STEPS + 1, taps), each row
    normalized to unit sum. Built once per (taps, beta): the Bessel function is the expensive part
    and it does not depend on the audio."""
    key = (int(taps), float(beta))
    table = _KERNELS.get(key)
    if table is None:
        half = taps // 2
        k = np.arange(1 - half, half + 1, dtype=np.float64)
        frac = np.arange(KERNEL_STEPS + 1, dtype=np.float64) / KERNEL_STEPS
        t = k[None, :] - frac[:, None]
        i0b = float(np.i0(beta))
        table = np.sinc(t) * _kaiser(t / half, beta, i0b)
        table /= np.sum(table, axis=1, keepdims=True)
        table = table.astype(np.float32)
        _KERNELS[key] = table
    return table


def apply_time_curve(x: np.ndarray, curve: np.ndarray, n_out: int, taps: int = 16, beta: float = 8.0,
                     cancel: Callable[[], None] | None = None) -> np.ndarray:
    """out[t] = x[t + curve[t]] with a Kaiser windowed sinc, per sample, chunked.

    ``curve`` has n_out entries (an advance in samples, any fraction). Every channel of ``x``
    (frames, channels) gets the same curve. Positions beyond the input are zero. The weights
    come from a table of KERNEL_STEPS fractions, interpolated linearly between neighbours."""
    x = np.asarray(x, dtype=np.float32)
    flat = x.ndim == 1
    if flat:
        x = x[:, None]
    n_in, nch = x.shape
    curve = np.asarray(curve, dtype=np.float64)
    half = taps // 2
    k = np.arange(1 - half, half + 1, dtype=np.int64)
    table = _kernel_table(taps, beta)
    pmin = float(np.min(curve)) if n_out else 0.0
    pmax = float(n_out - 1 + np.max(curve)) if n_out else 0.0
    left = int(max(0.0, -math.floor(pmin))) + half + 3
    right = int(max(0.0, math.ceil(pmax) - (n_in - 1))) + half + 3
    xp = np.concatenate([np.zeros((left, nch), np.float32), x, np.zeros((right, nch), np.float32)], axis=0)
    out = np.empty((n_out, nch), np.float32)
    chunk = 1 << 16
    for start in range(0, n_out, chunk):
        if cancel:
            cancel()
        end = min(n_out, start + chunk)
        pos = np.arange(start, end, dtype=np.float64) + curve[start:end]
        base = np.floor(pos).astype(np.int64)
        u = (pos - base) * KERNEL_STEPS
        row = np.floor(u).astype(np.int64)
        np.clip(row, 0, KERNEL_STEPS - 1, out=row)
        r = (u - row).astype(np.float32)[:, None]
        w = table[row] * (1.0 - r) + table[row + 1] * r
        idx = base[:, None] + k[None, :] + left
        for ch in range(nch):
            out[start:end, ch] = np.einsum("mt,mt->m", w, xp[idx, ch])
    return out[:, 0] if flat else out


def apply_advance(x: np.ndarray, advance: float, n_out: int, taps: int = 16,
                  cancel: Callable[[], None] | None = None) -> np.ndarray:
    """A constant advance: exact slicing for a whole number, the windowed sinc for a fraction."""
    whole = int(round(advance))
    if abs(advance - whole) < SNAP_SAMPLES:
        return shift_integer(np.asarray(x, dtype=np.float32), whole, n_out)
    return apply_time_curve(x, np.full(n_out, float(advance)), n_out, taps=taps, cancel=cancel)


def rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


# --- cross correlation -----------------------------------------------------------------------
def _phase_slope(c_plain: np.ndarray, nf: int, a0: float, fmax: float = 0.35) -> float:
    """The fractional advance left around ``a0`` from the weighted phase slope of the plain cross
    spectrum rfft(ref) * conj(rfft(sig)), whose phase is +2 pi f advance."""
    nbins = len(c_plain)
    f = np.arange(nbins, dtype=np.float64) / nf
    sel = (f > 0.004) & (f < fmax)
    if sel.sum() < 16:
        return 0.0
    d = c_plain[sel] * np.exp(-2j * np.pi * f[sel] * a0)
    w = np.abs(d)
    keep = w > np.median(w)
    if keep.sum() < 8:
        return 0.0
    phase = np.angle(d[keep])
    omega = 2.0 * np.pi * f[sel][keep]
    ww = w[keep]
    den = float(np.sum(ww * omega * omega)) + EPS
    slope = float(np.sum(ww * phase * omega)) / den
    if not np.isfinite(slope) or abs(slope) > 1.5:
        return 0.0
    return slope


def cross_correlate(ref: np.ndarray, sig: np.ndarray, max_lag: int, phat: bool = False,
                    sign: int = 0, subsample: bool = True) -> tuple[float, float, int]:
    """The advance that aligns ``sig`` to ``ref`` (sig[t + advance] matches ref[t]).

    Returns (advance, prominence, polarity): the advance in samples (fractional when
    ``subsample``), how far the winning peak stands above the median of the search window, and
    the sign of the peak (+1 or -1). ``sign`` 0 searches both signs (an inverted sig is found at
    its offset instead of at a side lobe), +1 only positive peaks, -1 only negative ones."""
    c_plain, nf = _cross_spectrum(ref, sig)
    return _peak_of_spectrum(c_plain, nf, max_lag, phat, sign, subsample)


def _cross_spectrum(ref: np.ndarray, sig: np.ndarray) -> tuple[np.ndarray, int]:
    """The plain cross spectrum of ``ref`` and ``sig`` (float32, a fast FFT length): computed once
    and read by both the PHAT and the plain candidate of the global search."""
    ref = np.asarray(ref, dtype=np.float32)
    sig = np.asarray(sig, dtype=np.float32)
    nf = sfft.next_fast_len(len(ref) + len(sig))
    c_plain = sfft.rfft(ref, nf)
    c_plain *= np.conj(sfft.rfft(sig, nf))
    return c_plain, nf


def _peak_of_spectrum(c_plain: np.ndarray, nf: int, max_lag: int, phat: bool, sign: int,
                      subsample: bool) -> tuple[float, float, int]:
    """The rest of ``cross_correlate`` from a cross spectrum (left as it is)."""
    if phat:
        mag = np.abs(c_plain)
        mag += np.float32(1e-6 * (float(mag.max()) + EPS))
        c = c_plain / mag
        del mag
    else:
        c = c_plain
    r = sfft.irfft(c, nf)
    max_lag = int(max(1, min(max_lag, nf // 2 - 2)))
    lags = np.arange(-max_lag, max_lag + 1)
    vals = r[lags % nf]
    if sign > 0:
        score = vals
    elif sign < 0:
        score = -vals
    else:
        score = np.abs(vals)
    k = int(np.argmax(score))
    peak = float(score[k])
    polarity = -1 if (sign < 0 or (sign == 0 and vals[k] < 0)) else 1
    med = float(np.median(np.abs(vals))) + EPS
    prominence = peak / med if peak > 0 else 0.0
    a_int = -float(lags[k])
    advance = a_int
    if subsample:
        slope = _phase_slope(polarity * c_plain, nf, a_int)
        if slope != 0.0:
            advance = a_int + slope
        elif 0 < k < len(score) - 1:
            y0, y1, y2 = score[k - 1], score[k], score[k + 1]
            den = y0 - 2 * y1 + y2
            if abs(den) > EPS:
                delta = float(np.clip(0.5 * (y0 - y2) / den, -1.0, 1.0))
                advance = a_int - delta
    return float(advance), float(prominence), polarity


@dataclass
class WindowedMatch:
    advance: int          # the integer advance the windows agree on most
    agreement: float      # the summed normalized correlation at that advance (per window average)
    match: float          # the median over windows of each window's best correlation within the search range
    windows: int          # windows that had energy in both tracks


def windowed_match(ref: np.ndarray, sig: np.ndarray, guess: int, search: int, sign: int = 1,
                   windows: int = 16, window: int = 1 << 14) -> WindowedMatch:
    """Confirm an integer advance at the full rate near ``guess`` with short windows spread over
    the track: the normalized cross correlation of every window within +/- ``search`` samples.

    The windows' correlations summed give the advance the track agrees on most. Each window's
    own best correlation, taken as a median over the windows, says how related the tracks are
    at roughly that offset without asking them to stay in time to the sample across the whole
    track (a drifting or wandering pair still matches window by window)."""
    n = min(len(ref), len(sig))
    window = int(min(window, max(256, n // 2)))
    if n < 2 * window:
        windows = 1
    starts = np.linspace(0, max(0, n - window), num=windows, dtype=np.int64) if windows > 1 else np.array([0])
    acc = np.zeros(2 * search + 1, np.float64)
    bests = []
    for start in np.unique(starts):
        s0 = int(start) + guess - search
        s1 = int(start) + guess + window + search
        if s0 < 0 or s1 > len(sig):
            continue
        a = ref[start:start + window].astype(np.float64)
        b = sig[s0:s1].astype(np.float64)
        ea, eb = rms(a), rms(b)
        if ea < 1e-5 or eb < 1e-5:
            continue
        nf = sfft.next_fast_len(len(b) + window)
        r = sfft.irfft(sfft.rfft(b, nf) * np.conj(sfft.rfft(a, nf)), nf)[:2 * search + 1] / (ea * eb * window)
        acc += r
        bests.append(float(np.max(r * sign if sign else np.abs(r))))
    if not bests:
        return WindowedMatch(guess, 0.0, 0.0, 0)
    score = acc * sign if sign else np.abs(acc)
    j = int(np.argmax(score))
    return WindowedMatch(guess - search + j, float(acc[j] / len(bests)), float(np.median(bests)), len(bests))


def welch_refine(ref: np.ndarray, sig: np.ndarray, a_coarse: float, segments: int = WELCH_SEGMENTS,
                 fmax: float = 0.42) -> float:
    """Deep sub-sample refinement of ``a_coarse``: the weighted phase slope of a Welch averaged
    cross spectrum, weights gamma^2 / (1 - gamma^2) (bins with foreign content, such as a vocal
    that one track has and the other does not, lower the coherence and count less)."""
    a_int = int(round(a_coarse))
    n = min(len(ref), len(sig))
    if n < segments * WELCH_MIN_SEGMENT:
        return a_coarse
    s2 = shift_integer(np.asarray(sig, dtype=np.float32), a_int, n)
    seg = n // segments
    nf = sfft.next_fast_len(seg)
    f = np.arange(nf // 2 + 1, dtype=np.float64) / nf
    win = np.hanning(seg)
    c = np.zeros(nf // 2 + 1, np.complex128)
    pa = np.zeros(nf // 2 + 1, np.float64)
    pb = np.zeros(nf // 2 + 1, np.float64)
    for k in range(segments):
        a = sfft.rfft(ref[k * seg:(k + 1) * seg] * win, nf)
        b = sfft.rfft(s2[k * seg:(k + 1) * seg] * win, nf)
        c += a * np.conj(b)
        pa += np.abs(a) ** 2
        pb += np.abs(b) ** 2
    sel = (f > 0.004) & (f < fmax)
    if sel.sum() < 64:
        return a_coarse
    d = c[sel]
    coh = np.clip((np.abs(c) ** 2 / (pa * pb + EPS))[sel], 0.0, 0.999)
    ww = np.abs(d) * coh / (1.0 - coh)
    phase = np.angle(d)
    omega = 2.0 * np.pi * f[sel]
    total = 0.0
    for _ in range(3):
        den = float(np.sum(ww * omega * omega)) + EPS
        s = float(np.sum(ww * phase * omega)) / den
        if not np.isfinite(s):
            return a_coarse
        total += s
        phase = np.angle(np.exp(1j * (phase - omega * s)))
    if abs(a_int + total - a_coarse) > 1.5:
        return a_coarse
    return float(a_int + total)


@dataclass
class GlobalOffset:
    advance: float        # how far B's content sits behind A's, in samples (fractional)
    prominence: float     # the winning correlation peak against the median of the search window
    polarity: int         # +1, or -1 when B is inverted against A
    method: str           # which correlation won, and whether the Welch refinement applied
    match: float          # the windowed match at that offset (0 to 1), before any drift or local correction


def estimate_global_offset(a_m: np.ndarray, b_m: np.ndarray, sr: int, settings: AlignmentSettings,
                           log: Callable[[str], None] | None = None,
                           cancel: Callable[[], None] | None = None) -> GlobalOffset:
    """The global offset of the mono downmixes: the search runs at a decimated rate on long
    tracks and is confirmed at the full rate; the fraction comes from the Welch refinement."""
    method = settings.global_method
    if method == GLOBAL_OFF:
        return GlobalOffset(0.0, 0.0, 1, GLOBAL_OFF, 1.0)
    # the search looks at both signs of the correlation whatever the polarity setting: the setting
    # decides whether B is flipped, the search has to find the offset either way
    sign = 0
    factor = max(1, int(sr // COARSE_RATE))
    if factor > 1:
        a_c = sps.resample_poly(a_m, 1, factor)
        b_c = sps.resample_poly(b_m, 1, factor)
        sr_c = sr / factor
    else:
        a_c, b_c, sr_c = a_m, b_m, float(sr)
    max_lag = int(max(1, settings.max_offset_s * sr_c))
    if cancel:
        cancel()
    candidates = []
    # one cross spectrum for both candidates
    spectrum, nf = _cross_spectrum(a_c, b_c)
    if method in (GLOBAL_AUTO, GLOBAL_PHAT):
        d, prom, pol = _peak_of_spectrum(spectrum, nf, max_lag, phat=True, sign=sign, subsample=False)
        candidates.append((prom, d, pol, GLOBAL_PHAT))
    if method in (GLOBAL_AUTO, GLOBAL_XCORR):
        d, prom, pol = _peak_of_spectrum(spectrum, nf, max_lag, phat=False, sign=sign, subsample=False)
        candidates.append((prom, d, pol, GLOBAL_XCORR))
    del spectrum
    # every candidate is confirmed at the full rate (the integer advance in a narrow window around
    # it) and the one whose confirmation correlates best wins: a plain correlation peak on a
    # periodic lobe loses to the PHAT peak on the real offset, and the other way round on
    # broadband material where the whitened peak drowns
    # the confirmation looks a little beyond the coarse step: enough for a clock drift of a
    # hundred ppm over the whole track, or a local wander within the local timing range
    n = min(len(a_m), len(b_m))
    search = int(max(2 * factor + 8, 0.015 * sr, 1.2e-4 * n))
    confirmed = []
    memo: dict[tuple[int, int], WindowedMatch] = {}     # both candidates on one offset: confirmed once
    for prominence, d_c, polarity, used in candidates:
        if cancel:
            cancel()
        guess = int(round(d_c * factor))
        if (guess, polarity) not in memo:
            memo[(guess, polarity)] = windowed_match(a_m, b_m * polarity, guess, search, sign=1)
        found = memo[(guess, polarity)]
        confirmed.append((found.match, prominence, found, polarity, used))
    confirmed.sort(key=lambda item: (item[0], item[1]), reverse=True)
    match, prominence, found, polarity, used = confirmed[0]
    d_int = found.advance
    if len(confirmed) == 2 and abs(confirmed[0][2].advance - confirmed[1][2].advance) > 2 and log:
        log(tr("Offset candidates disagree ({method_a} {advance_a} vs {method_b} {advance_b} samples), keeping the one "
               "that matches better").format(method_a=confirmed[0][4], advance_a=confirmed[0][2].advance,
                                             method_b=confirmed[1][4], advance_b=confirmed[1][2].advance))
    # the sign of one peak over the whole track is a weak witness once the timing drifts: the peak
    # smears over many lags and a side lobe of the other sign can win. Short windows along the track
    # vote, and a clear majority for the other sign flips it (the offset is then confirmed again).
    wp, wn, cp, cn = polarity_votes(a_m, b_m, sr, d_int, cancel)
    w_same, w_other, c_other = (wp, wn, cn) if polarity > 0 else (wn, wp, cp)
    if c_other >= POLARITY_VOTE_WINDOWS and w_other >= POLARITY_VOTE_RATIO * w_same:
        polarity = -polarity
        found = windowed_match(a_m, b_m * polarity, d_int, search, sign=1)
        d_int, match = found.advance, found.match
    advance = float(d_int)
    if settings.subsample:
        if cancel:
            cancel()
        refined = welch_refine(a_m, b_m * polarity, advance)
        if refined == advance:
            # too short for Welch: the phase slope of the plain cross spectrum at the full rate
            window = min(len(a_m), len(b_m), 1 << 18)
            if window >= 1024:
                seg_a = a_m[:window]
                seg_b = shift_integer(b_m * polarity, d_int, window)
                d_fine, _p, _s = cross_correlate(seg_a, seg_b, 4, phat=False, sign=1, subsample=True)
                if abs(d_fine) < 1.0:
                    refined = advance + d_fine
            else:
                refined = advance
        else:
            used = used + " + Welch"
        advance = refined
    return GlobalOffset(advance, prominence, polarity, used, match)


# --- drift and local timing --------------------------------------------------------------------
def _drift_anchor(a_m: np.ndarray, b_m: np.ndarray, pos: int, win: int, rng: int, center: int) -> float | None:
    """One drift anchor: the advance of the window at ``pos`` searched within +/- ``rng`` samples
    around ``center``, or None when it has no clear peak there."""
    s0 = pos + center
    if s0 < 0 or s0 + win > len(b_m) or pos + win > len(a_m):
        return None
    a = a_m[pos:pos + win]
    b = b_m[s0:s0 + win]
    if rms(a) > 1e-4 and rms(b) > 1e-4:
        d, prom, _pol = cross_correlate(a, b, rng, phat=True, sign=1, subsample=True)
        if prom > 6.0 and abs(d) < rng * 0.8:
            return center + d
    return None


def _robust_line(t: np.ndarray, lag: np.ndarray) -> tuple[float, float]:
    """Theil-Sen: the median of the pairwise slopes and the median intercept, so a wrong anchor or
    two cannot tilt the line. Returns (slope, intercept)."""
    i, j = np.triu_indices(len(t), 1)
    dt = t[j] - t[i]
    ok = dt > 0
    if not ok.any():
        return 0.0, float(np.median(lag))
    slope = float(np.median((lag[j] - lag[i])[ok] / dt[ok]))
    return slope, float(np.median(lag - slope * t))


def _track_drift_anchors(a_m: np.ndarray, b_m: np.ndarray, positions: list, found: dict, win: int, rng: int,
                         cancel: Callable[[], None] | None = None) -> bool:
    """Searches the anchors the first pass missed again, around the line through the ones it found,
    wherever that line has left the first search. Adds them to ``found``. True when any was added."""
    added_any = False
    tried: dict[int, int] = {}
    for _ in range(DRIFT_TRACK_PASSES):
        keys = sorted(found)
        t = np.asarray([p + win / 2 for p in keys], np.float64)
        lag = np.asarray([found[p] for p in keys], np.float64)
        slope, icpt = _robust_line(t, lag)
        added = False
        for pos in positions:
            if pos in found:
                continue
            center = int(round(slope * (pos + win / 2) + icpt))
            if abs(center) < DRIFT_TRACK_FROM * rng:
                continue                      # the first search covered it
            if pos in tried and abs(tried[pos] - center) < DRIFT_TRACK_FROM * rng:
                continue                      # searched there already
            tried[pos] = center
            if cancel:
                cancel()
            d = _drift_anchor(a_m, b_m, pos, win, rng, center)
            if d is not None:
                found[pos] = d
                added = added_any = True
        if not added:
            break
    return added_any


def polarity_votes(a_m: np.ndarray, b_m: np.ndarray, sr: int, advance: int,
                   cancel: Callable[[], None] | None = None) -> tuple[float, float, int, int]:
    """Short windows along the track, each correlated at both signs near ``advance`` (B's own axis):
    (weight for normal, weight for inverted, windows for normal, windows for inverted), the weights
    being the peaks' prominences. Nothing for a track shorter than the drift stage needs."""
    wp = wn = 0.0
    cp = cn = 0
    if len(a_m) < DRIFT_MIN_SECONDS * sr:
        return wp, wn, cp, cn
    n = min(len(a_m), len(b_m))
    win = int(DRIFT_WINDOW_SECONDS * sr)
    step = int(max(8.0 * sr, n / 14))
    rng = int(DRIFT_RANGE_SECONDS * sr)
    pos = 0
    while pos + win <= len(a_m):
        s0 = pos + int(advance)
        if 0 <= s0 and s0 + win <= len(b_m):
            if cancel:
                cancel()
            a = a_m[pos:pos + win]
            b = b_m[s0:s0 + win]
            if rms(a) > 1e-4 and rms(b) > 1e-4:
                d, prom, pol = cross_correlate(a, b, rng, phat=True, sign=0, subsample=False)
                if prom > POLARITY_VOTE_PROMINENCE and abs(d) < rng * 0.8:
                    if pol > 0:
                        wp += prom
                        cp += 1
                    else:
                        wn += prom
                        cn += 1
        pos += step
    return wp, wn, cp, cn


def estimate_drift(a_m: np.ndarray, b_m: np.ndarray, sr: int,
                   cancel: Callable[[], None] | None = None) -> tuple[float, float, float, int]:
    """A robust line through anchor offsets along an already aligned pair.

    Returns (intercept_samples, slope_samples_per_sample, ppm, anchors)."""
    n = min(len(a_m), len(b_m))
    if n / sr < DRIFT_MIN_SECONDS:
        return 0.0, 0.0, 0.0, 0
    win = int(DRIFT_WINDOW_SECONDS * sr)
    step = int(max(8.0 * sr, n / 14))
    rng = int(DRIFT_RANGE_SECONDS * sr)
    positions = []
    pos = 0
    while pos + win <= n:
        positions.append(pos)
        pos += step
    found: dict[int, float] = {}
    for pos in positions:
        if cancel:
            cancel()
        d = _drift_anchor(a_m, b_m, pos, win, rng, 0)
        if d is not None:
            found[pos] = d
    # A big drift (a film transfer runs 1000 ppm slow, 1001/1000) carries the timing out of the
    # anchor search within a minute of the offset: the anchors there are searched again around the
    # line through the ones found, so the fit sees the whole track and not one side of it.
    use = found
    if len(found) >= DRIFT_TRACK_MIN_FOUND:
        first = dict(found)
        if _track_drift_anchors(a_m, b_m, positions, found, win, rng, cancel):
            # a line robust to the odd wrong peak picks the inliers, then the same least squares
            # line as below runs on them. Without enough inliers the first search's anchors stand.
            keys = sorted(found)
            t0 = np.asarray([p + win / 2 for p in keys], np.float64)
            lag0 = np.asarray([found[p] for p in keys], np.float64)
            slope0, icpt0 = _robust_line(t0, lag0)
            resid = lag0 - (slope0 * t0 + icpt0)
            mad = float(np.median(np.abs(resid - np.median(resid)))) + 1e-9
            keep = np.abs(resid) < max(4.0 * 1.4826 * mad, 0.0005 * sr)
            use = {p: found[p] for p, k in zip(keys, keep) if k} if keep.sum() >= DRIFT_MIN_ANCHORS else first
    ts = [pos + win / 2 for pos in sorted(use)]
    ls = [use[pos] for pos in sorted(use)]
    if len(ts) < DRIFT_MIN_ANCHORS or (max(ts) - min(ts)) < DRIFT_SPAN_SECONDS * sr:
        return 0.0, 0.0, 0.0, len(ts)
    t = np.asarray(ts, np.float64)
    lag = np.asarray(ls, np.float64)
    coef = np.zeros(2)
    for _ in range(2):
        design = np.vstack([t, np.ones_like(t)]).T
        coef, *_ = np.linalg.lstsq(design, lag, rcond=None)
        resid = lag - design @ coef
        mad = np.median(np.abs(resid - np.median(resid))) + 1e-9
        keep = np.abs(resid) < 4.0 * 1.4826 * mad + 0.05
        if keep.all() or keep.sum() < DRIFT_MIN_ANCHORS:
            break
        t, lag = t[keep], lag[keep]
    slope = float(coef[0])
    intercept = float(coef[1])
    return intercept, slope, slope * 1e6, len(t)


def estimate_block_lags(a_m: np.ndarray, b_m: np.ndarray, sr: int, block_ms: float, range_ms: float,
                        win_ms: float | None = None, min_conf: float = 1.4,
                        cancel: Callable[[], None] | None = None) -> tuple[np.ndarray, np.ndarray, bool]:
    """Residual per block offsets on an already aligned pair: tracked, PHAT whitened window
    correlation (whitening removes the periodic bass that fools raw correlation, tracking keeps
    the search centered on the running estimate). Returns (centers, lags, usable)."""
    if win_ms is None:
        win_ms = max(240.0, 3.0 * block_ms)
    w = max(1024, int(sr * win_ms / 1000.0))
    h = max(256, int(sr * block_ms / 1000.0))
    r_ = max(4, int(sr * range_ms / 1000.0))
    n = min(len(a_m), len(b_m))
    centers, lags, confs = [], [], []
    prev = 0.0
    pos = 0
    exclude = max(2, int(0.002 * sr))
    max_step = max(1.0, 0.002 * sr * (block_ms / 100.0))     # two milliseconds per block
    count = 0
    while pos + w <= n:
        count += 1
        if cancel and count % 64 == 0:
            cancel()
        a = a_m[pos:pos + w]
        c0 = int(round(prev))
        s0 = pos - r_ + c0
        s1 = pos + w + r_ + c0
        if s0 < 0 or s1 > n:
            pos += h
            continue
        b = b_m[s0:s1]
        if rms(a) < 1e-4 or rms(b) < 1e-4:
            pos += h
            continue
        nf = sfft.next_fast_len(len(b) + w)
        c = sfft.rfft(b, nf) * np.conj(sfft.rfft(a, nf))
        mag = np.abs(c)                                          # computed once per block
        c = c / (mag + 1e-6 * (float(mag.max()) + EPS))
        del mag
        r = sfft.irfft(c, nf)[:2 * r_ + 1]
        j = int(np.argmax(r))
        r2 = r.copy()
        r2[max(0, j - exclude):j + exclude] = 0.0
        conf = float(r[j] / (abs(float(r2.max())) + 1e-9))
        delta = 0.0
        if 0 < j < len(r) - 1:
            y0, y1, y2 = r[j - 1], r[j], r[j + 1]
            den = y0 - 2 * y1 + y2
            if abs(den) > EPS:
                delta = float(np.clip(0.5 * (y0 - y2) / den, -1.0, 1.0))
        lag = (j + delta) - r_ + c0
        # a jump the timing could not physically make in one block is a wrong peak (periodic
        # material has many), unless the peak stands out very clearly: it keeps the running
        # estimate where it is and counts as a low confidence block
        jump = abs(lag - prev) > max_step and centers
        if jump and conf < 2.0 * min_conf:
            conf = 0.0
        # the search follows the running estimate, but never past the range the user set: a run
        # of confident wrong peaks (a full mix's vocals against its instrumental) would otherwise
        # walk it block by block far beyond the range
        if abs(lag) > r_:
            conf = 0.0
        centers.append(pos + w / 2.0)
        lags.append(lag)
        confs.append(conf)
        if conf > min_conf:
            prev = lag
        pos += h
    if not centers:
        return np.zeros(0), np.zeros(0), False
    centers = np.asarray(centers, np.float64)
    lags = np.asarray(lags, np.float64)
    confs = np.asarray(confs, np.float64)
    good = confs > min_conf
    if good.sum() < 2:
        return centers, np.zeros_like(lags), False
    lags = np.interp(centers, centers[good], lags[good])
    if len(lags) >= 5:
        # a Hampel style pass: a block that leaves the median of its neighbours by more than a
        # step is an outlier and takes the median instead, then the median filter itself
        smooth = sps.medfilt(lags, kernel_size=5)
        far = np.abs(lags - smooth) > max_step
        lags = np.where(far, smooth, lags)
        lags = sps.medfilt(lags, kernel_size=5)
    for i in range(1, len(lags)):
        d = lags[i] - lags[i - 1]
        if abs(d) > max_step:
            lags[i] = lags[i - 1] + np.sign(d) * max_step
    np.clip(lags, -r_, r_, out=lags)        # never past the range (see above)
    return centers, lags, True


# --- level and EQ matching ----------------------------------------------------------------------
def robust_gain(a_ch: np.ndarray, b_ch: np.ndarray, sr: int) -> float:
    """The median of per second projection gains (B onto A) where B has energy, 1/32 to 32."""
    n = min(len(a_ch), len(b_ch))
    step = max(1, int(sr))
    gains = []
    for s in range(0, max(1, n - step + 1), step):
        a = a_ch[s:s + step].astype(np.float64)
        b = b_ch[s:s + step].astype(np.float64)
        if len(b) < step // 2:
            break
        e = float(b @ b)
        if e > 1e-6 * len(b):
            gains.append(float(a @ b) / e)
    if not gains:
        return 1.0
    return float(np.clip(np.median(gains), 1.0 / 32.0, 32.0))


def adaptive_gain_curve(a_ch: np.ndarray, b_ch: np.ndarray, sr: int, g_scalar: float) -> np.ndarray:
    """A smooth per sample gain: projection gains per block, median filtered, kept within a factor
    of four of the scalar gain, interpolated between block centers."""
    n = min(len(a_ch), len(b_ch))
    block = max(256, int(round(0.0464 * sr)))     # about 46 ms, the frame UVR's spectrograms use at 44.1 kHz
    hop = block // 2
    centers, gains = [], []
    e_all = []
    for s in range(0, max(1, n - block + 1), hop):
        b = b_ch[s:s + block].astype(np.float64)
        e_all.append(float(b @ b))
    mean_e = float(np.mean(e_all)) + EPS if e_all else EPS
    for s in range(0, max(1, n - block + 1), hop):
        a = a_ch[s:s + block].astype(np.float64)
        b = b_ch[s:s + block].astype(np.float64)
        e = float(b @ b)
        centers.append(s + block / 2.0)
        gains.append(float(a @ b) / (e + 1e-3 * mean_e) if e > 1e-4 * mean_e else g_scalar)
    if not centers:
        return np.full(n, g_scalar, np.float64)
    g = np.asarray(gains, np.float64)
    if len(g) >= 9:
        g = sps.medfilt(g, kernel_size=9)
    g = np.clip(g, 0.25 * abs(g_scalar) + EPS, 4.0 * abs(g_scalar) + EPS)
    return np.interp(np.arange(n, dtype=np.float64), np.asarray(centers), g)


def eq_fft_size(sr: int) -> int:
    """The FFT size that spans about 93 ms at any rate (4096 at 44.1 and 48 kHz)."""
    return int(2 ** round(math.log2(max(256, 0.0929 * sr))))


def _hann(n: int) -> np.ndarray:
    k = np.arange(n)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * k / n)


def _frames(x: np.ndarray, indices: np.ndarray, nfft: int, hop: int, win: np.ndarray) -> np.ndarray:
    """The spectrogram columns of the chosen frames only (F, len(indices)), complex128."""
    out = np.empty((nfft // 2 + 1, len(indices)), np.complex128)
    n = len(x)
    for j, t in enumerate(indices):
        s = int(t) * hop
        seg = x[s:s + nfft]
        if len(seg) < nfft:
            seg = np.concatenate([seg, np.zeros(nfft - len(seg))])
        out[:, j] = sfft.rfft(seg * win)
    return out


def _eq_frame_indices(n: int, nfft: int, hop: int, frame_range: tuple[int, int] | None, max_frames: int) -> np.ndarray:
    """The frames an EQ estimate reads: every frame of the range, or max_frames spread evenly over it."""
    total = max(1, (n - nfft) // hop + 1)
    lo, hi = frame_range if frame_range else (0, total)
    lo, hi = max(0, lo), min(total, hi)
    count = max(0, hi - lo)
    if count == 0:
        return np.zeros(0, np.int64)
    if count > max_frames:
        return np.unique(np.linspace(lo, hi - 1, num=max_frames).astype(np.int64))
    return np.arange(lo, hi, dtype=np.int64)


def _eq_playing(m: np.ndarray, i: np.ndarray, band: np.ndarray) -> np.ndarray:
    """The frames where both tracks play (a silent stretch of either one says nothing about the EQ)."""
    e_a = (np.abs(m[band]) ** 2).sum(axis=0)
    e_b = (np.abs(i[band]) ** 2).sum(axis=0)
    playing = (e_a > EQ_SILENT_SHARE * (float(e_a.mean()) + EPS)) & (e_b > EQ_SILENT_SHARE * (float(e_b.mean()) + EPS))
    if int(playing.sum()) < 8:
        playing = np.ones(m.shape[1], bool)
    return playing


def _eq_side_sums(m: np.ndarray, i: np.ndarray, playing: np.ndarray, fbins: np.ndarray, sr: int) -> tuple[float, float, int]:
    """Which track holds sound the other lacks, from the spectra of the frames an estimate reads:
    -1.0 when it is all in Track B, +1.0 when it is all in Track A, 0.0 when nothing says.

    The frames are taken in blocks, and in each of eight bands from 150 Hz to 8 kHz a block has
    three numbers: the power of A, the power of B and what the two share (their cross spectrum,
    turned by the phase it has over the whole track). Where the two match badly, one of them holds
    something the other lacks. When that is a vocal in Track A, A is louder against B in just those
    blocks, and when it is in Track B, A is quieter against B there. The answer is how the level of A
    against B (dB) moves with the mismatch (dB) across the blocks: the slope of the one on the
    other, all bands taken together. A level difference that drifts along the track (two masters)
    moves the level alone and not the mismatch, so it only adds noise to the answer.

    Returns the two sums of that slope (level times mismatch, mismatch squared) and how many blocks
    went into them, so that the channels of a pair can be put together into one answer."""
    cols = np.flatnonzero(playing)
    per = max(EQ_SIDE_BLOCK_FRAMES, len(cols) // EQ_SIDE_BLOCKS)
    blocks = len(cols) // per
    if blocks < EQ_SIDE_MIN_BLOCKS:
        return 0.0, 0.0, 0
    cols = cols[:blocks * per]
    top = min(8000.0, 0.45 * sr)
    if top <= 300.0:
        return 0.0, 0.0, 0
    edges = np.geomspace(150.0, top, 9)
    slope_top = slope_bottom = 0.0
    seen = 0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (fbins >= lo) & (fbins < hi)
        if not sel.any():
            continue
        a = m[sel][:, cols]
        b = i[sel][:, cols]
        cross = a * np.conj(b)
        whole = cross.sum(axis=1)
        turn = np.conj(whole) / (np.abs(whole) + EPS)
        shared = (cross * turn[:, None]).real.sum(axis=0).reshape(blocks, per).sum(axis=1)
        pa = (np.abs(a) ** 2).sum(axis=0).reshape(blocks, per).sum(axis=1)
        pb = (np.abs(b) ** 2).sum(axis=0).reshape(blocks, per).sum(axis=1)
        good = (shared > 0.0) & (pa > 1e-4 * (float(pa.mean()) + EPS)) & (pb > 1e-4 * (float(pb.mean()) + EPS))
        if int(good.sum()) < EQ_SIDE_MIN_BLOCKS:
            continue
        la, lb, ls = 10.0 * np.log10(pa[good]), 10.0 * np.log10(pb[good]), 10.0 * np.log10(shared[good])
        level = la - lb
        mismatch = np.clip(la + lb - 2.0 * ls, 0.0, 40.0)
        level = level - level.mean()
        mismatch = mismatch - mismatch.mean()
        slope_top += float(level @ mismatch)
        slope_bottom += float(mismatch @ mismatch)
        seen += int(good.sum())
    return slope_top, slope_bottom, seen


def _eq_side_of(slope_top: float, slope_bottom: float, seen: int) -> float:
    """The answer of the sums of ``_eq_side_sums``: -1.0 to +1.0, and 0.0 when too little moved to say."""
    if seen == 0 or slope_bottom / seen < EQ_SIDE_MIN_SPREAD_DB ** 2:
        return 0.0
    return float(min(1.0, max(-1.0, slope_top / slope_bottom)))


def eq_extra_side(a: np.ndarray, b: np.ndarray, sr: int, nfft: int, hop: int,
                  frame_range: tuple[int, int] | None = None, max_frames: int = EQ_MAX_FRAMES) -> float:
    """Which track holds sound the other lacks (``_eq_side_sums``): -1.0 when it is all in Track B,
    +1.0 when it is all in Track A, 0.0 when nothing says. ``a`` and ``b`` are one channel each (n,)
    or whole tracks (n, channels), whose channels then give one answer together, so the left and
    the right of a pair are never matched two different ways."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    n = min(a.shape[0], b.shape[0])
    indices = _eq_frame_indices(n, nfft, hop, frame_range, max_frames)
    if len(indices) == 0:
        return 0.0
    win = _hann(nfft)
    sums = [0.0, 0.0, 0]
    for ch in range(min(a.shape[1], b.shape[1])):
        m = _frames(a[:, ch].astype(np.float64), indices, nfft, hop, win)
        i = _frames(b[:, ch].astype(np.float64), indices, nfft, hop, win)
        fbins = np.arange(m.shape[0]) * (sr / float(nfft))
        band = (fbins > 150.0) & (fbins < min(8000.0, 0.45 * sr))
        for k, value in enumerate(_eq_side_sums(m, i, _eq_playing(m, i, band), fbins, sr)):
            sums[k] += value
    return _eq_side_of(*sums)


def eq_side_turn(side: float) -> float:
    """How far the estimate is turned to the fit of B from A: 0.0 for every answer above EQ_SIDE_FROM,
    1.0 at EQ_SIDE_FULL and below, a straight line between."""
    return float(min(1.0, max(0.0, (EQ_SIDE_FROM - side) / (EQ_SIDE_FROM - EQ_SIDE_FULL))))


def _eq_fit_matches(m: np.ndarray, i: np.ndarray, p: np.ndarray, mean_p: float, band: np.ndarray,
                    g_fallback: float) -> np.ndarray:
    """The Best Matches estimate, before the smoothing: the lines UVR had up to v6.0.2, unchanged.
    ``m`` and ``i`` are the frames of Track A and Track B, ``p`` is Track B's power."""
    nbins, t = m.shape
    h = np.full(nbins, complex(g_fallback), np.complex128)
    gate = np.ones(t, bool)
    for _ in range(2):
        r = m - h[:, None] * i
        activity = (np.abs(r[band]) ** 2).sum(axis=0) / ((np.abs(m[band]) ** 2).sum(axis=0) + EPS)
        k = max(8, int(round(0.3 * t)))
        if k < t:
            gate = np.zeros(t, bool)
            gate[np.argsort(activity)[:k]] = True
        num = (m[:, gate] * np.conj(i[:, gate])).sum(axis=1)
        den = p[:, gate].sum(axis=1)
        ok = den > 1e-3 * mean_p
        h = np.where(ok, num / (den + EPS), h)
    r = m - h[:, None] * i
    good = ((np.abs(r) ** 2) < (0.5 * np.abs(m) ** 2 + EPS)) & gate[None, :]
    num = np.where(good, m * np.conj(i), 0).sum(axis=1)
    den = np.where(good, p, 0).sum(axis=1)
    ok = den > 1e-3 * mean_p
    return np.where(ok, num / (den + EPS), h)


def _eq_fit_whole(m: np.ndarray, i: np.ndarray, p: np.ndarray, mean_p: float, band: np.ndarray, fbins: np.ndarray,
                  sr: int, g_fallback: float, side: float | None) -> np.ndarray:
    """The Whole Track estimate, before the smoothing."""
    t = m.shape[1]
    # the frames where both tracks play (a silent stretch of either one says nothing about the EQ)
    e_a = (np.abs(m[band]) ** 2).sum(axis=0)
    e_b = (np.abs(i[band]) ** 2).sum(axis=0)
    playing = (e_a > EQ_SILENT_SHARE * (float(e_a.mean()) + EPS)) & (e_b > EQ_SILENT_SHARE * (float(e_b.mean()) + EPS))
    if int(playing.sum()) < 8:
        playing = np.ones(t, bool)
    num = (m[:, playing] * np.conj(i[:, playing])).sum(axis=1)
    den = p[:, playing].sum(axis=1)
    ok = den > 1e-3 * mean_p
    h = np.where(ok, num / (den + EPS), complex(g_fallback))
    turn = eq_side_turn(_eq_side_of(*_eq_side_sums(m, i, playing, fbins, sr)) if side is None else side)
    if turn > 0.0:
        # the sound only Track B has: the fit of B from A turned over is A's power over the cross
        # spectrum, the fit above divided by the share of the bin that matches
        own = (np.abs(m[:, playing]) ** 2).sum(axis=1)
        match = np.clip((np.abs(num) ** 2) / (own * den + EPS), EQ_MATCH_FLOOR, 1.0)
        h = np.where(ok, h * match ** (-turn), h)
    return h


def estimate_transfer(a_ch: np.ndarray, b_ch: np.ndarray, sr: int, g_fallback: float, nfft: int, hop: int,
                      frame_range: tuple[int, int] | None = None, max_frames: int = EQ_MAX_FRAMES,
                      side: float | None = None, fit: str = EQ_FIT_MATCHES) -> np.ndarray:
    """H(f) with B * H ~ A: the EQ or mastering difference, per bin. ``fit`` chooses the estimate.

    Best Matches (the default, and the only estimate up to v6.0.2, kept to the last bit): robust to
    content only one track has. Frames are gated to the third with the least foreign content,
    cells whose residual still looks foreign are dropped, and a median across frequency removes
    the narrow islands that are left. Bins with too little B energy fall back to the scalar gain.
    ``side`` is not used.

    Whole Track: the least squares fit of A
    from B (the cross spectrum of A and B over B's power), which is also the H that leaves the
    least in the difference. Content only Track A has (the vocal, when A is the song and B its
    instrumental) does not move with B, so it averages out of the cross spectrum instead of
    leaning the estimate.

    Content only Track B has (A is the instrumental and B the song) stays in B's power, and that
    fit then turns B down wherever the vocal is (3 to 11 dB with a vocal as loud as the music).
    For such a pair the right fit is the other one, B from A, turned over: A's power over the
    cross spectrum, which is the first fit divided by how much of the two matches in that bin.
    ``side`` says which it is (``eq_extra_side``, worked out here from the same frames when it is
    not given). Above EQ_SIDE_FROM nothing is turned and the answer is the first fit exactly.

    Nothing is chosen by how well the two tracks already match. Keeping only the frames and the
    cells that matched best lifted the range the vocal sits in: the vocal makes a match look
    better wherever it happens to add to the instrumental, so those moments were kept more often
    (about +2 dB from 400 to 630 Hz where the right answer is no change at all). Only the frames
    where either track is silent are left out, as they say nothing about the EQ. A median across
    frequency then removes narrow islands, and bins with too little B energy fall back to the
    scalar gain."""
    n = min(len(a_ch), len(b_ch))
    total = max(1, (n - nfft) // hop + 1)
    lo, hi = frame_range if frame_range else (0, total)
    lo, hi = max(0, lo), min(total, hi)
    count = max(0, hi - lo)
    if count == 0:
        return np.full(nfft // 2 + 1, complex(g_fallback), np.complex64)
    if count > max_frames:
        indices = np.unique(np.linspace(lo, hi - 1, num=max_frames).astype(np.int64))
    else:
        indices = np.arange(lo, hi, dtype=np.int64)
    win = _hann(nfft)
    m = _frames(a_ch.astype(np.float64), indices, nfft, hop, win)
    i = _frames(b_ch.astype(np.float64), indices, nfft, hop, win)
    nbins, t = m.shape
    fbins = np.arange(nbins) * (sr / float(nfft))
    band = (fbins > 150.0) & (fbins < min(8000.0, 0.45 * sr))
    p = (np.abs(i) ** 2)
    sxx = p.sum(axis=1)
    mean_p = float(p.mean()) + EPS
    if fit == EQ_FIT_WHOLE:
        h = _eq_fit_whole(m, i, p, mean_p, band, fbins, sr, g_fallback, side)
    else:
        h = _eq_fit_matches(m, i, p, mean_p, band, g_fallback)
    if nbins >= 9:
        h = sps.medfilt(h.real, 9) + 1j * sps.medfilt(h.imag, 9)
    h = ndimage.uniform_filter1d(h.real, 3, mode="nearest") + 1j * ndimage.uniform_filter1d(h.imag, 3, mode="nearest")
    w = sxx / (sxx + 1e-4 * (float(np.mean(sxx)) + EPS))
    h = w * h + (1.0 - w) * g_fallback
    gm = abs(g_fallback) + EPS
    mag = np.abs(h)
    lim = np.clip(mag, gm / 8.0, gm * 8.0)
    h = h * (lim / (mag + EPS))
    return h.astype(np.complex64)


def transfer_to_fir(h: np.ndarray, nfft: int) -> np.ndarray:
    """A linear filter from H(f): the impulse response centered, Tukey windowed."""
    imp = sfft.irfft(np.asarray(h, np.complex128), nfft)
    imp = np.roll(imp, nfft // 2)
    imp *= sps.windows.tukey(nfft, 0.1)
    return imp


def apply_fir(x: np.ndarray, imp: np.ndarray) -> np.ndarray:
    """Filter ``x`` (n,) with the centered impulse response, same length out."""
    nfft = len(imp)
    full = sps.oaconvolve(x.astype(np.float64), imp)
    return full[nfft // 2:nfft // 2 + len(x)]


@dataclass
class TransferFunction:
    """A global H, or a stack of segment H's crossfaded along the track."""

    nfft: int
    responses: list                      # impulse responses, one per segment
    centers: list                        # segment centers in samples (one entry: global)

    def apply(self, x: np.ndarray, cancel: Callable[[], None] | None = None) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if len(self.responses) == 1:
            return apply_fir(x, self.responses[0])
        n = len(x)
        out = np.zeros(n, np.float64)
        centers = np.asarray(self.centers, np.float64)
        # each segment's filter is applied over the span it influences (to the neighbouring centers)
        # and faded in and out linearly, so neighbouring responses crossfade
        for i, imp in enumerate(self.responses):
            if cancel:
                cancel()
            left = 0 if i == 0 else int(centers[i - 1])
            right = n if i == len(self.responses) - 1 else int(math.ceil(centers[i + 1]))
            margin = self.nfft
            s0, s1 = max(0, left - margin), min(n, right + margin)
            y = apply_fir(x[s0:s1], imp)
            t = np.arange(left, right, dtype=np.float64)
            w = np.ones(right - left, np.float64)
            if i > 0:
                span = max(1.0, centers[i] - centers[i - 1])
                w = np.minimum(w, np.clip((t - centers[i - 1]) / span, 0.0, 1.0))
            if i < len(self.responses) - 1:
                span = max(1.0, centers[i + 1] - centers[i])
                w = np.minimum(w, np.clip((centers[i + 1] - t) / span, 0.0, 1.0))
            out[left:right] += y[left - s0:right - s0] * w
        return out


def build_transfer(a_ch: np.ndarray, b_ch: np.ndarray, sr: int, g_scalar: float, mode: str, segment_s: float,
                   cancel: Callable[[], None] | None = None, side: float | None = None,
                   fit: str = EQ_FIT_MATCHES) -> TransferFunction:
    """The EQ match of one channel. ``fit`` is how the EQ is measured (EQ_FITS). ``side`` is which
    track holds sound the other lacks (``eq_extra_side``), the pair's one answer when the caller
    has it, else worked out from this channel. Only the Whole Track fit uses it."""
    nfft = eq_fft_size(sr)
    hop = nfft // 4
    n = min(len(a_ch), len(b_ch))
    total = max(1, (n - nfft) // hop + 1)
    if mode == EQ_SEGMENTED:
        seg_frames = max(8, int(segment_s * sr / hop))
        responses, centers = [], []
        # which track holds the extra sound is one answer for the whole track, so no segment turns
        # another way than its neighbours
        if side is None and fit == EQ_FIT_WHOLE:
            side = eq_extra_side(a_ch, b_ch, sr, nfft, hop)
        s = 0
        while s < total:
            if cancel:
                cancel()
            e = min(total, s + seg_frames)
            h = estimate_transfer(a_ch, b_ch, sr, g_scalar, nfft, hop, frame_range=(s, e), side=side, fit=fit)
            responses.append(transfer_to_fir(h, nfft))
            centers.append(((s + e) / 2.0) * hop + nfft / 2.0)
            s += seg_frames // 2 if e < total else seg_frames
        return TransferFunction(nfft, responses, centers)
    h = estimate_transfer(a_ch, b_ch, sr, g_scalar, nfft, hop, side=side, fit=fit)
    return TransferFunction(nfft, [transfer_to_fir(h, nfft)], [n / 2.0])


# --- diagnostics ----------------------------------------------------------------------------------
def block_correlation(a_m: np.ndarray, b_m: np.ndarray, sr: int) -> float:
    """The median normalized correlation over one second blocks where both tracks have energy."""
    n = min(len(a_m), len(b_m))
    step = max(256, int(sr))
    coefs = []
    for s in range(0, max(1, n - step + 1), step):
        a = a_m[s:s + step].astype(np.float64)
        b = b_m[s:s + step].astype(np.float64)
        if len(a) < step // 2:
            break
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na < 1e-4 * math.sqrt(len(a)) or nb < 1e-4 * math.sqrt(len(b)):
            continue
        coefs.append(float(a @ b) / (na * nb))
    if not coefs:
        n2 = min(n, 1 << 20)
        a, b = a_m[:n2].astype(np.float64), b_m[:n2].astype(np.float64)
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        return float(a @ b) / (na * nb) if na > 0 and nb > 0 else 0.0
    return float(np.median(coefs))


def cancellation_depth(a_m: np.ndarray, res_m: np.ndarray, b_m: np.ndarray, sr: int) -> float:
    """10 log10 of A's energy over the residual's, over the blocks where B carries at least a
    quarter of A's energy (where there is something to cancel)."""
    n = min(len(a_m), len(res_m), len(b_m))
    blk = max(1024, sr // 10)
    num, den = 0.0, 0.0
    for s in range(0, max(1, n - blk + 1), blk):
        mi = a_m[s:s + blk].astype(np.float64)
        re = res_m[s:s + blk].astype(np.float64)
        it = b_m[s:s + blk].astype(np.float64)
        ei, em = float(it @ it), float(mi @ mi)
        if ei > 0.25 * em and em > 1e-8 * blk:
            num += em
            den += float(re @ re)
    if num <= 0:
        return 0.0
    return float(min(200.0, 10.0 * np.log10(num / max(den, num * 1e-20))))


def detect_hard_echo(res_m: np.ndarray, b_m: np.ndarray, sr: int, windows: int = 8) -> tuple[bool, float, float]:
    """A residual that still correlates with the aligned B at some other lag within +/- 60 ms:
    the timing correction missed, so the difference carries an echo. Measured on a few windows."""
    n = min(len(res_m), len(b_m))
    if n < sr:
        return False, 0.0, 0.0
    max_lag = int(ECHO_RANGE_SECONDS * sr)
    window = int(min(n, 6 * sr))
    starts = np.unique(np.linspace(0, n - window, num=min(windows, max(1, n // window)), dtype=np.int64))
    lags = np.arange(-max_lag, max_lag + 1)
    acc = np.zeros(len(lags), np.float64)
    used = 0
    for start in starts:
        a = res_m[start:start + window].astype(np.float64)
        b = b_m[start:start + window].astype(np.float64)
        ea = float(np.sqrt(a @ a)) + EPS
        eb = float(np.sqrt(b @ b)) + EPS
        if ea < 1e-4 or eb < 1e-4:
            continue
        nf = sfft.next_fast_len(2 * window)
        r = sfft.irfft(sfft.rfft(a, nf) * np.conj(sfft.rfft(b, nf)), nf)
        acc += np.abs(r[lags % nf]) / (ea * eb)
        used += 1
    if not used:
        return False, 0.0, 0.0
    vals = acc / used
    exclude = int(ECHO_EXCLUDE_SECONDS * sr)
    center = len(lags) // 2
    vals[center - exclude:center + exclude + 1] = 0.0
    k = int(np.argmax(vals))
    return bool(vals[k] > ECHO_LEVEL), float(lags[k] * 1000.0 / sr), float(vals[k])


# --- the pipeline ------------------------------------------------------------------------------------
@dataclass
class AlignmentResult:
    aligned: np.ndarray                 # (n, ch) float32, A's axis
    difference: np.ndarray | None       # (n, ch) float32 or None
    report: AlignmentReport


def align_arrays(a: np.ndarray, b: np.ndarray, sr: int, settings: AlignmentSettings | None = None,
                 sr_b: int | None = None, log: Callable[[str], None] | None = None,
                 progress: Callable[[float], None] | None = None,
                 cancel: Callable[[], None] | None = None) -> AlignmentResult:
    """Align ``b`` to ``a``. Both are (frames, channels) float arrays; ``sr`` is A's rate and
    ``sr_b`` B's when it differs. Returns the aligned B, the difference and the report."""
    settings = settings or AlignmentSettings()
    started = time.time()
    report = AlignmentReport(level_mode=settings.level, eq_match=settings.eq_match, eq_fit=settings.eq_fit)

    def say(text: str) -> None:
        if log:
            log(text)

    def tick(fraction: float) -> None:
        if progress:
            progress(max(0.0, min(1.0, fraction)))

    def check() -> None:
        if cancel:
            cancel()

    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    sr = int(sr)
    if sr_b and int(sr_b) != sr:
        say(tr("Track B is {sr_b} Hz, resampling it to Track A's {sr} Hz").format(sr_b=int(sr_b), sr=sr))
        b = resample_to(b, int(sr_b), sr)
        report.resampled_from = int(sr_b)
    a, b = reconcile_channels(a, b, say)
    n = a.shape[0]
    report.sample_rate = sr
    report.duration_s = n / sr
    report.channels = a.shape[1]
    if n == 0 or b.shape[0] == 0:
        from uvr6.inference.recovery import plain_error

        raise plain_error(ValueError, tr_noop("Align Inputs needs two tracks with audio in them. One of the two files is empty."))  # shown as it is

    a_m = to_mono(a)
    b_m = to_mono(b)
    taps = settings.taps

    # 1. the global offset
    check()
    found = estimate_global_offset(a_m, b_m, sr, settings, say, cancel)
    advance, polarity, method = found.advance, found.polarity, found.method
    if abs(advance - round(advance)) < SNAP_SAMPLES:
        advance = float(round(advance))
    if settings.polarity == POLARITY_INVERTED:
        polarity = -1
    elif settings.polarity == POLARITY_NORMAL:
        polarity = 1
    if method != GLOBAL_OFF and polarity != found.polarity:
        looks = "inverted" if found.polarity < 0 else "in phase"
        _warn(report, tr_noop("Track B looks {looks} against Track A, the polarity setting is {polarity} and was kept"),
              shown={"looks": tr("inverted") if found.polarity < 0 else tr("in phase")},
              looks=looks, polarity=settings.polarity)
    report.method = method
    report.offset_samples = advance
    report.offset_ms = advance * 1000.0 / sr
    report.fractional_offset = advance - round(advance)
    report.peak_prominence = found.prominence
    report.polarity_inverted = polarity < 0
    if found.prominence:
        say(tr("Global offset: {offset}, peak {prominence:.1f}x").format(offset=report.offset_text(),
                                                                         prominence=found.prominence))
    else:
        say(tr("Global offset: {offset}").format(offset=report.offset_text()))
    if polarity < 0:
        b = -b
        b_m = -b_m
        say(tr("Polarity: Track B is inverted against Track A, flipping it"))
    # how well the tracks match around that offset decides whether the finer stages have anything
    # to work with: drift and local timing on unrelated material would only invent corrections
    floor = min(settings.min_confidence, RELATED_FLOOR)
    related = method == GLOBAL_OFF or found.match * 100.0 >= floor
    poor_text = tr("The tracks match poorly at that offset ({match:.0f}%), skipping the drift and local timing "
                   "stages").format(match=100.0 * max(0.0, found.match))
    wide_only = False
    if not related and settings.drift_correction and n / sr >= DRIFT_MIN_SECONDS:
        # a big drift (a film transfer) leaves every window but those near the offset outside the
        # confirmation's narrow search: the windows are measured again with a search as wide as
        # such a drift. A pair let through only here must then show that drift (below), or the
        # local timing stage stays off as for unrelated material.
        wide = windowed_match(a_m, b_m, int(round(advance)), int(RELATED_WIDE_PPM * 1e-6 * n) + 8, sign=1)
        related = wide_only = wide.match * 100.0 >= floor

    if not related:
        say(poor_text)
    b_shift_m = apply_advance(b_m, advance, n, taps=taps)
    tick(0.2)

    # 2. drift
    # the time curve and its axis (a float64 array of the full length each) are built when a
    # correction needs them: a Quick run, or one where neither drift nor local
    # timing applies, never allocates them
    curve = None
    t_axis = None

    def axis() -> np.ndarray:
        nonlocal t_axis
        if t_axis is None:
            t_axis = np.arange(n, dtype=np.float64)
        return t_axis

    def base_curve() -> np.ndarray:
        nonlocal curve
        if curve is None:
            curve = np.full(n, float(advance), np.float64)
        return curve

    slope = 0.0
    if settings.drift_correction and method != GLOBAL_OFF and related:
        check()
        intercept, slope, ppm, anchors = estimate_drift(a_m, b_shift_m, sr, cancel)
        report.drift_ppm = ppm
        report.drift_anchors = anchors
        if anchors >= DRIFT_MIN_ANCHORS and abs(ppm) >= settings.drift_min_ppm:
            report.drift_applied = True
            curve = advance + intercept + slope * axis()
            say(tr("Clock drift: {ppm:+.1f} ppm over {anchors} anchors, correcting").format(ppm=ppm, anchors=anchors))
            check()
            b_base_m = apply_time_curve(b_m, curve, n, taps=taps, cancel=cancel)
            i2, s2, ppm2, n2 = estimate_drift(a_m, b_base_m, sr, cancel)
            del b_base_m
            refit_limit = max(DRIFT_REFIT_PPM * 1e-6, DRIFT_REFIT_SHARE * abs(slope))
            if n2 >= DRIFT_MIN_ANCHORS and abs(s2) < refit_limit and abs(i2) < 0.05 * sr:
                curve = curve + i2 + s2 * axis()
                slope += s2
                report.drift_ppm = slope * 1e6
                say(tr("Clock drift refined: {ppm2:+.2f} ppm residual, {i2:+.2f} samples").format(ppm2=ppm2, i2=i2))
        elif anchors:
            say(tr("Clock drift: {ppm:+.1f} ppm measured, below the {drift_min_ppm:g} ppm threshold, not applied").format(
                ppm=ppm, drift_min_ppm=settings.drift_min_ppm))
        else:
            say(tr("Clock drift: track too short for an estimate, skipped"))
    if wide_only and not report.drift_applied:
        related = False                       # no drift line to show for the wide match
        say(poor_text)
    tick(0.4)

    # 3. local timing
    if settings.local_timing != LOCAL_OFF and method != GLOBAL_OFF and related:
        check()
        base_m = (apply_time_curve(b_m, curve, n, taps=taps, cancel=cancel)
                  if report.drift_applied else b_shift_m)
        range_ms = settings.local_range_ms if settings.local_timing == LOCAL_MANUAL else 15.0
        centers, lags, usable = estimate_block_lags(a_m, base_m, sr, settings.block_ms, range_ms, cancel=cancel)
        if usable and len(centers) >= 2:
            resid = np.interp(axis(), centers, lags)
            largest = float(np.max(np.abs(lags)))
            typical = float(np.percentile(np.abs(lags), 90))
            # a correction is worth an interpolation pass when the residual is there in a real
            # part of the track, not when one block strayed by a fraction of a sample
            if largest < 0.35 or (typical < 0.35 and largest < 1.0):
                say(tr("Local timing: residual offsets negligible ({largest:.2f} samples), nothing to correct").format(
                    largest=largest))
            else:
                check()
                probe = apply_time_curve(base_m, resid, n, taps=taps, cancel=cancel)
                c2, l2, usable2 = estimate_block_lags(a_m, probe, sr, settings.block_ms, 3.0, win_ms=200.0,
                                                      min_conf=1.2, cancel=cancel)
                del probe
                if usable2 and len(c2) >= 2:
                    resid = resid + np.interp(axis(), c2, l2)
                candidate = base_curve() + resid
                # a safety net: the local correction is kept only when it makes Track B match Track A
                # at least as well as without it (a wandering correction can ruin the match)
                check()
                corrected_m = apply_time_curve(b_m, candidate, n, taps=taps, cancel=cancel)
                better = block_correlation(a_m, corrected_m, sr) >= block_correlation(a_m, base_m, sr)
                del corrected_m
                if better:
                    curve = candidate
                    report.local_applied = True
                    report.max_residual_ms = float(np.max(np.abs(resid))) * 1000.0 / sr
                    say(tr("Local timing: corrected up to {max_residual_ms:.2f} ms").format(
                        max_residual_ms=report.max_residual_ms))
                else:
                    say(tr("Local timing: its correction matched Track A worse than none, not applied"))
        else:
            say(tr("Local timing: no confident blocks, skipped"))
        del base_m
    del b_shift_m, b_m
    tick(0.55)

    # 4. apply the time curve, once, to every channel alike
    check()
    if report.drift_applied or report.local_applied:
        aligned = apply_time_curve(b, curve, n, taps=taps, cancel=cancel)
    else:
        aligned = apply_advance(b, advance, n, taps=taps, cancel=cancel)
    tick(0.7)

    # 5. level and EQ matching, per channel (the aligned array becomes the matched one in place)
    check()
    eq_side = None
    if settings.eq_match in (EQ_GLOBAL, EQ_SEGMENTED) and settings.eq_fit == EQ_FIT_WHOLE:
        # which track holds sound the other lacks: one answer for the pair, before any channel is matched
        eq_nfft = eq_fft_size(sr)
        eq_side = eq_extra_side(a, aligned, sr, eq_nfft, eq_nfft // 4)
        check()
    matched = aligned
    for ch in range(a.shape[1]):
        check()
        a_ch = np.ascontiguousarray(a[:, ch])
        b_ch = np.ascontiguousarray(aligned[:, ch])
        g = robust_gain(a_ch, b_ch, sr)
        if settings.level == LEVEL_NONE:
            g_used = 1.0
        elif settings.level == LEVEL_MANUAL:
            g_used = float(10.0 ** (settings.manual_gain_db / 20.0))
        else:
            g_used = g
        report.gain_db.append(float(20.0 * np.log10(abs(g_used) + EPS)))
        if settings.eq_match in (EQ_GLOBAL, EQ_SEGMENTED):
            tf = build_transfer(a_ch, b_ch, sr, g_used, settings.eq_match, settings.eq_segment_s, cancel=cancel,
                                side=eq_side, fit=settings.eq_fit)
            out = tf.apply(b_ch, cancel=cancel).astype(np.float32)
            if settings.level == LEVEL_ADAPTIVE:
                out *= adaptive_gain_curve(a_ch, out, sr, 1.0).astype(np.float32)
        elif settings.level == LEVEL_ADAPTIVE:
            out = b_ch * adaptive_gain_curve(a_ch, b_ch, sr, g_used).astype(np.float32)
        else:
            out = b_ch * np.float32(g_used)
        matched[:, ch] = out
        del out, a_ch, b_ch
        tick(0.7 + 0.2 * (ch + 1) / a.shape[1])

    # 6. the difference and the diagnostics
    check()
    difference = (a - matched) if settings.difference else None
    m_m = to_mono(matched)
    correlation = block_correlation(a_m, m_m, sr)
    report.correlation = correlation
    report.confidence = float(100.0 * max(0.0, min(1.0, correlation)))
    res_m = to_mono(difference) if difference is not None else a_m - m_m
    report.cancellation_depth_db = cancellation_depth(a_m, res_m, m_m, sr)
    echo, echo_lag, echo_level = detect_hard_echo(res_m, m_m, sr)
    del res_m, m_m
    report.hard_echo, report.hard_echo_lag_ms, report.hard_echo_level = echo, echo_lag, echo_level
    peak = float(np.max(np.abs(difference if difference is not None else matched)) + EPS)
    report.output_peak_dbfs = float(20.0 * np.log10(peak))
    if method != GLOBAL_OFF and correlation * 100.0 < settings.min_confidence:
        report.poor_match = True
        _warn(report, tr_noop("poor match: confidence {confidence:.0f}% is under the {min_confidence:.0f}% threshold, "
                              "the tracks may not be the same recording"),
              confidence=report.confidence, min_confidence=settings.min_confidence)
        if related and found.match * 100.0 >= settings.min_confidence:
            _warn(report, tr_noop("the tracks do match around the offset but fall out of time along the track: "
                                  "a mode with drift correction and local timing (Standard, Precise) should help"))
    if echo:
        _warn(report, tr_noop("hard echo suspected ({echo_level:.2f} at {echo_lag:+.1f} ms): the timing "
                              "correction may have missed, try a wider local range or another mode"),
              echo_level=echo_level, echo_lag=echo_lag)
    if settings.polarity == POLARITY_AUTO and correlation < -0.05:
        _warn(report, tr_noop("the matched track still correlates negatively with Track A"))
    report.elapsed_s = time.time() - started
    say(tr("Confidence {confidence:.0f}%, cancellation depth {cancellation_depth_db:.1f} dB").format(
        confidence=report.confidence, cancellation_depth_db=report.cancellation_depth_db))
    for warning in report.shown_warnings():
        say(tr("Warning: {warning}").format(warning=warning))
    if settings.strict and (report.poor_match or echo):
        # a plain sentence for the user, the reasons are the warnings just written to the console
        from uvr6.inference.recovery import plain_error

        raise plain_error(AlignmentRefused, STRICT_REFUSED_TEXT)
    tick(1.0)
    return AlignmentResult(aligned=matched, difference=difference, report=report)


__all__ = [
    "AlignmentSettings", "AlignmentReport", "AlignmentResult", "AlignmentRefused", "AlignmentCancelled", "STRICT_REFUSED_TEXT",
    "align_arrays", "cross_correlate", "estimate_global_offset", "GlobalOffset", "windowed_match", "WindowedMatch",
    "estimate_drift", "estimate_block_lags", "polarity_votes",
    "apply_time_curve", "apply_advance", "shift_integer", "robust_gain", "adaptive_gain_curve",
    "estimate_transfer", "eq_extra_side", "eq_side_turn", "build_transfer", "block_correlation", "cancellation_depth",
    "detect_hard_echo",
    "resample_to", "reconcile_channels", "to_mono", "eq_fft_size",
    "ALIGN_MODES", "MODE_STANDARD", "MODE_PRECISE", "MODE_QUICK", "MODE_LEGACY", "MODE_CUSTOM", "MODE_VALUES",
    "GLOBAL_METHODS", "GLOBAL_AUTO", "GLOBAL_XCORR", "GLOBAL_PHAT", "GLOBAL_OFF",
    "LOCAL_MODES", "LOCAL_AUTO", "LOCAL_MANUAL", "LOCAL_OFF",
    "INTERPOLATIONS", "INTERP_STANDARD", "INTERP_HIGH", "INTERP_BEST", "INTERP_TAPS",
    "POLARITIES", "POLARITY_AUTO", "POLARITY_NORMAL", "POLARITY_INVERTED",
    "LEVEL_MODES", "LEVEL_AUTO", "LEVEL_ADAPTIVE", "LEVEL_MANUAL", "LEVEL_NONE",
    "EQ_MODES", "EQ_OFF", "EQ_GLOBAL", "EQ_SEGMENTED", "EQ_FITS", "EQ_FIT_MATCHES", "EQ_FIT_WHOLE",
]
