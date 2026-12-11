"""Output levels: peaks, decibels, normalization and the limiter.

No Qt here, and nothing model specific: this is the one place UVR
measures and shapes the level of audio that is about to be written or
played. The separation pipeline, the audio tools and the Finished
Results player all come here, so a stem written by Separation and a mix
auditioned in the player are limited by the same code.

Conventions: audio arrays are float, ``(frames, channels)`` (a mono
signal may be ``(frames,)``), values are linear with 1.0 at digital full
scale. Levels in decibels are dBFS (``0.0`` is full scale).

Normalization is peak normalization: the loudest sample of the finished
audio is moved to a target level, quieter material is raised as much as
louder material is lowered, silence stays silence, and audio already at
the target is left alone. ``linked_gain`` gives a set of stems one gain
from the loudest peak among them, so their balance is kept. Loudness
(LUFS) normalization is a different feature and is not here. The
measurement is a sample peak; ``true_peak`` measures the peaks between
the samples (4 times oversampled) and is kept apart from it.

The limiter is a stereo linked look ahead peak limiter for offline and
streamed audio alike: it reduces gain only where the signal would pass
the ceiling, by exactly as much as needed, with a smooth attack over the
look ahead (so the reduction is in place a sample before the peak and
stays a sample after it), a hold and an exponential release. Its output
never exceeds the ceiling, and a signal under the ceiling comes out as
it went in. It never raises anything. The work is numpy over blocks,
with the state carried between blocks, so the output is the same for
any block size, deterministic, with no sample by sample Python. There
is no clipping anywhere in it.

Sample peak and true peak are kept apart. Sample peak: the ceiling is
checked against the samples. True peak: the ceiling is checked against
the signal a converter reconstructs between the samples, measured the
way ITU-R BS.1770 defines it, 4 times oversampling through the 48 tap
interpolation filter of its Annex 2 (``BS1770_PHASES``, the published
coefficients). The gain still shapes the original samples, and the
detector keeps ``TRUE_PEAK_MARGIN_DB`` in hand for the little a gain
that changes between two samples moves the peak between them. What a
4 times meter cannot see is documented by the standard itself: a peak
right at the Nyquist frequency can read up to 0.69 dB low (0.55 dB at
0.45 of the sample rate), which is why -1 dBTP is the usual ceiling for
delivery.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Iterator

import numpy as np

from uvr6.lazy import LazyModule
from uvr6.translate import tr_noop

ndimage = LazyModule("scipy.ndimage")      # imported on first use: the window imports this module for its names

FULL_SCALE = 1.0
SILENCE = 1e-9                      # a peak under this is silence: nothing is raised
MIN_TARGET_DB = -60.0
MAX_TARGET_DB = 0.0
MAX_NORMALIZE_GAIN_DB = 60.0        # a stem more than this under its target is noise or near silence: it is
                                    # raised this much and no further (per stem mode, or a quiet linked file)
MIN_CEILING_DB = -20.0
MAX_CEILING_DB = 0.0                # never above digital full scale
OVERSAMPLE = 4                      # true peak detection: ITU-R BS.1770 oversamples by 4
TRUE_PEAK_MARGIN_DB = 0.05          # what the true peak detector keeps in hand: a gain that moves between two
                                    # samples shifts the peak between them a little, past what the detector saw
TRUE_PEAK_UNDER_READ_DB = 0.69      # BS.1770 Annex 2: the most a 4 times meter under reads a peak at Nyquist
_RELEASE_MIN_MS = 5.0
LIMITED_FRAME_DB = 0.01             # a frame counts as limited in the statistics from this much reduction
_CHUNK = 1 << 16                    # the release recursion is vectorized over chunks of at most this
DEFAULT_BLOCK = _CHUNK              # frames per block when a whole array is streamed through the limiter

# ITU-R BS.1770-4/5 Annex 2, Table 1: the 4 times over-sampling interpolation FIR, 48 taps as 4
# phases of 12, verbatim. Phases 0 and 3 mirror each other, as do 1 and 2 (the filter is
# symmetric), and every value is a multiple of 1/8192, as the standard tabulates them.
BS1770_PHASES = (
    (0.0017089843750, 0.0109863281250, -0.0196533203125, 0.0332031250000, -0.0594482421875, 0.1373291015625,
     0.9721679687500, -0.1022949218750, 0.0476074218750, -0.0266113281250, 0.0148925781250, -0.0083007812500),
    (-0.0291748046875, 0.0292968750000, -0.0517578125000, 0.0891113281250, -0.1665039062500, 0.4650878906250,
     0.7797851562500, -0.2003173828125, 0.1015625000000, -0.0582275390625, 0.0330810546875, -0.0189208984375),
    (-0.0189208984375, 0.0330810546875, -0.0582275390625, 0.1015625000000, -0.2003173828125, 0.7797851562500,
     0.4650878906250, -0.1665039062500, 0.0891113281250, -0.0517578125000, 0.0292968750000, -0.0291748046875),
    (-0.0083007812500, 0.0148925781250, -0.0266113281250, 0.0476074218750, -0.1022949218750, 0.9721679687500,
     0.1373291015625, -0.0594482421875, 0.0332031250000, -0.0196533203125, 0.0109863281250, 0.0017089843750),
)
_TP_TAPS = OVERSAMPLE * len(BS1770_PHASES[0])     # 48

# the values saved in the settings, so English: the Settings Guide shows them through tr()
MODE_PER_STEM = tr_noop("Per Stem")
MODE_LINKED = tr_noop("Linked")
NORMALIZE_MODES = (MODE_LINKED, MODE_PER_STEM)


# ---------------------------------------------------------------------------- conversions
def db_to_gain(db: float) -> float:
    return float(10.0 ** (float(db) / 20.0))


def gain_to_db(gain: float) -> float:
    """-inf for a gain of zero (silence), never an error."""
    gain = float(gain)
    return float(20.0 * math.log10(gain)) if gain > 0.0 else -math.inf


def _frames_channels(audio: np.ndarray) -> np.ndarray:
    """(frames, channels) float64 view (or copy) of any accepted shape."""
    a = np.asarray(audio)
    if a.ndim == 1:
        a = a[:, None]
    return a


# ---------------------------------------------------------------------------- validation
def is_finite(audio: np.ndarray) -> bool:
    return bool(np.isfinite(np.asarray(audio)).all())


def sanitize(audio: np.ndarray) -> tuple[np.ndarray, int]:
    """The audio with every NaN and infinity replaced by silence, and how many there were.
    The array is returned as it was (not a copy) when it was already finite."""
    a = np.asarray(audio)
    # the usual case (every sample finite) is settled by one reduction without a full size mask.
    # The min and the max of a finite array are finite, and a NaN or an infinity anywhere makes
    # one of them not
    if a.size == 0:
        return a, 0
    if a.dtype.kind == "f" and np.isfinite(a.min()) and np.isfinite(a.max()):
        return a, 0
    bad = ~np.isfinite(a)
    count = int(bad.sum())
    if count == 0:
        return a, 0
    out = np.array(a, copy=True)
    out[bad] = 0.0
    return out, count


# ---------------------------------------------------------------------------- measurement
def sample_peak(audio: np.ndarray) -> float:
    """The largest absolute sample over every channel (0.0 for empty audio)."""
    a = np.asarray(audio)
    if a.size == 0:
        return 0.0
    # max(|x|) is the larger of the max and of minus the min: the same number as np.abs(a).max()
    # without a full size copy, a NaN still carrying through either way
    high = float(a.max())
    low = float(a.min())
    if high != high or low != low:        # a NaN
        return float("nan")
    return max(abs(high), abs(low))


_TP_PHASES: np.ndarray | None = None


def _interpolation_phases() -> np.ndarray:
    """The BS.1770 interpolation filter as its 4 polyphase parts (made once per process):
    ``phases[p]`` holds every fourth tap of the 48, so the sample between two input samples is one
    short convolution of the input rather than a long one of a zero stuffed signal."""
    global _TP_PHASES
    if _TP_PHASES is None:
        _TP_PHASES = np.array(BS1770_PHASES, dtype=np.float64)
    return _TP_PHASES


def interpolation_taps() -> np.ndarray:
    """The 48 taps of the BS.1770 filter in their over-sampled order (phase 0 first), for anyone
    who wants to run the filter the long way: zero stuff by 4, convolve, take the magnitude."""
    phases = _interpolation_phases()
    taps = np.empty(_TP_TAPS, dtype=np.float64)
    for p in range(OVERSAMPLE):
        taps[p::OVERSAMPLE] = phases[p]
    return taps


def true_peak_delay() -> int:
    """How many input samples the true peak detector lags: the filter's group delay, rounded up."""
    return int(math.ceil((_TP_TAPS - 1) / 2.0 / OVERSAMPLE))


def _history(channels: int, zi: np.ndarray | None) -> np.ndarray:
    phases = _interpolation_phases()
    return np.zeros((phases.shape[1] - 1, channels), dtype=np.float64) if zi is None else zi


def oversampled_levels(audio: np.ndarray, zi: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """For every input frame, the largest absolute value the 4 times oversampled signal takes
    between it and the next frame, over every channel: ``(frames,)``, and the filter state to
    carry into the next block (pass it back as ``zi``). Nothing of the oversampled signal is kept."""
    a = _frames_channels(audio)
    frames, channels = a.shape
    phases = _interpolation_phases()
    history = _history(channels, zi)
    levels = np.zeros(frames, dtype=np.float64)
    for c in range(channels):
        column = np.concatenate([history[:, c], a[:, c].astype(np.float64, copy=False)])
        for p in range(OVERSAMPLE):
            np.maximum(levels, np.abs(np.convolve(column, phases[p], mode="valid")), out=levels)
    joined_tail = np.concatenate([history, a.astype(np.float64, copy=False)])[-history.shape[0]:] if history.shape[0] else history
    return levels, joined_tail


def oversample(audio: np.ndarray, zi: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``audio`` (frames, channels) at 4 times the rate, (frames * 4, channels), and the filter
    state to carry into the next block (pass the returned state back as ``zi``)."""
    a = _frames_channels(audio).astype(np.float64, copy=False)
    frames, channels = a.shape
    phases = _interpolation_phases()
    history = _history(channels, zi)
    joined = np.concatenate([history, a])
    out = np.empty((frames, OVERSAMPLE, channels), dtype=np.float64)
    for c in range(channels):
        for p in range(OVERSAMPLE):
            out[:, p, c] = np.convolve(joined[:, c], phases[p], mode="valid")
    return out.reshape(frames * OVERSAMPLE, channels), joined[joined.shape[0] - history.shape[0]:]


def true_peak(audio: np.ndarray) -> float:
    """The largest absolute value of the 4 times oversampled signal: the peak between the samples
    a converter reconstructs. A little above ``sample_peak`` on most material, never below it."""
    a = _frames_channels(audio)
    if a.size == 0:
        return 0.0
    levels, state = oversampled_levels(a)
    tail, _ = oversampled_levels(np.zeros((true_peak_delay() + 1, a.shape[1])), state)   # the filter's own tail
    return float(max(levels.max(), tail.max(), sample_peak(a)))


def measure_peak(audio: np.ndarray, true_peak_detection: bool = False) -> float:
    """The sample peak, or the true peak when asked."""
    return true_peak(audio) if true_peak_detection else sample_peak(audio)


# ---------------------------------------------------------------------------- normalization
def normalize_gain(peak: float, target_db: float = 0.0) -> float:
    """The gain that puts ``peak`` at ``target_db``: 1.0 for silence, 1.0 when it is there already,
    never more than ``MAX_NORMALIZE_GAIN_DB`` of gain (a stem that far under its target is noise or
    near silence, and a finite, sane gain is better than an enormous one)."""
    peak = float(peak)
    if not math.isfinite(peak) or peak <= SILENCE:
        return 1.0
    target = db_to_gain(min(max(float(target_db), MIN_TARGET_DB), MAX_TARGET_DB))
    gain = min(target / peak, db_to_gain(MAX_NORMALIZE_GAIN_DB))
    return 1.0 if abs(gain - 1.0) < 1e-9 else float(gain)


def linked_gain(peaks, target_db: float = 0.0) -> float:
    """One gain for a set of stems: the loudest peak among them goes to the target, every stem
    gets the same gain, so their balance is kept."""
    peaks = [float(p) for p in peaks if math.isfinite(float(p))]
    return normalize_gain(max(peaks) if peaks else 0.0, target_db)


def apply_gain(audio: np.ndarray, gain: float) -> np.ndarray:
    """``audio * gain`` in the audio's own float type; the same array when the gain is 1."""
    if gain == 1.0:
        return audio
    a = np.asarray(audio)
    if not np.issubdtype(a.dtype, np.floating):
        a = a.astype(np.float32)
    return (a * a.dtype.type(gain)).astype(a.dtype, copy=False)


@dataclass
class NormalizeResult:
    peak: float             # measured before the gain
    gain: float             # applied
    replaced: int = 0       # NaN / inf samples turned into silence

    @property
    def gain_db(self) -> float:
        return gain_to_db(self.gain)

    @property
    def changed(self) -> bool:
        return self.gain != 1.0 or self.replaced > 0


def normalize(audio: np.ndarray, target_db: float = 0.0) -> tuple[np.ndarray, NormalizeResult]:
    """Peak normalize one piece of audio to ``target_db``. Invalid samples are silenced first."""
    audio, replaced = sanitize(audio)
    peak = sample_peak(audio)
    gain = normalize_gain(peak, target_db)
    return apply_gain(audio, gain), NormalizeResult(peak=peak, gain=gain, replaced=replaced)


# ---------------------------------------------------------------------------- the limiter
def _sliding_max(values: np.ndarray, window: int) -> np.ndarray:
    """out[i] = max(values[i : i + window]) for every i with a full window."""
    if window <= 1:
        return values.copy()
    full = ndimage.maximum_filter1d(values, size=window, mode="constant", cval=0.0, origin=-(window // 2))
    return full[: values.size - window + 1]


class _Box:
    """A trailing box average of ``size`` values that carries its state between blocks."""

    def __init__(self, size: int):
        self.size = max(1, int(size))
        self.tail = np.zeros(self.size - 1, dtype=np.float64)

    def run(self, values: np.ndarray) -> np.ndarray:
        if self.size == 1:
            return values
        run = np.concatenate([self.tail, values])
        csum = np.concatenate([[0.0], np.cumsum(run)])
        self.tail = run[-(self.size - 1):]
        return (csum[self.size:] - csum[:-self.size]) / self.size


@dataclass
class LimiterStats:
    """What the limiter saw and did since its reset: the numbers the detailed log prints."""
    ceiling_db: float = 0.0
    true_peak: bool = False
    frames: int = 0                     # frames in
    input_peak: float = 0.0             # the largest sample in (linear)
    detected_peak: float = 0.0          # the largest level the detector measured: the true peak when it is on
    output_peak: float = 0.0            # the largest sample out
    max_reduction_db: float = 0.0       # the deepest gain reduction
    limited_frames: int = 0             # frames that left with at least LIMITED_FRAME_DB of reduction
    invalid_samples: int = 0            # NaN / inf samples silenced on the way in

    @property
    def limited_share(self) -> float:
        """The share of frames that were reduced, 0.0 to 1.0."""
        return self.limited_frames / self.frames if self.frames else 0.0

    def line(self) -> str:
        kind = "true peak" if self.true_peak else "sample peak"
        text = (f"ceiling {self.ceiling_db:+.1f} dB ({kind}), in {gain_to_db(self.input_peak):+.2f} dBFS"
                + (f" ({gain_to_db(self.detected_peak):+.2f} dBTP)" if self.true_peak else "")
                + f", out {gain_to_db(self.output_peak):+.2f} dBFS, reduction {self.max_reduction_db:.2f} dB, "
                f"limited {self.limited_frames} of {self.frames} frames ({self.limited_share * 100:.1f}%)")
        if self.invalid_samples:
            text += f", {self.invalid_samples} invalid sample(s) silenced"
        return text


class Limiter:
    """A stereo linked look ahead peak limiter that works block by block.

    ``process(block)`` takes ``(frames, channels)`` audio and returns as many frames, delayed by
    ``latency`` samples (the look ahead, plus the detector's lag with true peak detection).
    ``flush()`` returns the last ``latency`` frames. ``limit_stream`` and ``limit`` below take the
    delay out again for a stream or a whole array. Nothing is kept beyond the state, so a track
    of any length streams through in constant memory.

    The gain curve is computed in decibels of reduction. For every sample the detector gives the
    linked level (the loudest channel decides) and the reduction that level needs to sit at the
    ceiling, with a millionth of a decibel to spare. A sliding maximum turns that into what each
    output sample must already have in place: the largest requirement from one sample before it
    to the look ahead after it, so the full reduction is there a sample before a peak and stays
    a sample after it (an inter sample peak lies between two samples, and both carry it). Two
    box averages over the look ahead shape that into a smooth attack (a raised ramp with no
    corner at either end, the full value reached on time), and the release lets the reduction
    decay exponentially with the time constant ``release_ms``. The state of every stage carries
    from block to block, so the output does not depend on how the audio was cut into blocks.
    Nothing is ever raised, and a signal that never passes the ceiling comes out exactly as it
    went in (apart from the delay). Non finite samples are silenced on the way in and counted.
    """

    def __init__(self, samplerate: int, ceiling_db: float = 0.0, lookahead_ms: float = 2.0,
                 release_ms: float = 80.0, true_peak: bool = False, channels: int = 2):
        self.samplerate = int(max(1, samplerate))
        self.ceiling_db = float(min(max(float(ceiling_db), MIN_CEILING_DB), MAX_CEILING_DB))
        self.ceiling = db_to_gain(self.ceiling_db)
        self.true_peak = bool(true_peak)
        # the level the detector holds the signal under: the ceiling, less the margin with true peaks
        self.threshold = db_to_gain(self.ceiling_db - (TRUE_PEAK_MARGIN_DB if self.true_peak else 0.0))
        self.lookahead = max(1, int(round(float(lookahead_ms) * self.samplerate / 1000.0)))
        self.release_ms = max(_RELEASE_MIN_MS, float(release_ms))
        self.channels = int(max(1, channels))
        self._decay = math.exp(-1000.0 / (self.release_ms * self.samplerate))
        # the release recursion is vectorized with weights of decay ** -k: chunks short enough that
        # they stay far from overflowing (exp(600)) at any rate and release
        self._chunk = int(min(_CHUNK, max(1024, 600.0 * self.release_ms * self.samplerate / 1000.0)))
        k = np.arange(1, self._chunk + 1, dtype=np.float64)
        self._grow = self._decay ** -k          # the weights, made once
        self._fade = self._decay ** k
        self._detector_delay = true_peak_delay() if self.true_peak else 0
        # the sliding maximum looks from one sample before the output sample to the look ahead after it
        self._window = self.lookahead + 2
        # the attack: two box averages whose combined length is one short of the look ahead, so the
        # full reduction is in place one sample before the peak
        span = max(self.lookahead - 1, 0)
        self._box_sizes = (max(1, (span + 1) // 2), max(1, span + 1 - max(1, (span + 1) // 2))) if span else (1, 1)
        self.reset()

    # --- state ----------------------------------------------------------------------------------
    @property
    def latency(self) -> int:
        """Frames of delay between the input and the output."""
        return self.lookahead + self._detector_delay

    @property
    def attack_frames(self) -> int:
        """Over how many frames the reduction rises to its full value before a peak."""
        return self._box_sizes[0] + self._box_sizes[1] - 1

    def reset(self) -> None:
        self._delay = np.zeros((self.latency, self.channels), dtype=np.float64)   # audio waiting to be shaped
        self._need = np.zeros(self._window - 1, dtype=np.float64)   # the last requirements (the look ahead)
        self._boxes = (_Box(self._box_sizes[0]), _Box(self._box_sizes[1]))
        self._release = 0.0                                 # the reduction at the end of the last block
        self._level_tail = np.zeros(self._detector_delay, dtype=np.float64)   # sample levels waiting for the detector
        self._tp_state: np.ndarray | None = None
        self._dtype = np.float32                            # the float type of the last block in (flush answers in it)
        self.stats = LimiterStats(self.ceiling_db, self.true_peak)
        self.frames_in = 0
        self.frames_out = 0

    @property
    def max_reduction_db(self) -> float:
        """The deepest gain reduction applied since the reset, in decibels."""
        return self.stats.max_reduction_db

    # --- processing -----------------------------------------------------------------------------
    def _levels(self, block: np.ndarray) -> np.ndarray:
        """The linked level of every sample, on the clock of the detector. With true peak detection
        the oversampling filter answers ``true_peak_delay`` samples late, so the sample levels are
        held back as long to meet it, and the audio is delayed as much more (see ``latency``)."""
        level = np.abs(block[:, 0])
        for c in range(1, block.shape[1]):
            np.maximum(level, np.abs(block[:, c]), out=level)    # linked: the loudest channel decides
        self.stats.input_peak = max(self.stats.input_peak, float(level.max()))
        if not self.true_peak:
            self.stats.detected_peak = self.stats.input_peak
            return level
        tp, self._tp_state = oversampled_levels(block, self._tp_state)
        d = self._detector_delay
        joined = np.concatenate([self._level_tail, level])
        self._level_tail = joined[joined.size - d:]
        detected = np.maximum(joined[: block.shape[0]], tp)
        self.stats.detected_peak = max(self.stats.detected_peak, float(detected.max()))
        return detected

    def _reduction(self, level: np.ndarray) -> np.ndarray:
        """Decibels of reduction each sample asks for (0 under the ceiling), with a millionth of a
        decibel to spare so rounding never leaves a sample a hair over."""
        reduction = np.zeros(level.shape[0], dtype=np.float64)
        over = level > self.threshold
        if over.any():
            reduction[over] = 20.0 * np.log10(level[over] / self.threshold) + 1e-6
        return reduction

    def _release_curve(self, ramp: np.ndarray) -> np.ndarray:
        """e[n] = max(ramp[n], e[n-1] * decay), vectorized over chunks."""
        out = np.empty_like(ramp)
        prev = self._release
        for start in range(0, ramp.size, self._chunk):
            chunk = ramp[start:start + self._chunk]
            n = chunk.size
            grow, fade = self._grow[:n], self._fade[:n]
            held = np.maximum.accumulate(chunk * grow) * fade     # the largest past value, decayed since
            e = np.maximum(held, prev * fade)                     # and what the last block left, decayed
            out[start:start + n] = e
            prev = float(e[-1]) if n else prev
        self._release = prev
        return out

    early_out = True    # the idle block early out below (False runs the full loop for every block)

    def process(self, block: np.ndarray) -> np.ndarray:
        """Shape one block. Returns the same number of frames, ``latency`` frames behind the input,
        in the block's float type."""
        x = _frames_channels(block)
        dtype = x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32
        self._dtype = dtype
        x = x.astype(np.float64, copy=False)
        n = x.shape[0]
        if n == 0:
            return np.zeros((0, x.shape[1]), dtype=dtype)
        if x.shape[1] != self.channels:
            raise ValueError(f"the limiter was made for {self.channels} channels, got {x.shape[1]}")
        finite = np.isfinite(x)
        if not finite.all():
            self.stats.invalid_samples += int(x.size - np.count_nonzero(finite))
            x = np.where(finite, x, 0.0)
        level = self._levels(x)
        if (self.early_out and self._release == 0.0 and not self._need.any()
                and not self._boxes[0].tail.any() and not self._boxes[1].tail.any()
                and not (level > self.threshold).any()):
            # Idle, and nothing in this block is over the threshold: every stage below would turn
            # zeros into zeros (no requirement waiting in the look ahead, both attack boxes empty,
            # the release decayed to exactly zero) and leave the state at zero, and the audio
            # would come out as it went in, delayed. So the block is handed on as it is, the
            # delay line and the counts kept as the full loop keeps them. The
            # detector above ran as usual, so with true peak detection its state moved on too.
            delayed = np.concatenate([self._delay, x])
            out = delayed[:n]
            self.stats.output_peak = max(self.stats.output_peak, float(np.abs(out).max()))
            self._delay = delayed[n:]
            self.frames_in += n
            self.frames_out += n
            self.stats.frames = self.frames_in
            return out.astype(dtype, copy=False)
        need = self._reduction(level)
        # the sliding maximum: for every output sample, the largest requirement from the sample
        # before it to the look ahead after it
        joined = np.concatenate([self._need, need])
        ahead = _sliding_max(joined, self._window)     # one per output sample of this block
        self._need = joined[n:]
        # the attack: two box averages make a smooth rise to that maximum
        ramp = self._boxes[1].run(self._boxes[0].run(ahead))
        # the release, then the gain
        reduction = self._release_curve(ramp)
        deepest = float(reduction.max())
        self.stats.max_reduction_db = max(self.stats.max_reduction_db, deepest)
        # the audio, delayed, shaped by the gain (left alone where no reduction is asked)
        delayed = np.concatenate([self._delay, x])
        out = delayed[:n]
        if deepest > 0.0:
            active = reduction > 0.0
            gain = np.ones(n, dtype=np.float64)
            gain[active] = 10.0 ** (-reduction[active] / 20.0)
            out = out * gain[:, None]
            # the first ``latency`` output frames are the delay line's silence, not audio; the release
            # tail decays for ever, so a frame counts as limited from LIMITED_FRAME_DB of reduction
            self.stats.limited_frames += int(np.count_nonzero(reduction[max(0, self.latency - self.frames_out):] >= LIMITED_FRAME_DB))
        self.stats.output_peak = max(self.stats.output_peak, float(np.abs(out).max()))
        self._delay = delayed[n:]
        self.frames_in += n
        self.frames_out += n
        self.stats.frames = self.frames_in
        return out.astype(dtype, copy=False)

    def flush(self) -> np.ndarray:
        """The frames still in the delay line, shaped: call once at the end of a stream."""
        if self.latency == 0:
            return np.zeros((0, self.channels), dtype=self._dtype)
        tail = self.process(np.zeros((self.latency, self.channels), dtype=self._dtype))
        self.frames_in -= self.latency       # the silence pushed in is not audio
        self.stats.frames = self.frames_in
        return tail

    def __repr__(self) -> str:
        return (f"Limiter(ceiling={self.ceiling_db:+.1f} dB, lookahead={self.lookahead} frames, "
                f"release={self.release_ms:.0f} ms, true_peak={self.true_peak})")


def limit_stream(blocks: Iterable[np.ndarray], limiter: Limiter) -> Iterator[np.ndarray]:
    """Run a stream of blocks through ``limiter`` and yield the limited audio aligned with the input:
    the delay is dropped from the front and the tail is flushed at the end, so the frames that
    come out are exactly the frames that went in, in order, as the writer should receive them."""
    skip = limiter.latency
    for block in blocks:
        out = limiter.process(block)
        if skip:
            if out.shape[0] <= skip:
                skip -= out.shape[0]
                continue
            out, skip = out[skip:], 0
        if out.shape[0]:
            yield out
    tail = limiter.flush()
    if skip:
        tail = tail[skip:]
    if tail.shape[0]:
        yield tail


def blocks_of(audio: np.ndarray, block_frames: int = DEFAULT_BLOCK) -> Iterator[np.ndarray]:
    """An array as a stream of ``(frames, channels)`` blocks (views, nothing copied)."""
    a = _frames_channels(audio)
    for start in range(0, a.shape[0], max(1, int(block_frames))):
        yield a[start:start + block_frames]


@dataclass
class LimitResult:
    ceiling_db: float
    max_reduction_db: float     # the deepest gain reduction applied
    stats: LimiterStats | None = None

    @property
    def changed(self) -> bool:
        return self.max_reduction_db > 1e-6


def limit(audio: np.ndarray, samplerate: int, ceiling_db: float = 0.0, true_peak: bool = False,
          block_frames: int = DEFAULT_BLOCK, **kwargs) -> tuple[np.ndarray, LimitResult]:
    """Limit a whole piece of audio in memory, block by block, with the delay removed: the result
    has the same length and alignment as the input and never exceeds the ceiling. Audio under the
    ceiling is returned as it was (the same array object), untouched. One output array is made,
    in the input's float type, and filled as the stream comes out."""
    source = np.asarray(audio)
    a = _frames_channels(source)
    if a.size == 0:
        return audio, LimitResult(float(ceiling_db), 0.0)
    limiter = Limiter(samplerate, ceiling_db, true_peak=true_peak, channels=a.shape[1], **kwargs)
    if not true_peak and sample_peak(a) <= limiter.ceiling:
        return audio, LimitResult(limiter.ceiling_db, 0.0)
    dtype = source.dtype if np.issubdtype(source.dtype, np.floating) else np.float32
    out = np.empty(a.shape, dtype=dtype)
    pos = 0
    for piece in limit_stream(blocks_of(a, block_frames), limiter):
        out[pos:pos + piece.shape[0]] = piece
        pos += piece.shape[0]
    if limiter.max_reduction_db <= 0.0:
        return audio, LimitResult(limiter.ceiling_db, 0.0, limiter.stats)    # the detector never asked for anything
    if source.ndim == 1:
        out = out[:, 0]
    return out, LimitResult(limiter.ceiling_db, limiter.max_reduction_db, limiter.stats)


# ---------------------------------------------------------------------------- output safety
def clamp(audio: np.ndarray) -> np.ndarray:
    """The last resort before a device or an integer encoder: nothing past full scale leaves. A
    hard clip, used only where the limiter is off and the user chose to hear the overs."""
    return np.clip(audio, -FULL_SCALE, FULL_SCALE)


def over_full_scale(audio: np.ndarray) -> bool:
    return sample_peak(audio) > FULL_SCALE


__all__ = ["db_to_gain", "gain_to_db", "sample_peak", "true_peak", "measure_peak", "true_peak_delay", "oversample", "oversampled_levels", "sanitize", "interpolation_taps", "BS1770_PHASES", "LimiterStats", "limit_stream", "blocks_of", "DEFAULT_BLOCK", "TRUE_PEAK_MARGIN_DB", "TRUE_PEAK_UNDER_READ_DB",
           "is_finite", "normalize_gain", "linked_gain", "apply_gain", "normalize", "NormalizeResult", "Limiter",
           "limit", "LimitResult", "clamp", "over_full_scale", "MODE_PER_STEM", "MODE_LINKED", "NORMALIZE_MODES",
           "MIN_TARGET_DB", "MAX_TARGET_DB", "MAX_NORMALIZE_GAIN_DB", "MIN_CEILING_DB", "MAX_CEILING_DB", "FULL_SCALE", "OVERSAMPLE"]
