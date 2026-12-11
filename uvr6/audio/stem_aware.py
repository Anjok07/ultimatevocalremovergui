"""Stem-aware stretching and shifting.

A whole mix through one Rubber Band setting is a compromise: what keeps a vocal smooth blurs a kick,
and what keeps a kick sharp makes a vocal grainy. Here each stem of the song goes through Rubber Band
with the setting that suits it, and the results are summed again with whatever the stems left over
(the mix minus the stems), so nothing of the song is lost.

This module is the sum only. It takes the mix and its stems as arrays and returns the new mix. It
writes no stem and knows nothing of models: the tool separates first and hands the stems over.

Three things keep the sum sounding like one mix:

* One render for both channels, at full precision. Every stem goes through ``pyrb.render``: a float
  file, both channels in one pass, so the stereo picture holds and nothing meets a 16 bit ceiling.
* The balance. Each setting changes a stem's level by its own amount (the long window can take
  several dB off a bass, Crispness 6 off the drums), so a sum of the raw results has the
  rhythm section too quiet. Every processed stem is brought back to the loudness of the stem it was
  made from: one gain for the whole of it, then a slow correction of what still drifts.
* The timing. Each setting starts an attack a little early, by its own amount, and that amount
  changes with the ratio (the long window: 13 ms early at 0.8, 52 ms at 0.5). The amount is measured
  for the setting and the ratio of the run, on a short test sound, and each stem is moved by it
  before the sum, so a kick and its bass note still land together.

Loudness is K-weighted (ITU-R BS.1770) in 400 ms blocks, and silence does not count.
"""
from __future__ import annotations

import logging

import numpy as np

# scipy.signal is imported where it is used (a render), not at import: the Settings Guide imports this
# module to fill its Stem-aware Model list, and importing scipy.signal there would delay the first
# opening of Time Stretch & Pitch

from uvr6.audio import pyrb, signalsmith
from uvr6.audio.pyrb import RubberBandOptions

log = logging.getLogger(__name__)
VOCALS, BASS, DRUMS, OTHER, LEFTOVER = "vocals", "bass", "drums", "other", "leftover"
# A stem more than this many times the mix's own peak is not a separation of that mix (a real
# song's stems stay near the mix's peak). Such stems cancel each other only while nothing is
# stretched, so their sum would come out far over full scale. Then the whole mix goes through Finer,
# and the log says so.
STEM_TRUST = 4.0

# Each stem's Rubber Band setting. A stem with another name (the guitar and piano of a six stem
# model) is treated as Other.
STEM_SETTINGS: dict[str, RubberBandOptions] = {
    VOCALS: RubberBandOptions(engine=pyrb.ENGINE_FINER, formant=True),
    BASS: RubberBandOptions(window=pyrb.WINDOW_LONG),
    DRUMS: RubberBandOptions(crispness=6),
    OTHER: RubberBandOptions(engine=pyrb.ENGINE_FINER),
    LEFTOVER: RubberBandOptions(),
}
MATCH_LIMIT_DB = 6.0        # a stem is never moved further than this
DRIFT_LIMIT_DB = 3.0        # the slow correction
DRIFT_SECONDS = 3.0
ALIGN_LIMIT_MS = 60.0
SILENT_DB = -90.0


def kind_of(name: str) -> str:
    key = str(name or "").strip().lower()
    for kind in (VOCALS, BASS, DRUMS, LEFTOVER):
        if key == kind or key == kind.rstrip("s"):
            return kind
    return OTHER


def settings_for(name: str, pitched: bool) -> RubberBandOptions:
    """The Rubber Band options of a stem. Formants only matter when the pitch moves."""
    options = STEM_SETTINGS[kind_of(name)]
    if options.formant and not pitched:
        options = RubberBandOptions(**{**options.__dict__, "formant": False})
    return options


# ------------------------------------------------------------------ loudness
_K_CACHE: dict[int, list] = {}


def _k_filters(sr: int) -> list:
    """The two filters of K-weighting for ``sr``: a shelf that lifts the highs, a high pass at 38 Hz."""
    if sr not in _K_CACHE:
        filters = []
        for shelf, f0, q, gain_db in ((True, 1681.9744509555319, 0.7071752369554193, 3.99984385397),
                                      (False, 38.13547087613982, 0.5003270373253953, 0.0)):
            a_ = 10 ** (gain_db / 40.0)
            w0 = 2 * np.pi * f0 / sr
            alpha = np.sin(w0) / (2 * q)
            cw = np.cos(w0)
            if shelf:
                root = 2 * np.sqrt(a_) * alpha
                b = [a_ * ((a_ + 1) + (a_ - 1) * cw + root), -2 * a_ * ((a_ - 1) + (a_ + 1) * cw), a_ * ((a_ + 1) + (a_ - 1) * cw - root)]
                a = [(a_ + 1) - (a_ - 1) * cw + root, 2 * ((a_ - 1) - (a_ + 1) * cw), (a_ + 1) - (a_ - 1) * cw - root]
            else:
                b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
                a = [1 + alpha, -2 * cw, 1 - alpha]
            filters.append((np.array(b) / a[0], np.array(a) / a[0]))
        _K_CACHE[sr] = filters
    return _K_CACHE[sr]


def block_power(y: np.ndarray, sr: int) -> np.ndarray:
    """The K-weighted power of ``y`` (frames, channels) in 400 ms blocks, a quarter block apart."""
    y = np.asarray(y)
    if y.ndim == 1:
        y = y[:, None]
    # one channel at a time, which keeps the float64 working copies of a long song small
    power = np.zeros(len(y), dtype=np.float64)
    from scipy.signal import lfilter

    for channel in range(y.shape[1]):
        z = y[:, channel].astype(np.float64)
        for b, a in _k_filters(sr):
            z = lfilter(b, a, z)
        z *= z
        power += z
    del z
    block, hop = int(0.4 * sr), int(0.1 * sr)
    if len(power) < block:
        return np.array([float(power.mean()) if len(power) else 0.0])
    sums = np.concatenate([[0.0], np.cumsum(power)])
    starts = np.arange(0, len(power) - block + 1, hop)
    return (sums[starts + block] - sums[starts]) / block


def loudness(y: np.ndarray, sr: int) -> float:
    """The loudness of ``y`` in dB (LUFS without its fixed offset). Silence does not count: blocks
    under -70 dB are left out, then blocks more than 10 dB under the average of the rest."""
    blocks = block_power(y, sr)
    live = blocks[blocks > 10 ** (-70 / 10)]
    if live.size == 0:
        return -200.0
    live = live[live > live.mean() * 10 ** (-10 / 10)]
    return float(10 * np.log10(live.mean())) if live.size else -200.0


def match_to_source(done: np.ndarray, source: np.ndarray, sr: int, time_ratio: float = 1.0) -> tuple[np.ndarray, float, float]:
    """``done`` (a processed stem) at the loudness of ``source`` (the stem it was made from).

    Returns the stem, how many dB it was off before and how many it is off after. ``time_ratio``:
    how many times longer ``done`` is than ``source`` (1 when only the pitch moved)."""
    done = np.asarray(done, dtype=np.float32)
    source_db = loudness(source, sr)
    if source_db < SILENT_DB:
        return done, 0.0, 0.0
    before = loudness(done, sr) - source_db
    if before < -150:
        return done, before, before         # nothing came out: there is nothing to bring back
    first = -float(np.clip(before, -MATCH_LIMIT_DB, MATCH_LIMIT_DB))
    out = done * np.float32(10 ** (first / 20))
    # what still drifts, block by block, against the source at the same moment of the music
    hop, block = int(0.1 * sr), int(0.4 * sr)
    power_done, power_source = block_power(out, sr), block_power(source, sr)
    t_done = (np.arange(len(power_done)) * hop + block / 2) / sr
    t_source = (np.arange(len(power_source)) * hop + block / 2) / sr * time_ratio
    source_at = np.interp(t_done, t_source, power_source)
    floor = max(float(power_source.max()), 1e-12) * 10 ** (-30 / 10)
    live = (source_at > floor) & (power_done > floor)
    if int(live.sum()) > 8:
        diff = np.zeros(len(power_done))
        diff[live] = 10 * np.log10(source_at[live] / power_done[live])
        # a slow curve only: an average over three seconds of the live blocks, a few dB at most. A
        # fast one would pump.
        # never wider than the stem itself: a three second file has fewer blocks than three seconds of them
        width = max(3, min(int(DRIFT_SECONDS * sr / hop), len(power_done)) | 1)
        width = width if width <= len(power_done) else max(1, len(power_done) - (1 - len(power_done) % 2))
        kernel = np.hanning(width)
        weight = np.convolve(live.astype(float), kernel, mode="same")
        curve = np.where(weight > 1e-6, np.convolve(np.where(live, diff, 0.0), kernel, mode="same") / np.maximum(weight, 1e-6), 0.0)
        curve = np.clip(curve, -DRIFT_LIMIT_DB, DRIFT_LIMIT_DB)
        gain = np.interp(np.arange(len(out), dtype=np.float32) / np.float32(sr), t_done, curve).astype(np.float32)
        np.power(np.float32(10.0), gain / np.float32(20.0), out=gain)
        out = out * gain[:, None]
        del gain
        # the two gains together stay inside the limit: a stem 17 dB down comes up 6 dB, not 12
        room = MATCH_LIMIT_DB - abs(first)
        left = float(np.clip(source_db - loudness(out, sr), -room, room))
        out = out * np.float32(10 ** (left / 20))
    return out.astype(np.float32), before, loudness(out, sr) - source_db


# ------------------------------------------------------------------ timing
_OFFSETS: dict[tuple, float] = {}
PROBE_HITS = 8


def _probe(sr: int, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """A short test sound and the times of its hits: clicks, or low notes for the bass."""
    times = 0.75 + 0.5 * np.arange(PROBE_HITS)
    y = np.zeros(int(sr * (times[-1] + 1.0)), dtype=np.float32)
    rng = np.random.default_rng(3)
    for t in times:
        i = int(t * sr)
        if kind == BASS:
            k = int(0.3 * sr)
            y[i:i + k] = 0.6 * np.sin(2 * np.pi * 55 * np.arange(k) / sr) * np.exp(-np.arange(k) / (0.08 * sr))
        else:
            k = int(0.005 * sr)
            y[i:i + k] = 0.6 * rng.standard_normal(k) * np.linspace(1, 0, k)
    y += (0.005 * np.sin(2 * np.pi * 110 * np.arange(len(y)) / sr)).astype(np.float32)     # a quiet bed, as in music
    return np.stack([y, y], axis=1), times


def _starts(y: np.ndarray, sr: int, expected: np.ndarray, reach: float) -> float:
    """How far, on average, the hits of ``y`` start from ``expected``, in seconds (minus: early)."""
    mono = np.abs(y.mean(axis=1))
    found = []
    for t in expected:
        a, b = int((t - reach) * sr), int((t + reach) * sr)
        part = mono[max(0, a):b]
        if part.size < 8 or part.max() < 1e-4:
            continue
        found.append((max(0, a) + int(np.argmax(part > 0.25 * part.max()))) / sr - t)
    return float(np.mean(found)) if found else 0.0


def by_signalsmith(kind: str, signalsmith_on: bool) -> bool:
    """Whether a stem goes through Signalsmith when it is the tool's engine: every stem but the drums.
    Signalsmith is cleaner on vocals, bass and
    the rest, and worse on drum hits when the music gets faster, so the drums stay on Rubber Band (and
    keep their hits moved whole). Without Rubber Band on the computer the drums go through it too."""
    return bool(signalsmith_on) and (kind != DRUMS or not pyrb.rubberband_available())


def attack_offset(options: RubberBandOptions, kind: str, sr: int, time_ratio: float, semitones: float, cancel=None,
                  engine: str = "") -> float:
    """How many seconds early (minus) or late this setting starts an attack at this ratio and shift.

    Measured once for each setting and ratio on a test sound of four seconds, then kept. It belongs
    to the setting and the ratio, never to the song."""
    by_ss = engine == signalsmith.SIGNALSMITH
    setting = (signalsmith.SIGNALSMITH, bool(options.formant)) if by_ss else tuple(sorted(options.__dict__.items()))
    key = (setting, BASS if kind == BASS else "hit", int(sr), round(float(time_ratio), 4), round(float(semitones), 3))
    if key not in _OFFSETS:
        probe, times = _probe(sr, kind)
        reach = 0.12 * max(1.0, time_ratio)
        source = _starts(probe, sr, times, 0.12)
        if by_ss:
            out = signalsmith.render(probe, sr, time_ratio=time_ratio, semitones=semitones, formant=bool(options.formant),
                                     cancel=cancel)
        else:
            out = pyrb.render(probe, sr, time_ratio=time_ratio, semitones=semitones, options=options, cancel=cancel)
        _OFFSETS[key] = float(np.clip(_starts(out, sr, times * time_ratio, reach) - source * time_ratio,
                                      -ALIGN_LIMIT_MS / 1000, ALIGN_LIMIT_MS / 1000))
    return _OFFSETS[key]


def shifted(y: np.ndarray, frames: int) -> np.ndarray:
    """``y`` moved ``frames`` later (earlier when negative), at the same length."""
    if frames == 0:
        return y
    out = np.zeros_like(y)
    if frames > 0:
        out[frames:] = y[:len(y) - frames]
    else:
        out[:len(y) + frames] = y[-frames:]
    return out


def _fit(y: np.ndarray, frames: int, channels: int) -> np.ndarray:
    if y.shape == (frames, channels) and y.dtype == np.float32:
        return y                    # already the right shape: no copy (a long song has five of these)
    out = np.zeros((frames, channels), dtype=np.float32)
    k = min(frames, len(y))
    out[:k] = y[:k, :channels]
    return out


# ------------------------------------------------------------------ drum hits
# For Time Stretch a drum hit is not stretched: it is moved whole to its new place, and only what
# rings after it is Rubber Band's. The hits keep their level and their place.
# False gives the drums as Rubber Band alone makes them.
DRUM_HITS = True
HIT_PRE_MS = 4.0        # the way in, just before the attack
HIT_MS = 28.0           # the attack itself, kept as it was played
HIT_FADE_MS = 12.0      # the way back into the stretched ring
HIT_GAP_MS = 60.0       # attacks closer together than this count as one hit
HIT_RISE_DB = 9.0       # how far the level must jump over the 12 ms before it
HIT_FLOOR_DB = -40.0    # under the loudest moment: quieter jumps are not hits


def hit_starts(y: np.ndarray, sr: int) -> np.ndarray:
    """Where the drum hits of ``y`` start, in frames. A hit is a jump of the level, of the whole
    sound or of its highs (a hi-hat over a ringing kick), over the 12 ms before it."""
    mono = np.asarray(y, dtype=np.float32)
    if mono.ndim == 2:
        mono = mono.mean(axis=1)
    hop = max(1, int(round(0.0015 * sr)))
    frame = 4 * hop
    if len(mono) < 16 * frame:
        return np.zeros(0, dtype=np.int64)
    starts = np.arange(0, len(mono) - frame, hop)

    def rise(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sums = np.concatenate([[0.0], np.cumsum(z.astype(np.float64) ** 2)])
        energy = (sums[starts + frame] - sums[starts]) / frame
        floor = max(float(energy.max()), 1e-20) * 1e-6
        run = np.concatenate([[0.0], np.cumsum(energy)])
        before = np.full(len(energy), np.inf)
        before[12:] = (run[8:len(energy) - 4] - run[:len(energy) - 12]) / 8.0     # frames n-12 to n-5: none overlaps frame n
        level = 10 * np.log10(energy + floor)
        return level - 10 * np.log10(before + floor), level - float(level.max())

    low, low_level = rise(mono)
    high, high_level = rise(np.diff(mono, prepend=mono[:1]))
    is_hit = ((low >= HIT_RISE_DB) & (low_level >= HIT_FLOOR_DB)) | ((high >= HIT_RISE_DB) & (high_level >= HIT_FLOOR_DB))
    gap = int(HIT_GAP_MS / 1000 * sr)
    reach = int(0.010 * sr)
    level = np.abs(mono)
    found: list[int] = []
    for n in np.flatnonzero(is_hit):
        a = int(starts[n])
        if found and a + frame - found[-1] < gap:
            continue
        # to the frame: where the level first reaches a quarter of the attack's top
        part = level[a:a + frame + reach]
        top = float(part.max()) if part.size else 0.0
        if top <= 0.0:
            continue
        first = a + int(np.argmax(part >= 0.25 * top))
        if found and first - found[-1] < gap:
            continue
        found.append(first)
    return np.asarray(found, dtype=np.int64)


def with_hits(done: np.ndarray, source: np.ndarray, sr: int, time_ratio: float, starts: np.ndarray | None = None) -> np.ndarray:
    """``done`` (the drums after Rubber Band, lined up and balanced) with every hit of ``source`` (the
    drums before) put back whole at its new place. Between the hits ``done`` is untouched."""
    starts = hit_starts(source, sr) if starts is None else np.asarray(starts, dtype=np.int64)
    if not len(starts):
        return done
    pre, body, fade = int(HIT_PRE_MS / 1000 * sr), int(HIT_MS / 1000 * sr), int(HIT_FADE_MS / 1000 * sr)
    out = np.array(done, dtype=np.float32, copy=True)
    way_in = np.linspace(0.0, 1.0, pre, endpoint=False, dtype=np.float32)
    for k, start in enumerate(starts):
        nxt = int(starts[k + 1]) if k + 1 < len(starts) else len(source)
        # never into the next hit, before the stretch or after it
        length = min(body + fade, nxt - int(start) - pre, int((nxt - int(start)) * time_ratio) - pre)
        a, o = int(start) - pre, int(round(int(start) * time_ratio)) - pre
        if length < fade or a < 0 or o < 0 or a + pre + length > len(source) or o + pre + length > len(out):
            continue
        window = np.ones(pre + length, dtype=np.float32)
        window[:pre] = way_in
        window[-fade:] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32)))
        window = window[:, None]
        out[o:o + pre + length] = out[o:o + pre + length] * (1.0 - window) + source[a:a + pre + length] * window
    return out


# ------------------------------------------------------------------ the sum
def render(mix: np.ndarray, stems: dict[str, np.ndarray], sr: int, *, time_ratio: float = 1.0, semitones: float = 0.0,
           progress=None, cancel=None, report: list | None = None, signalsmith_on: bool = False) -> np.ndarray:
    """The mix stretched by ``time_ratio`` and shifted by ``semitones``, stem by stem.

    ``signalsmith_on``: the tool's Engine is Signalsmith. Then every stem but the
    drums goes through Signalsmith, and the timing and the balance are kept the same way.

    ``mix`` and every stem are (frames, channels) at ``sr``, the stems as long as the mix (a shorter
    one is padded). ``progress(fraction)`` follows the stems, ``cancel()`` may raise to stop.
    ``report``, when given, gets one line for each part: (name, the dB it was off its source before
    the balance, the dB it is off after, the milliseconds it was moved)."""
    mix = np.asarray(mix, dtype=np.float32)
    if mix.ndim == 1:
        mix = mix[:, None]
    frames, channels = mix.shape
    pitched = abs(semitones) > 1e-9
    if abs(time_ratio - 1.0) <= 1e-9 and not pitched:
        return mix.copy()
    parts = {str(name): _fit(np.asarray(stem, dtype=np.float32).reshape(len(stem), -1), frames, channels) for name, stem in stems.items()}
    top = float(np.abs(mix).max()) if mix.size else 0.0
    whole = bool(parts) and top > 0.0 and max(float(np.abs(part).max()) for part in parts.values()) > STEM_TRUST * top
    if whole:
        log.warning("Stem-aware: the stems are not a separation of this audio (a stem peaks at %.1f times the mix), "
                    "so the whole mix goes through Finer", max(float(np.abs(part).max()) for part in parts.values()) / top)
        parts = {}
    parts[LEFTOVER] = mix - sum(parts.values()) if parts else mix.copy()
    out_frames = int(round(frames * time_ratio))
    total = np.zeros((out_frames, channels), dtype=np.float32)
    live = [name for name, part in parts.items() if loudness(part, sr) > SILENT_DB]
    for index, name in enumerate(live):
        if cancel is not None:
            cancel()
        part = parts.pop(name)      # let go once it is summed: only one part is held beside the total
        options = RubberBandOptions(engine=pyrb.ENGINE_FINER) if whole else settings_for(name, pitched)
        kind = kind_of(name)

        def step(fraction: float, index=index) -> None:
            if progress is not None:
                progress((index + min(max(fraction, 0.0), 1.0)) / len(live))

        if by_signalsmith(kind, signalsmith_on):
            done = _fit(signalsmith.render(part, sr, time_ratio=time_ratio, semitones=semitones, formant=bool(options.formant),
                                           progress=step, cancel=cancel), out_frames, channels)
            offset = attack_offset(options, kind, sr, time_ratio, semitones, cancel=cancel, engine=signalsmith.SIGNALSMITH)
        else:
            done = _fit(pyrb.render(part, sr, time_ratio=time_ratio, semitones=semitones, options=options, progress=step,
                                    cancel=cancel), out_frames, channels)
            offset = attack_offset(options, kind, sr, time_ratio, semitones, cancel=cancel)
        done = shifted(done, -int(round(offset * sr)))
        done, before, after = match_to_source(done, part, sr, time_ratio)
        if DRUM_HITS and kind == DRUMS and not pitched:
            done = with_hits(done, part, sr, time_ratio)
        total += done
        del done, part
        if report is not None:
            report.append((name, before, after, -offset * 1000.0))
    if progress is not None:
        progress(1.0)
    return total
