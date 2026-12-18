"""Key and tempo analysis, and the plan that matches one track to another.

The Key & Tempo Match tool changes Track A to Track B's key and tempo. This module holds the
analysis and the arithmetic, nothing of the UI and nothing of Rubber Band (uvr6.audio.pyrb
renders the plan):

* ``detect_key``: the Krumhansl-Schmuckler key finding. A chroma vector (a constant-Q chroma,
  summed over the track) is correlated with the 24 Krumhansl-Kessler key profiles (12 major, 12
  minor, each the tonic's profile rotated). The key is the best correlated profile. The
  confidence is how clearly it wins: a track with a plain tonal centre scores high, one with
  little harmony (drums, noise, atonal material) scores low, and the runner up is kept in the
  result so the tool can say "or its relative key".

* ``detect_tempo``: an onset strength envelope, its autocorrelation tempogram, the beat
  period that wins under the usual log-normal prior around 120 BPM, then the beat tracker's
  beats to refine the period well below the tempogram's lag resolution (the regular beat
  intervals, averaged). The half and double time readings are reported with their own
  strengths, because detectors are often off by a factor of two and only the user knows which
  reading is the song's.

* ``match_plan``: the semitones that take Track A's tonic to Track B's (the smallest move
  either way) and the tempo ratio, with two caveats: a pitch shift moves the tonic and
  keeps the mode (major stays major), and a ratio near 2 or 1/2 usually means the two tracks
  were counted in different time, not that one must play twice as fast.

Everything works on mono float32: the tempo side at ANALYSIS_RATE (22050 Hz, hop 256: a beat
period grid fine enough that a tempo between two lags is not split in two), the key side at
KEY_RATE (11025 Hz, which still holds the six octaves from C2 the chroma reads and halves the
cost of the harmonic separation that precedes it). Both are sample rate aware: the constant-Q
transform is tuned in hertz and the tempo lags are converted through the hop length in seconds.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np

from uvr6.translate import tr, tr_noop

log = logging.getLogger(__name__)

ANALYSIS_RATE = 22050
KEY_RATE = 11025
HOP = 256                      # onset envelope hop at ANALYSIS_RATE (11.6 ms)
TEMPOGRAM_WINDOW = 768         # local autocorrelation windows of 8.9 s, averaged over the track
CHROMA_HOP = 2048              # chroma frames every 186 ms at KEY_RATE: the key is a property of the whole track
HPSS_FFT = 1024                # the harmonic separation's FFT at KEY_RATE (a 10.8 Hz grid, kernel 31 bins)
SILENCE_RMS = 1e-4             # below this there is nothing to find a key in
MIN_BPM, MAX_BPM = 30.0, 300.0
PRIOR_BPM = 120.0              # the centre of the tempo prior (librosa's)
PRIOR_STD = 1.0                # in octaves
MIN_SECONDS = 2.0              # less than this and there is nothing to analyse

MAJOR, MINOR = "major", "minor"
MODES = (MAJOR, MINOR)
# Krumhansl & Kessler (1982) key profiles, tonic first
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
# Sha'ath (2011, the KeyFinder thesis): Krumhansl's profiles adjusted for recordings. Only the tools
# that ask for it by name use it (AutoMashup). It reads minor keys better and major keys slightly
# worse than the Krumhansl profiles, so it is not the default.
SHAATH_MAJOR_PROFILE = np.array([6.6, 2.0, 3.5, 2.3, 4.6, 4.0, 2.5, 5.2, 2.4, 3.7, 2.3, 3.4])
SHAATH_MINOR_PROFILE = np.array([6.5, 2.7, 3.5, 5.4, 2.6, 3.5, 2.5, 5.2, 4.0, 2.7, 4.3, 3.2])
DEFAULT_KEY_PROFILE = "kk"
KEY_PROFILES = {"kk": (MAJOR_PROFILE, MINOR_PROFILE), "shaath": (SHAATH_MAJOR_PROFILE, SHAATH_MINOR_PROFILE)}
# the conventional spellings: flats for the flat side of the circle of fifths, sharps for the other
MAJOR_NAMES = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
MINOR_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B")
_ALIASES = {"C#": 1, "DB": 1, "D#": 3, "EB": 3, "F#": 6, "GB": 6, "G#": 8, "AB": 8, "A#": 10, "BB": 10,
            "C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11, "FB": 4, "E#": 5, "CB": 11, "B#": 0}


def key_name(pitch_class: int, mode: str) -> str:
    """'C major', 'A minor', 'Eb minor' (the conventional spelling of each key)."""
    names = MAJOR_NAMES if mode == MAJOR else MINOR_NAMES
    return f"{names[int(pitch_class) % 12]} {mode}"


def all_key_names() -> list[str]:
    """The 24 keys in the order a picker lists them: the majors up the scale, then the minors."""
    return [key_name(pc, MAJOR) for pc in range(12)] + [key_name(pc, MINOR) for pc in range(12)]


def parse_key(text: str) -> tuple[int, str] | None:
    """'C major', 'F# minor', 'Bb', 'Am', 'c#m', 'Db maj' to (pitch class, mode); None when it is not a key."""
    if not text:
        return None
    s = str(text).strip().replace("♭", "b").replace("♯", "#")
    if not s:
        return None
    parts = s.split()
    tonic = parts[0]
    rest = " ".join(parts[1:]).lower()
    mode = MAJOR
    if not rest:
        if tonic.endswith("m") and len(tonic) > 1 and tonic[:-1].upper() in _ALIASES:
            tonic, mode = tonic[:-1], MINOR
    elif rest.startswith("min") or rest in ("m", "moll", "aeolian"):
        mode = MINOR
    elif rest.startswith("maj") or rest in ("dur", "ionian"):
        mode = MAJOR
    else:
        return None
    upper = tonic.upper()
    if upper not in _ALIASES:
        return None
    return _ALIASES[upper], mode


@dataclass
class KeyEstimate:
    pitch_class: int
    mode: str
    confidence: float                       # percent: how clearly the key wins
    correlation: float = 0.0                # the winning profile's correlation
    runner_up: tuple[int, str] | None = None
    scores: np.ndarray | None = field(default=None, repr=False)   # the 24 correlations, majors then minors

    @property
    def name(self) -> str:
        return key_name(self.pitch_class, self.mode)

    @property
    def runner_up_name(self) -> str:
        return key_name(*self.runner_up) if self.runner_up else ""

    @property
    def relative(self) -> tuple[int, str]:
        """The relative key (the same notes, the other mode): A minor for C major."""
        return relative_key(self.pitch_class, self.mode)


def relative_key(pitch_class: int, mode: str) -> tuple[int, str]:
    return ((pitch_class + 9) % 12, MINOR) if mode == MAJOR else ((pitch_class + 3) % 12, MAJOR)


def _correlations(chroma: np.ndarray, profile: str = DEFAULT_KEY_PROFILE) -> np.ndarray:
    """The 24 Pearson correlations of a chroma vector with the rotated key profiles (an unknown
    profile name reads as the default one)."""
    major_profile, minor_profile = KEY_PROFILES.get(profile, KEY_PROFILES[DEFAULT_KEY_PROFILE])
    chroma = np.asarray(chroma, dtype=np.float64)
    out = np.zeros(24)
    c = chroma - chroma.mean()
    cn = np.linalg.norm(c)
    if cn <= 0:
        return out
    for mode_index, values in enumerate((major_profile, minor_profile)):
        p = values - values.mean()
        pn = np.linalg.norm(p)
        for tonic in range(12):
            rotated = np.roll(p, tonic)
            out[mode_index * 12 + tonic] = float(np.dot(c, rotated) / (cn * pn))
    return out


def key_from_chroma(chroma: np.ndarray, profile: str = DEFAULT_KEY_PROFILE) -> KeyEstimate:
    """The key of a summed chroma vector (12 values, C first)."""
    scores = _correlations(chroma, profile)
    order = np.argsort(scores)[::-1]
    best, second = int(order[0]), int(order[1])
    r1, r2 = float(scores[best]), float(scores[second])
    # How clearly the winner wins: the margin over the runner up, scaled so a quarter of the
    # correlation range is a clear win, times how well the profile fits at all. A profile
    # correlation of 0.9 is a clean tonal track, 0.65 a middling one and 0.4 a drum loop or noise,
    # whose "key" is an accident of the chroma's shape.
    margin = max(0.0, r1 - r2)
    fit = max(0.0, min(1.0, (r1 - 0.4) / 0.5))
    confidence = 100.0 * fit * min(1.0, margin / 0.1) ** 0.5
    return KeyEstimate(pitch_class=best % 12, mode=MODES[best // 12], confidence=round(confidence, 1), correlation=r1,
                       runner_up=(second % 12, MODES[second // 12]), scores=scores)


def plain_istft(spectrum: np.ndarray, hop: int, length: int) -> np.ndarray:
    """The inverse short time Fourier transform of a mono spectrum (Hann window, centred frames),
    sample for sample what librosa.istft returns for the same input. librosa adds the frames up in
    two functions that numba compiles on the user's computer, and on some computers the second
    call of a session ended the application there with an access violation. The same sums in numpy
    need no compiled step and cost a few hundredths of a second for a whole song."""
    import librosa
    import scipy.fft

    n_fft = 2 * (spectrum.shape[-2] - 1)
    half = n_fft // 2
    n_frames = min(spectrum.shape[-1], int(np.ceil((length + 2 * half) / hop)))
    dtype = librosa.util.dtype_c2r(spectrum.dtype)
    window = librosa.util.pad_center(librosa.filters.get_window("hann", n_fft, fftbins=True), size=n_fft)
    total = n_fft + hop * (n_frames - 1)
    signal = np.zeros(total, dtype=dtype)
    block = max(1, int(librosa.util.MAX_MEM_BLOCK // (spectrum.shape[-2] * spectrum.itemsize)))
    for first in range(0, n_frames, block):
        frames = window[:, np.newaxis] * scipy.fft.irfft(spectrum[:, first:min(first + block, n_frames)], n=n_fft, axis=-2)
        for column in range(frames.shape[-1]):
            start = (first + column) * hop
            signal[start:start + n_fft] += frames[:, column]
    weight = np.zeros(total, dtype=dtype)
    window_squared = window ** 2
    for frame in range(n_frames):
        weight[frame * hop:frame * hop + n_fft] += window_squared
    out = np.zeros(length, dtype=dtype)
    kept = signal[half:half + length]
    out[:len(kept)] = kept
    weight = librosa.util.fix_length(weight[half:], size=length)
    audible = weight > librosa.util.tiny(weight)
    out[audible] /= weight[audible]
    return out


def chroma_of(y: np.ndarray, sr: int, cancel=None) -> np.ndarray | None:
    """The summed constant-Q chroma of a mono track: the 12 pitch classes, loudness weighted,
    from the harmonic part of the signal (percussion carries no key). None for silence."""
    import librosa

    from uvr6.audio.io import _resample

    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=0)
    if int(sr) != KEY_RATE:
        y = _resample(y, int(sr), KEY_RATE)
        sr = KEY_RATE
    if len(y) == 0 or float(np.sqrt(np.mean(np.square(y, dtype=np.float64)))) < SILENCE_RMS:
        return None
    if cancel:
        cancel()
    spectrum = librosa.stft(y, n_fft=HPSS_FFT, hop_length=HPSS_FFT // 4)
    harmonic_spectrum, _ = librosa.decompose.hpss(spectrum, margin=3.0)
    del spectrum
    harmonic = plain_istft(harmonic_spectrum, HPSS_FFT // 4, len(y))
    del harmonic_spectrum
    if cancel:
        cancel()
    chroma = librosa.feature.chroma_cqt(y=harmonic, sr=sr, hop_length=CHROMA_HOP, bins_per_octave=36, n_octaves=6,
                                        fmin=librosa.note_to_hz("C2"), norm=None)
    if cancel:
        cancel()
    # frames with nothing in them say nothing about the key; the rest count by their energy, compressed
    energy = chroma.sum(axis=0)
    keep = energy > 0.05 * (energy.max() if energy.size else 1.0)
    if keep.any():
        chroma = chroma[:, keep]
    summed = np.log1p(chroma).sum(axis=1)
    if not np.isfinite(summed).all() or summed.sum() <= 0:
        return None
    return summed


def detect_key(y: np.ndarray, sr: int, cancel=None, profile: str = DEFAULT_KEY_PROFILE) -> KeyEstimate | None:
    """The musical key of a track (tonic and mode) with a confidence in percent; None for silence."""
    chroma = chroma_of(y, sr, cancel)
    return None if chroma is None else key_from_chroma(chroma, profile)


# --- tempo ---------------------------------------------------------------------------------------
@dataclass
class TempoCandidate:
    bpm: float
    strength: float      # relative to the chosen reading (1.0)
    label: str           # "", "half time", "double time"


@dataclass
class TempoEstimate:
    bpm: float
    confidence: float                 # percent: the beat's prominence and regularity
    candidates: list[TempoCandidate] = field(default_factory=list)
    beats: int = 0                    # how many beats the tracker found

    @property
    def half(self) -> float:
        return round(self.bpm / 2.0, 2)

    @property
    def double(self) -> float:
        return round(self.bpm * 2.0, 2)


def _prior(bpms: np.ndarray) -> np.ndarray:
    """librosa's log-normal tempo prior: a wide bump around 120 BPM."""
    with np.errstate(divide="ignore"):
        logs = np.log2(np.maximum(bpms, 1e-9) / PRIOR_BPM)
    return np.exp(-0.5 * (logs / PRIOR_STD) ** 2)


def tempo_from_onsets(onset_env: np.ndarray, sr: int, hop: int = HOP) -> tuple[float, np.ndarray, np.ndarray]:
    """The coarse tempo from the global autocorrelation tempogram: (bpm, bpms, strengths).

    Each beat period is scored with the support of its half and double periods (a true beat
    has strong correlation at two and four beats as well, a lag of one and a half beats, which
    eighth note patterns correlate at, has not), then the log-normal prior around 120 BPM."""
    import librosa

    tg = librosa.feature.tempogram(onset_envelope=onset_env, sr=sr, hop_length=hop, win_length=TEMPOGRAM_WINDOW)
    strengths = tg.mean(axis=1)
    bpms = librosa.tempo_frequencies(len(strengths), hop_length=hop, sr=sr)
    valid = np.isfinite(bpms) & (bpms >= MIN_BPM) & (bpms <= MAX_BPM)
    if not valid.any():
        return 0.0, bpms, strengths
    score = np.zeros(len(strengths))
    for index in np.flatnonzero(valid):
        bpm, s = float(bpms[index]), float(strengths[index])
        half = _strength_at(bpm / 2, bpms, strengths) if bpm / 2 >= MIN_BPM else s
        double = _strength_at(bpm * 2, bpms, strengths) if bpm * 2 <= MAX_BPM else s
        score[index] = s * (1.0 + 0.5 * half + 0.5 * double) * _prior(np.array([bpm]))[0]
    if not np.isfinite(score).all() or score.max() <= 0:
        return 0.0, bpms, strengths          # nothing periodic: silence, or a floor with no peak
    best = int(np.argmax(score))
    return float(bpms[best]), bpms, strengths


def _strength_at(bpm: float, bpms: np.ndarray, strengths: np.ndarray) -> float:
    """The tempogram's strength at a tempo (its lag bin, the strongest of the neighbours)."""
    valid = np.isfinite(bpms) & (bpms > 0)
    if not np.isfinite(bpm) or bpm <= 0 or not valid.any():
        return 0.0
    distance = np.full(len(bpms), np.inf)
    distance[valid] = np.abs(bpms[valid] - bpm)
    index = int(np.argmin(distance))
    lo, hi = max(0, index - 1), min(len(strengths), index + 2)
    return float(strengths[lo:hi].max())


_warmed = False


def warm_up() -> None:
    """Load the beat tracker's compiled code once: librosa's beat tracker is a set
    of numba functions whose first call in a process costs seconds of loading and linking (not
    compiling: numba's cache holds them), which otherwise sits between Start and the first
    progress of a Key & Tempo run. Called off the GUI thread when the tool is chosen, on a short
    synthetic onset envelope, and once only. Changes nothing about any analysis."""
    global _warmed
    if _warmed:
        return
    _warmed = True
    try:
        import librosa

        env = np.zeros(2048, dtype=np.float32)
        env[::43] = 1.0        # a beat every 43 frames at hop 256 of 22050 Hz: 120 bpm
        librosa.beat.beat_track(onset_envelope=env, sr=ANALYSIS_RATE, hop_length=HOP, bpm=120.0, units="time", trim=False)
    except Exception as e:      # a warm up that fails costs nothing: the real call loads what it needs
        log.debug("beat tracker warm up skipped: %s", e)


def refine_tempo(onset_env: np.ndarray, sr: int, coarse_bpm: float, hop: int = HOP) -> tuple[float, float, int]:
    """Beat tracking at the coarse tempo, then the mean of the regular beat intervals: a period far
    finer than the tempogram's lag grid. Returns (bpm, regularity 0..1, beats)."""
    import librosa

    if coarse_bpm <= 0:
        return 0.0, 0.0, 0
    _, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=hop, bpm=coarse_bpm, units="time",
                                       trim=False)
    beats = np.asarray(beats, dtype=np.float64)
    if len(beats) < 4:
        return coarse_bpm, 0.0, int(len(beats))
    intervals = np.diff(beats)
    median = float(np.median(intervals))
    if median <= 0:
        return coarse_bpm, 0.0, int(len(beats))
    regular = np.abs(intervals - median) <= 0.15 * median
    regularity = float(regular.mean())
    if regular.sum() < 3:
        return coarse_bpm, regularity, int(len(beats))
    period = float(intervals[regular].mean())
    bpm = 60.0 / period
    # the tracker cannot drift by more than the tempogram's own step without being wrong
    if abs(bpm - coarse_bpm) > 0.08 * coarse_bpm:
        bpm = coarse_bpm
    return bpm, regularity, int(len(beats))


def detect_tempo(y: np.ndarray, sr: int, cancel=None) -> TempoEstimate:
    """The tempo of a track in BPM with a confidence, plus its half and double time readings."""
    import librosa

    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=0)
    if cancel:
        cancel()
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP, aggregate=np.median)
    if cancel:
        cancel()
    coarse, bpms, strengths = tempo_from_onsets(onset_env, sr)
    if coarse <= 0:
        return TempoEstimate(bpm=0.0, confidence=0.0)
    bpm, regularity, beats = refine_tempo(onset_env, sr, coarse)
    if cancel:
        cancel()
    # the confidence: how far the chosen lag stands above the tempogram's floor (its median over
    # the valid range: a beat is a peak on a flat plain, noise a bump on a plateau) times how
    # strong the correlation is at all (0.6 and above is a plain beat, drums or not), less a
    # little when the tracker's beats wobble
    valid = np.isfinite(bpms) & (bpms >= MIN_BPM) & (bpms <= MAX_BPM)
    floor = float(np.median(strengths[valid])) if valid.any() else 0.0
    peak = _strength_at(coarse, bpms, strengths)
    prominence = 0.0 if peak <= 0 else max(0.0, min(1.0, (peak - floor) / max(peak, 1e-9)))
    strength = max(0.0, min(1.0, peak / 0.6))
    confidence = 100.0 * prominence * strength * (0.5 + 0.5 * regularity)
    candidates = [TempoCandidate(round(bpm, 2), 1.0, "")]
    for factor, label in ((0.5, "half time"), (2.0, "double time")):
        other = bpm * factor
        if MIN_BPM <= other <= MAX_BPM:
            rel = _strength_at(other, bpms, strengths) / max(peak, 1e-9)
            candidates.append(TempoCandidate(round(other, 2), round(float(rel), 3), label))
    return TempoEstimate(bpm=round(bpm, 2), confidence=round(confidence, 1), candidates=candidates, beats=beats)


# --- a track's analysis ------------------------------------------------------------------------
@dataclass
class TrackAnalysis:
    path: str
    key: KeyEstimate | None
    tempo: TempoEstimate | None
    duration: float

    def summary(self) -> str:
        parts = []
        if self.key is not None:
            parts.append(tr("{name} (key {confidence:.0f}%)").format(name=self.key.name, confidence=self.key.confidence))
        if self.tempo is not None and self.tempo.bpm > 0:
            parts.append(tr("{bpm:.1f} BPM (tempo {confidence:.0f}%)").format(bpm=self.tempo.bpm,
                                                                              confidence=self.tempo.confidence))
        return ", ".join(parts) if parts else tr("no analysis")


def analyze_array(y: np.ndarray, sr: int, path: str = "", want_key: bool = True, want_tempo: bool = True,
                  cancel=None, progress=None, key_profile: str = DEFAULT_KEY_PROFILE) -> TrackAnalysis:
    """Key and tempo of a mono or stereo array (channels first or a flat vector) at any rate."""
    from uvr6.audio.io import _resample

    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=0)
    if int(sr) != ANALYSIS_RATE:
        y = _resample(y, int(sr), ANALYSIS_RATE)
        sr = ANALYSIS_RATE
    duration = len(y) / float(sr)
    if duration < MIN_SECONDS:
        from uvr6.inference.recovery import plain_error

        raise plain_error(ValueError, tr_noop("The track is too short to analyze (less than two seconds)."))  # shown as it is
    key = tempo = None
    if want_key:
        key = detect_key(y, sr, cancel, profile=key_profile)
        if progress:
            progress(0.5)
    if want_tempo:
        tempo = detect_tempo(y, sr, cancel)
        if progress:
            progress(1.0)
    return TrackAnalysis(path=path, key=key, tempo=tempo, duration=duration)


def analyze_file(path: str, want_key: bool = True, want_tempo: bool = True, cancel=None, progress=None,
                 key_profile: str = DEFAULT_KEY_PROFILE) -> TrackAnalysis:
    from uvr6.audio.io import load_audio

    y, sr = load_audio(path, sr=ANALYSIS_RATE, mono=True)
    if cancel:
        cancel()
    return analyze_array(y, sr, path=path, want_key=want_key, want_tempo=want_tempo, cancel=cancel, progress=progress,
                         key_profile=key_profile)


# --- the plan -----------------------------------------------------------------------------------
def transposition(from_pc: int, to_pc: int) -> int:
    """The smallest move in semitones from one tonic to another: -6 to +5 (a tritone goes down)."""
    delta = (int(to_pc) - int(from_pc)) % 12
    return delta - 12 if delta >= 6 else delta


def tempo_ratio(bpm_from: float, bpm_to: float) -> float:
    """The playback speed multiple that takes one tempo to another (above 1 plays faster)."""
    if bpm_from <= 0 or bpm_to <= 0:
        return 1.0
    return float(bpm_to) / float(bpm_from)


@dataclass
class MatchPlan:
    """What the render does to Track A, with the words for it."""
    semitones: int = 0
    key_from: str = ""
    key_to: str = ""
    same_mode: bool = True
    tempo_from: float = 0.0
    tempo_to: float = 0.0
    match_key: bool = False
    match_tempo: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def ratio(self) -> float:
        return tempo_ratio(self.tempo_from, self.tempo_to) if self.match_tempo else 1.0

    @property
    def changes_pitch(self) -> bool:
        return self.match_key and self.semitones != 0

    @property
    def changes_tempo(self) -> bool:
        return self.match_tempo and abs(self.ratio - 1.0) > 1e-4

    @property
    def is_identity(self) -> bool:
        return not self.changes_pitch and not self.changes_tempo

    def suffix(self) -> str:
        """The output file's tag: (Key Matched), (Tempo Matched) or (Key and Tempo Matched)."""
        if self.match_key and self.match_tempo:
            return "_(Key and Tempo Matched)"
        if self.match_key:
            return "_(Key Matched)"
        return "_(Tempo Matched)"

    def stem(self) -> str:
        if self.match_key and self.match_tempo:
            return "Key & Tempo Matched"
        return "Key Matched" if self.match_key else "Tempo Matched"

    def describe(self) -> str:
        """One line for the console, the note under the controls and the Results player. The key
        names and the mode words in it stay English: they are values (parse_key reads them back)."""
        parts = []
        if self.match_key:
            if self.semitones == 0:
                parts.append(tr("no pitch shift ({key_from} already matches {key_to})").format(
                                 key_from=self.key_from, key_to=self.key_to) if self.same_mode
                             else tr("no pitch shift (the tonic of {key_from} already matches {key_to})").format(
                                 key_from=self.key_from, key_to=self.key_to))
            else:
                sign = "+" if self.semitones > 0 else ""
                if self.same_mode:
                    parts.append(tr("{sign}{semitones} semitones ({key_from} to {key_to})").format(
                        sign=sign, semitones=self.semitones, key_from=self.key_from, key_to=self.key_to))
                else:
                    parts.append(tr("{sign}{semitones} semitones (tonic {tonic_from} to {tonic_to}, the track stays "
                                    "{mode})").format(sign=sign, semitones=self.semitones,
                                                      tonic_from=self.key_from.split()[0],
                                                      tonic_to=self.key_to.split()[0], mode=self.key_from.split()[-1]))
        if self.match_tempo:
            ratio = self.ratio
            if abs(ratio - 1.0) <= 1e-4:
                parts.append(tr("tempo unchanged ({tempo_from:g} BPM)").format(tempo_from=self.tempo_from))
            else:
                word = tr("faster") if ratio > 1 else tr("slower")
                parts.append(tr("{tempo_from:g} to {tempo_to:g} BPM ({ratio:.2f}x {word})").format(
                    tempo_from=self.tempo_from, tempo_to=self.tempo_to, ratio=ratio, word=word))
        return ", ".join(parts) if parts else tr("nothing to change")


def match_plan(key_a: tuple[int, str] | None, key_b: tuple[int, str] | None, bpm_a: float, bpm_b: float,
               match_key: bool, match_tempo: bool) -> MatchPlan:
    """The plan for Track A from the (possibly edited) keys and tempos of both tracks."""
    plan = MatchPlan(match_key=bool(match_key and key_a and key_b), match_tempo=bool(match_tempo and bpm_a > 0 and bpm_b > 0))
    if match_key and not plan.match_key:
        plan.notes.append(tr("Match Key needs a key for both tracks: analyze them or pick the keys."))
    if match_tempo and not plan.match_tempo:
        plan.notes.append(tr("Match Tempo needs a tempo for both tracks: analyze them or type the BPM."))
    if plan.match_key:
        pc_a, mode_a = key_a
        pc_b, mode_b = key_b
        plan.key_from, plan.key_to = key_name(pc_a, mode_a), key_name(pc_b, mode_b)
        plan.same_mode = mode_a == mode_b
        plan.semitones = transposition(pc_a, pc_b)
        if not plan.same_mode:
            rel_pc, rel_mode = relative_key(pc_b, mode_b)
            to_relative = transposition(pc_a, rel_pc)
            reach = (tr("no shift reaches it.") if to_relative == 0 else
                     tr("{sign}{to_relative} semitones reach it (set the key by hand).").format(
                         sign="+" if to_relative > 0 else "", to_relative=to_relative))
            plan.notes.append(
                tr("{key_from} and {key_to} differ in mode. A pitch shift moves the tonic and keeps the mode "
                   "(Track A stays {mode_a}). Its relative {rel_mode} key, {relative}, shares Track B's "
                   "notes: {reach}").format(key_from=plan.key_from, key_to=plan.key_to, mode_a=mode_a, rel_mode=rel_mode,
                                            relative=key_name(rel_pc, rel_mode), reach=reach))
    if plan.match_tempo:
        plan.tempo_from, plan.tempo_to = float(bpm_a), float(bpm_b)
        ratio = plan.ratio
        if ratio >= 1.5 or ratio <= 1 / 1.5:
            plan.notes.append(tr("Track A would play {ratio:.2f}x {word}. If the tracks share a feel, one of them was "
                                 "counted in half or double time: use the half and double buttons beside the BPM.").format(
                                     ratio=ratio, word=tr("faster") if ratio > 1 else tr("slower")))
    return plan


__all__ = ["warm_up", "ANALYSIS_RATE", "MAJOR", "MINOR", "MODES", "KeyEstimate", "TempoEstimate", "TempoCandidate", "TrackAnalysis",
           "MatchPlan", "key_name", "all_key_names", "parse_key", "relative_key", "key_from_chroma", "chroma_of",
           "detect_key", "detect_tempo", "tempo_from_onsets", "refine_tempo", "analyze_array", "analyze_file",
           "transposition", "tempo_ratio", "match_plan"]
