"""Ensemble algorithms: how several versions of one stem are merged into one.

UVR5 had three: Max Spec, Min Spec and Average. UVR6 completes the
set with the algorithms of the Music-Source-Separation-Training repository
(ZFTurbo, docs/ensemble.md), whose semantics these follow exactly:

    Maximum Spectrum (Max Spec)   per bin, the complex value with the largest magnitude
    Minimum Spectrum (Min Spec)   per bin, the complex value with the smallest magnitude
    Median Spectrum               per bin, the median of the complex values
    Average Spectrum              per bin, the mean of the complex values
    Maximum Waveform              per sample, the value with the largest absolute value
    Minimum Waveform              per sample, the value with the smallest absolute value
    Median Waveform               per sample, the median
    Average Waveform (Average)    per sample, the mean

The stored names stay UVR5's ("Max Spec", "Min Spec", "Average"), so saved
ensembles and presets load unchanged, and the new ones follow the same
pattern ("Median Spec", "Average Spec", "Max Wave", "Min Wave", "Median
Wave"). The window shows the friendly labels.

The spectral algorithms run on short time Fourier transforms of the inputs
(UVR5: 2048 point frames, hop 1024, which stays the default). The frame
size and hop are the Ensemble Advanced Controls. Length Handling (Pad to
Longest or Trim to Shortest, the stored key ``ensemble_trim_shortest``)
decides whether inputs of different lengths are padded with silence to the
longest or cut to the shortest.
"""
from __future__ import annotations

import numpy as np

from uvr6 import constants as c
from uvr6.translate import tr, tr_noop

MAX_SPEC = c.MAX_SPEC
MIN_SPEC = c.MIN_SPEC
AVERAGE_WAVE = c.AUDIO_AVERAGE
MEDIAN_SPEC = "Median Spec"
AVERAGE_SPEC = "Average Spec"
MAX_WAVE = "Max Wave"
MIN_WAVE = "Min Wave"
MEDIAN_WAVE = "Median Wave"

SPECTRAL = (MAX_SPEC, MIN_SPEC, MEDIAN_SPEC, AVERAGE_SPEC)
WAVEFORM = (MAX_WAVE, MIN_WAVE, MEDIAN_WAVE, AVERAGE_WAVE)
ALGORITHMS = (MAX_SPEC, MIN_SPEC, MEDIAN_SPEC, AVERAGE_SPEC, MAX_WAVE, MIN_WAVE, MEDIAN_WAVE, AVERAGE_WAVE)
LEGACY = (MAX_SPEC, MIN_SPEC, AVERAGE_WAVE)

# in English here (the keys of _KEYS and SHORT_LABELS): label() shows them translated
LABELS = {
    MAX_SPEC: tr_noop("Maximum Spectrum"),
    MIN_SPEC: tr_noop("Minimum Spectrum"),
    MEDIAN_SPEC: tr_noop("Median Spectrum"),
    AVERAGE_SPEC: tr_noop("Average Spectrum"),
    MAX_WAVE: tr_noop("Maximum Waveform"),
    MIN_WAVE: tr_noop("Minimum Waveform"),
    MEDIAN_WAVE: tr_noop("Median Waveform"),
    AVERAGE_WAVE: tr_noop("Average Waveform"),
}
# the pair combo shows two names side by side, so each gets the short form of its first word
SHORT_LABELS = {key: text.replace("Maximum", "Max").replace("Minimum", "Min").replace("Average", "Avg")
                for key, text in LABELS.items()}
_KEYS = {label: key for key, label in LABELS.items()}
_KEYS.update({label: key for key, label in SHORT_LABELS.items()})

# The two stem pairs offered: UVR5's nine (every combination of its three) and one symmetric pair
# per newer algorithm. A saved ensemble with any other pair still loads and runs.
PAIRS = tuple(c.ENSEMBLE_TYPE) + tuple(f"{k}/{k}" for k in (MEDIAN_SPEC, AVERAGE_SPEC, MAX_WAVE, MIN_WAVE, MEDIAN_WAVE))

FFT_SIZES = (256, 512, 1024, 2048, 4096, 8192, 16384)
HOP_DIVISORS = (2, 4, 8)
DEFAULT_FFT_SIZE = 2048
DEFAULT_HOP_DIVISOR = 2


def label(key: str) -> str:
    """The friendly name of a stored algorithm name, translated (unknown names come back as they are)."""
    return tr(LABELS[key]) if key in LABELS else key


def key_of(text: str) -> str:
    """The stored name of a friendly label, in English or as label() shows it translated (or the
    text itself when it is already a name)."""
    if text in _KEYS:
        return _KEYS[text]
    for key, english in LABELS.items():
        if tr(english) == text:
            return key
    return text


def short_label(key: str) -> str:
    return SHORT_LABELS.get(key, key)


def pair_label(pair: str) -> str:
    """"Max Spec/Min Spec" -> "Max Spectrum / Min Spectrum" (a single name gets its full label)."""
    primary, sep, secondary = pair.partition("/")
    if not sep:
        return label(pair)
    return f"{short_label(primary)} / {short_label(secondary)}"


def pair_key(text: str) -> str:
    primary, sep, secondary = text.partition("/")
    if not sep:
        return key_of(text.strip())
    return f"{key_of(primary.strip())}/{key_of(secondary.strip())}"


def is_spectral(key: str) -> bool:
    return key in SPECTRAL


# The algorithms whose result depends on the FFT Size and the Hop Size. Average Spectrum is not one
# of them: the transform is linear, so the average of the spectrograms is the average of the
# waveforms whatever the frame size (to within one rounding step).
FFT_SENSITIVE = (MAX_SPEC, MIN_SPEC, MEDIAN_SPEC)


def uses_spectrum(pair_or_key: str, is_wave: bool = False) -> bool:
    """Whether the FFT settings matter: at least one algorithm in the pair that picks per frequency
    bin (Maximum, Minimum or Median Spectrum), and the Ensemble Waveforms switch off (which turns
    the spectrum algorithms into their waveform twins)."""
    if is_wave:
        return False
    return any(part.strip() in FFT_SENSITIVE for part in pair_or_key.split("/"))


def hop_label(divisor: int) -> str:
    return f"FFT / {int(divisor)}"


def hop_divisor_of(text: str) -> int:
    digits = "".join(ch for ch in str(text) if ch.isdigit())
    value = int(digits) if digits else DEFAULT_HOP_DIVISOR
    return value if value in HOP_DIVISORS else DEFAULT_HOP_DIVISOR


# --- the merges -----------------------------------------------------------------------------------
# A model's weight (Ensemble Mode): how many times it counts in an average, a whole number. It counts
# in the two averages only. A maximum, a minimum and a median pick one model's value, so a weight
# has no meaning there and is never used.
WEIGHTED = (AVERAGE_WAVE, AVERAGE_SPEC)
MIN_WEIGHT = 1
MAX_WEIGHT = 10


def clean_weight(value) -> int:
    """A weight as a whole number from 1 to 10 (anything unreadable is 1)."""
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return MIN_WEIGHT
    return min(MAX_WEIGHT, max(MIN_WEIGHT, number))


def clean_weights(table) -> dict[str, int]:
    """A stored table of weights (model -> weight) with only what counts: text keys and whole numbers
    above 1. A model that is not in the table counts once."""
    if not isinstance(table, dict):
        return {}
    out = {}
    for key, value in table.items():
        if isinstance(key, str) and not isinstance(value, bool) and clean_weight(value) > MIN_WEIGHT:
            out[key] = clean_weight(value)
    return out


def uses_weights(pair_or_key: str) -> bool:
    """Whether a weight changes anything with this algorithm (or either algorithm of a pair)."""
    return any(part in WEIGHTED for part in str(pair_or_key).split("/"))


def active_weights(weights, count: int, algorithm: str) -> list[int] | None:
    """The weights of ``count`` inputs in their lowest terms, or None when they change nothing: no
    weights, an algorithm that is not an average, or every input counting the same. None selects
    the unweighted merge."""
    if weights is None or algorithm not in WEIGHTED:
        return None
    numbers = [clean_weight(w) for w in weights]
    if len(numbers) != count or len(set(numbers)) <= 1:
        return None
    from math import gcd

    common = 0
    for number in numbers:
        common = gcd(common, number)
    return [number // common for number in numbers]


def weighted_mean(arrays, weights, work_type, out_type) -> np.ndarray:
    """The weighted mean of equal shape arrays, summed one input at a time."""
    total = np.zeros(np.shape(arrays[0]), dtype=work_type)
    for array, weight in zip(arrays, weights):
        total += np.asarray(array, dtype=work_type) * weight
    total /= float(sum(weights))
    return total.astype(out_type)


def match_lengths(waves: list[np.ndarray], trim_shortest: bool) -> list[np.ndarray]:
    """Every input (channels, frames) at one length: the shortest, or the longest padded with silence."""
    lengths = [w.shape[-1] for w in waves]
    if trim_shortest:
        n = min(lengths)
        return [w[..., :n] for w in waves]
    n = max(lengths)
    return [w if w.shape[-1] == n else np.pad(w, [(0, 0)] * (w.ndim - 1) + [(0, n - w.shape[-1])]) for w in waves]


def merge_waveforms(waves: list[np.ndarray], algorithm: str, weights=None) -> np.ndarray:
    """Per sample merge of equal length inputs (channels, frames), float32."""
    if weights is not None and algorithm in WEIGHTED:
        return weighted_mean(waves, weights, np.float64, np.float32)
    stack = np.stack([np.asarray(w, dtype=np.float32) for w in waves], axis=0)
    if algorithm in (AVERAGE_WAVE, AVERAGE_SPEC):
        return np.mean(stack, axis=0, dtype=np.float64).astype(np.float32)
    if algorithm in (MEDIAN_WAVE, MEDIAN_SPEC):
        return np.median(stack, axis=0).astype(np.float32)
    magnitude = np.abs(stack)
    pick = np.argmin(magnitude, axis=0) if algorithm in (MIN_WAVE, MIN_SPEC) else np.argmax(magnitude, axis=0)
    return np.take_along_axis(stack, pick[None], axis=0)[0]


def merge_spectra(specs: list[np.ndarray], algorithm: str, weights=None) -> np.ndarray:
    """Per bin merge of equal shape complex spectrograms (channels, bins, frames)."""
    if weights is not None and algorithm in WEIGHTED:
        return weighted_mean(specs, weights, np.complex128, np.complex64)
    stack = np.stack([np.asarray(s, dtype=np.complex64) for s in specs], axis=0)
    if algorithm == AVERAGE_SPEC:
        return np.mean(stack, axis=0).astype(np.complex64)
    if algorithm == MEDIAN_SPEC:
        # ZFTurbo's median_fft: numpy's median over the complex values as they are
        return np.median(stack, axis=0).astype(np.complex64)
    magnitude = np.abs(stack)
    pick = np.argmin(magnitude, axis=0) if algorithm == MIN_SPEC else np.argmax(magnitude, axis=0)
    return np.take_along_axis(stack, pick[None], axis=0)[0]


def tail_padding(length: int, hop: int) -> int:
    """The silence to add after the inputs so the transform has a frame centred at or after their
    last sample: the samples up to the next whole hop.

    Without it the samples after the last frame's centre (up to one hop less one) are rebuilt from
    the falling edge of a single window. The inverse transform divides by that window, which is
    close to zero there, and a spectrogram merged per bin from several inputs is not the transform
    of any one signal, so the division raises the last few milliseconds far above full scale: a
    click at the very end of a Max Spec or Min Spec result whose length is not a whole number of
    hops. The frames before the added one see the same samples (the transform already pads with
    silence), so everything up to the last part frame is sample for sample the same."""
    return (-int(length)) % max(1, int(hop))


def stft(wave: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    import librosa

    return librosa.stft(np.asarray(wave, dtype=np.float32), n_fft=n_fft, hop_length=hop)


def istft(spec: np.ndarray, n_fft: int, hop: int, length: int) -> np.ndarray:
    import librosa

    return librosa.istft(spec, n_fft=n_fft, hop_length=hop, length=length)


def ensemble_arrays(waves: list[np.ndarray], algorithm: str, is_wave: bool = False, fft_size: int = DEFAULT_FFT_SIZE,
                    hop_divisor: int = DEFAULT_HOP_DIVISOR, trim_shortest: bool = False, weights=None) -> np.ndarray:
    """Merge the inputs (channels, frames) with ``algorithm``.

    ``weights`` (one whole number per input) counts in the averages only, see ``active_weights``.

    Ensemble Waveforms (``is_wave``) runs Max Spec and Min Spec per sample, as UVR5 did; the
    waveform algorithms never touch a spectrogram whatever the switch says."""
    if algorithm not in ALGORITHMS:
        # an unknown name is an error, never a silent fallback to a waveform maximum
        raise ValueError(f"Unknown ensemble algorithm: {algorithm!r}. Known: {', '.join(ALGORITHMS)}.")
    if len(waves) == 1:
        return np.asarray(waves[0], dtype=np.float32)
    weights = active_weights(weights, len(waves), algorithm)
    waves = match_lengths([np.atleast_2d(np.asarray(w, dtype=np.float32)) for w in waves], trim_shortest)
    spectral = is_spectral(algorithm) and not is_wave
    if not spectral:
        return merge_waveforms(waves, algorithm, weights)
    n_fft = int(fft_size)
    hop = max(1, n_fft // int(hop_divisor))
    length = waves[0].shape[-1]
    # only at a hop of half the frame: there the last samples hang on the edge of one window. At
    # FFT / 4 and FFT / 8 every sample has at least half a window under it and nothing is raised.
    # And only where one input's value is picked per bin (maximum, minimum, median): an average is
    # the transform of the averaged signal, ends cleanly, and stays sample for sample the same
    picks = algorithm in (MAX_SPEC, MIN_SPEC, MEDIAN_SPEC)
    extra = tail_padding(length, hop) if picks and hop * 2 >= n_fft else 0
    specs = [stft(np.pad(w, [(0, 0)] * (w.ndim - 1) + [(0, extra)]) if extra else w, n_fft, hop) for w in waves]
    merged = merge_spectra(specs, algorithm, weights)
    return np.atleast_2d(istft(merged, n_fft, hop, length + extra))[..., :length].astype(np.float32)


def describe(algorithm: str) -> str:
    """One line for the console and the summary."""
    return label(algorithm)


__all__ = [
    "MAX_SPEC", "MIN_SPEC", "MEDIAN_SPEC", "AVERAGE_SPEC", "MAX_WAVE", "MIN_WAVE", "MEDIAN_WAVE", "AVERAGE_WAVE",
    "SPECTRAL", "WAVEFORM", "ALGORITHMS", "LEGACY", "LABELS", "PAIRS", "FFT_SIZES", "HOP_DIVISORS",
    "DEFAULT_FFT_SIZE", "DEFAULT_HOP_DIVISOR", "SHORT_LABELS", "label", "short_label", "key_of", "pair_label",
    "pair_key", "is_spectral", "tail_padding",
    "uses_spectrum", "hop_label", "hop_divisor_of", "match_lengths", "merge_waveforms", "merge_spectra",
    "ensemble_arrays", "describe", "WEIGHTED", "MIN_WEIGHT", "MAX_WEIGHT", "clean_weight", "clean_weights",
    "uses_weights", "active_weights", "weighted_mean",
]
