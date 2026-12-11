"""AudioSR's signal side (``audiosr/utils.py`` and ``lowpass.py``), operation for operation.

The waveform normalisation and padding (numpy float32), the log mel and magnitude STFT the model
reads (a reflect padded uncentered torch STFT, 2048 points, hop 480, a periodic Hann window, a
slaney librosa mel bank of 256 bands from 20 Hz to 24 kHz, the log of the magnitudes clamped at
1e-5), the cutoff detector (the bin where the cumulative summed magnitude passes a fraction of
its total), the low pass front end (a scipy IIR of a randomly chosen family, forward and
backward, around a resample_poly down and up hard cut), the low mel band splice and the time
domain splice (librosa STFT at its defaults, the low bins of the input put back with a bounded
energy ratio). Everything is the reference's own expression in the same dtype, so a seeded run
reproduces the reference bit for bit.
"""
from __future__ import annotations

import numpy as np
import torch

SAMPLE_RATE = 48000
N_FFT = 2048
HOP = 480
WIN = 2048
N_MEL = 256
MEL_FMIN = 20
MEL_FMAX = 24000
SEGMENT_SECONDS = 5.12          # the model's latent grid: 512 frames, padded up to a multiple
FILTER_FAMILIES = ["butter", "cheby1", "ellip", "bessel"]
LOWPASS_ORDER = 8
CUTOFF_PERCENTILE = 0.985
MIN_CUTOFF_HZ = 1000            # below this the input is treated as full band (the reference's "almost empty" rule)

_mel_basis: dict = {}
_hann_window: dict = {}


# ----------------------------------------------------------------------------------- the waveform
def normalize_wav(waveform: np.ndarray) -> np.ndarray:
    """``normalize_wav``: zero mean, a 0.5 peak (float32 numpy, the reference's expressions)."""
    waveform = waveform - np.mean(waveform)
    waveform = waveform / (np.max(np.abs(waveform)) + 1e-8)
    return waveform * 0.5


def pad_wav(waveform: np.ndarray, target_length: int) -> np.ndarray:
    """``pad_wav``: [1, samples] zero padded at the end to ``target_length`` (or returned as is)."""
    waveform_length = waveform.shape[-1]
    assert waveform_length > 100, "Waveform is too short, %s" % waveform_length
    if waveform_length == target_length:
        return waveform
    temp_wav = np.zeros((1, target_length), dtype=np.float32)
    temp_wav[:, 0:waveform_length] = waveform
    return temp_wav


def padded_duration(duration: float) -> float:
    """The reference's rounding of a duration up to a multiple of 5.12 s (a duration already on the
    grid stays, as its ``duration % 5.12 != 0`` test says)."""
    if duration % SEGMENT_SECONDS != 0:
        return duration + (SEGMENT_SECONDS - duration % SEGMENT_SECONDS)
    return duration


def target_frames(pad_duration: float) -> int:
    return int(pad_duration * 100)


# ----------------------------------------------------------------------------------- the features
def _mel_and_window(device):
    key = str(device)
    if key not in _mel_basis:
        from librosa.filters import mel as librosa_mel_fn

        mel = librosa_mel_fn(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MEL, fmin=MEL_FMIN, fmax=MEL_FMAX)
        _mel_basis[key] = torch.from_numpy(mel).float().to(device)
        _hann_window[key] = torch.hann_window(WIN).to(device)
    return _mel_basis[key], _hann_window[key]


def mel_spectrogram(y: torch.Tensor) -> tuple:
    """``mel_spectrogram_train``: ``y`` [1, samples] float32 to (log mel [256, frames], magnitude
    STFT [1025, frames])."""
    mel_basis, window = _mel_and_window(y.device)
    pad = int((N_FFT - HOP) / 2)
    y = torch.nn.functional.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    stft_spec = torch.stft(y, N_FFT, hop_length=HOP, win_length=WIN, window=window, center=False, pad_mode="reflect",
                           normalized=False, onesided=True, return_complex=True)
    stft_spec = torch.abs(stft_spec)
    mel = torch.log(torch.clamp(torch.matmul(mel_basis, stft_spec), min=1e-5) * 1)
    return mel[0], stft_spec[0]


def pad_spec(spec: torch.Tensor, target_frame: int) -> torch.Tensor:
    """``pad_spec``: [frames, bins] cut or zero padded to ``target_frame`` frames, an even bin count."""
    n_frames = spec.shape[0]
    p = target_frame - n_frames
    if p > 0:
        spec = torch.nn.ZeroPad2d((0, 0, 0, p))(spec)
    elif p < 0:
        spec = spec[0:target_frame, :]
    if spec.size(-1) % 2 != 0:
        spec = spec[..., :-1]
    return spec


def wav_features(waveform, target_frame: int) -> tuple:
    """``wav_feature_extraction``: a [1, samples] waveform (numpy or tensor) to (log mel [frames,
    256], magnitude STFT [frames, 1025]), both at ``target_frame`` frames."""
    waveform = waveform[0, ...]
    waveform = torch.FloatTensor(waveform)
    log_mel_spec, stft = mel_spectrogram(waveform.unsqueeze(0))
    log_mel_spec = torch.FloatTensor(log_mel_spec.T)
    stft = torch.FloatTensor(stft.T)
    return pad_spec(log_mel_spec, target_frame), pad_spec(stft, target_frame)


# ----------------------------------------------------------------------------------- the cutoffs
def _find_cutoff(x, percentile: float) -> int:
    percentile = x[-1] * percentile
    for i in range(1, x.shape[0]):
        if x[-i] < percentile:
            return x.shape[0] - i
    return 0


def locate_cutoff_bin(stft: torch.Tensor, percentile: float = CUTOFF_PERCENTILE) -> int:
    """``_locate_cutoff_freq``: the bin of a [frames, bins] magnitude spectrogram where the
    cumulative summed magnitude passes ``percentile`` of its total (0 when it never drops)."""
    magnitude = torch.abs(stft)
    energy = torch.cumsum(torch.sum(magnitude, dim=0), dim=0)
    return _find_cutoff(energy, percentile)


def detect_cutoff_hz(stft: torch.Tensor) -> float:
    """The reference's cutoff frequency for the low pass: the detected STFT bin as a fraction of 1024
    bins times 24 kHz, 24 kHz when it comes out under 1 kHz (an almost empty input)."""
    cutoff_freq = (locate_cutoff_bin(stft, percentile=CUTOFF_PERCENTILE) / 1024) * 24000
    if cutoff_freq < MIN_CUTOFF_HZ:
        cutoff_freq = 24000
    return cutoff_freq


def choose_filter_family() -> str:
    """The reference's random draw of the low pass family, from numpy's global generator (seeded by
    the run's seed just before)."""
    return str(np.random.choice(FILTER_FAMILIES))


# ----------------------------------------------------------------------------------- the low pass
def align_length(x=None, y=None, Lx=None):
    assert y is not None
    if Lx is None:
        Lx = len(x)
    Ly = len(y)
    if Lx == Ly:
        return y
    elif Lx > Ly:
        return np.pad(y, (0, Lx - Ly), mode="constant")
    return y[:Lx]


def _limit(integer, high, low):
    if integer > high:
        return high
    elif integer < low:
        return low
    return int(integer)


def stft_hard_lowpass(data: np.ndarray, lowpass_ratio: float, fs_ori: int) -> np.ndarray:
    from scipy.signal import resample_poly

    fs_down = int(lowpass_ratio * fs_ori)
    y = resample_poly(data, fs_down, fs_ori)
    y = resample_poly(y, fs_ori, fs_down)
    if len(y) != len(data):
        y = align_length(data, y)
    return y


def lowpass_filter(x: np.ndarray, highcut: int, fs: int, order: int, ftype: str) -> np.ndarray:
    from scipy.signal import bessel, butter, cheby1, cheby2, ellip, sosfiltfilt

    nyq = 0.5 * fs
    hi = highcut / nyq
    if ftype == "butter":
        sos = butter(order, hi, btype="low", output="sos")
    elif ftype == "cheby1":
        sos = cheby1(order, 0.1, hi, btype="low", output="sos")
    elif ftype == "cheby2":
        sos = cheby2(order, 60, hi, btype="low", output="sos")
    elif ftype == "ellip":
        sos = ellip(order, 0.1, 60, hi, btype="low", output="sos")
    elif ftype == "bessel":
        sos = bessel(order, hi, btype="low", output="sos")
    else:
        raise ValueError(f"The lowpass filter {ftype} is not supported")
    y = sosfiltfilt(sos, x)
    if len(y) != len(x):
        y = align_length(x, y)
    y_len = len(y)
    y = stft_hard_lowpass(y, hi, fs_ori=fs)
    y = sosfiltfilt(sos, y)
    if len(y) != y_len:
        y = align_length(y=y, Lx=y_len)
    return y


def lowpass(data: np.ndarray, highcut: float, fs: int, order: int = 5, family: str = "butter") -> np.ndarray:
    """``lowpass``: a 1-D float array through the chosen family (the reference's substring match on
    the family name, the order limited to 2 to 10, the cutoff truncated to an integer)."""
    if len(list(data.shape)) != 1:
        raise ValueError("Data should be a 1-D array")
    for name in ("butter", "cheby1", "ellip", "bessel"):
        if family in name:
            return lowpass_filter(x=data, highcut=int(highcut), fs=fs, order=_limit(order, high=10, low=2), ftype=name)
    raise ValueError("Unexpected filter type " + family)


def lowpass_waveform(waveform: torch.Tensor, cutoff_hz: float, family: str) -> torch.Tensor:
    """``lowpass_filtering_prepare_inference`` from a chosen cutoff and family: the [1, samples]
    waveform low passed, as float32 [1, samples] of the same length.

    The detector's "almost empty input" rule (a silent input, or one with nothing above 1 kHz) asks
    for a 24 kHz cutoff, the Nyquist frequency of 48 kHz, where no filter can be designed: scipy
    refuses it and the reference failed there. A low pass at the Nyquist frequency passes everything,
    so that input is kept as it is. Every cutoff below it is filtered as
    before."""
    if int(cutoff_hz) >= SAMPLE_RATE // 2:
        return torch.FloatTensor(np.array(waveform.numpy(), dtype=np.float32).reshape(1, -1)).clone()
    filtered = lowpass(waveform.numpy().squeeze(), highcut=cutoff_hz, fs=SAMPLE_RATE, order=LOWPASS_ORDER, family=family)
    filtered = torch.FloatTensor(filtered.copy()).unsqueeze(0)
    if waveform.size(-1) <= filtered.size(-1):
        filtered = filtered[..., : waveform.size(-1)]
    else:
        filtered = torch.nn.functional.pad(filtered, (0, waveform.size(-1) - filtered.size(-1)))
    return filtered


# ----------------------------------------------------------------------------------- the splices
def mel_replace(samples: torch.Tensor, lowpass_mel: torch.Tensor) -> torch.Tensor:
    """``mel_replace_ops``: for each item, the mel bins below the cutoff detected on the input's low
    passed mel (exponentiated) are the input's, in place."""
    for i in range(samples.size(0)):
        cutoff_melbin = locate_cutoff_bin(torch.exp(lowpass_mel[i]))
        samples[i][..., :cutoff_melbin] = lowpass_mel[i][..., :cutoff_melbin]
    return samples


def _find_cutoff_np(x: np.ndarray, threshold: float = 0.95) -> int:
    threshold = x[-1] * threshold
    for i in range(1, x.shape[0]):
        if x[-i] < threshold:
            return x.shape[0] - i
    return 0


def cutoff_index_np(x: np.ndarray) -> int:
    import librosa

    stft_x = np.abs(librosa.stft(x))
    energy = np.cumsum(np.sum(stft_x, axis=-1))
    return _find_cutoff_np(energy, CUTOFF_PERCENTILE)


def splice_low_band(out_batch: np.ndarray, x_batch: np.ndarray) -> np.ndarray:
    """``postprocessing``: the output's STFT bins below the cutoff detected on the low passed input
    are replaced by the input's, scaled by the (0.8 to 1.2 bounded) energy ratio at the cutoff
    bin, and inverted at the output's length. ``out_batch`` [items, 1, samples] numpy (modified in
    place), ``x_batch`` the low passed input of the same shape."""
    import librosa

    for i in range(out_batch.shape[0]):
        out = out_batch[i, 0]
        x = x_batch[i, 0]
        cutoffratio = cutoff_index_np(x)
        length = out.shape[0]
        stft_gt = librosa.stft(x)
        stft_out = librosa.stft(out)
        energy_ratio = np.mean(np.sum(np.abs(stft_gt[cutoffratio])) / np.sum(np.abs(stft_out[cutoffratio, ...])))
        energy_ratio = min(max(energy_ratio, 0.8), 1.2)
        stft_out[:cutoffratio, ...] = stft_gt[:cutoffratio, ...] / energy_ratio
        out_renewed = librosa.istft(stft_out, length=length)
        out_batch[i] = out_renewed
    return out_batch


def finish_waveform(waveform: np.ndarray) -> np.ndarray:
    """The reference's last two steps: a 0.5 peak per item, then zero mean."""
    max_amp = np.max(np.abs(waveform), axis=-1)
    waveform = 0.5 * waveform / max_amp[..., None]
    mean_amp = np.mean(waveform, axis=-1)[..., None]
    return waveform - mean_amp
