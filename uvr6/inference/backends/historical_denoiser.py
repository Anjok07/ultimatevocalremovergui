"""The historical recording denoiser: the author's ``inference_pipeline.py`` steps around UVR's audio.

The reference (``eloimoliner/bwe_historical_recordings``) reads the file, averages the channels to
mono, resamples to the model's 22.05 kHz, cuts five second segments overlapping by 1024 samples,
runs each through a Hamming STFT (1024 / 256, no centering, a window of zeros appended), the
network and the inverse STFT, and crossfades the segments with the halves of a 2048 point Hann
window, accumulating in float64. UVR6 does the same here. Where the file's rate is not the
model's the reference uses an FFT resampler (``scipy.signal.resample``); UVR6 resamples with
librosa's ``soxr_hq`` as everywhere else, in and out. The denoised signal and the noise it removed (the input minus the denoised signal) come
back at the file's rate and the input's length.
"""
from __future__ import annotations

import librosa
import numpy as np
import torch

from uvr6.archs import historical_denoiser as hd
from uvr6.archs.device_ops import cpu_for
from uvr6.inference.checkpoint import load_checkpoint
from uvr6.inference.progress import CancelToken, ProgressReporter, file_progress

DENOISED_STEM = "Denoised"
NOISE_STEM = "Noise"
STEMS = (DENOISED_STEM, NOISE_STEM)
DEFAULT_SAMPLE_RATE = 22050      # the published PyTorch checkpoint
SEGMENT_SECONDS = 5              # the author's segment_size
OVERLAP = 1024                   # the author's overlapsize ("46 ms")


def load_denoiser_model(path: str, device) -> torch.nn.Module:
    """The network a checkpoint describes, weights loaded strictly, in eval mode on ``device``."""
    state = load_checkpoint(path, map_location="cpu")
    if not isinstance(state, dict):
        raise ValueError("the denoiser checkpoint is not a state dict")
    model = hd.build_from_state(state)
    model.eval()
    return model.to(device)


def to_mono(audio: np.ndarray) -> np.ndarray:
    """(channels, samples) to the mono mean the reference takes (``np.mean`` over float64 data)."""
    x = np.asarray(audio)
    if x.ndim == 2:
        x = np.mean(x.astype(np.float64), axis=0)
    return np.asarray(x, dtype=np.float32)


def denoise_segment(model: torch.nn.Module, segment: torch.Tensor, n_fft: int, hop: int) -> torch.Tensor:
    """The reference's ``apply_denoiser_model``: (1, samples) in, (1, samples') out, the second
    stage's spectrogram through the inverse STFT (the output is longer than the input by the
    appended window of zeros, the caller slices it)."""
    device = segment.device
    if cpu_for(device, "stft", "istft", "complex"):     # the Intel Mac app's torch has none of them on MPS
        outside = torch.device("cpu")
        segment = segment.to(outside)
    else:
        outside = device
    window = torch.hamming_window(window_length=n_fft).to(outside)
    x = torch.cat((segment, torch.zeros(segment.shape[0], n_fft, device=outside)), -1)
    spec = torch.stft(x, n_fft, hop_length=hop, window=window, center=False, return_complex=True, onesided=True)
    spec = torch.view_as_real(spec).to(device).permute(0, 3, 2, 1)           # (batch, real/imag, time, freq)
    with torch.no_grad():
        pred = model(spec)
    if isinstance(pred, (tuple, list)):
        pred = pred[0]
    pred = pred.permute(0, 3, 2, 1).contiguous().to(outside)
    pred = torch.view_as_complex(pred)
    return torch.istft(pred, n_fft, hop_length=hop, window=window, center=False, onesided=True, return_complex=False).to(device)


def denoise_at_model_rate(mono: np.ndarray, model: torch.nn.Module, device, sample_rate: int,
                          reporter: ProgressReporter | None = None, cancel: CancelToken | None = None) -> np.ndarray:
    """The reference's segment loop on a mono float32 signal at the model's rate: five second
    segments overlapping by 1024 samples, crossfaded with the halves of a 2048 point Hann window,
    accumulated in float64 as the reference does and returned as float32 of the input's length."""
    shape = model.shape
    n_fft, hop = shape.n_fft, shape.hop_length
    x = np.asarray(mono, dtype=np.float32)
    length = int(x.shape[-1])
    segment_size = int(sample_rate) * SEGMENT_SECONDS
    overlap = OVERLAP
    window = np.hanning(2 * overlap)
    window_right = window[overlap:]
    window_left = window[:overlap]
    out = np.zeros((length,), dtype=np.float64)
    total = max(1, int(np.ceil(length / segment_size)))
    pointer = 0
    done = 0
    finished = False
    while not finished:
        if cancel is not None:
            cancel.check()
        if pointer + segment_size < length:
            segment = x[pointer:pointer + segment_size]
            den = _run_segment(model, segment, device, n_fft, hop)
            if pointer == 0:
                den = np.concatenate((den[:segment_size - overlap], den[segment_size - overlap:segment_size] * window_right))
            else:
                den = np.concatenate((den[:overlap] * window_left, den[overlap:segment_size - overlap],
                                      den[segment_size - overlap:segment_size] * window_right))
            out[pointer:pointer + segment_size] += den
            pointer += segment_size - overlap
        else:
            segment = x[pointer:]
            tail = int(segment.shape[-1])
            segment = np.concatenate((segment, np.zeros((segment_size - tail,), dtype=np.float32)))
            finished = True
            den = _run_segment(model, segment, device, n_fft, hop)
            if pointer != 0:
                den = np.concatenate((den[:overlap] * window_left, den[overlap:segment_size]))
            out[pointer:] += den[:tail]
        done += 1
        if reporter is not None:
            file_progress(reporter, min(90, int(90 * done / total)))
    return out.astype(np.float32)


def _run_segment(model, segment: np.ndarray, device, n_fft: int, hop: int) -> np.ndarray:
    seg = torch.from_numpy(np.ascontiguousarray(segment)).to(torch.float32).to(device).unsqueeze(0)
    den = denoise_segment(model, seg, n_fft, hop)
    return den[0].detach().cpu().numpy()


def denoise(audio: np.ndarray, file_rate: int, model: torch.nn.Module, device, sample_rate: int,
            reporter: ProgressReporter | None = None, cancel: CancelToken | None = None) -> tuple:
    """(channels, samples) at the file's rate in, (denoised, noise) out, each (channels, samples)
    at the file's rate and the input's length: the mono result on every input channel, the noise
    as the input's mono mean minus the denoised signal."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    channels, length = x.shape
    mono = to_mono(x)
    work = mono
    if int(file_rate) != int(sample_rate):
        work = librosa.resample(mono, orig_sr=int(file_rate), target_sr=int(sample_rate), res_type="soxr_hq")
    den = denoise_at_model_rate(np.asarray(work, dtype=np.float32), model, device, int(sample_rate), reporter, cancel)
    if int(file_rate) != int(sample_rate):
        den = librosa.resample(den, orig_sr=int(sample_rate), target_sr=int(file_rate), res_type="soxr_hq")
    den = np.asarray(den, dtype=np.float32)
    if den.shape[-1] > length:
        den = den[:length]
    elif den.shape[-1] < length:
        den = np.pad(den, (0, length - den.shape[-1]))
    noise = (mono - den).astype(np.float32)
    return np.stack([den] * channels), np.stack([noise] * channels)
