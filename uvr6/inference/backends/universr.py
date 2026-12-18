"""UniverSR audio super resolution: the pipeline of the repository's ``UniverSR.enhance`` around
UVR's audio.

The reference loads a file at its own rate and averages the channels to mono. A 48 kHz file is
band limited the way the training data was (resampled down to the bandwidth rate and back up,
``torchaudio.functional.resample`` both ways), any other rate is resampled up to 48 kHz with the
same function (a 44.1 kHz UVR input takes this path). The signal is padded to at least 32768
samples, transformed (amplitude compressed complex STFT, Nyquist bin dropped), the low band bins
of the bandwidth are kept as the condition, standard normal noise shaped like the high band is
drawn from a generator seeded with the seed, the flow ODE is integrated over ``steps`` equal
steps from 0 to 1 with the chosen method (classifier free guidance when the scale is above zero),
the low band and the generated high band are joined, the Nyquist bin is restored, the inverse
transform runs without a length argument, and the result is cut to the 48 kHz length of the
input. That inverse gives a whole number of hops, so the reference's output can be up to one hop
(511 samples) shorter than the input: ``upscale_48k`` returns exactly what the reference returns,
and ``upscale`` pads that tail with silence so the file keeps the input's duration, as two equal
channels. Nothing here resamples the upscaled result: it is 48 kHz by construction.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from uvr6.archs import universr as U
from uvr6.inference.checkpoint import load_checkpoint
from uvr6.inference.progress import CancelToken, ProgressReporter, file_progress
from uvr6.translate import tr

TARGET_RATE = 48000
INPUT_RATES = (8000, 12000, 16000, 24000)
MIN_SAMPLES = 32768
UPSCALED_STEM = "Upscaled"
DEFAULT_METHOD = "midpoint"
DEFAULT_STEPS = 4
DEFAULT_GUIDANCE = 1.5
DEFAULT_SEED = 0


@dataclass
class UpscaleOptions:
    """The reference's ``enhance`` arguments. ``bandwidth`` None means the file's own rate, which must
    then be one of the supported input rates (the reference's rule for a file without input_sr)."""
    bandwidth: int | None = None
    method: str = DEFAULT_METHOD
    steps: int = DEFAULT_STEPS
    guidance: float | None = DEFAULT_GUIDANCE
    seed: int | None = DEFAULT_SEED


class UniverSRModel(nn.Module):
    """The network with its transform, as the reference's ``UniverSR`` wrapper holds them."""

    def __init__(self, net: U.ConvNeXtUNetCond, transform: U.AmplitudeCompressedComplexSTFT, config: dict):
        super().__init__()
        self.net = net
        self.transform = transform
        self.config = config

    @property
    def device(self) -> torch.device:
        return next(self.net.parameters()).device

    @property
    def input_rates(self) -> tuple:
        return tuple(sorted(int(k) * 1000 for k in self.net.sr_to_lr_bins))


def load_universr_model(path: str, config: dict, device) -> UniverSRModel:
    """Build the network from the yaml's model section, load the weights out of a training
    checkpoint (``model_state_dict``) or a clean state dict, build the transform, eval, to device."""
    net = U.build_network(config["model"])
    state = U.unwrap_state_dict(load_checkpoint(path, map_location="cpu"))
    net.load_state_dict(state, strict=True)
    net.eval()
    transform = U.build_transform(config["transform"])
    model = UniverSRModel(net, transform, config)
    model.eval()
    return model.to(device)


def resolve_bandwidth(bandwidth: int | None, file_rate: int, model: UniverSRModel | None = None) -> int:
    """The effective input rate in Hz: the setting, or the file's rate when it is a supported one."""
    rates = model.input_rates if model is not None else INPUT_RATES
    effective = int(bandwidth) if bandwidth else int(file_rate)
    if effective not in rates:
        supported = ", ".join(str(r) for r in rates)
        if bandwidth is None and effective not in rates:
            raise ValueError(f"The file is at {file_rate} Hz, which is not an input rate the model knows ({supported}). "
                             "Set the Input Bandwidth to the rate the content was recorded at.")
        raise ValueError(f"The input bandwidth {effective} Hz is not one the model knows ({supported}).")
    return effective


# Auto, for a file that is not saved at one of the model's input rates: where the long term spectrum
# falls this far under its loudest band, the content has ended (a resampler's stop band and a lossy
# codec's cut sit far lower, real treble sits higher).
CONTENT_FLOOR_DB = -75.0
DETECT_FFT = 4096
DETECT_FRAMES = 1500


def content_cutoff_hz(audio: np.ndarray, file_rate: int) -> float:
    """Where the file's content ends, in Hz: the highest frequency whose level in the long term
    spectrum is within ``CONTENT_FLOOR_DB`` of the loudest band. 0.0 for silence."""
    x = np.asarray(audio, dtype=np.float64)
    x = x.mean(axis=0) if x.ndim > 1 else x
    if x.size < DETECT_FFT:
        x = np.pad(x, (0, DETECT_FFT - x.size))
    starts = np.linspace(0, x.size - DETECT_FFT, num=min(DETECT_FRAMES, max(1, (x.size - DETECT_FFT) // (DETECT_FFT // 2) + 1)))
    window = np.hanning(DETECT_FFT)
    power = np.zeros(DETECT_FFT // 2 + 1)
    for start in starts.astype(np.int64):
        power += np.abs(np.fft.rfft(x[start:start + DETECT_FFT] * window)) ** 2
    if not np.isfinite(power).all() or power.max() <= 0.0:
        return 0.0
    # a band of 9 bins (about 100 Hz at 44.1 kHz): one stray bin is not content
    smooth = np.convolve(power, np.ones(9) / 9.0, mode="same")
    level = 10.0 * np.log10(np.maximum(smooth, 1e-300) / smooth.max())
    above = np.nonzero(level > CONTENT_FLOOR_DB)[0]
    if above.size == 0:
        return 0.0
    return float(above[-1]) * float(file_rate) / DETECT_FFT


def detect_bandwidth(audio: np.ndarray, file_rate: int, rates=INPUT_RATES) -> tuple:
    """(input rate, content cutoff in Hz) for Auto on a file at any sample rate: the smallest of the
    model's rates that still holds everything the file contains, the largest when the content goes
    beyond them all (then the model keeps what is under half that rate and rebuilds the rest)."""
    rates = tuple(sorted(int(r) for r in rates))
    cutoff = content_cutoff_hz(audio, int(file_rate))
    for rate in rates:
        if cutoff <= rate / 2.0 * 1.03:      # a filter's skirt just over the edge still counts as inside
            return rate, cutoff
    return rates[-1], cutoff


def describe_auto(rate: int, cutoff: float, file_rate: int) -> str:
    """The console's line about what Auto chose, and why."""
    half = rate / 2000.0
    if cutoff > rate / 2.0 * 1.03:
        return (f"Input Bandwidth (Auto): the file has sound up to about {cutoff / 1000.0:.1f} kHz. Everything under "
                f"{half:g} kHz is kept and everything above is rebuilt by the model.\n")
    return (f"Input Bandwidth (Auto): the file is saved at {file_rate} Hz, but its sound ends near "
            f"{cutoff / 1000.0:.1f} kHz.\n")


def auto_line(rate: int) -> str:
    """The console's one line about what Auto chose."""
    return tr("Input Bandwidth set to {khz} kHz (Auto).\n").format(khz=rate // 1000)


def to_mono(audio: np.ndarray) -> torch.Tensor:
    """(channels, samples) or (samples,) float32 to a [1, samples] float32 tensor: the channel mean
    in torch, as ``UniverSR._load_audio`` averages a stereo file."""
    wav = torch.as_tensor(np.ascontiguousarray(audio), dtype=torch.float32)
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    return wav


def resample(wav: torch.Tensor, orig: int, new: int) -> torch.Tensor:
    """``torchaudio.functional.resample`` with its defaults, the function the reference uses."""
    if orig == new:
        return wav
    from torchaudio.functional import resample as ta_resample

    return ta_resample(wav, orig_freq=int(orig), new_freq=int(new))


def bandwidth_limit(wav: torch.Tensor, effective_rate: int, target_rate: int = TARGET_RATE) -> torch.Tensor:
    """``UniverSR._apply_bandwidth_limit``: down and back up, cut to the input length."""
    original_len = wav.shape[-1]
    lr = resample(wav, target_rate, effective_rate)
    lr = resample(lr, effective_rate, target_rate)
    return lr[..., :original_len]


def spectral_device(device) -> torch.device:
    """Where the steps around the network run: the resampling, the STFT and its inverse. On ``device``, except on
    Apple's MPS, which stops at them (a resampled signal over 65,536 samples on macOS 14, the STFT with torch
    2.2.2, and macOS 12 and 13 have no complex numbers there). They are a small part of the work, so there they
    run on the CPU, the network stays on MPS and only real numbers go across."""
    device = torch.device(device)
    return torch.device("cpu") if device.type == "mps" else device


def prepare_48k(mono: torch.Tensor, file_rate: int, effective_rate: int, device) -> torch.Tensor:
    """The reference's path from the loaded mono signal to the 48 kHz model input [1, T]: a 48 kHz
    file is band limited, any other rate is resampled to 48 kHz (on the device, as the reference
    moves the signal there first)."""
    wav = mono.to(spectral_device(device))
    if int(file_rate) == TARGET_RATE:
        return bandwidth_limit(wav, effective_rate)
    return resample(wav, int(file_rate), TARGET_RATE)


def upscale_48k(model: UniverSRModel, wav48: torch.Tensor, effective_rate: int, method: str = DEFAULT_METHOD,
                steps: int = DEFAULT_STEPS, guidance: float | None = DEFAULT_GUIDANCE, seed: int | None = DEFAULT_SEED,
                reporter: ProgressReporter | None = None, cancel: CancelToken | None = None) -> torch.Tensor:
    """``UniverSR.enhance`` from the minimum length guard on: ``wav48`` is the 48 kHz model input
    ([1, T] or [T]) and the result is [1, L] with L the input length or a hop less (see the module
    note). Bit for bit the reference's arithmetic on the same device."""
    device = model.device
    outside = spectral_device(device)
    wav = wav48.to(outside)
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    original_len = wav.shape[-1]
    wav = torch.nn.functional.pad(wav, (0, max(0, MIN_SAMPLES - wav.shape[-1])))
    if wav.ndim == 2:
        wav = wav.unsqueeze(0)                                        # [1, 1, T]
    sr_khz = int(effective_rate) // 1000
    net, transform = model.net, model.transform
    lr_bin_count = net.sr_to_lr_bins[sr_khz]
    hf_start_bin = net.total_freq_bins - net.hr_freq_bins

    with torch.no_grad():
        spec = transform(wav)                                         # [1, 1, F, T] complex
        real = torch.view_as_real(spec.squeeze(1)).to(device).permute(0, 3, 1, 2)   # [1, 2, F, T]
        Y = real[:, :, :-1, :]                                        # drop the Nyquist bin
        Y_lr = Y[:, :, :lr_bin_count, :]
        Y_hr = Y[:, :, hf_start_bin:, :]
        generator = None
        if seed is not None:
            generator = torch.Generator(device=device).manual_seed(int(seed))
        x0 = U.sample_source(Y_hr, generator=generator)
        if cancel is not None:
            cancel.check()
        ode = U.make_ode(net, Y_lr, torch.tensor([sr_khz], device=device), guidance)
        ts = U.time_grid(int(steps), device=device)

        def on_step(i: int, n: int) -> None:
            if cancel is not None:
                cancel.check()
            if reporter is not None:
                file_progress(reporter, int(10 + 80 * i / n))

        x1 = U.integrate(ode.drift, x0, ts, method, on_step=on_step)
        slice_start = max(0, lr_bin_count - hf_start_bin)
        full = torch.cat([Y_lr, x1[:, :, slice_start:, :]], dim=2)
        full = torch.nn.functional.pad(full, [0, 0, 0, 1], value=0)   # the Nyquist bin back
        full = torch.view_as_complex(full.permute(0, 2, 3, 1).contiguous().to(outside))
        out = transform.invert(full)                                  # [1, L]
    return out[..., :original_len]


def upscale(audio: np.ndarray, file_rate: int, model: UniverSRModel, options: UpscaleOptions,
            reporter: ProgressReporter | None = None, cancel: CancelToken | None = None) -> tuple:
    """(channels, samples) at the file's rate in, ((2, N48) float32 at 48 kHz, padded samples) out:
    the upscaled mono as two equal channels at the input's 48 kHz length, the reference's shorter
    tail (if any) filled with silence and counted."""
    if not options.bandwidth and int(file_rate) not in model.input_rates:
        # Auto on a file that is not saved at one of the model's rates (a 44.1 kHz file): the
        # content says which one, and the console says what was chosen
        effective, cutoff = detect_bandwidth(audio, int(file_rate), model.input_rates)
        if reporter is not None:
            reporter.write_to_console(auto_line(effective), "")
            from uvr6.inference import progress as progress_mod

            progress_mod.detail(reporter, describe_auto(effective, cutoff, int(file_rate)))
    else:
        effective = resolve_bandwidth(options.bandwidth, int(file_rate), model)
    mono = to_mono(audio)
    if cancel is not None:
        cancel.check()
    with torch.no_grad():
        wav48 = prepare_48k(mono, int(file_rate), effective, model.device)
    length = int(wav48.shape[-1])
    if reporter is not None:
        file_progress(reporter, 10)
    out = upscale_48k(model, wav48, effective, options.method, int(options.steps), options.guidance, options.seed,
                      reporter=reporter, cancel=cancel)
    out = out.detach().cpu().float().reshape(-1).numpy()
    padded = max(0, length - out.shape[0])
    if padded:
        out = np.pad(out, (0, padded))
    elif out.shape[0] > length:
        out = out[:length]
    if reporter is not None:
        file_progress(reporter, 92)
    return np.stack([out, out]).astype(np.float32, copy=False), padded
