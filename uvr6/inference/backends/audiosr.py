"""AudioSR audio super resolution: the pipeline of the repository's ``audiosr/pipeline.py`` around UVR's audio.

The reference's ``super_resolution`` on a file: seed everything, resample the first channel to
48 kHz with ``torchaudio.functional.resample``, normalise it to zero mean and a 0.5 peak, pad it to
a multiple of 5.12 s, take its log mel and magnitude STFT, detect the cutoff on the STFT, low pass
the waveform with a filter family drawn from numpy's seeded generator, take the low passed log
mel, draw the two VAE posteriors (the first stage's, used for its shape only, then the
conditioning VAE's on the low passed mel), sample the latent with DDIM (eta 1, classifier free
guidance against the constant empty condition), decode it to a mel, put the input's low mel bins
back, run the vocoder, put the input's low STFT bins back with a bounded energy ratio, and leave
a 0.5 peak zero mean 48 kHz signal. ``super_resolve_mono`` is that, draw for draw, and returns the
reference's output cut to the input's duration. ``super_resolve_chunked`` is the entry point's
``--chunking`` path (15 s chunks, 2 s overlap, a Hann crossfade, each chunk back at its own
peak, a clamp). The tool decides what a stereo file's channels are (each on its own, or mid and
side) and calls these per signal. Nothing here resamples the result: it is 48 kHz by
construction.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from uvr6.archs import audiosr as A
from uvr6.archs.audiosr import features as feat
from uvr6.archs.device_ops import long_convolution
from uvr6.inference.progress import CancelToken, ProgressReporter, file_progress

TARGET_RATE = A.SAMPLING_RATE
UPSCALED_STEM = "Upscaled"
DEFAULT_STEPS = 50
DEFAULT_GUIDANCE = 3.5
DEFAULT_SEED = 42
CHUNK_SECONDS = 15
OVERLAP_SECONDS = 2
MODE_WHOLE = "Whole file"
MODE_CHUNKED = "Chunked"
CHANNELS_EACH = "Each channel"
CHANNELS_MID_SIDE = "Mid and side"


@dataclass
class UpscaleOptions:
    """The reference's arguments and the tool's choices. ``cutoff_hz`` None means the reference's
    detector decides where the input's content ends."""
    steps: int = DEFAULT_STEPS
    guidance: float = DEFAULT_GUIDANCE
    seed: int = DEFAULT_SEED
    cutoff_hz: float | None = None
    mode: str = MODE_CHUNKED
    channels: str = CHANNELS_EACH


class AudioSRModel(nn.Module):
    """The inference modules of one checkpoint: the UNet, the first stage decoder and vocoder, the
    conditioning encoder, the latent scale factor and the diffusion schedule."""

    def __init__(self, unet: A.UNetModel, decoder: A.VAEDecoder, vocoder: A.Generator, cond_encoder: A.VAEEncoder,
                 scale_factor: float, configs: dict | None = None):
        super().__init__()
        self.unet = unet
        self.decoder = decoder
        self.vocoder = vocoder
        self.cond_encoder = cond_encoder
        self.configs = configs or {"unet": A.UNET_CONFIG, "vae": A.VAE_CONFIG, "vocoder": A.VOCODER_CONFIG}
        self.register_buffer("scale_factor", torch.tensor(float(scale_factor), dtype=torch.float32))
        self.schedule = A.Schedule.cosine(A.DIFFUSION_TIMESTEPS)

    @property
    def latent_channels(self) -> int:
        return int(self.configs["unet"]["out_channels"])

    @property
    def mel_bins(self) -> int:
        return int(self.configs["vocoder"]["num_mels"])

    @property
    def device(self) -> torch.device:
        return next(self.unet.parameters()).device

    def _apply(self, fn, *args, **kwargs):
        out = super()._apply(fn, *args, **kwargs)
        self.schedule = self.schedule.to(self.scale_factor.device)
        return out

    def apply_model(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """``DiffusionWrapper.forward`` for the one concat condition: the scaled condition joined to
        the latent along the channels, through the UNet."""
        xc = torch.cat([x, cond * self.scale_factor], dim=1)
        return self.unet(xc.contiguous(), t.contiguous())


def load_audiosr_state(path: str) -> dict:
    """The checkpoint's state dict, memory mapped when the file is a torch zip (the published
    files are), so a 6 GB file costs what the inference tensors weigh."""
    import zipfile

    from uvr6.inference.checkpoint import load_checkpoint

    if zipfile.is_zipfile(path):
        try:
            # mapped, through the restricted loader (torch's own weights_only mode calls the
            # names it allows with any arguments)
            from uvr6.inference.checkpoint import load_plain_data

            obj = load_plain_data(path, map_location="cpu", mmap=True)
        except Exception:  # noqa: BLE001 (an unusual file: the ordinary loader decides)
            obj = load_checkpoint(path, map_location="cpu")
    else:
        obj = load_checkpoint(path, map_location="cpu")
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        return obj["state_dict"]
    if isinstance(obj, dict):
        return obj
    raise ValueError("The file is not an AudioSR checkpoint (no state dict).")


def load_audiosr_model(path: str, device) -> AudioSRModel:
    """Build the inference modules and load their tensors strictly out of the published checkpoint."""
    state = load_audiosr_state(path)
    if not A.is_audiosr_state_dict(state.keys()):
        raise ValueError("The file is not an AudioSR checkpoint: the UNet, vocoder and VAE tensors are not there.")
    parts = A.inference_state_dicts(state)
    configs = A.configs_from_state(state)
    unet, decoder = A.build_unet(configs["unet"]), A.build_decoder(configs["vae"])
    vocoder, cond = A.build_vocoder(configs["vocoder"]), A.build_cond_encoder(configs["vae"])
    unet.load_state_dict(parts["unet"], strict=True)
    decoder.load_state_dict(parts["decoder"], strict=True)
    vocoder.load_state_dict(parts["vocoder"], strict=True)
    cond.load_state_dict(parts["cond_encoder"], strict=True)
    model = AudioSRModel(unet, decoder, vocoder, cond, parts["scale_factor"], configs)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device)


# ----------------------------------------------------------------------------------- the reference's steps
def seed_everything(seed: int) -> None:
    """``seed_everything`` without the process wide cudnn flags: Python's, numpy's and torch's
    generators (torch.manual_seed seeds every CUDA device as well)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def resample(wav: torch.Tensor, orig: int, new: int) -> torch.Tensor:
    """``torchaudio.functional.resample`` with its defaults, the function the reference uses."""
    if int(orig) == int(new):
        return wav
    from torchaudio.functional import resample as ta_resample

    return ta_resample(wav, orig_freq=int(orig), new_freq=int(new))


def prepare_waveform(mono: np.ndarray, file_rate: int) -> tuple:
    """``read_wav_file`` for a signal already in memory: (the normalised padded [1, samples] float32
    at 48 kHz, the frame count, the padded duration), the duration taken at the file's rate."""
    waveform = torch.as_tensor(np.ascontiguousarray(mono, dtype=np.float32)).reshape(1, -1)
    duration = waveform.size(-1) / int(file_rate)
    pad_duration = feat.padded_duration(duration)
    target_frame = feat.target_frames(pad_duration)
    waveform = resample(waveform, int(file_rate), TARGET_RATE)
    waveform = waveform.numpy()[0, ...]
    waveform = feat.normalize_wav(waveform)
    waveform = waveform[None, ...]
    waveform = feat.pad_wav(waveform, target_length=int(TARGET_RATE * pad_duration))
    return waveform, target_frame, pad_duration


def prepare_chunk(waveform: np.ndarray) -> tuple:
    """``make_batch_for_super_resolution`` with a 48 kHz chunk: the same normalisation and padding
    from a duration at 48 kHz."""
    duration = waveform.shape[-1] / TARGET_RATE
    pad_duration = feat.padded_duration(duration)
    target_frame = feat.target_frames(pad_duration)
    waveform = feat.normalize_wav(waveform)
    waveform = feat.pad_wav(waveform, target_length=int(TARGET_RATE * pad_duration))
    return waveform, target_frame, duration


def make_batch(waveform: np.ndarray, target_frame: int, cutoff_hz: float | None) -> dict:
    """The features the reference puts in its batch: the waveform, its magnitude STFT and log mel,
    the low passed waveform (the detected or the given cutoff, the seeded random filter family)
    and its log mel, each with a batch axis."""
    log_mel_spec, stft = feat.wav_features(torch.from_numpy(waveform), target_frame)
    wave = torch.FloatTensor(waveform)
    cutoff = feat.detect_cutoff_hz(stft) if cutoff_hz is None else float(cutoff_hz)
    family = feat.choose_filter_family()
    waveform_lowpass = feat.lowpass_waveform(wave, cutoff, family)
    lowpass_mel, _ = feat.wav_features(waveform_lowpass, target_frame)
    batch = {"waveform": wave, "log_mel_spec": torch.FloatTensor(log_mel_spec), "waveform_lowpass": waveform_lowpass,
             "lowpass_mel": lowpass_mel, "cutoff_hz": cutoff, "filter_family": family}
    for k in ("waveform", "log_mel_spec", "waveform_lowpass", "lowpass_mel"):
        batch[k] = torch.FloatTensor(batch[k]).unsqueeze(0)
    return batch


def generate(model: AudioSRModel, batch: dict, steps: int, guidance: float, reporter: ProgressReporter | None = None,
             cancel: CancelToken | None = None, progress=None, later_chunk: bool = False) -> np.ndarray:
    """``LatentDiffusion.generate_batch``: the output waveform [1, 1, samples] (numpy float32, a 0.5
    peak, zero mean) for a prepared batch, draw for draw with the reference. ``later_chunk`` is
    every call after a file's first (the chunked mode's second chunk on)."""
    device = model.device
    frames = batch["log_mel_spec"].shape[1]
    shape = A.latent_shape(frames, model.mel_bins, model.latent_channels, model.configs["vae"])
    # the first stage posterior: the reference samples the input mel's latent only to read its time
    # size, so the encoder is not run, but its standard normal draw is taken (CPU generator)
    torch.randn(shape)
    if later_chunk:
        # the reference's ``get_input`` then consults ``make_decision``, a ``torch.rand(1)`` draw, on
        # every ``generate_batch`` after a run's first (its dry run flag is set by then): without the
        # draw, every draw after it differs from the reference's for the later chunks
        torch.rand(1)
    # the condition: the low passed mel through the conditioning VAE, sampled with a CPU draw
    lowpass_mel = batch["lowpass_mel"].to(device)
    with torch.no_grad():
        moments = model.cond_encoder.encode_moments(lowpass_mel.unsqueeze(1))
    mean_shape = (moments.shape[0], moments.shape[1] // 2) + tuple(moments.shape[2:])
    cond = A.posterior_sample(moments, torch.randn(mean_shape).to(device)).detach()
    uncond = (A.UNCONDITIONAL_VALUE + cond[0].clone() * 0.0).unsqueeze(0).expand(cond.shape[0], -1, -1, -1)
    # DDIM from standard normal noise on the device
    x = torch.randn(shape, device=device)
    params = A.DDIMParameters.make(model.schedule, steps, eta=1.0)
    time_range = np.flip(params.timesteps)
    total = params.timesteps.shape[0]
    with torch.no_grad():
        for i, step in enumerate(time_range):
            if cancel is not None:
                cancel.check()
            index = total - i - 1
            noise = torch.randn(x.shape, device=device)
            x = A.ddim_step(model.apply_model, model.schedule, params, x, cond, uncond, int(step), index, float(guidance), noise)
            if progress is not None:
                progress(i + 1, total)
        mel = model.decoder.decode(1.0 / model.scale_factor * x)
        mel = feat.mel_replace(mel, lowpass_mel)
        # the vocoder's result is some 490,000 samples long: where the graphics refuse that, it alone runs on the CPU
        where = device if long_convolution(device) else torch.device("cpu")
        waveform = model.vocoder.to(where)(mel.squeeze(1).permute(0, 2, 1).to(where))
    waveform = waveform.cpu().detach().numpy()
    waveform = feat.splice_low_band(waveform, batch["waveform_lowpass"].cpu().numpy())
    return feat.finish_waveform(waveform)


def super_resolve_mono(mono: np.ndarray, file_rate: int, model: AudioSRModel, options: UpscaleOptions,
                       reporter: ProgressReporter | None = None, cancel: CancelToken | None = None, progress=None) -> tuple:
    """``super_resolution`` on one signal: the 48 kHz output [samples] cut to the input's duration,
    and the batch facts (the cutoff and the filter family) for the console. A silent signal stays
    silent: the model would otherwise write faint generated sound into it."""
    length = int(round(len(mono) / int(file_rate) * TARGET_RATE))
    if not np.any(np.asarray(mono)):
        return np.zeros(length, dtype=np.float32), {"cutoff_hz": None, "filter_family": ""}
    seed_everything(int(options.seed))
    waveform, target_frame, _ = prepare_waveform(mono, file_rate)
    batch = make_batch(waveform, target_frame, options.cutoff_hz)
    out = generate(model, batch, int(options.steps), float(options.guidance), reporter, cancel, progress)
    return out[0, 0, :length], {"cutoff_hz": batch["cutoff_hz"], "filter_family": batch["filter_family"]}


def super_resolve_chunked(mono: np.ndarray, file_rate: int, model: AudioSRModel, options: UpscaleOptions,
                          reporter: ProgressReporter | None = None, cancel: CancelToken | None = None, progress=None,
                          chunk_seconds: int = CHUNK_SECONDS, overlap_seconds: int = OVERLAP_SECONDS) -> tuple:
    """``super_resolution_long_audio``: the signal resampled to 48 kHz, cut into ``chunk_seconds``
    chunks every ``chunk_seconds - overlap_seconds``, each run as the reference runs a batch, cut
    back to its length, scaled to its input peak, Hann crossfaded and overlap added, the sum
    divided by the window sum and clamped to [-1, 1]. One seed for the whole file."""
    seed_everything(int(options.seed))
    sr = int(file_rate)
    waveform = torch.as_tensor(np.ascontiguousarray(mono, dtype=np.float32)).reshape(1, -1)
    if sr != TARGET_RATE:
        # the reference's chunked path resamples with the ``torchaudio.transforms.Resample`` module, not
        # the functional of its whole file path: the module computes its sinc kernel in float64 and
        # rounds it to float32, the functional computes it in float32, and the two kernels differ by an ulp
        from torchaudio.transforms import Resample

        waveform = Resample(sr, TARGET_RATE)(waveform)
        sr = TARGET_RATE
    waveform = waveform.unsqueeze(0)
    chunk_samples = int(chunk_seconds * sr)
    overlap_samples = int(overlap_seconds * sr)
    step_samples = chunk_samples - overlap_samples
    total_samples = waveform.shape[2]
    final_waveform = torch.zeros_like(waveform)
    overlap_contribution_map = torch.zeros_like(waveform)
    fade_window = torch.hann_window(2 * overlap_samples, periodic=False)
    fade_in = fade_window[:overlap_samples]
    fade_out = fade_window[overlap_samples:]
    starts = list(range(0, total_samples, step_samples))
    facts = []
    for n, start_sample in enumerate(starts):
        if cancel is not None:
            cancel.check()
        end_sample = start_sample + chunk_samples
        chunk_waveform = waveform[:, :, start_sample:end_sample]
        original_peak = torch.max(torch.abs(chunk_waveform)) + 1e-8
        current_chunk_len = chunk_waveform.shape[2]
        if current_chunk_len < chunk_samples:
            chunk_waveform = torch.nn.functional.pad(chunk_waveform, (0, chunk_samples - current_chunk_len))
        prepared, target_frame, _ = prepare_chunk(chunk_waveform.squeeze(0).numpy())
        batch = make_batch(prepared, target_frame, options.cutoff_hz)
        facts.append({"cutoff_hz": batch["cutoff_hz"], "filter_family": batch["filter_family"]})

        def chunk_progress(done, total, _n=n):
            if progress is not None:
                progress(_n * total + done, len(starts) * total)

        processed = generate(model, batch, int(options.steps), float(options.guidance), reporter, cancel, chunk_progress,
                             later_chunk=n > 0)
        processed_chunk = torch.from_numpy(processed)[:, :, :current_chunk_len]
        processed_peak = torch.max(torch.abs(processed_chunk)) + 1e-8
        processed_chunk = (processed_chunk / processed_peak) * original_peak
        if start_sample > 0:
            processed_chunk[:, :, :overlap_samples] *= fade_in
        if end_sample < total_samples:
            processed_chunk[:, :, -overlap_samples:] *= fade_out
        final_waveform[:, :, start_sample:end_sample] += processed_chunk.to(final_waveform.device)
        window_contribution = torch.ones(current_chunk_len)
        if start_sample > 0:
            window_contribution[:overlap_samples] = fade_in
        if end_sample < total_samples:
            window_contribution[-overlap_samples:] = fade_out
        overlap_contribution_map[:, :, start_sample:end_sample] += window_contribution.to(overlap_contribution_map.device)
    overlap_contribution_map[overlap_contribution_map == 0] = 1.0
    final_waveform /= overlap_contribution_map
    final_waveform = torch.clamp(final_waveform, -1.0, 1.0)
    return final_waveform.squeeze(0)[0].numpy(), facts[0] if facts else {}


def split_channels(audio: np.ndarray, how: str) -> tuple:
    """(signals to process, how to put them back): a mono file is one signal, a stereo file its
    two channels or its mid and side."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        audio = audio[None, :]
    if audio.shape[0] == 1:
        return [audio[0]], "mono"
    if how == CHANNELS_MID_SIDE:
        mid = (audio[0] + audio[1]) * 0.5
        side = (audio[0] - audio[1]) * 0.5
        return [mid, side], "mid_side"
    return [audio[i] for i in range(audio.shape[0])], "each"


def join_channels(outputs: list, how: str, input_signals: list, restore: bool = True) -> np.ndarray:
    """The processed signals back to (channels, samples). Each channel and a mono file are the
    reference's own output level (a 0.5 peak). Mid and side are first brought back to their
    input's level (the reference's 0.5 peak normalisation undone with the signal's own peak), so
    the recording keeps its balance and width, then summed to left and right.

    ``restore`` is False when the outputs are already at their input's level. That is the chunked
    mode, which puts every chunk back at its input peak itself: restoring a second time would scale mid
    and side by twice their own peaks, lowering the level and narrowing the stereo image."""
    if how == "mid_side":
        if restore:
            restored = []
            for out, signal in zip(outputs, input_signals):
                peak = float(np.max(np.abs(signal - np.mean(signal)))) if signal.size else 0.0
                restored.append(out * (peak / 0.5) if peak > 0 else out * 0.0)
            mid, side = restored
        else:
            mid, side = outputs
        return np.stack([mid + side, mid - side], axis=0)
    return np.stack(outputs, axis=0)


def upscale(audio: np.ndarray, file_rate: int, model: AudioSRModel, options: UpscaleOptions,
            reporter: ProgressReporter | None = None, cancel: CancelToken | None = None) -> tuple:
    """A file's (channels, samples) at its rate to (channels, samples) at 48 kHz, each signal through
    the chosen mode. Returns the audio and the first signal's cutoff facts."""
    signals, how = split_channels(audio, options.channels)
    run = super_resolve_chunked if options.mode == MODE_CHUNKED else super_resolve_mono
    outputs, facts = [], {}
    for idx, signal in enumerate(signals):
        def progress(done, total, _idx=idx):
            if reporter is not None:
                file_progress(reporter, int(100 * ((_idx * total) + done) / (len(signals) * total)))

        out, fact = run(signal, file_rate, model, options, reporter, cancel, progress)
        outputs.append(np.asarray(out, dtype=np.float32))
        if not facts:
            facts = fact
    return join_channels(outputs, how, signals, restore=options.mode != MODE_CHUNKED), facts
