"""MedleyVox voice separation: the pipeline of the repository's ``svs/inference.py`` around UVR's audio.

The reference loads the file at 24 kHz mono (librosa), normalises it to -24 LUFS (pyloudnorm),
runs the network on the whole file (``model.separate``, which rescales the outputs to the input's
absolute sum, asteroid's ``torch_separate``) or in overlapping 3 second chunks with source
reordering (``--use_overlapadd ola``), undoes the gain and writes the two voices at 24 kHz. UVR
hands this backend 44.1 kHz stereo: the channels are averaged (librosa's ``to_mono``), the mix is
resampled with librosa's ``soxr_hq`` (what ``librosa.load(sr=24000)`` does), the same steps run,
and the voices come back to 44.1 kHz at the input's length. ``separate_voices_24k`` returns the
24 kHz voices before that last step, for the parity harness.
"""
from __future__ import annotations

import librosa
import numpy as np
import torch

from uvr6.archs import medleyvox as mv
from uvr6.inference.checkpoint import load_checkpoint
from uvr6.inference.progress import CancelToken, ProgressReporter, file_progress
from uvr6.translate import tr, tr_noop

UVR_RATE = 44100
VOICE_STEMS = ("Voice 1", "Voice 2")
LOUDNESS_BLOCK_SECONDS = 0.4      # the loudness meter's block (pyloudnorm's integrated_loudness)
SILENT_TEXT = tr_noop("This file is silent, so both voices are written as silence.")
TOO_SHORT_TEXT = tr_noop("This file is shorter than 0.4 seconds, too short to measure its loudness, "
                         "so it is separated at its own level.")


def load_medleyvox_model(path: str, args: dict, device) -> torch.nn.Module:
    """Build the network from the json's args and load the EMA weights (the ones the reference
    inference uses) out of the ema_pytorch wrapper, or a bare state dict."""
    model = mv.build_from_args(args)
    state = load_checkpoint(path, map_location="cpu")
    if not isinstance(state, dict):
        raise ValueError("the MedleyVox checkpoint is not a state dict")
    state = mv.ema_state_dict(state, use_ema=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model.to(device)


def to_model_rate(audio: np.ndarray, model_rate: int) -> np.ndarray:
    """(channels, samples) at 44.1 kHz to the mono 24 kHz mix the reference feeds the network."""
    mix = np.asarray(audio, dtype=np.float32)
    if mix.ndim == 2:
        mix = librosa.to_mono(mix)
    if model_rate != UVR_RATE:
        mix = librosa.resample(mix, orig_sr=UVR_RATE, target_sr=model_rate, res_type="soxr_hq")
    return np.asarray(mix, dtype=np.float32)


def separate_voices_24k(mix: np.ndarray, model: torch.nn.Module, device, args: dict, chunked: bool,
                        reporter: ProgressReporter | None = None, cancel: CancelToken | None = None) -> np.ndarray:
    """The reference's separation of a mono signal at the model's rate: (n_src, samples)."""
    rate = int(args.get("sample_rate", 24000))
    mix = np.asarray(mix, dtype=np.float32)
    if not np.any(mix):
        # silence in, silence out: the network's rescale to the input's level
        # would divide zero by zero
        if reporter is not None:
            reporter.write_to_console(tr(SILENT_TEXT) + "\n", "")
        return np.zeros((int(args.get("n_src", 2)), mix.shape[-1]), dtype=np.float32)
    if mix.shape[-1] < LOUDNESS_BLOCK_SECONDS * rate:
        # the loudness meter needs one 0.4 second block. A shorter file is separated
        # at its own level, the gain the reference itself uses for a loudness it cannot
        # measure (silence, -inf LUFS)
        if reporter is not None:
            reporter.write_to_console(tr(TOO_SHORT_TEXT) + "\n", "")
        normalised, gain = mix, 0.0
    else:
        normalised, gain = mv.loudnorm(mix, mv.TARGET_LUFS, rate)
    x = torch.as_tensor(np.ascontiguousarray(normalised), dtype=torch.float32).reshape(1, 1, -1).to(device)
    if cancel is not None:
        cancel.check()
    with torch.no_grad():
        if chunked:
            window = int(float(args.get("seq_dur", 3.0)) * rate)
            out = mv.overlap_add_separate(model, x, int(args.get("n_src", 2)), window, window // 4, reorder_chunks=True)
        else:
            out = model(x)
            # asteroid.separate.torch_separate: the outputs scaled to the input's absolute sum
            out *= x.abs().sum() / (out.abs().sum())
    # the reference undoes the gain as float32 output times a float64 factor (a float64 product)
    # and writes the result to a 32 bit float file: round once to float32 the way that write does
    voices = out[0].cpu().numpy().astype(np.float64) * mv.db2linear(-gain)
    voices = voices.astype(np.float32)
    if reporter is not None:
        file_progress(reporter, 90)
    return voices


def separate_voices(audio: np.ndarray, model: torch.nn.Module, device, args: dict, chunked: bool,
                    reporter: ProgressReporter | None = None, cancel: CancelToken | None = None) -> np.ndarray:
    """(channels, samples) at 44.1 kHz in, (n_src, 2, samples) at 44.1 kHz out: each voice as two
    equal channels, the input's length exactly."""
    rate = int(args.get("sample_rate", 24000))
    length = int(np.asarray(audio).shape[-1])
    mix = to_model_rate(audio, rate)
    voices = separate_voices_24k(mix, model, device, args, chunked, reporter, cancel)
    if rate != UVR_RATE:
        voices = librosa.resample(voices, orig_sr=rate, target_sr=UVR_RATE, res_type="soxr_hq")
    voices = np.asarray(voices, dtype=np.float32)
    if voices.shape[-1] > length:
        voices = voices[..., :length]
    elif voices.shape[-1] < length:
        voices = np.pad(voices, ((0, 0), (0, length - voices.shape[-1])))
    return np.stack([np.stack([v, v]) for v in voices])
