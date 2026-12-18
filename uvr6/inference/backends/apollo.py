"""Apollo restoration backend (UVR5 lib_v5/apollo_inference.py).

restore_audio is UVR5's restore_process with the model passed in instead
of loaded per call, so the job level ModelCache keeps one network loaded
across files. The chunking, padding, windowing and overlap add are kept
line for line, cancellation is checked before every chunk and progress
goes through the reporter with UVR5's progress_bar_ui arithmetic.
"""
from __future__ import annotations

import contextlib
import logging
import platform
import sys

import numpy as np
import torch

from uvr6.archs import apollo as apollo_archs
from uvr6.archs.apollo.apollo import set_inplace_activations
from uvr6.inference.checkpoint import load_checkpoint
from uvr6.inference import timing
from uvr6.inference.progress import CancelToken, ProgressReporter

log = logging.getLogger(__name__)


def load_apollo_model(ckpt_path: str, extracted_params: dict, device) -> torch.nn.Module:
    """BaseModel.from_pretrain: the checkpoint names the class and holds the state dict.

    Apollo checkpoints are pickled dicts (model_name, state_dict, model_args,
    infos), which the safe weights_only load cannot read (it fails after
    parsing the whole file). ``weights_only=False`` skips that attempt and nothing
    else: the restricted load of ``load_checkpoint`` reads the file (the name
    and the tensors are plain data), a full unpickle is never taken.

    The network runs its activations in place (set_inplace_activations): the
    same values, an activation sized allocation less per call.
    """
    conf = load_checkpoint(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(conf, dict) or not isinstance(conf.get("model_name"), str) or not isinstance(conf.get("state_dict"), dict):
        from uvr6.inference.checkpoint import UnsafeModelFile, last_left_out

        raise UnsafeModelFile(ckpt_path, last_left_out())
    model_class = apollo_archs.get(conf["model_name"])
    model = model_class(**extracted_params)
    model.load_state_dict(conf["state_dict"])
    model.eval()
    set_inplace_activations(model)
    return model.to(device)


def _getWindowingArray(window_size, fade_size):
    # IMPORTANT NOTE :
    # no fades here in the end, only removing the failed ending of the chunk
    fadein = torch.linspace(1, 1, fade_size)
    fadeout = torch.linspace(0, 0, fade_size)
    window = torch.ones(window_size)
    window[-fade_size:] *= fadeout
    window[:fade_size] *= fadein
    return window


def without_nnpack(device):
    """PyTorch's NNPACK switched off while this is open, for Apollo on the processor of an Apple Silicon Mac only.

    NNPACK takes the network's convolutions there and is about ten times slower at them than PyTorch's own code
    (12.1 seconds for a second of mono, 1.2 without it). The two round differently: the samples differ by
    0.00000008 at most. The switch is one for the whole process, so it goes back to what it was right after.
    Every other computer, and the Mac's own graphics, run as before."""
    if sys.platform != "darwin" or platform.machine().lower() != "arm64" or torch.device(device).type != "cpu":
        return contextlib.nullcontext()
    return torch.backends.nnpack.flags(False)


def restore_audio(audio: np.ndarray, model: torch.nn.Module, device, chunk_size_seconds: int, overlap: int,
                  reporter: ProgressReporter | None = None, cancel: CancelToken | None = None) -> np.ndarray:
    """UVR5 restore_process on an in memory (channels, samples) float32 array at 44.1 kHz.

    Returns (channels, samples) float32. A 1-D array (mono input) is treated
    as one channel and comes back as (1, samples), as in UVR5.
    """
    progress_value = 0
    samplerate = 44100
    chunk_size = int(chunk_size_seconds)
    overlap = int(overlap)

    def process_chunk(chunk):
        chunk = chunk.unsqueeze(0).to(device)
        with torch.no_grad(), without_nnpack(device), timing.stage(timing.INFERENCE):
            return model(chunk).squeeze(0).squeeze(0).cpu()

    def progress_bar_ui(length):
        nonlocal progress_value
        progress_value += 1

        # Avoid division by zero
        if length <= 0:
            length = 1

        iter_val = (0.90 / length * progress_value)
        iter_val = 0.99 if iter_val >= 1.0 else iter_val
        if reporter is not None:
            reporter.set_progress_bar(0.0, iter_val)

    audio_data = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))

    C = chunk_size * samplerate  # chunk_size seconds to samples
    N = overlap

    step = C // N if overlap else C
    step_ui = int(step)

    fade_sec = 3 if chunk_size >= 3 else chunk_size

    fade_size = fade_sec * 44100 # 3 seconds
    border = C - step

    # handle mono inputs correctly
    if len(audio_data.shape) == 1:
        audio_data = audio_data.unsqueeze(0)

    # Pad the input if necessary
    if audio_data.shape[1] > 2 * border and (border > 0):
        audio_data = torch.nn.functional.pad(audio_data, (border, border), mode='reflect')

    # Without an overlap no chunk covers the end of the one before it: the window that drops a chunk's end
    # (below) left up to 3 seconds of silence there, in UVR5 too. Every chunk is then kept whole.
    windowingArray = _getWindowingArray(C, fade_size) if step < C else torch.ones(C)

    result = torch.zeros((1,) + tuple(audio_data.shape), dtype=torch.float32)
    # The window is the same for every channel, so the counter needs one channel: the division
    # at the end broadcasts it and every channel gets the same quotient a full counter gives.
    counter = torch.zeros((1, 1, audio_data.shape[1]), dtype=torch.float32)

    i = 0

    batch_len = max(1, int(audio_data.shape[1] / step_ui))  # Ensure batch_len is at least 1

    while i < audio_data.shape[1]:
        if cancel is not None:
            cancel.check()
        part = audio_data[:, i:i + C]
        length = part.shape[-1]
        if length < C:
            if length > C // 2 + 1:
                part = torch.nn.functional.pad(input=part, pad=(0, C - length), mode='reflect')
            else:
                part = torch.nn.functional.pad(input=part, pad=(0, C - length, 0, 0), mode='constant', value=0)

        out = process_chunk(part)

        window = windowingArray
        if i == 0:  # First audio chunk, no fadein
            window[:fade_size] = 1
        elif i + C >= audio_data.shape[1]:  # Last audio chunk, no fadeout
            window[-fade_size:] = 1

        result[..., i:i+length] += out[..., :length] * window[..., :length]
        counter[..., i:i+length] += window[..., :length]

        i += step

        progress_bar_ui(batch_len)

    # in place: the same correctly rounded quotient per element, no second full track buffer
    final_output = result.div_(counter)
    final_output = final_output.squeeze(0).numpy()
    np.nan_to_num(final_output, copy=False, nan=0.0)

    # Remove padding if added earlier
    if audio_data.shape[1] > 2 * border and (border > 0):
        final_output = final_output[..., border:-border]

    return final_output
