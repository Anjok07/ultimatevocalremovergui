"""Upscale Audio (AudioSR): a band limited recording to 48 kHz by latent diffusion, as an Audio Tool.

The file is loaded at its own sample rate and channels, each channel (or the mid and the side)
goes through the AudioSR backend (the reference's own resampling, normalisation, cutoff
detection, low pass, diffusion sampling, decoding and low band splice, whole or in the entry
point's 15 s chunks) and the result is written as ``{base}_(Upscaled).wav`` at 48 kHz through the
run's finisher (the output levels, the output format, the conflict policy). The output rate is
the model's, never the input's. The loaded network lives in the job's ModelCache under
("audiosr", path, device) so a batch of files loads the checkpoint once. The device logic is
Apollo's: DirectML cannot run it, so it falls back to CPU.
"""
from __future__ import annotations

from uvr6.inference import progress as progress_mod

import os

from uvr6.audio.io import load_audio
from uvr6.inference import device as devices
from uvr6.inference.audiosr_model_data import AudioSRModelData
from uvr6.inference.backends.audiosr import TARGET_RATE, UPSCALED_STEM, load_audiosr_model, upscale
from uvr6.inference.model_cache import ModelCache
from uvr6.inference.outputs import StemOutput
from uvr6.inference.progress import CancelToken, ProgressReporter
from uvr6.settings import Settings
from uvr6.tools import ToolOptions


def audiosr_device(settings: Settings) -> tuple:
    """(device choice, is_compatible_gpu): DirectML falls back to the CPU, as for Apollo."""
    choice = devices.select_device(settings.is_gpu_conversion, settings.device_set, settings.is_use_directml)
    if choice.is_using_directml:
        return devices.select_device(False), False
    return choice, True


def cache_key(model_data: AudioSRModelData, device) -> tuple:
    return ("audiosr", str(model_data.model_path), str(device))


def audiosr_process(settings: Settings, audio_file: str, export_dir: str, reporter: ProgressReporter,
                    cancel: CancelToken, model_data: AudioSRModelData, audio_file_base: str,
                    options: ToolOptions | None = None, model_cache: ModelCache | None = None,
                    device=None) -> list:
    options = options or ToolOptions.from_settings(settings)
    cancel.check()
    if not model_data.model_status:
        raise RuntimeError(f"{model_data.audiosr_model_name} is not a valid AudioSR model.")
    if device is None:
        device = audiosr_device(settings)[0].device
    model_cache = model_cache if model_cache is not None else ModelCache()
    model = model_cache.get_or_load(cache_key(model_data, device), lambda: load_audiosr_model(model_data.model_path, device))
    cancel.check()
    audio_data, file_rate = load_audio(audio_file, sr=None, mono=False)
    upscaled, facts = upscale(audio_data, int(file_rate), model, model_data.options, reporter=reporter, cancel=cancel)
    if facts.get("cutoff_hz") is not None:
        progress_mod.detail(reporter, f"Cutoff {facts['cutoff_hz'] / 1000:.1f} kHz, {facts.get('filter_family', '')} low pass, "
                        f"{model_data.options.steps} DDIM steps, seed {model_data.options.seed}.")
    save_path = os.path.join(export_dir, f"{options.is_testing_audio}{audio_file_base}_({UPSCALED_STEM}).wav")
    final_path = options.write(save_path, upscaled.T, TARGET_RATE, label=UPSCALED_STEM, source_path=audio_file)
    outputs = []
    if final_path:
        outputs.append(StemOutput(source_path=audio_file, stem=UPSCALED_STEM, path=final_path, model_name=model_data.model_basename))
    return outputs
