"""Denoise Recording (Historical): the two stage U-Net denoiser for old recordings as an Audio Tool.

The file is loaded at its own rate, run through the historical denoiser backend (the author's
mono, 22.05 kHz, five second segment pipeline) and written as ``{base}_(Denoised).wav`` and
``{base}_(Noise).wav`` through the run's finisher (the output levels, the output format, the
conflict policy). The loaded network lives in the job's ModelCache under ("historical_denoiser",
path, device) so a batch of files loads the checkpoint once. The device logic is Apollo's:
DirectML cannot run it, so it falls back to CPU.
"""
from __future__ import annotations

import os

from uvr6.audio.io import load_audio
from uvr6.inference import device as devices
from uvr6.inference.backends.historical_denoiser import STEMS, denoise, load_denoiser_model
from uvr6.inference.historical_denoiser_model_data import HistoricalDenoiserModelData
from uvr6.inference.model_cache import ModelCache
from uvr6.inference.outputs import StemOutput
from uvr6.inference.progress import CancelToken, ProgressReporter
from uvr6.settings import Settings
from uvr6.tools import ToolOptions


def denoiser_device(settings: Settings) -> tuple:
    """(device choice, is_compatible_gpu): DirectML falls back to the CPU, as for Apollo."""
    choice = devices.select_device(settings.is_gpu_conversion, settings.device_set, settings.is_use_directml)
    if choice.is_using_directml:
        return devices.select_device(False), False
    return choice, True


def cache_key(model_data: HistoricalDenoiserModelData, device) -> tuple:
    return ("historical_denoiser", str(model_data.model_path), str(device))


def historical_denoise_process(settings: Settings, audio_file: str, export_dir: str, reporter: ProgressReporter,
                               cancel: CancelToken, model_data: HistoricalDenoiserModelData, audio_file_base: str,
                               options: ToolOptions | None = None, model_cache: ModelCache | None = None,
                               device=None) -> list:
    options = options or ToolOptions.from_settings(settings)
    cancel.check()
    if not model_data.model_status:
        raise RuntimeError(f"{model_data.denoiser_model_name} is not a valid historical denoiser model.")
    if device is None:
        device = denoiser_device(settings)[0].device
    model_cache = model_cache if model_cache is not None else ModelCache()
    model = model_cache.get_or_load(cache_key(model_data, device), lambda: load_denoiser_model(model_data.model_path, device))
    cancel.check()
    rate = model_data.sample_rate(model.shape.n_fft)
    audio_data, file_rate = load_audio(audio_file, sr=None, mono=False)
    denoised, noise = denoise(audio_data, int(file_rate), model, device, rate, reporter=reporter, cancel=cancel)
    outputs = []
    for stem, data in zip(STEMS, (denoised, noise)):
        save_path = os.path.join(export_dir, f"{options.is_testing_audio}{audio_file_base}_({stem}).wav")
        final_path = options.write(save_path, data.T, int(file_rate), label=stem, source_path=audio_file)
        if final_path:
            outputs.append(StemOutput(source_path=audio_file, stem=stem, path=final_path, model_name=model_data.model_basename))
    return outputs
