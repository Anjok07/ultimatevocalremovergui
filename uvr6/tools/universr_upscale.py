"""Upscale Audio (UniverSR): a band limited recording to 48 kHz, as an Audio Tool.

The file is loaded at its own sample rate and channels, run through the UniverSR backend (which
does the reference's own mono mix, 48 kHz preparation, flow sampling and inverse transform) and
written as ``{base}_(Upscaled).wav`` at 48 kHz through the run's finisher (the output levels, the
output format, the conflict policy). The output rate is the model's, never the input's: an
upscaler that wrote 44.1 kHz would throw away what it made. The loaded network lives in the job's
ModelCache under ("universr", path, device) so a batch of files loads the checkpoint once. The
device logic is Apollo's: DirectML cannot run it, so it falls back to CPU.
"""
from __future__ import annotations

from uvr6.inference import progress as progress_mod

import os

from uvr6.audio.io import load_audio
from uvr6.inference import device as devices
from uvr6.inference.backends.universr import TARGET_RATE, UPSCALED_STEM, load_universr_model, upscale
from uvr6.inference.model_cache import ModelCache
from uvr6.inference.outputs import StemOutput
from uvr6.inference.progress import CancelToken, ProgressReporter
from uvr6.inference.universr_model_data import UniverSRModelData
from uvr6.settings import Settings
from uvr6.tools import ToolOptions


def universr_device(settings: Settings) -> tuple:
    """(device choice, is_compatible_gpu): DirectML falls back to the CPU, as for Apollo."""
    choice = devices.select_device(settings.is_gpu_conversion, settings.device_set, settings.is_use_directml)
    if choice.is_using_directml:
        return devices.select_device(False), False
    return choice, True


def cache_key(model_data: UniverSRModelData, device) -> tuple:
    return ("universr", str(model_data.model_path), str(device))


def universr_process(settings: Settings, audio_file: str, export_dir: str, reporter: ProgressReporter,
                     cancel: CancelToken, model_data: UniverSRModelData, audio_file_base: str,
                     options: ToolOptions | None = None, model_cache: ModelCache | None = None,
                     device=None) -> list:
    options = options or ToolOptions.from_settings(settings)
    cancel.check()
    if not model_data.model_status:
        raise RuntimeError(f"{model_data.universr_model_name} is not a valid UniverSR model.")
    if device is None:
        device = universr_device(settings)[0].device
    model_cache = model_cache if model_cache is not None else ModelCache()
    config = model_data.model_config
    model = model_cache.get_or_load(cache_key(model_data, device),
                                    lambda: load_universr_model(model_data.model_path, config, device))
    cancel.check()
    audio_data, file_rate = load_audio(audio_file, sr=None, mono=False)
    upscaled, padded = upscale(audio_data, int(file_rate), model, model_data.options, reporter=reporter, cancel=cancel)
    if padded:
        progress_mod.detail(reporter, f"The last {padded} samples ({padded / TARGET_RATE * 1000:.1f} ms) are silence: the model's "
                        "inverse transform ends on a whole hop.")
    save_path = os.path.join(export_dir, f"{options.is_testing_audio}{audio_file_base}_({UPSCALED_STEM}).wav")
    final_path = options.write(save_path, upscaled.T, TARGET_RATE, label=UPSCALED_STEM, source_path=audio_file)
    outputs = []
    if final_path:
        outputs.append(StemOutput(source_path=audio_file, stem=UPSCALED_STEM, path=final_path, model_name=model_data.model_basename))
    return outputs
