"""Separate Voices (MedleyVox): two singing voices out of one mono mix, as an Audio Tool.

The file is loaded at 44.1 kHz, run through the MedleyVox backend (which does the reference's own
mono 24 kHz, loudness normalised processing) and written as ``{base}_(Voice 1).wav`` and
``{base}_(Voice 2).wav`` through the run's finisher (the output levels, the output format, the
conflict policy). The loaded network lives in the job's ModelCache under ("medleyvox", path,
device) so a batch of files loads the checkpoint once. The device logic is Apollo's: DirectML
cannot run it, so it falls back to CPU.
"""
from __future__ import annotations

import os

from uvr6.audio.io import load_audio
from uvr6.inference import device as devices
from uvr6.inference.backends.medleyvox import VOICE_STEMS, load_medleyvox_model, separate_voices
from uvr6.inference.medleyvox_model_data import MODE_CHUNKED, MedleyVoxModelData
from uvr6.inference.model_cache import ModelCache
from uvr6.inference.outputs import StemOutput
from uvr6.inference.progress import CancelToken, ProgressReporter
from uvr6.settings import Settings
from uvr6.tools import ToolOptions


def medleyvox_device(settings: Settings) -> tuple:
    """(device choice, is_compatible_gpu): DirectML falls back to the CPU, as for Apollo."""
    choice = devices.select_device(settings.is_gpu_conversion, settings.device_set, settings.is_use_directml)
    if choice.is_using_directml:
        return devices.select_device(False), False
    return choice, True


def cache_key(model_data: MedleyVoxModelData, device) -> tuple:
    return ("medleyvox", str(model_data.model_path), str(device))


def medleyvox_process(settings: Settings, audio_file: str, export_dir: str, reporter: ProgressReporter,
                      cancel: CancelToken, model_data: MedleyVoxModelData, audio_file_base: str,
                      options: ToolOptions | None = None, model_cache: ModelCache | None = None,
                      device=None) -> list:
    options = options or ToolOptions.from_settings(settings)
    cancel.check()
    if not model_data.model_status:
        raise RuntimeError(f"{model_data.medleyvox_model_name} is not a valid MedleyVox model.")
    if device is None:
        device = medleyvox_device(settings)[0].device
    model_cache = model_cache if model_cache is not None else ModelCache()
    args = model_data.model_args
    model = model_cache.get_or_load(cache_key(model_data, device),
                                    lambda: load_medleyvox_model(model_data.model_path, args, device))
    cancel.check()
    audio_data, _ = load_audio(audio_file, sr=44100, mono=False)
    voices = separate_voices(audio_data, model, device, args, chunked=(model_data.mode == MODE_CHUNKED),
                             reporter=reporter, cancel=cancel)
    outputs = []
    for stem, voice in zip(VOICE_STEMS, voices):
        save_path = os.path.join(export_dir, f"{options.is_testing_audio}{audio_file_base}_({stem}).wav")
        final_path = options.write(save_path, voice.T, 44100, label=stem, source_path=audio_file)
        if final_path:
            outputs.append(StemOutput(source_path=audio_file, stem=stem, path=final_path, model_name=model_data.model_basename))
    return outputs
