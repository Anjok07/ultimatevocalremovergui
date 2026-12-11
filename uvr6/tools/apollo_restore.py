"""Apollo Restore (UVR5 AudioTools.apollo_process).

The file is loaded at 44.1 kHz, run through the Apollo network in
overlapping chunks and written as ``{base}_restored.wav`` through the run's
finisher (the output levels, the output format, the conflict policy). The loaded
network lives in the job's ModelCache under ("apollo", path, device) so a
batch of files loads the checkpoint once.
"""
from __future__ import annotations

import os

from uvr6.audio.io import load_audio
from uvr6.inference import device as devices
from uvr6.inference.apollo_model_data import ApolloModelData
from uvr6.inference.backends.apollo import load_apollo_model, restore_audio
from uvr6.inference.model_cache import ModelCache
from uvr6.inference.outputs import StemOutput
from uvr6.inference.progress import CancelToken, ProgressReporter
from uvr6.settings import Settings
from uvr6.tools import ToolOptions
from uvr6.translate import tr


def apollo_device(settings: Settings) -> tuple[devices.DeviceChoice, bool]:
    """UVR5 AudioTools device logic: DirectML cannot run Apollo, so it falls back to CPU.

    Returns (device choice, is_compatible_gpu). is_compatible_gpu False means
    the DirectML fallback happened and the console should say so.
    """
    choice = devices.select_device(settings.is_gpu_conversion, settings.device_set, settings.is_use_directml)
    if choice.is_using_directml:
        return devices.select_device(False), False
    return choice, True


def cache_key(model_data: ApolloModelData, device) -> tuple:
    return ("apollo", str(model_data.model_path), str(device))


def apollo_process(settings: Settings, audio_file: str, export_dir: str, reporter: ProgressReporter,
                   cancel: CancelToken, model_data: ApolloModelData, audio_file_base: str,
                   options: ToolOptions | None = None, model_cache: ModelCache | None = None,
                   device=None) -> list[StemOutput]:
    options = options or ToolOptions.from_settings(settings)
    cancel.check()
    if not model_data.model_status:
        raise RuntimeError(f"{model_data.apollo_model_name} is not a valid Apollo model.")
    if device is None:
        device = apollo_device(settings)[0].device
    model_cache = model_cache if model_cache is not None else ModelCache()

    save_path = os.path.join(export_dir, f"{options.is_testing_audio}{audio_file_base}_restored.wav")

    model = model_cache.get_or_load(cache_key(model_data, device),
                                    lambda: load_apollo_model(model_data.model_path, model_data.extracted_params, device))
    cancel.check()

    audio_data, _ = load_audio(audio_file, sr=44100, mono=False)

    # TTA for Apollo is the one reversible augmentation that makes sense for it: the channels
    # swapped, restored, swapped back, averaged with the plain pass (uvr6.inference.augment)
    from uvr6.inference import augment

    engine = augment.InferenceAugmentationEngine(augment.CAPABILITIES["Apollo"],
                                                 augment.TTAPolicy(enabled=bool(settings.is_tta)))

    def core(mix):
        return restore_audio(mix, model, device, model_data.apollo_chunk_size, model_data.apollo_overlap, reporter, cancel)

    if audio_data.ndim == 2 and audio_data.shape[0] == 2 and engine.plan(audio_data.shape[-1]).passes > 1:
        reporter.write_to_console(tr(" TTA: 2 passes..."), "")
        restored_audio = engine.run(audio_data, core)
    else:
        restored_audio = core(audio_data)

    # a restored track is a final output like a stem: the levels apply, the policy settles a conflict
    final_path = options.write(save_path, restored_audio.T, 44100, label="Restored", source_path=audio_file)
    if not final_path:
        return []
    return [StemOutput(source_path=audio_file, stem="Restored", path=final_path, model_name=model_data.model_basename)]
