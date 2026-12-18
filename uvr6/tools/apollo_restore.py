"""Apollo Restore (UVR5 AudioTools.apollo_process).

The file is loaded at 44.1 kHz, run through the Apollo network in
overlapping chunks and written as ``{base}_restored.wav`` through the run's
finisher (the output levels, the output format, the conflict policy). With a Cutoff
set, the input is low passed there first. The loaded
network lives in the job's ModelCache under ("apollo", path, device) so a
batch of files loads the checkpoint once.
"""
from __future__ import annotations

import logging
import os

from uvr6.audio.io import load_audio
from uvr6.audio.lowpass import lowpass
from uvr6 import constants as c
from uvr6.inference import capabilities as caps
from uvr6.inference import device as devices
from uvr6.inference import messages as M
from uvr6.inference.apollo_model_data import ApolloModelData
from uvr6.inference.backends.apollo import load_apollo_model, restore_audio
from uvr6.inference.model_cache import ModelCache
from uvr6.inference.outputs import StemOutput
from uvr6.inference.progress import CancelledError, CancelToken, ProgressReporter, detail
from uvr6.settings import Settings
from uvr6.settings.frequency import cutoff_hz, frequency_text
from uvr6.tools import ToolOptions
from uvr6.translate import tr


log = logging.getLogger(__name__)

# the models DirectML stopped on in this process: their next files go straight to the CPU
_stopped_on_directml: set[str] = set()


def apollo_device(settings: Settings) -> devices.DeviceChoice:
    """The device the settings choose. UVR5 sent every DirectML run to the CPU. UVR6 runs the network
    on the DirectML device with its spectral steps on the CPU (uvr6.inference.capabilities), the way
    the Roformers do, and ``apollo_process`` goes to the CPU when a card stops on the model."""
    return devices.select_device(settings.is_gpu_conversion, settings.device_set, settings.is_use_directml)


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
        device = apollo_device(settings).device
    model_cache = model_cache if model_cache is not None else ModelCache()
    on_directml = caps.device_type(device) == "privateuseone"
    if on_directml and str(model_data.model_path) in _stopped_on_directml:
        device, on_directml = devices.select_device(False).device, False

    save_path = os.path.join(export_dir, f"{options.is_testing_audio}{audio_file_base}_restored.wav")

    def network(where):
        return model_cache.get_or_load(cache_key(model_data, where),
                                       lambda: load_apollo_model(model_data.model_path, model_data.extracted_params, where))

    if not on_directml:
        model = network(device)
        cancel.check()

    audio_data, _ = load_audio(audio_file, sr=44100, mono=False)

    # Cutoff: what is above it goes before the model hears the file, so Apollo rebuilds the top end
    # instead of working around a damaged one. Off leaves the audio as it was loaded
    cutoff = cutoff_hz(settings.apollo_cutoff)
    if cutoff:
        audio_data = lowpass(audio_data, 44100, cutoff)
        detail(reporter, f"Cutoff: the sound above {frequency_text(cutoff)} was removed before Apollo.")
        cancel.check()

    # TTA for Apollo is the one reversible augmentation that makes sense for it: the channels
    # swapped, restored, swapped back, averaged with the plain pass (uvr6.inference.augment)
    from uvr6.inference import augment

    engine = augment.InferenceAugmentationEngine(augment.CAPABILITIES["Apollo"],
                                                 augment.TTAPolicy(enabled=bool(settings.is_tta)))

    def core(mix):
        return restore_audio(mix, model, device, model_data.apollo_chunk_size, model_data.apollo_overlap, reporter, cancel)

    def restore():
        if audio_data.ndim == 2 and audio_data.shape[0] == 2 and engine.plan(audio_data.shape[-1]).passes > 1:
            reporter.write_to_console(tr(" TTA: 2 passes..."), "")
            return engine.run(audio_data, core)
        return core(audio_data)

    if on_directml:
        try:
            model = network(device)
            restored_audio = restore()
        except CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 (the older cards: the CPU finishes what DirectML cannot)
            log.warning("DirectML stopped on %s, the CPU is used: %s", model_data.apollo_model_name, e)
            detail(reporter, f"DirectML stopped on this model ({type(e).__name__}: {e}).")
            reporter.write_to_console(f"\n{M.DIRECT_ML_INCOM(c.APOLLO_TYPE)}..\n", "")
            _stopped_on_directml.add(str(model_data.model_path))
            on_directml, device = False, devices.select_device(False).device
            model = network(device)
            restored_audio = restore()
    else:
        restored_audio = restore()

    # a restored track is a final output like a stem: the levels apply, the policy settles a conflict
    final_path = options.write(save_path, restored_audio.T, 44100, label="Restored", source_path=audio_file)
    if not final_path:
        return []
    return [StemOutput(source_path=audio_file, stem="Restored", path=final_path, model_name=model_data.model_basename)]
