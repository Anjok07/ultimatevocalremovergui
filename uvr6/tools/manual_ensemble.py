"""Manual Ensemble (UVR5 Ensembler.ensemble_manual and AudioTools.combine_audio).

Min Spec, Max Spec and Average go through the Ensembler port, which keeps
UVR5's file naming (``{base}_({algorithm}).wav``). Combine Inputs sums the
waveforms (``{base}_combined.wav``). Both write through the run's finisher:
the output levels, the output format and the conflict policy.
"""
from __future__ import annotations

import os

from uvr6 import constants as c
from uvr6.audio import spec_utils
from uvr6.inference.context import EnsembleSelection
from uvr6.inference.ensemble import Ensembler
from uvr6.inference.outputs import StemOutput
from uvr6.inference.progress import CancelToken, ProgressReporter
from uvr6.paths import AppPaths
from uvr6.settings import Settings
from uvr6.tools import ToolOptions


def ensemble_manual(settings: Settings, audio_inputs: list[str], export_dir: str, reporter: ProgressReporter,
                    cancel: CancelToken, paths: AppPaths, audio_file_base: str,
                    options: ToolOptions | None = None) -> list[StemOutput]:
    """Merge every input into one file with the chosen algorithm.

    ``audio_file_base`` is the first input's name without extension, as UVR5
    used it. The one file written is recorded against the first input, whose
    name it carries.
    """
    options = options or ToolOptions.from_settings(settings)
    cancel.check()
    algorithm = settings.choose_algorithm

    if algorithm == c.COMBINE_INPUTS:
        final_path = combine_audio(audio_inputs, export_dir, audio_file_base, options)
        stem = "Combined"
    else:
        ensembler = Ensembler(settings, paths, EnsembleSelection(), options.wav_type_set, is_manual_ensemble=True,
                              finisher=options.finisher)
        ensembler.main_export_path = export_dir
        ensembler.time_stamp = options.time_stamp
        ensembler.is_testing_audio = options.is_testing_audio
        written = ensembler.ensemble_manual(audio_inputs, audio_file_base)
        final_path = written[0] if written else None
        stem = algorithm

    return [StemOutput(source_path=audio_inputs[0], stem=stem, path=final_path)] if final_path else []


def combine_audio(audio_inputs: list[str], export_dir: str, audio_file_base: str, options: ToolOptions) -> str:
    """UVR5 spec_utils.combine_audio, written through the finisher (levels, format, conflict policy)."""
    save_path = os.path.join(export_dir, f"{options.is_testing_audio}{audio_file_base}_combined.wav")
    source = spec_utils.combine_arrarys([spec_utils.load_audio(i) for i in audio_inputs])
    return options.write(save_path, source.T, 44100, label="Combined", source_path=audio_inputs[0])
