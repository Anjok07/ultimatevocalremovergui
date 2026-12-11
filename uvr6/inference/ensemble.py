"""Ensemble Mode merging (UVR5 Ensembler and extract_stems).

Each model writes its stems into a run folder, then the stems are merged
per name with Max Spec, Min Spec or Average (on spectrograms, or on
waveforms when Ensemble Waveforms is on).
"""
from __future__ import annotations

import os
import re
import shutil
import time

from collections import Counter
from pathlib import Path

from uvr6 import constants as c
from uvr6.audio import spec_utils
from uvr6.audio.io import convert_format
from uvr6.inference.context import EnsembleSelection
from uvr6.paths import AppPaths
from uvr6.settings import Settings


# the order the merged stems of a multi stem ensemble come out in (a stable order
# instead of a set's, so the files, the results and the player's rows read the same every run)
STEM_ORDER = (c.VOCAL_STEM, c.INST_STEM, c.DRUM_STEM, c.BASS_STEM, c.OTHER_STEM, c.GUITAR_STEM, c.PIANO_STEM)


def extract_stems(audio_file_base: str, export_path: str) -> list[str]:
    """Stem names that more than one model produced for this file, in UVR's stem order (the
    known stems first, anything else after them alphabetically)."""
    filenames = [f for f in os.listdir(export_path) if f.startswith(audio_file_base)]
    pattern = r"\(([^()]+)\)(?=[^()]*\.wav)"
    stem_list = []
    for filename in filenames:
        match = re.search(pattern, filename)
        if match:
            stem_list.append(match.group(1))
    counter = Counter(stem_list)
    shared = set(item for item in stem_list if counter[item] > 1)
    return sorted(shared, key=lambda name: (STEM_ORDER.index(name) if name in STEM_ORDER else len(STEM_ORDER), name))


class Ensembler:
    def __init__(self, settings: Settings, paths: AppPaths, ensemble: EnsembleSelection, wav_type_set: str,
                 is_manual_ensemble: bool = False, is_save_input_dir: bool = False, finisher=None):
        from uvr6.inference.finishing import LevelSettings, OutputFinisher

        self.settings = settings
        self.paths = paths
        # the merged outputs go through the run's finisher (levels, format, the record); a manual
        # ensemble writes its own file and asks the finisher for the levels alone
        self.finisher = finisher if finisher is not None else OutputFinisher(LevelSettings.from_settings(settings))
        self.ensemble = ensemble
        self.is_save_all_outputs_ensemble = settings.is_save_all_outputs_ensemble
        self.chosen_ensemble_name = ensemble.name.replace(" ", "_") if ensemble.name != c.CHOOSE_ENSEMBLE_OPTION else "Ensembled"
        ensemble_algorithm = ensemble.algorithm.partition("/")
        ensemble_main_stem_pair = ensemble.main_stem.partition("/")
        self.time_stamp = round(time.time())
        self.audio_tool = c.MANUAL_ENSEMBLE
        self.main_export_path = Path(settings.export_path)
        self.chosen_ensemble = f"_{self.chosen_ensemble_name}" if settings.is_append_ensemble_name else ""
        ensemble_folder_name = self.main_export_path if self.is_save_all_outputs_ensemble else paths.ensemble_temp_dir
        self.ensemble_folder_name = os.path.join(ensemble_folder_name, f"{self.chosen_ensemble_name}_Outputs_{self.time_stamp}")
        self.is_testing_audio = f"{self.time_stamp}_" if settings.is_testing_audio else ""
        self.primary_algorithm = ensemble_algorithm[0]
        self.secondary_algorithm = ensemble_algorithm[2]
        self.ensemble_primary_stem = ensemble_main_stem_pair[0]
        self.ensemble_secondary_stem = ensemble_main_stem_pair[2]
        self.is_wav_ensemble = settings.is_wav_ensemble
        self.fft_size = int(settings.get("ensemble_fft_size", 2048) or 2048)
        self.hop_divisor = int(settings.get("ensemble_hop_divisor", 2) or 2)
        self.trim_shortest = bool(settings.get("ensemble_trim_shortest", False))
        self.wav_type_set = wav_type_set
        self.mp3_bit_set = settings.mp3_bit_set
        self.save_format = settings.save_format
        self.is_manual_ensemble = is_manual_ensemble
        # how many times each model's stems count in an average, by the name its files carry in the
        # run folder (the pipeline fills it). Empty: every model counts once
        self.file_weights: dict[str, int] = {}

        if not is_manual_ensemble and not is_save_input_dir:
            os.makedirs(self.ensemble_folder_name, exist_ok=True)

    def save_to_input_dir_ensemble(self, new_path) -> str:
        self.main_export_path = Path(new_path)
        ensemble_folder_name = self.main_export_path if self.is_save_all_outputs_ensemble else self.paths.ensemble_temp_dir
        self.ensemble_folder_name = os.path.join(ensemble_folder_name, f"{self.chosen_ensemble_name}_Outputs_{self.time_stamp}")
        if not self.is_manual_ensemble and not os.path.isdir(self.ensemble_folder_name):
            os.makedirs(self.ensemble_folder_name, exist_ok=True)
        return self.ensemble_folder_name

    def ensemble_outputs(self, audio_file_base: str, export_path: str, stem: str, source_path: str = "",
                         is_4_stem: bool = False, is_inst_mix: bool = False) -> list[str]:
        """Merge every model's output for one stem into the final file, through the finisher (the
        output levels, the output format, the record). Returns the per model files kept by Save All
        Outputs (converted), which the caller records; the merged file is recorded by the finisher."""
        if is_4_stem:
            algorithm = self.ensemble.algorithm
            stem_tag = stem
        else:
            if is_inst_mix:
                algorithm = self.secondary_algorithm
                stem_tag = f"{self.ensemble_secondary_stem} {c.INST_STEM}"
            else:
                algorithm = self.primary_algorithm if stem == c.PRIMARY_STEM else self.secondary_algorithm
                stem_tag = self.ensemble_primary_stem if stem == c.PRIMARY_STEM else self.ensemble_secondary_stem

        stem_outputs = self.get_files_to_ensemble(folder=export_path, prefix=audio_file_base, suffix=f"_({stem_tag}).wav")
        audio_file_output = f"{self.is_testing_audio}{audio_file_base}{self.chosen_ensemble}_({stem_tag})"
        stem_save_path = os.path.join(str(self.main_export_path), f"{audio_file_output}.wav")
        written: list[str] = []

        if len(stem_outputs) > 1:
            # an existing file of that name is the finisher's policy's to settle (UVR5 appended the time stamp)
            output, samplerate = self.merge(stem_outputs, algorithm, self.weights_for(stem_outputs, audio_file_base, f"_({stem_tag}).wav"))
            self.finisher.save_format, self.finisher.mp3_bit_set, self.finisher.wav_subtype = self.save_format, self.mp3_bit_set, self.wav_type_set
            self.finisher.submit(stem_save_path, output.T, samplerate, label=stem_tag, source_path=source_path, final=True)

        if self.is_save_all_outputs_ensemble:
            for i in stem_outputs:
                written.append(convert_format(i, self.save_format, self.mp3_bit_set))
        else:
            for i in stem_outputs:
                try:
                    os.remove(i)
                except OSError:
                    pass
        return written

    def ensemble_manual(self, audio_inputs, audio_file_base, is_bulk=False) -> list[str]:
        written: list[str] = []
        is_mv_sep = True
        if is_bulk:
            number_list = list(set(os.path.basename(i).split("_")[0] for i in audio_inputs))
            for n in number_list:
                current_list = [i for i in audio_inputs if os.path.basename(i).startswith(n)]
                audio_file_base = os.path.basename(current_list[0]).split(".wav")[0]
                stem_testing = "instrum" if "Instrumental" in audio_file_base else "vocals"
                if is_mv_sep:
                    parts = audio_file_base.split("_")
                    audio_file_base = f"{parts[1]}_{parts[2]}_{stem_testing}"
                written += self.ensemble_manual_process(current_list, audio_file_base, is_bulk)
        else:
            written += self.ensemble_manual_process(audio_inputs, audio_file_base, is_bulk)
        return written

    def ensemble_manual_process(self, audio_inputs, audio_file_base, is_bulk) -> list[str]:
        algorithm = self.settings.choose_algorithm
        algorithm_text = "" if is_bulk else f"_({algorithm})"
        stem_save_path = os.path.join(str(self.main_export_path), f"{self.is_testing_audio}{audio_file_base}{algorithm_text}.wav")
        output, samplerate = self.merge(audio_inputs, algorithm)
        # the merged file goes through the finisher: the levels, the output format, the conflict policy
        self.finisher.save_format, self.finisher.mp3_bit_set, self.finisher.wav_subtype = self.save_format, self.mp3_bit_set, self.wav_type_set
        landed = self.finisher.submit(stem_save_path, output.T, samplerate, label=algorithm, source_path=audio_inputs[0])
        return [landed] if landed else []

    def weights_for(self, files: list[str], prefix: str, suffix: str) -> list[int] | None:
        """How many times each of the files counts, or None when every model counts once (the merge
        then runs unweighted). A file is its model's by the part of
        its name between the song's name and the stem."""
        if not any(weight != 1 for weight in self.file_weights.values()):
            return None
        weights = []
        for path in files:
            name = os.path.basename(path)
            model = name[len(prefix) + 1:len(name) - len(suffix)] if name.startswith(f"{prefix}_") else ""
            weights.append(int(self.file_weights.get(model, 1)))
        return weights

    def merge(self, files: list[str], algorithm: str, weights: list[int] | None = None):
        """The files merged with ``algorithm`` under the run's spectrogram settings. ``weights`` is how
        many times each file counts (the averages only)."""
        if weights is not None:
            return spec_utils.ensemble_merge(files, algorithm, is_wave=self.is_wav_ensemble, fft_size=self.fft_size,
                                             hop_divisor=self.hop_divisor, trim_shortest=self.trim_shortest, weights=weights)
        return spec_utils.ensemble_merge(files, algorithm, is_wave=self.is_wav_ensemble, fft_size=self.fft_size,
                                         hop_divisor=self.hop_divisor, trim_shortest=self.trim_shortest)

    @staticmethod
    def get_files_to_ensemble(folder="", prefix="", suffix="") -> list[str]:
        return [os.path.join(folder, i) for i in os.listdir(folder) if i.startswith(prefix) and i.endswith(suffix)]

    def remove_empty_run_folder(self) -> None:
        folder = self.ensemble_folder_name
        if os.path.isdir(folder) and len(os.listdir(folder)) == 0:
            shutil.rmtree(folder, ignore_errors=True)

    def discard_run_folder(self) -> None:
        """The run did not finish (a stop, an error): the per model stems of a run folder under the
        temp folder are of no use without their merge, so the folder goes now, not at the next
        start of the application. A run folder under the export folder (Save All Outputs) keeps
        the stems already written, as UVR5 did, and only loses an empty folder."""
        folder = self.ensemble_folder_name
        if not os.path.isdir(folder):
            return
        inside_temp = os.path.abspath(folder).startswith(os.path.abspath(str(self.paths.ensemble_temp_dir)) + os.sep)
        if inside_temp and not self.is_save_all_outputs_ensemble:
            shutil.rmtree(folder, ignore_errors=True)
        else:
            self.remove_empty_run_folder()
