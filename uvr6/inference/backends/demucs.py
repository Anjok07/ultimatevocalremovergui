"""Demucs backend, v1 through v4 (UVR5 separate.SeperateDemucs).

v1 models are pickled (klass, args, kwargs, state) tuples, v2 models are
state dicts loaded into model_v2, and v3/v4 models are yaml "bags" in
Demucs_Models/v3_v4_repo resolved through the vendored demucs repo code.
"""
from __future__ import annotations

import gzip
import os
from pathlib import Path

import numpy as np
import torch

from uvr6 import constants as c
from uvr6.archs.demucs.apply import BagOfModels, apply_model, begin_single_model, demucs_segments
from uvr6.archs.demucs.model_v2 import auto_load_demucs_model_v2
from uvr6.archs.demucs.pretrained import get_model as _gm
from uvr6.archs.demucs.utils import apply_model_v1, apply_model_v2
from uvr6.audio import spec_utils
from uvr6.audio.io import prepare_mix
from uvr6.inference import messages as M
from uvr6.translate import tr
from uvr6.inference import timing
from uvr6.inference.backends.base import Separator
from uvr6.inference.checkpoint import demucs_model_class, load_checkpoint, load_demucs_package
from uvr6.inference.backends.chain_runner import process_secondary_model


def load_demucs_model(model_path: str, demucs_version: str, demucs_source_list, segment, device):
    if demucs_version == c.DEMUCS_V1:
        opener = gzip.open(model_path, "rb") if str(model_path).endswith(".gz") else model_path
        try:
            klass, args, kwargs, state = load_demucs_package(opener)
        finally:
            if opener is not model_path:
                opener.close()
        model = demucs_model_class(klass)(*args, **kwargs)
        model.to(device)
        model.load_state_dict(state)
    elif demucs_version == c.DEMUCS_V2:
        model = auto_load_demucs_model_v2(demucs_source_list, model_path)
        model.to(device)
        model.load_state_dict(load_checkpoint(model_path))
        model.eval()
    else:
        # a yaml bag is found by its name, a single package by its signature: the release files are
        # named signature-checksum.th and the repository lists them under the signature
        stem, repo = os.path.splitext(os.path.basename(model_path))[0], Path(os.path.dirname(model_path))
        model = _gm(name=stem if (repo / f"{stem}.yaml").is_file() else stem.split("-")[0], repo=repo)
        model = demucs_segments(segment, model)
        model.to(device)
        model.eval()
    return model


class DemucsSeparator(Separator):
    def separate(self):
        samplerate = 44100
        source = None
        model_scale = None
        stem_source = None
        stem_source_secondary = None
        inst_mix = None
        inst_source = None
        is_no_write = False
        is_no_piano_guitar = False
        is_no_cache = False

        if self.primary_model_name == self.model_basename and isinstance(self.primary_sources, np.ndarray) and not self.pre_proc_model:
            source = self.primary_sources
            self.load_cached_sources()
        else:
            self.start_inference_console_write()
            is_no_cache = True

        mix = prepare_mix(self.audio_file)

        if is_no_cache:
            self.demucs = self._network()

            if self.pre_proc_model:
                if self.primary_stem not in [c.VOCAL_STEM, c.INST_STEM]:
                    is_no_write = True
                    self.write_to_console(tr(M.DONE), base_text="")
                    mix_no_voc = process_secondary_model(self.pre_proc_model, self.process_data, is_pre_proc_model=True)
                    inst_mix = prepare_mix(mix_no_voc[c.INST_STEM])
                    self.input_is_song = False      # the next run takes the instrumental (Separator.song_is_mono)
                    self.process_iteration()
                    self.running_inference_console_write(is_no_write=is_no_write)
                    inst_source = self.demix_demucs(inst_mix)
                    self.process_iteration()

            self.running_inference_console_write(is_no_write=is_no_write) if not self.pre_proc_model else None

            if self.primary_model_name == self.model_basename and isinstance(self.primary_sources, np.ndarray) and self.pre_proc_model:
                source = self.primary_sources
            else:
                source = self.demix_demucs(mix)

            self.write_to_console(tr(M.DONE), base_text="")

        if isinstance(inst_source, np.ndarray):
            source_reshape = spec_utils.reshape_sources(inst_source[self.demucs_source_map[c.VOCAL_STEM]], source[self.demucs_source_map[c.VOCAL_STEM]])
            inst_source[self.demucs_source_map[c.VOCAL_STEM]] = source_reshape
            source = inst_source

        if isinstance(source, np.ndarray):
            if not self.is_custom_demucs:
                if len(source) == 2:
                    self.demucs_source_map = c.DEMUCS_2_SOURCE_MAPPER
                else:
                    if len(self.demucs_source_map) != len(source):
                        # the stems the model file named (model_data) when they match its output,
                        # else UVR5's lists
                        self.demucs_source_map = c.DEMUCS_6_SOURCE_MAPPER if len(source) == 6 else c.DEMUCS_4_SOURCE_MAPPER

                    if (len(source) == 6 and c.GUITAR_STEM in self.demucs_source_map and c.PIANO_STEM in self.demucs_source_map
                            and (self.process_data.is_ensemble_master or self.is_secondary_model)):
                        is_no_piano_guitar = True
                        six_stem_other_source = [i for n, i in enumerate(source) if n in [self.demucs_source_map[c.OTHER_STEM], self.demucs_source_map[c.GUITAR_STEM], self.demucs_source_map[c.PIANO_STEM]]]
                        other_source = np.zeros_like(six_stem_other_source[0])
                        for i in six_stem_other_source:
                            other_source += i
                        source_reshape = spec_utils.reshape_sources(source[self.demucs_source_map[c.OTHER_STEM]], other_source)
                        source[self.demucs_source_map[c.OTHER_STEM]] = source_reshape

        if not self.is_vocal_split_model:
            self.cache_source(source)

        if (self.demucs_stems == c.ALL_STEMS and not self.process_data.is_ensemble_master) or self.is_4_stem_ensemble and not self.is_return_dual:
            for stem_name, stem_value in self.demucs_source_map.items():
                # each stem blends only its own secondary model: an earlier stem's estimate and
                # scale must not carry over to a stem that has none (UVR5 let them carry over)
                stem_source_secondary, model_scale = None, None
                # the four secondary models stand for Bass, Drums, Other and Vocals: a model with
                # stems of its own (a drum splitter) does not get them by row
                if (self.is_secondary_model_activated and not self.is_secondary_model and not stem_value >= 4
                        and c.DEMUCS_4_SOURCE_MAPPER.get(stem_name) == stem_value):
                    if self.secondary_model_4_stem[stem_value]:
                        model_scale = self.secondary_model_4_stem_scale[stem_value]
                        stem_source_secondary = process_secondary_model(self.secondary_model_4_stem[stem_value], self.process_data,
                                                                        main_model_primary_stem_4_stem=stem_name, is_source_load=True, is_return_dual=False)
                        if isinstance(stem_source_secondary, np.ndarray):
                            stem_source_secondary = stem_source_secondary[1 if self.secondary_model_4_stem[stem_value].demucs_stem_count == 2 else stem_value].T
                        elif isinstance(stem_source_secondary, dict):
                            stem_source_secondary = stem_source_secondary[stem_name]

                stem_source_secondary = None if stem_value >= 4 else stem_source_secondary
                stem_path = os.path.join(self.export_path, f"{self.audio_file_base}_({stem_name}).wav")
                stem_source = source[stem_value].T

                stem_source = self.process_secondary_stem(stem_source, secondary_model_source=stem_source_secondary, model_scale=model_scale)
                self.write_audio(stem_path, stem_source, samplerate, stem_name=stem_name)

                if stem_name == c.VOCAL_STEM and not self.is_sec_bv_rebalance:
                    self.process_vocal_split_chain({c.VOCAL_STEM: stem_source})

            if self.is_secondary_model:
                return source
        else:
            if self.is_secondary_model_activated and self.secondary_model:
                self.secondary_source_primary, self.secondary_source_secondary = process_secondary_model(
                    self.secondary_model, self.process_data, main_process_method=self.process_method)

            if not self.is_primary_stem_only:
                def secondary_save(sec_stem_name, source, raw_mixture=None, is_inst_mixture=False):
                    secondary_source = self.secondary_source if not is_inst_mixture else None
                    secondary_stem_path = os.path.join(self.export_path, f"{self.audio_file_base}_({sec_stem_name}).wav")
                    secondary_source_secondary = None

                    if not isinstance(secondary_source, np.ndarray):
                        if self.is_demucs_combine_stems:
                            source = list(source)
                            if is_inst_mixture:
                                source = [i for n, i in enumerate(source) if n not in [self.demucs_source_map[self.primary_stem], self.demucs_source_map[c.VOCAL_STEM]]]
                            else:
                                source.pop(self.demucs_source_map[self.primary_stem])

                            source = source[:len(source) - 2] if is_no_piano_guitar else source
                            secondary_source = np.zeros_like(source[0])
                            for i in source:
                                secondary_source += i
                            secondary_source = secondary_source.T
                        else:
                            if not isinstance(raw_mixture, np.ndarray):
                                raw_mixture = prepare_mix(self.audio_file)

                            secondary_source = source[self.demucs_source_map[self.primary_stem]]

                            if self.is_invert_spec:
                                secondary_source = spec_utils.invert_stem(raw_mixture, secondary_source)
                            else:
                                raw_mixture = spec_utils.reshape_sources(secondary_source, raw_mixture)
                                secondary_source = (-secondary_source.T + raw_mixture.T)

                    if not is_inst_mixture:
                        self.secondary_source = secondary_source
                        secondary_source_secondary = self.secondary_source_secondary
                        self.secondary_source = self.process_secondary_stem(secondary_source, secondary_source_secondary)
                        self.secondary_source_map = {self.secondary_stem: self.secondary_source}

                    self.write_audio(secondary_stem_path, secondary_source, samplerate, stem_name=sec_stem_name)

                secondary_save(self.secondary_stem, source, raw_mixture=mix)

                if self.is_demucs_pre_proc_model_inst_mix and self.pre_proc_model and not self.is_4_stem_ensemble:
                    secondary_save(f"{self.secondary_stem} {c.INST_STEM}", source, raw_mixture=inst_mix, is_inst_mixture=True)

            if not self.is_secondary_stem_only:
                primary_stem_path = os.path.join(self.export_path, f"{self.audio_file_base}_({self.primary_stem}).wav")
                if not isinstance(self.primary_source, np.ndarray):
                    self.primary_source = source[self.demucs_source_map[self.primary_stem]].T
                self.primary_source_map = self.final_process(primary_stem_path, self.primary_source, self.secondary_source_primary, self.primary_stem, samplerate)

            secondary_sources = {**self.primary_source_map, **self.secondary_source_map}
            self.process_vocal_split_chain(secondary_sources)

            if self.is_secondary_model:
                return secondary_sources

    def _network(self):
        """The bag of models, from the cache. Asked again right before each demix: the pre process
        model runs between the first load and the use, and the cache parks the network it displaces
        in host memory, so the reference taken earlier may point at parked weights."""
        device = self.device

        def loader():
            return load_demucs_model(self.model_path, self.demucs_version, self.demucs_source_list, self.segment, device)

        key = ("demucs", self.model_path, str(device), self.demucs_version, str(self.segment))
        return self.model_cache.get_or_load(key, loader)

    def demix_demucs(self, mix):
        org_mix = mix
        self.demucs = self._network()

        with timing.stage(timing.PREPROCESS):
            if self.is_pitch_change:
                mix, sr_pitched = spec_utils.change_pitch_semitones(mix, 44100, semitone_shift=-self.semitone_shift)

        # Demucs' own shift averaging runs in the Standard mode; BigShifts replaces it (never
        # multiplies it) and Off turns it off
        shifts = self.shifts if self.augment.native_shifts_allowed else 0

        def progress(step, inference_iterations=0):
            # The vendored demucs calls this per segment, which makes it the cancel point too.
            self.check_cancelled()
            # every augmentation pass, inside each channel of Process Left and Right Separately
            passes = max(1, self.augment_passes) * max(1, self.channel_passes)
            if passes > 1:
                index = self.channel_pass * max(1, self.augment_passes) + self.augment_pass
                inference_iterations = (index + inference_iterations / 0.8) / passes * 0.8
            self.set_progress_bar(step, inference_iterations)

        def core(mix_in):
            with timing.stage(timing.PREPROCESS):
                # torch.tensor copies the mix, so the copy is normalized in place: the same
                # subtraction and division per element as (mix_t - mean) / std, without the two
                # full track temporaries. The reference mean and deviation are taken first, from
                # the channel mean (its own tensor), so they are the values the copy would give.
                mix_t = torch.tensor(np.asarray(mix_in), dtype=torch.float32)
                ref = mix_t.mean(0)
                ref_mean, ref_std = ref.mean(), ref.std()
                mix_infer = mix_t.sub_(ref_mean).div_(ref_std)
            with torch.no_grad(), timing.stage(timing.INFERENCE):
                if self.demucs_version == c.DEMUCS_V1:
                    out = apply_model_v1(self.demucs, mix_infer.to(self.device), shifts, self.is_split_mode,
                                         set_progress_bar=progress)
                elif self.demucs_version == c.DEMUCS_V2:
                    out = apply_model_v2(self.demucs, mix_infer.to(self.device), shifts, self.is_split_mode, self.overlap,
                                         set_progress_bar=progress)
                else:
                    if not isinstance(self.demucs, BagOfModels):
                        begin_single_model()
                    out = apply_model(self.demucs, mix_infer[None], shifts, self.is_split_mode, self.overlap,
                                      static_shifts=1 if shifts == 0 else shifts,
                                      set_progress_bar=progress, device=self.device)[0]
            with timing.stage(timing.POSTPROCESS):
                # out is apply_model's own accumulator (or the network's output), nothing else holds
                # it: the stems of the whole track are scaled and shifted in place, the same
                # multiply then add per element as out * std + mean, without two more copies
                return out.mul_(ref_std).add_(ref_mean).cpu().numpy()

        sources = self.augmented(np.asarray(mix, dtype=np.float32), core)

        with timing.stage(timing.POSTPROCESS):
            sources[[0, 1]] = sources[[1, 0]]
            # one contiguous copy: the same array UVR5 builds by concatenating its dict of chunks
            sources = np.ascontiguousarray(sources)

            if self.is_pitch_change:
                sources = np.stack([self.pitch_fix(stem, sr_pitched, org_mix) for stem in sources])

        return sources
