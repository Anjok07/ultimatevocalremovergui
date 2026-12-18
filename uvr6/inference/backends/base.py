"""Separator base class (UVR5 separate.SeperateAttributes).

A Separator is built for one model and one input file. It copies what it
needs from ModelData, resolves the compute device, looks for cached
sources, and holds the stem writing logic shared by every architecture
(secondary model blending, vocal splitter outputs, de reverb, overwrite
protection, format conversion).

Subclasses implement separate() and keep UVR5's structure:
cache check, load model, demix, secondary model, write primary and
secondary stems, vocal split chain, return sources when this run feeds
another model.
"""
from __future__ import annotations

import functools
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from uvr6 import constants as c
from uvr6.inference import augment
from uvr6.audio import spec_utils
from uvr6.inference import device as devices
from uvr6.inference import messages as M
from uvr6.translate import tr
from uvr6.inference.model_cache import ModelCache
from uvr6.inference.model_data import ModelData
from uvr6.inference.outputs import ResultBundle
from uvr6.inference.progress import ProgressReporter

log = logging.getLogger(__name__)


class SourceCache:
    """Per file cache of model outputs, so a model used twice in one run
    (as primary and secondary, say) only runs once (UVR5 cached_source_*)."""

    def __init__(self) -> None:
        self._maps: dict[str, dict[str, Any]] = {c.VR_ARCH_TYPE: {}, c.MDX_ARCH_TYPE: {}, c.DEMUCS_ARCH_TYPE: {}}

    def clear(self) -> None:
        for mapper in self._maps.values():
            mapper.clear()

    def get(self, process_method: str, model_name: str | None):
        model, sources = None, None
        for key, value in self._maps.get(process_method, {}).items():
            if model_name and model_name in key:
                model, sources = key, value
        return model, sources

    def put(self, process_method: str, sources, model_name: str) -> None:
        self._maps.setdefault(process_method, {})[model_name] = sources


@dataclass
class ProcessData:
    """UVR5's process_data dict."""
    export_path: str
    audio_file_base: str
    audio_file: str
    reporter: ProgressReporter
    source_cache: SourceCache = field(default_factory=SourceCache)
    list_all_models: list = field(default_factory=list)
    is_ensemble_master: bool = False
    is_4_stem_ensemble: bool = False
    model_cache: ModelCache = field(default_factory=ModelCache)
    written_files: list = field(default_factory=list)
    outputs: ResultBundle = field(default_factory=ResultBundle)
    finisher: object = None        # the run's OutputFinisher (made on first use when a test leaves it out)
    # Process Left and Right Separately: whether this file's song is mono (or its two channels are the
    # same), decided once for every model of the file (Separator.song_is_mono). None until then
    song_is_mono: object = None

    def output_finisher(self):
        """The OutputFinisher that writes this run's stems: levels, format, records."""
        if self.finisher is None:
            from uvr6.inference.finishing import OutputFinisher

            self.finisher = OutputFinisher(written=self.written_files, outputs=self.outputs)
        return self.finisher


class Separator:
    def __init__(self, model_data: ModelData, process_data: ProcessData,
                 main_model_primary_stem_4_stem=None, main_process_method=None, is_return_dual=True,
                 main_model_primary=None, vocal_stem_path=None, master_inst_source=None,
                 master_vocal_source=None):
        self.model_data = model_data
        self.process_data = process_data
        self.reporter = process_data.reporter
        self.model_cache = process_data.model_cache
        self.progress_value = 0
        self.set_progress_bar = self.reporter.set_progress_bar
        self.write_to_console = self.reporter.write_to_console
        self.check_cancelled = self.reporter.check_cancelled

        # whether this model's runs take the song itself, or a mixture made from it (the vocal splitter
        # takes the Vocals stem, and pre_proc_instrumental hands over the Pre-process Model's instrumental)
        self.input_is_song = not vocal_stem_path
        if vocal_stem_path:
            self.audio_file, self.audio_file_base = vocal_stem_path
            self.audio_file_base_voc_split = lambda stem, split: os.path.join(
                self.export_path, f'{self.audio_file_base.replace("_(Vocals)", "")}_({stem}_{split}).wav')
        else:
            self.audio_file = process_data.audio_file
            self.audio_file_base = process_data.audio_file_base
            self.audio_file_base_voc_split = None

        self.export_path = process_data.export_path
        self.cached_source_callback = process_data.source_cache.get
        self.cached_model_source_holder = process_data.source_cache.put
        self.is_4_stem_ensemble = process_data.is_4_stem_ensemble
        self.list_all_models = process_data.list_all_models
        self.process_iteration = self.reporter.process_iteration
        self.is_return_dual = is_return_dual
        self.is_pitch_change = model_data.is_pitch_change
        self.semitone_shift = model_data.semitone_shift
        self.is_match_frequency_pitch = model_data.is_match_frequency_pitch
        self.overlap = model_data.overlap
        self.overlap_mdx = model_data.overlap_mdx
        self.overlap_mdx23 = model_data.overlap_mdx23
        self.is_mdx_combine_stems = model_data.is_mdx_combine_stems
        self.is_mdx_c = model_data.is_mdx_c
        self.mdx_c_configs = model_data.mdx_c_configs
        self.mdxnet_stem_select = model_data.mdxnet_stem_select
        self.mixer_path = model_data.mixer_path
        self.model_samplerate = model_data.model_samplerate
        self.model_capacity = model_data.model_capacity
        self.is_vr_51_model = model_data.is_vr_51_model
        self.is_pre_proc_model = model_data.is_pre_proc_model
        self.is_secondary_model_activated = model_data.is_secondary_model_activated if not self.is_pre_proc_model else False
        self.is_secondary_model = model_data.is_secondary_model if not self.is_pre_proc_model else True
        self.process_method = model_data.process_method
        # test time augmentation and shift averaging, shared by the backends (uvr6.inference.augment)
        self.augment = augment.InferenceAugmentationEngine(
            augment.capability_for(self.process_method, bool(model_data.is_mdx_c),
                                   family=getattr(model_data, "family_name", None)),
            augment.TTAPolicy(enabled=bool(getattr(model_data, "is_tta", False))),
            augment.ShiftPolicy.from_settings(model_data, sample_rate=44100),
            denoise_on=bool(getattr(model_data, "is_denoise", False)),
            on_pass=self._on_augment_pass)
        self.augment_passes = 1
        self.augment_pass = 0
        # Process Left and Right Separately (see augmented): off unless the user turned it on
        self.is_split_channels = bool(getattr(model_data, "is_split_channels", False))
        self.model_path = model_data.model_path
        self.model_name = model_data.model_name
        self.model_basename = model_data.model_basename
        self.wav_type_set = model_data.wav_type_set
        self.mp3_bit_set = model_data.mp3_bit_set
        self.save_format = model_data.save_format
        self.is_gpu_conversion = model_data.is_gpu_conversion
        self.is_primary_stem_only = model_data.is_primary_stem_only if not self.is_secondary_model else model_data.is_primary_model_primary_stem_only
        self.is_secondary_stem_only = model_data.is_secondary_stem_only if not self.is_secondary_model else model_data.is_primary_model_secondary_stem_only
        self.is_ensemble_mode = model_data.is_ensemble_mode
        self.secondary_model = model_data.secondary_model
        self.primary_model_primary_stem = model_data.primary_model_primary_stem
        self.primary_stem_native = model_data.primary_stem_native
        self.primary_stem = model_data.primary_stem
        self.secondary_stem = model_data.secondary_stem
        self.is_invert_spec = model_data.is_invert_spec
        self.is_deverb_vocals = model_data.is_deverb_vocals
        self.is_target_instrument = model_data.is_target_instrument
        self.is_mixer_mode = model_data.is_mixer_mode
        self.secondary_model_scale = model_data.secondary_model_scale
        self.is_demucs_pre_proc_model_inst_mix = model_data.is_demucs_pre_proc_model_inst_mix
        self.primary_source_map: dict = {}
        self.secondary_source_map: dict = {}
        self.primary_source = None
        self.secondary_source = None
        self.secondary_source_primary = None
        self.secondary_source_secondary = None
        self.main_model_primary_stem_4_stem = main_model_primary_stem_4_stem
        self.main_model_primary = main_model_primary
        self.ensemble_primary_stem = model_data.ensemble_primary_stem
        self.is_multi_stem_ensemble = model_data.is_multi_stem_ensemble
        self.is_deverb = True
        self.DENOISER_MODEL = model_data.DENOISER_MODEL
        self.DEVERBER_MODEL = model_data.DEVERBER_MODEL
        self.is_source_swap = False
        self.vocal_split_model = model_data.vocal_split_model
        self.is_vocal_split_model = model_data.is_vocal_split_model
        self.master_vocal_path = None
        self.set_master_inst_source = None
        self.master_inst_source = master_inst_source
        self.master_vocal_source = master_vocal_source
        self.is_save_inst_vocal_splitter = isinstance(master_inst_source, np.ndarray) and model_data.is_save_inst_vocal_splitter
        self.is_inst_only_voc_splitter = model_data.is_inst_only_voc_splitter
        self.is_karaoke = model_data.is_karaoke
        self.is_bv_model = model_data.is_bv_model
        self.is_bv_model_rebalenced = model_data.bv_model_rebalance and self.is_vocal_split_model
        self.is_sec_bv_rebalance = model_data.is_sec_bv_rebalance
        self.stem_path_init = os.path.join(self.export_path, f'{self.audio_file_base}_({self.secondary_stem}).wav')
        self.deverb_vocal_opt = model_data.deverb_vocal_opt
        self.is_save_vocal_only = model_data.is_save_vocal_only
        self.device_set = model_data.device_set
        self.is_use_directml = model_data.is_use_directml
        self.is_demud = model_data.is_demud
        self.demudder_method = model_data.demudder_method
        self.gen_model_config = model_data.mdx_c_configs
        self.is_roformer = model_data.is_roformer
        self.mdx_model_type = model_data.mdx_model_type
        self.is_force_mdx_c_seg_def = model_data.is_force_mdx_c_seg_def
        self.is_use_torch_inference_mode = model_data.is_use_torch_inference_mode
        self.is_use_onnx_runtime = model_data.is_use_onnx_runtime
        self.is_calculate_comp = model_data.is_calculate_comp

        if self.is_inst_only_voc_splitter or self.is_sec_bv_rebalance:
            self.is_primary_stem_only = False
            self.is_secondary_stem_only = False

        if main_model_primary and self.is_multi_stem_ensemble:
            self.primary_stem, self.secondary_stem = main_model_primary, c.secondary_stem(main_model_primary)

        choice = devices.select_device(self.is_gpu_conversion >= 0, self.device_set, self.is_use_directml)
        self.device = choice.device
        self.device_choice = choice
        self.is_other_gpu = choice.is_other_gpu
        self.is_using_directml = choice.is_using_directml
        self.run_type = list(choice.onnx_providers)

        if model_data.process_method == c.MDX_ARCH_TYPE:
            self.is_mdx_ckpt = model_data.is_mdx_ckpt
            self.primary_model_name, self.primary_sources = self.cached_source_callback(c.MDX_ARCH_TYPE, model_name=self.model_basename)
            self.is_denoise = model_data.is_denoise
            self.is_denoise_model = model_data.is_denoise_model
            self.mdx_batch_size = model_data.mdx_batch_size
            self.compensate = model_data.compensate
            self.mdx_segment_size = model_data.mdx_segment_size
            # a model uvr6.inference.preproc accepts can have a Pre-process Model (None otherwise)
            self.pre_proc_model = model_data.pre_proc_model
            self.pre_proc_kind = getattr(model_data, "pre_proc_kind", None)

            if self.is_mdx_c:
                if not self.is_4_stem_ensemble:
                    if not self.is_target_instrument:
                        self.primary_stem = model_data.ensemble_primary_stem if process_data.is_ensemble_master else model_data.primary_stem
                        self.secondary_stem = model_data.ensemble_secondary_stem if process_data.is_ensemble_master else model_data.secondary_stem
            else:
                self.dim_f, self.dim_t = model_data.mdx_dim_f_set, 2 ** model_data.mdx_dim_t_set

            self.check_label_secondary_stem_runs()
            self.n_fft = model_data.mdx_n_fft_scale_set
            self.chunks = model_data.chunks
            self.margin = model_data.margin
            self.adjust = 1
            self.dim_c = 4
            self.hop = 1024

        if model_data.process_method == c.DEMUCS_ARCH_TYPE:
            self.demucs_stems = model_data.demucs_stems if main_process_method not in [c.MDX_ARCH_TYPE, c.VR_ARCH_TYPE] else None
            self.secondary_model_4_stem = model_data.secondary_model_4_stem
            self.secondary_model_4_stem_scale = model_data.secondary_model_4_stem_scale
            self.is_chunk_demucs = model_data.is_chunk_demucs
            self.segment = model_data.segment
            self.demucs_version = model_data.demucs_version
            self.demucs_source_list = model_data.demucs_source_list
            self.demucs_source_map = model_data.demucs_source_map
            self.is_custom_demucs = model_data.is_custom_demucs
            self.is_demucs_combine_stems = model_data.is_demucs_combine_stems
            self.demucs_stem_count = model_data.demucs_stem_count
            self.pre_proc_model = model_data.pre_proc_model
            # Demucs v1 and v2 only run on CUDA or CPU (UVR5 rule).
            self.device = devices.CPU if self.is_other_gpu and self.demucs_version not in [c.DEMUCS_V3, c.DEMUCS_V4] else self.device

            self.primary_stem = model_data.ensemble_primary_stem if process_data.is_ensemble_master else model_data.primary_stem
            self.secondary_stem = model_data.ensemble_secondary_stem if process_data.is_ensemble_master else model_data.secondary_stem

            if (self.is_multi_stem_ensemble or self.is_4_stem_ensemble) and not self.is_secondary_model:
                self.is_return_dual = False

            if self.is_multi_stem_ensemble and main_model_primary:
                self.is_4_stem_ensemble = False
                if main_model_primary in self.demucs_source_map:
                    self.primary_stem = main_model_primary
                    self.secondary_stem = c.secondary_stem(main_model_primary)
                elif c.secondary_stem(main_model_primary) in self.demucs_source_map:
                    self.primary_stem = c.secondary_stem(main_model_primary)
                    self.secondary_stem = main_model_primary

            if self.is_secondary_model and not process_data.is_ensemble_master:
                if self.demucs_stem_count != 2 and model_data.primary_model_primary_stem == c.INST_STEM:
                    self.primary_stem = c.VOCAL_STEM
                    self.secondary_stem = c.INST_STEM
                else:
                    self.primary_stem = model_data.primary_model_primary_stem
                    self.secondary_stem = c.secondary_stem(self.primary_stem)

            self.shifts = model_data.shifts
            self.is_split_mode = model_data.is_split_mode if self.demucs_version != c.DEMUCS_V4 else True
            self.primary_model_name, self.primary_sources = self.cached_source_callback(c.DEMUCS_ARCH_TYPE, model_name=self.model_basename)

        if model_data.process_method == c.VR_ARCH_TYPE:
            # an instrument model can have a Pre-process Model (uvr6.inference.preproc, None otherwise)
            self.pre_proc_model = model_data.pre_proc_model
            self.pre_proc_kind = getattr(model_data, "pre_proc_kind", None)
            self.check_label_secondary_stem_runs()
            self.primary_model_name, self.primary_sources = self.cached_source_callback(c.VR_ARCH_TYPE, model_name=self.model_basename)
            self.mp = model_data.vr_model_param
            self.high_end_process = model_data.is_high_end_process
            self.is_tta = model_data.is_tta
            self.is_post_process = model_data.is_post_process
            self.is_gpu_conversion = model_data.is_gpu_conversion
            self.batch_size = model_data.batch_size
            self.window_size = model_data.window_size
            self.input_high_end_h = None
            self.input_high_end = None
            self.post_process_threshold = model_data.post_process_threshold
            self.aggressiveness = {
                "value": model_data.aggression_setting,
                "split_bin": self.mp.param["band"][1]["crop_stop"],
                "aggr_correction": self.mp.param.get("aggr_correction"),
            }

        if (model_data.process_method in (c.MDX_ARCH_TYPE, c.VR_ARCH_TYPE) and not self.is_secondary_model
                and not self.is_pre_proc_model and not self.is_vocal_split_model
                and getattr(getattr(model_data, "settings", None), "is_demucs_pre_proc_model_activate", False)):
            # the Process Log says whether the Pre-process Model serves this model, and why not
            from uvr6.inference import preproc
            from uvr6.inference.progress import detail

            note = preproc.run_note(model_data)
            if note:
                detail(self.reporter, note)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        own = cls.__dict__.get("separate")
        if own is None or getattr(own, "_tags_errors", False):
            return

        @functools.wraps(own)
        def separate(self, *args, **kw):
            try:
                return own(self, *args, **kw)
            except Exception as error:
                # the model that was running when it failed (the innermost one: a secondary model,
                # the vocal splitter): an out of memory recovery reduces that model's settings,
                # not the main model's (uvr6.inference.performance.oom_fallback)
                if getattr(error, "uvr_model_data", None) is None:
                    try:
                        error.uvr_model_data = self.model_data
                    except Exception:  # noqa: BLE001 (an exception that takes no attributes stays as it is)
                        pass
                raise

        separate._tags_errors = True
        cls.separate = separate

    # ------------------------------------------------------------------ shared helpers
    def separate(self):
        raise NotImplementedError

    def check_label_secondary_stem_runs(self) -> None:
        if (self.process_data.is_ensemble_master and not self.is_4_stem_ensemble and not self.is_mdx_c) or (self.process_data.is_ensemble_master and self.is_target_instrument):
            if self.ensemble_primary_stem != self.primary_stem:
                self.is_primary_stem_only, self.is_secondary_stem_only = self.is_secondary_stem_only, self.is_primary_stem_only

        if self.is_pre_proc_model or self.is_secondary_model:
            self.is_primary_stem_only = False
            self.is_secondary_stem_only = False

    def start_inference_console_write(self) -> None:
        if self.is_secondary_model and not self.is_pre_proc_model and not self.is_vocal_split_model:
            self.write_to_console(M.INFERENCE_STEP_2_SEC(self.process_method, self.model_basename))
        if self.is_pre_proc_model:
            self.write_to_console(M.INFERENCE_STEP_2_PRE(self.process_method, self.model_basename))
        if self.is_vocal_split_model:
            self.write_to_console(M.INFERENCE_STEP_2_VOC_S(self.process_method, self.model_basename))

    def running_inference_console_write(self, is_no_write: bool = False) -> None:
        if not is_no_write:
            self.write_to_console(tr(M.DONE), base_text="")
            self.set_progress_bar(0.05)

        if self.is_secondary_model and not self.is_pre_proc_model and not self.is_vocal_split_model:
            self.write_to_console(tr(M.INFERENCE_STEP_1_SEC))
        elif self.is_pre_proc_model:
            self.write_to_console(tr(M.INFERENCE_STEP_1_PRE))
        elif self.is_vocal_split_model:
            self.write_to_console(tr(M.INFERENCE_STEP_1_VOC_S))
        else:
            self.write_to_console(tr(M.INFERENCE_STEP_1))

    def running_inference_progress_bar(self, length: int, is_match_mix: bool = False) -> None:
        self.check_cancelled()
        if not is_match_mix:
            self.progress_value += 1
            # the bar spans every augmentation pass, and both channels of Process Left and Right Separately
            length = max(1, length) * max(1, self.augment_passes) * max(1, self.channel_passes)
            if (0.8 / length * self.progress_value) >= 0.8:
                length = self.progress_value + 1
            self.set_progress_bar(0.1, (0.8 / length * self.progress_value))

    def _on_augment_pass(self, index: int, total: int, transform) -> None:
        """The engine starts a pass: the console says so once, the progress bar keeps counting."""
        self.augment_passes = max(1, total)
        self.augment_pass = index
        # with Process Left and Right Separately the line is said once, for the first channel
        if index == 0 and total > 1 and self.channel_pass == 0:
            text = augment.describe_policy(self.augment.capability, self.augment.tta, self.augment.shift,
                                           self._augment_length, self.augment.denoise_on,
                                           dual_mono=self.channel_dual_mono, channels=self.channel_passes)
            if text:
                self.write_to_console(f" {text}...", base_text="")
        self.check_cancelled()

    _augment_length = 0
    # Process Left and Right Separately: how many channel runs this pass has (1 without it) and which one is running
    channel_passes = 1
    channel_pass = 0
    channel_dual_mono = False       # a channel runs alone as dual mono right now
    is_split_channels = False
    input_is_song = True
    _split_noted = False
    _silent_noted = False
    _augmented_runs = 0

    def stereo_network(self) -> bool:
        """Whether the network takes a stereo mixture and gives stereo stems. A backend with mono
        networks says no for them (mdxc.py): they already hear each channel on its own, or make
        stereo from one channel (an upmixer)."""
        return True

    def split_channels_reason(self, mix) -> str:
        """Why Process Left and Right Separately does not run for this mixture ("" when it does)."""
        if not self.is_split_channels:
            return "off"
        if not self.augment.capability.channel_split:
            return f"the {self.process_method} backend does not take a channel on its own"
        if not self.stereo_network():
            return "the model is a mono or upmixing network, which already hears each channel on its own"
        mix = np.asarray(mix)
        if mix.ndim != 2 or mix.shape[0] != 2:
            return f"the mixture has the shape {mix.shape}, not two channels"
        if self.song_is_mono(mix):
            return "the song is mono (or its two channels are the same)"
        return ""

    def song_is_mono(self, mix) -> bool:
        """Whether the song of this file is mono (or its two channels are the same), decided once for
        every model of the file and kept on its ProcessData.

        A model's first run on the song itself decides from the mixture it gets. A mixture made from
        the song (the Pre-process Model's instrumental, the vocal splitter's Vocals, the De-mudder's
        extra runs) is never exactly mono even when the song is, because a stereo network gives two
        slightly different channels for a mono input. A run on one of those takes what an earlier run
        decided, or reads the song from its file when no run has (the models before it skipped the
        option for another reason, a mono network for one)."""
        data = self.process_data
        known = getattr(data, "song_is_mono", None)
        if known is None:
            if self.input_is_song and not self._augmented_runs:
                known = augment.is_dual_mono(mix)
            else:
                from uvr6.audio.io import prepare_mix

                try:
                    known = augment.is_dual_mono(prepare_mix(data.audio_file))
                except Exception:  # noqa: BLE001 (the file went away mid run: the mixture in hand decides)
                    log.warning("Process Left and Right Separately: the song could not be read again", exc_info=True)
                    known = augment.is_dual_mono(mix)
            try:
                data.song_is_mono = bool(known)
            except AttributeError:
                pass
        return bool(known)

    def augmented(self, mix, core):
        """Run ``core`` (mixture (channels, samples) -> stems (..., channels, samples)) through the
        augmentation engine: once as it is without TTA or BigShifts, else once per pass, averaged.

        With Process Left and Right Separately on, a stereo network and a stereo mixture, each channel
        goes through the engine alone as dual mono and the two results are put back together
        (augment.run_channels_apart). Every pass of the engine runs inside one channel, so a channel's
        result is exactly what a run of that channel alone as dual mono gives."""
        self._augment_length = int(np.asarray(mix).shape[-1])
        return self.channels_apart(mix, lambda: self.augment.run(mix, core),
                                   lambda dual: self.augment.run(dual, core, dual_mono=True))

    def channels_apart(self, mix, whole, run_one):
        """Process Left and Right Separately, or not, for this mixture (channels, samples): ``whole()``
        when it does not run (the Process Log says why, once), else ``run_one`` for each channel as
        dual mono, put back together by augment.run_channels_apart. ``augmented`` hands the engine's
        runs here, and the VR backend its own pipeline (VRSeparator.channel_stems)."""
        try:
            reason = self.split_channels_reason(mix)
        finally:
            self._augmented_runs += 1
        if reason:
            if reason != "off" and not self._split_noted:
                from uvr6.inference import process_log

                self._split_noted = True
                process_log.LOG.line(f"channels: Process Left and Right Separately is on, {self.model_basename} runs on "
                                     f"the whole mixture ({reason})")
            return whole()
        if not self._split_noted:
            from uvr6.inference import process_log

            self._split_noted = True
            self.write_to_console(tr(M.SPLIT_CHANNELS_TEXT), base_text="")
            process_log.LOG.line(f"channels: Process Left and Right Separately, {self.model_basename} runs on each "
                                 f"channel alone as dual mono, the mean of its two outputs kept for that channel")

        # a channel of digital silence beside one with sound is left out (augment.silent_channels):
        # the bar and the console count the channels that run
        silent = augment.silent_channels(mix)
        live = [channel for channel in range(2) if channel not in silent]
        if silent and not self._silent_noted:
            from uvr6.inference import process_log

            self._silent_noted = True
            process_log.LOG.line(f"channels: the {('left', 'right')[silent[0]]} channel is silent, {self.model_basename} "
                                 f"is not run on it and its side of every stem is silence")

        def on_channel(index: int) -> None:
            self.channel_pass = live.index(index)
            self.check_cancelled()

        self.channel_passes, self.channel_pass, self.channel_dual_mono = len(live), 0, True
        try:
            return augment.run_channels_apart(mix, run_one, on_channel=on_channel)
        finally:
            self.channel_passes, self.channel_pass, self.channel_dual_mono = 1, 0, False

    def load_cached_sources(self) -> None:
        if self.is_secondary_model and not self.is_pre_proc_model:
            self.write_to_console(M.INFERENCE_STEP_2_SEC_CACHED_MODOEL(self.process_method, self.model_basename))
        elif self.is_pre_proc_model:
            self.write_to_console(M.INFERENCE_STEP_2_PRE_CACHED_MODOEL(self.process_method, self.model_basename))
        else:
            self.write_to_console(tr(M.INFERENCE_STEP_2_PRIMARY_CACHED), "")

    def cache_source(self, secondary_sources) -> None:
        model_occurrences = self.list_all_models.count(self.model_basename)
        if model_occurrences > 1:
            self.cached_model_source_holder(self.process_method, secondary_sources, self.model_basename)

    def process_vocal_split_chain(self, sources: dict) -> None:
        from uvr6.inference.backends.chain_runner import process_chain_model

        master_inst_source = sources.get(c.INST_STEM, None)
        master_vocal_source = sources.get(c.VOCAL_STEM, None)

        conditions = [
            isinstance(master_vocal_source, np.ndarray),
            self.vocal_split_model,
            not self.is_ensemble_mode,
            not self.is_karaoke,
            not self.is_bv_model,
        ]
        if all(conditions):
            process_chain_model(
                self.vocal_split_model,
                self.process_data,
                vocal_stem_path=self.master_vocal_path,
                master_vocal_source=master_vocal_source,
                master_inst_source=master_inst_source,
            )

    # ------------------------------------------------------------------ pre-process model
    pre_proc_model = None
    pre_proc_kind = None

    def pre_proc_instrumental(self, pre_proc_model):
        """Step 1 of the Pre-process Model, as the Demucs backend takes it: the vocal model separates
        the song. Returns its instrumental as a (channels, samples) mix. The caller then runs its own
        model on it and calls ``process_iteration`` once more (the two steps the pipeline counts)."""
        from uvr6.audio.io import prepare_mix
        from uvr6.inference.backends.chain_runner import process_secondary_model

        self.write_to_console(tr(M.DONE), base_text="")
        mix_no_voc = process_secondary_model(pre_proc_model, self.process_data, is_pre_proc_model=True)
        inst_mix = prepare_mix(mix_no_voc[c.INST_STEM])
        self.input_is_song = False          # this model's next run takes the instrumental, not the song
        self.process_iteration()
        self.running_inference_console_write(is_no_write=True)
        self.progress_value = 0             # the bar of this step starts again (progress only)
        return inst_mix

    def pre_proc_complement(self, mix, primary):
        """The complement of an instrument taken from the instrumental (step 3 for an instrument
        model): the original song minus that instrument, so it still holds the vocals. ``mix`` and
        ``primary`` are (channels, samples). Spectral Inversion is respected. Returns (samples,
        channels), as the backends hand stems to ``final_process``."""
        primary = spec_utils.match_array_shapes(np.asarray(primary), mix)
        if self.is_invert_spec:
            return spec_utils.invert_stem(mix, primary)
        return mix.T - primary.T

    def write_pre_proc_inst_mixture(self, inst_mix, primary, samplerate, source=None) -> None:
        """Step 4, Save Instrumental Mixture: "<secondary stem> Instrumental", the chosen stem's
        complement without the vocals (Demucs' secondary_save with is_inst_mixture). ``source``
        (samples, channels) when the backend made it already (Combine Stems), else the Pre-process
        Model's instrumental minus ``primary`` (channels, samples)."""
        name = f"{self.secondary_stem} {c.INST_STEM}"
        path = os.path.join(self.export_path, f"{self.audio_file_base}_({name}).wav")
        if source is None:
            raw_mix = self.match_frequency_pitch(inst_mix)
            source = self.pre_proc_complement(raw_mix, primary)
        self.write_audio(path, source, samplerate, stem_name=name)

    def process_secondary_stem(self, stem_source, secondary_model_source=None, model_scale=None):
        if not self.is_secondary_model:
            if self.is_secondary_model_activated and isinstance(secondary_model_source, np.ndarray):
                secondary_model_scale = model_scale if model_scale else self.secondary_model_scale
                stem_source = spec_utils.average_dual_sources(stem_source, secondary_model_source, secondary_model_scale)
        return stem_source

    def final_process(self, stem_path, source, secondary_source, stem_name, samplerate):
        source = self.process_secondary_stem(source, secondary_source)
        self.write_audio(stem_path, source, samplerate, stem_name=stem_name)
        return {stem_name: source}

    # ------------------------------------------------------------------ writing stems
    def write_audio(self, stem_path: str, stem_source, samplerate, stem_name=None) -> None:
        finisher = self.process_data.output_finisher()
        finisher.save_format, finisher.mp3_bit_set, finisher.wav_subtype = self.save_format, self.mp3_bit_set, self.wav_type_set

        def save_audio_file(path: str, source, label: str = ""):
            # The finisher is the last stage: the output levels (if any), the WAV, the output format,
            # the record for the results. A model's stem inside an ensemble is intermediate: written as
            # it is for the merge, grouped under the model so the results player can tell it apart.
            # A destination that already exists is the finisher's policy's to settle (UVR5 appended
            # a time stamp; UVR6 asks, or keeps both), never silently overwritten.
            plain = getattr(self, "demud_plain", None)
            if plain is not None and label == stem_name == c.INST_STEM and is_not_ensemble \
                    and not self.is_vocal_split_model and not getattr(self, "is_pitch_change", False) \
                    and not self.is_secondary_model_activated and not self.is_secondary_model \
                    and not self.is_pre_proc_model:
                # the instrumental as it was before the De-mudder, for the switch in the results
                # player (same length and layout as the stem being written)
                self.demud_plain = None
                try:
                    before = np.asarray(plain).T
                    if before.shape == np.asarray(source).shape:
                        finisher.offer_alternate(stem_name, self.process_data.audio_file, before, samplerate,
                                                 "De-mudder off")
                except Exception as e:  # noqa: BLE001
                    log.debug("the instrumental before the De-mudder was not kept: %s", e)
            finisher.submit(path, source, samplerate, label=label or (stem_name or ""),
                            source_path=self.process_data.audio_file,
                            group="" if is_not_ensemble else self.model_basename, model_name=self.model_basename,
                            final=is_not_ensemble)

        def save_voc_split_instrumental(stem_name, stem_source, is_inst_invert=False):
            inst_stem_name = "Instrumental (With Lead Vocals)" if stem_name == c.LEAD_VOCAL_STEM else "Instrumental (With Backing Vocals)"
            inst_stem_path_name = c.LEAD_VOCAL_STEM_I if stem_name == c.LEAD_VOCAL_STEM else c.BV_VOCAL_STEM_I
            inst_stem_path = self.audio_file_base_voc_split(c.INST_STEM, inst_stem_path_name)
            stem_source = -stem_source if is_inst_invert else stem_source
            inst_stem_source = spec_utils.combine_arrarys([self.master_inst_source, stem_source], is_swap=True)
            save_with_message(inst_stem_path, inst_stem_name, inst_stem_source)

        def save_voc_split_vocal(stem_name, stem_source):
            voc_split_stem_name = c.LEAD_VOCAL_STEM_LABEL if stem_name == c.LEAD_VOCAL_STEM else c.BV_VOCAL_STEM_LABEL
            voc_split_stem_path = self.audio_file_base_voc_split(c.VOCAL_STEM, stem_name)
            save_with_message(voc_split_stem_path, voc_split_stem_name, stem_source)

        def save_with_message(stem_path, stem_name, stem_source):
            is_deverb = self.is_deverb_vocals and (
                self.deverb_vocal_opt == stem_name
                or (self.deverb_vocal_opt == "ALL"
                    and (stem_name == c.VOCAL_STEM or stem_name == c.LEAD_VOCAL_STEM_LABEL or stem_name == c.BV_VOCAL_STEM_LABEL)))

            self.write_to_console(M.SAVING_STEM_TEXT(stem_name))
            if is_deverb and is_not_ensemble:
                deverb_vocals(stem_path, stem_source, stem_name)
            save_audio_file(stem_path, stem_source, stem_name)
            self.write_to_console(tr(M.DONE), base_text="")

        def deverb_vocals(stem_path: str, stem_source, stem_name: str):
            from uvr6.inference.backends.vr import vr_denoiser

            self.write_to_console(tr(M.INFERENCE_STEP_DEVERBING), base_text="")
            stem_source_deverbed, stem_source_2 = vr_denoiser(stem_source, self.device, is_deverber=True,
                                                             model_path=self.DEVERBER_MODEL, model_cache=self.model_cache)
            save_audio_file(stem_path.replace(".wav", "_deverbed.wav"), stem_source_deverbed, f"{stem_name} (Deverbed)")
            save_audio_file(stem_path.replace(".wav", "_reverb_only.wav"), stem_source_2, f"{stem_name} (Reverb Only)")

        is_bv_model_lead = (self.is_bv_model_rebalenced and self.is_vocal_split_model and stem_name == c.LEAD_VOCAL_STEM)
        is_bv_rebalance_lead = (self.is_bv_model_rebalenced and self.is_vocal_split_model and stem_name == c.BV_VOCAL_STEM)
        is_no_vocal_save = self.is_inst_only_voc_splitter and (stem_name == c.VOCAL_STEM or stem_name == c.BV_VOCAL_STEM or stem_name == c.LEAD_VOCAL_STEM) or is_bv_model_lead
        is_not_ensemble = (not self.is_ensemble_mode or self.is_vocal_split_model)
        is_do_not_save_inst = (self.is_save_vocal_only and self.is_sec_bv_rebalance and stem_name == c.INST_STEM)

        if is_bv_rebalance_lead:
            master_voc_source = spec_utils.match_array_shapes(self.master_vocal_source, stem_source, is_swap=True)
            bv_rebalance_lead_source = stem_source - master_voc_source

        if not is_bv_model_lead and not is_do_not_save_inst:
            if self.is_vocal_split_model or not self.is_secondary_model:
                if self.is_vocal_split_model and not self.is_inst_only_voc_splitter:
                    save_voc_split_vocal(stem_name, stem_source)
                    if is_bv_rebalance_lead:
                        save_voc_split_vocal(c.LEAD_VOCAL_STEM, bv_rebalance_lead_source)
                else:
                    if not is_no_vocal_save:
                        save_with_message(stem_path, stem_name, stem_source)

                if self.is_save_inst_vocal_splitter and not self.is_save_vocal_only:
                    save_voc_split_instrumental(stem_name, stem_source)
                    if is_bv_rebalance_lead:
                        save_voc_split_instrumental(c.LEAD_VOCAL_STEM, bv_rebalance_lead_source, is_inst_invert=True)

                self.set_progress_bar(0.95)

        if stem_name == c.VOCAL_STEM:
            self.master_vocal_path = stem_path

    # ------------------------------------------------------------------ pitch helpers
    def pitch_fix(self, source, sr_pitched, org_mix):
        source = spec_utils.change_pitch_semitones(source, sr_pitched, semitone_shift=self.semitone_shift)[0]
        source = spec_utils.match_array_shapes(source, org_mix)
        return source

    def match_frequency_pitch(self, mix):
        source = mix
        if self.is_match_frequency_pitch and self.is_pitch_change:
            source, sr_pitched = spec_utils.change_pitch_semitones(mix, 44100, semitone_shift=-self.semitone_shift)
            source = self.pitch_fix(source, sr_pitched, mix)
        return source
