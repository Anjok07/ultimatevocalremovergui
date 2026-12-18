"""ModelData: one model plus the settings it will run with.

This is UVR5's ModelData with the Tk root removed. The attribute names are
unchanged because the separators read dozens of them. Construction order
and every rule are kept from UVR.py so the chain of secondary models, pre
process models and the vocal splitter resolves the same way.

Inputs:
    model_name       display name as shown in the UI, or an ensemble tag
                     ("MDX-Net: UVR-MDX-NET Inst HQ 5") when process_method
                     is ENSEMBLE_MODE
    settings         uvr6.settings.Settings
    ctx              JobContext (registry, metadata, ensemble state, labels)
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from uvr6 import constants as c
from uvr6.archs.vr_network.model_param_init import ModelParameters
from uvr6.inference import device as devices
from uvr6.inference import preproc
from uvr6.inference import variants
from uvr6.inference.context import JobContext
from uvr6.models.metadata import config_file_problem, load_yaml_config
from uvr6.settings import Settings

log = logging.getLogger(__name__)


def demucs_package_file(model_path, bag) -> str | None:
    """The Demucs file that holds a model's stem names: the file itself for a single package, the
    first model of a yaml bag otherwise (the bag lists signatures, the release files are named
    signature-checksum.th beside it). None when there is none."""
    path = Path(str(model_path or ""))
    suffix = path.suffix.lower()
    if suffix == ".th":
        return str(path)
    if suffix not in (".yaml", ".yml") or not isinstance(bag, dict):
        return None
    names = bag.get("models")
    if not isinstance(names, list) or not names:
        return None
    signature = str(names[0])
    if not signature or not all(ch.isalnum() or ch in "_-" for ch in signature):
        return None
    exact = path.with_name(f"{signature}.th")
    if exact.is_file():
        return str(exact)
    found = sorted(path.parent.glob(f"{signature}-*.th"))
    return str(found[0]) if found else None


class ModelData:
    def __init__(self, model_name: str, settings: Settings, ctx: JobContext,
                 selected_process_method: str = c.ENSEMBLE_MODE,
                 is_secondary_model: bool = False,
                 primary_model_primary_stem: str | None = None,
                 is_primary_model_primary_stem_only: bool = False,
                 is_primary_model_secondary_stem_only: bool = False,
                 is_pre_proc_model: bool = False,
                 is_dry_check: bool = False,
                 is_change_def: bool = False,
                 is_get_hash_dir_only: bool = False,
                 is_vocal_split_model: bool = False,
                 is_model_install: bool = False):
        from uvr6.inference import chain  # avoids an import cycle, chain builds ModelData

        self.settings = settings
        self.ctx = ctx
        paths = ctx.paths
        device_set = str(settings.device_set)

        self.DENOISER_MODEL = str(paths.denoiser_model_path)
        self.DEVERBER_MODEL = str(paths.deverber_model_path)
        self.is_deverb_vocals = settings.is_deverb_vocals if paths.deverber_model_path.is_file() else False
        self.deverb_vocal_opt = c.DEVERB_MAPPER[settings.deverb_vocal_opt]
        self.is_denoise_model = settings.denoise_option == c.DENOISE_M and paths.denoiser_model_path.is_file()
        self.is_gpu_conversion = 0 if settings.is_gpu_conversion else -1
        self.is_normalization = settings.is_normalization
        self.is_use_directml = True if devices.is_directml_only() else settings.is_use_directml
        self.is_primary_stem_only = settings.is_primary_stem_only
        self.is_secondary_stem_only = settings.is_secondary_stem_only
        self.is_denoise = settings.denoise_option != c.DENOISE_NONE
        # test time augmentation and shift averaging for every architecture
        # (uvr6.inference.augment); the VR architecture keeps its own TTA
        self.is_tta = bool(settings.is_tta)
        self.shift_averaging = str(settings.get("shift_averaging", "Standard") or "Standard")
        self.bigshifts_passes = settings.get("bigshifts_passes", 3)
        self.bigshifts_step = settings.get("bigshifts_step", 1.0)
        # Process Left and Right Separately: each channel through a stereo network alone (backends/base.py)
        self.is_split_channels = bool(settings.get("is_split_channels", False))
        self.is_force_mdx_c_seg_def = settings.is_mdx_c_seg_def
        self.is_use_torch_inference_mode = settings.is_use_torch_inference_mode
        self.is_use_onnx_runtime = settings.is_use_onnx_runtime
        self.mdx_batch_size = 1 if settings.mdx_batch_size == c.DEF_OPT else int(settings.mdx_batch_size)
        self.mdxnet_stem_select = settings.mdx_stems
        self.overlap = float(settings.overlap) if settings.overlap != c.DEFAULT else 0.25
        self.overlap_mdx = float(settings.overlap_mdx) if settings.overlap_mdx != c.DEFAULT else settings.overlap_mdx
        self.overlap_mdx23 = int(float(settings.overlap_mdx23))
        self.semitone_shift = float(settings.semitone_shift)
        self.is_pitch_change = self.semitone_shift != 0
        self.is_match_frequency_pitch = settings.is_match_frequency_pitch
        self.is_demud = settings.is_demud
        self.demudder_method = settings.demudder_method
        self.is_mdx_ckpt = False
        self.is_mdx_c = False
        self.is_mdx_combine_stems = settings.is_mdx23_combine_stems
        self.mdx_c_configs = None
        self.config_problem = ""      # why the config's numbers were refused (models.metadata.config_problem)
        self.mdx_model_stems: list = []
        self.mdx_dim_f_set = None
        self.mdx_dim_t_set = None
        self.mdx_stem_count = 1
        self.compensate = None
        self.mdx_n_fft_scale_set = None
        self.wav_type_set = settings_wav_subtype(settings)
        self.device_set = device_set.split(":")[-1].strip() if ":" in device_set else device_set
        self.mp3_bit_set = settings.mp3_bit_set
        self.save_format = settings.save_format
        self.is_invert_spec = settings.is_invert_spec
        self.is_mixer_mode = False
        self.demucs_stems = settings.demucs_stems
        self.is_demucs_combine_stems = settings.is_demucs_combine_stems
        self.demucs_source_list: list = []
        self.demucs_source_map: dict = {}
        self.demucs_stem_count = 0
        self.is_custom_demucs = False
        self.mixer_path = str(paths.mdx_mixer_path)
        self.model_name = model_name
        self.process_method = selected_process_method
        self.model_status = model_name not in (c.CHOOSE_MODEL, c.NO_MODEL)
        self.primary_stem = None
        self.secondary_stem = None
        self.primary_stem_native = None
        self.is_ensemble_mode = False
        self.ensemble_primary_stem = None
        self.ensemble_secondary_stem = None
        self.primary_model_primary_stem = primary_model_primary_stem
        self.is_secondary_model = True if is_vocal_split_model else is_secondary_model
        self.secondary_model = None
        self.secondary_model_scale = None
        self.demucs_4_stem_added_count = 0
        self.is_demucs_4_stem_secondaries = False
        self.is_4_stem_ensemble = False
        self.pre_proc_model = None
        self.pre_proc_kind = None        # uvr6.inference.preproc: how the Pre-process Model would serve it
        self.pre_proc_choice = "Automatic"   # the user's choice for this model (uvr6.models.preproc_choice)
        self.pre_proc_skip = None        # why the Pre-process Model does not serve it (preproc.SKIP_*)
        self.pre_proc_model_activated = False
        self.is_pre_proc_model = is_pre_proc_model
        self.is_dry_check = is_dry_check
        self.model_samplerate = 44100
        self.model_capacity = 32, 128
        self.is_vr_51_model = False
        self.is_demucs_pre_proc_model_inst_mix = False
        self.secondary_model_4_stem: list = []
        self.secondary_model_4_stem_scale: list = []
        self.secondary_model_4_stem_names: list = []
        self.secondary_model_4_stem_model_names_list: list = []
        self.all_models: list = []
        self.is_multi_stem_ensemble = False
        self.is_karaoke = False
        self.is_bv_model = False
        self.bv_model_rebalance = 0
        self.is_sec_bv_rebalance = False
        self.is_change_def = is_change_def
        self.model_hash_dir = None
        self.model_hash = None
        self.model_path = ""
        self.model_data = None
        self.vr_model_param = None
        self.demucs_version = c.DEMUCS_V4
        self.is_get_hash_dir_only = is_get_hash_dir_only
        self.is_secondary_model_activated = False
        self.vocal_split_model = None
        self.is_vocal_split_model = is_vocal_split_model
        self.is_vocal_split_model_activated = False
        self.is_save_inst_vocal_splitter = settings.is_save_inst_set_vocal_splitter
        self.is_inst_only_voc_splitter = chain.check_only_selection_stem(settings, ctx, c.INST_STEM_ONLY)
        self.is_save_vocal_only = chain.check_only_selection_stem(settings, ctx, c.IS_SAVE_VOC_ONLY)
        self.is_roformer = False
        self.is_target_instrument = False
        self.mdx_model_type = None
        self.model_sample_rate = None
        self.stem_spec = None            # uvr6.inference.variants.StemSpec of a yaml model
        self.channel_spec = None         # uvr6.inference.variants.ChannelSpec of a yaml model
        self.is_model_install = is_model_install
        self.is_direct_ml_compatible = True
        self.is_mps_compatible = True
        self.is_calculate_comp = settings.compensate == c.CALCULATE_SELECT
        self.model_and_process_tag = model_name

        if selected_process_method == c.ENSEMBLE_MODE:
            self.process_method, _, self.model_name = model_name.partition(c.ENSEMBLE_PARTITION)
            self.model_and_process_tag = model_name
            self.ensemble_primary_stem, self.ensemble_secondary_stem = ctx.ensemble.primary_stem, ctx.ensemble.secondary_stem

            is_not_secondary_or_pre_proc = not is_secondary_model and not is_pre_proc_model
            self.is_ensemble_mode = is_not_secondary_or_pre_proc

            if ctx.ensemble.main_stem == c.FOUR_STEM_ENSEMBLE:
                self.is_4_stem_ensemble = self.is_ensemble_mode
            elif ctx.ensemble.main_stem == c.MULTI_STEM_ENSEMBLE and ctx.process_method == c.ENSEMBLE_MODE:
                self.is_multi_stem_ensemble = True

            is_not_vocal_stem = self.ensemble_primary_stem != c.VOCAL_STEM
            self.pre_proc_model_activated = settings.is_demucs_pre_proc_model_activate if is_not_vocal_stem else False

        if self.process_method == c.VR_ARCH_TYPE:
            self.is_secondary_model_activated = settings.vr_is_secondary_model_activate if not is_secondary_model else False
            self.aggression_setting = float(int(settings.aggression_setting) / 100)
            self.is_tta = settings.is_tta
            self.is_post_process = settings.is_post_process
            self.window_size = int(settings.window_size)
            self.batch_size = 1 if settings.batch_size == c.DEF_OPT else int(settings.batch_size)
            self.crop_size = int(settings.crop_size)
            self.is_high_end_process = "mirroring" if settings.is_high_end_process else "None"
            self.post_process_threshold = float(settings.post_process_threshold)
            self.model_capacity = 32, 128
            self.get_vr_model_path()
            self.get_model_hash()
            if self.model_hash:
                self.model_hash_dir = str(ctx.metadata.override_path(c.VR_ARCH_TYPE, self.model_hash))
                if is_change_def:
                    settings_ = self.get_model_data(c.VR_ARCH_TYPE, is_grab_data_only=True)
                    self.model_data = self.change_model_data(settings=settings_)
                else:
                    self.model_data = self.get_model_data(c.VR_ARCH_TYPE)

                if self.model_data:
                    # a bare file name, whatever the table or the settings file says (never a path)
                    from uvr6.models.metadata import config_file_name

                    vr_model_param = paths.vr_modelparams_dir / f"{config_file_name(self.model_data['vr_model_param'])}.json"
                    self.primary_stem = self.model_data["primary_stem"]
                    self.secondary_stem = c.secondary_stem(self.primary_stem)
                    self.vr_model_param = ModelParameters(str(vr_model_param))
                    self.model_samplerate = self.vr_model_param.param["sr"]
                    if str(self.model_data.get("vr_version", "")) == "6" and self.model_data.get("vr6_sample_rate"):
                        # a v6 model listens at its own rate (Model Settings), not the parameter file's
                        try:
                            self.model_samplerate = int(self.model_data["vr6_sample_rate"])
                        except (TypeError, ValueError):
                            pass
                    self.primary_stem_native = self.primary_stem
                    if "nout" in self.model_data and "nout_lstm" in self.model_data:
                        self.model_capacity = self.model_data["nout"], self.model_data["nout_lstm"]
                        self.is_vr_51_model = True
                    self.check_if_karaokee_model()
                else:
                    self.model_status = False

        if self.process_method == c.MDX_ARCH_TYPE:
            self.is_secondary_model_activated = settings.mdx_is_secondary_model_activate if not is_secondary_model else False
            self.margin = int(settings.margin)
            self.chunks = 0
            self.mdx_segment_size = c.DEF_OPT if settings.mdx_segment_size == c.DEF_OPT else int(settings.mdx_segment_size)
            self.get_mdx_model_path()
            self.get_model_hash()

            if self.model_hash:
                self.model_hash_dir = str(ctx.metadata.override_path(c.MDX_ARCH_TYPE, self.model_hash))
                if is_change_def:
                    settings_ = self.get_model_data(c.MDX_ARCH_TYPE, is_grab_data_only=True)
                    self.model_data = self.change_model_data(settings=settings_)
                else:
                    self.model_data = self.get_model_data(c.MDX_ARCH_TYPE)
                if self.model_data:
                    if "is_roformer" in self.model_data:
                        self.is_roformer = self.model_data["is_roformer"]
                    if "is_karaoke" in self.model_data:
                        self.check_if_karaokee_model()
                    if "model_type" in self.model_data:
                        self.mdx_model_type = self.model_data["model_type"]
                    # the rate the model was trained at, when its table entry states one (see
                    # variants.model_inference_spec)
                    self.model_sample_rate = self.model_data.get("sample_rate")

                    if "config_yaml" in self.model_data:
                        # a community variant answers to its family's device rules (SCNet (masked) is an SCNet)
                        type_family = variants.family_of_kind(self.mdx_model_type)
                        if self.mdx_model_type in [c.SCNET_MODEL_TYPE, c.BANDIT_2_MODEL_TYPE, c.BANDIT_MODEL_TYPE] or type_family in ("SCNet", "Bandit", "Bandit v2"):
                            if self.is_use_directml and self.is_gpu_conversion >= 0:
                                self.is_gpu_conversion = -1
                                self.is_direct_ml_compatible = False
                        if self.mdx_model_type in [c.BANDIT_2_MODEL_TYPE, c.BANDIT_MODEL_TYPE] or type_family in ("Bandit", "Bandit v2"):
                            if devices.mps_available() and self.is_gpu_conversion >= 0:
                                self.is_gpu_conversion = -1
                                self.is_mps_compatible = False

                        self.is_mdx_c = True
                        config_path = ctx.metadata.mdx_c_config_path(self.model_data["config_yaml"])
                        if self.mdx_model_type == "DeFormer" and self.model_path and not os.path.isfile(config_path):
                            # its config is inside the file: the yaml UVR wrote at install is written again
                            from uvr6.archs.variants.deformer import ensure_config

                            ensure_config(self.model_path, config_path)
                        config = load_yaml_config(config_path)

                        if config:
                            self.mdx_c_configs = config
                            # MSST's lower case stem names become UVR's names (the user's
                            # yaml is not touched), then what the config says about outputs and channels
                            variants.canonical_training(config)
                            self.stem_spec = variants.stem_spec(config)
                            self.channel_spec = variants.channel_spec(config)
                            if self.stem_spec.upmix:
                                # an upmixer (mono in, left and right out): one stereo result, no pair
                                self.mdx_model_stems = [variants.UPMIX_STEM]
                                self.mdx_stem_count = 1
                                self.primary_stem = variants.UPMIX_STEM
                                self.is_primary_stem_only = True
                                self.is_secondary_stem_only = False
                                self.primary_stem_native = self.primary_stem
                            elif self.mdx_c_configs.training.target_instrument:
                                self.is_target_instrument = True
                                target = self.mdx_c_configs.training.target_instrument
                                self.mdx_model_stems = [target]
                                self.primary_stem = target

                                if (self.is_roformer or self.mdx_model_type != c.MDX23C_MODEL_TYPE) and target == c.VOCAL_STEM and self.is_ensemble_mode:
                                    self.mdxnet_stem_select = self.ensemble_primary_stem
                                if (self.is_roformer or self.mdx_model_type != c.MDX23C_MODEL_TYPE) and target == c.INST_STEM and self.is_ensemble_mode:
                                    self.mdxnet_stem_select = self.ensemble_primary_stem

                                all_instruments = list(self.mdx_c_configs.training.instruments)
                                if c.VOCAL_STEM not in all_instruments and c.INST_STEM not in all_instruments:
                                    self.is_karaoke = False
                            else:
                                self.mdx_model_stems = self.mdx_c_configs.training.instruments
                                self.mdx_stem_count = len(self.mdx_model_stems)
                                if self.mdx_stem_count == 2:
                                    self.primary_stem = self.mdx_model_stems[0]
                                else:
                                    # a stem this model does not have (left from a two stem
                                    # model's choice or from a preset) becomes All Stems, as the
                                    # panel shows
                                    if self.mdxnet_stem_select not in (c.ALL_STEMS, *self.mdx_model_stems):
                                        self.mdxnet_stem_select = c.ALL_STEMS
                                    self.primary_stem = self.mdxnet_stem_select
                                if self.is_ensemble_mode:
                                    self.mdxnet_stem_select = self.ensemble_primary_stem

                            self.primary_stem_native = self.primary_stem
                        else:
                            self.model_status = False
                            # the run's error says why, so it reaches the Error Log and not only the log file
                            self.config_problem = config_file_problem(config_path)
                    else:
                        self.compensate = (self.model_data["compensate"]
                                           if settings.compensate == c.AUTO_SELECT or self.is_calculate_comp
                                           else float(settings.compensate))
                        self.mdx_dim_f_set = self.model_data["mdx_dim_f_set"]
                        self.mdx_dim_t_set = self.model_data["mdx_dim_t_set"]
                        self.mdx_n_fft_scale_set = self.model_data["mdx_n_fft_scale_set"]
                        self.primary_stem = self.model_data["primary_stem"]
                        self.primary_stem_native = self.model_data["primary_stem"]

                    self.secondary_stem = c.secondary_stem(self.primary_stem)
                    # a two output model names its own second stem (Drums / Other); UVR5's complement
                    # stays for the Vocals / Instrumental pairs, so nothing changes for those
                    if self.stem_spec is not None and not self.is_ensemble_mode:
                        own = self.stem_spec.secondary_of(self.primary_stem)
                        if own:
                            self.secondary_stem = own
                else:
                    self.model_status = False

        if self.process_method == c.DEMUCS_ARCH_TYPE:
            self.is_secondary_model_activated = settings.demucs_is_secondary_model_activate if not is_secondary_model else False
            if not self.is_ensemble_mode:
                self.pre_proc_model_activated = (settings.is_demucs_pre_proc_model_activate
                                                 if settings.demucs_stems not in [c.VOCAL_STEM, c.INST_STEM] else False)
            self.margin_demucs = int(settings.margin_demucs)
            self.chunks_demucs = 0
            self.shifts = int(settings.shifts)
            self.is_split_mode = settings.is_split_mode
            self.segment = settings.segment
            self.is_chunk_demucs = settings.is_chunk_demucs
            self.is_primary_stem_only = settings.is_primary_stem_only if self.is_ensemble_mode else settings.is_primary_stem_only_Demucs
            self.is_secondary_stem_only = settings.is_secondary_stem_only if self.is_ensemble_mode else settings.is_secondary_stem_only_Demucs
            self.get_demucs_model_data()
            self.get_demucs_model_path()

        if self.model_status and self.model_path:
            self.model_basename = os.path.splitext(os.path.basename(self.model_path))[0]
        else:
            self.model_basename = None

        self.pre_proc_model_activated = self.pre_proc_model_activated if not self.is_secondary_model else False

        self.is_primary_model_primary_stem_only = is_primary_model_primary_stem_only
        self.is_primary_model_secondary_stem_only = is_primary_model_secondary_stem_only

        is_secondary_activated_and_status = self.is_secondary_model_activated and self.model_status
        is_demucs = self.process_method == c.DEMUCS_ARCH_TYPE
        is_all_stems = settings.demucs_stems == c.ALL_STEMS
        is_valid_ensemble = not self.is_ensemble_mode and is_all_stems and is_demucs
        is_multi_stem_ensemble_demucs = self.is_multi_stem_ensemble and is_demucs

        if is_secondary_activated_and_status:
            if is_valid_ensemble or self.is_4_stem_ensemble or is_multi_stem_ensemble_demucs:
                for key in c.DEMUCS_4_SOURCE_LIST:
                    self.secondary_model_data(key)
                    self.secondary_model_4_stem.append(self.secondary_model)
                    self.secondary_model_4_stem_scale.append(self.secondary_model_scale)
                    self.secondary_model_4_stem_names.append(key)

                self.demucs_4_stem_added_count = sum(i is not None for i in self.secondary_model_4_stem)
                self.is_secondary_model_activated = any(i is not None for i in self.secondary_model_4_stem)
                self.demucs_4_stem_added_count -= 1 if self.is_secondary_model_activated else 0

                if self.is_secondary_model_activated:
                    self.secondary_model_4_stem_model_names_list = [i.model_basename if i is not None else None for i in self.secondary_model_4_stem]
                    self.is_demucs_4_stem_secondaries = True
            else:
                primary_stem = self.ensemble_primary_stem if self.is_ensemble_mode and is_demucs else self.primary_stem
                self.secondary_model_data(primary_stem)

        if self.process_method == c.DEMUCS_ARCH_TYPE and not is_secondary_model:
            if self.pre_proc_model_activated and c.VOCAL_STEM not in self.demucs_source_map:
                # the Pre-process Model takes the vocals out first: a model without a Vocals stem
                # (a drum splitter) has nothing to give them back to
                self.pre_proc_model_activated = False
            if self.demucs_stem_count >= 3 and self.pre_proc_model_activated:
                self.pre_proc_model = chain.determine_demucs_pre_proc_model(settings, ctx, self.primary_stem)
                self.pre_proc_model_activated = True if self.pre_proc_model else False
                self.is_demucs_pre_proc_model_inst_mix = settings.is_demucs_pre_proc_model_inst_mix if self.pre_proc_model else False

        # The Pre-process Model also serves the MDX23C family, MDX-Net and VR models
        # that uvr6.inference.preproc.pre_proc_kind accepts (multi-stem models, instrument models),
        # the way it serves Demucs. The same settings. For a multi-stem model the same rule for the
        # stem as Demucs: never when the chosen stem is Vocals or Instrumental. An instrument model
        # has no stem to choose. With the option off nothing here runs.
        # The user's choice per model (Automatic, Always, Never: uvr6.models.preproc_choice, set where
        # the alias is set) is read only while the option is on, and decides which models it serves.
        is_main_for_pre_proc = (self.process_method in (c.MDX_ARCH_TYPE, c.VR_ARCH_TYPE) and not is_secondary_model
                                and not is_pre_proc_model and not is_vocal_split_model and self.model_status)
        if is_main_for_pre_proc and settings.is_demucs_pre_proc_model_activate:
            from uvr6.models import preproc_choice

            self.pre_proc_choice = preproc_choice.get(ctx.paths, self.process_method, preproc_choice.model_key(self.model_path))
            self.pre_proc_kind, self.pre_proc_skip = preproc.resolve_kind(self, self.pre_proc_choice)
        else:
            self.pre_proc_kind = preproc.pre_proc_kind(self) if self.model_status else None
        if is_main_for_pre_proc and self.pre_proc_kind is not None:
            if not self.is_ensemble_mode:
                if self.pre_proc_kind == preproc.INSTRUMENT:
                    self.pre_proc_model_activated = settings.is_demucs_pre_proc_model_activate
                else:
                    self.pre_proc_model_activated = (settings.is_demucs_pre_proc_model_activate
                                                     if self.mdxnet_stem_select not in [c.VOCAL_STEM, c.INST_STEM] else False)
            if self.pre_proc_model_activated:
                self.pre_proc_model = chain.determine_demucs_pre_proc_model(settings, ctx, self.primary_stem)
                self.pre_proc_model_activated = True if self.pre_proc_model else False
                self.is_demucs_pre_proc_model_inst_mix = settings.is_demucs_pre_proc_model_inst_mix if self.pre_proc_model else False

        if self.is_vocal_split_model and self.model_status:
            self.is_secondary_model_activated = False
            if self.is_bv_model:
                primary = c.BV_VOCAL_STEM if self.primary_stem_native == c.VOCAL_STEM else c.LEAD_VOCAL_STEM
            else:
                primary = c.LEAD_VOCAL_STEM if self.primary_stem_native == c.VOCAL_STEM else c.BV_VOCAL_STEM
            self.primary_stem, self.secondary_stem = primary, c.secondary_stem(primary)

        self.vocal_splitter_model_data()

    @property
    def is_stereo_network(self) -> bool:
        """Whether the network takes a stereo mixture and gives stereo stems, so Process Left and Right
        Separately can run for it: not a mono network (it already hears each channel on its own) and
        not an upmixer (it makes stereo from one channel). The window hides the option for the others,
        and the MDXC backend skips them (MDXCSeparator.stereo_network)."""
        channels, stems = self.channel_spec, self.stem_spec
        return not ((channels is not None and channels.mono) or (stems is not None and stems.upmix))

    # ------------------------------------------------------------------ chain
    def is_pre_proc_capable(self) -> bool:
        """Whether the Pre-process Model can serve this model (the rule is
        uvr6.inference.preproc.pre_proc_kind)."""
        return preproc.pre_proc_kind(self) is not None

    def vocal_splitter_model_data(self) -> None:
        from uvr6.inference import chain

        if not self.is_secondary_model and self.model_status:
            self.vocal_split_model = chain.determine_vocal_split_model(self.settings, self.ctx)
            self.is_vocal_split_model_activated = True if self.vocal_split_model else False
            if self.vocal_split_model and self.vocal_split_model.bv_model_rebalance:
                self.is_sec_bv_rebalance = True

    def secondary_model_data(self, primary_stem: str) -> None:
        from uvr6.inference import chain

        secondary_model, scale = chain.determine_secondary_model(
            self.settings, self.ctx, self.process_method, primary_stem,
            self.is_primary_stem_only, self.is_secondary_stem_only,
        )
        self.secondary_model = secondary_model
        self.secondary_model_scale = scale
        self.is_secondary_model_activated = False if not self.secondary_model else True
        if self.secondary_model:
            self.is_secondary_model_activated = self.secondary_model.model_basename != self.model_basename

    def check_if_karaokee_model(self) -> None:
        if c.IS_KARAOKEE in self.model_data:
            self.is_karaoke = self.model_data[c.IS_KARAOKEE]
        if c.IS_BV_MODEL in self.model_data:
            self.is_bv_model = self.model_data[c.IS_BV_MODEL]
        if c.IS_BV_MODEL_REBAL in self.model_data and self.is_bv_model:
            self.bv_model_rebalance = self.model_data[c.IS_BV_MODEL_REBAL]

    # ------------------------------------------------------------------ paths
    def get_vr_model_path(self) -> None:
        self.model_path = str(self.ctx.registry.resolve_path(c.VR_ARCH_TYPE, self.model_name))

    def get_mdx_model_path(self) -> None:
        if self.model_name.endswith(c.CKPT):
            self.is_mdx_ckpt = True
        self.model_path = str(self.ctx.registry.resolve_path(c.MDX_ARCH_TYPE, self.model_name))
        if self.model_path.endswith(c.CKPT):
            self.is_mdx_ckpt = True
        self.mixer_path = str(self.ctx.paths.mdx_mixer_path)

    def get_demucs_model_path(self) -> None:
        self.model_path = str(self.ctx.registry.resolve_path(c.DEMUCS_ARCH_TYPE, self.model_name))
        if not os.path.isfile(self.model_path):
            # not installed: left out with a note as a secondary model, refused up front as a main
            # model, as VR and MDX-Net models are (get_model_hash)
            self.model_status = False
            return
        is_yaml = self.model_path.lower().endswith((".yaml", ".yml"))      # a single package is not read as text
        demucs_model_data = load_yaml_config(self.model_path, is_get_dict=True) if is_yaml else None

        if demucs_model_data:
            if c.STEMS_KEY in demucs_model_data and demucs_model_data[c.STEMS_KEY]:
                self.demucs_source_list = [word.capitalize() for word in demucs_model_data[c.STEMS_KEY]]
                self.demucs_source_map = {word: index for index, word in enumerate(sorted(self.demucs_source_list))}
                self.demucs_stem_count = len(self.demucs_source_list)
                self.is_custom_demucs = True
                self.is_secondary_model_activated = False
                self.pre_proc_model_activated = False
            if c.VERSION_KEY in demucs_model_data:
                version = demucs_model_data[c.VERSION_KEY]
                self.demucs_version = version if version in c.VERSION_LIST_DEMUCS else self.demucs_version

        if (not self.is_custom_demucs and c.DEMUCS_UVR_MODEL not in self.model_name
                and self.demucs_version not in (c.DEMUCS_V1, c.DEMUCS_V2)):
            self._demucs_stems_from_file(demucs_model_data)

    def _demucs_stems_from_file(self, bag) -> None:
        """The stems a Demucs v3/v4 model names in its own file, any number of them. UVR5 knew
        three lists by the model's name (2, 4 and 6 stems), so a model with stems of its own
        (DrumSep's kick, snare, cymbals and toms) was shown and written under the four standard
        names (issue 2485 was htdemucs_6s shown with four). For the standard models the file
        gives the same list, rows and order as before."""
        from uvr6.inference.checkpoint import read_demucs_sources
        package = demucs_package_file(self.model_path, bag)
        sources = read_demucs_sources(package) if package else None
        if not sources or len(sources) < 3:
            return
        self.demucs_source_list = list(sources)
        self.demucs_source_map = c.demucs_output_map(sources)
        self.demucs_stem_count = len(sources)
        if not self.is_ensemble_mode and self.demucs_stems not in (c.ALL_STEMS, *self.demucs_source_map):
            # a stem left from another model's choice becomes All Stems, as the panel shows
            self.demucs_stems = c.ALL_STEMS
            self.primary_stem = c.PRIMARY_STEM
            self.secondary_stem = c.secondary_stem(self.primary_stem)

    def get_demucs_model_data(self) -> None:
        self.demucs_version = self.ctx.registry.demucs_version_from_name(self.model_name)

        if c.DEMUCS_UVR_MODEL in self.model_name:
            self.demucs_source_list, self.demucs_source_map, self.demucs_stem_count = c.DEMUCS_2_SOURCE, c.DEMUCS_2_SOURCE_MAPPER, 2
        elif c.DEMUCS_6_STEM_MODEL in self.model_name and not self.is_custom_demucs:
            # htdemucs_6s by its name when its file cannot be read (UVR5's rule, issue 2485)
            self.demucs_source_list, self.demucs_source_map, self.demucs_stem_count = c.DEMUCS_6_SOURCE, c.DEMUCS_6_SOURCE_MAPPER, 6
        elif not self.is_custom_demucs:
            self.demucs_source_list, self.demucs_source_map, self.demucs_stem_count = c.DEMUCS_4_SOURCE, c.DEMUCS_4_SOURCE_MAPPER, 4

        if not self.is_ensemble_mode:
            self.primary_stem = c.PRIMARY_STEM if self.demucs_stems == c.ALL_STEMS else self.demucs_stems
            self.secondary_stem = c.secondary_stem(self.primary_stem)

    # ------------------------------------------------------------------ metadata
    def get_model_data(self, arch: str, is_grab_data_only: bool = False):
        found = self.ctx.metadata.lookup(arch, self.model_hash)
        if found is not None:
            return found
        if is_grab_data_only:
            return None
        return self.get_model_data_from_popup()

    def change_model_data(self, settings=None):
        if self.is_get_hash_dir_only:
            return None
        return self.get_model_data_from_popup(found_settings=settings)

    def get_model_data_from_popup(self, found_settings=None):
        """UVR5 opened the "define this model" dialog here. UVR6 asks the
        context's resolver, which the UI implements with that dialog."""
        if self.is_dry_check or self.ctx.param_resolver is None:
            return None
        params = self.ctx.param_resolver(self.process_method, self.model_hash, self.model_path, found_settings)
        return params or None

    def get_model_hash(self) -> None:
        self.model_hash = None
        if not os.path.isfile(self.model_path):
            self.model_status = False
            return
        self.model_hash = self.ctx.registry.hash_of(self.model_path)

    # ------------------------------------------------------------------ helpers
    @property
    def display_name(self) -> str:
        return self.model_name

    def __repr__(self) -> str:
        return f"ModelData({self.process_method!r}, {self.model_name!r}, status={self.model_status})"


def settings_wav_subtype(settings: Settings) -> str:
    """UVR5 process_check_wav_type."""
    wav_type = settings.wav_type_set
    if wav_type == "32-bit Float":
        return "FLOAT"
    if wav_type == "64-bit Float":
        return "FLOAT" if settings.save_format != c.WAV else "DOUBLE"
    return wav_type
