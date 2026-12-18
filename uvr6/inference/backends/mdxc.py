"""Backend for the yaml configured models (UVR5 separate.SeperateMDXC):
MDX23C, BS-Roformer, Mel-Band Roformer, SCNet, Bandit v1 and Bandit v2.

One chunked loop with fade windows serves all of them. The network is
built from config.model (or config.kwargs for Bandit v2) and the
checkpoint is a plain state dict.
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn
from ml_collections import ConfigDict

from uvr6 import constants as c
from uvr6.audio import spec_utils
from uvr6.audio.io import prepare_mix
from uvr6.inference import messages as M
from uvr6.translate import tr
from uvr6.inference import timing
from uvr6.inference.backends.base import Separator
from uvr6.inference.backends.chain_runner import process_secondary_model
from uvr6.inference.backends.vr import vr_denoiser
from uvr6.inference import preproc, variants
from uvr6.inference.checkpoint import load_checkpoint


def build_mdxc_model(mdx_model_type: str | None, is_roformer: bool, config: ConfigDict, device) -> nn.Module:
    """Instantiate the right network for a config (UVR5 SeperateMDXC.demix)."""
    if mdx_model_type == c.BSRO_MODEL_TYPE:
        from uvr6.archs.roformer.bs_roformer import BSRoformer

        return BSRoformer(**variants.network_kwargs(BSRoformer, config.model))
    if mdx_model_type in (c.BSRO_NEW_MODEL_TYPE, c.BSRO_NEW_MODEL_TYPE_):
        from uvr6.archs.roformer.bs_roformer_new import BSRoformer as BSRoformerNew

        return BSRoformerNew(**variants.network_kwargs(BSRoformerNew, config.model))
    if mdx_model_type == c.MELRO_MODEL_TYPE:
        from uvr6.archs.roformer.mel_band_roformer import MelBandRoformer

        return MelBandRoformer(**variants.network_kwargs(MelBandRoformer, config.model))
    if mdx_model_type in (c.MELRO_NEW_MODEL_TYPE, c.MELRO_NEW_MODEL_TYPE_):
        from uvr6.archs.roformer.mel_band_roformer_new import MelBandRoformer as MelBandRoformerNew

        return MelBandRoformerNew(**variants.network_kwargs(MelBandRoformerNew, config.model))
    if mdx_model_type == c.SCNET_MODEL_TYPE:
        from uvr6.archs.scnet.scnet import SCNet

        return SCNet(**config.model)
    if mdx_model_type == c.BANDIT_MODEL_TYPE:
        from uvr6.archs.bandit import MultiMaskMultiSourceBandSplitRNNSimple

        return MultiMaskMultiSourceBandSplitRNNSimple(**config.model)
    if mdx_model_type in (c.BANDIT_2_MODEL_TYPE, c.BANDIT_2_MODEL_TYPE_):
        from uvr6.archs.bandit_v2.bandit import Bandit

        return Bandit(**config.kwargs)

    if is_roformer:
        if "num_bands" in config.model:
            from uvr6.archs.roformer.mel_band_roformer import MelBandRoformer

            return MelBandRoformer(**variants.network_kwargs(MelBandRoformer, config.model))
        if "freqs_per_bands" in config.model:
            from uvr6.archs.roformer.bs_roformer import BSRoformer

            return BSRoformer(**variants.network_kwargs(BSRoformer, config.model))
        raise ValueError("Unknown model type in the configuration.")

    from uvr6.archs.mdx_net.tfc_tdf_v3 import TFC_TDF_net

    if "norm" not in config.model and ("freqs_per_bands" in config.model or "num_bands" in config.model):
        # the settings say MDX23C but the configuration is a Roformer's: TFC_TDF_net would
        # fail on the missing "norm" key, so a plain error names the fix instead
        from uvr6.inference.recovery import MODEL_COMPAT, plain_error

        raise plain_error(ValueError, tr(WRONG_MODEL_TYPE_TEXT), MODEL_COMPAT)
    return TFC_TDF_net(config, device=device)


WRONG_MODEL_TYPE_TEXT = ("The settings UVR has for this model don't match the model file. They say it is an MDX23C "
                         "model, but its configuration is for a Roformer model.\n\n"
                         "To fix this, choose Edit Model Config at the bottom of the model list, set Model Type to "
                         "BS-Roformer or MelBand-Roformer, then try again.")


def load_mdxc_variant(model_path: str, params: dict | None, config: ConfigDict, device):
    """Build and load a yaml model through its variant (uvr6.inference.variants).

    Returns ``(model, variant)``. The legacy variants call ``build_mdxc_model`` and hand the
    checkpoint to ``load_state_dict`` as UVR5 did, so an established model takes the path it
    always took; a checkpoint wrapped in a ``state_dict`` key is unwrapped first."""
    checkpoint = load_checkpoint(model_path, map_location="cpu")
    signals = variants.Signals(params=params or {}, config=config, state_keys=variants.state_dict_keys(checkpoint),
                               path=str(model_path))
    variant = variants.resolve(signals)
    variants.check_requirements(variant)
    if variant.checkpoint_config is not None:
        # the network's config is inside the file (DeFormer): the yaml beside it only names the stems
        config = variant.checkpoint_config(checkpoint, config)
    model = variant.build(config, device)
    model = model if not isinstance(model, torch.nn.DataParallel) else model.module
    model.load_state_dict(variant.state_dict(checkpoint))
    model.to(device).eval()
    return model, variant


def load_mdxc_model(model_path: str, mdx_model_type: str | None, is_roformer: bool, config: ConfigDict, device) -> nn.Module:
    """The model alone, for callers that know the metadata model type (the installer's validation)."""
    params = {"model_type": mdx_model_type, "is_roformer": is_roformer}
    return load_mdxc_variant(model_path, params, config, device)[0]


class MDXCSeparator(Separator):
    def separate(self):
        self.is_vocal_main_target = True if self.mdx_c_configs.training.target_instrument == c.VOCAL_STEM else False
        samplerate = 44100
        sources = None
        # the Pre-process Model (None unless it is on and uvr6.inference.preproc accepts this model)
        pre_proc_model = getattr(self, "pre_proc_model", None)
        pre_proc_kind = getattr(self, "pre_proc_kind", None)
        # a multi-stem model without Vocals and an instrument model take every stem from the run on
        # the instrumental (the run on the song is not needed and not made)
        is_from_instrumental = bool(pre_proc_model) and pre_proc_kind in (preproc.MULTI_NO_VOCALS, preproc.INSTRUMENT)
        inst_mix, inst_sources, pre_proc_stems = None, None, None
        is_cached = self.primary_model_name == self.model_basename and isinstance(self.primary_sources, tuple)

        if is_cached and not pre_proc_model:
            mix, sources = self.primary_sources
            self.load_cached_sources()
        else:
            self.start_inference_console_write()
            if pre_proc_model:
                inst_mix, inst_sources = self._demix_without_vocals(pre_proc_model)
            else:
                self.running_inference_console_write()

            if is_from_instrumental:
                # never cached: a later use of this model expects the run on the song
                mix = prepare_mix(self.audio_file)
                sources = self._match_to_mix(inst_sources, mix)
                pre_proc_stems = dict(sources) if isinstance(sources, dict) else {}
            elif is_cached:
                # the cache holds the run on the whole song: its Vocals stem is the one kept
                mix, sources = self.primary_sources
            else:
                mix = prepare_mix(self.audio_file)
                sources = self.demix(mix)

                if not self.is_vocal_split_model:
                    self.cache_source((mix, sources))

            self.write_to_console(tr(M.DONE), base_text="")

        if (not is_from_instrumental and isinstance(inst_sources, dict) and isinstance(sources, dict)
                and c.VOCAL_STEM in sources):
            sources = self._pre_proc_sources(sources, inst_sources)
            pre_proc_stems = dict(sources)

        stem_list = ([self.mdx_c_configs.training.target_instrument]
                     if self.mdx_c_configs.training.target_instrument and not self.is_vocal_main_target
                     else [i for i in self.mdx_c_configs.training.instruments])
        if self.spec_stems.upmix:
            stem_list = [variants.UPMIX_STEM]        # an upmixer's two outputs are one stereo stem

        if self.is_secondary_model:
            if self.is_pre_proc_model:
                self.mdxnet_stem_select = stem_list[0]
            else:
                self.mdxnet_stem_select = self.main_model_primary_stem_4_stem if self.main_model_primary_stem_4_stem else self.primary_model_primary_stem

            if not self.is_vocal_split_model:
                self.primary_stem = self.mdxnet_stem_select
                self.secondary_stem = c.secondary_stem(self.mdxnet_stem_select)
            self.is_primary_stem_only, self.is_secondary_stem_only = False, False

        is_all_stems = self.mdxnet_stem_select == c.ALL_STEMS
        is_not_ensemble_master = not self.process_data.is_ensemble_master
        is_not_single_stem = not len(stem_list) <= 2
        is_not_secondary_model = not self.is_secondary_model
        is_ensemble_4_stem = self.is_4_stem_ensemble and is_not_single_stem

        if (is_all_stems and is_not_ensemble_master and is_not_single_stem and is_not_secondary_model) or is_ensemble_4_stem and not self.is_pre_proc_model:
            for stem in stem_list:
                primary_stem_path = os.path.join(self.export_path, f"{self.audio_file_base}_({stem}).wav")
                self.primary_source = sources[stem].T
                self.write_audio(primary_stem_path, self.primary_source, samplerate, stem_name=stem)

                if stem == c.VOCAL_STEM and not self.is_sec_bv_rebalance:
                    # the vocal audio under the Vocals key, as the Demucs backend passes it
                    self.process_vocal_split_chain({c.VOCAL_STEM: self.primary_source})
        else:
            is_temp_stem_swap = False

            if len(stem_list) == 1:
                source_primary = sources
            else:
                if self.is_multi_stem_ensemble or len(stem_list) == 2:
                    if self.is_secondary_model and self.mdxnet_stem_select in stem_list:
                        source_primary = sources[self.mdxnet_stem_select]
                    elif isinstance(sources, dict) and self.primary_stem in sources:
                        # the primary is the stem UVR chose (the target, or the first instrument), taken
                        # by name: a yaml may list the target second ("Instrumental, Vocals" with target
                        # Vocals). UVR5's yamls list the target first, so for them this is the first stem.
                        source_primary = sources[self.primary_stem]
                    else:
                        source_primary = sources[stem_list[0]]
                else:
                    if self.is_secondary_model and len(stem_list) > 2:
                        secondary_stem_ = c.secondary_stem(self.mdxnet_stem_select)
                        if secondary_stem_ in stem_list:
                            source_primary = sources[secondary_stem_]
                            self.primary_stem = secondary_stem_
                            is_temp_stem_swap = True
                        else:
                            source_primary = sources[self.mdxnet_stem_select]
                    else:
                        source_primary = sources[self.mdxnet_stem_select]

            if self.is_secondary_model_activated and self.secondary_model:
                self.secondary_source_primary, self.secondary_source_secondary = process_secondary_model(
                    self.secondary_model, self.process_data, main_process_method=self.process_method, main_model_primary=self.primary_stem)

            if not self.is_primary_stem_only:
                secondary_stem_path = os.path.join(self.export_path, f"{self.audio_file_base}_({self.secondary_stem}).wav")
                if not isinstance(self.secondary_source, np.ndarray):
                    if isinstance(sources, dict) and self.secondary_stem not in sources:
                        is_mdx_combine_stems = False
                    else:
                        is_mdx_combine_stems = self.is_mdx_combine_stems
                    # A model whose second output is its own stem (Drums / Other) and not
                    # UVR's complement of the first always exports that output: there is no mixture to
                    # invert it from. The Vocals / Instrumental pairs keep UVR5's rule above.
                    if self._own_secondary_stem(sources, stem_list):
                        is_mdx_combine_stems = True
                    if is_from_instrumental and pre_proc_kind == preproc.INSTRUMENT:
                        # the instrument came from the instrumental: its complement is the song minus
                        # the instrument, so "No Guitar" still holds the vocals
                        is_mdx_combine_stems = False

                    if is_mdx_combine_stems and len(stem_list) >= 2:
                        if len(stem_list) == 2:
                            secondary_source = sources[self.secondary_stem]
                        else:
                            sources.pop(self.primary_stem)
                            next_stem = next(iter(sources))
                            secondary_source = np.zeros_like(sources[next_stem])
                            for v in sources.values():
                                secondary_source += v

                        if is_temp_stem_swap:
                            self.primary_stem, self.secondary_stem = c.secondary_stem(self.primary_model_primary_stem), self.primary_model_primary_stem

                        self.secondary_source = secondary_source.T
                    else:
                        self.secondary_source, raw_mix = source_primary, self.match_frequency_pitch(mix)
                        self.secondary_source = spec_utils.to_shape(self.secondary_source, raw_mix.shape)

                        if self.is_invert_spec:
                            self.secondary_source = spec_utils.invert_stem(raw_mix, self.secondary_source)
                        else:
                            self.secondary_source = (-self.secondary_source.T + raw_mix.T)

                self.secondary_source_map = self.final_process(secondary_stem_path, self.secondary_source, self.secondary_source_secondary, self.secondary_stem, samplerate)

                if (self.is_demucs_pre_proc_model_inst_mix and pre_proc_stems is not None
                        and not self.is_4_stem_ensemble and isinstance(inst_mix, np.ndarray)):
                    self._save_inst_mixture(pre_proc_stems, source_primary, inst_mix, samplerate)

            if not self.is_secondary_stem_only:
                primary_stem_path = os.path.join(self.export_path, f"{self.audio_file_base}_({self.primary_stem}).wav")
                if not isinstance(self.primary_source, np.ndarray):
                    self.primary_source = source_primary.T
                self.primary_source_map = self.final_process(primary_stem_path, self.primary_source, self.secondary_source_primary, self.primary_stem, samplerate)

        secondary_sources = {**self.primary_source_map, **self.secondary_source_map}
        self.process_vocal_split_chain(secondary_sources)

        if self.is_secondary_model or self.is_pre_proc_model:
            return secondary_sources

    # ------------------------------------------------------------------ variant specs
    @property
    def spec_stems(self):
        spec = getattr(self.model_data, "stem_spec", None)
        return spec if spec is not None else variants.stem_spec(self.gen_model_config)

    @property
    def spec_channels(self):
        spec = getattr(self.model_data, "channel_spec", None)
        return spec if spec is not None else variants.channel_spec(self.gen_model_config)

    @property
    def spec_inference(self):
        variant = getattr(self, "variant", None)
        spec = variant.inference(self.gen_model_config) if variant is not None else variants.InferenceSpec()
        return variants.model_inference_spec(spec, getattr(getattr(self, "model_data", None), "model_sample_rate", None))

    def stereo_network(self) -> bool:
        """Process Left and Right Separately runs for a stereo network only: a mono one already takes each
        channel on its own (variants.MONO_PER_CHANNEL), and an upmixer makes stereo from one channel."""
        return not self.spec_channels.mono and not self.spec_stems.upmix

    def _own_secondary_stem(self, sources, stem_list) -> bool:
        """Whether the secondary stem is the model's own second output rather than a complement."""
        if not isinstance(sources, dict) or len(stem_list) != 2 or self.is_secondary_model:
            return False
        own = self.spec_stems.secondary_of(self.primary_stem)
        return bool(own) and own == self.secondary_stem and own in sources

    # ------------------------------------------------------------------ pre-process model
    def _demix_without_vocals(self, pre_proc_model):
        """Steps 1 and 2 of the Pre-process Model, as the Demucs backend takes them: the vocal model
        separates the song, then this model runs on its instrumental. Returns (instrumental, stems)."""
        inst_mix = self.pre_proc_instrumental(pre_proc_model)
        inst_sources = self.demix(inst_mix)
        self.process_iteration()
        self.progress_value = 0
        return inst_mix, inst_sources

    @staticmethod
    def _match_to_mix(sources, mix):
        """The run on the instrumental at the song's length (a dict of stems or one array)."""
        if isinstance(sources, dict):
            return {k: spec_utils.match_array_shapes(np.asarray(v), mix) for k, v in sources.items()}
        return spec_utils.match_array_shapes(np.asarray(sources), mix)

    def _pre_proc_sources(self, sources: dict, inst_sources: dict) -> dict:
        """Step 3: the Vocals stem from the run on the whole song, every other stem from the run on
        the instrumental, each the length of the run on the whole song. New dict, the cached stems
        are not touched."""
        merged = {}
        for stem, value in sources.items():
            if stem == c.VOCAL_STEM or stem not in inst_sources:
                merged[stem] = value
            else:
                merged[stem] = spec_utils.match_array_shapes(np.asarray(inst_sources[stem]), np.asarray(value))
        return merged

    def _save_inst_mixture(self, stems: dict, source_primary, inst_mix, samplerate) -> None:
        """Step 4, Save Instrumental Mixture: the chosen stem's complement without the vocals, saved
        as "<secondary stem> Instrumental" (Demucs' secondary_save with is_inst_mixture)."""
        rest = [v for k, v in stems.items() if k not in (self.primary_stem, c.VOCAL_STEM)]
        source = None
        # an instrument model: always the instrumental minus the instrument (as its complement is made)
        if self.is_mdx_combine_stems and rest and getattr(self, "pre_proc_kind", None) != preproc.INSTRUMENT:
            source = np.zeros_like(rest[0])
            for v in rest:
                source += spec_utils.match_array_shapes(v, source)
            source = source.T
        self.write_pre_proc_inst_mixture(inst_mix, source_primary, samplerate, source=source)

    # ------------------------------------------------------------------ inference
    def _getWindowingArray(self, window_size: int, fade_size: int, device) -> torch.Tensor:
        fadein = torch.linspace(0, 1, fade_size).to(device)
        fadeout = torch.linspace(1, 0, fade_size).to(device)
        window = torch.ones(window_size).to(device)
        window[-fade_size:] = fadeout
        window[:fade_size] = fadein
        return window

    # Where the chunks of a song are summed. The mixture, every stem's running sum and the window sum
    # take about 85 MB each for four minutes of stereo audio (1.3 GB each for an hour), beside the
    # network. The sums are the same float32 multiply, add and divide, element by element, on the card
    # or in main memory, so the result is the same to the bit.
    #
    # The place is chosen for each song: on the card only while the sums are a small share of the card
    # AND of what is free on it. In main memory otherwise, one batch of chunks going up and its stems
    # coming back. A run that runs out of memory with the sums on the card is run again with them in
    # main memory before anything else is reduced (performance.reduce_memory). UVR6_MDXC_BLEND=device
    # or host forces one place.
    BLEND_CARD_SHARE = 0.10                 # of the card's whole memory
    BLEND_FREE_SHARE = 0.25                 # of what is free on the card now (and inside the memory guard)
    BLEND_OTHER_SECONDS = 15 * 60           # a device whose memory cannot be read (Apple's)

    def blend_bytes(self, n: int, num_instruments: int, channels: int) -> int:
        """What the sums of a song hold: the mixture, each stem, the window sum and the division's own row."""
        return ((int(num_instruments) + 1) * int(channels) + 2) * int(n) * 4

    def blend_device(self, n: int = 0, num_instruments: int = 1, channels: int = 2):
        """The device the chunks of this song are summed on: the network's, or main memory."""
        host = torch.device("cpu")
        kind = str(self.device).split(":")[0]
        if kind == "cpu":
            return host
        data = getattr(self, "model_data", None)
        forced = os.environ.get("UVR6_MDXC_BLEND", "").strip().lower()
        need = self.blend_bytes(n, num_instruments, channels)
        why = ""
        if forced == "device":
            pass
        elif forced == "host":
            why = "UVR6_MDXC_BLEND=host"
        elif getattr(data, "is_blend_on_host", False):
            why = "the card ran out of memory with them"
        elif kind == "cuda":
            try:
                where = torch.device(self.device)
                free, total = (int(v) for v in torch.cuda.mem_get_info(where))
                held = int(torch.cuda.memory_allocated(where))
                room = free + max(0, int(torch.cuda.memory_reserved(where)) - held)
                from uvr6.inference import gpu_guard

                cap = gpu_guard.cap_bytes(where.index)
                if cap > 0:
                    room = min(room, max(0, cap - held))
                if need > self.BLEND_CARD_SHARE * total:
                    why = f"{need / 2 ** 20:.0f} MB is more than a tenth of the card"
                elif need > self.BLEND_FREE_SHARE * room:
                    why = f"{need / 2 ** 20:.0f} MB of sums, {room / 2 ** 20:.0f} MB free on the card"
            except Exception:  # noqa: BLE001 (a card that will not say: main memory is always right)
                why = "the card's free memory could not be read"
        elif kind == "mps":
            if n > self.BLEND_OTHER_SECONDS * 44100:
                why = "a long input"
        else:
            why = "this device's memory cannot be read"      # DirectML
        if not why:
            if data is not None:
                data.blend_on_device = True         # what an out of memory error can still take back
            return self.device
        if data is not None:
            data.blend_on_device = False
        if not self.__dict__.get("_blend_noted"):
            from uvr6.inference import process_log

            self._blend_noted = True
            process_log.LOG.line(f"memory: the song and its stems are summed in main memory ({why}), one batch of "
                                 f"chunks at a time goes to the device. Same result.")
        return host

    def overlap_add(self, result, x, l, j, start, window):
        if x.device != result.device:
            x = x.to(result.device)
        result[..., start:start + l] += x[j, ..., :l] * window[..., :l]
        return result

    def find_hop_size(self, config_):
        def _find_hop(config):
            if isinstance(config, (dict, ConfigDict)):
                for key, value in config.items():
                    if key in ["hop_size", "hop_length"]:
                        return value
                    elif isinstance(value, (dict, ConfigDict)):
                        result = _find_hop(value)
                        if result is not None:
                            return result
            elif hasattr(config, "__dict__"):
                return _find_hop(config.__dict__)
            return None

        set_chunk = config_.audio.chunk_size
        inference_section = config_.get("inference") if hasattr(config_, "get") else getattr(config_, "inference", None)
        dim_t_c = (getattr(inference_section, "dim_t", 256) if inference_section is not None else 256) - 1
        hop_size = _find_hop(config_)

        if hop_size and hop_size * dim_t_c == set_chunk:
            return hop_size
        return set_chunk // dim_t_c

    def load_model(self):
        device = self.device
        params = dict(getattr(self.model_data, "model_data", None) or {})
        params.setdefault("model_type", self.mdx_model_type)
        params.setdefault("is_roformer", self.is_roformer)

        def loader():
            return load_mdxc_variant(self.model_path, params, self.gen_model_config, device)

        key = ("mdxc", self.model_path, str(device), self.mdx_model_type, self.is_roformer)
        model, self.variant = self.model_cache.get_or_load(key, loader)
        return model

    def demud_applies(self) -> bool:
        """Whether the Demudder's reruns will happen: it needs Vocals and Instrumental from the model."""
        if not self.is_demud or getattr(getattr(self, "spec_stems", None), "upmix", False):
            return False
        training = self.mdx_c_configs.training
        if training.target_instrument:
            return training.target_instrument in (c.VOCAL_STEM, c.INST_STEM)
        names = set(training.instruments)
        return c.VOCAL_STEM in names and c.INST_STEM in names

    def _demix_core(self, model, mix, num_instruments, chunk_add):
        """The chunked inference of one mixture (channels, samples) -> (instruments, channels, samples)."""
        inference_spec = self.spec_inference
        if inference_spec.chunk_mode == variants.CHUNK_PLAIN:
            return self._demix_plain(model, mix, num_instruments, inference_spec, chunk_add)
        if inference_spec.chunk_mode == variants.CHUNK_HANN:
            return self._demix_hann(model, mix, num_instruments, inference_spec, chunk_add)
        device = self.device
        with timing.stage(timing.PREPROCESS):
            mix = torch.tensor(mix, dtype=torch.float32)
        hop_size = self.find_hop_size(self.gen_model_config)
        is_seg_def = True if self.mdx_segment_size == c.DEFAULT else False

        if is_seg_def or self.is_force_mdx_c_seg_def:
            chunk_size = self.gen_model_config.audio.chunk_size
        else:
            chunk_size = hop_size * (self.mdx_segment_size - 1)

        num_overlap = self.overlap_mdx23
        step = int(chunk_size // num_overlap)
        fade_size = chunk_size // 10
        border = (chunk_size - step)
        # chunks per forward pass (UVR5 always ran one): a batch of several is the same arithmetic
        # on each chunk, so the result is the same to floating point rounding, in fewer and
        # larger passes
        batch_size = max(1, int(getattr(self, "mdx_batch_size", 1) or 1))
        length_init = mix.shape[-1]
        # where the song and its stems are kept for this pass: the card when they sit there comfortably, else
        # main memory (blend_device). The mixture was made in main memory and goes up only in the first case
        blend = self.blend_device(length_init + 2 * border, num_instruments, mix.shape[0])
        with timing.stage(timing.PREPROCESS):
            mix = mix.to(blend)
        windowing_array = self._getWindowingArray(chunk_size, fade_size, blend)
        # the three windows a chunk can get, built once: no fade in for the first chunk, no fade
        # out for the last, both fades for the ones between
        window_first = windowing_array.clone()
        window_first[:fade_size] = 1
        window_last = windowing_array.clone()
        window_last[-fade_size:] = 1
        if length_init > 2 * border and border:
            with timing.stage(timing.PREPROCESS):
                mix = nn.functional.pad(mix, (border, border), mode="reflect")

        batch_len = int(mix.shape[1] / step)
        if self.demud_applies():
            batch_len = batch_len * chunk_add

        self.is_use_torch_inference_mode = False if self.is_using_directml else self.is_use_torch_inference_mode
        with torch.inference_mode() if self.is_use_torch_inference_mode else torch.no_grad():
            req_shape = (num_instruments,) + mix.shape
            result = torch.zeros(req_shape, dtype=torch.float32, device=blend)
            # the window sum is the same for every stem and channel (each chunk adds the same
            # window at the same place), so one row holds what UVR5's full sized counter held in
            # every row, and it broadcasts in the division below. That saves a tensor the size of
            # the result and the temporaries of the normalization.
            counter = torch.zeros((1, 1, mix.shape[-1]), dtype=torch.float32, device=blend)
            batch_data = []
            batch_locations = []
            i = 0

            while i < mix.shape[1]:
                part = mix[:, i:i + chunk_size].to(device)
                length = part.shape[-1]
                if length > chunk_size // 2:
                    pad_mode = "reflect"
                else:
                    pad_mode = "constant"
                part = nn.functional.pad(part, (0, chunk_size - length), mode=pad_mode, value=0)

                batch_data.append(part)
                batch_locations.append((i, length))
                i += step

                if len(batch_data) >= batch_size or i >= mix.shape[1]:
                    arr = torch.stack(batch_data, dim=0)
                    with timing.stage(timing.INFERENCE):
                        x = model(arr)
                        if x.device != result.device:
                            x = x.to(result.device)     # this pass's stems, back to where they are summed

                    with timing.stage(timing.POSTPROCESS):
                        for j, (start, seg_len) in enumerate(batch_locations):
                            # each chunk's own window: no fade in for the first chunk of the song, no
                            # fade out for the last (with one chunk per pass this is UVR5's choice)
                            if start == 0:
                                window = window_first
                            elif start + step >= mix.shape[1]:
                                window = window_last
                            else:
                                window = windowing_array
                            self.running_inference_progress_bar(batch_len)
                            min_length = min(result[..., start:start + seg_len].shape[-1], x[j, ..., :seg_len].shape[-1], window[..., :seg_len].shape[-1])
                            result = self.overlap_add(result, x, min_length, j, start, window)
                            counter[..., start:start + seg_len] += window[..., :seg_len]

                    batch_data = []
                    batch_locations = []

            with timing.stage(timing.POSTPROCESS):
                # the normalization in place: the same float32 division per element as UVR5's
                # result / counter, written back into result, which nothing reads afterwards
                result /= counter.clamp(min=1e-10)
                estimated_sources = result

                if length_init > 2 * (chunk_size - step) and (chunk_size - step > 0):
                    estimated_sources = estimated_sources[..., (chunk_size - step):-(chunk_size - step)]

                estimated_sources = estimated_sources.cpu().numpy()
        return estimated_sources

    def _demix_plain(self, model, mix, num_instruments, inference_spec, chunk_add=2):
        """MSST's demucs mode (a Demucs trained in MSST): segment sized chunks stepped by the overlap,
        each padded with zeros to the chunk, plain overlap add divided by the hit count. No fade
        windows and no reflected border, as MSST runs these models."""
        device = self.device
        blend = self.blend_device(mix.shape[-1], num_instruments, mix.shape[0])     # the card, or main memory
        with timing.stage(timing.PREPROCESS):
            mix = torch.tensor(mix, dtype=torch.float32, device=blend)
        chunk_size = int(inference_spec.chunk_size or self.gen_model_config.audio.chunk_size)
        num_overlap = int(self.overlap_mdx23)
        step = max(1, int(chunk_size // num_overlap))
        batch_size = max(1, int(getattr(self, "mdx_batch_size", 1) or 1))
        batch_len = max(1, int(mix.shape[1] / step))
        if self.demud_applies():
            # the bar spans the De-mudder's reruns too, as in the other chunk mode
            batch_len = batch_len * chunk_add
        self.is_use_torch_inference_mode = False if self.is_using_directml else self.is_use_torch_inference_mode
        with torch.inference_mode() if self.is_use_torch_inference_mode else torch.no_grad():
            result = torch.zeros((num_instruments,) + mix.shape, dtype=torch.float32, device=blend)
            counter = torch.zeros((1, 1, mix.shape[-1]), dtype=torch.float32, device=blend)
            batch_data, batch_locations = [], []
            i = 0
            while i < mix.shape[1]:
                part = mix[:, i:i + chunk_size].to(device)
                length = part.shape[-1]
                part = nn.functional.pad(part, (0, chunk_size - length), mode="constant", value=0)
                batch_data.append(part)
                batch_locations.append((i, length))
                i += step
                if len(batch_data) >= batch_size or i >= mix.shape[1]:
                    arr = torch.stack(batch_data, dim=0)
                    with timing.stage(timing.INFERENCE):
                        x = model(arr)
                        if x.device != result.device:
                            x = x.to(result.device)     # this pass's stems, back to where they are summed
                    with timing.stage(timing.POSTPROCESS):
                        for j, (start, seg_len) in enumerate(batch_locations):
                            self.running_inference_progress_bar(batch_len)
                            piece = x[j, ..., :seg_len]
                            if piece.device != result.device:
                                piece = piece.to(result.device)
                            result[..., start:start + seg_len] += piece
                            counter[..., start:start + seg_len] += 1.0
                    batch_data, batch_locations = [], []
            with timing.stage(timing.POSTPROCESS):
                result /= counter.clamp(min=1e-10)
                estimated_sources = result.cpu().numpy()
        return estimated_sources

    @staticmethod
    def hann_starts(length: int, segment: int, num_overlap: int) -> list[int]:
        """Where the windows of CHUNK_HANN start: every hop of round(segment / num_overlap) (an overlap
        of 1 - 1/num_overlap), and one more ending with the song when the grid does not reach it."""
        hop = max(1, int(round(segment / max(1, int(num_overlap)))))
        total = max(int(length), int(segment))
        starts = list(range(0, total - segment + 1, hop))
        if starts[-1] + segment < total:
            starts.append(total - segment)
        return starts

    def _demix_hann(self, model, mix, num_instruments, inference_spec, chunk_add=2):
        """Windows of exactly the network's segment (DeFormer's is fixed), the last one ending with the
        song, each weighted by a periodic Hann window of at least 0.01, summed and divided by the
        summed weight. A song shorter than the segment is padded with zeros and the result cut."""
        device = self.device
        segment = int(inference_spec.chunk_size or self.gen_model_config.audio.chunk_size)
        length = int(mix.shape[-1])
        total = max(length, segment)
        blend = self.blend_device(total, num_instruments, mix.shape[0])      # the card, or main memory
        with timing.stage(timing.PREPROCESS):
            mix = torch.tensor(mix, dtype=torch.float32, device=blend)
            if length < segment:
                mix = nn.functional.pad(mix, (0, segment - length))
        starts = self.hann_starts(length, segment, int(self.overlap_mdx23))
        weight = torch.hann_window(segment, periodic=True, dtype=torch.float32, device=blend).clamp(min=0.01)
        batch_size = max(1, int(getattr(self, "mdx_batch_size", 1) or 1))
        batch_len = len(starts) * (chunk_add if self.demud_applies() else 1)
        self.is_use_torch_inference_mode = False if self.is_using_directml else self.is_use_torch_inference_mode
        with torch.inference_mode() if self.is_use_torch_inference_mode else torch.no_grad():
            result = torch.zeros((num_instruments,) + tuple(mix.shape), dtype=torch.float32, device=blend)
            counter = torch.zeros((1, 1, mix.shape[-1]), dtype=torch.float32, device=blend)
            for first in range(0, len(starts), batch_size):
                group = starts[first:first + batch_size]
                arr = torch.stack([mix[:, s:s + segment] for s in group], dim=0).to(device)
                with timing.stage(timing.INFERENCE):
                    x = model(arr)
                    if x.device != result.device:
                        x = x.to(result.device)
                with timing.stage(timing.POSTPROCESS):
                    for j, s in enumerate(group):
                        self.running_inference_progress_bar(batch_len)
                        result[..., s:s + segment] += x[j] * weight
                        counter[..., s:s + segment] += weight
            with timing.stage(timing.POSTPROCESS):
                result /= counter.clamp(min=1e-10)
                estimated_sources = result[..., :length].cpu().numpy()
        return estimated_sources

    def _demix_variant(self, model, mix, num_instruments, chunk_add):
        """``_demix_core`` with the variant's channel policy and normalization around it.

        A stereo mixture reaches a mono network one channel at a time (the same as running the
        model on each channel) or as the average of both for an upmixer, whose two outputs are the
        channels of one stereo result. MSST's ``inference.normalize`` (the mean and standard
        deviation of the mono mix taken out before the network and put back after) applies only
        when the variant declares it. A stereo model with none of this goes straight to ``_demix_core``."""
        channels = self.spec_channels
        inference_spec = self.spec_inference
        stems = self.spec_stems
        mix = np.asarray(mix, dtype=np.float32)
        # a model that listens at its own rate (InferenceSpec.sample_rate): the mixture goes to it
        # and the stems come back, the way the xlance Space and MSST resample around the network
        # (librosa's soxr_hq on both sides). Length is kept exactly.
        model_rate = inference_spec.sample_rate
        original_length = mix.shape[-1]
        if model_rate and int(model_rate) != variants.DEFAULT_SAMPLE_RATE:
            import librosa

            mix = librosa.resample(mix, orig_sr=variants.DEFAULT_SAMPLE_RATE, target_sr=int(model_rate), res_type="soxr_hq")
            mix = np.ascontiguousarray(mix, dtype=np.float32)
        else:
            model_rate = None
        norm = None
        if inference_spec.normalize:
            mono = mix.mean(0)
            mean, std = float(mono.mean()), float(mono.std())
            if std > 0:
                norm = (mean, std)
                mix = (mix - mean) / std
        if channels.mono and mix.shape[0] == 2:
            if channels.mono_policy == variants.MONO_DOWNMIX:
                out = self._demix_core(model, mix.mean(0, keepdims=True), num_instruments, chunk_add)
                if stems.upmix:
                    # the two outputs (left, right) become the channels of one stem
                    out = out[:2, 0, :][None, ...]
            else:
                parts = [self._demix_core(model, mix[ch:ch + 1], num_instruments, chunk_add) for ch in range(mix.shape[0])]
                out = np.concatenate(parts, axis=1)
        else:
            out = self._demix_core(model, mix, num_instruments, chunk_add)
            if stems.upmix and out.shape[0] >= 2:
                out = out[:2, 0, :][None, ...]
        if norm is not None:
            out = out * norm[1] + norm[0]
        if model_rate:
            import librosa

            out = librosa.resample(np.asarray(out, dtype=np.float32), orig_sr=int(model_rate),
                                   target_sr=variants.DEFAULT_SAMPLE_RATE, res_type="soxr_hq")
            out = np.ascontiguousarray(out, dtype=np.float32)
            if out.shape[-1] > original_length:
                out = out[..., :original_length]
            elif out.shape[-1] < original_length:
                pad = [(0, 0)] * (out.ndim - 1) + [(0, original_length - out.shape[-1])]
                out = np.pad(out, pad)
        return out

    def demix(self, mix, is_demud=False):
        sr_pitched = 441000
        org_mix = mix
        chunk_add = 3 if self.demudder_method == c.DEMUD_COMBINE_METHODS else 2

        if self.is_pitch_change:
            with timing.stage(timing.PREPROCESS):
                mix, sr_pitched = spec_utils.change_pitch_semitones(mix, 44100, semitone_shift=-self.semitone_shift)

        model = self.load_model()
        is_target_inst = False
        num_instruments = 1 if self.gen_model_config.training.target_instrument else len(self.gen_model_config.training.instruments)
        target_stem = [self.mdx_c_configs.training.target_instrument] if self.mdx_c_configs.training.target_instrument else None
        stems = self.spec_stems
        if stems.upmix:
            # an upmixer: the network's two outputs are one stereo stem
            target_stem = [variants.UPMIX_STEM]

        if num_instruments == 1:
            is_target_inst = True if self.gen_model_config.training.target_instrument == c.INST_STEM else False

        def core(mix_in):
            return self._demix_variant(model, mix_in, num_instruments, chunk_add)

        estimated_sources = self.augmented(np.asarray(mix, dtype=np.float32), core)

        def pitch_fix(s):
            return self.pitch_fix(s, sr_pitched, org_mix)

        if stems.upmix:
            # one stem, returned like any single output model (separate() takes the array as the primary)
            est_s = estimated_sources[0]
            return pitch_fix(est_s) if self.is_pitch_change else est_s

        if num_instruments > 1 or self.is_vocal_main_target or is_target_inst:
            sources = {k: pitch_fix(v) if self.is_pitch_change else v
                       for k, v in zip(target_stem if target_stem else self.mdx_c_configs.training.instruments, estimated_sources)}
            if self.is_vocal_main_target:
                if sources[c.VOCAL_STEM].shape[1] != org_mix.shape[1]:
                    sources[c.VOCAL_STEM] = spec_utils.match_array_shapes(sources[c.VOCAL_STEM], org_mix)
                sources[c.INST_STEM] = org_mix - sources[c.VOCAL_STEM]

            if is_target_inst:
                if sources[c.INST_STEM].shape[1] != org_mix.shape[1]:
                    sources[c.INST_STEM] = spec_utils.match_array_shapes(sources[c.INST_STEM], org_mix)
                sources[c.VOCAL_STEM] = org_mix - sources[c.INST_STEM]

            if self.is_denoise_model:
                if c.VOCAL_STEM in sources and c.INST_STEM in sources:
                    sources[c.VOCAL_STEM] = vr_denoiser(sources[c.VOCAL_STEM], self.device, model_path=self.DENOISER_MODEL, model_cache=self.model_cache)
                    if sources[c.VOCAL_STEM].shape[1] != org_mix.shape[1]:
                        sources[c.VOCAL_STEM] = spec_utils.match_array_shapes(sources[c.VOCAL_STEM], org_mix)
                    sources[c.INST_STEM] = org_mix - sources[c.VOCAL_STEM]

            if is_demud:
                return sources[c.VOCAL_STEM]

            if c.VOCAL_STEM in sources and c.INST_STEM in sources and self.is_demud:
                self.write_to_console(tr(" De-mudding Instrumental stem..."), base_text="")
                inst_source = spec_utils.match_array_shapes(sources[c.INST_STEM], org_mix)

                if self.demudder_method == c.DEMUD_COMBINE_METHODS:
                    bare_source = org_mix - inst_source
                    phase_app_mix = spec_utils.demud_processor(org_mix, inst_source, demudder_method=c.DEMUD_PHASE_ROTATE)
                    phase_app_inv_mix = spec_utils.demud_processor(org_mix, inst_source, demudder_method=c.DEMUD_PHASE_INVERT)
                    phase_stem_remix = self.demix(phase_app_mix, is_demud=True)
                    phase_stem_inv = self.demix(phase_app_inv_mix, is_demud=True)
                    bare_stem_list = [bare_source, phase_stem_remix, phase_stem_inv]
                    phase_stem = spec_utils.average_audio(bare_stem_list, is_demud=True)
                else:
                    phase_app_mix = spec_utils.demud_processor(org_mix, inst_source, demudder_method=self.demudder_method)
                    phase_stem = self.demix(phase_app_mix, is_demud=True)

                sources[c.INST_STEM] = org_mix - spec_utils.match_array_shapes(phase_stem, org_mix)
                # the instrumental of the first pass is kept for the De-mudder switch of the results player
                self.demud_plain = inst_source

            if is_target_inst and c.VOCAL_STEM in sources:
                sources = sources[c.INST_STEM]

            return sources
        else:
            sources = {k: v for k, v in zip([self.mdx_c_configs.training.target_instrument], estimated_sources)}
            est_s = sources[self.mdx_c_configs.training.target_instrument]
            return pitch_fix(est_s) if self.is_pitch_change else est_s
