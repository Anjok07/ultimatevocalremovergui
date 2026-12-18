"""VR architecture backend (UVR5 separate.SeperateVR, vr_denoiser, loading_mix).

Multi band spectrogram in, mask out. The network capacity is guessed from
the checkpoint size exactly as UVR5 did (nn_arch_sizes), except for v5.1
models whose metadata carries nout and nout_lstm.

Vocal-remover v6 models (tsurumeso, ``nets_v6``) are told apart by
the shape of their weights (two masks out, no ``aux_out`` head, four input
channels for the complex variant) and run through their own path
(``inference_vr6``): one full band complex spectrogram at the model's own
n_fft and hop, the magnitude or the complex spectrogram into the network, a
mask per stem out. The v5 path is separate from it.
"""
from __future__ import annotations

import math
import os

import librosa
import numpy as np
import torch

from uvr6 import constants as c
from uvr6.archs import directml_pace
from uvr6.archs.vr_network import nets, nets_new, nets_v6
from uvr6.archs.vr_network.model_param_init import ModelParameters
from uvr6.audio import spec_utils
from uvr6.audio.io import get_duration, load_audio, prepare_mix
from uvr6.inference import messages as M
from uvr6.translate import tr
from uvr6.inference import timing
from uvr6.inference.backends.base import Separator
from uvr6.inference.backends.chain_runner import process_secondary_model
from uvr6.inference.checkpoint import load_checkpoint
from uvr6.inference.model_cache import ModelCache

WINDOW_SIZE_ERROR = "h1_shape[3] must be greater than h2_shape[3]"
WINDOW_SIZE_ERROR_TEXT = ("Invalid window size.\n\nThe chosen window size is likely not compatible with this model. "
                          "Please select a different size and try again.")

NN_ARCH_SIZES = [31191, 33966, 56817, 123821, 123812, 129605, 218409, 537238, 537227]  # KiB, 31191 is the default
VR_5_1_MODELS = [56817, 218409]


def _vr_params_dir() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(nets.__file__)), "modelparams")


def vr6_hop_length(mp: ModelParameters | None, n_fft: int) -> int:
    """The hop of a v6 model: the model parameters' first band when its n_fft is the model's, else
    tsurumeso's default of half the window (the phantom center 4096 models run at 4096 / 2048)."""
    try:
        band = mp.param["band"][1]
        if int(band["n_fft"]) == int(n_fft):
            return int(band["hl"])
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    return n_fft // 2


VR6_DEFAULT_SAMPLE_RATE = 44100      # tsurumeso's --sr default; every v6 model published so far


def vr6_settings(params, mp: ModelParameters | None, n_fft: int) -> tuple:
    """(hop length, sample rate) of a v6 model.

    The two values the weights cannot tell. The model's own settings win (``vr6_hop_length`` and
    ``vr6_sample_rate`` in its hash entry, written by Model Settings); without
    them the defaults hold: the
    hop of ``vr6_hop_length`` and the model parameters' sample rate (44100 without any)."""
    hop = sr = None
    if isinstance(params, dict):
        try:
            hop = int(params.get("vr6_hop_length")) if params.get("vr6_hop_length") else None
        except (TypeError, ValueError):
            hop = None
        try:
            sr = int(params.get("vr6_sample_rate")) if params.get("vr6_sample_rate") else None
        except (TypeError, ValueError):
            sr = None
    if not hop or hop <= 0 or hop > n_fft:
        hop = vr6_hop_length(mp, n_fft)
    if not sr or sr <= 0:
        try:
            sr = int(mp.param["sr"])
        except (AttributeError, KeyError, TypeError, ValueError):
            sr = VR6_DEFAULT_SAMPLE_RATE
    return hop, sr


def build_vr_model(model_path: str, mp: ModelParameters, model_capacity, is_vr_51_model: bool, params=None):
    """Pick and build the network for a .pth file (UVR5 SeperateVR.seperate).

    A vocal-remover v6 state dict (``nets_v6.describe_state_dict``) builds the v6 network from what
    the weights say (complex or magnitude, capacity, n_fft) and the model's settings (hop length,
    sample rate: ``vr6_settings``); everything else is UVR5's rule."""
    state_dict = load_checkpoint(model_path, map_location="cpu")
    v6 = nets_v6.describe_state_dict(state_dict) if isinstance(state_dict, dict) else None
    if v6 is not None:
        hop, sample_rate = vr6_settings(params, mp, v6["n_fft"])
        model = nets_v6.CascadedNet(v6["n_fft"], hop, nout=v6["nout"], nout_lstm=v6["nout_lstm"], is_complex=v6["is_complex"])
        model.load_state_dict(state_dict)
        model.eval()
        model.sample_rate = int(sample_rate)      # the rate the model listens at (loading_mix_v6)
        return model, False

    model_size = math.ceil(os.stat(model_path).st_size / 1024)
    nn_arch_size = min(NN_ARCH_SIZES, key=lambda x: abs(x - model_size))

    if nn_arch_size in VR_5_1_MODELS or is_vr_51_model:
        model = nets_new.CascadedNet(mp.param["bins"] * 2, nn_arch_size, nout=model_capacity[0], nout_lstm=model_capacity[1])
        is_vr_51_model = True
    else:
        model = nets.determine_model_capacity(mp.param["bins"] * 2, nn_arch_size)

    model.load_state_dict(state_dict)
    model.eval()
    return model, is_vr_51_model


def is_vr6_model(model) -> bool:
    return isinstance(model, nets_v6.CascadedNet)


class ChannelStems(tuple):
    """A run of a VR model on a file with Process Left and Right Separately, kept for a later run of
    the same model in the job: its two stems as waves at 44.1 kHz (primary, secondary), each
    (channels, samples). The model's own runs keep spectrograms instead (VRSeparator.separate)."""


class VRSeparator(Separator):
    def separate(self):
        # the Pre-process Model, for an instrument model only (uvr6.inference.preproc): None otherwise
        pre_proc_model = getattr(self, "pre_proc_model", None)
        inst_mix, pre_proc_primary = None, None

        if self.primary_model_name == self.model_basename and isinstance(self.primary_sources, tuple) and not pre_proc_model:
            if isinstance(self.primary_sources, ChannelStems):
                # an earlier run of this model on this file with Process Left and Right Separately:
                # its stems as waves, ready to write
                primary, secondary = self.primary_sources
                self.primary_source, self.secondary_source = primary.T, secondary.T
            else:
                # the result of this model's earlier run on this file, with what spec_to_wav needs to
                # know about the model: the model itself is not loaded for a reused result
                y_spec, v_spec, self.vr6_hop, self.is_vr_51_model = self.primary_sources
            self.load_cached_sources()
        else:
            self.start_inference_console_write()
            if pre_proc_model:
                # before the model is fetched: the vocal model may displace it in the cache
                inst_mix = self.pre_proc_instrumental(pre_proc_model)
            device = self.device

            def loader():
                entry = getattr(self.model_data, "model_data", None)      # the hash entry: a v6 model's hop and rate
                model, self.is_vr_51_model = build_vr_model(self.model_path, self.mp, self.model_capacity, self.is_vr_51_model,
                                                            params=entry if isinstance(entry, dict) else None)
                return model.to(device)

            key = ("vr", self.model_path, str(device), tuple(self.model_capacity), self.is_vr_51_model)
            self.model_run = self.model_cache.get_or_load(key, loader)
            # A cached model already settled the 5.1 flag the first time it was built.
            if isinstance(self.model_run, nets_new.CascadedNet):
                self.is_vr_51_model = True
            self.vr6_hop = self.model_run.hop_length if is_vr6_model(self.model_run) else None

            if inst_mix is None:
                self.running_inference_console_write()

            audio_file = self.audio_file
            if inst_mix is not None:
                # the model reads the instrumental the way it reads the Vocal Splitter's input: an array
                self.audio_file = np.ascontiguousarray(inst_mix.T)
            split = None
            try:
                if self.is_split_channels:
                    # Process Left and Right Separately: the two stems as waves, or None where it does not run
                    split = self.channel_stems(device)
                if split is not None:
                    y_spec = v_spec = None
                elif is_vr6_model(self.model_run):
                    y_spec, v_spec = self.inference_vr6(self.loading_mix_v6(), device)
                else:
                    y_spec, v_spec = self.inference_vr(self.loading_mix(), device, self.aggressiveness)
            finally:
                self.audio_file = audio_file

            if inst_mix is not None:
                # the instrument from the instrumental, its complement from the song (so it keeps the
                # vocals). Never cached: a later use of this model expects the run on the song.
                self.process_iteration()
                if split is not None:
                    pre_proc_primary = split[0]
                else:
                    pre_proc_primary = self.spec_to_wav(y_spec)
                    if self.model_samplerate != 44100:
                        pre_proc_primary = librosa.resample(pre_proc_primary, orig_sr=self.model_samplerate, target_sr=44100)
                self.primary_source = pre_proc_primary.T
                self.secondary_source = self.pre_proc_complement(prepare_mix(audio_file), pre_proc_primary)
            elif split is not None:
                self.primary_source, self.secondary_source = split[0].T, split[1].T
                if not self.is_vocal_split_model:
                    self.cache_source(ChannelStems((split[0], split[1])))
            elif not self.is_vocal_split_model:
                self.cache_source((y_spec, v_spec, self.vr6_hop, self.is_vr_51_model))
            self.write_to_console(tr(M.DONE), base_text="")

        if self.is_secondary_model_activated and self.secondary_model:
            self.secondary_source_primary, self.secondary_source_secondary = process_secondary_model(
                self.secondary_model, self.process_data, main_process_method=self.process_method, main_model_primary=self.primary_stem)

        if not self.is_secondary_stem_only:
            primary_stem_path = os.path.join(self.export_path, f"{self.audio_file_base}_({self.primary_stem}).wav")
            if not isinstance(self.primary_source, np.ndarray):
                self.primary_source = self.spec_to_wav(y_spec).T
                if self.model_samplerate != 44100:
                    self.primary_source = librosa.resample(self.primary_source.T, orig_sr=self.model_samplerate, target_sr=44100).T
            self.primary_source_map = self.final_process(primary_stem_path, self.primary_source, self.secondary_source_primary, self.primary_stem, 44100)
        # the primary stem's spectrogram is not needed past this point:
        # let it go before the secondary stem's inverse allocates its band buffer. When
        # the sources are cached for a later model of the job, the cache keeps its own reference.
        y_spec = None

        if not self.is_primary_stem_only:
            secondary_stem_path = os.path.join(self.export_path, f"{self.audio_file_base}_({self.secondary_stem}).wav")
            if not isinstance(self.secondary_source, np.ndarray):
                self.secondary_source = self.spec_to_wav(v_spec).T
                if self.model_samplerate != 44100:
                    self.secondary_source = librosa.resample(self.secondary_source.T, orig_sr=self.model_samplerate, target_sr=44100).T
            self.secondary_source_map = self.final_process(secondary_stem_path, self.secondary_source, self.secondary_source_secondary, self.secondary_stem, 44100)

            if self.is_demucs_pre_proc_model_inst_mix and isinstance(inst_mix, np.ndarray) and not self.is_4_stem_ensemble:
                self.write_pre_proc_inst_mixture(inst_mix, pre_proc_primary, 44100)

        secondary_sources = {**self.primary_source_map, **self.secondary_source_map}
        self.process_vocal_split_chain(secondary_sources)

        if self.is_secondary_model:
            return secondary_sources

    # ------------------------------------------------------------------ Process Left and Right Separately
    def channel_stems(self, device):
        """The two stems of the mixture with Process Left and Right Separately, as waves at 44.1 kHz:
        (2 stems, 2 channels, samples), the primary stem first. None where it does not run for this
        mixture (Separator.channels_apart notes why in the Process Log).

        The mixture is read once, the way the model's own first read takes it (read_mixture). Each
        channel then goes through the model's whole pipeline as a dual mono copy of that read: the
        band spectrograms, the network with its TTA, the post process and the high end, the inverse
        back to a wave and the resampling to 44.1 kHz. That is everything a run of a dual mono file of
        that channel does after its read, so each channel of the result is that run's stems folded to
        one channel (augment.run_channels_apart). A mid and side model hears each channel the way it
        hears a mono file."""
        mix = self.read_mixture()
        layout = "F" if np.isfortran(mix) else "C"

        def run_one(dual):
            # in the memory layout of the read (the decoder's channels first view), as a dual mono
            # file's own read would hand it to the band resampling
            dual = np.asarray(dual, order=layout)
            self.progress_value = 0         # each channel counts its own batches (inference_bar)
            if is_vr6_model(self.model_run):
                y_spec, v_spec = self.inference_vr6(self.loading_mix_v6(wave=dual), device)
            else:
                y_spec, v_spec = self.inference_vr(self.loading_mix(wave=dual), device, self.aggressiveness)
            self.check_cancelled()      # Stop in this channel ends it here, before the inverse
            # each stem leaves its spectrogram behind before the next one is turned into a wave, and
            # goes into the pair as soon as it is made (a long song never holds both stems twice)
            primary = self.stem_wave(y_spec)
            y_spec = None
            pair = np.empty((2,) + primary.shape, dtype=primary.dtype)
            pair[0] = primary
            primary = None
            secondary = self.stem_wave(v_spec)
            v_spec = None
            if secondary.shape != pair.shape[1:] or secondary.dtype != pair.dtype:
                return np.stack((pair[0], secondary))
            pair[1] = secondary
            return pair

        return self.channels_apart(mix, lambda: None, run_one)

    def inference_bar(self, total_iterations):
        """The progress bar during the network's batches, from VR's own count (UVR5's: its TTA pass
        counts against a total of its own). With Process Left and Right Separately each channel that
        runs has its own part of the bar, one after the other."""
        share = 0.8 / total_iterations * self.progress_value
        if self.channel_passes > 1:
            share = (0.8 * self.channel_pass + share) / self.channel_passes
        self.set_progress_bar(0.1, share)

    def read_mixture(self):
        """The mixture as the model's first read takes it (loading_mix, loading_mix_v6): at the rate of
        its top band (a v6 model: its own rate), an mp3 read again when the first read came back
        silent, a mono file as two equal channels. (2, samples), float32."""
        audio_file = spec_utils.write_array_to_mem(self.audio_file, subtype=self.wav_type_set)
        is_mp3 = audio_file.endswith(".mp3") if isinstance(audio_file, str) else False
        if is_vr6_model(self.model_run):
            sr = self.vr6_sample_rate()
            wave, _ = load_audio(audio_file, sr=sr, mono=False, dtype=np.float32)
        else:
            bp = self.mp.param["band"][len(self.mp.param["band"])]
            sr = bp["sr"]
            wave, _ = load_audio(audio_file, sr=sr, mono=False, dtype=np.float32,
                                 res_type="polyphase" if c.IS_APPLE_SILICON else bp["res_type"])
        if not np.any(wave) and is_mp3:
            wave = rerun_mp3(audio_file, sr)
        if wave.ndim == 1:
            wave = np.asarray([wave, wave])
        del audio_file
        return wave

    def stem_wave(self, spec):
        """A stem's spectrogram as a wave (channels, samples) at 44.1 kHz, the rate the stems are written at."""
        wave = self.spec_to_wav(spec)
        if self.model_samplerate != 44100:
            wave = librosa.resample(wave, orig_sr=self.model_samplerate, target_sr=44100)
        return wave

    def loading_mix(self, wave=None):
        """The band spectrograms of the mixture. ``wave``: the top band's wave, read already (a channel
        of Process Left and Right Separately, as dual mono): the file is not read again."""
        X_wave, X_spec_s = {}, {}
        bands_n = len(self.mp.param["band"])

        audio_file = spec_utils.write_array_to_mem(self.audio_file, subtype=self.wav_type_set) if wave is None else None
        is_mp3 = audio_file.endswith(".mp3") if isinstance(audio_file, str) else False

        for d in range(bands_n, 0, -1):
            bp = self.mp.param["band"][d]
            wav_resolution = "polyphase" if c.IS_APPLE_SILICON else bp["res_type"]

            if d == bands_n:  # high end band
                if wave is None:
                    X_wave[d], _ = load_audio(audio_file, sr=bp["sr"], mono=False, dtype=np.float32, res_type=wav_resolution)  # timed as the decode by load_audio
                else:
                    X_wave[d] = wave
                with timing.stage(timing.SPECTRAL):
                    X_spec_s[d] = spec_utils.wave_to_spectrogram(X_wave[d], bp["hl"], bp["n_fft"], self.mp, band=d, is_v51_model=self.is_vr_51_model)

                if not np.any(X_wave[d]) and is_mp3:
                    X_wave[d] = rerun_mp3(audio_file, bp["sr"])

                if X_wave[d].ndim == 1:
                    X_wave[d] = np.asarray([X_wave[d], X_wave[d]])
            else:  # lower bands
                with timing.stage(timing.PREPROCESS):
                    X_wave[d] = librosa.resample(X_wave[d + 1], orig_sr=self.mp.param["band"][d + 1]["sr"], target_sr=bp["sr"], res_type=wav_resolution)
                with timing.stage(timing.SPECTRAL):
                    X_spec_s[d] = spec_utils.wave_to_spectrogram(X_wave[d], bp["hl"], bp["n_fft"], self.mp, band=d, is_v51_model=self.is_vr_51_model)

            if d == bands_n and self.high_end_process != "none":
                self.input_high_end_h = (bp["n_fft"] // 2 - bp["crop_stop"]) + (self.mp.param["pre_filter_stop"] - self.mp.param["pre_filter_start"])
                self.input_high_end = X_spec_s[d][:, bp["n_fft"] // 2 - self.input_high_end_h:bp["n_fft"] // 2, :]

        with timing.stage(timing.SPECTRAL):
            X_spec = spec_utils.combine_spectrograms(X_spec_s, self.mp, is_v51_model=self.is_vr_51_model)
        del X_wave, X_spec_s, audio_file
        return X_spec

    def inference_vr(self, X_spec, device, aggressiveness):
        def _execute(X_mag_pad, roi_size):
            patches = (X_mag_pad.shape[2] - 2 * self.model_run.offset) // roi_size
            # Guard against batch sizes larger than the patch count (issue #1846).
            total_iterations = max(1, patches // self.batch_size) if not self.is_tta else max(1, (patches // self.batch_size) * 2)
            self.model_run.eval()
            with torch.no_grad(), directml_pace.vr_steps():
                mask = None
                written = 0
                for i in range(0, patches, self.batch_size):
                    self.check_cancelled()
                    self.progress_value += 1
                    if self.progress_value >= total_iterations:
                        self.progress_value = total_iterations
                    self.inference_bar(total_iterations)
                    # the batch of patches is cut straight from the padded magnitude, without
                    # copying every patch of the file into one array first
                    X_batch = vr_patches(X_mag_pad, i, min(i + self.batch_size, patches), roi_size, self.window_size)
                    with timing.stage(timing.INFERENCE):
                        X_batch = torch.from_numpy(X_batch).to(device)
                        pred = self.model_run.predict_mask(X_batch)
                        if not pred.size()[3] > 0:
                            raise Exception(WINDOW_SIZE_ERROR_TEXT)
                        pred = pred.detach().cpu().numpy()
                    # the mask is written in place, patch after patch, into one array sized once
                    if mask is None:
                        mask = np.zeros((pred.shape[1], pred.shape[2], patches * pred.shape[3]), dtype=pred.dtype)
                    written = vr_write_mask(mask, pred, written)
                if mask is None:
                    raise Exception(WINDOW_SIZE_ERROR_TEXT)
                assert written == mask.shape[2], "every patch of the mask was written"
            return mask

        def postprocess(mask, X_mag, phase):
            is_non_accom_stem = False
            for stem in c.NON_ACCOM_STEMS:
                if stem == self.primary_stem:
                    is_non_accom_stem = True

            with timing.stage(timing.POSTPROCESS):
                mask = spec_utils.adjust_aggr(mask, is_non_accom_stem, aggressiveness)

                if self.is_post_process:
                    mask = spec_utils.merge_artifacts(mask, thres=self.post_process_threshold)

                y_spec = mask * X_mag * phase
                v_spec = (1 - mask) * X_mag * phase
            return y_spec, v_spec

        with timing.stage(timing.SPECTRAL):
            X_mag, X_phase = spec_utils.preprocess(X_spec)
        # the magnitude and the phase carry everything from here on: the combined spectrogram
        # is let go before the network runs
        del X_spec
        n_frame = X_mag.shape[2]
        pad_l, pad_r, roi_size = spec_utils.make_padding(n_frame, self.window_size, self.model_run.offset)
        X_mag_pad = np.pad(X_mag, ((0, 0), (0, 0), (pad_l, pad_r)), mode="constant")
        X_mag_pad /= X_mag_pad.max()
        mask = _execute(X_mag_pad, roi_size)

        if self.is_tta:
            pad_l += roi_size // 2
            pad_r += roi_size // 2
            X_mag_pad = np.pad(X_mag, ((0, 0), (0, 0), (pad_l, pad_r)), mode="constant")
            X_mag_pad /= X_mag_pad.max()
            mask_tta = _execute(X_mag_pad, roi_size)
            mask_tta = mask_tta[:, :, roi_size // 2:]
            mask = (mask[:, :, :n_frame] + mask_tta[:, :, :n_frame]) * 0.5
        else:
            mask = mask[:, :, :n_frame]
        # the padded magnitude has done its work once the mask exists
        del X_mag_pad

        with timing.stage(timing.POSTPROCESS):
            # the complex exponential of the phase is computed once for both stems, which
            # saves a spectrogram sized complex temporary. Each stem is the same products
            # in the same order. The phase array is not needed once its exponential exists.
            phase = np.exp(1.j * X_phase)
        del X_phase
        y_spec, v_spec = postprocess(mask, X_mag, phase)
        return y_spec, v_spec

    # ------------------------------------------------------------------ vocal-remover v6
    def vr6_sample_rate(self) -> int:
        """The rate a v6 model listens at (build_vr_model sets it on the model)."""
        sr = int(getattr(self.model_run, "sample_rate", 0) or 0)
        if not sr:
            sr = int(self.mp.param["sr"]) if self.mp is not None else VR6_DEFAULT_SAMPLE_RATE
        return sr

    def loading_mix_v6(self, wave=None):
        """The one full band complex spectrogram a v6 model works on (tsurumeso inference.py:
        librosa.load at the model's rate, mono duplicated, librosa.stft at the model's n_fft and hop).
        ``wave``: the mixture read already at that rate (a channel of Process Left and Right Separately,
        as dual mono)."""
        model = self.model_run
        if wave is not None:
            X_wave, audio_file = wave, None
        else:
            audio_file = spec_utils.write_array_to_mem(self.audio_file, subtype=self.wav_type_set)
            is_mp3 = audio_file.endswith(".mp3") if isinstance(audio_file, str) else False
            sr = self.vr6_sample_rate()
            X_wave, _ = load_audio(audio_file, sr=sr, mono=False, dtype=np.float32)      # timed as the decode by load_audio
            if not np.any(X_wave) and is_mp3:
                X_wave = rerun_mp3(audio_file, sr)
        if X_wave.ndim == 1:
            X_wave = np.asarray([X_wave, X_wave])
        with timing.stage(timing.SPECTRAL):
            X_spec = spec_utils.wave_to_spectrogram_old(X_wave, model.hop_length, model.n_fft)
        del X_wave, audio_file
        return X_spec

    def inference_vr6(self, X_spec, device):
        """tsurumeso v6 Separator.separate / separate_tta: the spectrogram scaled by its peak
        magnitude, cut into window sized patches, a mask for each stem predicted (the magnitude
        goes in for a magnitude model, the complex spectrogram for a complex one), the stems as
        the input spectrogram times each mask. No aggression, post process or high end mirroring:
        the v6 network has none of them, and its mask is per stem rather than one and its inverse."""
        model = self.model_run

        def _execute(X_pad, roi_size):
            patches = (X_pad.shape[2] - 2 * model.offset) // roi_size
            total_iterations = max(1, patches // self.batch_size) if not self.is_tta else max(1, (patches // self.batch_size) * 2)
            model.eval()
            with torch.no_grad(), directml_pace.vr_steps():
                mask = None
                written = 0
                for i in range(0, patches, self.batch_size):
                    self.check_cancelled()
                    self.progress_value += 1
                    if self.progress_value >= total_iterations:
                        self.progress_value = total_iterations
                    self.inference_bar(total_iterations)
                    X_batch = vr_patches(X_pad, i, min(i + self.batch_size, patches), roi_size, self.window_size)
                    with timing.stage(timing.INFERENCE):
                        X_batch = torch.from_numpy(X_batch).to(device)
                        if not model.is_complex:
                            X_batch = torch.abs(X_batch)
                        pred = model.predict_mask(X_batch)
                        if not pred.size()[3] > 0:
                            raise Exception(WINDOW_SIZE_ERROR_TEXT)
                        pred = pred.detach().cpu().numpy()
                    if mask is None:
                        mask = np.zeros((pred.shape[1], pred.shape[2], patches * pred.shape[3]), dtype=pred.dtype)
                    written = vr_write_mask(mask, pred, written)
                if mask is None:
                    raise Exception(WINDOW_SIZE_ERROR_TEXT)
                assert written == mask.shape[2], "every patch of the mask was written"
            return mask

        n_frame = X_spec.shape[2]
        # the reference divides by the peak magnitude of the unpadded spectrogram (its TTA branch
        # takes the maximum of the complex array, a quirk that is not reproduced: the magnitude is
        # what the network was trained on)
        peak = np.abs(X_spec).max()
        if not peak > 0:
            peak = 1.0
        pad_l, pad_r, roi_size = spec_utils.make_padding(n_frame, self.window_size, model.offset)
        X_pad = np.pad(X_spec, ((0, 0), (0, 0), (pad_l, pad_r)), mode="constant")
        X_pad /= peak
        mask = _execute(X_pad, roi_size)

        if self.is_tta:
            pad_l += roi_size // 2
            pad_r += roi_size // 2
            X_pad = np.pad(X_spec, ((0, 0), (0, 0), (pad_l, pad_r)), mode="constant")
            X_pad /= peak
            mask_tta = _execute(X_pad, roi_size)
            mask_tta = mask_tta[:, :, roi_size // 2:]
            mask = (mask[:, :, :n_frame] + mask_tta[:, :, :n_frame]) * 0.5
        else:
            mask = mask[:, :, :n_frame]
        del X_pad

        with timing.stage(timing.POSTPROCESS):
            if model.is_complex:
                y_spec = X_spec * mask[:2]
                v_spec = X_spec * mask[2:]
            else:
                X_mag = np.abs(X_spec)
                phase = np.exp(1.j * np.angle(X_spec))
                y_spec = X_mag * mask[:2] * phase
                v_spec = X_mag * mask[2:] * phase
        return y_spec, v_spec

    def spec_to_wav(self, spec):
        with timing.stage(timing.SPECTRAL):
            if getattr(self, "vr6_hop", None):
                # a v6 model works on the one full band spectrogram: the plain inverse at its hop
                return spec_utils.spectrogram_to_wave_old(spec, hop_length=self.vr6_hop)
            if self.high_end_process.startswith("mirroring") and isinstance(self.input_high_end, np.ndarray) and self.input_high_end_h:
                input_high_end_ = spec_utils.mirroring(self.high_end_process, spec, self.input_high_end, self.mp)
                wav = spec_utils.cmb_spectrogram_to_wave(spec, self.mp, self.input_high_end_h, input_high_end_, is_v51_model=self.is_vr_51_model)
            else:
                wav = spec_utils.cmb_spectrogram_to_wave(spec, self.mp, is_v51_model=self.is_vr_51_model)
        return wav


def vr_patches(X_mag_pad: np.ndarray, first: int, last: int, roi_size: int, window_size: int) -> np.ndarray:
    """Patches ``first`` to ``last`` (exclusive) of the padded magnitude as one (n, c, f, window) array."""
    count = last - first
    out = np.empty((count, X_mag_pad.shape[0], X_mag_pad.shape[1], window_size), dtype=X_mag_pad.dtype)
    for n, i in enumerate(range(first, last)):
        start = i * roi_size
        out[n] = X_mag_pad[:, :, start:start + window_size]
    return out


def vr_write_mask(mask: np.ndarray, pred: np.ndarray, written: int) -> int:
    """Write a batch of predicted patches (n, c, f, roi) into ``mask`` after column ``written``.

    The same as concatenating the patches of each batch along the time axis and the
    batches after each other, without building the two lists of copies."""
    n, c, f, t = pred.shape
    mask[:, :, written:written + n * t] = pred.transpose(1, 2, 0, 3).reshape(c, f, n * t)
    return written + n * t


def rerun_mp3(audio_file, sample_rate=44100):
    track_length = int(get_duration(audio_file))
    return load_audio(audio_file, sr=sample_rate, mono=False, duration=track_length)[0]


def vr_denoiser(X, device, hop_length=1024, n_fft=2048, cropsize=256, is_deverber=False, model_path=None,
                model_cache: ModelCache | None = None):
    """The UVR-DeNoise-Lite and UVR-DeEcho-DeReverb helper models (UVR5 separate.vr_denoiser)."""
    batchsize = 4

    if is_deverber:
        nout, nout_lstm = 64, 128
        mp = ModelParameters(os.path.join(_vr_params_dir(), "4band_v3.json"))
        n_fft = mp.param["bins"] * 2
    else:
        mp = None
        hop_length = 1024
        nout, nout_lstm = 16, 128

    def loader():
        model = nets_new.CascadedNet(n_fft, nout=nout, nout_lstm=nout_lstm)
        model.load_state_dict(load_checkpoint(model_path, map_location="cpu"))
        model.to(device)
        model.eval()
        return model

    key = ("vr_helper", str(model_path), str(device), n_fft, nout, nout_lstm)
    model = model_cache.get_or_load(key, loader) if model_cache is not None else loader()

    if mp is None:
        X_spec = spec_utils.wave_to_spectrogram_old(X, hop_length, n_fft)
    else:
        X_spec = loading_mix(X.T, mp)

    X_mag = np.abs(X_spec)
    X_phase = np.angle(X_spec)

    n_frame = X_mag.shape[2]
    pad_l, pad_r, roi_size = spec_utils.make_padding(n_frame, cropsize, model.offset)
    X_mag_pad = np.pad(X_mag, ((0, 0), (0, 0), (pad_l, pad_r)), mode="constant")
    X_mag_pad /= X_mag_pad.max()

    patches = (X_mag_pad.shape[2] - 2 * model.offset) // roi_size

    model.eval()
    with torch.no_grad(), directml_pace.vr_steps():
        mask = None
        written = 0
        for i in range(0, patches, batchsize):
            X_batch = vr_patches(X_mag_pad, i, min(i + batchsize, patches), roi_size, cropsize)
            with timing.stage(timing.INFERENCE):
                # the network takes single precision. The De-mudder's Phase Rotate hands over a
                # float64 song, so it
                # is cast here as MDX-Net casts its own input. A float32 song is not touched.
                X_batch = torch.from_numpy(X_batch).to(device=device, dtype=torch.float32)
                pred = model.predict_mask(X_batch)
                pred = pred.detach().cpu().numpy()
            if mask is None:
                mask = np.zeros((pred.shape[1], pred.shape[2], patches * pred.shape[3]), dtype=pred.dtype)
            written = vr_write_mask(mask, pred, written)
        if mask is None:
            raise ValueError("the audio is too short for the helper model")

    mask = mask[:, :, :n_frame]

    if is_deverber:
        # the complex exponential of the phase once for both stems (see inference_vr)
        phase = np.exp(1.j * X_phase)
        v_spec = mask * X_mag * phase
        y_spec = (1 - mask) * X_mag * phase
    else:
        v_spec = (1 - mask) * X_mag * np.exp(1.j * X_phase)

    if mp is None:
        wave = spec_utils.spectrogram_to_wave_old(v_spec, hop_length=1024)
    else:
        wave = spec_utils.cmb_spectrogram_to_wave(v_spec, mp, is_v51_model=True).T

    wave = spec_utils.match_array_shapes(wave, X)

    if is_deverber:
        wave_2 = spec_utils.cmb_spectrogram_to_wave(y_spec, mp, is_v51_model=True).T
        wave_2 = spec_utils.match_array_shapes(wave_2, X)
        return wave, wave_2
    return wave


def loading_mix(X, mp):
    """Band split an in memory mix (UVR5 separate.loading_mix, used by the de reverb helper)."""
    X_wave, X_spec_s = {}, {}
    bands_n = len(mp.param["band"])

    for d in range(bands_n, 0, -1):
        bp = mp.param["band"][d]
        wav_resolution = "polyphase" if c.IS_APPLE_SILICON else ("polyphase" if not c.IS_MACOS else bp["res_type"])

        if d == bands_n:
            X_wave[d] = X
        else:
            X_wave[d] = librosa.resample(X_wave[d + 1], orig_sr=mp.param["band"][d + 1]["sr"], target_sr=bp["sr"], res_type=wav_resolution)

        X_spec_s[d] = spec_utils.wave_to_spectrogram(X_wave[d], bp["hl"], bp["n_fft"], mp, band=d, is_v51_model=True)

    X_spec = spec_utils.combine_spectrograms(X_spec_s, mp)
    del X_wave, X_spec_s
    return X_spec
