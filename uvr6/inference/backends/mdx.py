"""MDX-Net backend for the classic ONNX and .ckpt models (UVR5 separate.SeperateMDX).

Chunked STFT inference with a Hann overlap window, optional denoise by
double inference, volume compensation, pitch shift round trip, frequency
cutoff matching and the De-mudder. The demix loop is UVR5's.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from uvr6 import constants as c
from uvr6.archs.mdx_net import mdxnet as MdxnetSet
from uvr6.archs.mdx_net.tfc_tdf_v3 import STFT
from uvr6.audio import spec_utils
from uvr6.audio.io import prepare_mix
from uvr6.inference import messages as M
from uvr6.translate import tr
from uvr6.inference import timing
from uvr6.inference.backends.base import Separator
from uvr6.inference.backends.chain_runner import process_secondary_model
from uvr6.inference.backends.vr import vr_denoiser
from uvr6.inference.checkpoint import load_checkpoint


# The CPU memory arena of ONNX Runtime, for the sessions that run on the CPU provider. With the
# default arena the session of a 56 MB MDX-Net model grows the process by about 1 GB on its
# first run and another 1 GB on its second (the second run's memory pattern does not fit the
# first run's blocks) and never gives it back. Without the arena every node's buffers come from
# malloc and go back after the run, which keeps the memory low and costs about 15 % of the
# speed. With the arena kept and the memory pattern planning turned off, the speed is the
# default's and the growth stops at about half. The allocation strategy does not touch the
# graph, the kernels or their order: the output is the same to the bit either way. True keeps
# the arena without the planning, False turns the arena off (see _session_options).
ORT_CPU_MEM_ARENA = True


def card_index(device):
    """The number of the card of a device, given as a torch.device or as its name ("cuda", "cuda:1"). None when
    the name carries no number. (A name's own .index is the text method, never a number.)"""
    try:
        return torch.device(device).index
    except Exception:  # noqa: BLE001
        return None


def ort_gpu_providers(names, device) -> list:
    """The providers of a GPU session, with what ONNX Runtime's defaults leave out: the card
    the user chose (a name alone means the first card), a memory arena that grows by what is asked
    instead of doubling, and, when the GPU memory guard is on, the guard's limit: torch's own limit does not
    reach ONNX Runtime's memory, so the session could still spill into system memory. None of it changes a
    sample."""
    from uvr6.inference import gpu_guard

    out = []
    for name in names:
        if name == "CUDAExecutionProvider":
            index = card_index(device)
            options = {"arena_extend_strategy": "kSameAsRequested"}
            if index is not None:
                options["device_id"] = int(index)
            cap = gpu_guard.cap_bytes(index)
            if cap > 0 and gpu_guard.can_lift():
                # only inside a guard that can come off again (Auto's): the limit must never end a run ONNX
                # Runtime finished before it had one (GPU Safe Mode's guard and a small card's stay)
                options["gpu_mem_limit"] = int(cap)
            out.append((name, options))
        else:
            out.append(name)
    return out


def _session_options(arena: bool):
    """The session options of the MDX-Net ORT path on the CPU provider (see ORT_CPU_MEM_ARENA).

    With the arena off the memory pattern setting is left alone (it plans arena blocks, so there
    is nothing for it to plan). With the arena on, the memory pattern planning is turned off so
    the arena stops growing from run to run."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    if arena:
        options.enable_mem_pattern = False
    else:
        options.enable_cpu_mem_arena = False
    # ORT's worker threads keep spinning after a run, by default, on the same cores torch's threads
    # take for the next chunk's STFT, which slows that STFT down, so the spinning is off. The
    # partitioning of the work, which decides the reduction orders, is intra_op_num_threads,
    # unchanged.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return options


def window_multiply(tar_waves: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """numpy's ``tar_waves[..., :L] *= window`` for a float32 tar_waves and a float64 window.

    numpy computes that product in float64 and rounds it back to float32 (round to nearest even),
    and so does this: two separate operations, never a fused multiply add."""
    return (tar_waves.double() * window).float()


def window_add(divider: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """numpy's ``divider[..., s:e] += window`` for a float32 divider and a float64 window: the sum
    in float64, rounded back to float32."""
    return (divider.double() + window).float()


class DeviceBlend:
    """The overlap accumulation on the device (CPU, CUDA, ROCm): the network's output stays a
    tensor, the float64 window arithmetic runs in double on the device (window_multiply,
    window_add, numpy's casting to the bit) and the trimmed result comes back to the host once.
    UVR5 copied every chunk's output out and summed in numpy, a synchronization per chunk."""

    def __init__(self, separator: "MDXSeparator", n: int):
        self.separator = separator
        device = separator.device
        self.result = torch.zeros((1, 2, n), dtype=torch.float32, device=device)
        self.divider = torch.zeros((1, 2, n), dtype=torch.float32, device=device)

    def window(self, length: int):
        return self.separator.device_overlap_window(length)

    def add(self, tar_waves: torch.Tensor, window, start: int, end: int) -> None:
        length = end - start
        if window is not None:
            tar_waves = window_multiply(tar_waves[..., :length], window)
            self.divider[..., start:end] = window_add(self.divider[..., start:end], window)
        else:
            tar_waves = tar_waves[..., :length]
            self.divider[..., start:end] += 1
        self.result[..., start:end] += tar_waves

    def finish(self, trim: int, length: int) -> np.ndarray:
        # The trimmed edges have no window coverage, so the divide gives inf or nan there (as
        # numpy's did, under np.errstate) and the trim removes them.
        tar_waves = self.result / self.divider
        return tar_waves[0, :, trim:-trim][:, :length].cpu().numpy()


class HostBlend:
    """The overlap accumulation on the host, for a device without float64 (Apple's MPS): the
    network runs on the device, each chunk's output comes back to the host and numpy blends it
    with the float64 Hann window exactly as UVR5 did (``*=`` and ``+=`` on a
    float32 array with a float64 window compute in double and round back). The window never
    goes to the device, so nothing float64 does."""

    def __init__(self, separator: "MDXSeparator", n: int):
        self.separator = separator
        self.result = np.zeros((1, 2, n), dtype=np.float32)
        self.divider = np.zeros((1, 2, n), dtype=np.float32)

    def window(self, length: int):
        return self.separator.overlap_window(length)

    def add(self, tar_waves: torch.Tensor, window, start: int, end: int) -> None:
        length = end - start
        tar_waves = tar_waves.cpu().numpy()
        if window is not None:
            tar_waves[..., :length] *= window
            self.divider[..., start:end] += window
        else:
            self.divider[..., start:end] += 1
        self.result[..., start:end] += tar_waves[..., :length]

    def finish(self, trim: int, length: int) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            tar_waves = self.result / self.divider
        return tar_waves[0, :, trim:-trim][:, :length]


def load_mdx_ckpt(model_path: str):
    """A Lightning checkpoint of ConvTDFNet, loaded without Lightning.

    ``weights_only=False`` only skips torch's safe mode, which parses such a file whole before
    refusing it: the restricted load of ``load_checkpoint`` reads it, never a full unpickle. The
    parameters must have come out as plain values (a file that keeps them in a class of its own
    cannot be read without running that class, and is refused)."""
    from uvr6.inference.checkpoint import UnsafeModelFile, last_left_out

    ckpt = load_checkpoint(model_path, map_location="cpu", weights_only=False)
    model_params = ckpt.get("hyper_parameters") if isinstance(ckpt, dict) else None
    if not isinstance(model_params, dict):
        raise UnsafeModelFile(model_path, last_left_out())
    model = MdxnetSet.ConvTDFNet(**model_params)
    state = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state, strict=False)
    model.eval()
    return model, model_params


ORT_CPU_PROVIDER = "CPUExecutionProvider"


def _device_type(device) -> str:
    from uvr6.inference import capabilities

    return capabilities.device_type(device)


def load_mdx_onnx_as_torch(model_path: str):
    from onnx import load as onnx_load
    from onnx2pytorch import ConvertModel

    model = ConvertModel(onnx_load(model_path))
    model.eval()
    return model


class MDXSeparator(Separator):
    def separate(self):
        samplerate = 44100

        if self.mdx_segment_size == c.DEFAULT:
            self.mdx_segment_size = self.dim_t

        # the Pre-process Model, for an instrument model only (uvr6.inference.preproc): None otherwise
        pre_proc_model = getattr(self, "pre_proc_model", None)
        inst_mix = None

        if pre_proc_model:
            # the instrument comes from the run on the vocal model's instrumental, its complement from
            # the song (below). Never cached: a later use of this model expects the run on the song.
            self.start_inference_console_write()
            inst_mix = self.pre_proc_instrumental(pre_proc_model)
            self.load_model()                   # after the vocal model, which may have displaced it
            mix = prepare_mix(self.audio_file)
            source = self.demix(inst_mix)
            if isinstance(source, dict):        # the De-mudder's pair: only the instrument is kept
                source = source[c.PRIMARY_STEM]
            self.demud_plain = None
            source = spec_utils.match_array_shapes(np.asarray(source), mix)
            self.process_iteration()
            self.write_to_console(tr(M.DONE), base_text="")
        elif self.primary_model_name == self.model_basename and isinstance(self.primary_sources, tuple):
            mix, source = self.primary_sources
            self.load_cached_sources()
        else:
            self.start_inference_console_write()
            self.load_model()
            self.running_inference_console_write()
            mix = prepare_mix(self.audio_file)

            source = self.demix(mix)
            mdx_net_cut = True if self.primary_stem in c.MDX_NET_FREQ_CUT and self.is_match_frequency_pitch else False

            if not isinstance(source, np.ndarray):
                if isinstance(source, dict):
                    self.secondary_source = self.demix(source[c.SECONDARY_STEM], is_match_mix=True).T if mdx_net_cut else source[c.SECONDARY_STEM].T
                    if getattr(self, "demud_plain", None) is not None and self.secondary_stem == c.INST_STEM:
                        # a Vocals model: the instrumental before the De-mudder is made the way a run
                        # without the De-mudder makes it (see the second stem below)
                        plain_mix = self.demix(self.match_frequency_pitch(mix), is_match_mix=True) if mdx_net_cut else self.match_frequency_pitch(mix)
                        vocals = source[c.PRIMARY_STEM]
                        self.demud_plain = (spec_utils.invert_stem(plain_mix, vocals) if self.is_invert_spec else plain_mix.T - vocals.T).T
                    source = source[c.PRIMARY_STEM]

            if not self.is_vocal_split_model:
                self.cache_source((mix, source))

            self.write_to_console(tr(M.DONE), base_text="")

        mdx_net_cut = True if self.primary_stem in c.MDX_NET_FREQ_CUT and self.is_match_frequency_pitch else False

        if self.is_secondary_model_activated and self.secondary_model:
            self.secondary_source_primary, self.secondary_source_secondary = process_secondary_model(
                self.secondary_model, self.process_data, main_process_method=self.process_method, main_model_primary=self.primary_stem)

        if not self.is_primary_stem_only:
            secondary_stem_path = os.path.join(self.export_path, f"{self.audio_file_base}_({self.secondary_stem}).wav")
            if not isinstance(self.secondary_source, np.ndarray):
                raw_mix = self.demix(self.match_frequency_pitch(mix), is_match_mix=True) if mdx_net_cut else self.match_frequency_pitch(mix)
                with timing.stage(timing.POSTPROCESS):
                    self.secondary_source = spec_utils.invert_stem(raw_mix, source) if self.is_invert_spec else raw_mix.T - source.T
            self.secondary_source_map = self.final_process(secondary_stem_path, self.secondary_source, self.secondary_source_secondary, self.secondary_stem, samplerate)

            if self.is_demucs_pre_proc_model_inst_mix and isinstance(inst_mix, np.ndarray) and not self.is_4_stem_ensemble:
                self.write_pre_proc_inst_mixture(inst_mix, source, samplerate)

        if not self.is_secondary_stem_only:
            primary_stem_path = os.path.join(self.export_path, f"{self.audio_file_base}_({self.primary_stem}).wav")
            if not isinstance(self.primary_source, np.ndarray):
                self.primary_source = source.T
            self.primary_source_map = self.final_process(primary_stem_path, self.primary_source, self.secondary_source_primary, self.primary_stem, samplerate)

        secondary_sources = {**self.primary_source_map, **self.secondary_source_map}
        self.process_vocal_split_chain(secondary_sources)

        if self.is_secondary_model or self.is_pre_proc_model:
            return secondary_sources

    # ------------------------------------------------------------------ model
    def load_model(self) -> None:
        device = self.device
        # the loaders below keep no reference to this separator: kept in self._network they would make a
        # cycle, and each file's separator, with its song sized arrays, would wait for a garbage collection
        model_path, run_type, cache = self.model_path, list(self.run_type), self.model_cache
        if self.is_mdx_ckpt:
            def loader():
                model, model_params = load_mdx_ckpt(model_path)
                return model.to(device), model_params

            key = ("mdx_ckpt", self.model_path, str(device))
            model, model_params = self.model_cache.get_or_load(key, loader)
            self.dim_c, self.hop = model_params["dim_c"], model_params["hop_length"]
            self.model_run = model
            self._network = (key, loader, lambda item: item[0])
            return

        use_ort = (self.mdx_segment_size == self.dim_t and not self.is_other_gpu and self.is_use_onnx_runtime)
        on_gpu = _device_type(device) != "cpu"
        if use_ort and on_gpu and self.run_type[0] == ORT_CPU_PROVIDER:
            # this ONNX Runtime has no provider for the selected GPU (the ROCm and Apple builds)
            use_ort = False
            self._note_ort_without_gpu("has no GPU provider for this device")
        if use_ort:
            def loader():
                import onnxruntime as ort

                if run_type == ["CPUExecutionProvider"]:
                    # the CPU provider gets explicit session options (the memory arena, see
                    # ORT_CPU_MEM_ARENA)
                    return ort.InferenceSession(model_path, _session_options(ORT_CPU_MEM_ARENA), providers=run_type)
                try:
                    return ort.InferenceSession(model_path, providers=ort_gpu_providers(run_type, device))
                except Exception as e:  # noqa: BLE001
                    # an ONNX Runtime that will not take the options (another version, another provider build):
                    # the session is made the plain way, by the providers' names alone
                    import logging

                    logging.getLogger(__name__).warning(
                        "ONNX Runtime did not take the GPU provider's options (%s), it is started without them", e)
                    index = card_index(device)
                    plain = [(name, {"device_id": int(index)}) if name == "CUDAExecutionProvider" and index is not None
                             else name for name in run_type]
                    return ort.InferenceSession(model_path, providers=plain)

            # the guard's limit is part of the key: lifted, the session is made again without it
            from uvr6.inference import gpu_guard as _guard

            # (whether it has a limit, not the limit's bytes: those differ by a little at every Start, and the
            # session kept between jobs would be made anew each time)
            limited = _guard.cap_bytes(card_index(device)) > 0 and _guard.can_lift()
            ort_key = ("mdx_ort", model_path, tuple(run_type), str(device), "limited" if limited else "free")
            session = cache.get_or_load(ort_key, loader)
            if on_gpu and session.get_providers()[0] == ORT_CPU_PROVIDER:
                # the GPU provider is listed but could not start (its CUDA or cuDNN libraries are
                # missing or of another version) and ONNX Runtime went to the CPU without a word
                use_ort = False
                self._note_ort_without_gpu(f"could not start {self.run_type[0]}")
            else:
                # the session is asked of the cache at every chunk and never held here: a GPU
                # session the Denoise Model's network displaces is let go by the cache, and a reference held
                # in this function would keep it alive beside that network while the next file builds a second one
                del session
                self.model_run = lambda spek: cache.get_or_load(ort_key, loader).run(None, {"input": spek.cpu().numpy()})[0]
                self._network = None
        if not use_ort:
            def loader():
                return load_mdx_onnx_as_torch(model_path).to(device)

            key = ("mdx_onnx_torch", self.model_path, str(device))
            self.model_run = self.model_cache.get_or_load(key, loader)
            self._network = (key, loader, lambda item: item)

    def refresh_model(self) -> None:
        """Ask the cache for this file's network again, right before a pass that runs it after
        another network had its turn (the error it avoids:
        "Input type (torch.cuda.FloatTensor) and weight type (torch.FloatTensor) should be the
        same"). The cache holds one network: when the Denoise Model's helper network displaces this
        one, the cache parks it in host memory in place, and the De-mudder's reruns would run a
        network whose weights are on the CPU. Asked again, a held network is simply returned and a
        parked one moves back to its device (Demucs does the same before each demix, see _network
        there). The weights are the same, so the result is the same."""
        network = getattr(self, "_network", None)
        if network is None:
            return
        key, loader, unwrap = network
        self.model_run = unwrap(self.model_cache.get_or_load(key, loader))

    def _note_ort_without_gpu(self, reason: str) -> None:
        """GPU Conversion is on and ONNX Runtime cannot use the GPU: the model never runs on the
        CPU for that. It is converted and run on the GPU through PyTorch (the path a changed
        segment size takes), and the Process Log says so."""
        from uvr6.inference import process_log

        process_log.LOG.line(f"compatibility: ONNX Runtime {reason}. {self.model_basename} runs on the GPU through "
                             f"PyTorch instead, not on the CPU.")

    def initialize_model_settings(self) -> None:
        self.n_bins = self.n_fft // 2 + 1
        self.trim = self.n_fft // 2
        self.chunk_size = self.hop * (self.mdx_segment_size - 1)
        self.gen_size = self.chunk_size - 2 * self.trim
        # one STFT (and one window on the device) for every demix pass of this file
        key = (self.n_fft, self.hop, self.dim_f, str(self.device))
        if getattr(self, "_stft_key", None) != key:
            self.stft = STFT(self.n_fft, self.hop, self.dim_f, self.device)
            self._stft_key = key

    def overlap_window(self, length: int) -> np.ndarray:
        """The Hann window that blends one chunk into the next, (1, 2, length), built once per length."""
        windows = self.__dict__.setdefault("_overlap_windows", {})
        window = windows.get(length)
        if window is None:
            window = np.tile(np.hanning(length)[None, None, :], (1, 2, 1))
            windows[length] = window
        return window

    def device_overlap_window(self, length: int) -> torch.Tensor:
        """overlap_window(length) as a tensor on the device, built once per length. It is
        np.hanning's float64 and stays float64: the chunk loop reproduces numpy's float32 times
        float64 arithmetic with it (see _demix_core)."""
        windows = self.__dict__.setdefault("_device_overlap_windows", {})
        key = (length, str(self.device))
        window = windows.get(key)
        if window is None:
            window = torch.from_numpy(self.overlap_window(length)).to(self.device)
            windows[key] = window
        return window

    # ------------------------------------------------------------------ inference
    def demix(self, mix, is_match_mix=False, is_demud=False):
        self.initialize_model_settings()
        is_bare_stem = c.NO_STEM not in self.primary_stem_native and self.primary_stem_native != c.INST_STEM
        org_mix = mix
        comp_valu = self.compensate
        is_calculate_comp = False if is_match_mix or is_bare_stem else self.is_calculate_comp
        chunk_add = 3 if self.demudder_method == c.DEMUD_COMBINE_METHODS else 2

        if is_match_mix:
            chunk_size = self.hop * (256 - 1)
            overlap = 0.02
        else:
            chunk_size = self.chunk_size
            overlap = self.overlap_mdx
            if self.is_pitch_change:
                with timing.stage(timing.PREPROCESS):
                    mix, sr_pitched = spec_utils.change_pitch_semitones(mix, 44100, semitone_shift=-self.semitone_shift)

        if not is_match_mix:
            # the Denoise Model's network may have run since the last pass (it ends every pass,
            # the De-mudder's reruns included) and displaced this one: see refresh_model
            self.refresh_model()

        def core(mix_in):
            return self._demix_core(mix_in, chunk_size, overlap, is_match_mix, chunk_add)

        # the match mix pass has no model in it (the STFT and back), so it is never augmented
        tar_waves = core(mix) if is_match_mix else self.augmented(mix, core)
        source = tar_waves[:, 0:None]

        with timing.stage(timing.POSTPROCESS):
            if self.is_pitch_change and not is_match_mix:
                source = self.pitch_fix(source, sr_pitched, org_mix)

            if is_calculate_comp:
                comp_valu = spec_utils.calculate_comp_level(spec_utils.match_array_shapes(source, org_mix), org_mix, set_comp=self.compensate)

            source = source if is_match_mix else source * comp_valu

        if self.is_denoise_model and not is_match_mix:
            if c.NO_STEM in self.primary_stem_native or self.primary_stem_native == c.INST_STEM:
                if org_mix.shape[1] != source.shape[1]:
                    source = spec_utils.match_array_shapes(source, org_mix)
                source = org_mix - vr_denoiser(org_mix - source, self.device, model_path=self.DENOISER_MODEL, model_cache=self.model_cache)
            else:
                source = vr_denoiser(source, self.device, model_path=self.DENOISER_MODEL, model_cache=self.model_cache)

        if is_demud:
            source = spec_utils.match_array_shapes(source, org_mix)
            source = source if is_bare_stem else org_mix - source
            return source

        if self.is_demud and not is_match_mix and not self.is_vocal_split_model:
            self.write_to_console(tr(" De-mudding Instrumental stem..."), base_text="")

            inst_source = org_mix - spec_utils.match_array_shapes(source, org_mix) if is_bare_stem else source
            inst_source = spec_utils.match_array_shapes(inst_source, org_mix)
            bare_source = org_mix - inst_source
            if self.demudder_method == c.DEMUD_COMBINE_METHODS:
                phase_app_mix = spec_utils.demud_processor(org_mix, inst_source, demudder_method=c.DEMUD_PHASE_ROTATE)
                phase_app_inv_mix = spec_utils.demud_processor(org_mix, inst_source, demudder_method=c.DEMUD_PHASE_INVERT)
                phase_stem_remix = self.demix(phase_app_mix, is_demud=True)
                phase_stem_inv = self.demix(phase_app_inv_mix, is_demud=True)
                bare_stem_list = [bare_source, phase_stem_remix, phase_stem_inv]
                phase_stem = spec_utils.average_audio(bare_stem_list, is_demud=True)
            else:
                phase_app_mix = spec_utils.demud_processor(org_mix, inst_source, demudder_method=self.demudder_method)
                phase_stem = self.demix(phase_app_mix, is_demud=True)

            # the de-mudded instrumental: the song without the vocals of the reruns. (UVR5 wrote the
            # reruns' vocals themselves as the Instrumental of a Vocals model.)
            source = org_mix - spec_utils.match_array_shapes(phase_stem, org_mix)
            # the instrumental of the first pass is kept for the De-mudder switch of the results player
            self.demud_plain = inst_source

            if is_bare_stem:
                source = {c.PRIMARY_STEM: bare_source, c.SECONDARY_STEM: source}
            else:
                source = {c.PRIMARY_STEM: source, c.SECONDARY_STEM: bare_source}

        return source

    def blend_class(self):
        """Where this file's chunks are blended: on the device when it has float64 (CPU, CUDA,
        ROCm), on the host when it does not (MPS). Asked once per demix, cached per process, and
        noted in the Process Log once per separator."""
        from uvr6.inference import capabilities, process_log

        if capabilities.supports(self.device, "float64"):
            return DeviceBlend
        if not self.__dict__.get("_host_blend_noted"):
            from uvr6.inference.recovery import backend_name

            self._host_blend_noted = True
            name = backend_name(capabilities.device_type(self.device))
            process_log.LOG.line(f"compatibility: {name} does not support the required float64 helper operation (the "
                                 f"overlap window blend). UVR used its compatible CPU overlap path while keeping model "
                                 f"inference on {name}.")
        return HostBlend

    # A song whose blend buffers would take more than this share of the graphics card's memory is
    # blended in main memory (HostBlend) and sent up a chunk at a time: the
    # mixture, the result, the divider and the quotient are each as long as the song, about 210 MB
    # each for ten minutes, so a long DJ mix would run out of memory on a 4 to 8 GB card.
    # HostBlend gives the same output to the bit.
    HOST_BLEND_SHARE = 0.10
    HOST_BLEND_BUFFERS = 5                  # the mixture, result, divider, quotient, a trim copy
    HOST_BLEND_OTHER_SECONDS = 15 * 60      # a device whose memory cannot be read (DirectML)

    def blend_on_host(self, n: int) -> bool:
        """Whether this many samples are blended in main memory instead of on the device."""
        kind = _device_type(self.device)
        if kind == "cpu":
            return False
        data = getattr(self, "model_data", None)
        if getattr(data, "is_blend_on_host", False):
            return True         # the card ran out of memory with the sums on it (performance.reduce_memory)
        need = self.HOST_BLEND_BUFFERS * 2 * n * 4
        total = None
        if kind == "cuda":
            try:
                total = torch.cuda.mem_get_info(torch.device(self.device))[1]
            except Exception:  # noqa: BLE001
                total = None
        if total:
            on_host = need > self.HOST_BLEND_SHARE * total
        else:
            on_host = n > self.HOST_BLEND_OTHER_SECONDS * 44100
        if on_host and not self.__dict__.get("_long_blend_noted"):
            from uvr6.inference import process_log

            self._long_blend_noted = True
            process_log.LOG.line(f"memory: a long input ({n / 44100 / 60:.0f} min), so MDX-Net blends its chunks in main "
                                 f"memory and sends one chunk at a time to the graphics card, as UVR5 did. Same result.")
        if data is not None:
            data.blend_on_device = not on_host      # what an out of memory error can still take back
        return on_host

    def _demix_core(self, mix, chunk_size, overlap, is_match_mix=False, chunk_add=2):
        """The chunked inference of one mixture (2, samples) -> (2, samples), UVR5's demix loop.

        The padded mixture goes to the device once and every chunk is a slice of it. The network's
        output is blended into the result by a DeviceBlend (on the device, float64 window
        arithmetic in double) or a HostBlend (numpy, for a device without float64): the same
        operations in the same order either way, so the two agree to the bit with each other and
        with UVR5's numpy loop.
        """
        device = self.device
        gen_size = chunk_size - 2 * self.trim

        pad = gen_size + self.trim - ((mix.shape[-1]) % gen_size)
        mixture = np.concatenate((np.zeros((2, self.trim), dtype="float32"), mix, np.zeros((2, pad), dtype="float32")), 1)
        # float32 always: the Demudder's Phase Rotate mixture is float64 (a Hilbert transform), and
        # the network refuses it. UVR5 cast each chunk the same way.
        mixture = torch.from_numpy(mixture.astype(np.float32, copy=False))
        n = mixture.shape[-1]
        on_host = self.blend_on_host(n)
        if not on_host:
            mixture = mixture.to(device)

        step = self.chunk_size - self.n_fft if overlap == c.DEFAULT else int((1 - overlap) * chunk_size)
        blend = (HostBlend if on_host else self.blend_class())(self, n)
        total_chunks = (n + step - 1) // step

        if self.is_demud and not self.is_vocal_split_model:
            total_chunks = total_chunks * chunk_add

        with torch.no_grad():
            for i in range(0, n, step):
                start = i
                end = min(i + chunk_size, n)
                chunk_size_actual = end - start

                window = None if overlap == 0 else blend.window(chunk_size_actual)

                mix_part = mixture[:, start:end]
                if on_host:
                    mix_part = mix_part.to(device)      # a long song: one chunk at a time, as UVR5 did
                if end != i + chunk_size:
                    pad_size = (i + chunk_size) - end
                    mix_part = torch.cat((mix_part, torch.zeros((2, pad_size), dtype=torch.float32, device=device)), dim=-1)

                self.running_inference_progress_bar(total_chunks, is_match_mix=is_match_mix)
                tar_waves = self.run_model(mix_part[None], is_match_mix=is_match_mix)
                blend.add(tar_waves, window, start, end)

        with timing.stage(timing.POSTPROCESS):
            return blend.finish(self.trim, mix.shape[-1])

    def run_model(self, mix, is_match_mix=False):
        """One chunk (1, 2, chunk_size) on the device -> its separated waveform, a tensor on the device."""
        with timing.stage(timing.SPECTRAL):
            spek = self.stft(mix.to(self.device))
            if self.adjust != 1:
                # x * 1 is x for every value, so the multiply (a copy of the spectrogram per
                # chunk) runs only when there is an adjustment to apply
                spek = spek * self.adjust
            spek[:, :, :3, :] *= 0

        if is_match_mix:
            # the pass without a model: the spectrogram goes straight to the inverse (UVR5 took
            # it to the host and back)
            spec_pred = spek
        else:
            with timing.stage(timing.INFERENCE):
                spec_pred = -self.model_run(-spek) * 0.5 + self.model_run(spek) * 0.5 if self.is_denoise else self.model_run(spek)

        with timing.stage(timing.SPECTRAL):
            return self.stft.inverse(torch.as_tensor(spec_pred).to(self.device))
