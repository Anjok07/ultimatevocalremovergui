"""Smoke and benchmark on real hardware: every architecture through the real pipeline on this
machine's device, each VR and chunked model at the batch sizes asked for, and the device's
outputs checked against the CPU's.

    python -m tools.perf.smoke_hardware --models /path/to/models
    python -m tools.perf.smoke_hardware --models /path/to/models --device mps --batches 1 2 4 8
    python -m tools.perf.smoke_hardware --models /path/to/models --arch vr mdx23c --input song.wav --seconds 0
    python -m tools.perf.smoke_hardware --models /path/to/models --bandit-on-mps
    python -m tools.perf.smoke_hardware --models /path/to/models --dry-run

This is the script to run on a Mac, a CUDA or ROCm box or a DirectML machine to measure what
the performance profile tables (uvr6.inference.performance) only assume about a backend. It:

1. picks the device the way the window does (uvr6.inference.device.select_device with GPU
   Conversion on, off for --device cpu), says which backend it got, and runs on the CPU when the
   backend asked for is not there (and says so),
2. prints the capability matrix of that device (stft, istft, complex, fft, float64),
3. finds one installed model per requested architecture in the models folder, by architecture
   and never by file name: VR_Models/*.pth, MDX_Net_Models/*.onnx (MDX-Net), MDX_Net_Models/*.ckpt
   whose model data says MDX23C, BS-Roformer, Mel-Band Roformer, SCNet or Bandit (the model data
   json, or the yaml config when the json names no type), the Demucs bags and weights. The first
   of each kind runs, the other candidates are listed,
4. runs each model on a clip (the first --seconds of --input, or a generated 30 second stereo
   clip) through the real pipeline exactly as tools/perf/workloads.py runs a workload, at every
   requested batch size where the architecture has one (VR: batch_size, MDX23C, the Roformers,
   SCNet and Bandit: mdx_batch_size, MDX-Net and Demucs: one run), with the performance profile
   set to Custom so the batch asked for is the batch that runs,
5. reports per run: ok or the error, the wall time, the stage timings (decode, model load,
   spectral, inference, to host, postprocess, encode), the peak resident set, and on CUDA and MPS
   the device allocator's numbers,
6. checks that the outputs of every batch agree with batch 1 on the device, and that the device
   run agrees with a CPU run of the same model on the same clip (the largest absolute difference,
   and whether the samples are bit identical), which is the check the mdx_onnx workload of the
   equivalence record makes,
7. prints a verdict table and writes everything to a JSON file.

One architecture failing never stops the others: the failure is a row of the table. The outputs
are decoded for the comparison and deleted (--keep-outputs keeps them). The numbers are this
machine's and nothing more: a backend is measured when this script has run on it.

--bandit-on-mps is experimental. UVR forces Bandit to the CPU on Apple devices
(uvr6.inference.model_data sets is_gpu_conversion to -1 for Bandit when MPS is available). The flag runs
the installed Bandit model on MPS anyway, by answering "no MPS" to that one question of ModelData
for the run (a monkeypatch of the module reference ModelData asks, nothing else: the separator
still selects the real device).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from tools.perf import workloads as W
from uvr6 import constants as c

DEFAULT_WORK = Path(os.environ.get("UVR_PERF_WORK", Path.home() / ".cache" / "uvr6-perf"))
DEFAULT_SECONDS = 30.0
DEFAULT_TOLERANCE = 1e-3      # the largest absolute sample difference that still counts as agreement
SAMPLE_INTERVAL = 0.1         # seconds between two memory samples

# the architectures, by the short names of --arch
ARCH_VR, ARCH_MDX, ARCH_MDX23C, ARCH_BSRO, ARCH_MELBAND = "vr", "mdx", "mdx23c", "bsroformer", "melband"
ARCH_SCNET, ARCH_BANDIT, ARCH_DEMUCS = "scnet", "bandit", "demucs"
ARCHS = (ARCH_VR, ARCH_MDX, ARCH_MDX23C, ARCH_BSRO, ARCH_MELBAND, ARCH_SCNET, ARCH_BANDIT, ARCH_DEMUCS)
DEFAULT_ARCHS = (ARCH_VR, ARCH_MDX, ARCH_MDX23C, ARCH_BSRO, ARCH_MELBAND, ARCH_DEMUCS)
LABELS = {ARCH_VR: "VR", ARCH_MDX: "MDX-Net", ARCH_MDX23C: "MDX23C", ARCH_BSRO: "BS-Roformer",
          ARCH_MELBAND: "Mel-Band Roformer", ARCH_SCNET: "SCNet", ARCH_BANDIT: "Bandit", ARCH_DEMUCS: "Demucs"}
# the setting that is the batch size, where the architecture has one (MDX-Net and Demucs run once)
BATCH_KEY = {ARCH_VR: "batch_size", ARCH_MDX23C: "mdx_batch_size", ARCH_BSRO: "mdx_batch_size",
             ARCH_MELBAND: "mdx_batch_size", ARCH_SCNET: "mdx_batch_size", ARCH_BANDIT: "mdx_batch_size"}
METHOD = {ARCH_VR: c.VR_ARCH_PM, ARCH_DEMUCS: c.DEMUCS_ARCH_TYPE}            # the rest is the MDX-Net process method
MODEL_KEY = {ARCH_VR: "vr_model", ARCH_DEMUCS: "demucs_model"}               # the rest is mdx_net_model
ROLE_DEVICE, ROLE_CPU = "device", "cpu check"
STAGES_SHOWN = ("decode", "model load", "spectral", "inference", "to host", "postprocess", "encode")


# ---------------------------------------------------------------------------- the device
@dataclass
class SmokeDevice:
    asked: str                 # the --device argument
    backend: str               # what runs: cuda, mps, directml or cpu
    device: object             # the torch device (for the capability matrix)
    name: str                  # performance.DeviceInfo.describe(): the card, its memory, the RAM
    settings: dict             # the settings that select it in a job
    torch_line: str = ""       # uvr6.inference.device.describe(): torch and the backends it has
    note: str = ""             # when the backend asked for is not the one that runs


def pick_device(asked: str) -> SmokeDevice:
    """The device the window would pick for GPU Conversion on (off for cpu), and a note when
    the backend asked for is not available here."""
    from uvr6.inference import device as D
    from uvr6.inference import performance as P
    from uvr6.settings import Settings

    want_gpu = asked != "cpu"
    want_directml = asked == "directml"
    choice = D.select_device(want_gpu, c.DEFAULT, want_directml)
    note = ""
    if asked not in ("auto", "cpu") and choice.backend != asked:
        note = f"{asked} was asked for but is not available here: {choice.backend} runs instead"
    elif asked == "auto" and not choice.is_gpu:
        note = "no GPU backend is available here: the CPU runs"
    settings = {"is_gpu_conversion": bool(choice.is_gpu), "is_use_directml": bool(choice.is_using_directml),
                "device_set": c.DEFAULT}
    info = P.detect_device(Settings(settings))
    try:
        torch_line = D.describe()
    except Exception as e:
        torch_line = f"torch description unavailable: {e}"
    return SmokeDevice(asked, choice.backend, choice.device, info.describe(), settings, torch_line, note)


CPU_SETTINGS = {"is_gpu_conversion": False, "is_use_directml": False, "device_set": c.DEFAULT}


def capability_matrix(device) -> dict:
    """stft, istft, complex, fft and float64 on the device (uvr6.inference.capabilities)."""
    from uvr6.inference import capabilities as caps

    try:
        return caps.matrix(device)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------------------- the models
@dataclass
class Candidate:
    arch: str
    name: str          # the settings value: the display name, what the window's list shows
    file: str          # the file in the models folder
    kind: str          # what the model data calls it
    problem: str = ""  # why it cannot run here (empty: it can)


def _mdx_arch(data: dict, metadata) -> tuple[str, str]:
    """(architecture, what the model data calls it) of an MDX_Net_Models ckpt that has a yaml
    config. Older model data names no type: the yaml then says which Roformer, by the keys the
    backend itself reads (uvr6.inference.backends.mdxc.build_mdxc_model)."""
    from uvr6.models.metadata import load_yaml_config

    model_type = str(data.get("model_type") or "")
    if model_type == c.MDX23C_MODEL_TYPE:
        return ARCH_MDX23C, model_type
    if model_type in (c.BSRO_MODEL_TYPE, c.BSRO_NEW_MODEL_TYPE, c.BSRO_NEW_MODEL_TYPE_):
        return ARCH_BSRO, model_type
    if model_type in (c.MELRO_MODEL_TYPE, c.MELRO_NEW_MODEL_TYPE, c.MELRO_NEW_MODEL_TYPE_):
        return ARCH_MELBAND, model_type
    if model_type == c.SCNET_MODEL_TYPE:
        return ARCH_SCNET, model_type
    if model_type in (c.BANDIT_MODEL_TYPE, c.BANDIT_2_MODEL_TYPE, c.BANDIT_2_MODEL_TYPE_):
        return ARCH_BANDIT, model_type
    if data.get("is_roformer"):
        config = load_yaml_config(metadata.mdx_c_config_path(str(data.get("config_yaml", ""))))
        model = getattr(config, "model", None) if config is not None else None
        if model is None:
            return "", "Roformer (its yaml config is unreadable)"
        if "num_bands" in model:
            return ARCH_MELBAND, "MelBand-Roformer (from the yaml)"
        if "freqs_per_bands" in model:
            return ARCH_BSRO, "BS-Roformer (from the yaml)"
        return "", "Roformer of an unknown kind"
    return ARCH_MDX23C, model_type or "MDX23C (no type in the model data)"


def _demucs_problem(path: Path) -> str:
    """A Demucs bag (a yaml) needs the .th weights it names in the same folder."""
    if path.suffix != c.YAML:
        return ""
    try:
        import yaml

        with open(path, "r", encoding="utf-8") as f:
            bag = yaml.safe_load(f) or {}
    except Exception as e:
        return f"the bag is unreadable: {e}"
    missing = []
    for signature in bag.get("models", []) or []:
        signature = str(signature)
        # demucs' local repo accepts <sig>.th and <sig>-<checksum>.th
        if not any(p.suffix == c.TH_EXT and (p.stem == signature or p.stem.startswith(signature + "-"))
                   for p in path.parent.iterdir()):
            missing.append(f"{signature}.th")
    return f"weights not in the folder: {', '.join(missing)}" if missing else ""


def find_models(env) -> dict[str, list[Candidate]]:
    """Every installed model, by architecture, in the order the window lists them (the first
    one of each kind is the one that runs)."""
    paths, registry, metadata = env
    found: dict[str, list[Candidate]] = {arch: [] for arch in ARCHS}
    for m in registry.models(c.VR_ARCH_TYPE):
        data = metadata.lookup(c.VR_ARCH_TYPE, registry.hash_of(m.path))
        problem = "" if data else "no model data for this file (UVR asks for its settings on first use)"
        found[ARCH_VR].append(Candidate(ARCH_VR, m.display_name, m.path.name, "VR", problem))
    for m in registry.models(c.MDX_ARCH_TYPE):
        data = metadata.lookup(c.MDX_ARCH_TYPE, registry.hash_of(m.path))
        if data is None:
            # without its model data a file's family is unknown, an onnx is MDX-Net by its format
            arch = ARCH_MDX if m.path.suffix == c.ONNX else ""
            kind = "MDX-Net" if arch else "unknown (no model data)"
            problem = "no model data for this file (UVR asks for its settings on first use)"
        elif "config_yaml" not in data:
            arch, kind, problem = ARCH_MDX, "MDX-Net", ""
        else:
            arch, kind = _mdx_arch(data, metadata)
            problem = "" if arch else "the model data names no architecture the smoke knows"
        found[arch or ARCH_MDX].append(Candidate(arch or ARCH_MDX, m.display_name, m.path.name, kind, problem))
    for m in registry.models(c.DEMUCS_ARCH_TYPE):
        found[ARCH_DEMUCS].append(Candidate(ARCH_DEMUCS, m.display_name, m.path.name, "Demucs", _demucs_problem(m.path)))
    return found


def choose(candidates: list[Candidate]) -> Candidate | None:
    """The first candidate that can run."""
    for candidate in candidates:
        if not candidate.problem:
            return candidate
    return None


# ---------------------------------------------------------------------------- the clip
def make_clip(work: Path, input_path: str | None, seconds: float) -> tuple[Path, dict]:
    """The clip every run takes: the first ``seconds`` of ``input_path`` (0: all of it), or a
    generated stereo clip of ``seconds`` (the harness' own generator, workloads._song: chords
    with envelopes, a bass line, a noise hat, a slow pan). Written once under the work folder,
    so every run of every model reads the same samples."""
    folder = work / "inputs" / "smoke"
    folder.mkdir(parents=True, exist_ok=True)
    if input_path:
        data, sr = sf.read(str(input_path), dtype="float32", always_2d=True)
        if seconds > 0:
            data = data[: int(seconds * sr)]
        source = str(Path(input_path).resolve())
        # the clip is named by its source and the cut, so another file with the same name is not reused
        stamp = hashlib.md5(f"{source}:{os.path.getmtime(input_path)}:{seconds}".encode("utf-8")).hexdigest()[:8]
        clip = folder / f"{Path(input_path).stem}_{stamp}.wav"
    else:
        seconds = seconds if seconds > 0 else DEFAULT_SECONDS
        sr = W.SAMPLE_RATE
        data = W._song(int(round(seconds))).T
        source = "generated"
        clip = folder / f"generated_{int(round(seconds))}s.wav"
    if not clip.is_file():
        sf.write(str(clip), data, sr)
    return clip, {"source": source, "file": str(clip), "seconds": round(data.shape[0] / sr, 3), "samplerate": int(sr),
                  "channels": int(data.shape[1])}


# ---------------------------------------------------------------------------- memory
def peak_rss_mb() -> float:
    """The process' peak resident set so far (ru_maxrss on POSIX, the peak working set on Windows)."""
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return usage / 1024.0 if sys.platform != "darwin" else usage / (1024.0 * 1024.0)
    except ImportError:
        try:
            import psutil

            info = psutil.Process().memory_info()
            return float(getattr(info, "peak_wset", info.rss)) / 2 ** 20
        except Exception:
            return 0.0


def reset_device_peaks(backend: str) -> None:
    try:
        import torch

        if backend == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def device_memory(backend: str) -> dict:
    """The device allocator's numbers, where the backend has them (feature detected). CUDA keeps
    a peak, MPS only the current numbers (the sampler below keeps the peak of those)."""
    try:
        import torch

        if backend == "cuda" and torch.cuda.is_available():
            return {"peak_allocated_mb": torch.cuda.max_memory_allocated() / 2 ** 20,
                    "peak_reserved_mb": torch.cuda.max_memory_reserved() / 2 ** 20}
        if backend == "mps":
            out = {}
            mps = getattr(torch, "mps", None)
            for function, key in (("current_allocated_memory", "allocated_mb"), ("driver_allocated_memory", "driver_allocated_mb")):
                fn = getattr(mps, function, None)
                if fn is not None:
                    out[key] = fn() / 2 ** 20
            return out
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    return {}


class MemorySampler:
    """Polls the resident set and, on MPS, the allocator every SAMPLE_INTERVAL seconds on a
    thread and keeps the largest reading: MPS has no peak counter the way CUDA has, so its peak
    is sampled (a lower bound of the true peak, within one interval of it). A reading that fails
    is counted and the sampling goes on, never the run."""

    def __init__(self, backend: str):
        self.backend = backend
        self.rss_peak_mb = 0.0
        self.mps_peak = {}
        self.failures = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, name="smoke-memory-sampler", daemon=True)

    def start(self) -> "MemorySampler":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _poll(self) -> None:
        try:
            import psutil

            process = psutil.Process()
        except Exception:
            process = None
        while not self._stop.is_set():
            try:
                if process is not None:
                    self.rss_peak_mb = max(self.rss_peak_mb, process.memory_info().rss / 2 ** 20)
                if self.backend == "mps":
                    for key, value in device_memory("mps").items():
                        if isinstance(value, float):
                            self.mps_peak[f"peak_{key}"] = max(self.mps_peak.get(f"peak_{key}", 0.0), value)
            except Exception:
                self.failures += 1
            self._stop.wait(SAMPLE_INTERVAL)


# ---------------------------------------------------------------------------- Bandit on MPS
class _WithoutTheMpsQuestion:
    """uvr6.inference.device as ModelData sees it during a --bandit-on-mps run: mps_available
    answers False, so ModelData does not force Bandit onto the CPU, and every other name is the
    real module's (the separator selects the real device through the module itself)."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def mps_available(self) -> bool:
        return False


@contextmanager
def bandit_on_mps(enabled: bool):
    """For one run: ModelData's "is MPS available" question answers False (see the module docstring)."""
    if not enabled:
        yield
        return
    from uvr6.inference import model_data as MD

    real = MD.devices
    MD.devices = _WithoutTheMpsQuestion(real)
    try:
        yield
    finally:
        MD.devices = real


# ---------------------------------------------------------------------------- the runs
@dataclass
class Run:
    arch: str
    model: str
    batch: int | None
    backend: str
    role: str                                   # device, or the cpu check of the same model
    ok: bool = False
    error: str = ""
    wall: float = 0.0
    stages: dict = field(default_factory=dict)
    first_inference: float | None = None
    peak_rss_mb: float = 0.0                    # the process peak so far (a lifetime maximum)
    rss_sampled_mb: float = 0.0                 # the largest resident set sampled during this run
    device_memory: dict = field(default_factory=dict)
    outputs: list = field(default_factory=list)
    bandit_on_mps: bool = False
    console_tail: str = ""
    vs_reference: dict | None = None            # this batch against the first batch run on the same device
    vs_device: dict | None = None               # the cpu check against the device run


def _error_text(error: BaseException) -> str:
    message = str(error).strip().splitlines()
    return f"{type(error).__name__}: {message[0] if message else ''}".strip()


def workload_for(arch: str, candidate: Candidate, batch: int | None, device_settings: dict, clip: Path) -> W.Workload:
    """The workload of one run, as tools/perf/workloads.py would name it: the model, the batch
    asked for, the device, and the profile set to Custom so the batch is the one that runs."""
    from uvr6.inference import performance as P

    settings = {MODEL_KEY.get(arch, "mdx_net_model"): candidate.name, "performance_profile": P.PROFILE_CUSTOM, **device_settings}
    if batch is not None and arch in BATCH_KEY:
        settings[BATCH_KEY[arch]] = str(batch)
    if arch in (ARCH_SCNET, ARCH_BANDIT):
        settings["mdx_stems"] = c.ALL_STEMS        # the multi stem models, every stem, as the harness runs them
    name = f"{arch}_{'b%d' % batch if batch is not None else 'single'}"
    return W.Workload(name, f"{LABELS[arch]} {candidate.name}", "separation", method=METHOD.get(arch, c.MDX_ARCH_TYPE),
                      settings=settings, inputs_kind=str(clip))


def run_one(arch: str, candidate: Candidate, batch: int | None, device: SmokeDevice, role: str, env, work: Path,
            clip: Path, keep_outputs: bool, with_bandit_patch: bool = False) -> tuple[Run, dict[str, np.ndarray]]:
    """One model, one batch, one device, through the real pipeline. Returns the run and the
    decoded samples of its outputs (file name -> samples) for the comparisons."""
    from tools.perf import equivalence as EQ

    backend = device.backend if role == ROLE_DEVICE else "cpu"
    settings = device.settings if role == ROLE_DEVICE else CPU_SETTINGS
    run = Run(arch, candidate.name, batch, backend, role, bandit_on_mps=with_bandit_patch)
    out_dir = work / "out" / f"{arch}_{role.replace(' ', '_')}_{'b%d' % batch if batch is not None else 'single'}"
    shutil.rmtree(out_dir, ignore_errors=True)
    arrays: dict[str, np.ndarray] = {}
    sampler = MemorySampler(backend).start()
    reset_device_peaks(backend)
    started = time.perf_counter()
    try:
        w = workload_for(arch, candidate, batch, settings, clip)
        with bandit_on_mps(with_bandit_patch):
            result, reporter = W.run_workload(w, env, work, out_dir, show_timings=True)
        run.wall = time.perf_counter() - started
        run.console_tail = "".join(getattr(reporter, "lines", []))[-1500:]
        if getattr(result, "error", None) is not None:
            run.error = _error_text(result.error)
        else:
            run.ok = True
            timings = getattr(result, "timings", None)
            if timings is not None:
                run.stages = {k: round(v, 4) for k, v in timings.totals().items()}
                run.first_inference = timings.first_inference
            for entry in EQ.outputs_of(result, work):
                arrays[entry["file"]] = entry["_array"]
                run.outputs.append({"file": entry["file"], "stem": entry["stem"], "shape": entry["shape"],
                                    "samplerate": entry["samplerate"], "peak": round(entry["peak"], 6), "digest": entry["digest"]})
    except Exception as error:        # the harness glue around the pipeline, never the pipeline itself
        run.wall = time.perf_counter() - started
        run.error = _error_text(error)
    finally:
        sampler.stop()
    run.device_memory = device_memory(backend)
    run.device_memory.update(sampler.mps_peak)
    if sampler.failures:
        run.device_memory["sampler_failures"] = sampler.failures
    run.rss_sampled_mb = round(sampler.rss_peak_mb, 1)
    run.peak_rss_mb = round(peak_rss_mb(), 1)
    if not keep_outputs:
        shutil.rmtree(out_dir, ignore_errors=True)
    return run, arrays


def compare(reference: dict[str, np.ndarray], current: dict[str, np.ndarray]) -> dict:
    """File by file: the largest absolute sample difference and whether every sample is the
    same to the bit. A file one run wrote and the other did not is a difference of its own."""
    files = sorted(set(reference) & set(current))
    missing = sorted(set(reference) ^ set(current))
    worst = 0.0
    identical = not missing
    for name in files:
        a, b = reference[name], current[name]
        if a.shape != b.shape:
            return {"files": files, "missing": missing, "max_abs_diff": None, "identical": False,
                    "shape_mismatch": f"{name}: {list(a.shape)} against {list(b.shape)}"}
        if a.size:
            worst = max(worst, float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))))
        identical = identical and bool(np.array_equal(a, b))
    return {"files": files, "missing": missing, "max_abs_diff": worst, "identical": identical}


def agreement(check: dict | None, tolerance: float) -> str:
    """One word on a comparison: identical, agree (within the tolerance) or DIFFER."""
    if check is None:
        return "-"
    if check.get("identical"):
        return "identical"
    worst = check.get("max_abs_diff")
    if worst is None or check.get("missing"):
        return "DIFFER (files)"
    return f"{'agree' if worst <= tolerance else 'DIFFER'} (max {worst:.2e})"


def run_architecture(arch: str, candidates: list[Candidate], batches: list[int], device: SmokeDevice, env, work: Path,
                     clip: Path, cpu_check: bool, keep_outputs: bool, tolerance: float, bandit_patch: bool) -> list[Run]:
    """Every run of one architecture: the device at each batch (the first batch that runs is
    the reference the others are compared with), then the CPU at the reference batch for the
    equivalence check."""
    candidate = choose(candidates)
    if candidate is None:
        why = "no model installed" if not candidates else "no runnable model: " + ", ".join(f"{x.file}: {x.problem}" for x in candidates)
        print(f"  {LABELS[arch]}: {why}")
        return [Run(arch, "", None, device.backend, ROLE_DEVICE, error=why)]
    plan = list(batches) if arch in BATCH_KEY else [None]
    with_patch = bandit_patch and arch == ARCH_BANDIT and device.backend == "mps"
    runs: list[Run] = []
    reference: dict[str, np.ndarray] | None = None
    reference_batch: int | None = None
    for batch in plan:
        label = f"{LABELS[arch]} {candidate.name}" + (f" batch {batch}" if batch is not None else "")
        print(f"  {label} on {device.backend}{' (Bandit on MPS, experimental)' if with_patch else ''} ...", end="", flush=True)
        run, arrays = run_one(arch, candidate, batch, device, ROLE_DEVICE, env, work, clip, keep_outputs, with_patch)
        if run.ok and reference is None:
            reference, reference_batch = arrays, batch
        elif run.ok:
            run.vs_reference = {"batch": reference_batch, **compare(reference, arrays)}
        runs.append(run)
        _print_run(run, tolerance)
    if cpu_check and reference is not None:
        print(f"  {LABELS[arch]} {candidate.name} on the CPU for the check ...", end="", flush=True)
        run, arrays = run_one(arch, candidate, reference_batch, device, ROLE_CPU, env, work, clip, keep_outputs)
        if run.ok:
            run.vs_device = {"batch": reference_batch, **compare(reference, arrays)}
        runs.append(run)
        _print_run(run, tolerance)
    return runs


def _print_run(run: Run, tolerance: float) -> None:
    if not run.ok:
        print(f" ERROR {run.error}")
        return
    parts = [f" {run.wall:.2f} s", f"inference {run.stages.get('inference', 0.0):.2f} s",
             f"model load {run.stages.get('model load', 0.0):.2f} s", f"peak RSS {run.peak_rss_mb:.0f} MB"]
    if run.vs_reference is not None:
        parts.append(f"against batch {run.vs_reference['batch']}: {agreement(run.vs_reference, tolerance)}")
    if run.vs_device is not None:
        parts.append(f"against the device: {agreement(run.vs_device, tolerance)}")
    print(", ".join(parts))


# ---------------------------------------------------------------------------- the verdict
def verdict_for(arch: str, runs: list[Run], tolerance: float, device_backend: str) -> dict:
    """One line per architecture: did it run, do the batches agree, does the device agree with
    the CPU."""
    device_runs = [r for r in runs if r.role == ROLE_DEVICE]
    checks = [r for r in runs if r.role == ROLE_CPU]
    if not device_runs or (len(device_runs) == 1 and not device_runs[0].model):
        return {"arch": arch, "ok": False, "verdict": device_runs[0].error if device_runs else "not run"}
    failed = [r for r in device_runs if not r.ok]
    words = []
    ok = not failed
    if failed:
        words.append("FAILED " + ", ".join(f"batch {r.batch}: {r.error}" if r.batch is not None else r.error for r in failed))
    good = [r for r in device_runs if r.ok]
    if good:
        fastest = min(good, key=lambda r: r.wall)
        words.append(f"fastest batch {fastest.batch} at {fastest.wall:.2f} s" if fastest.batch is not None else f"{fastest.wall:.2f} s")
    compared = [r for r in good if r.vs_reference is not None]
    if compared:
        worst = max(compared, key=lambda r: (r.vs_reference.get("max_abs_diff") is None, r.vs_reference.get("max_abs_diff") or 0.0))
        text = agreement(worst.vs_reference, tolerance)
        words.append(f"batches {text}")
        ok = ok and not text.startswith("DIFFER")
    if checks:
        check = checks[0]
        if check.ok and check.vs_device is not None:
            text = agreement(check.vs_device, tolerance)
            words.append(("same as the CPU" if device_backend != "cpu" else "repeat run") + f": {text}")
            ok = ok and not text.startswith("DIFFER")
        else:
            words.append(f"CPU check FAILED: {check.error}")
            ok = False
    return {"arch": arch, "ok": ok, "verdict": ", ".join(words)}


def table(runs: list[Run], tolerance: float) -> str:
    head = ["architecture", "model", "batch", "device", "result", "wall s", "model load", "inference", "to host",
            "peak RSS MB", "device MB", "against the first batch", "against the device"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in runs:
        if not r.model:
            lines.append(f"| {LABELS[r.arch]} | | | {r.backend} | {r.error} |" + " |" * (len(head) - 5))
            continue
        memory = r.device_memory.get("peak_allocated_mb", r.device_memory.get("peak_driver_allocated_mb"))
        cells = [LABELS[r.arch], r.model, str(r.batch) if r.batch is not None else "-", r.backend + (" (Bandit on MPS)" if r.bandit_on_mps else ""),
                 "ok" if r.ok else f"ERROR {r.error}", f"{r.wall:.2f}", f"{r.stages.get('model load', 0.0):.2f}" if r.ok else "",
                 f"{r.stages.get('inference', 0.0):.2f}" if r.ok else "", f"{r.stages.get('to host', 0.0):.2f}" if r.ok else "",
                 f"{r.peak_rss_mb:.0f}", f"{memory:.0f}" if isinstance(memory, float) else "-",
                 agreement(r.vs_reference, tolerance) if r.vs_reference is not None else "-",
                 agreement(r.vs_device, tolerance) if r.role == ROLE_CPU else "-"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _candidates_text(found: dict[str, list[Candidate]], archs: list[str]) -> str:
    lines = []
    for arch in archs:
        candidates = found.get(arch, [])
        chosen = choose(candidates)
        if not candidates:
            lines.append(f"  {LABELS[arch]}: no model installed")
            continue
        lines.append(f"  {LABELS[arch]}: {chosen.name + ' runs' if chosen else 'no runnable model'}")
        for x in candidates:
            lines.append(f"      {x.file} ({x.kind}){': ' + x.problem if x.problem else ''}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, required=True, help="a UVR models folder (VR_Models, MDX_Net_Models, Demucs_Models)")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps", "directml"),
                    help="the backend to run on (auto: what GPU Conversion would pick, the CPU when there is none)")
    ap.add_argument("--input", help="an audio file (the generated clip when omitted)")
    ap.add_argument("--seconds", type=float, default=DEFAULT_SECONDS,
                    help=f"how much of the input to run, 0 for all of it (default {DEFAULT_SECONDS:.0f})")
    ap.add_argument("--arch", nargs="*", default=list(DEFAULT_ARCHS), choices=ARCHS, metavar="ARCH",
                    help=f"architectures to run: {' '.join(ARCHS)} (default {' '.join(DEFAULT_ARCHS)})")
    ap.add_argument("--batches", nargs="*", type=int, default=[1, 2, 4, 8], help="batch sizes for VR and the chunked family")
    ap.add_argument("--json", type=Path, help="where the report goes (default <work>/smoke_hardware.json)")
    ap.add_argument("--work", type=Path, default=DEFAULT_WORK, help="the work folder for the clip and the outputs")
    ap.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE,
                    help=f"the largest absolute sample difference that still counts as agreement (default {DEFAULT_TOLERANCE:g})")
    ap.add_argument("--no-cpu-check", action="store_true", help="skip the CPU run of every model (the equivalence check)")
    ap.add_argument("--keep-outputs", action="store_true", help="keep the written stems under <work>/out")
    ap.add_argument("--bandit-on-mps", action="store_true",
                    help="experimental: run the installed Bandit model on MPS although UVR forces it to the CPU there")
    ap.add_argument("--dry-run", action="store_true", help="detect the device and list the models, run nothing")
    args = ap.parse_args(argv)

    import torch

    archs = list(dict.fromkeys(args.arch))
    if args.bandit_on_mps and ARCH_BANDIT not in archs:
        archs.append(ARCH_BANDIT)
    batches = sorted(set(b for b in args.batches if b >= 1)) or [1]
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    report_path = args.json or (work / "smoke_hardware.json")

    device = pick_device(args.device)
    print(f"device: {device.backend} ({device.name})")
    print(f"        {device.torch_line}")
    if device.note:
        print(f"        {device.note}")
    if args.bandit_on_mps and device.backend != "mps":
        print(f"        --bandit-on-mps changes nothing on {device.backend}: Bandit runs as UVR runs it")
    matrix = capability_matrix(device.device)
    print("capabilities: " + ", ".join(f"{op} {'yes' if ok else 'no'}" if isinstance(ok, bool) else f"{op} {ok}" for op, ok in matrix.items()))

    if not args.models.is_dir():
        print(f"the models folder does not exist: {args.models}")
        return 2
    env = W.build_env(args.models, work / "user")
    found = find_models(env)
    print("models:")
    print(_candidates_text(found, archs))
    report = {
        "platform": {"python": platform.python_version(), "torch": torch.__version__, "system": platform.system(),
                     "machine": platform.machine(), "cpus": os.cpu_count(), "torch_threads": torch.get_num_threads()},
        "device": {"asked": device.asked, "backend": device.backend, "name": device.name, "torch": device.torch_line,
                   "note": device.note, "settings": device.settings},
        "capabilities": matrix,
        "models": {arch: {"chosen": (choose(found[arch]).name if choose(found[arch]) else None),
                          "candidates": [asdict(x) for x in found[arch]]} for arch in ARCHS},
        "requested": {"archs": archs, "batches": batches, "seconds": args.seconds, "input": args.input,
                      "cpu_check": not args.no_cpu_check, "tolerance": args.tolerance, "bandit_on_mps": args.bandit_on_mps},
    }
    if args.dry_run:
        report_path.write_text(json.dumps(report, indent=1))
        print(f"dry run: nothing ran, the report is {report_path}")
        return 0

    clip, clip_info = make_clip(work, args.input, args.seconds)
    report["input"] = clip_info
    print(f"clip: {clip_info['seconds']:.1f} s, {clip_info['samplerate']} Hz, {clip_info['channels']} channels "
          f"({'generated' if clip_info['source'] == 'generated' else clip_info['source']})")
    print(f"runs on {device.backend}, batches {' '.join(str(b) for b in batches)} where the architecture has a batch"
          + (", then the CPU for the check" if not args.no_cpu_check else ""))

    runs: list[Run] = []
    verdicts = []
    for arch in archs:
        arch_runs = run_architecture(arch, found[arch], batches, device, env, work, clip, not args.no_cpu_check,
                                     args.keep_outputs, args.tolerance, args.bandit_on_mps)
        runs.extend(arch_runs)
        verdicts.append(verdict_for(arch, arch_runs, args.tolerance, device.backend))
        # the report is written after every architecture, so a crash of the machine loses nothing before it
        report["runs"] = [asdict(r) for r in runs]
        report["verdicts"] = verdicts
        report_path.write_text(json.dumps(report, indent=1))

    print()
    print(table(runs, args.tolerance))
    print()
    print("verdict:")
    for v in verdicts:
        print(f"  {LABELS[v['arch']]}: {'ok' if v['ok'] else 'CHECK'}: {v['verdict']}")
    bad = [v for v in verdicts if not v["ok"]]
    note = ("the device is the CPU: the check is a repeat run, and the batch timings say nothing about a GPU"
            if device.backend == "cpu" else f"measured on {device.backend}: {device.name}")
    print(f"  ({note})")
    print(f"report: {report_path}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
