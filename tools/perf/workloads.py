"""The workloads of the performance harness: what to run, on what, and how to run it.

Every workload is one job through the application's own entry points (``run_separation`` for the
separation methods and the ensemble, ``run_audio_tool`` for the Audio Tools) with the settings a
user would have, so what is measured is what the window runs. The synthetic workloads use tiny
models and take seconds, which makes everything around the network visible: a
real model spends nearly all its time inside the network, a tiny one spends it in the decode, the
chunk loop, the transforms, the post processing and the files. The real workloads need a models
folder with the named models.
"""
from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"
for entry in (str(ROOT), str(TESTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from uvr6 import constants as c  # noqa: E402

SHORT = "short"       # the 6 second test clip
SONG = "song"         # a generated three minute stereo track
INPUT_KINDS = (SHORT, SONG)
SONG_SECONDS = 180
SAMPLE_RATE = 44100

SYNTHETIC = "synthetic"
REAL = "real"


@dataclass(frozen=True)
class Workload:
    name: str
    description: str
    kind: str = "separation"              # separation | tool
    method: str = ""                      # the process method of a separation
    tool: str = ""                        # the Audio Tool
    settings: dict = field(default_factory=dict)
    inputs: int = 1                       # input files (copies of the input, each shifted a little)
    pairs: int = 0                        # pairs for the two file tools
    ensemble: dict | None = None          # EnsembleSelection fields
    ranges: bool = False                  # a processing range on the (first) input
    models: str = SYNTHETIC               # synthetic | real
    needs: tuple[str, ...] = ()           # binaries or packages the workload needs
    tags: tuple[str, ...] = ()            # families and features, for --only
    inputs_kind: str = SHORT

    def with_input(self, kind: str) -> "Workload":
        return replace(self, inputs_kind=kind)


def _sep(name, description, method, settings, **kw) -> Workload:
    return Workload(name, description, "separation", method=method, settings=dict(settings), **kw)


def _tool(name, description, tool, settings, **kw) -> Workload:
    return Workload(name, description, "tool", tool=tool, settings=dict(settings), **kw)


MDX = c.MDX_ARCH_TYPE
VR = c.VR_ARCH_PM
DEMUCS = c.DEMUCS_ARCH_TYPE
ENSEMBLE = c.ENSEMBLE_MODE

# the synthetic models, by the names the settings take
TINY_VR, TINY_VR_4BAND = "tiny_vr", "tiny_vr_4band"
TINY_MDX23C, TINY_MELBAND, TINY_BSRO, TINY_SCNET = "tiny_mdx23c.ckpt", "tiny_melband.ckpt", "tiny_bsroformer.ckpt", "tiny_scnet.ckpt"
TINY_BANDIT = "tiny_bandit.ckpt"
TINY_DEMUCS = "tiny_htdemucs"
TINY_MDX_ONNX = "tiny_mdxnet"          # ONNX models are named without their extension (UVR5)
TINY_APOLLO = "tiny_apollo.ckpt"

# the real models the harness knows (a UVR5 models folder: --real-models)
REAL_VR = "UVR-DeNoise-Lite"
REAL_MDX = "UVR-MDX-NET-Inst_HQ_5"
REAL_APOLLO = "apollo_model.ckpt"

WORKLOADS: list[Workload] = [
    # --- one model per family
    _sep("vr", "VR (tiny_vr, Vocals)", VR, {"vr_model": TINY_VR}, tags=("vr",)),
    _sep("vr_4band", "VR 4 band (tiny_vr_4band, Instrumental)", VR, {"vr_model": TINY_VR_4BAND}, tags=("vr",)),
    _sep("vr_tta", "VR with its own TTA", VR, {"vr_model": TINY_VR, "is_tta": True}, tags=("vr", "tta")),
    _sep("mdx_onnx", "MDX-Net ONNX converted to torch (tiny_mdxnet)", MDX, {"mdx_net_model": TINY_MDX_ONNX}, tags=("mdx",)),
    _sep("mdx_ort", "MDX-Net through ONNX Runtime (tiny_mdxnet)", MDX, {"mdx_net_model": TINY_MDX_ONNX, "is_use_onnx_runtime": True},
         tags=("mdx",)),
    _sep("mdx_denoise", "MDX-Net with Denoise Output (two passes)", MDX, {"mdx_net_model": TINY_MDX_ONNX, "denoise_option": "Standard"},
         tags=("mdx",)),
    _sep("mdx23c", "MDX23C (tiny_mdx23c)", MDX, {"mdx_net_model": TINY_MDX23C}, tags=("mdx23c",)),
    _sep("melband", "Mel-Band Roformer (tiny_melband)", MDX, {"mdx_net_model": TINY_MELBAND}, tags=("roformer",)),
    _sep("bsroformer", "BS-Roformer (tiny_bsroformer)", MDX, {"mdx_net_model": TINY_BSRO}, tags=("roformer",)),
    _sep("scnet", "SCNet, all stems (tiny_scnet)", MDX, {"mdx_net_model": TINY_SCNET, "mdx_stems": c.ALL_STEMS}, tags=("scnet",)),
    _sep("bandit", "Bandit v2, all stems (tiny_bandit)", MDX, {"mdx_net_model": TINY_BANDIT, "mdx_stems": c.ALL_STEMS}, tags=("bandit",)),
    _sep("demucs", "Demucs v4, all stems (tiny_htdemucs)", DEMUCS, {"demucs_model": TINY_DEMUCS}, tags=("demucs",)),
    _sep("demucs_vocals", "Demucs v4, Vocals and Instrumental", DEMUCS, {"demucs_model": TINY_DEMUCS, "demucs_stems": c.VOCAL_STEM},
         tags=("demucs",)),
    _tool("apollo", "Apollo Restore (tiny_apollo)", c.APOLLO_RESTORE,
          {"apollo_model": TINY_APOLLO, "apollo_chunk_size": "5", "apollo_overlap": "2"}, tags=("apollo",)),
    # --- the enhancements
    _sep("mdx23c_tta", "MDX23C with TTA (three passes)", MDX, {"mdx_net_model": TINY_MDX23C, "is_tta": True}, tags=("mdx23c", "tta")),
    _sep("mdx23c_bigshifts", "MDX23C with BigShifts (three passes)", MDX,
         {"mdx_net_model": TINY_MDX23C, "shift_averaging": "BigShifts", "bigshifts_passes": 3, "bigshifts_step": 1.0},
         tags=("mdx23c", "bigshifts")),
    _sep("melband_tta_bigshifts", "Mel-Band Roformer with TTA and BigShifts (nine passes)", MDX,
         {"mdx_net_model": TINY_MELBAND, "is_tta": True, "shift_averaging": "BigShifts", "bigshifts_passes": 3, "bigshifts_step": 0.5},
         tags=("roformer", "tta", "bigshifts")),
    _sep("demucs_shifts", "Demucs with its native shifts (Standard, 2 shifts)", DEMUCS,
         {"demucs_model": TINY_DEMUCS, "shifts": 2}, tags=("demucs",)),
    _sep("mdx23c_pitch", "MDX23C with a semitone shift (pitch round trip)", MDX,
         {"mdx_net_model": TINY_MDX23C, "semitone_shift": "2"}, tags=("mdx23c",)),
    _sep("mdx23c_secondary", "MDX23C with a VR secondary model", MDX,
         {"mdx_net_model": TINY_MDX23C, "mdx_is_secondary_model_activate": True, "mdx_voc_inst_secondary_model": f"VR Arc: {TINY_VR}",
          "mdx_voc_inst_secondary_model_scale": 0.5}, tags=("mdx23c", "vr", "chain")),
    # --- ensembles and batches
    _sep("ensemble", "Ensemble of VR and MDX23C, Vocals/Instrumental, Max Spec/Min Spec", ENSEMBLE, {},
         ensemble={"main_stem": c.VOCAL_PAIR, "algorithm": c.MAX_MIN,
                   "selected_models": [f"MDX-Net: {TINY_MDX23C}", f"VR Arc: {TINY_VR}"]}, tags=("ensemble",)),
    _sep("ensemble_average", "Ensemble of three models, Average", ENSEMBLE, {},
         ensemble={"main_stem": c.VOCAL_PAIR, "algorithm": c.AVE_AVE,
                   "selected_models": [f"MDX-Net: {TINY_MDX23C}", f"VR Arc: {TINY_VR}", f"MDX-Net: {TINY_MELBAND}"]},
         tags=("ensemble",)),
    _sep("ensemble_4stem", "Four stem ensemble of SCNet and Demucs", ENSEMBLE, {},
         ensemble={"main_stem": c.FOUR_STEM_ENSEMBLE, "algorithm": c.AUDIO_AVERAGE,
                   "selected_models": [f"MDX-Net: {TINY_SCNET}", f"Demucs: {TINY_DEMUCS}"]}, tags=("ensemble",)),
    _sep("batch3", "MDX23C over three files", MDX, {"mdx_net_model": TINY_MDX23C}, inputs=3, tags=("mdx23c", "batch")),
    _sep("ensemble_batch", "Ensemble over two files (model by model)", ENSEMBLE, {}, inputs=2,
         ensemble={"main_stem": c.VOCAL_PAIR, "algorithm": c.MAX_MIN,
                   "selected_models": [f"MDX-Net: {TINY_MDX23C}", f"VR Arc: {TINY_VR}"]}, tags=("ensemble", "batch")),
    # --- the output pipeline
    _sep("levels_flac", "MDX23C with Normalize Output and the Limiter, FLAC", MDX,
         {"mdx_net_model": TINY_MDX23C, "is_normalization": True, "normalize_target_db": -1.0, "is_limiter": True,
          "limiter_ceiling_db": -0.5, "save_format": c.FLAC, "flac_compression_level": 5}, tags=("mdx23c", "output")),
    _sep("mp3", "MDX23C to MP3", MDX, {"mdx_net_model": TINY_MDX23C, "save_format": c.MP3, "mp3_bit_set": "192k"},
         needs=("ffmpeg",), tags=("mdx23c", "output")),
    _sep("float_wav", "MDX23C to 32 bit float WAV", MDX, {"mdx_net_model": TINY_MDX23C, "wav_type_set": "32-bit Float"},
         tags=("mdx23c", "output")),
    _sep("range", "MDX23C on a processing range", MDX, {"mdx_net_model": TINY_MDX23C}, ranges=True, tags=("mdx23c", "range")),
    _sep("sample_mode", "MDX23C in Sample Mode", MDX, {"mdx_net_model": TINY_MDX23C, "model_sample_mode": True,
                                                       "model_sample_mode_duration": 3}, tags=("mdx23c",)),
    # --- the Audio Tools
    _tool("align", "Align Inputs, Standard", c.ALIGN_INPUTS, {"align_mode": "Standard", "is_save_align": True}, pairs=1, tags=("tools",)),
    _tool("align_legacy", "Align Inputs, Legacy (UVR5)", c.ALIGN_INPUTS, {"align_mode": "Legacy (UVR5)", "is_save_align": True},
          pairs=1, tags=("tools",)),
    _tool("key_tempo", "Key & Tempo Match", c.KEY_TEMPO_MATCH, {}, pairs=1, needs=("rubberband",), tags=("tools",)),
    _tool("time_stretch", "Time Stretch", c.TIME_STRETCH, {"time_stretch_rate": 1.25}, needs=("rubberband",), tags=("tools",)),
    _tool("pitch", "Change Pitch", c.CHANGE_PITCH, {"pitch_rate": 2.0}, needs=("rubberband",), tags=("tools",)),
    _tool("phase_swap", "Phase Swapper", c.PHASE_REPAIR, {}, pairs=1, tags=("tools",)),
    # Output Ceiling on Standard, so the record covers the library's own path on every platform
    _tool("matchering", "Matchering", c.MATCH_INPUTS, {"matchering_ceiling": "Standard"}, pairs=1, needs=("matchering",),
          tags=("tools",)),
    _tool("manual_ensemble", "Manual Ensemble of two files, Max Spec", c.MANUAL_ENSEMBLE, {"choose_algorithm": c.MAX_SPEC},
          inputs=2, tags=("tools", "ensemble")),
    # --- real models (a UVR5 models folder with these files)
    _sep("real_vr", "VR UVR-DeNoise-Lite", VR, {"vr_model": REAL_VR}, models=REAL, tags=("vr", "real")),
    _sep("real_mdx", "MDX-Net Inst HQ 5, ONNX converted to torch", MDX, {"mdx_net_model": REAL_MDX}, models=REAL, tags=("mdx", "real")),
    _sep("real_mdx_ort", "MDX-Net Inst HQ 5 through ONNX Runtime", MDX, {"mdx_net_model": REAL_MDX, "is_use_onnx_runtime": True},
         models=REAL, tags=("mdx", "real")),
    _tool("real_apollo", "Apollo Restore, apollo_model.ckpt", c.APOLLO_RESTORE,
          {"apollo_model": REAL_APOLLO, "apollo_chunk_size": "5", "apollo_overlap": "2"}, models=REAL, tags=("apollo", "real")),
]

BY_NAME = {w.name: w for w in WORKLOADS}


def select(names: list[str] | None = None, tags: list[str] | None = None, real: bool = False) -> list[Workload]:
    """The workloads asked for: by name, by tag, synthetic unless ``real`` (or named)."""
    chosen = []
    for w in WORKLOADS:
        if names and w.name not in names:
            continue
        if tags and not any(t in w.tags for t in tags):
            continue
        if w.models == REAL and not real and not (names and w.name in names):
            continue
        chosen.append(w)
    return chosen


# ---------------------------------------------------------------------------- what is available
def available(w: Workload) -> str | None:
    """None when the workload can run here, else why not."""
    for need in w.needs:
        if need in ("ffmpeg", "rubberband"):
            if shutil.which(need) is None:
                return f"{need} is not installed"
        else:
            try:
                __import__(need)
            except ImportError:
                return f"the {need} package is not installed"
    return None


# ---------------------------------------------------------------------------- models and inputs
def make_synthetic_models(work: Path) -> Path:
    """The synthetic models folder, built once under ``work`` and reused: the
    same files for every run, so the outputs of two trees are compared on the same weights."""
    import synthetic_models as syn

    models_dir = work / "models"
    marker = models_dir / ".complete"
    if marker.is_file():
        return models_dir
    if models_dir.exists():
        shutil.rmtree(models_dir)
    from conftest import UVR5_MODELS

    uvr5_models = UVR5_MODELS
    syn.make_models_dir(work, uvr5_models if uvr5_models.is_dir() else None)
    syn.make_mdx23c(models_dir)
    syn.make_melband_roformer(models_dir)
    syn.make_bs_roformer(models_dir)
    syn.make_scnet(models_dir)
    syn.make_demucs_v4(models_dir)
    syn.make_vr(models_dir)
    syn.make_vr_4band(models_dir)
    for maker in ("make_bandit", "make_mdx_onnx"):
        fn = getattr(syn, maker, None)
        if fn is not None:
            fn(models_dir)
    try:
        from test_apollo import make_tiny_apollo

        make_tiny_apollo(models_dir)
    except Exception as e:      # the Apollo model is optional
        print(f"tiny apollo not built: {e}", file=sys.stderr)
    marker.write_text("ok")
    return models_dir


def _song(seconds: int, seed: int = 7) -> np.ndarray:
    """A deterministic stereo track: chords of harmonics with envelopes, a bass line, a noise hat,
    a slow pan. Not music, but a mixture with a spectrum and dynamics a separator sees."""
    rng = np.random.default_rng(seed)
    n = seconds * SAMPLE_RATE
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    out = np.zeros((2, n), dtype=np.float64)
    beat = 0.5
    roots = [110.0, 130.81, 146.83, 164.81]
    for bar in range(int(seconds / (4 * beat))):
        start = int(bar * 4 * beat * SAMPLE_RATE)
        end = min(n, int((bar + 1) * 4 * beat * SAMPLE_RATE))
        root = roots[bar % len(roots)]
        seg = t[start:end] - t[start]
        env = np.exp(-seg * 1.5)
        chord = np.zeros(end - start)
        for mult in (1.0, 1.25, 1.5, 2.0, 3.0):
            for h in range(1, 4):
                chord += (0.3 / h) * np.sin(2 * np.pi * root * mult * h * seg + rng.uniform(0, np.pi))
        pan = 0.5 + 0.4 * np.sin(2 * np.pi * 0.05 * t[start:end])
        out[0, start:end] += chord * env * (1 - pan)
        out[1, start:end] += chord * env * pan
        bass = 0.4 * np.sin(2 * np.pi * (root / 2) * seg) * np.exp(-((seg % beat) * 4))
        out[:, start:end] += bass
        for k in range(int(4 * beat / 0.25)):
            at = start + int(k * 0.25 * SAMPLE_RATE)
            hat = rng.standard_normal(min(2000, n - at)) * np.exp(-np.arange(min(2000, n - at)) / 300.0) * 0.08
            out[:, at:at + hat.shape[0]] += hat
    peak = np.max(np.abs(out)) or 1.0
    return (0.8 * out / peak).astype(np.float32)


def make_inputs(work: Path, kind: str, count: int) -> list[Path]:
    """``count`` input files of ``kind``: the test clip or the generated song, each copy after the
    first rolled by a tenth of a second so a batch is not the same file three times."""
    # a path to an audio file gets a folder named after the file: joined as given, an absolute
    # path would replace the work folder and the mkdir below would fail on the file itself
    base_dir = work / "inputs" / (kind if kind in INPUT_KINDS else Path(kind).stem)
    base_dir.mkdir(parents=True, exist_ok=True)
    if kind == SHORT:
        data, sr = sf.read(str(TESTS / "data" / "synthetic_6s.wav"), dtype="float32", always_2d=True)
    elif kind == SONG:
        cache = base_dir / "song_source.npy"
        if cache.is_file():
            data = np.load(cache)
        else:
            data = _song(SONG_SECONDS).T
            np.save(cache, data)
        sr = SAMPLE_RATE
    else:
        path = Path(kind)
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        kind = path.stem
    out = []
    for i in range(count):
        p = base_dir / f"{kind}_{i + 1}.wav"
        if not p.is_file():
            sf.write(str(p), np.roll(data, i * (sr // 10), axis=0), sr)
        out.append(p)
    return out


def make_pair(work: Path, kind: str) -> tuple[Path, Path]:
    """Track A and Track B for the two file tools: the input and a copy delayed by 1234 samples,
    a little quieter, so Align has an offset to find and Matchering a level to match."""
    first = make_inputs(work, kind, 1)[0]
    second = first.with_name(first.stem + "_pair.wav")
    if not second.is_file():
        data, sr = sf.read(str(first), dtype="float32", always_2d=True)
        delayed = np.concatenate([np.zeros((1234, data.shape[1]), dtype=np.float32), data[:-1234]], axis=0) * 0.7
        sf.write(str(second), delayed, sr)
    return first, second


# ---------------------------------------------------------------------------- running
def seed_everything(seed: int = 1234) -> None:
    """The random sources a run may draw on (Demucs' shift offsets use ``random``), seeded so two
    runs of one workload draw the same numbers and their outputs can be compared sample for sample."""
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_env(models_dir: Path, user_dir: Path):
    from uvr6.models import MetadataTables, ModelRegistry
    from uvr6.paths import AppPaths

    paths = AppPaths(base_dir=ROOT, user_data_dir=user_dir, models_dir=models_dir)
    paths.ensure_dirs()
    return paths, ModelRegistry(paths), MetadataTables(paths)


def run_workload(w: Workload, env, work: Path, out_dir: Path, reporter=None, show_timings: bool = True,
                 model_cache=None):
    """Run one workload, its outputs under ``out_dir``. Returns (result, reporter)."""
    from uvr6.inference.progress import RecordingReporter
    from uvr6.settings import Settings

    paths, registry, metadata = env
    reporter = reporter or RecordingReporter()
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything()      # Demucs' native shifts draw random offsets: the same draws every run
    base = {"is_gpu_conversion": False, "export_path": str(out_dir), "is_show_timings": show_timings,
            "is_benchmark_mode": show_timings}     # the harness synchronizes the device at stage ends
    settings = Settings({**base, **w.settings})
    if w.kind == "separation":
        from uvr6.inference.context import EnsembleSelection
        from uvr6.inference.pipeline import SeparationJob, run_separation

        inputs = make_inputs(work, w.inputs_kind, w.inputs)
        ensemble = EnsembleSelection(**w.ensemble) if w.ensemble else EnsembleSelection()
        ranges = {str(inputs[0]): (1.0, 4.0)} if w.ranges else {}
        job = SeparationJob(settings=settings, input_paths=[str(p) for p in inputs], process_method=w.method,
                            ensemble=ensemble, ranges=ranges)
        kwargs = {"model_cache": model_cache} if model_cache is not None else {}
        result = run_separation(job, paths, registry, metadata, reporter, **kwargs)
    else:
        from uvr6.tools.runner import AudioToolJob, run_audio_tool

        if w.pairs:
            a, b = make_pair(work, w.inputs_kind)
            job = AudioToolJob(settings=settings, tool=w.tool, input_pairs=[(str(a), str(b))] * w.pairs)
        else:
            inputs = make_inputs(work, w.inputs_kind, w.inputs)
            job = AudioToolJob(settings=settings, tool=w.tool, input_paths=[str(p) for p in inputs])
        result = run_audio_tool(job, paths, registry, metadata, reporter)
    return result, reporter


__all__ = ["Workload", "WORKLOADS", "BY_NAME", "select", "available", "make_synthetic_models", "make_inputs", "make_pair",
           "build_env", "run_workload", "seed_everything", "SHORT", "SONG", "INPUT_KINDS", "SYNTHETIC", "REAL", "ROOT"]
