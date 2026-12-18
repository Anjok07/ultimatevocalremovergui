"""The parity harness: run the reference implementation, run UVR6, compare, record.

Layout of the cache (``UVR_PARITY_CACHE``, default ``../model_cache`` beside the UVR6 management
folder):

* ``<model dirs>/<file>``: the weights and configs, as the case table names them;
* ``refs/``: the reference checkouts at exact revisions, plus ``refs/authors`` (the model files
  the authors published for the MSST tree) and ``refs/work`` (MSST copies with those files in);
* ``fixtures/``: the input clips and any published reference outputs;
* ``ref_venv/Scripts/python.exe`` (``UVR_PARITY_PYTHON``): an interpreter with the reference
  repositories' dependencies (omegaconf, demucs 4.0.0, PoPE-pytorch, matplotlib, opencv) that also
  sees UVR6's own venv through a ``.pth`` file. UVR6 itself runs in the interpreter the harness
  runs in.

Nothing here is per model: a case says what to run, the harness runs it.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

from tools.parity import FUNCTIONAL_VERIFIED
from tools.parity.cases import MSST_DIR, VR6_DIR, ParityCase
from tools.parity.compare import compare_arrays, passes, near_silent
from tools.parity.records import ROOT, relative, status_for

DRIVERS = Path(__file__).resolve().parent / "ref_drivers"


class ParityError(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------- environment
class Env:
    """Where the cache, the reference interpreter and the work folder are."""

    def __init__(self, cache: Path | None = None, python: Path | None = None, work: Path | None = None):
        self.cache = Path(cache or os.environ.get("UVR_PARITY_CACHE") or (ROOT.parent.parent / "model_cache")).resolve()
        self.python = Path(python or os.environ.get("UVR_PARITY_PYTHON") or (self.cache / "ref_venv" / "Scripts" / "python.exe"))
        self.work = Path(work or (self.cache / "work")).resolve()

    def path(self, rel: str) -> Path:
        return self.cache / rel

    def available(self) -> bool:
        return self.cache.is_dir() and (self.cache / "fixtures").is_dir() and self.python.is_file()

    def why_unavailable(self) -> str:
        if not self.cache.is_dir():
            return f"no parity cache at {self.cache}"
        if not (self.cache / "fixtures").is_dir():
            return f"no fixtures folder in {self.cache}"
        if not self.python.is_file():
            return f"no reference interpreter at {self.python}"
        return ""


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def check_hash(path: Path, expected: str, what: str) -> str:
    if not path.is_file():
        raise ParityError(f"{what} missing: {path}")
    actual = sha256_of(path)
    if expected and actual != expected:
        raise ParityError(f"{what} {path.name} has SHA-256 {actual}, the case pins {expected}")
    return actual


def read_audio(path: Path) -> tuple:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return data, sr


def _yaml_module():
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node)))
    return yaml, Loader


def load_config(path: Path) -> dict:
    yaml, Loader = _yaml_module()
    with open(path, encoding="utf-8") as f:
        return yaml.load(f, Loader=Loader) or {}


def _apply(data: dict, patch: dict, force: bool) -> None:
    for section, values in patch.items():
        data.setdefault(section, {})
        if isinstance(data[section], dict) and isinstance(values, dict):
            for k, v in values.items():
                if force:
                    data[section][k] = v
                else:
                    data[section].setdefault(k, v)


CUDA_OVERRIDE = {"training": {"use_amp": False}}


def patched_config(case: ParityCase, env: Env, work: Path, src: Path | None = None, tag: str = "patched_",
                   device: str = "cpu", uvr6_side: bool = False) -> Path:
    """The config a run uses: the file itself, or a copy with the case's patch (keys added when
    missing) and override (keys forced) merged in. The same patch and override go to both runs;
    ``uvr6_override`` goes to the UVR6 side only (a UVR6 capability under test, recorded)."""
    src = Path(src) if src else env.path(case.config)
    ref = case.reference
    extra = ref.uvr6_override if uvr6_side else {}
    if not ref.config_patch and not ref.config_override and not extra and not (device == "cuda" and ref.kind == "msst"):
        return src
    yaml, Loader = _yaml_module()
    data = load_config(src)
    if ref.kind == "xlance" and uvr6_side is False and "training" not in data:
        pass        # the Space's own MSRKit yaml stays as it is for the Space
    _apply(data, ref.config_patch, force=False)
    _apply(data, ref.config_override, force=True)
    if extra:
        _apply(data, extra, force=True)
    if device == "cuda" and ref.kind == "msst":
        # MSST's demix runs under torch.cuda.amp.autocast unless training.use_amp says False (its
        # default is True): UVR never computes in half precision, so the CUDA comparison turns the
        # autocast off on the reference side. The record says so (config.cuda_override).
        _apply(data, CUDA_OVERRIDE, force=True)
    dst = work / (tag + src.name)
    with open(dst, "w", encoding="utf-8") as f:
        # the plain Dumper keeps the tuples as !!python/tuple, the tag MSST's yamls carry for
        # freqs_per_bands (both MSST and UVR6 type check it as a tuple)
        yaml.dump(data, f, Dumper=yaml.Dumper, sort_keys=False)
    return dst


# ----------------------------------------------------------------------------------------- reference runs
def _run(cmd: list, cwd: Path, log: Path, timeout: int = 7200, pythonpath: tuple = (), extra_env: dict | None = None) -> dict:
    t0 = time.time()
    env = dict(os.environ)
    if extra_env:
        env.update({k: str(v) for k, v in extra_env.items()})
    if pythonpath:
        env["PYTHONPATH"] = os.pathsep.join([str(p) for p in pythonpath] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    proc = subprocess.run([str(c) for c in cmd], cwd=str(cwd), capture_output=True, text=True, timeout=timeout,
                          encoding="utf-8", errors="replace", env=env)
    log.write_text(f"$ {' '.join(str(c) for c in cmd)}\n\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}\n", encoding="utf-8")
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-15:]
        raise ParityError("reference run failed (" + str(proc.returncode) + "):\n" + "\n".join(tail))
    return {"command": [str(c) for c in cmd], "cwd": str(cwd), "seconds": round(time.time() - t0, 1),
            "stdout_tail": (proc.stdout or "").strip().splitlines()[-5:]}


def msst_tree(case: ParityCase, env: Env) -> tuple:
    """The MSST checkout to run (the case's tree): pristine, or a copy with the author's model file dropped in."""
    pristine = env.path(case.reference.tree or MSST_DIR)
    if not pristine.is_dir():
        raise ParityError(f"reference checkout missing: {pristine}")
    ref = case.reference
    if not ref.author_file:
        return pristine, {}
    author = env.path(ref.author_file)
    author_hash = check_hash(author, "", "author file")
    work = env.cache / "refs" / "work" / f"msst_{case.key}"
    marker = work / ".parity_author_sha256"
    if not work.is_dir() or not marker.is_file() or marker.read_text().strip() != author_hash:
        if work.exists():
            shutil.rmtree(work)
        shutil.copytree(pristine, work, ignore=shutil.ignore_patterns("__pycache__", ".git", "gui", "docs", "tests"))
        shutil.copy2(author, work / ref.author_dest)
        marker.write_text(author_hash)
    return work, {"author_file": ref.author_file, "author_file_sha256": author_hash, "author_dest": ref.author_dest,
                  "author_repo": ref.author_repo, "author_revision": ref.author_revision}


def prepare_model(case: ParityCase, env: Env, work: Path) -> Path:
    """The model file both runs use: the cached file itself, or (``prepare="perturb"``) a copy with
    the last weight tensor nudged by one part in a million, so its UVR hash matches no table and the
    installer has nothing but the file to go by. The nudge is the same for both sides."""
    src = env.path(case.model)
    if case.prepare != "perturb":
        return src
    import torch

    from uvr6.models.registry import uvr_model_hash

    state = torch.load(str(src), map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ParityError("perturb needs a plain state dict")
    last = [k for k, v in state.items() if hasattr(v, "dtype") and v.dtype.is_floating_point][-1]
    state[last] = state[last] * (1.0 + 1e-6)
    # saved under the extension a user's file would have (a VR model is a .pth, the installer reads
    # the kind from the extension before the weights)
    suffix = ".pth" if case.arch == "vr" else src.suffix
    dst = work / ("unseen_" + src.stem + suffix)
    torch.save(state, str(dst))
    if uvr_model_hash(dst) == uvr_model_hash(src):
        raise ParityError("the nudged copy still hashes like the original")
    return dst


def run_msst(case: ParityCase, env: Env, device: str, fixture: Path, config: Path, work: Path, model_path: Path) -> tuple:
    """MSST's inference.py on a folder holding the fixture (or one mono file per channel), 32 bit
    float output, no TTA, no bigshifts. Returns {reference stem: path} and the run description."""
    tree, extra = msst_tree(case, env)
    in_dir = work / "ref_in"
    out_dir = work / "ref_out"
    for d in (in_dir, out_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    names = []
    if case.reference.split_channels:
        data, sr = read_audio(fixture)
        for ch in range(data.shape[1]):
            name = f"{fixture.stem}_ch{ch}"
            sf.write(str(in_dir / (name + ".wav")), data[:, ch], sr, subtype="FLOAT")
            names.append(name)
    else:
        shutil.copy2(fixture, in_dir / fixture.name)
        names.append(fixture.stem)
    cmd = [env.python, "inference.py", "--model_type", case.reference.model_type, "--config_path", config,
           "--start_check_point", model_path, "--input_folder", in_dir, "--store_dir", out_dir, "--disable_detailed_pbar"]
    # the tree's own command line: an older tree (or a fork) may lack the float output switch and the
    # file name template, and then writes float wav files named by stem under the mixture's folder anyway
    settings_text = (tree / "utils" / "settings.py").read_text(encoding="utf-8", errors="replace") if (tree / "utils" / "settings.py").is_file() else ""
    if "'FLOAT'" in settings_text or '"FLOAT"' in settings_text:
        cmd += ["--pcm_type", "FLOAT"]
    if "filename_template" in settings_text:
        cmd += ["--filename_template", "{file_name}/{instr}"]
    if device == "cpu":
        cmd.append("--force_cpu")
    cmd += list(case.reference.args)
    info = _run(cmd, tree, work / "reference.log", pythonpath=tuple(env.path(p) for p in case.reference.pythonpath))
    info.update(extra)
    info["tree"] = str(tree)
    outputs = {}
    for name in names:
        files = [p for p in sorted(out_dir.rglob("*")) if p.is_file() and p.suffix.lower() in (".wav", ".flac")
                 and (p.parent.name == name or p.stem.startswith(name + "_"))]
        if not files:
            raise ParityError(f"the reference wrote nothing for {name}: {sorted(str(p.relative_to(out_dir)) for p in out_dir.rglob('*') if p.is_file())}")
        for p in files:
            stem = p.stem if p.parent.name == name else p.stem[len(name) + 1:]
            outputs.setdefault(stem, []).append(p)
    return outputs, info


def run_vr6(case: ParityCase, env: Env, device: str, fixture: Path, work: Path, model_path: Path) -> tuple:
    """tsurumeso's inference.py (16 bit PCM output) and the same code driven to a float output."""
    tree = env.path(VR6_DIR)
    if not (tree / "inference.py").is_file():
        raise ParityError(f"vocal-remover checkout missing: {tree}")
    out_dir = work / "ref_out"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    gpu = "0" if device == "cuda" else "-1"
    cmd = [env.python, "inference.py", "--pretrained_model", model_path, "--input", fixture,
           "--output_dir", out_dir, "--gpu", gpu] + list(case.reference.args)
    info = _run(cmd, tree, work / "reference.log")
    outputs = {}
    for p in sorted(out_dir.glob(f"{fixture.stem}_*.wav")):
        outputs.setdefault(p.name[len(fixture.stem) + 1:-4], []).append(p)
    # the same original code, written as float by a thin driver (only the output subtype differs)
    float_dir = work / "ref_out_float"
    float_dir.mkdir(exist_ok=True)
    cmd_f = [env.python, DRIVERS / "vr6_float.py", tree, model_path, fixture, float_dir, gpu] + list(case.reference.args)
    info_f = _run(cmd_f, tree, work / "reference_float.log")
    info["float_driver"] = {"command": info_f["command"], "seconds": info_f["seconds"]}
    for p in sorted(float_dir.glob(f"{fixture.stem}_*.wav")):
        outputs.setdefault(p.name[len(fixture.stem) + 1:-4] + " (float)", []).append(p)
    info["tree"] = str(tree)
    return outputs, info


def run_xlance(case: ParityCase, env: Env, device: str, fixture: Path, work: Path, model_path: Path) -> tuple:
    """The xlance-msr Space's inference.py: the checkpoint under its own name beside the Space's
    configs (the script reads ./configs/<stem>.yaml), the fixture alone in a folder, the output
    file named like the input. One stem per model: it is keyed by the model's stem code."""
    tree = env.path(case.reference.tree)
    if not (tree / "inference.py").is_file():
        raise ParityError(f"xlance Space checkout missing: {tree}")
    ckpt_dir = tree / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    stem = Path(case.config).stem                      # the Space config this model is named after
    ckpt = ckpt_dir / f"{stem}.pth"
    if not ckpt.is_file() or ckpt.stat().st_size != Path(model_path).stat().st_size:
        shutil.copy2(model_path, ckpt)
    in_dir = work / "ref_in"
    out_dir = work / "ref_out"
    for d in (in_dir, out_dir):
        if d.exists():
            shutil.rmtree(d)
    in_dir.mkdir(parents=True)
    shutil.copy2(fixture, in_dir / fixture.name)
    cmd = [env.python, "inference.py", "--checkpoint", f"checkpoints/{stem}.pth", "--input_dir", in_dir, "--output_dir", out_dir,
           "--device", "cuda" if device == "cuda" else "cpu", "--no-eval"] + list(case.reference.args)
    pythonpath = tuple(env.path(p) for p in case.reference.pythonpath)
    code = case.outputs[0][0]
    outputs = {}
    try:
        info = _run(cmd, tree, work / "reference.log", pythonpath=pythonpath)
        files = sorted(p for p in out_dir.iterdir() if p.suffix.lower() in (".wav", ".flac"))
        if not files:
            raise ParityError("the Space wrote nothing")
        outputs[code] = files
    except ParityError as e:
        # the Space pins librosa 0.9.2: with librosa 1.0 its positional resample call (48 kHz models)
        # raises, so only the driver below speaks for those models (recorded as such)
        info = {"entry_point_error": str(e).splitlines()[-1][:300], "command": [str(c) for c in cmd]}
    info["tree"] = str(tree)
    info["checkpoint_sha256"] = sha256_of(model_path)
    # the same Space code, written as float by a thin driver (only the output subtype and the
    # resample call's form differ): soxr_hq, what UVR6 uses, and for a model at another rate also
    # kaiser_best, the default of the librosa the Space pins (informational)
    rate = int(((load_config(tree / "configs" / f"{stem}.yaml").get("data") or {}).get("sample_rate")) or 44100)
    for res_type, label in (("soxr_hq", " (float)"), ("kaiser_best", " (float, kaiser_best)")):
        if res_type == "kaiser_best" and rate == 44100:
            continue
        float_out = work / f"ref_out_float_{res_type}" / (fixture.stem + ".wav")
        float_out.parent.mkdir(exist_ok=True)
        cmd_f = [env.python, DRIVERS / "xlance_float.py", tree, ckpt, fixture, float_out, "cuda" if device == "cuda" else "cpu", res_type]
        info_f = _run(cmd_f, tree, work / f"reference_float_{res_type}.log", pythonpath=pythonpath)
        info.setdefault("float_driver", {})[res_type] = {"command": info_f["command"], "seconds": info_f["seconds"]}
        outputs[code + label] = [float_out]
    return outputs, info


def run_medleyvox(case: ParityCase, env: Env, device: str, fixture: Path, config_path: Path, work: Path,
                  model_path: Path) -> tuple:
    """The repository's ``python -m svs.inference`` (its 16 bit PCM output) and the same code driven
    to a float output. The model goes where the entry point looks for it
    (``<model_dir>/checkpoint/<exp_name>/vocals.pth`` and ``vocals.json``), the fixture alone in an
    input folder, the mode from the case's arguments."""
    tree = env.path(case.reference.tree)
    if not (tree / "svs" / "inference.py").is_file():
        raise ParityError(f"MedleyVox checkout missing: {tree}")
    exp = "vocals_238"
    model_dir = work / "ref_model"
    exp_dir = model_dir / "checkpoint" / exp
    in_dir = work / "ref_in"
    out_dir = work / "ref_out"
    float_dir = work / "ref_out_float"
    for d in (model_dir, in_dir, out_dir, float_dir):
        if d.exists():
            shutil.rmtree(d)
    exp_dir.mkdir(parents=True)
    in_dir.mkdir()
    out_dir.mkdir()
    float_dir.mkdir()
    shutil.copy2(model_path, exp_dir / "vocals.pth")
    shutil.copy2(config_path, exp_dir / "vocals.json")
    shutil.copy2(fixture, in_dir / fixture.name)
    gpu = "True" if device == "cuda" else "False"
    cmd = [env.python, "-m", "svs.inference", "--target", "vocals", "--exp_name", exp, "--model_dir", model_dir,
           "--inference_data_dir", in_dir, "--results_save_dir", out_dir, "--use_gpu", gpu] + list(case.reference.args)
    info = _run(cmd, tree, work / "reference.log", pythonpath=tuple(env.path(p) for p in case.reference.pythonpath))
    outputs = {}
    for p in sorted(out_dir.rglob(f"{fixture.stem}_*.wav")):
        outputs.setdefault(p.name[len(fixture.stem) + 1:-4], []).append(p)
    mode = "ola" if "--use_overlapadd" in case.reference.args else "whole"
    cmd_f = [env.python, DRIVERS / "medleyvox_float.py", tree, model_dir, exp, in_dir / fixture.name, float_dir, mode, gpu]
    info_f = _run(cmd_f, tree, work / "reference_float.log", pythonpath=tuple(env.path(p) for p in case.reference.pythonpath))
    info["float_driver"] = {"command": info_f["command"], "seconds": info_f["seconds"]}
    for p in sorted(float_dir.glob(f"{fixture.stem}_*.wav")):
        outputs.setdefault(p.name[len(fixture.stem) + 1:-4] + " (float)", []).append(p)
    info["tree"] = str(tree)
    return outputs, info


def run_universr(case: ParityCase, env: Env, device: str, fixture: Path, config_path: Path, work: Path, model_path: Path) -> tuple:
    """The repository's ``UniverSR.from_local`` and ``enhance`` with the case's seed, solver, steps and
    guidance, through the driver (the entry point has no seed option), writing 48 kHz float."""
    tree = env.path(case.reference.tree)
    if not (tree / "universr").is_dir():
        raise ParityError(f"UniverSR checkout missing: {tree}")
    out_dir = work / "ref_out"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    rate = sf.info(str(fixture)).samplerate
    seed, steps, method, guidance = case.reference.args
    out = out_dir / f"{fixture.stem}_upscaled.wav"
    cmd = [env.python, DRIVERS / "universr_ref.py", tree, model_path, config_path, fixture, out, str(rate), seed, device,
           steps, method, guidance]
    info = _run(cmd, tree, work / "reference.log")
    if not out.is_file():
        raise ParityError("the reference wrote no output")
    info["tree"] = str(tree)
    info["input_sr"] = rate
    return {"upscaled": [out]}, info


def run_deformer(case: ParityCase, env: Env, device: str, fixture: Path, work: Path, model_path: Path) -> tuple:
    """The DeFormer repository's ``Separator`` with its defaults, through the driver (the CLI writes
    no float output): one float file per stem, under the package's stem names."""
    tree = env.path(case.reference.tree)
    if not (tree / "deformer" / "inference.py").is_file():
        raise ParityError(f"DeFormer checkout missing: {tree}")
    out_dir = work / "ref_out"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    cmd = [env.python, DRIVERS / "deformer_float.py", tree, model_path, fixture, out_dir, device]
    info = _run(cmd, tree, work / "reference.log")
    outputs = {ref: [out_dir / f"{ref}.wav"] for ref, *_ in case.outputs if (out_dir / f"{ref}.wav").is_file()}
    if not outputs:
        raise ParityError("the reference wrote no output")
    info["tree"] = str(tree)
    return outputs, info


def run_hist_denoiser(case: ParityCase, env: Env, device: str, fixture: Path, work: Path, model_path: Path) -> tuple:
    """The repository's ``inference_pipeline.py`` with the denoiser alone (hydra, its 16 bit PCM
    output beside the input) and the same code driven to a float output. The pipeline takes the
    GPU whenever torch sees one, so the CPU run hides the GPUs from it."""
    from tools.parity.cases import HIST_BWE_CKPT, HIST_BWE_SHA

    tree = env.path(case.reference.tree)
    if not (tree / "inference_pipeline.py").is_file():
        raise ParityError(f"bwe_historical_recordings checkout missing: {tree}")
    bwe = env.path(HIST_BWE_CKPT)
    bwe_hash = check_hash(bwe, HIST_BWE_SHA, "bandwidth extension checkpoint the pipeline loads")
    in_dir = work / "ref_in"
    float_dir = work / "ref_out_float"
    for d in (in_dir, float_dir, work / "hydra"):
        if d.exists():
            shutil.rmtree(d)
    in_dir.mkdir()
    float_dir.mkdir()
    shutil.copy2(fixture, in_dir / fixture.name)
    extra = {} if device == "cuda" else {"CUDA_VISIBLE_DEVICES": "-1"}     # "" leaves is_available() True with no devices
    cmd = [env.python, "inference_pipeline.py", f"checkpoint={bwe}", f"checkpoint_denoiser={model_path}",
           f"inference.audio={in_dir / fixture.name}", "inference.apply_lpf=False", "inference.use_denoiser=True",
           "inference.use_bwe=False", "inference.exp_name=parity", f"hydra.run.dir={work / 'hydra'}"]
    info = _run(cmd, tree, work / "reference.log", extra_env=extra)
    outputs = {}
    for p in sorted(in_dir.glob(f"{fixture.stem}_parity_*.wav")):
        name = p.name[len(fixture.stem) + len("_parity_"):-4]
        if name != "input":
            outputs.setdefault(name, []).append(p)
    cmd_f = [env.python, DRIVERS / "hist_denoiser_float.py", tree, model_path, in_dir / fixture.name, float_dir, device]
    info_f = _run(cmd_f, tree, work / "reference_float.log", extra_env=extra)
    info["float_driver"] = {"command": info_f["command"], "seconds": info_f["seconds"]}
    for p in sorted(float_dir.glob(f"{fixture.stem}_*.wav")):
        outputs.setdefault(p.name[len(fixture.stem) + 1:-4] + " (float)", []).append(p)
    info["tree"] = str(tree)
    info["bandwidth_extension_checkpoint"] = {"file": HIST_BWE_CKPT, "sha256": bwe_hash, "used": False}
    info["cpu_run_hides_gpus"] = device != "cuda"
    return outputs, info


def run_audiosr(case: ParityCase, env: Env, device: str, fixture: Path, work: Path, model_path: Path) -> tuple:
    """The repository's ``python -m audiosr`` (its 16 bit PCM output cut with ffmpeg) and the same code
    driven to a float output, both against the cached checkpoint (``download_checkpoint`` redirected
    to it) with the case's steps, guidance and seed. The RoBERTa files the reference's unused CLAP
    branch fetches at construction go to the cache's ``hf_cache`` folder."""
    tree = env.path(case.reference.tree)
    if not (tree / "audiosr" / "__main__.py").is_file():
        raise ParityError(f"AudioSR checkout missing: {tree}")
    hf_cache = env.path("hf_cache")
    hf_cache.mkdir(exist_ok=True)
    in_dir = work / "ref_in"
    out_dir = work / "ref_out"
    float_dir = work / "ref_out_float"
    for d in (in_dir, out_dir, float_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir()
    shutil.copy2(fixture, in_dir / fixture.name)
    settings = case.uvr6
    steps, guidance, seed = str(settings["audiosr_steps"]), str(settings["audiosr_guidance"]), str(settings["audiosr_seed"])
    pythonpath = tuple(env.path(p) for p in case.reference.pythonpath)
    cmd = [env.python, DRIVERS / "audiosr_cli.py", tree, model_path, hf_cache, "-i", in_dir / fixture.name, "-s", out_dir,
           "--model_name", "basic", "--ddim_steps", steps, "--guidance_scale", guidance, "--seed", seed, "-d", device]
    cmd += list(case.reference.args)
    outputs = {}
    try:
        info = _run(cmd, tree, work / "reference.log", pythonpath=pythonpath)
        for p in sorted(out_dir.rglob(f"{fixture.stem}_*.wav")):
            outputs.setdefault(p.name[len(fixture.stem) + 1:-4], []).append(p)
        if not outputs:
            raise ParityError("the entry point wrote nothing")
    except ParityError as e:
        # at d312fbab the entry point's save step calls .cpu() on the numpy array its whole file path
        # returns (an upstream bug, the chunking path returns a tensor): only the float driver below,
        # the same code up to the write, speaks for that path (recorded as such)
        info = {"entry_point_error": str(e).splitlines()[-1][:300], "command": [str(c) for c in cmd]}
    cmd_f = [env.python, DRIVERS / "audiosr_float.py", tree, model_path, hf_cache, in_dir / fixture.name, float_dir, device,
             steps, guidance, seed] + (["chunk"] if "--chunking" in case.reference.args else [])
    info_f = _run(cmd_f, tree, work / "reference_float.log", pythonpath=pythonpath)
    info["float_driver"] = {"command": info_f["command"], "seconds": info_f["seconds"]}
    for p in sorted(float_dir.glob(f"{fixture.stem}_*.wav")):
        outputs.setdefault(p.name[len(fixture.stem) + 1:-4] + " (float)", []).append(p)
    info["tree"] = str(tree)
    return outputs, info


def run_uvr5(case: ParityCase, env: Env, device: str, fixture: Path, work: Path, model_path: Path) -> tuple:
    """UVR5's own separate.py through the uvr5_mdx.py driver, 32 bit float output."""
    out_dir = work / "ref_out"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    params = json.dumps(case.uvr6)
    cmd = [env.python, DRIVERS / "uvr5_mdx.py", ROOT, model_path, fixture, out_dir, device, params]
    info = _run(cmd, ROOT, work / "reference.log")
    outputs = {}
    for p in sorted(out_dir.glob("*.wav")):
        stem = p.stem.rsplit("_(", 1)[-1].rstrip(")") if "_(" in p.stem else p.stem
        outputs.setdefault(stem, []).append(p)
    info["tree"] = str(ROOT / "reference" / "uvr5")
    return outputs, info


def published_outputs(case: ParityCase, env: Env) -> tuple:
    """The author's published stems, keyed like a reference run's (by the case's reference stem
    name for the UVR6 stem each file stands for)."""
    outputs = {}
    by_uvr_stem = {pair[1]: pair[0] for pair in case.outputs}
    for rel, stem in case.reference.published:
        p = env.path(rel)
        if not p.is_file():
            raise ParityError(f"published reference missing: {p}")
        outputs.setdefault(by_uvr_stem.get(stem, stem), []).append(p)
    return outputs, {"published": [{"file": rel, "sha256": sha256_of(env.path(rel))} for rel, _ in case.reference.published]}


# ----------------------------------------------------------------------------------------- the UVR6 run
# keys of ``ParityCase.uvr6`` that are settings of the run, not parameters of the model
RUN_SETTINGS = ("performance_profile",)


def uvr6_settings(case: ParityCase, device: str, config: dict | None, export: Path, model_key: str) -> dict:
    """The UVR6 settings equivalent to the reference's: float output, no normalization, the
    config's overlap and batch for a yaml model, UVR5's defaults for a classic MDX-Net model, the
    reference's crop, batch and no post processing for VR."""
    s = {"is_gpu_conversion": device == "cuda", "export_path": str(export), "wav_type_set": "32-bit Float",
         "is_normalization": False}
    if case.arch == "mdxc":
        from uvr6 import constants as c

        inference = (config or {}).get("inference") or {}
        s.update({"mdx_net_model": model_key, "mdx_segment_size": c.DEF_OPT,
                  "overlap_mdx23": str(int(inference.get("num_overlap", 2) or 2)),
                  "mdx_batch_size": str(int(inference.get("batch_size", 1) or 1))})
        instruments = ((config or {}).get("training") or {}).get("instruments") or []
        target = ((config or {}).get("training") or {}).get("target_instrument")
        if len(instruments) > 2 and not target:
            s["mdx_stems"] = c.ALL_STEMS
        # a case may ask for a run setting of its own (the Custom profile: one chunk per pass, as
        # the reference runs, where the Auto profile would batch several on a large GPU)
        s.update({k: v for k, v in case.uvr6.items() if k in RUN_SETTINGS})
    elif case.arch == "mdx":
        s.update({"mdx_net_model": model_key})
    elif case.arch == "vr":
        s.update({"vr_model": model_key, "window_size": 256, "batch_size": "4", "aggression_setting": 0,
                  "is_tta": False, "is_post_process": False, "is_high_end_process": False})
    elif case.arch == "medleyvox":
        s.update({"medleyvox_model": model_key, "medleyvox_mode": case.uvr6.get("medleyvox_mode", "Whole file")})
    elif case.arch == "hist_denoiser":
        s.update({"historical_denoiser_model": model_key})
    elif case.arch == "audiosr":
        s.update({"audiosr_model": model_key})
        s.update({k: v for k, v in case.uvr6.items() if k.startswith("audiosr_")})
    elif case.arch == "universr":
        from uvr6 import constants as c

        s.update({"universr_model": model_key, "universr_bandwidth": c.UNIVERSR_BANDWIDTHS[0]})
        s.update({k: v for k, v in case.uvr6.items() if k.startswith("universr_")})
    return s


def run_uvr6(case: ParityCase, env: Env, device: str, fixture: Path, config_path: Path | None, work: Path,
             model_path: Path | None = None) -> tuple:
    """Install the model in a fresh models folder the way UVR5's install dialog did (or, for
    ``install="installer"``, through uvr6.models.installer with only the file to go by), run the
    pipeline on the fixture, return {uvr6 stem: path} and the settings used."""
    sys.path.insert(0, str(ROOT))
    from uvr6 import constants as c
    from uvr6.inference.context import EnsembleSelection
    from uvr6.inference.pipeline import SeparationJob, run_separation
    from uvr6.inference.progress import RecordingReporter
    from uvr6.models import MetadataTables, ModelRegistry
    from uvr6.models.registry import uvr_model_hash
    from uvr6.paths import AppPaths
    from uvr6.settings import Settings

    models_dir = work / "models"
    user = work / "user"
    export = work / "uvr6_out"
    for d in (models_dir, user, export):
        if d.exists():
            shutil.rmtree(d)
    for sub in ("VR_Models/model_data", "MDX_Net_Models/model_data/mdx_c_configs", "Demucs_Models/model_data",
                "Demucs_Models/v3_v4_repo", "Apollo_Models/model_data", "Apollo_Models/model_configs"):
        (models_dir / sub).mkdir(parents=True, exist_ok=True)
    user.mkdir()
    export.mkdir()
    src = Path(model_path) if model_path else env.path(case.model)
    params = {k: v for k, v in case.uvr6.items() if k not in RUN_SETTINGS}
    config = None
    if case.arch == "medleyvox":
        return _run_uvr6_medleyvox(case, env, device, fixture, src, config_path, models_dir, user, export)
    if case.arch == "hist_denoiser":
        return _run_uvr6_hist_denoiser(case, env, device, fixture, src, models_dir, user, export)
    if case.arch == "universr":
        return _run_uvr6_tool_install(case, env, device, fixture, src, config_path, models_dir, user, export)
    if case.arch == "audiosr":
        return _run_uvr6_audiosr(case, env, device, fixture, src, models_dir, user, export)
    if case.install == "installer":
        return _run_uvr6_installed(case, env, device, fixture, src, models_dir, user, export)
    if case.arch == "mdxc":
        folder = "MDX_Net_Models"
        # a Roformer saved as .pth (the xlance models) or a DeFormer .pt is installed as .ckpt, as the installer does
        suffix = ".ckpt" if src.suffix.lower() in (".pth", ".pt") else src.suffix
        dst = models_dir / folder / (case.key + suffix)
        shutil.copy2(src, dst)
        cfg_name = case.key + ".yaml"
        shutil.copy2(config_path, models_dir / folder / "model_data" / "mdx_c_configs" / cfg_name)
        config = load_config(config_path)
        # the kind UVR's install dialog would record: the case's kind (a legacy type or a community
        # variant); the legacy families are recorded under their model type names
        legacy_types = {"BS-Roformer": c.BSRO_MODEL_TYPE, "Mel-Band Roformer": c.MELRO_MODEL_TYPE, "SCNet": c.SCNET_MODEL_TYPE,
                        "Bandit v2": c.BANDIT_2_MODEL_TYPE, "Bandit": c.BANDIT_MODEL_TYPE, "MDX23C": c.MDX23C_MODEL_TYPE}
        model_type = params.get("model_type", legacy_types.get(case.kind, case.kind))
        params = {"config_yaml": cfg_name, "is_karaoke": False, "is_roformer": "Roformer" in model_type,
                  "model_type": model_type}
        model_key = dst.name
        method = c.MDX_ARCH_TYPE
    elif case.arch == "mdx":
        folder = "MDX_Net_Models"
        dst = models_dir / folder / src.name
        shutil.copy2(src, dst)
        # a classic MDX-Net model is listed under its mapped name (UVR5's model_name_mapper), its
        # settings come from the bundled hash table: nothing is written for it
        mapper_file = ROOT / "uvr6" / "data" / "mdx_model_name_mapper.json"
        mapper = json.loads(mapper_file.read_text(encoding="utf-8")) if mapper_file.is_file() else {}
        model_key = mapper.get(dst.stem, dst.stem)
        method = c.MDX_ARCH_TYPE
        params = None
    elif case.arch == "vr":
        folder = "VR_Models"
        dst = models_dir / folder / (case.key + ".pth")
        shutil.copy2(src, dst)
        model_key = case.key
        method = c.VR_ARCH_PM
    else:
        raise ParityError(f"unknown arch {case.arch}")
    digest = uvr_model_hash(dst)
    if params is not None and case.arch == "mdxc":
        # what the bundled table states about this very file (found by its hash) holds for it in
        # UVR6 whatever yaml sits beside it: the rate a model was trained at
        table_file = ROOT / "uvr6" / "data" / "mdx_model_data.json"
        bundled = json.loads(table_file.read_text(encoding="utf-8")).get(digest) if table_file.is_file() else None
        if isinstance(bundled, dict) and "sample_rate" in bundled:
            params["sample_rate"] = bundled["sample_rate"]
    if params is not None:
        with open(models_dir / folder / "model_data" / f"{digest}.json", "w", encoding="utf-8") as f:
            json.dump(params, f, indent=4)
    paths = AppPaths(base_dir=ROOT, user_data_dir=user, models_dir=models_dir)
    paths.ensure_dirs()
    registry, metadata = ModelRegistry(paths), MetadataTables(paths)
    settings = uvr6_settings(case, device, config, export, model_key)
    job = SeparationJob(settings=Settings(settings), input_paths=[str(fixture)], process_method=method,
                        ensemble=EnsembleSelection())
    reporter = RecordingReporter()
    t0 = time.time()
    result = run_separation(job, paths, registry, metadata, reporter)
    seconds = round(time.time() - t0, 1)
    if not result.ok or result.error:
        raise ParityError(f"UVR6 run failed: {result.error!r}\n" + "\n".join(reporter.lines[-10:]))
    outputs = {}
    for f in result.written_files:
        name = Path(f).stem
        stem = name.rsplit("_(", 1)[-1].rstrip(")") if "_(" in name else name
        outputs.setdefault(stem, []).append(Path(f))
    info = {"settings": settings, "params": params, "model_hash": digest, "written": [relative(f) for f in result.written_files],
            "seconds": seconds, "console": [line for line in reporter.lines if "variant" in line.lower()][-3:]}
    return outputs, info


def _run_uvr6_installed(case: ParityCase, env: Env, device: str, fixture: Path, src: Path, models_dir: Path, user: Path,
                        export: Path) -> tuple:
    """The Install Model path (VR models only): inspect the file, let the installer validate it with
    the real loader, register it with the settings Model Settings would record from the probe (the
    stem from the case, the hop half the window, the rate 44100), then separate."""
    from uvr6 import constants as c
    from uvr6.inference.context import EnsembleSelection
    from uvr6.inference.pipeline import SeparationJob, run_separation
    from uvr6.inference.progress import RecordingReporter
    from uvr6.models import MetadataTables, ModelRegistry
    from uvr6.models import installer as I
    from uvr6.paths import AppPaths
    from uvr6.settings import Settings

    if case.arch != "vr":
        raise ParityError("the installer path is implemented for VR models")
    paths = AppPaths(base_dir=ROOT, user_data_dir=user, models_dir=models_dir)
    paths.ensure_dirs()
    registry, metadata = ModelRegistry(paths), MetadataTables(paths)
    info = I.inspect(str(src), metadata)
    if info.error:
        raise ParityError("inspect refused the file: " + info.error)
    if info.known:
        raise ParityError("the installer already knew the file: not an unseen model")
    if info.kind != I.KIND_VR6:
        raise ParityError(f"inspect read {info.kind!r}, not {I.KIND_VR6!r}: {info.reason}")
    n_fft = int(info.probe["n_fft"])
    param = "1band_sr44100_hl2048_nf4096" if n_fft == 4096 else "1band_sr44100_hl1024"
    settings_recorded = {"vr_model_param": param, "primary_stem": case.uvr6.get("primary_stem", c.INST_STEM),
                         "vr_version": 6, "vr6_hop_length": int(case.uvr6.get("vr6_hop_length", n_fft // 2)),
                         "vr6_sample_rate": int(case.uvr6.get("vr6_sample_rate", 44100))}
    target = case.key + ".pth"
    result = I.install(str(src), c.VR_ARCH_TYPE, info.kind, registry, metadata, paths, target_name=target,
                       params_resolver=lambda *a: settings_recorded, probe=info.probe)
    if not result.ok:
        raise ParityError("install failed: " + result.reason + " " + (result.detail or ""))
    registry.refresh()
    names = [m.model_name for m in registry.models(c.VR_ARCH_TYPE)]
    if case.key not in names:
        raise ParityError(f"the installed model is not listed: {names}")
    settings = uvr6_settings(case, device, None, export, case.key)
    job = SeparationJob(settings=Settings(settings), input_paths=[str(fixture)], process_method=c.VR_ARCH_PM,
                        ensemble=EnsembleSelection())
    reporter = RecordingReporter()
    t0 = time.time()
    run = run_separation(job, paths, registry, metadata, reporter)
    seconds = round(time.time() - t0, 1)
    if not run.ok or run.error:
        raise ParityError("UVR6 run failed: " + repr(run.error) + "\n" + "\n".join(reporter.lines[-10:]))
    outputs = {}
    for f in run.written_files:
        name = Path(f).stem
        stem = name.rsplit("_(", 1)[-1].rstrip(")") if "_(" in name else name
        outputs.setdefault(stem, []).append(Path(f))
    info_out = {"settings": settings, "params": settings_recorded, "model_hash": result.hash, "installed_as": target,
                "inspect": {"kind": info.kind, "reason": info.reason, "probe": dict(info.probe)}, "family": result.family,
                "written": [relative(f) for f in run.written_files], "seconds": seconds}
    return outputs, info_out


def _run_uvr6_medleyvox(case: ParityCase, env: Env, device: str, fixture: Path, src: Path, config_path: Path,
                        models_dir: Path, user: Path, export: Path) -> tuple:
    """The Install Model path for a MedleyVox checkpoint (the file and its json), then the Separate
    Voices tool in the case's mode through run_audio_tool, as the Audio Tools panel runs it."""
    from uvr6 import constants as c
    from uvr6.inference.progress import RecordingReporter
    from uvr6.models import MetadataTables, ModelRegistry
    from uvr6.models import installer as I
    from uvr6.paths import AppPaths
    from uvr6.settings import Settings
    from uvr6.tools.runner import AudioToolJob, run_audio_tool

    paths = AppPaths(base_dir=ROOT, user_data_dir=user, models_dir=models_dir)
    paths.ensure_dirs()
    registry, metadata = ModelRegistry(paths), MetadataTables(paths)
    info = I.inspect(str(src), metadata)
    if info.error:
        raise ParityError("inspect refused the file: " + info.error)
    if info.kind != I.KIND_MEDLEYVOX:
        raise ParityError(f"inspect read {info.kind!r}, not {I.KIND_MEDLEYVOX!r}: {info.reason}")
    result = I.install(str(src), c.MEDLEYVOX_TYPE, info.kind, registry, metadata, paths, probe=info.probe,
                       config_source=str(config_path))
    if not result.ok:
        raise ParityError("install failed: " + result.reason + " " + (result.detail or ""))
    registry.refresh()
    names = [m.model_name for m in registry.models(c.MEDLEYVOX_TYPE)]
    model_key = src.stem
    if model_key not in names:
        raise ParityError(f"the installed model is not listed: {names}")
    settings = uvr6_settings(case, device, None, export, model_key)
    job = AudioToolJob(settings=Settings(settings), tool=c.MEDLEYVOX_SEPARATE, input_paths=[str(fixture)])
    reporter = RecordingReporter()
    t0 = time.time()
    run = run_audio_tool(job, paths, registry, metadata, reporter)
    seconds = round(time.time() - t0, 1)
    if not run.ok or run.error:
        raise ParityError("UVR6 run failed: " + repr(run.error) + "\n" + "\n".join(reporter.lines[-10:]))
    outputs = {}
    for f in run.written_files:
        name = Path(f).stem
        stem = name.rsplit("_(", 1)[-1].rstrip(")") if "_(" in name else name
        outputs.setdefault(stem, []).append(Path(f))
    info_out = {"settings": settings, "params": {"config_yaml": Path(config_path).name}, "model_hash": result.hash,
                "installed_as": src.name, "inspect": {"kind": info.kind, "reason": info.reason, "probe": dict(info.probe)},
                "family": result.family, "written": [relative(f) for f in run.written_files], "seconds": seconds}
    return outputs, info_out


def _run_uvr6_hist_denoiser(case: ParityCase, env: Env, device: str, fixture: Path, src: Path, models_dir: Path, user: Path,
                            export: Path) -> tuple:
    """The Install Model path for the denoiser checkpoint (the file alone, the sample rate the
    published model's), then the Denoise Recording tool through run_audio_tool."""
    from uvr6 import constants as c
    from uvr6.inference.progress import RecordingReporter
    from uvr6.models import MetadataTables, ModelRegistry
    from uvr6.models import installer as I
    from uvr6.paths import AppPaths
    from uvr6.settings import Settings
    from uvr6.tools.runner import AudioToolJob, run_audio_tool

    paths = AppPaths(base_dir=ROOT, user_data_dir=user, models_dir=models_dir)
    paths.ensure_dirs()
    registry, metadata = ModelRegistry(paths), MetadataTables(paths)
    info = I.inspect(str(src), metadata)
    if info.error:
        raise ParityError("inspect refused the file: " + info.error)
    if info.kind != I.KIND_HISTORICAL_DENOISER:
        raise ParityError(f"inspect read {info.kind!r}, not {I.KIND_HISTORICAL_DENOISER!r}: {info.reason}")
    params = {"sample_rate": int(case.uvr6.get("sample_rate", 22050))}
    result = I.install(str(src), c.HISTORICAL_DENOISER_TYPE, info.kind, registry, metadata, paths, probe=info.probe, params=params)
    if not result.ok:
        raise ParityError("install failed: " + result.reason + " " + (result.detail or ""))
    registry.refresh()
    names = [m.model_name for m in registry.models(c.HISTORICAL_DENOISER_TYPE)]
    model_key = src.stem
    if model_key not in names:
        raise ParityError(f"the installed model is not listed: {names}")
    settings = uvr6_settings(case, device, None, export, model_key)
    job = AudioToolJob(settings=Settings(settings), tool=c.HISTORICAL_DENOISE, input_paths=[str(fixture)])
    reporter = RecordingReporter()
    t0 = time.time()
    run = run_audio_tool(job, paths, registry, metadata, reporter)
    seconds = round(time.time() - t0, 1)
    if not run.ok or run.error:
        raise ParityError("UVR6 run failed: " + repr(run.error) + "\n" + "\n".join(reporter.lines[-10:]))
    outputs = {}
    for f in run.written_files:
        name = Path(f).stem
        stem = name.rsplit("_(", 1)[-1].rstrip(")") if "_(" in name else name
        outputs.setdefault(stem, []).append(Path(f))
    info_out = {"settings": settings, "params": params, "model_hash": result.hash, "installed_as": result.path,
                "inspect": {"kind": info.kind, "reason": info.reason, "probe": dict(info.probe)}, "family": result.family,
                "written": [relative(f) for f in run.written_files], "seconds": seconds}
    return outputs, info_out


def _run_uvr6_audiosr(case: ParityCase, env: Env, device: str, fixture: Path, src: Path, models_dir: Path, user: Path,
                      export: Path) -> tuple:
    """The Install Model path for an AudioSR checkpoint (no config, the record names the variant), then
    the Upscale Audio (AudioSR) tool through run_audio_tool with the case's settings."""
    from uvr6 import constants as c
    from uvr6.inference.progress import RecordingReporter
    from uvr6.models import MetadataTables, ModelRegistry
    from uvr6.models import installer as I
    from uvr6.paths import AppPaths
    from uvr6.settings import Settings
    from uvr6.tools.runner import AudioToolJob, run_audio_tool

    paths = AppPaths(base_dir=ROOT, user_data_dir=user, models_dir=models_dir)
    paths.ensure_dirs()
    registry, metadata = ModelRegistry(paths), MetadataTables(paths)
    info = I.inspect(str(src), metadata)
    if info.error:
        raise ParityError("inspect refused the file: " + info.error)
    kind = info.kind or I.KIND_AUDIOSR
    if kind != I.KIND_AUDIOSR:
        raise ParityError(f"inspect read {info.kind!r}, not {I.KIND_AUDIOSR!r}: {info.reason}")
    params = info.params if info.known else {"audiosr_variant": "unknown"}
    result = I.install(str(src), c.AUDIOSR_TYPE, kind, registry, metadata, paths, probe=info.probe, params=params)
    if not result.ok:
        raise ParityError("install failed: " + result.reason + " " + (result.detail or ""))
    registry.refresh()
    names = [m.model_name for m in registry.models(c.AUDIOSR_TYPE)]
    model_key = src.stem
    if model_key not in names:
        raise ParityError(f"the installed model is not listed: {names}")
    settings = uvr6_settings(case, device, None, export, model_key)
    job = AudioToolJob(settings=Settings(settings), tool=c.AUDIOSR_UPSCALE, input_paths=[str(fixture)])
    reporter = RecordingReporter()
    t0 = time.time()
    run = run_audio_tool(job, paths, registry, metadata, reporter)
    seconds = round(time.time() - t0, 1)
    if not run.ok or run.error:
        raise ParityError("UVR6 run failed: " + repr(run.error) + "\n" + "\n".join(reporter.lines[-10:]))
    outputs = {}
    for f in run.written_files:
        name = Path(f).stem
        stem = name.rsplit("_(", 1)[-1].rstrip(")") if "_(" in name else name
        outputs.setdefault(stem, []).append(Path(f))
    info_out = {"settings": settings, "params": params, "model_hash": result.hash, "installed_as": src.name,
                "inspect": {"kind": info.kind, "known": info.known, "reason": info.reason, "probe": dict(info.probe)},
                "family": result.family, "written": [relative(f) for f in run.written_files], "seconds": seconds,
                "console": [line for line in reporter.lines if "Cutoff" in line][-2:]}
    return outputs, info_out


def _run_uvr6_tool_install(case: ParityCase, env: Env, device: str, fixture: Path, src: Path, config_path: Path,
                           models_dir: Path, user: Path, export: Path) -> tuple:
    """The Install Model path for a UniverSR checkpoint (the file with its yaml), then the Upscale
    Audio tool through run_audio_tool with the case's sampling settings."""
    from uvr6 import constants as c
    from uvr6.inference.progress import RecordingReporter
    from uvr6.models import MetadataTables, ModelRegistry
    from uvr6.models import installer as I
    from uvr6.paths import AppPaths
    from uvr6.settings import Settings
    from uvr6.tools.runner import AudioToolJob, run_audio_tool

    paths = AppPaths(base_dir=ROOT, user_data_dir=user, models_dir=models_dir)
    paths.ensure_dirs()
    registry, metadata = ModelRegistry(paths), MetadataTables(paths)
    info = I.inspect(str(src), metadata)
    if info.error:
        raise ParityError("inspect refused the file: " + info.error)
    if info.kind != I.KIND_UNIVERSR:
        raise ParityError(f"inspect read {info.kind!r}, not {I.KIND_UNIVERSR!r}: {info.reason}")
    result = I.install(str(src), c.UNIVERSR_TYPE, info.kind, registry, metadata, paths, probe=info.probe, config_source=str(config_path))
    if not result.ok:
        raise ParityError("install failed: " + result.reason + " " + (result.detail or ""))
    registry.refresh()
    names = [m.model_name for m in registry.models(c.UNIVERSR_TYPE)]
    model_key = src.stem
    if model_key not in names:
        raise ParityError(f"the installed model is not listed: {names}")
    settings = uvr6_settings(case, device, None, export, model_key)
    job = AudioToolJob(settings=Settings(settings), tool=c.UNIVERSR_UPSCALE, input_paths=[str(fixture)])
    reporter = RecordingReporter()
    t0 = time.time()
    run = run_audio_tool(job, paths, registry, metadata, reporter)
    seconds = round(time.time() - t0, 1)
    if not run.ok or run.error:
        raise ParityError("UVR6 run failed: " + repr(run.error) + "\n" + "\n".join(reporter.lines[-10:]))
    outputs = {}
    for f in run.written_files:
        name = Path(f).stem
        stem = name.rsplit("_(", 1)[-1].rstrip(")") if "_(" in name else name
        outputs.setdefault(stem, []).append(Path(f))
    info_out = {"settings": settings, "params": {"config_yaml": Path(config_path).name}, "model_hash": result.hash,
                "installed_as": result.path, "inspect": {"kind": info.kind, "reason": info.reason, "probe": dict(info.probe)},
                "family": result.family, "written": [relative(f) for f in run.written_files], "seconds": seconds,
                "console": [line for line in reporter.lines if "silence" in line.lower()][-2:]}
    return outputs, info_out


# ----------------------------------------------------------------------------------------- the case
def _environment(device: str) -> dict:
    import torch

    from uvr6.version import VERSION

    env = {"uvr6": VERSION, "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
           "platform": platform.platform(), "device": device}
    if device == "cuda" and torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
    return env


def trailing_zeros(data: np.ndarray) -> int:
    """How many samples at the end of ``data`` (samples, channels) are exactly zero in every channel."""
    nonzero = np.flatnonzero(np.abs(data).max(axis=1) if data.ndim == 2 else np.abs(data))
    return int(data.shape[0] - (nonzero[-1] + 1)) if nonzero.size else int(data.shape[0])


def compare_outputs(case: ParityCase, ref_outputs: dict, uvr_outputs: dict, float_pairs: bool = False, device: str = "cpu") -> list:
    """Every (reference stem, uvr6 stem[, channel]) of the case, decoded and compared. A reference
    that ran per channel (split_channels) gives one file per channel, compared with that channel of
    the UVR6 stem. A VR6 float driver output is compared bit for bit beside the entry point's."""
    results = []
    for pair in case.outputs:
        ref_stem, uvr_stem = pair[0], pair[1]
        channel = pair[2] if len(pair) > 2 else None
        if uvr_stem not in uvr_outputs:
            raise ParityError(f"UVR6 wrote no {uvr_stem!r} stem, only {sorted(uvr_outputs)}")
        uvr_data, uvr_sr = read_audio(uvr_outputs[uvr_stem][0])
        variants_ = []
        if ref_stem in ref_outputs or not float_pairs:
            variants_.append((ref_stem, case.max_abs, case.tolerance_note))
        if float_pairs and (ref_stem + " (float)") in ref_outputs:
            fbound = case.reference.float_max_abs
            variants_.append((ref_stem + " (float)", fbound,
                              "the same code written as float: bit identical" if fbound <= 0 else
                              "the same code written as float, within %.0e (%s)" % (fbound, case.tolerance_note)))
        if float_pairs and (ref_stem + " (float, kaiser_best)") in ref_outputs:
            variants_.append((ref_stem + " (float, kaiser_best)", float("inf"),
                              "informational: the same code resampling with kaiser_best, the default of the librosa 0.9.2 the "
                              "Space pins, against UVR6's soxr_hq (no pass rule)"))
        if not variants_:
            raise ParityError(f"the reference wrote no {ref_stem!r} stem, only {sorted(ref_outputs)}")
        for name, max_abs, note in variants_:
            if name not in ref_outputs:
                raise ParityError(f"the reference wrote no {name!r} stem, only {sorted(ref_outputs)}")
            files = ref_outputs[name]
            for idx, ref_file in enumerate(files):
                ref_data, ref_sr = read_audio(ref_file)
                resampled = False
                if ref_sr != uvr_sr:
                    # a reference written at the model's own rate (MSST writes 48 kHz for a 48 kHz
                    # config): brought to UVR's rate with the call UVR itself uses, so a UVR run that
                    # resampled its output the same way can still be bit identical
                    import librosa

                    ref_data = librosa.resample(ref_data.T, orig_sr=ref_sr, target_sr=uvr_sr, res_type="soxr_hq").T.astype(np.float32)
                    ref_data = ref_data[: uvr_data.shape[0]]
                    resampled = True
                out_channel = channel
                if case.reference.split_channels and len(files) > 1:
                    out_channel = idx
                # a reference whose inverse STFT drops the last partial hop (the xlance Space's class has
                # no length argument: its file ends in exact zeros for len mod hop samples) is compared
                # over the samples it has; the tail is counted and recorded, never silently dropped
                # ... and UVR's own fade window (MSST's too) makes the very last sample of a file that is
                # one chunk long exactly zero, where a runner without windows has a value. Either side's
                # short run of trailing zeros is left out of the comparison and both counts are recorded.
                # a side padded with silence past the other's length (the Upscale Audio tool pads the
                # reference's dropped partial hop) is cut to that length first, and the record says so
                padding = 0
                if uvr_data.shape[0] > ref_data.shape[0] and trailing_zeros(uvr_data) >= uvr_data.shape[0] - ref_data.shape[0]:
                    padding = uvr_data.shape[0] - ref_data.shape[0]
                    uvr_data = uvr_data[:ref_data.shape[0]]
                elif ref_data.shape[0] > uvr_data.shape[0] and trailing_zeros(ref_data) >= ref_data.shape[0] - uvr_data.shape[0]:
                    padding = -(ref_data.shape[0] - uvr_data.shape[0])
                    ref_data = ref_data[:uvr_data.shape[0]]
                ref_tail = trailing_zeros(ref_data)
                uvr_tail = trailing_zeros(uvr_data)
                limit = max(1, min(ref_data.shape[0], uvr_data.shape[0]) // 100)
                tail = max(ref_tail if ref_tail <= limit else 0, uvr_tail if uvr_tail <= limit else 0)
                uvr_cmp = uvr_data
                tail = max(tail, case.reference.tail_exclude)
                if tail:
                    ref_data = ref_data[:-tail]
                    uvr_cmp = uvr_data[:-tail]
                metrics = compare_arrays(ref_data, uvr_cmp, out_channel=out_channel)
                bound, snr_floor = max_abs, case.min_snr_db
                informational = max_abs == float("inf")
                allowed_diff = max(1 if resampled else 0, case.reference.max_sample_diff)
                ok = True if informational else passes(metrics, bound, snr_floor, max_sample_diff=allowed_diff)
                if device == "cuda" and not ok and not informational:
                    # the GPU rule, when the CPU rule (bit identity or the case's own bound) is not met: both
                    # sides within the CUDA bound and SNR floor; a stem that meets the case's own bound (a near
                    # silent stem one PCM step away, say) has already passed above whatever its SNR
                    bound, snr_floor = max(max_abs, case.cuda_max_abs), max(case.min_snr_db, case.cuda_min_snr_db)
                    note = note + "; on CUDA a bound of %.0e absolute and %.0f dB SNR (GPU kernels are not bit reproducible)" % (bound, snr_floor)
                    ok = passes(metrics, bound, snr_floor, max_sample_diff=allowed_diff)
                results.append({"reference_stem": name, "uvr6_stem": uvr_stem, "uvr6_channel": out_channel, "informational": informational,
                                "tail_excluded": tail, "silence_padding_excluded": padding,
                                "reference_trailing_zeros_excluded": ref_tail if tail else 0,
                                "uvr6_trailing_zeros_excluded": uvr_tail if tail else 0,
                                "reference_file": ref_file.name, "reference_sr": ref_sr, "uvr6_sr": uvr_sr,
                                "reference_resampled_to_uvr6_rate": resampled,
                                "max_abs_allowed": bound, "min_snr_db": snr_floor, "tolerance_note": note,
                                "snr_waived_near_silence": bool(near_silent(metrics) and snr_floor > float("-inf")),
                                "metrics": metrics.as_dict(), "pass": bool(ok)})
    return results


def run_case(case: ParityCase, env: Env, device: str = "cpu", keep_work: bool = True) -> dict:
    """Run one case on one device and return its record (not yet saved)."""
    if not env.available():
        raise ParityError(env.why_unavailable())
    work = env.work / case.key / device
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    model_hash = check_hash(env.path(case.model), case.model_sha256, "model")
    model_path = prepare_model(case, env, work)
    config_hash = ""
    config_path = None
    uvr6_config_path = None
    uvr6_config_hash = ""
    if case.config:
        config_path = patched_config(case, env, work, device=device)
        config_hash = check_hash(env.path(case.config), case.config_sha256, "config")
        uvr6_config_path = config_path
        if case.uvr6_config:
            bundled = ROOT / case.uvr6_config
            if not bundled.is_file():
                raise ParityError(f"UVR6's bundled config missing: {bundled}")
            uvr6_config_hash = sha256_of(bundled)
            uvr6_config_path = patched_config(case, env, work, src=bundled, tag="uvr6_", device=device, uvr6_side=True)
        elif case.reference.uvr6_override:
            uvr6_config_path = patched_config(case, env, work, tag="uvr6_", device=device, uvr6_side=True)
    fixture = env.path("fixtures") / case.fixture
    fixture_hash = check_hash(fixture, "", "fixture")
    fixture_info = sf.info(str(fixture))
    timings = {}
    notes = [case.note] if case.note else []
    if case.reference.note:
        notes.append(case.reference.note)
    ran_reference = False
    t0 = time.time()
    kind = case.reference.kind
    try:
        if kind == "msst":
            ref_outputs, ref_info = run_msst(case, env, device, fixture, config_path, work, model_path)
        elif kind == "vr6":
            ref_outputs, ref_info = run_vr6(case, env, device, fixture, work, model_path)
        elif kind == "uvr5":
            ref_outputs, ref_info = run_uvr5(case, env, device, fixture, work, model_path)
        elif kind == "xlance":
            ref_outputs, ref_info = run_xlance(case, env, device, fixture, work, model_path)
        elif kind == "medleyvox":
            ref_outputs, ref_info = run_medleyvox(case, env, device, fixture, config_path, work, model_path)
        elif kind == "hist_denoiser":
            ref_outputs, ref_info = run_hist_denoiser(case, env, device, fixture, work, model_path)
        elif kind == "audiosr":
            ref_outputs, ref_info = run_audiosr(case, env, device, fixture, work, model_path)
        elif kind == "universr":
            ref_outputs, ref_info = run_universr(case, env, device, fixture, config_path, work, model_path)
        elif kind == "deformer":
            ref_outputs, ref_info = run_deformer(case, env, device, fixture, work, model_path)
        elif kind == "published":
            ref_outputs, ref_info = published_outputs(case, env)
        else:
            raise ParityError(f"unknown reference kind {kind}")
        ran_reference = True
    except ParityError as e:
        ref_outputs, ref_info = {}, {"error": str(e)}
        notes.append("reference did not run: " + str(e).splitlines()[0])
    timings["reference_seconds"] = round(time.time() - t0, 1)
    t1 = time.time()
    uvr_outputs, uvr_info = run_uvr6(case, env, device, fixture, uvr6_config_path, work, model_path)
    timings["uvr6_seconds"] = round(time.time() - t1, 1)
    results = []
    all_pass = True
    if ran_reference:
        try:
            results = compare_outputs(case, ref_outputs, uvr_outputs,
                                      float_pairs=(kind in ("vr6", "xlance", "medleyvox", "hist_denoiser", "audiosr")), device=device)
            all_pass = bool(results) and all(r["pass"] for r in results)
        except ParityError as e:
            notes.append(str(e))
            all_pass = False
    status = status_for(kind, all_pass, ran_reference)
    if status == FUNCTIONAL_VERIFIED:
        verdict = "UVR6 ran, the reference could not be compared"
    elif all_pass:
        judged = [r for r in results if not r.get("informational")]
        worst = max((r["metrics"]["max_abs"] for r in judged), default=0.0)
        bound = max((r["max_abs_allowed"] for r in judged), default=case.max_abs)
        verdict = "bit identical" if worst == 0 else f"max abs diff {worst:.3g} within {bound:.3g}"
    else:
        failing = [r for r in results if not r["pass"]]
        verdict = "; ".join(f"{r['reference_stem']}: max abs {r['metrics']['max_abs']:.3g}, SNR {r['metrics']['snr_db']}" for r in failing) or "no stems compared"
    record = {
        "case": case.key, "row": case.row, "model_name": case.model_name, "kind": case.kind,
        "status": status, "verdict": verdict, "device": device,
        "model": {"file": case.model, "sha256": model_hash, "uvr_hash": uvr_info.get("model_hash"),
                  "prepared": case.prepare or None, "run_file": model_path.name if case.prepare else None,
                  "run_sha256": sha256_of(model_path) if case.prepare else model_hash},
        "config": {"file": case.config, "sha256": config_hash, "patch": case.reference.config_patch or None,
                   "override": case.reference.config_override or None,
                   "uvr6_override": case.reference.uvr6_override or None,
                   "cuda_override": CUDA_OVERRIDE if (device == "cuda" and case.reference.kind == "msst") else None,
                   "reference_used": relative(config_path) if config_path else None,
                   "uvr6_file": case.uvr6_config or None, "uvr6_sha256": uvr6_config_hash or None,
                   "uvr6_used": relative(uvr6_config_path) if uvr6_config_path else None},
        "reference": dict(asdict(case.reference), **ref_info),
        "fixture": {"file": case.fixture, "sha256": fixture_hash, "sample_rate": fixture_info.samplerate,
                    "channels": fixture_info.channels, "seconds": round(fixture_info.duration, 3)},
        "uvr6": uvr_info,
        "results": results,
        "environment": _environment(device),
        "timings": timings,
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "notes": notes,
    }
    if not keep_work:
        shutil.rmtree(work, ignore_errors=True)
    return record
