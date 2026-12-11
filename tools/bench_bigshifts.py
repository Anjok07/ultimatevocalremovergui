"""BigShifts benchmark: passes 1, 2, 3, 5 and 7 on the synthetic models of every family.

For each model and pass count: wall time, peak memory (tracemalloc, the Python side), whether
two runs agree sample for sample (determinism), whether the stems keep the input's sample
count, and the alignment of the stems against the single pass run (the lag of the cross
correlation peak, which must be 0: rotations are undone exactly). A quality figure uses
synthetic fixtures: the stems' sum against the mixture, in dB, and the change of
the stems against the single pass (how much the averaging moves the result).

    python -m tools.bench_bigshifts [--seconds 6] [--out docs/bench_bigshifts.md]
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from uvr6 import constants as c  # noqa: E402
from uvr6.inference.context import EnsembleSelection  # noqa: E402
from uvr6.inference.pipeline import SeparationJob, run_separation  # noqa: E402
from uvr6.inference.progress import RecordingReporter  # noqa: E402
from uvr6.settings import Settings  # noqa: E402

PASSES = (1, 2, 3, 5, 7)


def _lag(a: np.ndarray, b: np.ndarray) -> tuple[int, float]:
    """The lag of the correlation peak between two stems and the normalized peak (how alike they
    are: a random weight model's passes barely correlate, and a lag between unrelated signals
    means nothing, so the table prints it with the coefficient)."""
    from scipy.signal import correlate

    a = a[:, 0].astype(np.float64)
    b = b[:, 0].astype(np.float64)
    n = min(len(a), len(b), 44100 * 3)
    cc = correlate(a[:n], b[:n], mode="full")
    k = int(np.argmax(np.abs(cc)))
    coef = float(cc[k] / (np.linalg.norm(a[:n]) * np.linalg.norm(b[:n]) + 1e-12))
    return k - (n - 1), coef


def _run(paths, registry, metadata, clip: Path, out: Path, overrides: dict, method: str):
    out.mkdir(parents=True, exist_ok=True)
    settings = Settings({"is_gpu_conversion": False, "export_path": str(out), **overrides})
    job = SeparationJob(settings=settings, input_paths=[str(clip)], process_method=method, ensemble=EnsembleSelection())
    reporter = RecordingReporter()
    tracemalloc.start()
    t0 = time.perf_counter()
    result = run_separation(job, paths, registry, metadata, reporter)
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if result.error:
        raise result.error
    stems = {os.path.basename(f): sf.read(f, dtype="float32", always_2d=True)[0] for f in result.written_files}
    return stems, elapsed, peak / 1e6


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--out", default=str(ROOT / "docs" / "bench_bigshifts.md"))
    args = parser.parse_args()

    import synthetic_models as syn
    from uvr6.models import MetadataTables, ModelRegistry
    from uvr6.paths import AppPaths

    root = Path(tempfile.mkdtemp(prefix="uvr6_bench_"))
    from conftest import UVR5_MODELS

    models_dir = syn.make_models_dir(root, UVR5_MODELS if UVR5_MODELS.is_dir() else None)
    syn.make_mdx23c(models_dir)
    syn.make_melband_roformer(models_dir)
    syn.make_bs_roformer(models_dir)
    syn.make_scnet(models_dir)
    syn.make_demucs_v4(models_dir)
    paths = AppPaths(base_dir=ROOT, user_data_dir=root / "user", models_dir=models_dir)
    paths.ensure_dirs()
    registry, metadata = ModelRegistry(paths), MetadataTables(paths)

    clip = ROOT / "tests" / "data" / "synthetic_6s.wav"
    mix = sf.read(str(clip), dtype="float32", always_2d=True)[0]

    models = [
        ("MDX23C", c.MDX_ARCH_TYPE, {"mdx_net_model": "tiny_mdx23c.ckpt"}),
        ("Mel-Band Roformer", c.MDX_ARCH_TYPE, {"mdx_net_model": "tiny_melband.ckpt"}),
        ("BS-Roformer", c.MDX_ARCH_TYPE, {"mdx_net_model": "tiny_bsroformer.ckpt"}),
        ("SCNet", c.MDX_ARCH_TYPE, {"mdx_net_model": "tiny_scnet.ckpt", "mdx_stems": c.ALL_STEMS}),
        ("Demucs v4", c.DEMUCS_ARCH_TYPE, {"demucs_model": "tiny_htdemucs"}),
    ]
    lines = ["# BigShifts benchmark", "",
             "Synthetic models (the test fixtures), CPU, the 6 second synthetic clip. Times are wall clock on the "
             "benchmark machine and scale with the pass count. The figures that matter are the determinism, the "
             "sample count, the alignment lag (0 means every rotation was undone exactly) and the drift of the "
             "stems' sum from the mixture.", "",
             "The synthetic models have random weights, so their stems are not music and two of their passes "
             "correlate weakly (the r beside the lag says how strongly). The Roformer fixtures are close to "
             "pass through, which is why their sum error sits at the float32 floor and their lag is exact.", "",
             "| Model | Passes | Time (s) | Peak Python MB | Deterministic | Length kept | Lag vs 1 pass | Sum error (dB) | Change vs 1 pass (dB) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, method, overrides in models:
        base = None
        for passes in PASSES:
            over = {**overrides, "shift_averaging": "BigShifts", "bigshifts_passes": passes}
            stems, elapsed, peak = _run(paths, registry, metadata, clip, root / "out" / f"{name}_{passes}_a", over, method)
            again, _, _ = _run(paths, registry, metadata, clip, root / "out" / f"{name}_{passes}_b", over, method)
            deterministic = all(np.array_equal(stems[k], again[k]) for k in stems)
            length_ok = all(abs(len(v) - len(mix)) <= 1024 for v in stems.values())
            total = sum(stems.values())
            n = min(len(total), len(mix))
            sum_err = 20 * np.log10(np.linalg.norm(total[:n] - mix[:n]) / (np.linalg.norm(mix[:n]) + 1e-12) + 1e-12)
            if base is None:
                base = stems
                lag_text, change = "0", float("-inf")
            else:
                lags = [_lag(stems[k], base[k]) for k in stems]
                worst = max(lags, key=lambda item: abs(item[0]))
                lag_text = f"{worst[0]} (r={worst[1]:.2f})"
                change = max(20 * np.log10(np.linalg.norm(stems[k] - base[k]) / (np.linalg.norm(base[k]) + 1e-12) + 1e-12) for k in stems)
            lines.append(f"| {name} | {passes} | {elapsed:.1f} | {peak:.0f} | {'yes' if deterministic else 'NO'} | "
                         f"{'yes' if length_ok else 'NO'} | {lag_text} | {sum_err:.1f} | {'n/a' if change == float('-inf') else f'{change:.1f}'} |")
            print(lines[-1], flush=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
