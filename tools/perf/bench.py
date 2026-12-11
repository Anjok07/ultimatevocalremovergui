"""The benchmark: every workload, stage by stage, before against after.

    python -m tools.perf.bench --label before                 # the synthetic workloads on the short clip
    python -m tools.perf.bench --label before --input song    # on the generated three minute track
    python -m tools.perf.bench --label before --real-models /path/to/models --tags real
    python -m tools.perf.bench --compare before after         # the two labels side by side
    python -m tools.perf.bench --profile mdx23c               # cProfile of one workload, the top of the list

Each workload runs in a process of its own (``--one``), so the peak memory, the model load and the
first inference latency are the workload's and nothing else's. The stage times come from
``uvr6.inference.timing`` with the device synchronized at every stage end, the way the "Show
processing timings" setting reports them, and "other" is what the stages do not account for: the
chunk loop's own glue, the progress calls, the file system, Python.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

from tools.perf import workloads as W

DEFAULT_WORK = Path(os.environ.get("UVR_PERF_WORK", Path.home() / ".cache" / "uvr6-perf"))
COLUMNS = ("decode", "model load", "preprocess", "to device", "spectral", "inference", "to host", "postprocess",
           "levels", "encode", "metadata", "ensemble merge", "process", "cache clear")


def _peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage / 1024.0 if sys.platform != "darwin" else usage / (1024.0 * 1024.0)


def _rss_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def _vram() -> dict:
    try:
        import torch

        if torch.cuda.is_available():
            return {"peak_allocated_mb": torch.cuda.max_memory_allocated() / 2 ** 20,
                    "peak_reserved_mb": torch.cuda.max_memory_reserved() / 2 ** 20}
    except Exception:
        pass
    return {}


def run_one(name: str, input_kind: str, work: Path, real_models: Path | None, repeat: int = 1,
            show_timings: bool = True) -> dict:
    """Run ``name`` in this process and return its record."""
    import torch

    w = W.BY_NAME[name].with_input(input_kind)
    reason = W.available(w)
    if reason:
        return {"name": name, "input": input_kind, "skipped": reason}
    t_import = time.perf_counter()
    from uvr6.inference import pipeline  # noqa: F401  (the import cost is part of the first job's latency)
    import_seconds = time.perf_counter() - t_import
    if w.models == W.REAL:
        if real_models is None or not real_models.is_dir():
            return {"name": name, "input": input_kind, "skipped": "no real models folder"}
        models_dir = real_models
    else:
        models_dir = W.make_synthetic_models(work)
    env = W.build_env(models_dir, work / "user")
    runs = []
    rss_start = _rss_mb()
    for i in range(max(1, repeat)):
        out_dir = work / "out" / f"{name}_{input_kind}_{i}"
        if out_dir.exists():
            for p in out_dir.rglob("*"):
                if p.is_file():
                    p.unlink()
        start = time.perf_counter()
        result, reporter = W.run_workload(w, env, work, out_dir, show_timings=show_timings)
        wall = time.perf_counter() - start
        if getattr(result, "error", None):
            return {"name": name, "input": input_kind, "error": repr(result.error),
                    "console": "".join(getattr(reporter, "lines", []))[-2000:]}
        timings = getattr(result, "timings", None)
        totals = timings.totals() if timings is not None else {}
        files = [f for f in (timings.files if timings is not None else []) if f.name != "(job)"]
        runs.append({
            "wall": wall,
            "stages": totals,
            "calls": {k: sum(f.calls.get(k, 0) for f in timings.files) for k in totals} if timings is not None else {},
            "first_inference": getattr(timings, "first_inference", None) if timings is not None else None,
            "files": [{"name": f.name, "total": f.total, "stages": dict(f.stages), "other": f.other} for f in files],
            "outputs": len(getattr(result, "written_files", [])),
            "schedule": getattr(result, "schedule", ""),
        })
    walls = [r["wall"] for r in runs]
    best = min(runs, key=lambda r: r["wall"])
    return {
        "name": name, "description": w.description, "input": input_kind, "kind": w.kind, "tags": list(w.tags),
        "repeat": len(runs), "wall": statistics.median(walls), "wall_min": min(walls), "wall_max": max(walls),
        "stages": best["stages"], "calls": best["calls"], "first_inference": best["first_inference"],
        "other": max(0.0, best["wall"] - sum(best["stages"].values())),
        "files": best["files"], "outputs": best["outputs"], "schedule": best["schedule"],
        "import_seconds": import_seconds, "peak_rss_mb": _peak_rss_mb(), "rss_start_mb": rss_start, "rss_end_mb": _rss_mb(),
        "vram": _vram(), "torch_threads": torch.get_num_threads(), "runs": runs,
        "platform": {"python": platform.python_version(), "torch": torch.__version__, "machine": platform.machine(),
                     "cpus": os.cpu_count()},
    }


def run_all(names: list[str], input_kind: str, work: Path, real_models: Path | None, out_dir: Path, repeat: int,
            in_process: bool, env_extra: dict | None = None) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for name in names:
        target = out_dir / f"{name}_{input_kind}.json"
        print(f"  {name} ({input_kind}) ...", end="", flush=True)
        started = time.perf_counter()
        if in_process:
            record = run_one(name, input_kind, work, real_models, repeat)
        else:
            cmd = [sys.executable, "-m", "tools.perf.bench", "--one", name, "--input", input_kind, "--work", str(work),
                   "--json", str(target), "--repeat", str(repeat)]
            if real_models is not None:
                cmd += ["--real-models", str(real_models)]
            env = {**os.environ, **(env_extra or {})}
            proc = subprocess.run(cmd, cwd=str(W.ROOT), env=env, capture_output=True, text=True)
            if proc.returncode != 0 or not target.is_file():
                record = {"name": name, "input": input_kind, "error": (proc.stderr or proc.stdout)[-3000:]}
            else:
                record = json.loads(target.read_text())
        record.setdefault("elapsed_including_startup", time.perf_counter() - started)
        target.write_text(json.dumps(record, indent=1))
        if "skipped" in record:
            print(f" skipped ({record['skipped']})")
        elif "error" in record:
            print(f" ERROR\n{record['error'][-800:]}")
        else:
            print(f" {record['wall']:.2f} s (inference {record['stages'].get('inference', 0.0):.2f} s, "
                  f"other {record['other']:.2f} s, peak {record['peak_rss_mb']:.0f} MB)")
        records.append(record)
    return records


# ---------------------------------------------------------------------------- the tables
def _fmt(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    return f"{seconds:.2f}"


def summary_table(records: list[dict]) -> str:
    head = ["workload", "input", "wall s", "first inf.", *COLUMNS, "other", "peak MB"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in records:
        if "skipped" in r or "error" in r:
            lines.append(f"| {r['name']} | {r.get('input', '')} | {'skipped' if 'skipped' in r else 'ERROR'} |" + " |" * (len(head) - 3))
            continue
        cells = [r["name"], r["input"], _fmt(r["wall"]), _fmt(r.get("first_inference"))]
        cells += [_fmt(r["stages"].get(k, 0.0)) if r["stages"].get(k, 0.0) > 0.0005 else "" for k in COLUMNS]
        cells += [_fmt(r["other"]), f"{r['peak_rss_mb']:.0f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def compare_table(before: list[dict], after: list[dict]) -> str:
    after_by = {(r["name"], r.get("input")): r for r in after}
    head = ["workload", "input", "before s", "after s", "change", "inference before", "inference after",
            "other before", "other after", "peak MB before", "peak MB after"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for b in before:
        a = after_by.get((b["name"], b.get("input")))
        if a is None or "wall" not in b or "wall" not in a:
            continue
        change = (a["wall"] - b["wall"]) / b["wall"] * 100.0 if b["wall"] else 0.0
        lines.append("| " + " | ".join([
            b["name"], b.get("input", ""), _fmt(b["wall"]), _fmt(a["wall"]), f"{change:+.0f}%",
            _fmt(b["stages"].get("inference", 0.0)), _fmt(a["stages"].get("inference", 0.0)),
            _fmt(b["other"]), _fmt(a["other"]), f"{b['peak_rss_mb']:.0f}", f"{a['peak_rss_mb']:.0f}",
        ]) + " |")
    return "\n".join(lines)


def load_label(results: Path, label: str) -> list[dict]:
    folder = results / label
    records = []
    for p in sorted(folder.glob("*.json")):
        if p.name == "summary.json":
            continue
        records.append(json.loads(p.read_text()))
    return records


def profile_one(name: str, input_kind: str, work: Path, real_models: Path | None, limit: int = 45) -> None:
    import cProfile
    import pstats

    profiler = cProfile.Profile()
    profiler.enable()
    record = run_one(name, input_kind, work, real_models, repeat=1)
    profiler.disable()
    print(json.dumps({k: record[k] for k in ("wall", "stages", "other", "first_inference") if k in record}, indent=1))
    stats = pstats.Stats(profiler)
    stats.sort_stats("cumulative").print_stats(limit)
    stats.sort_stats("tottime").print_stats(limit)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", help="name of this run (results go under <work>/results/<label>)")
    ap.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"), help="compare two labels")
    ap.add_argument("--profile", metavar="WORKLOAD", help="cProfile one workload in this process")
    ap.add_argument("--one", metavar="WORKLOAD", help=argparse.SUPPRESS)
    ap.add_argument("--json", help=argparse.SUPPRESS)
    ap.add_argument("--only", nargs="*", help="workload names")
    ap.add_argument("--tags", nargs="*", help="workload tags (vr, mdx, mdx23c, roformer, scnet, bandit, demucs, apollo, "
                                              "tta, bigshifts, ensemble, batch, output, tools, real)")
    ap.add_argument("--input", default=W.SHORT, help="short, song, or a path to an audio file")
    ap.add_argument("--work", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--results", type=Path, help="where the labels live (default <work>/results)")
    ap.add_argument("--real-models", type=Path, help="a UVR5 models folder with the real models the harness knows")
    ap.add_argument("--repeat", type=int, default=1, help="runs per workload (the median wall time is reported)")
    ap.add_argument("--in-process", action="store_true", help="run the workloads in this process (one model cache)")
    ap.add_argument("--list", action="store_true", help="list the workloads")
    args = ap.parse_args(argv)
    results = args.results or (args.work / "results")

    if args.list:
        for w in W.WORKLOADS:
            print(f"{w.name:24s} {w.models:9s} {', '.join(w.tags):28s} {w.description}")
        return 0
    if args.one:
        record = run_one(args.one, args.input, args.work, args.real_models, args.repeat)
        Path(args.json).write_text(json.dumps(record, indent=1))
        return 0
    if args.profile:
        profile_one(args.profile, args.input, args.work, args.real_models)
        return 0
    if args.compare:
        before, after = (load_label(results, label) for label in args.compare)
        print(compare_table(before, after))
        return 0
    if not args.label:
        ap.error("--label, --compare, --profile or --list")
    chosen = W.select(args.only, args.tags, real=args.real_models is not None)
    names = [w.name for w in chosen]
    out_dir = results / args.label
    print(f"{len(names)} workloads on '{args.input}' -> {out_dir}")
    records = run_all(names, args.input, args.work, args.real_models, out_dir, args.repeat, args.in_process)
    (out_dir / "summary.json").write_text(json.dumps(records, indent=1))
    table = summary_table(records)
    (out_dir / f"summary_{args.input if args.input in W.INPUT_KINDS else 'file'}.md").write_text(table + "\n")
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
