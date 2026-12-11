"""Output equivalence: the files every workload writes, kept and compared sample for sample.

    python -m tools.perf.equivalence --record DIR            # run every workload, keep the decoded outputs
    python -m tools.perf.equivalence --compare DIR           # run again, compare with what DIR holds
    python -m tools.perf.equivalence --record DIR --tree /path/to/another/checkout

The record holds, per workload, the decoded PCM of every output (float32 .npy, decoded from the
file as written: a PCM_16 WAV comes back quantized, an MP3 decoded), the sample rate, the stem
names in the order they were written, the file names and the tags the files carry, and a manifest
with a SHA-256 of each decoded array. ``--compare`` reports any difference: a sample that moved,
a stem that changed name or order, a tag that went missing, a file that was not written. Nothing
is tolerated by default: the pipeline is deterministic on one machine and a performance
optimization must leave every sample where it was. ``--tolerance`` (a linear amplitude) is for a
backend whose execution is nondeterministic by nature (a GPU kernel), never for making a change
pass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf


def platform_key() -> str:
    """Which machine a record belongs to: the outputs are bit exact only on the same libraries."""
    import torch

    return (f"{platform.system().lower()}-{platform.machine()}-py{platform.python_version()}-torch{torch.__version__}"
            f"-np{np.__version__}-sf{sf.__libsndfile_version__}")


def _decode(path: str) -> tuple[np.ndarray, int]:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return data, int(sr)


def _digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float32).tobytes()).hexdigest()


def _tags(path: str) -> dict:
    try:
        from uvr6.audio import metadata as M

        tags = M.read_tags(path)
        out = {}
        for key in ("title", "artist", "album"):
            value = getattr(tags, key, None)
            if value:
                out[key] = str(value)
        return out
    except Exception:
        return {}


def outputs_of(result, work: Path) -> list[dict]:
    """The outputs of a run in the order they were written: names relative to the work folder."""
    entries = []
    for output in getattr(result.outputs, "outputs", []):
        path = output.path
        data, sr = _decode(path)
        entries.append({"file": os.path.basename(path), "stem": output.stem, "group": output.group,
                        "model": output.model_name, "samplerate": sr, "shape": list(data.shape),
                        "peak": float(np.max(np.abs(data))) if data.size else 0.0, "digest": _digest(data),
                        "tags": _tags(path), "_array": data})
    return entries


def run_workloads(names: list[str] | None, work: Path, real_models: Path | None, input_kind: str,
                  on_record) -> dict:
    """Run the workloads and hand each record to ``on_record``. Returns the manifest."""
    from tools.perf import workloads as W

    chosen = W.select(names, None, real=real_models is not None)
    manifest = {"platform": platform_key(), "input": input_kind, "workloads": {}}
    for w in chosen:
        w = w.with_input(input_kind)
        reason = W.available(w)
        if reason:
            manifest["workloads"][w.name] = {"skipped": reason}
            print(f"  {w.name}: skipped ({reason})")
            continue
        if w.models == W.REAL:
            if real_models is None:
                continue
            models_dir = real_models
        else:
            models_dir = W.make_synthetic_models(work)
        env = W.build_env(models_dir, work / "user")
        out_dir = work / "eq_out" / w.name
        if out_dir.exists():
            shutil.rmtree(out_dir)
        started = time.perf_counter()
        result, reporter = W.run_workload(w, env, work, out_dir, show_timings=False)
        if getattr(result, "error", None):
            manifest["workloads"][w.name] = {"error": repr(result.error)}
            print(f"  {w.name}: ERROR {result.error!r}")
            continue
        entries = outputs_of(result, work)
        record = {"outputs": [{k: v for k, v in e.items() if k != "_array"} for e in entries],
                  "seconds": round(time.perf_counter() - started, 3)}
        manifest["workloads"][w.name] = record
        on_record(w.name, entries)
        print(f"  {w.name}: {len(entries)} outputs in {record['seconds']:.1f} s")
    return manifest


def record(target: Path, names, work: Path, real_models, input_kind: str) -> dict:
    target.mkdir(parents=True, exist_ok=True)

    def keep(name: str, entries: list[dict]) -> None:
        folder = target / name
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        for i, e in enumerate(entries):
            np.save(folder / f"{i:02d}_{Path(e['file']).stem}.npy", e["_array"])

    manifest = run_workloads(names, work, real_models, input_kind, keep)
    (target / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def compare(target: Path, names, work: Path, real_models, input_kind: str, tolerance: float = 0.0,
            strict_order: bool = False, order_notes: list[str] | None = None) -> list[str]:
    """Run again and compare with the record. Returns the differences (empty: equivalent). The
    outputs are paired by file name; a different order of the same files is a note (``order_notes``)
    unless ``strict_order``."""
    old = json.loads((target / "manifest.json").read_text())
    problems: list[str] = []
    notes = order_notes if order_notes is not None else []

    def check(name: str, entries: list[dict]) -> None:
        before = old["workloads"].get(name)
        if before is None or "outputs" not in before:
            problems.append(f"{name}: not in the record")
            return
        was = before["outputs"]
        old_files, new_files = [e["file"] for e in was], [e["file"] for e in entries]
        if sorted(old_files) != sorted(new_files):
            problems.append(f"{name}: the files differ: {old_files} -> {new_files}")
        elif old_files != new_files:
            (problems if strict_order else notes).append(f"{name}: the same files in another order: {old_files} -> {new_files}")
        by_name = {e["file"]: e for e in entries}
        folder = target / name
        for i, a in enumerate(was):
            b = by_name.get(a["file"])
            if b is None:
                continue
            label = f"{name}/{b['file']}"
            if a["stem"] != b["stem"] or a.get("group") != b.get("group"):
                problems.append(f"{label}: the stem changed: {a['stem']} ({a.get('group')}) -> {b['stem']} ({b.get('group')})")
            if a["samplerate"] != b["samplerate"] or a["shape"] != b["shape"]:
                problems.append(f"{label}: {a['samplerate']} Hz {a['shape']} -> {b['samplerate']} Hz {b['shape']}")
                continue
            if a.get("tags") != b.get("tags"):
                problems.append(f"{label}: the tags differ: {a.get('tags')} -> {b.get('tags')}")
            if a["digest"] == b["digest"]:
                continue
            kept = folder / f"{i:02d}_{Path(a['file']).stem}.npy"
            if not kept.is_file():
                problems.append(f"{label}: the samples differ (hash) and the record holds no array to measure by")
                continue
            ref = np.load(kept)
            diff = np.abs(ref - b["_array"])
            worst = float(diff.max()) if diff.size else 0.0
            where = int(np.argmax(diff)) if diff.size else 0
            if worst > tolerance:
                problems.append(f"{label}: samples differ, max {worst:.3e} at frame {where // max(1, ref.shape[1])}, "
                                f"{int((diff > tolerance).sum())} of {diff.size} samples past {tolerance:g}")

    manifest = run_workloads(names, work, real_models, input_kind, check)
    for name, rec in manifest["workloads"].items():
        if "error" in rec:
            problems.append(f"{name}: {rec['error']}")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", type=Path, metavar="DIR")
    ap.add_argument("--compare", type=Path, metavar="DIR")
    ap.add_argument("--tree", type=Path, help="the UVR6 checkout to run (default: this one)")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--input", default="short")
    ap.add_argument("--work", type=Path, default=Path(os.environ.get("UVR_PERF_WORK", Path(tempfile.gettempdir()) / "uvr6-perf")))
    ap.add_argument("--real-models", type=Path)
    ap.add_argument("--tolerance", type=float, default=0.0)
    ap.add_argument("--strict-order", action="store_true", help="the same files in another order is a difference")
    args = ap.parse_args(argv)
    if args.tree:
        tree = str(args.tree.resolve())
        sys.path.insert(0, str(args.tree / "tests"))
        sys.path.insert(0, tree)
        for name in [m for m in sys.modules if m == "uvr6" or m.startswith("uvr6.") or m.startswith("tools.")]:
            del sys.modules[name]
    print("platform", platform_key())
    if args.record:
        record(args.record, args.only, args.work, args.real_models, args.input)
        print(f"recorded under {args.record}")
        return 0
    if args.compare:
        notes: list[str] = []
        problems = compare(args.compare, args.only, args.work, args.real_models, args.input, args.tolerance,
                           args.strict_order, notes)
        for note in notes:
            print("  note: " + note)
        if problems:
            print("\nDIFFERENCES")
            for p in problems:
                print("  " + p)
            return 1
        print("\nequivalent: every output is what the record holds")
        return 0
    ap.error("--record DIR or --compare DIR")
    return 2


if __name__ == "__main__":
    sys.exit(main())
