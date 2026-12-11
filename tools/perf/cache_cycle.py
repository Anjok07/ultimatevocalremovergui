"""The model cache as a complete cycle, in one process with one shared ModelCache, as the app runs.

    python -m tools.perf.cache_cycle                          # synthetic models, the CPU, one round
    python -m tools.perf.cache_cycle --repeat 3               # three rounds, medians
    python -m tools.perf.cache_cycle --input song             # on the generated three minute track
    python -m tools.perf.cache_cycle --real-models /path/to/models   # MDX Inst HQ 5 (ONNX Runtime) and VR DeNoise-Lite
    python -m tools.perf.cache_cycle --gpu                    # GPU Conversion on: CUDA, ROCm or MPS, whichever torch has
    python -m tools.perf.cache_cycle --arms purge keep        # only these job end behaviours
    python -m tools.perf.cache_cycle --pairs 12               # and the A/B: the same model again, after a purge against after a keep
    python -m tools.perf.cache_cycle --no-cycle --pairs 12    # the A/B alone
    python -m tools.perf.cache_cycle --out /where/to/write    # the table (.md) and the records (.json)

The cycle is what a user does in a session, seven jobs on one cache:

    1  first job         model A on file 1 (a cold load)
    2  same model        model A on file 2 (the load is skipped: a hit)
    3  switch            model B on file 1 (A leaves the device and is parked, B is built)
    4  switch back       model A on file 1 (B is parked, A comes back from the park: a revival)
    5  stopped           model A, the user stops it after the first chunk (a stop is not a failure)
    6  failed            a model that does not exist (the strong cleanup: everything released)
    7  pressure          model A with ``resources.under_pressure`` answering "host memory low"

run once per arm, where an arm is what happens at the end of a job that ended well:

    purge   a full cleanup: a garbage collection, ``empty_cache`` and ``malloc_trim``
            after every job, the networks kept (the policy's KEEP answer is turned into PURGE)
    keep    the current policy as it is: nothing at the end of a job that ended well, a
            purge under pressure, a release on a failure or on the Conservative Memory profile
    trim    the current policy, plus a timed ``trim_host_heap()`` after every job, to say
            what the trim alone costs (ms) and gains (resident memory given back)

Each job reports its wall time, the model load and cache clear stages (``uvr6.inference.timing``,
device synchronized at stage ends the way "Show processing timings" reports them), the time spent
in ``settle`` or ``release`` at its end, the cache's hits, misses, evictions and revivals, what
``last_settle`` said, the process resident memory before and after (RSS, and the anonymous part on
Linux), the minor page faults the job took, and on a device with an allocator (CUDA and ROCm:
``memory_allocated`` and ``memory_reserved``, MPS: ``current_allocated_memory`` and
``driver_allocated_memory``) the allocated and reserved bytes after the job. Everything about the
device is feature detected, so the same command runs on a Mac, a CUDA box and a CPU only box. With
``--repeat`` the whole cycle is run that many rounds per arm, arms interleaved, and the table shows
medians (and the min of the wall and CPU times). ``--pairs N`` adds the one question on its own:
the same model on another file right after a purge against right after a keep, the end of job
action alternating job by job on one cache, so the machine's own ups and downs fall out of the
comparison. The process freezes its startup objects (``gc.freeze``) after a warm up job per model,
as the app does after launch, so a collection costs what a job allocated and not the libraries.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import resource
import shutil
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

from tools.perf import workloads as W

DEFAULT_WORK = Path(os.environ.get("UVR_PERF_WORK", Path.home() / ".cache" / "uvr6-perf"))
ARMS = ("purge", "keep", "trim")
MB = 1024.0 ** 2


# ---------------------------------------------------------------------------- what the process holds
def rss_bytes() -> dict:
    """Resident memory now: ``rss`` everywhere psutil runs, ``anon`` (the anonymous part, what the
    heap and the tensors take) from /proc on Linux."""
    out = {}
    try:
        import psutil

        out["rss"] = int(psutil.Process().memory_info().rss)
    except Exception:
        out["rss"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1024 if sys.platform != "darwin" else 1))
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("RssAnon:"):
                    out["anon"] = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    return out


def minor_faults() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_minflt)


def cpu_seconds() -> float:
    """User plus system CPU time of the process: on a shared or busy machine the wall time says
    how long the user waited, this says how much work was done."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return float(usage.ru_utime + usage.ru_stime)


def device_bytes() -> dict:
    """What the device allocator holds now, when there is one: ``allocated`` (bytes in tensors)
    and ``reserved`` (what the driver gave the process, the cached blocks included). CUDA and
    ROCm through ``torch.cuda``, Apple Silicon through the ``torch.mps`` metrics that exist.
    Empty on the CPU or on a torch without the functions."""
    from uvr6.inference import resources

    torch = sys.modules.get("torch")
    if torch is None:
        return {}
    try:
        if torch.cuda.is_available():
            allocated = getattr(torch.cuda, "memory_allocated", None)
            reserved = getattr(torch.cuda, "memory_reserved", None)
            out = {}
            if callable(allocated):
                out["allocated"] = int(allocated())
            if callable(reserved):
                out["reserved"] = int(reserved())
            return out
    except Exception:
        pass
    metrics = resources.mps_memory()
    out = {}
    if "allocated" in metrics:
        out["allocated"] = metrics["allocated"]
    if "driver" in metrics:
        out["reserved"] = metrics["driver"]
    if "recommended_max" in metrics:
        out["recommended_max"] = metrics["recommended_max"]
    return out


def device_name(gpu: bool) -> str:
    from uvr6.inference import device as D

    if not gpu:
        return "cpu"
    try:
        choice = D.select_device(True)
        return str(choice.backend)
    except Exception:
        return "cpu"


# ---------------------------------------------------------------------------- the jobs of the cycle
def cycle_workloads(real: bool, input_kind: str, gpu: bool) -> dict:
    """The workloads of the seven jobs. Model A is the chunked one (MDX23C, or MDX Inst HQ 5
    through ONNX Runtime), model B the VR one (tiny_vr, or DeNoise-Lite)."""
    a = W.BY_NAME["real_mdx_ort" if real else "mdx23c"]
    b = W.BY_NAME["real_vr" if real else "vr"]
    missing = W.Workload("missing_model", "a model that does not exist", "separation", method=W.VR,
                         settings={"vr_model": "this_model_does_not_exist"})

    def prepared(w: W.Workload) -> W.Workload:
        settings = dict(w.settings)
        if gpu:
            settings["is_gpu_conversion"] = True
        return replace(w, settings=settings, inputs_kind=input_kind)

    return {"a": prepared(a), "b": prepared(b), "missing": prepared(missing)}


def stopping_reporter():
    """A reporter that stops the job at its second progress update (the first chunk is done), the
    way a user presses Stop early in a run."""
    from uvr6.inference.progress import RecordingReporter

    class Reporter(RecordingReporter):
        calls = 0

        def set_progress_bar(self, step, inference_iterations=0):
            self.calls += 1
            if self.calls >= 2:
                self.cancel_token.cancel()
            super().set_progress_bar(step, inference_iterations)

    return Reporter()


def run_job(name: str, w: W.Workload, env, work: Path, out_dir: Path, cache, input_index: int = 0, reporter=None,
            pressure: bool = False) -> dict:
    """One job of the cycle on the shared cache, its outputs deleted afterwards. Returns the record."""
    from uvr6.inference import resources
    from uvr6.inference.model_cache import ModelCache

    inputs = W.make_inputs(work, w.inputs_kind, 2)
    chosen = inputs[input_index]
    counters_before = (cache.hits, cache.misses, cache.evictions, cache.revivals)
    settle_seconds = {"value": 0.0, "depth": 0}
    original_settle, original_release = ModelCache.settle, ModelCache.release

    def timed(method):
        def call(self, *args, **kwargs):
            if settle_seconds["depth"]:
                return method(self, *args, **kwargs)
            settle_seconds["depth"] += 1
            start = time.perf_counter()
            try:
                return method(self, *args, **kwargs)
            finally:
                settle_seconds["value"] += time.perf_counter() - start
                settle_seconds["depth"] -= 1
        return call

    ModelCache.settle = timed(original_settle)
    ModelCache.release = timed(original_release)
    original_pressure = resources.under_pressure
    if pressure:
        resources.under_pressure = lambda policy=None: "host memory low (simulated by the benchmark)"
    before = rss_bytes()
    faults_before = minor_faults()
    device_before = device_bytes()
    cpu_before = cpu_seconds()
    start = time.perf_counter()
    try:
        result, rep = _run_on(w, chosen, env, work, out_dir, reporter, cache)
    finally:
        wall = time.perf_counter() - start
        cpu = cpu_seconds() - cpu_before
        ModelCache.settle, ModelCache.release = original_settle, original_release
        resources.under_pressure = original_pressure
    after = rss_bytes()
    faults_after = minor_faults()
    device_after = device_bytes()
    shutil.rmtree(out_dir, ignore_errors=True)
    timings = getattr(result, "timings", None)
    totals = timings.totals() if timings is not None else {}
    outcome = "ok" if getattr(result, "ok", False) else "stopped" if getattr(result, "cancelled", False) else "failed"
    error = repr(result.error)[:200] if getattr(result, "error", None) else ""
    hits, misses, evictions, revivals = (now - was for now, was in zip((cache.hits, cache.misses, cache.evictions, cache.revivals),
                                                                       counters_before))
    return {
        "job": name, "workload": w.name, "input": os.path.basename(str(chosen)), "outcome": outcome, "error": error,
        "wall": wall, "cpu": cpu, "model_load": totals.get("model load", 0.0), "cache_clear": totals.get("cache clear", 0.0),
        "inference": totals.get("inference", 0.0), "stages": totals, "settle_seconds": settle_seconds["value"],
        "hits": hits, "misses": misses, "evictions": evictions, "revivals": revivals,
        "held": len(cache), "parked": len(cache.parked()), "last_settle": cache.last_settle,
        "rss_before": before.get("rss", 0), "rss_after": after.get("rss", 0),
        "anon_before": before.get("anon"), "anon_after": after.get("anon"),
        "minor_faults": faults_after - faults_before,
        "device_before": device_before, "device_after": device_after,
    }


def _run_on(w: W.Workload, chosen: Path, env, work: Path, out_dir: Path, reporter, cache):
    """``W.run_workload`` on one chosen input file (the harness takes the first N of its inputs,
    this makes the chosen file the one)."""
    from uvr6.inference.context import EnsembleSelection
    from uvr6.inference.pipeline import SeparationJob, run_separation
    from uvr6.inference.progress import RecordingReporter
    from uvr6.settings import Settings

    paths, registry, metadata = env
    reporter = reporter or RecordingReporter()
    out_dir.mkdir(parents=True, exist_ok=True)
    W.seed_everything()
    base = {"is_gpu_conversion": False, "export_path": str(out_dir), "is_show_timings": True}
    settings = Settings({**base, **w.settings})
    job = SeparationJob(settings=settings, input_paths=[str(chosen)], process_method=w.method, ensemble=EnsembleSelection())
    result = run_separation(job, paths, registry, metadata, reporter, model_cache=cache)
    return result, reporter


def run_cycle(arm: str, loads: dict, env, work: Path, scratch: Path) -> list[dict]:
    """The seven jobs on a fresh cache, under the arm's job end behaviour."""
    from uvr6.inference import resources
    from uvr6.inference.model_cache import ModelCache

    original_decision = resources.ResourcePolicy.at_job_end
    if arm == "purge":
        def purge_instead_of_keep(self, state=resources.JobEnd.DONE, pressure=None):
            decision, reason = original_decision(self, state, pressure)
            if decision == resources.KEEP:
                return resources.PURGE, "the benchmark's purge arm (the Milestone 12 behaviour)"
            return decision, reason

        resources.ResourcePolicy.at_job_end = purge_instead_of_keep
    cache = ModelCache()
    records = []
    try:
        plan = [("1 first job", loads["a"], 0, None, False),
                ("2 same model", loads["a"], 1, None, False),
                ("3 switch", loads["b"], 0, None, False),
                ("4 switch back", loads["a"], 0, None, False),
                ("5 stopped", loads["a"], 0, "stop", False),
                ("6 failed", loads["missing"], 0, None, False),
                ("7 pressure", loads["a"], 0, None, True)]
        for name, w, index, how, pressure in plan:
            reporter = stopping_reporter() if how == "stop" else None
            record = run_job(name, w, env, work, scratch / "out", cache, index, reporter, pressure)
            if arm == "trim":
                before = rss_bytes()
                start = time.perf_counter()
                resources.trim_host_heap()
                record["trim_seconds"] = time.perf_counter() - start
                after = rss_bytes()
                record["trim_rss_before"] = before.get("rss", 0)
                record["trim_rss_after"] = after.get("rss", 0)
                record["trim_anon_before"] = before.get("anon")
                record["trim_anon_after"] = after.get("anon")
            records.append(record)
    finally:
        resources.ResourcePolicy.at_job_end = original_decision
        cache.release()
        resources.trim_host_heap()
    return records


def run_pairs(loads: dict, env, work: Path, scratch: Path, pairs: int) -> list[dict]:
    """The one question on its own: the same model on another file, right after a job that ended
    with a purge, against right after one that kept the allocator. One cache, one model, the
    end of job action alternating job by job (purge, keep, purge, keep ...), each job measured
    and attributed to the action that ended the job before it. Alternating per job keeps the
    machine's own ups and downs (other work, the load average) out of the comparison far better
    than two separate series would. Each record says what ended it (``ends_with``, whose cost is
    its ``settle_seconds``) and what ended the job before it (``after``)."""
    from uvr6.inference import resources
    from uvr6.inference.model_cache import ModelCache

    original_decision = resources.ResourcePolicy.at_job_end
    wanted = {"end": resources.KEEP}

    def as_wanted(self, state=resources.JobEnd.DONE, pressure=None):
        decision, reason = original_decision(self, state, pressure)
        if decision == resources.KEEP and wanted["end"] == resources.PURGE:
            return resources.PURGE, "the benchmark's purge (the Milestone 12 behaviour)"
        return decision, reason

    resources.ResourcePolicy.at_job_end = as_wanted
    cache = ModelCache()
    records = []
    try:
        run_job("lead in", loads["a"], env, work, scratch / "out", cache, 0)      # the load, ended with a keep
        previous = resources.KEEP
        for i in range(pairs * 2):
            wanted["end"] = resources.PURGE if i % 2 == 0 else resources.KEEP
            record = run_job(f"pair {i // 2 + 1}", loads["a"], env, work, scratch / "out", cache, 1)
            record["ends_with"] = wanted["end"]
            record["after"] = previous
            records.append(record)
            previous = wanted["end"]
    finally:
        resources.ResourcePolicy.at_job_end = original_decision
        cache.release()
        resources.trim_host_heap()
    return records


def pairs_table(records: list[dict]) -> str:
    from uvr6.inference import resources

    head = ["the job before ended with", "jobs", "wall s median", "wall s min", "cpu s median", "cpu s min", "minor faults median"]
    lines = ["### the same model on another file: the next job after a purge against after a keep (alternating job by job)", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for action in (resources.PURGE, resources.KEEP):
        rows = [r for r in records if r["after"] == action]
        if not rows:
            continue
        walls = [r["wall"] for r in rows]
        cpus = [r["cpu"] for r in rows]
        lines.append("| " + " | ".join([action, str(len(rows)), _s(statistics.median(walls)), _s(min(walls)),
                                        _s(statistics.median(cpus)), _s(min(cpus)),
                                        f"{statistics.median([r['minor_faults'] for r in rows]):.0f}"]) + " |")
    head = ["the job's own end", "jobs", "settle ms median", "settle ms max", "RSS after MB median", "anon after MB median"]
    lines += ["", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for action in (resources.PURGE, resources.KEEP):
        rows = [r for r in records if r["ends_with"] == action]
        if not rows:
            continue
        settles = [r["settle_seconds"] * 1000.0 for r in rows]
        lines.append("| " + " | ".join([action, str(len(rows)), _s(statistics.median(settles), 1), _s(max(settles), 1),
                                        _mb(statistics.median([r["rss_after"] for r in rows])),
                                        _mb(_median([r.get("anon_after") for r in rows]))]) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------- medians and tables
NUMERIC = ("wall", "cpu", "model_load", "cache_clear", "inference", "settle_seconds", "rss_before", "rss_after", "anon_before",
           "anon_after", "minor_faults", "trim_seconds", "trim_rss_before", "trim_rss_after", "trim_anon_before", "trim_anon_after")


def _median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def summarize(rounds: list[list[dict]]) -> list[dict]:
    """Per job, the medians of the numeric fields over the rounds, the rest from the last round."""
    out = []
    for i, last in enumerate(rounds[-1]):
        row = dict(last)
        for key in NUMERIC:
            if key in last:
                row[key] = _median([r[i].get(key) for r in rounds])
        for key in ("wall", "cpu"):
            row[key + "_min"] = min(r[i][key] for r in rounds)
        row["stages"] = {stage: _median([r[i].get("stages", {}).get(stage) for r in rounds]) for stage in last.get("stages", {})}
        for side in ("device_before", "device_after"):
            merged = {}
            for key in last.get(side, {}):
                merged[key] = _median([r[i].get(side, {}).get(key) for r in rounds])
            row[side] = merged
        row["rounds"] = len(rounds)
        out.append(row)
    return out


def _s(v, digits=3) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


def _mb(v) -> str:
    return "-" if v is None else f"{v / MB:.0f}"


def arm_table(arm: str, rows: list[dict]) -> str:
    has_device = any(r.get("device_after") for r in rows)
    head = ["job", "outcome", "wall s", "cpu s", "model load s", "cache clear s", "settle ms", "hit/miss/evict/revive", "held+parked",
            "last_settle", "RSS before MB", "RSS after MB", "anon after MB", "minor faults"]
    if has_device:
        head += ["dev alloc MB", "dev reserved MB"]
    if arm == "trim":
        head += ["trim ms", "RSS after trim MB", "trim gain MB"]
    lines = [f"### arm: {arm}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [r["job"], r["outcome"], _s(r["wall"]), _s(r["cpu"]), _s(r["model_load"]), _s(r["cache_clear"]),
                 _s(r["settle_seconds"] * 1000.0, 1), f"{r['hits']}/{r['misses']}/{r['evictions']}/{r['revivals']}",
                 f"{r['held']}+{r['parked']}", r["last_settle"], _mb(r["rss_before"]), _mb(r["rss_after"]), _mb(r.get("anon_after")),
                 f"{r['minor_faults']:.0f}"]
        if has_device:
            dev = r.get("device_after", {})
            cells += [_mb(dev.get("allocated")), _mb(dev.get("reserved"))]
        if arm == "trim":
            gain = (r.get("trim_rss_before") or 0) - (r.get("trim_rss_after") or 0)
            cells += [_s((r.get("trim_seconds") or 0.0) * 1000.0, 1), _mb(r.get("trim_rss_after")), _mb(gain)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def compare_table(results: dict) -> str:
    """keep against purge, job by job: the wall time and the model load, and the job end cost."""
    if "purge" not in results or "keep" not in results:
        return ""
    head = ["job", "purge wall s", "keep wall s", "change", "purge wall min", "keep wall min", "purge cpu s", "keep cpu s",
            "cpu change", "purge model load s", "keep model load s", "purge settle ms", "keep settle ms", "purge faults",
            "keep faults", "purge RSS after MB", "keep RSS after MB"]
    lines = ["### keep against purge (medians)", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for p, k in zip(results["purge"], results["keep"]):
        change = (k["wall"] - p["wall"]) / p["wall"] * 100.0 if p["wall"] else 0.0
        cpu_change = (k["cpu"] - p["cpu"]) / p["cpu"] * 100.0 if p["cpu"] else 0.0
        lines.append("| " + " | ".join([p["job"], _s(p["wall"]), _s(k["wall"]), f"{change:+.1f}%", _s(p["wall_min"]), _s(k["wall_min"]),
                                        _s(p["cpu"]), _s(k["cpu"]), f"{cpu_change:+.1f}%", _s(p["model_load"]), _s(k["model_load"]),
                                        _s(p["settle_seconds"] * 1000.0, 1), _s(k["settle_seconds"] * 1000.0, 1),
                                        f"{p['minor_faults']:.0f}", f"{k['minor_faults']:.0f}",
                                        _mb(p["rss_after"]), _mb(k["rss_after"])]) + " |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=W.SHORT, help="short, song, or a path to an audio file")
    ap.add_argument("--work", type=Path, default=DEFAULT_WORK, help="models and inputs live here (UVR_PERF_WORK)")
    ap.add_argument("--out", type=Path, help="where the table and the records go (default <work>/results/cache_cycle)")
    ap.add_argument("--real-models", type=Path, help="a UVR5 models folder with UVR-MDX-NET-Inst_HQ_5 and UVR-DeNoise-Lite")
    ap.add_argument("--gpu", action="store_true", help="GPU Conversion on (the device torch finds: CUDA, ROCm, MPS)")
    ap.add_argument("--repeat", type=int, default=1, help="rounds per arm, arms interleaved (medians are reported)")
    ap.add_argument("--arms", nargs="*", default=list(ARMS), choices=ARMS, help="which job end behaviours to run")
    ap.add_argument("--pairs", type=int, default=0, help="also run this many purge/keep pairs on the same model (the A/B of "
                                                        "the next job after a purge against after a keep)")
    ap.add_argument("--no-cycle", action="store_true", help="skip the cycle (with --pairs: the pairs alone)")
    ap.add_argument("--label", default="", help="a word for the file names")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    import logging

    import torch

    from uvr6.inference import pipeline  # noqa: F401
    import_seconds = time.perf_counter() - t0
    logging.getLogger("uvr6.inference.pipeline").setLevel(logging.CRITICAL)   # job 6 fails on purpose: no traceback on the console
    real = args.real_models is not None
    if real and not args.real_models.is_dir():
        print(f"no models folder at {args.real_models}", file=sys.stderr)
        return 2
    models_dir = args.real_models if real else W.make_synthetic_models(args.work)
    env = W.build_env(models_dir, args.work / "user")
    loads = cycle_workloads(real, args.input, args.gpu)
    scratch = args.work / "cache_cycle_scratch"
    device = device_name(args.gpu)
    out_dir = args.out or (args.work / "results" / "cache_cycle")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "_".join(p for p in ("cache_cycle", args.label, "real" if real else "synthetic",
                                args.input if args.input in W.INPUT_KINDS else Path(args.input).stem, device) if p)

    # a warm up job per model: the first run of each family in a process pays the imports, numba's
    # compiled kernels and the first use of the torch operators, which is not the cache's doing
    from uvr6.inference.model_cache import ModelCache

    t1 = time.perf_counter()
    warm = ModelCache()
    run_job("warm up A", loads["a"], env, args.work, scratch / "out", warm)
    if not args.no_cycle:
        run_job("warm up B", loads["b"], env, args.work, scratch / "out", warm)    # the pairs alone never touch B
    warm.release()
    warm_seconds = time.perf_counter() - t1
    gc.collect()
    gc.freeze()

    rounds: dict[str, list[list[dict]]] = {arm: [] for arm in args.arms}
    if not args.no_cycle:
        for round_number in range(max(1, args.repeat)):
            for arm in args.arms:
                print(f"round {round_number + 1}/{args.repeat}, arm {arm} ...", end="", flush=True)
                start = time.perf_counter()
                rounds[arm].append(run_cycle(arm, loads, env, args.work, scratch))
                print(f" {time.perf_counter() - start:.1f} s")
    pairs: list[dict] = []
    if args.pairs > 0:
        print(f"{args.pairs} purge/keep pairs on {loads['a'].name} ...", end="", flush=True)
        start = time.perf_counter()
        pairs = run_pairs(loads, env, args.work, scratch, args.pairs)
        print(f" {time.perf_counter() - start:.1f} s")
    shutil.rmtree(scratch, ignore_errors=True)
    results = {arm: summarize(r) for arm, r in rounds.items() if r}

    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else None
    info = {"platform": {"python": platform.python_version(), "torch": torch.__version__, "machine": platform.machine(),
                         "system": platform.system(), "cpus": os.cpu_count(), "torch_threads": torch.get_num_threads(),
                         "load_average": load},
            "device": device, "models": "real" if real else "synthetic", "input": args.input, "repeat": args.repeat,
            "model_a": loads["a"].name, "model_b": loads["b"].name, "import_seconds": import_seconds,
            "warm_up_seconds": warm_seconds, "device_memory_now": device_bytes()}
    text = [f"# cache cycle: {info['models']} models, input {args.input}, device {device}, {args.repeat} round(s), "
            f"medians (torch {torch.__version__}, {platform.system()} {platform.machine()}, {os.cpu_count()} CPUs, "
            f"{torch.get_num_threads()} torch threads, load average at the end {load if load is None else round(load, 1)})", "",
            f"model A: {loads['a'].name}, model B: {loads['b'].name}, import {import_seconds:.1f} s, "
            f"warm up jobs {warm_seconds:.1f} s", ""]
    for arm in results:
        text += [arm_table(arm, results[arm]), ""]
    comparison = compare_table(results)
    if comparison:
        text += [comparison, ""]
    if pairs:
        text += [pairs_table(pairs), ""]
    table = "\n".join(text)
    (out_dir / f"{stem}.md").write_text(table)
    (out_dir / f"{stem}.json").write_text(json.dumps({"info": info, "results": results, "rounds": rounds, "pairs": pairs}, indent=1))
    print(table)
    print(f"written: {out_dir / (stem + '.md')} and .json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
