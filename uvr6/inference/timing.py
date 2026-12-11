"""Stage timing for the processing pipeline.

Every run collects how long each stage of each file took: decoding the
input, loading a model, preparing the mix, the spectral transforms, the
network itself, the post processing, writing the stems, merging an
ensemble and clearing the device cache. The numbers go to the log at
DEBUG level after every file and again as a job summary, and to the
console when the "Show processing timings" setting is on. Normal users
see the usual messages and nothing else.

The timer in use is thread local: the pipeline activates one on the
worker thread and the backends (which only know their Separator) record
stages through ``stage("inference")`` without any plumbing. With no
active timer the context manager costs a dictionary lookup and nothing
more.

GPU work is asynchronous, so a stage that ends with a kernel in flight
would be charged to whatever stage next waits for the result. When the
timings are shown, each stage end synchronizes the device (a cheap call
when the stream is idle, and a diagnostic mode anyway). When they are
not shown, the backends still copy every chunk back to the CPU, which
keeps the per file totals right, only the split between inference and
spectral may lean toward the stage that does the copy.
"""
from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

log = logging.getLogger("uvr6.timing")

DECODE = "decode"
MODEL_LOAD = "model load"
PREPROCESS = "preprocess"
SPECTRAL = "spectral"
INFERENCE = "inference"
POSTPROCESS = "postprocess"
LEVELS = "levels"
ENCODE = "encode"
ENSEMBLE_MERGE = "ensemble merge"
CACHE_CLEAR = "cache clear"
TRANSFER_IN = "to device"      # host to device copies of the mixture and its chunks
TRANSFER_OUT = "to host"       # device to host copies of the stems
METADATA = "metadata"          # reading the source's tags and writing them into the outputs
PROCESS = "process"            # an audio tool's own engine: the alignment, the analysis, the render, the merge

STAGES = (DECODE, MODEL_LOAD, PREPROCESS, TRANSFER_IN, SPECTRAL, INFERENCE, TRANSFER_OUT, POSTPROCESS, LEVELS, ENCODE,
          METADATA, ENSEMBLE_MERGE, PROCESS, CACHE_CLEAR)
JOB_ROW = "(job)"     # stages outside any file: a model loaded before the first file, the purge at the end

_local = threading.local()


@dataclass
class FileTiming:
    """The stages of one file and the time it was being worked on.

    A file is "active" from begin to end, or in pieces when a batch runs model by
    model (the file is resumed for each model and for its merge): ``total`` is the
    active time either way, so a file's share of the job reads the same whichever
    order the job ran in."""
    name: str
    stages: dict[str, float] = field(default_factory=dict)
    calls: dict[str, int] = field(default_factory=dict)
    active: float = 0.0
    resumed: float | None = field(default_factory=time.perf_counter)

    def pause(self) -> None:
        if self.resumed is not None:
            self.active += time.perf_counter() - self.resumed
            self.resumed = None

    def resume(self) -> None:
        if self.resumed is None:
            self.resumed = time.perf_counter()

    @property
    def total(self) -> float:
        """Time spent on the file. The job row (stages outside any file) is the sum of its stages."""
        if self.name == JOB_ROW:
            return sum(self.stages.values())
        running = time.perf_counter() - self.resumed if self.resumed is not None else 0.0
        return self.active + running

    @property
    def other(self) -> float:
        """Time the stages do not account for (Python glue, file system, console)."""
        return max(0.0, self.total - sum(self.stages.values()))

    def line(self) -> str:
        total = self.total
        parts = [f"{self.name}: {total:.2f} s"]
        for stage in STAGES:
            seconds = self.stages.get(stage, 0.0)
            if seconds > 0:
                share = 100.0 * seconds / total if total > 0 else 0.0
                count = self.calls.get(stage, 0)
                calls = f" x{count}" if count > 1 else ""
                parts.append(f"{stage} {seconds:.2f} s ({share:.0f}%{calls})")
        other = self.other
        if other > 0.005 and total > 0:
            parts.append(f"other {other:.2f} s ({100.0 * other / total:.0f}%)")
        return ", ".join(parts)


@dataclass
class JobTiming:
    files: list[FileTiming] = field(default_factory=list)
    started: float = field(default_factory=time.perf_counter)
    finished: float | None = None
    sync: bool = False       # synchronize the device at stage ends (exact GPU numbers)
    note: str = ""           # one line about the run (the ensemble order and why), shown with the summary
    first_inference: float | None = None   # seconds from the start to the end of the first network call
    _current: FileTiming | None = field(default=None, repr=False)

    # --- recording ------------------------------------------------------------------
    def begin_file(self, name: str) -> FileTiming:
        self.end_file()
        self._current = FileTiming(name=name)
        self.files.append(self._current)
        return self._current

    def end_file(self) -> None:
        """The current file is done (its clock stops)."""
        self.pause_file()

    def pause_file(self) -> None:
        """Stop the current file's clock without finishing it (another file's turn)."""
        if self._current is not None:
            self._current.pause()
        self._current = None

    def resume_file(self, item: FileTiming) -> None:
        """Make ``item`` the current file again and restart its clock."""
        self.pause_file()
        item.resume()
        self._current = item

    def end_job(self) -> None:
        self.end_file()
        if self.finished is None:
            self.finished = time.perf_counter()

    def add(self, stage: str, seconds: float, call: bool = True) -> None:
        target = self._current
        if target is None:
            # a stage outside any file (a model loaded before the first file): keep it on a job row
            target = self._orphan()
        target.stages[stage] = target.stages.get(stage, 0.0) + seconds
        if call:
            target.calls[stage] = target.calls.get(stage, 0) + 1
        if stage == INFERENCE and self.first_inference is None:
            self.first_inference = time.perf_counter() - self.started

    def _orphan(self) -> FileTiming:
        for item in self.files:
            if item.name == JOB_ROW:
                return item
        item = FileTiming(name=JOB_ROW, resumed=None)
        self.files.append(item)
        return item

    # --- reading --------------------------------------------------------------------
    @property
    def total(self) -> float:
        end = self.finished if self.finished is not None else time.perf_counter()
        return end - self.started

    def totals(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for item in self.files:
            for stage, seconds in item.stages.items():
                out[stage] = out.get(stage, 0.0) + seconds
        return out

    def summary(self) -> str:
        totals = self.totals()
        total = self.total
        parts = []
        for stage in STAGES:
            seconds = totals.get(stage, 0.0)
            if seconds > 0:
                parts.append(f"{stage} {seconds:.2f} s ({100.0 * seconds / total:.0f}%)" if total > 0 else f"{stage} {seconds:.2f} s")
        other = max(0.0, total - sum(totals.values()))
        if other > 0.005 and total > 0:
            parts.append(f"other {other:.2f} s ({100.0 * other / total:.0f}%)")
        files = [f for f in self.files if f.name != JOB_ROW]
        head = f"{len(files)} file{'s' if len(files) != 1 else ''} in {total:.2f} s"
        return head + (": " + ", ".join(parts) if parts else "")

    def console_lines(self, small: float = 2.0) -> list[str]:
        """The timings for the main console in Verbose Mode: a heading with
        the files and the time, one line of the stages that mattered (largest first, the ones under
        ``small`` percent folded into "other"), the files one by one when there are a few, and the
        schedule. The full per stage lines stay in the Process Log (``lines``)."""
        files = [f for f in self.files if f.name != JOB_ROW]
        total = self.total
        out = [f"Timings: {len(files)} file{'s' if len(files) != 1 else ''} in {clock(total)}"]
        totals = self.totals()
        rest = max(0.0, total - sum(totals.values()))
        shown = []
        for stage, seconds in sorted(totals.items(), key=lambda item: -item[1]):
            share = 100.0 * seconds / total if total > 0 else 0.0
            if share >= small:
                shown.append(f"{stage} {seconds:.1f} s ({share:.0f}%)")
            else:
                rest += seconds
        if rest >= 0.05 and total > 0:
            shown.append(f"other {rest:.1f} s ({100.0 * rest / total:.0f}%)")
        if shown:
            text = ", ".join(shown)
            out.append(text[:1].upper() + text[1:])
        if 1 < len(files) <= 8:
            out.extend(f"{f.name}: {clock(f.total)}" for f in files)
        if self.note and not self.note.endswith(("one model", "one input")):     # the order matters only when it was a choice
            out.append(f"Schedule: {self.note}")
        return out

    def lines(self) -> list[str]:
        """One line per file, the summary and the note, for the console or the log."""
        out = [f.line() for f in self.files] + [self.summary()]
        if self.note:
            out.append(f"schedule {self.note}")
        return out


def clock(seconds: float) -> str:
    """A duration a person reads at a glance: "8.7 s" under a minute, "1:58.6" above."""
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes)}:{rest:04.1f}"


# --- the active timer -----------------------------------------------------------------------
def activate(timer: JobTiming | None) -> None:
    """Make ``timer`` the one this thread records into (None turns recording off)."""
    _local.timer = timer


def active() -> JobTiming | None:
    return getattr(_local, "timer", None)


def _synchronize() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            torch.mps.synchronize()
    except Exception:
        pass


@contextmanager
def stage(name: str, call: bool = True):
    """Time a block as ``name`` on the active timer (a no-op without one). ``call=False`` adds the
    time without counting a call: a file written in many blocks is one encode, not many."""
    timer = getattr(_local, "timer", None)
    if timer is None:
        yield
        return
    if timer.sync:
        _synchronize()
    start = time.perf_counter()
    try:
        yield
    finally:
        if timer.sync:
            _synchronize()
        timer.add(name, time.perf_counter() - start, call)


def begin_file(name: str) -> None:
    timer = getattr(_local, "timer", None)
    if timer is not None:
        timer.begin_file(name)


def end_file() -> None:
    timer = getattr(_local, "timer", None)
    if timer is not None:
        timer.end_file()


__all__ = ["JobTiming", "FileTiming", "STAGES", "activate", "active", "stage", "begin_file", "end_file",
           "DECODE", "MODEL_LOAD", "PREPROCESS", "SPECTRAL", "INFERENCE", "POSTPROCESS", "ENCODE", "ENSEMBLE_MERGE",
           "CACHE_CLEAR", "TRANSFER_IN", "TRANSFER_OUT", "METADATA", "LEVELS"]
