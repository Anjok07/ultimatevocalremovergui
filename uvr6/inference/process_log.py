"""The Process Log: what every recent run did, for diagnostics.

The main console is for the user: the file, the model, loading, processing,
the warnings that matter, done, the time it took. Everything a developer or
a bug report wants (the backend and its capabilities, the performance
profile and the batch sizes it chose, the ensemble schedule, the stage
timings, the fallbacks taken, what happened to the cache) goes here instead,
one block per run, newest last:

    ----------------------------------------
    2026-10-21 14:03:11
    Separation - MDX-Net
    ----------------------------------------
    input: song.wav (1 file)
    model: UVR-MDX-NET-Inst_HQ_5 (MDX-Net)
    backend: mps (Apple Silicon)
    ...
    finished in 41.2 s

The log lives in memory for the process, bounded to about a megabyte and a
half: when a new run would pass the bound, the oldest complete runs go
first, and the run being written is never cut in the middle. It is cleared
when the application closes (nothing is written to disk unless the user
asks with Save Log on its page). Writing a line is a lock, a list append
and an integer add, so the pipeline can log freely, and the page reads the
text when it is shown or when a run ends, never per line.

The pipeline and the tools call ``begin_run``, ``line`` and ``end_run`` on
the process wide ``LOG``. Anything else that knows something worth keeping
(a fallback, an out of memory retry, a cache decision) calls ``line``.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable

SEPARATOR = "-" * 40
LIMIT_BYTES = 1536 * 1024       # about 1.5 MB of text, the oldest runs go first
MAX_RUNS = 200                  # and never more runs than this, whatever their size


class ProcessLog:
    def __init__(self, limit_bytes: int = LIMIT_BYTES, max_runs: int = MAX_RUNS):
        self.limit_bytes = int(limit_bytes)
        self.max_runs = int(max_runs)
        self._runs: deque[str] = deque()      # complete runs, oldest first
        self._bytes = 0                       # the bytes of the complete runs
        self._current: list[str] = []         # the run being written
        self._current_bytes = 0
        self._lock = threading.Lock()
        self._listeners: list[Callable[[], None]] = []
        self.dropped = 0                      # complete runs dropped for the bound (for the tests)

    # ------------------------------------------------------------------ writing
    def begin_run(self, workflow: str, label: str) -> None:
        """Open a run block: the separator, the time, "<workflow> - <label>", the separator. A run
        left open by a crash is closed first, so blocks never nest."""
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            if self._current:
                self._close_locked("(run left open)")
            self._current = [SEPARATOR, stamp, f"{workflow} - {label}" if label else workflow, SEPARATOR]
            self._current_bytes = sum(len(s) + 1 for s in self._current)
        self._notify()

    def line(self, text: str) -> None:
        """One line of the current run (a line outside any run opens an untitled one)."""
        text = str(text).rstrip("\n")
        with self._lock:
            if not self._current:
                self._current = [SEPARATOR, time.strftime("%Y-%m-%d %H:%M:%S"), SEPARATOR]
                self._current_bytes = sum(len(s) + 1 for s in self._current)
            self._current.append(text)
            self._current_bytes += len(text) + 1

    def lines(self, texts) -> None:
        for text in texts:
            self.line(text)

    def end_run(self, state: str) -> None:
        """Close the run with its final state ("completed in 41.2 s", "stopped", "failed: ...")."""
        with self._lock:
            if not self._current:
                return
            self._close_locked(state)
        self._notify()

    def _close_locked(self, state: str) -> None:
        self._current.append(str(state).rstrip("\n"))
        self._current.append("")
        block = "\n".join(self._current)
        self._current = []
        self._current_bytes = 0
        self._runs.append(block)
        self._bytes += len(block) + 1
        # the oldest complete runs go first, and the newest run always stays, whatever its size
        while len(self._runs) > 1 and (self._bytes > self.limit_bytes or len(self._runs) > self.max_runs):
            old = self._runs.popleft()
            self._bytes -= len(old) + 1
            self.dropped += 1

    # ------------------------------------------------------------------ reading
    def text(self) -> str:
        """Every complete run and the run in progress, oldest first."""
        with self._lock:
            parts = list(self._runs)
            if self._current:
                parts.append("\n".join(self._current))
            return "\n".join(parts)

    def run_count(self) -> int:
        with self._lock:
            return len(self._runs) + (1 if self._current else 0)

    def size(self) -> int:
        with self._lock:
            return self._bytes + self._current_bytes

    def in_run(self) -> bool:
        with self._lock:
            return bool(self._current)

    def clear(self) -> None:
        with self._lock:
            self._runs.clear()
            self._bytes = 0
            self._current = []
            self._current_bytes = 0
        self._notify()

    # ------------------------------------------------------------------ the page
    def add_listener(self, callback: Callable[[], None]) -> None:
        """Called (on the writing thread) when a run begins, ends or the log is cleared, never per
        line: the page refreshes its text then, through a queued signal of its own."""
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def remove_listener(self, callback: Callable[[], None]) -> None:
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def _notify(self) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for callback in listeners:
            try:
                callback()
            except Exception:
                pass


LOG = ProcessLog()


def seconds(value: float) -> str:
    """A duration for the log: 0.42 s, 12.3 s, 2 min 05 s."""
    value = float(value)
    if value < 10:
        return f"{value:.2f} s"
    if value < 100:
        return f"{value:.1f} s"
    minutes, rest = divmod(int(round(value)), 60)
    return f"{minutes} min {rest:02d} s"
