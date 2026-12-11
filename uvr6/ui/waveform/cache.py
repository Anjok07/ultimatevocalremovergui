"""WaveformCache: peak envelopes and durations, computed off the GUI thread and kept.

One cache serves every window that shows waveforms (the Input Manager, the
Finished Results player). A request for a file either returns its peaks at
once (already known, and the file has not changed since) or schedules the
analysis on the cache's worker thread and answers ``ready(path)`` later.
Requests carry a priority: the track on screen comes first, the durations
of the rows of a long batch trickle in behind it, nothing decodes a file
the user has not looked at unless there is time for it.

Entries are keyed by the file's path, size and modification time. A file
that was replaced since it was analyzed is analyzed again; a request for
a file that disappeared fails with a message. The cache keeps the last
``capacity`` envelopes (a few kilobytes each) and drops the oldest.
"""
from __future__ import annotations

import atexit
import heapq
import logging
import threading
import time
from collections import OrderedDict

import shiboken6
from PySide6.QtCore import QCoreApplication, QObject, QThread, Signal

from uvr6.ui.waveform.peaks import Peaks, compute_peaks, file_signature

log = logging.getLogger(__name__)

PRIORITY_NOW = 0       # the track on screen
PRIORITY_SOON = 1      # rows the user can see
PRIORITY_LATER = 2     # the rest of a batch

KIND_PEAKS = "peaks"
KIND_DURATION = "duration"

STOP_WAIT_MS = 1000     # how long a stop waits for the analysis in flight before letting it go
EXIT_WAIT_MS = 60000    # how long the interpreter's exit waits for an analysis that was let go

_released: list = []    # workers stopped while an analysis ran on: they finish on their own


def _let_go(worker: "_Worker") -> None:
    """Take a worker whose analysis still runs out of its cache: nothing is delivered any more,
    it has no parent, it deletes itself when it ends, and the exit waits for it. A running QThread
    that is destroyed (with its cache, or when Python tears the modules down) ends the process."""
    try:
        worker.done.disconnect()
    except (RuntimeError, TypeError):
        pass
    worker.setParent(None)
    worker.finished.connect(worker.deleteLater)
    _released[:] = [w for w in _released if shiboken6.isValid(w)]      # the ones that ended are gone
    _released.append(worker)
    atexit.unregister(_wait_released)       # registered once, however many were let go
    atexit.register(_wait_released)


def _wait_released() -> None:
    """At the interpreter's exit, before the modules go: the analyses that were let go finish."""
    end = time.monotonic() + EXIT_WAIT_MS / 1000.0
    for worker in list(_released):
        if shiboken6.isValid(worker) and worker.isRunning():
            worker.wait(max(0, int((end - time.monotonic()) * 1000)))


class _Worker(QThread):
    """Takes (priority, kind, path) requests off a heap and answers them one at a time."""

    done = Signal(str, str, object, str)   # kind, path, result (Peaks | float | None), error text

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._heap: list[tuple[int, int, str, str]] = []
        self._queued: dict[tuple[str, str], int] = {}   # (kind, path) -> the serial that counts
        self._serial = 0
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._quit = False
        self._generation = 0

    def submit(self, priority: int, kind: str, path: str) -> None:
        """Queue a request. A request for the same file and kind supersedes an earlier queued one
        (so moving a file to the front never analyzes it twice)."""
        with self._wake:
            self._serial += 1
            self._queued[(kind, path)] = self._serial
            heapq.heappush(self._heap, (int(priority), self._serial, kind, path))
            self._wake.notify()

    def forget_all(self) -> None:
        """Drop every pending request (the list was cleared); the one in flight is let go when it lands."""
        with self._wake:
            self._heap.clear()
            self._queued.clear()
            self._generation += 1

    def generation(self) -> int:
        with self._lock:
            return self._generation

    def pending(self) -> int:
        with self._lock:
            return len(self._heap)

    def stop(self) -> bool:
        """Stop after the analysis in flight, which stops at its next block. False when it still
        runs after ``STOP_WAIT_MS`` (a file FFmpeg decodes in one go): the caller lets it go."""
        with self._wake:
            self._quit = True
            self._heap.clear()
            self._queued.clear()
            self._generation += 1       # whatever is in flight is not delivered
            self._wake.notify_all()
        return self.wait(STOP_WAIT_MS)

    def _stopping(self) -> bool:
        return self._quit

    def restart(self) -> None:
        """Start the thread (again, after a stop: a results window closed and opened once more)."""
        if self.isRunning():
            return
        with self._wake:
            self._quit = False
        self.start()

    def run(self) -> None:
        while True:
            with self._wake:
                while not self._heap and not self._quit:
                    self._wake.wait()
                if self._quit:
                    return
                _priority, serial, kind, path = heapq.heappop(self._heap)
                if self._queued.get((kind, path)) != serial:
                    continue    # superseded by a later request for the same file
                del self._queued[(kind, path)]
                generation = self._generation
            result, error = None, ""
            try:
                if kind == KIND_PEAKS:
                    result = compute_peaks(path, should_stop=self._stopping)
                else:
                    from uvr6.audio.io import get_duration

                    result = float(get_duration(path))
            except Exception as e:   # the file may be gone, locked or not audio: the cache reports it
                error = str(e) or type(e).__name__
                log.debug("waveform analysis failed for %s: %s", path, error)
            with self._lock:
                stale = generation != self._generation
            if not stale:
                self.done.emit(kind, path, result, error)


class WaveformCache(QObject):
    """Peaks and durations by file, analyzed in the background and kept while the file is unchanged."""

    ready = Signal(str)                 # the peaks of this path are available
    duration_ready = Signal(str, float)  # the duration of this path is known
    failed = Signal(str, str)           # path, why

    def __init__(self, parent: QObject | None = None, capacity: int = 64):
        super().__init__(parent)
        self.capacity = max(4, int(capacity))
        self._peaks: OrderedDict[str, tuple[tuple, Peaks]] = OrderedDict()
        self._durations: dict[str, tuple[tuple, float]] = {}
        self._errors: dict[str, str] = {}
        self._pending: dict[tuple[str, str], int] = {}    # (kind, path) -> priority requested
        self._worker = _Worker(self)
        self._worker.done.connect(self._on_done)
        self.hits = 0
        self.misses = 0
        app = QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.stop)   # a bound method: the connection goes with the cache

    # ------------------------------------------------------------------ lookups
    @staticmethod
    def _signature(path: str) -> tuple | None:
        try:
            return file_signature(path)
        except OSError:
            return None

    def peaks(self, path: str) -> Peaks | None:
        """The envelope if it is known and the file has not changed, else None (nothing is scheduled)."""
        entry = self._peaks.get(path)
        if entry is None:
            return None
        signature, peaks = entry
        if signature != self._signature(path):
            self._peaks.pop(path, None)
            return None
        self._peaks.move_to_end(path)
        return peaks

    def duration(self, path: str) -> float | None:
        entry = self._durations.get(path)
        if entry is None:
            known = self._peaks.get(path)
            return known[1].duration if known is not None and known[0] == self._signature(path) else None
        signature, seconds = entry
        if signature != self._signature(path):
            self._durations.pop(path, None)
            return None
        return seconds

    def error(self, path: str) -> str:
        return self._errors.get(path, "")

    def is_pending(self, path: str, kind: str = KIND_PEAKS) -> bool:
        return (kind, path) in self._pending

    def pending_count(self) -> int:
        return len(self._pending)

    # ------------------------------------------------------------------ requests
    def request(self, path: str, priority: int = PRIORITY_SOON) -> Peaks | None:
        """The peaks now if the cache has them, else None with the analysis scheduled."""
        path = str(path)
        known = self.peaks(path)
        if known is not None:
            self.hits += 1
            return known
        self.misses += 1
        self._schedule(KIND_PEAKS, path, priority)
        return None

    def request_duration(self, path: str, priority: int = PRIORITY_LATER) -> float | None:
        path = str(path)
        known = self.duration(path)
        if known is not None:
            return known
        if (KIND_PEAKS, path) in self._pending:
            return None    # the peaks on their way carry the duration
        self._schedule(KIND_DURATION, path, priority)
        return None

    def prioritize(self, path: str) -> None:
        """Move a scheduled analysis of ``path`` to the front (the user selected that track)."""
        path = str(path)
        if (KIND_PEAKS, path) in self._pending and self._pending[(KIND_PEAKS, path)] > PRIORITY_NOW:
            self._pending[(KIND_PEAKS, path)] = PRIORITY_NOW
            self._worker.submit(PRIORITY_NOW, KIND_PEAKS, path)

    def _schedule(self, kind: str, path: str, priority: int) -> None:
        key = (kind, path)
        if key in self._pending:
            if priority < self._pending[key]:
                self._pending[key] = priority
                self._worker.submit(priority, kind, path)
            return
        self._pending[key] = priority
        self._errors.pop(path, None)
        self._worker.restart()
        self._worker.submit(priority, kind, path)

    def invalidate(self, path: str) -> None:
        path = str(path)
        self._peaks.pop(path, None)
        self._durations.pop(path, None)
        self._errors.pop(path, None)

    def clear(self) -> None:
        """Forget everything and drop the pending requests."""
        self._peaks.clear()
        self._durations.clear()
        self._errors.clear()
        self._pending.clear()
        self._worker.forget_all()

    def stop(self) -> None:
        """Stop the worker (the application is closing). The cache can still answer what it knows."""
        self._pending.clear()
        if self._worker.isRunning() and not self._worker.stop():
            # an analysis that cannot be interrupted (FFmpeg decoding a long file) still runs: it
            # finishes on its own, out of the cache, so the cache can go without taking a running
            # thread with it (Qt ends the process then). A new worker serves later requests.
            _let_go(self._worker)
            self._worker = _Worker(self)
            self._worker.done.connect(self._on_done)

    # ------------------------------------------------------------------ results
    def _on_done(self, kind: str, path: str, result, error: str) -> None:
        if self._pending.pop((kind, path), None) is None:
            return    # cleared meanwhile, or answered twice (a request moved to the front): the first answer counts
        signature = self._signature(path)
        if error or result is None or signature is None:
            self._errors[path] = error or "file not found"
            self.failed.emit(path, self._errors[path])
            return
        if kind == KIND_PEAKS:
            self._peaks[path] = (signature, result)
            self._peaks.move_to_end(path)
            while len(self._peaks) > self.capacity:
                self._peaks.popitem(last=False)
            self._durations.pop(path, None)
            self.duration_ready.emit(path, float(result.duration))
            self.ready.emit(path)
        else:
            self._durations[path] = (signature, float(result))
            self.duration_ready.emit(path, float(result))


__all__ = ["WaveformCache", "PRIORITY_NOW", "PRIORITY_SOON", "PRIORITY_LATER", "KIND_PEAKS", "KIND_DURATION"]
