"""The run's clock counts processing only: the seconds a user takes to answer a pop-up are not part of the
time elapsed.

A question asked on behalf of a running job (a file that already exists, an out of memory fallback) notes how
long the worker waited for the answer, and Time Elapsed leaves that out. Plain module state: one job runs at a
time, and a wait counts for every clock started before it (a run inside a run included).
"""
from __future__ import annotations

import threading
import time

_lock = threading.Lock()
_waits: list[tuple[float, float]] = []     # (when the wait began, how long it lasted), on perf_counter


def start() -> float:
    """A run's start, on time.perf_counter()."""
    return time.perf_counter()


def note_wait(began: float, seconds: float) -> None:
    """The worker waited ``seconds`` for the user, from ``began`` (perf_counter)."""
    if seconds <= 0:
        return
    with _lock:
        if len(_waits) > 4096:
            del _waits[:2048]
        _waits.append((began, seconds))


def waited_since(started: float) -> float:
    with _lock:
        return sum(seconds for began, seconds in _waits if began >= started)


def elapsed(started: float) -> float:
    """The processing time since ``started``, without the time spent waiting on the user's answers."""
    return max(0.0, time.perf_counter() - started - waited_since(started))
