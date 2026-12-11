"""Loggers and a timing helper (AutoMashup, ported to UVR6: UVR's own logging setup is used, nothing
is written to a log file of its own)."""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Iterator

def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


@contextmanager
def timed(logger: logging.Logger, label: str, level: int = logging.INFO) -> Iterator[None]:
    """Log how long a block took: ``with timed(log, "beat tracking"): ...``"""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        logger.log(level, "%s took %.2fs", label, time.perf_counter() - t0)
