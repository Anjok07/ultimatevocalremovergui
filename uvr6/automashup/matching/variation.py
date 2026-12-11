"""Controlled variation for "Try Again / Generate Variation".

Every planner makes a sequence of "pick the best option" decisions.  A
``VariantPicker`` replaces the plain argmax: with ``variation == 0`` it is
exactly the argmax, and with
``variation >= 1`` it draws, deterministically, seeded by the variation
number, among the *near-best* options only:

    pool = options whose score is within ``tolerance`` of the best,
           capped at ``pool_size``

So every variation stays inside the same musical rules (nothing below the
quality gates ever enters the pool), yet different variation numbers explore
different strong candidates.  The same variation number always reproduces
the same plan for the same inputs.
"""
from __future__ import annotations

from typing import Callable, List, Sequence, TypeVar

import numpy as np

T = TypeVar("T")

_SEED_BASE = 0xA5EED


class VariantPicker:
    def __init__(self, variation: int = 0, tolerance: float = 0.10,
                 pool_size: int = 5) -> None:
        self.variation = max(0, int(variation))
        self.tolerance = tolerance
        self.pool_size = max(1, pool_size)
        self._rng = (np.random.default_rng(_SEED_BASE + self.variation)
                     if self.variation > 0 else None)

    def choose(self, options: Sequence[T],
               score_of: Callable[[T], float]) -> T:
        """Pick one option. variation==0 -> strict best (stable argmax)."""
        if not options:
            raise ValueError("VariantPicker.choose called with no options")
        ranked: List[T] = sorted(options, key=score_of, reverse=True)
        if self._rng is None or len(ranked) == 1:
            return ranked[0]
        best = score_of(ranked[0])
        pool = [o for o in ranked
                if score_of(o) >= best - self.tolerance][: self.pool_size]
        return pool[int(self._rng.integers(len(pool)))]
