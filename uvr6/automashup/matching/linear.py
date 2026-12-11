"""Linear Vocal Mode helpers.

A vocal in Linear Vocal Mode is a **continuous topline**: its phrases stay
in their natural order.  The contract is deliberately simple: 

* placements only ever move **forward** through the take (never backward,
  never wrapped, never scattered);
* each step chooses among just the next few forward windows (a small
  lookahead so a terrible join can be avoided), not anywhere in the take;
* when the take is exhausted, it simply stops, no reconstruction;
* intentional hook repeats (e.g. Song Builder cloning a chorus) are an
  arrangement decision and happen outside this module.

Shared by Mashup, Song Builder, and Remix planning.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from ..models.core import STEM_VOCALS, Track
from .mashup import _Window

_LOOKAHEAD = 6      # windows of forward choice; keeps phrasing, kills chop


def is_linear_vocal(track: Track) -> bool:
    return (track.stem_type == STEM_VOCALS
            and bool(getattr(track, "linear_vocal", False)))


def linear_candidate_windows(track: Track, wins: List[_Window],
                             slot_label: Optional[str],
                             cursor: int) -> List[_Window]:
    """The next few forward windows of a linear vocal, in take order.

    ``slot_label`` is accepted for API stability but intentionally unused:
    Linear Vocal Mode means *keep the vocals in order*, so the selection is
    pure chronology, no structural leapfrogging.  Returns [] when the take
    is exhausted (the caller leaves the slot without this vocal).
    """
    forward = sorted((w for w in wins if w.beat_i0 >= cursor),
                     key=lambda w: w.beat_i0)
    return forward[:_LOOKAHEAD]


def continuation_bonus(w: _Window, cursor: int) -> float:
    """Extra score when a window continues exactly from the cursor."""
    return 0.15 if cursor > 0 and w.beat_i0 == cursor else 0.0


class LinearCursors:
    """Per-track chronological progression state."""

    def __init__(self) -> None:
        self._pos: Dict[str, int] = {}

    def get(self, path: str) -> int:
        return self._pos.get(path, 0)

    def advance(self, path: str, beat_i1: int) -> None:
        self._pos[path] = max(self._pos.get(path, 0), int(beat_i1))
