"""The output stage of the Finished Results player: what stands between the mix and the speaker.

No Qt here. The mixer hands over an unclipped floating point mix; the
stage measures its peak (so the player can show when the mix is too hot),
then either limits it with the same limiter UVR writes stems with, or,
with the limiter off, clamps it at full scale so nothing uncontrolled
reaches an integer device. The clamp is the user's choice to hear the
overs as overs; an export to a float WAV turns it off (``clamp=False``)
and keeps the overs, which that format can hold. The stage carries the limiter's state between blocks
and knows its latency, so the engine can keep the playhead aligned, and
``flush()`` hands out the last frames at the end of a track.

The same object renders an export: the Export Mix worker makes one of its
own, with the snapshot's settings, and runs the whole mix through it.
"""
from __future__ import annotations

import numpy as np

from uvr6.audio import levels as L


class OutputStage:
    """Limiter or clamp, with the peak of the mix before either."""

    def __init__(self, samplerate: int, channels: int = 2, limiter: bool = False, ceiling_db: float = 0.0,
                 true_peak: bool = False, clamp: bool = True):
        self.samplerate = int(max(1, samplerate))
        self.channels = int(max(1, channels))
        self._limiter: L.Limiter | None = None
        self.limiter_on = False
        self.ceiling_db = 0.0
        self.true_peak = False
        # with the limiter off: clamp at full scale (a device, an integer file), or pass the overs
        # through as they are (a float file that keeps the headroom, explicitly asked for)
        self.clamp = bool(clamp)
        self.peak = 0.0             # the loudest sample of the unlimited mix since the last reset
        self.configure(limiter, ceiling_db, true_peak)

    # ------------------------------------------------------------------ settings
    def configure(self, limiter: bool, ceiling_db: float, true_peak: bool = False) -> None:
        """Change what the stage does. A limiter that changes is made again (its delay line starts over)."""
        limiter, ceiling_db, true_peak = bool(limiter), float(ceiling_db), bool(true_peak)
        if (limiter, ceiling_db, true_peak) == (self.limiter_on, self.ceiling_db, self.true_peak) and (
                self._limiter is not None or not limiter):
            return
        self.limiter_on, self.ceiling_db, self.true_peak = limiter, ceiling_db, true_peak
        self._limiter = L.Limiter(self.samplerate, ceiling_db, true_peak=true_peak, channels=self.channels) if limiter else None

    @property
    def latency(self) -> int:
        """Frames the output lags the mix by (the limiter's look ahead, 0 without it)."""
        return self._limiter.latency if self._limiter is not None else 0

    @property
    def max_reduction_db(self) -> float:
        return self._limiter.max_reduction_db if self._limiter is not None else 0.0

    def reset(self) -> None:
        """Forget the past (a seek, a stop): the delay line empties, the peak starts over."""
        if self._limiter is not None:
            self._limiter.reset()
        self.peak = 0.0

    # ------------------------------------------------------------------ audio
    def process(self, block: np.ndarray) -> np.ndarray:
        """The block for the device: limited, or clamped. ``peak`` remembers the loudest sample seen."""
        if block.shape[0] == 0:
            return block
        peak = float(np.abs(block).max())
        if peak > self.peak:
            self.peak = peak
        if self._limiter is not None:
            return self._limiter.process(block)
        if peak > L.FULL_SCALE and self.clamp:
            return L.clamp(block)
        return block

    def flush(self) -> np.ndarray:
        """What the limiter still holds (nothing without one)."""
        if self._limiter is None:
            return np.zeros((0, self.channels), dtype=np.float32)
        return self._limiter.flush()

    def take_peak(self) -> float:
        """The peak since the last call, and start counting again."""
        peak, self.peak = self.peak, 0.0
        return peak


__all__ = ["OutputStage"]
