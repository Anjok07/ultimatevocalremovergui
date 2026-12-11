"""Peak envelopes: a few thousand (min, max) pairs that stand for a whole track.

No Qt here. ``compute_peaks`` reads a file block by block through soundfile
(every format libsndfile knows: WAV, FLAC, OGG, AIFF, MP3) and folds the
blocks into ``BINS`` bins as it goes, so a long song costs one pass over
the samples and a few kilobytes of result. A format soundfile cannot
stream goes through ``load_audio`` (FFmpeg) once. Channels are averaged
into one envelope: the view is a picture of the track, not a meter.

The envelope is sampled at the bin centers in time, so a view maps a
pixel to a bin with one multiplication and a bin to seconds with one
division, whatever the length of the track.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import soundfile as sf

BINS = 3000              # bins per track: 0.1 s each on a five minute song, 1.2 s on an hour
BLOCK_FRAMES = 1 << 20   # frames read at a time while streaming (4 MB of stereo float32)


@dataclass(frozen=True)
class Peaks:
    mins: np.ndarray     # float32, one per bin, -1 .. 0
    maxs: np.ndarray     # float32, one per bin, 0 .. 1
    duration: float      # seconds
    samplerate: int
    frames: int

    @property
    def bins(self) -> int:
        return int(self.mins.shape[0])

    def bin_of(self, seconds: float) -> int:
        """The bin that holds ``seconds`` (clamped to the track)."""
        if self.duration <= 0 or self.bins == 0:
            return 0
        return int(min(max(seconds / self.duration, 0.0), 1.0) * (self.bins - 1) + 0.5)

    def seconds_of(self, index: int) -> float:
        """The time at the start of bin ``index``."""
        if self.bins == 0:
            return 0.0
        return self.duration * min(max(index, 0), self.bins) / self.bins

    def envelope(self, columns: int) -> tuple[np.ndarray, np.ndarray]:
        """The envelope folded to ``columns`` values: the min and the max over the bins each column covers."""
        columns = max(1, int(columns))
        if self.bins == 0:
            return np.zeros(columns, np.float32), np.zeros(columns, np.float32)
        if columns >= self.bins:
            idx = np.minimum((np.arange(columns) * self.bins) // columns, self.bins - 1)
            return self.mins[idx], self.maxs[idx]
        edges = (np.arange(columns + 1) * self.bins) // columns
        starts = edges[:-1]
        return np.minimum.reduceat(self.mins, starts), np.maximum.reduceat(self.maxs, starts)

    def peak(self) -> float:
        """The loudest excursion, for normalizing the picture of a quiet track."""
        if self.bins == 0:
            return 0.0
        return float(max(self.maxs.max(), -self.mins.min()))

    @classmethod
    def empty(cls) -> "Peaks":
        return cls(np.zeros(0, np.float32), np.zeros(0, np.float32), 0.0, 0, 0)


def file_signature(path: str | os.PathLike) -> tuple[str, int, int]:
    """What identifies a file's content for the cache: its path, size and modification time."""
    st = os.stat(path)
    return (str(path), int(st.st_size), int(st.st_mtime_ns))


def _fold(mins: np.ndarray, maxs: np.ndarray, block: np.ndarray, offset: int, frames: int, bins: int) -> None:
    """Fold ``block`` (mono, starting at frame ``offset`` of ``frames``) into the bins it covers."""
    n = block.shape[0]
    if n == 0:
        return
    first = (offset * bins) // frames
    last = ((offset + n - 1) * bins) // frames
    # the first frame of every bin from ``first`` to ``last``, relative to the block
    starts = np.ceil(np.arange(first, last + 1) * frames / bins).astype(np.int64) - offset
    starts = np.clip(starts, 0, n - 1)
    starts[0] = 0
    block_min = np.minimum.reduceat(block, starts)
    block_max = np.maximum.reduceat(block, starts)
    np.minimum(mins[first:last + 1], block_min, out=mins[first:last + 1])
    np.maximum(maxs[first:last + 1], block_max, out=maxs[first:last + 1])


def peaks_from_array(samples: np.ndarray, samplerate: int, bins: int = BINS) -> Peaks:
    """Peaks of an in memory signal, (frames,) or (frames, channels)."""
    data = np.asarray(samples, dtype=np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    frames = int(data.shape[0])
    bins = max(1, min(int(bins), frames)) if frames else 0
    if frames == 0:
        return Peaks.empty()
    mins = np.full(bins, np.inf, np.float32)
    maxs = np.full(bins, -np.inf, np.float32)
    _fold(mins, maxs, data, 0, frames, bins)
    return Peaks(np.minimum(mins, 0.0), np.maximum(maxs, 0.0), frames / float(samplerate), int(samplerate), frames)


class PeaksCancelled(Exception):
    """``compute_peaks`` was told to stop (the application is closing)."""


def compute_peaks(path: str | os.PathLike, bins: int = BINS, block_frames: int = BLOCK_FRAMES,
                  should_stop=None) -> Peaks:
    """The envelope of an audio file. Streams through soundfile, decodes once with FFmpeg otherwise.
    ``should_stop`` is asked between blocks: a True answer raises PeaksCancelled, so an hour long
    file never holds up the application's exit."""
    path = str(path)
    try:
        with sf.SoundFile(path) as handle:
            frames = int(handle.frames)
            rate = int(handle.samplerate)
            if frames <= 0:
                raise ValueError("unknown length")
            bins = max(1, min(int(bins), frames))
            mins = np.full(bins, np.inf, np.float32)
            maxs = np.full(bins, -np.inf, np.float32)
            offset = 0
            while offset < frames:
                if should_stop is not None and should_stop():
                    raise PeaksCancelled(path)
                block = handle.read(min(block_frames, frames - offset), dtype="float32", always_2d=True)
                if block.shape[0] == 0:
                    break
                mono = block.mean(axis=1) if block.shape[1] > 1 else block[:, 0]
                _fold(mins, maxs, mono, offset, frames, bins)
                offset += block.shape[0]
            if offset < frames:
                # the header promised more than the file holds: the rest is silence
                mins[np.isinf(mins)] = 0.0
                maxs[np.isinf(maxs)] = 0.0
            return Peaks(np.minimum(mins, 0.0), np.maximum(maxs, 0.0), frames / float(rate), rate, frames)
    except (sf.LibsndfileError, RuntimeError, ValueError, OSError):
        pass
    if should_stop is not None and should_stop():
        raise PeaksCancelled(path)
    from uvr6.audio.io import load_audio

    y, rate = load_audio(path, sr=None, mono=True)
    return peaks_from_array(np.asarray(y).reshape(-1), int(rate), bins)


__all__ = ["Peaks", "PeaksCancelled", "BINS", "compute_peaks", "peaks_from_array", "file_signature"]
