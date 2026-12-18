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

A zoomed waveform needs more than the track's bins for the part on
screen: ``compute_window_peaks`` reads only that part (soundfile seeks
to it) and folds it into as many bins as the view has columns, and
``Peaks.window_envelope`` folds any part of an envelope to a view's
columns.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
import soundfile as sf

BINS = 3000              # bins per track: 0.1 s each on a five minute song, 1.2 s on an hour
BLOCK_FRAMES = 1 << 20   # frames read at a time while streaming (4 MB of stereo float32)
WINDOW_BLOCK_FRAMES = 1 << 18   # frames read at a time for a zoomed part (6 s at 44.1 kHz), so a stop is quick
WINDOW_FFMPEG_MOST = 600.0      # seconds: a format soundfile cannot seek is decoded for a zoomed part this long at most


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

    def window_envelope(self, start: float, end: float, columns: int) -> tuple[np.ndarray, np.ndarray]:
        """The envelope of the part from ``start`` to ``end`` seconds folded to ``columns`` values (a zoomed
        view): the min and the max over the bins each column covers, and the bin under it when a column is
        narrower than a bin."""
        columns = max(1, int(columns))
        bins = self.bins
        if bins == 0 or self.duration <= 0 or end <= start:
            return np.zeros(columns, np.float32), np.zeros(columns, np.float32)
        scale = bins / float(self.duration)
        edges = np.linspace(float(start) * scale, float(end) * scale, columns + 1)
        # the first bin of every column, never going back: a column narrower than a bin repeats the bin,
        # which reduceat answers with that bin alone
        starts = np.clip(np.floor(edges[:-1]).astype(np.int64), 0, bins - 1)
        first = int(starts[0])
        stop = int(min(bins, max(int(starts[-1]) + 1, math.ceil(float(edges[-1])))))
        local = starts - first
        return (np.minimum.reduceat(self.mins[first:stop], local),
                np.maximum.reduceat(self.maxs[first:stop], local))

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


@dataclass(frozen=True)
class WindowPeaks:
    """Finer peaks of one part of a track, for a zoomed view: ``peaks`` covers ``start`` to ``end``
    seconds of the track (its own times start at 0)."""
    start: float
    end: float
    peaks: Peaks

    def bin_seconds(self) -> float:
        """How much of the track one bin stands for."""
        return (self.end - self.start) / float(max(1, self.peaks.bins))

    def covers(self, start: float, end: float) -> bool:
        return self.start <= start + 1e-6 and end <= self.end + 1e-6


def compute_window_peaks(path: str | os.PathLike, start: float, end: float, bins: int,
                         should_stop=None, block_frames: int = WINDOW_BLOCK_FRAMES) -> WindowPeaks:
    """The envelope of the part of a file from ``start`` to ``end`` seconds in ``bins`` bins, the channels
    averaged as ``compute_peaks`` does. Soundfile seeks to the part and reads only it, a block at a time
    (``should_stop`` is asked between blocks). A format it cannot seek goes through FFmpeg for a part of
    WINDOW_FFMPEG_MOST seconds at most."""
    path = str(path)
    start = max(0.0, float(start))
    end = max(start, float(end))
    try:
        with sf.SoundFile(path) as handle:
            total = int(handle.frames)
            rate = int(handle.samplerate)
            if total <= 0 or rate <= 0 or not handle.seekable():
                raise ValueError("not seekable")
            first = min(total - 1, int(start * rate))
            last = min(total, max(first + 1, int(math.ceil(end * rate))))
            frames = last - first
            count = max(1, min(int(bins), frames))
            mins = np.full(count, np.inf, np.float32)
            maxs = np.full(count, -np.inf, np.float32)
            handle.seek(first)
            offset = 0
            while offset < frames:
                if should_stop is not None and should_stop():
                    raise PeaksCancelled(path)
                block = handle.read(min(block_frames, frames - offset), dtype="float32", always_2d=True)
                if block.shape[0] == 0:
                    break
                mono = block.mean(axis=1) if block.shape[1] > 1 else block[:, 0]
                _fold(mins, maxs, mono, offset, frames, count)
                offset += block.shape[0]
            mins[np.isinf(mins)] = 0.0       # the header promised more than the file holds: silence
            maxs[np.isinf(maxs)] = 0.0
            peaks = Peaks(np.minimum(mins, 0.0), np.maximum(maxs, 0.0), frames / float(rate), rate, frames)
            return WindowPeaks(first / float(rate), last / float(rate), peaks)
    except (sf.LibsndfileError, RuntimeError, ValueError, OSError):
        pass
    if end - start > WINDOW_FFMPEG_MOST:
        raise ValueError("this part is too long to decode for a zoomed view")
    if should_stop is not None and should_stop():
        raise PeaksCancelled(path)
    from uvr6.audio.io import load_audio

    y, rate = load_audio(path, sr=None, mono=True, offset=start, duration=end - start)
    peaks = peaks_from_array(np.asarray(y).reshape(-1), int(rate), bins)
    return WindowPeaks(start, start + peaks.duration, peaks)


__all__ = ["Peaks", "PeaksCancelled", "BINS", "compute_peaks", "peaks_from_array", "file_signature", "WindowPeaks",
           "compute_window_peaks"]
