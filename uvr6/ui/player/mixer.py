"""Stem mixing for the Finished Results player.

Pure Python, numpy and soundfile: no Qt here, so the mixing rules can be
tested without a display or a sound device. One StemMixer owns a set of
StemTracks and produces a single interleaved stereo stream. Gains, pans,
mute and solo are applied inside that mix, so the stems can never drift
apart. The mix is floating point and is never clipped here: it may pass
full scale, and the output stage (the limiter, or the clamp at the
device) is where that is dealt with, so no headroom is thrown away
before the limiter sees it. Nothing here writes to disk.

Pan: a stem's ``pan`` runs from -1.0 (left) through 0.0 (center) to 1.0
(right). A mono stem (one channel in its file) is placed in the stereo
field with a constant power law scaled so that the center is unity gain
on both channels: center plays the stem exactly as it is in its
file, and the far sides are 3 dB louder in one ear than the center
is in each. A stereo stem keeps its own image and gets a balance: the
channel the pan moves away from is turned down (by the cosine of the
pan, 3 dB at half way, silent at the side) and the other is left alone,
so center is unity gain on both channels and the mix is unchanged until
the pan moves. Nothing is ever inverted.

The De-mudder amount: a stem the De-mudder made can carry the version the
run kept from before the De-mudder as its ``partner``. Its ``amount`` (0.0 to 1.0) blends the two
sample by sample, ``amount * stem + (1 - amount) * partner``. At 1.0 the stem's own samples are
read and nothing else (the saved file, exactly), at 0.0 the partner's (the kept file, exactly).
Both files went through the same gain, limiter and format, so the blend of the two never goes
past the louder of them.

Practice mode (GitHub issue 2445, ``practice.py``): a track can carry the same
stem in another key as its ``practice_source`` (rendered by Rubber Band, exactly as long). The mix
then reads that file instead, with the track's own gain, pan, mute, solo and De-mudder amount.
``set_alternates`` switches every track at once, between two blocks, with a crossfade of
``XFADE_FRAMES``, so a song never plays in two keys. ``set_loop`` makes ``read`` repeat A to B: the
wrap happens here, on the audio thread, sample exact, the frames after B fading into the frames
after A. Both are off by default, and with both off ``read`` gives exactly the plain mix.
``render`` (Export Mix's measure, the waveforms) never loops and never fades.
"""
from __future__ import annotations

import logging
import math
import os
import threading
from collections import Counter

import numpy as np
import soundfile as sf

from uvr6.audio.io import load_audio
from uvr6.inference.outputs import StemOutput, stem_from_filename
from uvr6.translate import tr     # Qt free (this module has no Qt): English without an application

log = logging.getLogger(__name__)

MIN_GAIN = 0.0
MAX_GAIN = 2.0
MIN_PAN = -1.0
MAX_PAN = 1.0
MIN_AMOUNT = 0.0
MAX_AMOUNT = 1.0
DEFAULT_RATE = 44100
CHANNELS = 2
XFADE_FRAMES = 256          # Practice: a key switch and a loop wrap fade over this many frames (about 6 ms)
_SQRT2 = math.sqrt(2.0)


def pan_gains(pan: float, mono: bool) -> tuple[float, float]:
    """The (left, right) gains of a stem panned to ``pan`` (-1 left, 0 center, 1 right).

    Mono: constant power, scaled so the center is (1.0, 1.0). Stereo: a balance, the far channel
    turned down by the cosine of the pan, the near channel left at 1.0. Center is (1.0, 1.0) either way."""
    pan = float(min(max(pan, MIN_PAN), MAX_PAN))
    if pan == 0.0:
        return 1.0, 1.0
    if mono:
        angle = (pan + 1.0) * math.pi / 4.0
        return _SQRT2 * math.cos(angle), _SQRT2 * math.sin(angle)
    fade = math.cos(abs(pan) * math.pi / 2.0)
    return (fade, 1.0) if pan > 0.0 else (1.0, fade)


def _frames_stereo(y: np.ndarray) -> np.ndarray:
    """load_audio output, (channels, n) or (n,), as a C contiguous (n, 2) float32 array."""
    if y.ndim == 1:
        y = np.stack([y, y])
    elif y.shape[0] == 1:
        y = np.repeat(y, 2, axis=0)
    elif y.shape[0] > 2:
        y = y[:2]
    return np.ascontiguousarray(y.T, dtype=np.float32)


def shared_file(path: str):
    """Windows: ``path`` opened for reading so that it can still be renamed, moved or deleted while it is open
    (the C library's own open forbids that). None anywhere else and when it cannot be done."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        import msvcrt
        from ctypes import wintypes

        create = ctypes.windll.kernel32.CreateFileW
        create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                           wintypes.DWORD, wintypes.HANDLE]
        create.restype = wintypes.HANDLE
        handle = create(str(path), 0x80000000, 0x1 | 0x2 | 0x4, None, 3, 0x80, None)    # read, share all, existing
        if handle is None or handle == wintypes.HANDLE(-1).value:
            return None
        return os.fdopen(msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY), "rb")
    except Exception:  # noqa: BLE001
        return None


class StemTrack:
    """One stem file as the mixer sees it: stereo float32 blocks at the mixer rate.

    The file is opened with soundfile and read block by block while playing.
    Mono files are expanded to stereo, extra channels are dropped. A stem
    whose rate differs from the mixer rate, or that soundfile cannot stream,
    is loaded once into memory through load_audio and served from there.
    """

    # Practice: the same stem in another key (None: the stem itself). A class default, not set in
    # __init__: AutoMashup's MemoryTrack sets its attributes by hand and never runs __init__.
    practice_source: "StemTrack | None" = None

    reference = False           # an input to compare with (uvr6/tools/references.py), not a result
    _lazy = False               # an input's file is opened when it is first heard, not while it rests muted
    _raw = None                 # the Windows handle under an input's file (see shared_file)
    _pending_window = False     # a part of a file not read yet: read once, at the mixer's rate (conform)
    window: tuple | None = None # (start, end) seconds of the file this track plays (None: all of it)

    def __init__(self, path: str, name: str = "", group: str = "", detail: str = "",
                 window: tuple | None = None, reference: bool = False):
        self.path = str(path)
        self.reference = bool(reference)
        self.window = window if window and window[0] is not None and window[1] is not None else None
        self.name = name or stem_from_filename(self.path) or os.path.splitext(os.path.basename(self.path))[0]
        self.group = group
        self.detail = detail
        self.gain = 1.0
        self.pan = 0.0
        self.muted = False
        self.solo = False
        self.channels = CHANNELS
        self.partner: StemTrack | None = None   # the version from before the De-mudder (None: there is none)
        self.amount = MAX_AMOUNT                 # how much of this stem against the partner (1.0: this stem only)
        self.mono = False           # one channel in the file: panned by placement, not by balance
        self.samplerate = DEFAULT_RATE
        self.frames = 0
        self._file: sf.SoundFile | None = None
        self._data: np.ndarray | None = None
        self._pos = 0
        if self.window is not None:
            # a part of the file (a processing range, Sample Mode): read once into memory, it is short. Read
            # when the mixer says its rate (conform), so a file of another rate is not decoded twice
            start, end = float(self.window[0]), float(self.window[1])
            try:
                info = sf.info(self.path)
                self.samplerate = int(info.samplerate)
                self.mono = int(info.channels) == 1
                self.frames = max(0, min(int(info.frames) - int(start * info.samplerate),
                                         int(round((end - start) * info.samplerate))))
                self._pending_window = True
                return
            except Exception:  # noqa: BLE001 (a format soundfile cannot read: decoded now, as before)
                pass
            y, rate = load_audio(self.path, sr=None, mono=False, offset=start, duration=max(0.0, end - start))
            self.mono = y.ndim == 1 or y.shape[0] == 1
            self._data = _frames_stereo(y)
            self.samplerate = int(rate)
            self.frames = self._data.shape[0]
            return
        try:
            handle = sf.SoundFile(self.path)
        except (sf.LibsndfileError, RuntimeError, ValueError, OSError) as e:
            log.debug("soundfile cannot stream %s (%s), decoding it into memory", self.path, e)
            handle = None
        if handle is not None and handle.frames >= 0:
            self._file = handle
            self.samplerate = int(handle.samplerate)
            self.frames = int(handle.frames)
            self.mono = int(handle.channels) == 1
            if self.reference:
                # the user's own file: not held while its row rests muted, and opened in a way that lets it
                # be renamed, moved or deleted meanwhile
                self._close_file()
                self._lazy = True
        else:
            if handle is not None:
                handle.close()
            y, rate = load_audio(self.path, sr=None, mono=False)
            self.mono = y.ndim == 1 or y.shape[0] == 1
            self._data = _frames_stereo(y)
            self.samplerate = int(rate)
            self.frames = self._data.shape[0]

    @property
    def in_memory(self) -> bool:
        return self._data is not None

    @property
    def duration_seconds(self) -> float:
        return self.frames / float(self.samplerate) if self.samplerate else 0.0

    def conform(self, samplerate: int) -> None:
        """Serve this stem at the mixer rate. Resamples into memory when the file's rate differs."""
        if self._pending_window:
            self._pending_window = False
            start, end = float(self.window[0]), float(self.window[1])
            y, rate = load_audio(self.path, sr=None if self.samplerate == samplerate else samplerate, mono=False,
                                 offset=start, duration=max(0.0, end - start))
            self.mono = y.ndim == 1 or y.shape[0] == 1
            self._data = _frames_stereo(y)
            self.samplerate = int(rate)
            self.frames = self._data.shape[0]
            return
        if self.samplerate == samplerate:
            return
        if self.window is not None:
            start, end = float(self.window[0]), float(self.window[1])
            y, _ = load_audio(self.path, sr=samplerate, mono=False, offset=start, duration=max(0.0, end - start))
        else:
            y, _ = load_audio(self.path, sr=samplerate, mono=False)
        self._data = _frames_stereo(y)
        self.samplerate = int(samplerate)
        self.frames = self._data.shape[0]
        self._close_file()

    def read_at(self, start: int, frames: int) -> np.ndarray:
        """(frames, 2) float32 starting at ``start``, zero padded past the end of this stem."""
        out = np.zeros((max(frames, 0), CHANNELS), dtype=np.float32)
        if frames <= 0 or start < 0 or start >= self.frames:
            return out
        n = min(frames, self.frames - start)
        if self._data is not None:
            out[:n] = self._data[start:start + n]
            return out
        if self._file is None and self._lazy:
            self._open_lazy()
        if self._file is None:
            return out
        try:
            if self._pos != start:
                self._pos = int(self._file.seek(start))
            data = self._file.read(n, dtype="float32", always_2d=True)
        except Exception as e:  # noqa: BLE001
            # this runs on the audio thread, where an error is raised again at every block: a file that will
            # not be read any more (cut short, taken away mid play) is silence from here on
            log.warning("results player cannot read %s any more: %s", self.path, e)
            self._close_file()
            self._lazy = False
            return out
        got = data.shape[0]
        self._pos += got
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        elif data.shape[1] > 2:
            data = data[:, :2]
        out[:got] = data
        return out

    def read_blended(self, start: int, frames: int) -> np.ndarray:
        """``read_at`` with the De-mudder amount applied: this stem alone at 1.0, the partner alone
        at 0.0 (each read as it is, not multiplied), and the straight blend of the two between."""
        partner, amount = self.partner, self.amount
        if partner is None or amount >= MAX_AMOUNT:
            return self.read_at(start, frames)
        other = partner.read_at(start, frames)
        if amount <= MIN_AMOUNT:
            return other
        block = self.read_at(start, frames)
        block *= np.float32(amount)
        other *= np.float32(1.0 - amount)
        block += other
        return block

    def read_source(self, start: int, frames: int, source: "StemTrack | None" = None) -> np.ndarray:
        """What the mix reads for this track: ``read_blended``, or in Practice mode the same from the
        stem in another key (``source``, else ``practice_source``), at this track's De-mudder amount."""
        source = source if source is not None else self.practice_source
        if source is None or source is self:
            return self.read_blended(start, frames)
        source.amount = self.amount
        return source.read_blended(start, frames)

    def _open_lazy(self) -> None:
        """An input's file, opened at its first read. Gone or unreadable by now: silence, and not asked again."""
        raw = shared_file(self.path)
        if raw is not None:
            try:
                self._file = sf.SoundFile(raw)
                self._raw = raw
                self._pos = 0
                self._same_file_or_silence()
                return
            except Exception:  # noqa: BLE001 (a format that wants the file's name: opened the plain way below)
                try:
                    raw.close()
                except Exception:  # noqa: BLE001
                    pass
        try:
            self._file = sf.SoundFile(self.path)
            self._pos = 0
        except Exception as e:  # noqa: BLE001
            log.warning("results player cannot open the input %s: %s", self.path, e)
            self._lazy = False
            self._file = None
            return
        self._same_file_or_silence()

    def _same_file_or_silence(self) -> None:
        """The file was let go since it was measured, so it may be another by now (the song bounced again under
        the same name): at another rate it would play at the wrong speed against the stems, and a shorter one
        cannot be read where the row says. Then it is silence, and not asked again."""
        f = self._file
        try:
            same = (f is not None and int(f.samplerate) == int(self.samplerate) and int(f.frames) >= int(self.frames)
                    and (int(f.channels) == 1) == bool(self.mono))
        except Exception:  # noqa: BLE001
            same = False
        if not same:
            log.warning("results player: the input %s changed since it was listed, it is left silent", self.path)
            self._close_file()
            self._lazy = False

    def _close_file(self) -> None:
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass
            self._file = None
        if self._raw is not None:
            try:
                self._raw.close()
            except Exception:
                pass
            self._raw = None

    def close(self) -> None:
        self._close_file()
        self._data = None
        if self.partner is not None:
            self.partner.close()
        source = self.practice_source
        if source is not None and source is not self:
            source.close()
        self.practice_source = None


class StemMixer:
    """Mixes StemTracks into one stereo float32 stream.

    read() is meant for the audio thread, the setters for the GUI thread.
    Gains are plain floats read once per block. seek() and read() share a
    lock so a seek from the UI never corrupts the file positions.
    """

    # Practice (class defaults, so a mixer made any way has them): the loop in frames, how many times
    # it wrapped (the engine's position floor follows it), the fade in progress
    # ([sources or None, frame offset, frames left, frames in all]) and the key versions waiting to
    # be closed
    _loop: tuple[int, int] | None = None
    wraps = 0
    _fade: list | None = None
    _retired: list | None = None

    def __init__(self, tracks: list[StemTrack]):
        self.tracks = list(tracks)
        self.master_gain = 1.0
        self.errors: list[str] = []
        self._lock = threading.Lock()
        self._position = 0
        # the results set the rate: an input to compare with is fitted to them (an upscaler's 48 kHz result
        # stays as it is beside a 44.1 kHz original)
        rates = [t.samplerate for t in self.tracks if not getattr(t, "reference", False)] or \
            [t.samplerate for t in self.tracks]
        self._samplerate = Counter(rates).most_common(1)[0][0] if rates else DEFAULT_RATE
        for track in list(self.tracks):
            try:
                track.conform(self._samplerate)
            except Exception as e:  # noqa: BLE001
                if not getattr(track, "reference", False):
                    raise
                # an input that cannot be fitted to the results (gone since it was opened, too long to
                # resample in memory) is left out: the results still play
                log.warning("results player leaves the input %s out: %s", track.path, e)
                self.tracks.remove(track)
                try:
                    track.close()
                except Exception:  # noqa: BLE001
                    pass
                continue
            if track.partner is not None:
                track.partner.conform(self._samplerate)
        # the results' length (a partner is fitted to it). An input to compare with never makes the timeline,
        # an exported mix or a Practice render longer than the results: what it has past
        # their end is not played
        lengths = [t.frames for t in self.tracks if not getattr(t, "reference", False)] or \
            [t.frames for t in self.tracks]
        self._frames = max(lengths, default=0)

    # ------------------------------------------------------------------ shape
    @property
    def samplerate(self) -> int:
        return self._samplerate

    @property
    def channels(self) -> int:
        return CHANNELS

    @property
    def frames(self) -> int:
        return self._frames

    @property
    def position(self) -> int:
        return self._position

    @property
    def duration_seconds(self) -> float:
        return self._frames / float(self._samplerate) if self._samplerate else 0.0

    @property
    def at_end(self) -> bool:
        return self._position >= self._frames

    def __len__(self) -> int:
        return len(self.tracks)

    # ------------------------------------------------------------------ per track state
    def set_gain(self, index: int, gain: float) -> None:
        self.tracks[index].gain = float(min(max(gain, MIN_GAIN), MAX_GAIN))

    def set_pan(self, index: int, pan: float) -> None:
        self.tracks[index].pan = float(min(max(pan, MIN_PAN), MAX_PAN))

    def set_amount(self, index: int, amount: float) -> None:
        """The De-mudder amount of a track with a partner (1.0: the stem as saved, 0.0: the partner)."""
        self.tracks[index].amount = float(min(max(amount, MIN_AMOUNT), MAX_AMOUNT))

    def set_muted(self, index: int, muted: bool) -> None:
        self.tracks[index].muted = bool(muted)

    def set_solo(self, index: int, solo: bool) -> None:
        self.tracks[index].solo = bool(solo)

    def any_solo(self) -> bool:
        return any(t.solo for t in self.tracks)

    def effective_gain(self, index: int) -> float:
        """What the track contributes right now: 0 when muted or when another track is soloed."""
        return self._gain_for(self.tracks[index], self.any_solo())

    @staticmethod
    def _gain_for(track: StemTrack, any_solo: bool) -> float:
        if track.muted:
            return 0.0
        if any_solo and not track.solo:
            return 0.0
        return track.gain

    # ------------------------------------------------------------------ Practice
    def set_alternates(self, sources: dict) -> None:
        """Practice: play each track ``index`` from ``sources[index]`` (the same stem in another key,
        or None for the stem itself). Every listed track switches at the same frame, between two
        blocks, the old key fading out over ``XFADE_FRAMES``. Tracks not listed keep what they play.
        The versions replaced are closed by ``release_retired`` once the fade is over."""
        with self._lock:
            before = [t.practice_source for t in self.tracks]
            changed = False
            for index, source in sources.items():
                if 0 <= index < len(self.tracks) and self.tracks[index].practice_source is not source:
                    self.tracks[index].practice_source = source
                    changed = True
            if not changed:
                return
            retired = list(self._retired or [])
            retired += [old for old, track in zip(before, self.tracks)
                        if old is not None and old is not track.practice_source and old not in retired]
            self._retired = retired
            self._fade = [before, 0, XFADE_FRAMES, XFADE_FRAMES]

    def practice_sources(self) -> list:
        return [t.practice_source for t in self.tracks]

    def release_retired(self) -> int:
        """Close the key versions no track plays any more, once no fade reads them. How many."""
        with self._lock:
            if self._fade is not None and self._fade[0] is not None:
                return 0
            retired, self._retired = list(self._retired or []), None
        playing = {id(t.practice_source) for t in self.tracks}
        closed = 0
        for track in retired:
            if id(track) not in playing:
                track.close()
                closed += 1
        return closed

    def set_loop(self, start: int | None, end: int | None = None) -> None:
        """Practice: ``read`` repeats ``start`` to ``end`` (frames) once it is inside; None turns it off."""
        with self._lock:
            if start is None or end is None:
                self._loop = None
                return
            a, b = sorted((self._clamp(start), self._clamp(end)))
            self._loop = (a, b) if b > a else None

    @property
    def loop(self) -> tuple[int, int] | None:
        return self._loop

    # ------------------------------------------------------------------ timeline
    def seek(self, frame: int) -> None:
        with self._lock:
            self._position = self._clamp(frame)
            if self._fade is not None and self._fade[0] is None:
                self._fade = None       # a loop's fade belongs to the spot it wrapped from

    def channel_gains(self, index: int) -> tuple[float, float]:
        """What each channel of a track is multiplied by right now: its gain (or 0) with its pan."""
        track = self.tracks[index]
        gain = self._gain_for(track, self.any_solo())
        left, right = pan_gains(track.pan, track.mono)
        return gain * left, gain * right

    def read(self, frames: int) -> np.ndarray:
        """The next block as (frames, 2) float32, unclipped. Shorter at the end, then empty. With a
        loop and the position inside it, the block wraps from B back to A as often as it needs."""
        with self._lock:
            loop = self._loop
            if loop is None or not loop[0] <= self._position < loop[1]:
                if self._fade is None:
                    out = self._mix(self._position, frames)
                else:
                    out = self._faded(self._position, frames)
                self._position += out.shape[0]
                return out
            a, b = loop
            parts = []
            left = int(frames)
            while left > 0:
                take = min(left, b - self._position)
                part = self._faded(self._position, take) if self._fade is not None else self._mix(self._position, take)
                parts.append(part)
                self._position += part.shape[0]
                left -= part.shape[0]
                if self._position >= b:
                    # the wrap: back to A, the frames that would have followed B fading out over A's
                    self._position = a
                    self.wraps += 1
                    # a key switch that is still fading keeps its fade (it reads the old key at the
                    # frame being played, wherever that is, and the old key is only closed once it
                    # has played out). A loop shorter than the fade fades over its own length, so
                    # every pass ends on the loop's own frames.
                    if self._fade is None or self._fade[0] is None:
                        span = min(XFADE_FRAMES, b - a)
                        self._fade = [None, b - a, span, span]
                elif part.shape[0] < take:
                    break
            return np.concatenate(parts) if len(parts) > 1 else (parts[0] if parts else np.zeros((0, CHANNELS), np.float32))

    def _faded(self, start: int, frames: int) -> np.ndarray:
        """``_mix`` with the fade in progress applied: the old sound (another key at the same frame,
        or the frames after B after a wrap) fades out while the new one fades in."""
        out = self._mix(start, frames, master=False)
        fade = self._fade
        n = out.shape[0]
        k = min(n, fade[2]) if fade is not None else 0
        if k > 0:
            old = self._mix(start + fade[1], k, sources=fade[0], master=False, sources_given=fade[0] is not None)
            if old.shape[0] < k:
                old = np.concatenate([old, np.zeros((k - old.shape[0], CHANNELS), np.float32)])
            total = fade[3] if len(fade) > 3 else XFADE_FRAMES
            done = total - fade[2]
            ramp = ((np.arange(k, dtype=np.float32) + done + 1.0) / np.float32(total))[:, None]
            out[:k] = out[:k] * ramp + old * (np.float32(1.0) - ramp)
            fade[2] -= k
            if fade[2] <= 0:
                self._fade = None
        master = self.master_gain
        if master != 1.0:
            out *= master
        return out

    def render(self, start_frame: int, frames: int) -> np.ndarray:
        """Mix a block at any position without moving the playback position."""
        with self._lock:
            return self._mix(self._clamp(start_frame), frames)

    def _clamp(self, frame: int) -> int:
        return int(min(max(int(frame), 0), self._frames))

    def _mix(self, start: int, frames: int, sources: list | None = None, master: bool = True,
             sources_given: bool = False) -> np.ndarray:
        n = max(0, min(int(frames), self._frames - start))
        out = np.zeros((n, CHANNELS), dtype=np.float32)
        if n == 0:
            return out
        any_solo = self.any_solo()
        for i, track in enumerate(self.tracks):
            gain = self._gain_for(track, any_solo)
            if gain == 0.0:
                continue
            if sources_given:
                # a fade's old key: the source each track played before the switch (None: the stem itself)
                source = sources[i] if i < len(sources) else None
                block = track.read_blended(start, n) if source is None else track.read_source(start, n, source)
            elif track.practice_source is not None:
                block = track.read_source(start, n)
            else:
                block = track.read_blended(start, n)
            left, right = pan_gains(track.pan, track.mono)
            if gain != 1.0 or left != 1.0 or right != 1.0:
                block *= np.array([gain * left, gain * right], dtype=np.float32)
            out += block
        if master and self.master_gain != 1.0:
            out *= self.master_gain
        return out      # not clipped: the output stage decides what passes full scale

    def close(self) -> None:
        with self._lock:
            for track in self.tracks:
                track.close()
            for track in self._retired or []:
                track.close()
            self._retired = None
            self._fade = None


def build_mixer(outputs: list[StemOutput], with_references: bool = False) -> StemMixer:
    """One track per StemOutput, named after the stem label, keeping the group.

    A file that cannot be opened is skipped and reported in ``mixer.errors``
    so one missing stem does not hide the others. A stem with a version kept
    from before the De-mudder (``alternate_path``) gets it as its partner, at
    amount 1.0 (the saved stem only). A partner that cannot be opened is left
    out and the stem plays as saved.
    """
    tracks: list[StemTrack] = []
    errors: list[str] = []
    for output in outputs:
        try:
            track = StemTrack(output.path, name=output.stem, group=output.group, detail=output.detail)
        except Exception as e:
            log.warning("results player cannot open %s: %s", output.path, e)
            reason = tr("file not found") if not os.path.isfile(output.path) else str(e)
            errors.append(f"{os.path.basename(output.path)} ({reason})")
            continue
        alternate = getattr(output, "alternate_path", "") or ""
        if alternate and os.path.isfile(alternate):
            try:
                track.partner = StemTrack(alternate, name=track.name, group=track.group)
            except Exception as e:  # noqa: BLE001 (the stem still plays as saved)
                log.warning("results player cannot open the version without the De-mudder %s: %s", alternate, e)
        tracks.append(track)
    if with_references:
        # the inputs the results came from, after them, once each (uvr6/tools/references.py). An input
        # that is gone (moved, deleted) is left out without a word: it is not a result
        from uvr6.tools.references import display_name

        results = {t.path for t in tracks}
        seen = set()        # the same part of the same file once (two pairs may use other parts of one file)
        for output in outputs:
            for ref in getattr(output, "references", None) or []:
                key = (ref.path, ref.start, ref.end)
                if ref.path in results or key in seen or not os.path.isfile(ref.path):
                    continue
                seen.add(key)
                try:
                    tracks.append(StemTrack(ref.path, name=display_name(ref.label), group=output.group,
                                            window=(ref.start, ref.end), reference=True))
                except Exception as e:  # noqa: BLE001
                    log.warning("results player cannot open the input %s: %s", ref.path, e)
    mixer = StemMixer(tracks)
    mixer.errors = errors
    return mixer
