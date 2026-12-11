"""Writing final audio files: one place, one policy.

Every file UVR writes for the user lands through this module, from the
stems of a separation to the Export Mix of the player and the files of
the audio tools. Two rules hold everywhere, and nowhere else has to
know them:

    UVR never silently erases a file. A destination that already exists
    is a conflict, and ``OutputPolicy`` decides what to do with it: ask
    the user (Replace, Keep Both, Skip, Cancel, once or for the rest of
    the run) or, with nobody to ask, keep both. Keep Both names the new
    file the way UVR5 named a protected output, with a suffix on the
    base name: Song_(Vocals).wav, Song_(Vocals)_2.wav, _3 and so on,
    the lowest free number. A file the same run wrote itself (the same
    stem name from two models, say) is kept both without a question,
    which is what UVR5 did with its time stamp.

    Replacing is transaction safe. The new file is written beside the
    old one under a temporary name, encoded completely, closed, and
    only then moved over the old one in one ``os.replace`` (atomic on
    every platform that has the call; on Windows it fails rather than
    half succeeds when the old file is open elsewhere, and then the new
    file keeps the Keep Both name and the user is told). If anything
    fails before that, the temporary file is removed and the old file
    is exactly as it was.

The encoders stream: ``AudioFileWriter`` takes blocks and writes WAV
(libsndfile), FLAC (libsndfile's libFLAC, with the compression level
from the settings) or MP3 (FFmpeg, fed the blocks as raw float samples
on its standard input), so a track of any length is written in constant
memory. ``write_output`` is the usual call: an array or a stream of
blocks in, the path the file landed on out (None when the user skipped
it).

Headroom. UVR mixes in floating point and nothing on the
way to a file clamps the signal on its own: a 32 or 64 bit float WAV
holds samples above full scale as they are, and the MP3 encoder is
always handed 32 bit float samples, so a mix above 0 dBFS is encoded as
it is (the decoded level is then the decoder's and the output device's
business). MP3 has no PCM bit depth: its setting is the bitrate, and
the WAV type never applies to it. The integer formats (PCM WAV, FLAC)
cannot hold anything above full scale and clip there, as the format
requires: the writer measures the peak and reports the clipping
(``WriteResult.clipped``) so the user is told rather than left with a
silently clipped file. The limiter, when it is on, is what keeps a mix
under a ceiling before any of this.

MP3 through a pipe. The blocks go to FFmpeg's standard input as they
come (``-f f32le``), the same float samples in the same order a float
WAV would hold, so the file is byte for byte what an encode from a
scratch WAV gives, without writing and reading the stem twice. FFmpeg's
standard error is drained on a thread (a full pipe would stall it), a
stop kills the child and removes what it wrote. The encode is tried
with the tags, then without, each through libmp3lame and then through
whatever encoder FFmpeg picks. A retry needs the stream again, so a
copy of the blocks is kept for it, in memory up to
``MP3_RETRY_BUFFER_BYTES`` and in a scratch WAV beyond that, and
dropped when the encode succeeds. With ``MP3_PIPE`` off, the stem is
written to a scratch WAV first and encoded from that file.
"""
from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterable, Iterator

import numpy as np
import soundfile as sf

from uvr6 import constants as c
from uvr6.inference import timing
from uvr6.inference.progress import CancelledError
from uvr6.platform import find_ffmpeg, subprocess_no_window_flags
from uvr6.translate import tr, tr_noop

log = logging.getLogger(__name__)

EXTENSIONS = {c.WAV: ".wav", c.FLAC: ".flac", c.MP3: ".mp3"}
FLOAT_SUBTYPES = ("FLOAT", "DOUBLE")
MP3_SCRATCH_SUBTYPE = "FLOAT"   # the encoder's input: float, unquantised, unclipped
MP3_PIPE = True                 # MP3 through FFmpeg's standard input (False: through a scratch WAV)
MP3_RETRY_BUFFER_BYTES = 256 * 1024 * 1024   # the stream kept in memory for a retry (12 minutes of stereo), a scratch WAV beyond
MP3_SAMPLE_FORMAT = "<f4"       # what goes down the pipe: little endian float32, interleaved, as a float WAV holds it
FULL_SCALE = 1.0


def holds_headroom(save_format: str, wav_subtype: str) -> bool:
    """Whether a file of this format keeps samples above full scale: a float WAV does, MP3 does
    (float into the encoder), integer PCM and FLAC do not."""
    if save_format == c.MP3:
        return True
    return save_format == c.WAV and wav_subtype in FLOAT_SUBTYPES
FLAC_MIN_LEVEL = 0
FLAC_MAX_LEVEL = 8
FLAC_DEFAULT_LEVEL = 5          # libFLAC's and FFmpeg's own default
KEEP_BOTH_SEPARATOR = "_"       # Song_(Vocals)_2.wav
TEMP_PREFIX = ".uvr-"           # temporary files beside the destination start with this


# ---------------------------------------------------------------------------- paths
def final_path(path: str | os.PathLike, save_format: str) -> str:
    """The path a file named ``path`` lands on in ``save_format``: the extension follows the format
    (the backends name their stems .wav whatever the format, UVR5's way)."""
    path = str(path)
    base, _ = os.path.splitext(path)
    return base + EXTENSIONS.get(save_format, ".wav")


def unique_path(path: str | os.PathLike) -> str:
    """``path`` if nothing is there, else the first of name_2, name_3 ... that is free."""
    path = str(path)
    if not os.path.exists(path):
        return path
    base, ext = os.path.splitext(path)
    n = 2
    while True:
        candidate = f"{base}{KEEP_BOTH_SEPARATOR}{n}{ext}"
        if not os.path.exists(candidate):
            return candidate
        n += 1


def temp_path_beside(path: str | os.PathLike) -> str:
    """A fresh temporary file name in the destination's folder, with the destination's extension
    (the encoders and FFmpeg go by it), created empty so no two writers pick the same name."""
    path = str(path)
    folder, name = os.path.split(path)
    stem, ext = os.path.splitext(name)
    os.makedirs(folder or ".", exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=f"{TEMP_PREFIX}{stem[:40]}-", suffix=ext, dir=folder or ".")
    os.close(fd)
    return temp


def remove_quietly(path: str | os.PathLike | None) -> None:
    if not path:
        return
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError as e:
        log.warning("could not remove %s: %s", path, e)


# ---------------------------------------------------------------------------- the policy
class Decision(str, Enum):
    REPLACE = "replace"
    KEEP_BOTH = "keep_both"
    SKIP = "skip"
    CANCEL = "cancel"


class OutputCancelled(CancelledError):
    """The user cancelled the run at a file conflict: the pipeline unwinds like a stop."""


@dataclass
class OutputConflict:
    """What the user is asked about: the file that exists and the name Keep Both would use."""
    path: str                       # the destination that already exists
    keep_both_path: str             # where Keep Both would write instead
    ordinal: int = 1                # how many conflicts this run has met, this one included
    single: bool = False            # one file in all (an Export Mix): Skip means Cancel
    apply_to_rest: bool = False     # the asker sets it: the answer holds for the rest of the run

    @property
    def name(self) -> str:
        return os.path.basename(self.path)

    @property
    def folder(self) -> str:
        return os.path.dirname(self.path)

    @property
    def keep_both_name(self) -> str:
        return os.path.basename(self.keep_both_path)


@dataclass
class OutputEvent:
    """One decision the policy took, for the console."""
    path: str                       # the destination asked for
    decision: Decision
    written_as: str | None          # where the file went (None: skipped or cancelled)
    own: bool = False               # the conflict was with a file this run wrote
    protected: bool = False         # Replace was asked for a file this run reads: both were kept


Asker = Callable[[OutputConflict], Decision]


@dataclass
class OutputPolicy:
    """How a destination that already exists is handled, for one run.

    ``ask`` is called with an ``OutputConflict`` and answers a ``Decision``; it may set
    ``conflict.apply_to_rest`` so the answer holds for the run (Replace All, Keep Both for
    All, Skip All). Without an asker (the command line, a run nobody watches)
    ``default`` applies, and the default is Keep Both: nothing is ever lost."""
    ask: Asker | None = None
    default: Decision = Decision.KEEP_BOTH
    single: bool = False                                # one file in all: the dialog offers no Skip
    remembered: Decision | None = None                  # an answer that holds for the rest of the run
    own: set = field(default_factory=set)               # what this run wrote (normalized paths)
    protected: set = field(default_factory=set)         # what this run reads (normalized paths): never replaced
    events: list = field(default_factory=list)
    conflicts: int = 0

    @staticmethod
    def _key(path: str) -> str:
        return os.path.normcase(os.path.abspath(path))

    def claim(self, path: str) -> None:
        """Remember that this run wrote ``path``."""
        self.own.add(self._key(path))

    def resolve(self, path: str | os.PathLike) -> str | None:
        """The path to write ``path`` to: itself when nothing is there, a Keep Both name, the same
        path for Replace, None for Skip. Raises ``OutputCancelled`` for Cancel."""
        path = str(path)
        if not os.path.exists(path):
            return path
        if self._key(path) in self.own:
            written = unique_path(path)
            self.events.append(OutputEvent(path, Decision.KEEP_BOTH, written, own=True))
            return written
        self.conflicts += 1
        conflict = OutputConflict(path, unique_path(path), self.conflicts, self.single)
        decision = self.remembered
        if decision is None:
            decision = self.ask(conflict) if self.ask is not None else self.default
            decision = Decision(decision)
            if conflict.apply_to_rest and decision != Decision.CANCEL:
                self.remembered = decision
        if decision == Decision.CANCEL:
            self.events.append(OutputEvent(path, decision, None))
            raise OutputCancelled(f"cancelled at {os.path.basename(path)}")
        if decision == Decision.SKIP:
            self.events.append(OutputEvent(path, decision, None))
            return None
        if decision == Decision.REPLACE and self.is_protected(path):
            # Replace (for this file or for the rest of the run) never reaches a file the run reads:
            # the new file keeps both names and the console says why. The answer itself stands for
            # every other file.
            self.events.append(OutputEvent(path, Decision.KEEP_BOTH, conflict.keep_both_path, protected=True))
            return conflict.keep_both_path
        written = path if decision == Decision.REPLACE else conflict.keep_both_path
        self.events.append(OutputEvent(path, decision, written))
        return written

    def protect(self, paths: Iterable) -> None:
        """Remember the files this run reads (its inputs). An output is never written over one of
        them: a batch whose folder holds an earlier output that is also queued as an input, or a
        tool run on its own earlier output, would otherwise lose that input to Replace."""
        for path in paths:
            if path:
                self.protected.add(self._key(str(path)))

    def is_protected(self, path: str) -> bool:
        if not self.protected:
            return False
        if self._key(path) in self.protected:
            return True
        for other in self.protected:        # the same file under another spelling (a mapped drive, a link)
            try:
                if os.path.samefile(path, other):
                    return True
            except OSError:
                continue
        return False

    def describe(self, event: OutputEvent) -> str:
        """One console line for a decision that changed where a file went."""
        name = os.path.basename(event.path)
        if event.decision == Decision.SKIP:
            return tr("Skipped {name}: a file with that name already exists.").format(name=name)
        if event.protected:
            return tr("Saved as {written_as}: {name} is an input of this run, so it was not replaced.").format(
                written_as=os.path.basename(event.written_as), name=name)
        if event.decision == Decision.KEEP_BOTH:
            return tr("Saved as {written_as}: {name} already exists.").format(
                written_as=os.path.basename(event.written_as), name=name)
        if event.decision == Decision.REPLACE:
            return tr("Replaced {name}.").format(name=name)
        return tr("Cancelled at {name}.").format(name=name)


def commit(temp: str, path: str) -> str:
    """Move the finished temporary file over ``path`` in one step. Returns where it landed: ``path``,
    or a Keep Both name when the old file could not be replaced (open in another program on
    Windows, say), so the new file is never lost and the old one never half overwritten."""
    try:
        os.replace(temp, path)
        return path
    except OSError as first:
        alternative = unique_path(path)
        try:
            os.replace(temp, alternative)
        except OSError:
            remove_quietly(temp)
            raise first
        log.warning("could not replace %s (%s), the new file was saved as %s", path, first, alternative)
        return alternative


# ---------------------------------------------------------------------------- encoders
def flac_level(value) -> int:
    """A FLAC compression level 0 to 8 from a setting of any shape, clamped, the default for junk."""
    try:
        level = int(round(float(value)))
    except (TypeError, ValueError):
        return FLAC_DEFAULT_LEVEL
    return int(min(max(level, FLAC_MIN_LEVEL), FLAC_MAX_LEVEL))


def flac_subtype(wav_subtype: str) -> str:
    """FLAC holds integer PCM only: float sources become 24 bit, 8, 16 and 24 bit keep their depth."""
    return wav_subtype if wav_subtype in ("PCM_S8", "PCM_16", "PCM_24") else "PCM_24"


def flac_encoder_arguments(level) -> dict:
    """What the FLAC encoder (libsndfile over libFLAC) is told: libsndfile takes the level as a
    fraction of the range, 0.0 for level 0 up to 1.0 for level 8, and hands libFLAC the integer
    back. This is the one place the setting turns into an encoder argument."""
    return {"compression_level": flac_level(level) / FLAC_MAX_LEVEL}


class AudioFileWriter:
    """Streams blocks of ``(frames, channels)`` audio into one file of the output format.

    WAV and FLAC are written through libsndfile as the blocks arrive. MP3 goes to FFmpeg as the
    blocks arrive too, on its standard input (``_Mp3Encoder``; with ``MP3_PIPE`` off, to a scratch
    WAV beside the destination and through FFmpeg on ``close()``).
    ``close()`` returns the path written (the temporary path it was opened on). Nothing is kept
    in memory beyond the block being written, except the MP3 encoder's copy for a retry."""

    def __init__(self, path: str, samplerate: int, channels: int, save_format: str = c.WAV,
                 wav_subtype: str = "PCM_16", mp3_bit_set: str = "320k", flac_compression=FLAC_DEFAULT_LEVEL,
                 tags=None):
        self.path = str(path)
        self.samplerate = int(samplerate)
        self.channels = int(channels)
        self.save_format = save_format
        self.wav_subtype = wav_subtype
        self.mp3_bit_set = mp3_bit_set
        self.flac_compression = flac_level(flac_compression)
        self.tags = tags                # a uvr6.audio.metadata.TagSet for the file, or None
        self.tags_written = False
        self.tag_problem = ""           # why the tags could not be written, when they could not
        self.frames = 0
        self.peak = 0.0                 # the loudest sample handed in (linear), before any format limit
        self._scratch: str | None = None
        self._encoder: _Mp3Encoder | None = None
        self._file = None
        self.encoder_arguments: dict = {}
        if save_format == c.FLAC:
            self.encoder_arguments = flac_encoder_arguments(self.flac_compression)
            self.written_subtype = flac_subtype(wav_subtype)
            self._file = sf.SoundFile(self.path, "w", self.samplerate, self.channels, subtype=self.written_subtype,
                                      format="FLAC", **self.encoder_arguments)
        elif save_format == c.MP3:
            ffmpeg = find_ffmpeg()
            if not ffmpeg:
                raise RuntimeError("FFmpeg is required for MP3 export and was not found. Output was saved as WAV.")
            # the encoder's input is float whatever the WAV type says: it gets the mix as it is
            self.written_subtype = MP3_SCRATCH_SUBTYPE
            if MP3_PIPE:
                self._encoder = _Mp3Encoder(ffmpeg, self.path, self.samplerate, self.channels, mp3_bit_set, tags)
            else:
                self._scratch = temp_path_beside(os.path.splitext(self.path)[0] + ".wav")
                self._file = sf.SoundFile(self._scratch, "w", self.samplerate, self.channels, subtype=self.written_subtype,
                                          format="WAV")
        else:
            self.written_subtype = wav_subtype
            self._file = sf.SoundFile(self.path, "w", self.samplerate, self.channels, subtype=wav_subtype, format="WAV")
            if tags is not None and not tags.is_empty():
                from uvr6.audio import metadata as M

                M.apply_riff_strings(self._file, tags)      # the INFO chunk goes into the header
                self.tags_written = bool(tags.riff_strings())

    @property
    def holds_headroom(self) -> bool:
        return holds_headroom(self.save_format, self.written_subtype)

    @property
    def clipped(self) -> bool:
        """Whether samples above full scale went into a format that cannot hold them (they were
        clipped at full scale, as the format requires)."""
        return self.peak > FULL_SCALE and not self.holds_headroom

    def write(self, block: np.ndarray) -> None:
        block = np.asarray(block)
        if block.ndim == 1:
            block = block[:, None]
        if block.shape[0] == 0:
            return
        peak = float(np.max(np.abs(block)))
        if peak > self.peak:
            self.peak = peak
        if self._encoder is not None:
            self._encoder.write(block)
        else:
            self._file.write(block)
        self.frames += block.shape[0]

    def close(self) -> str:
        if self._encoder is not None:
            self.tags_written = self._encoder.close()
            self._encoder = None
            return self.path
        self._file.close()
        if self._scratch is not None:
            try:
                self.tags_written = _encode_mp3(self._scratch, self.path, self.mp3_bit_set, self.tags)
            finally:
                remove_quietly(self._scratch)
                self._scratch = None
        elif self.save_format == c.FLAC and self.tags is not None and not self.tags.is_empty():
            from uvr6.audio import metadata as M

            try:
                self.tags_written = M.write_flac_tags(self.path, self.tags)
            except Exception as e:      # the file is complete without its tags; the destination is untouched
                self.tag_problem = f"{type(e).__name__}: {e}"
                log.warning("could not write the tags of %s: %s", self.path, e)
        return self.path

    def abandon(self) -> None:
        """Close and remove everything this writer made (a failure or a cancel): the file, the
        scratch WAV, and the MP3 encoder's child process with its copy of the stream."""
        if self._encoder is not None:
            self._encoder.abandon()
            self._encoder = None
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass
        remove_quietly(self._scratch)
        remove_quietly(self.path)
        self._scratch = None

    def __enter__(self) -> "AudioFileWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abandon()


def _mp3_picture_file(tags, out_path: str) -> str | None:
    """The cover art as a file beside the destination for FFmpeg to read, or None."""
    if tags is None or tags.is_empty() or tags.picture is None:
        return None
    from uvr6.audio import metadata as M

    try:
        return M.picture_temp_file(tags.picture, out_path)
    except OSError:
        return None


def _mp3_attempts(tags, picture_file: str | None) -> list[tuple[list[str], list[str], bool, bool]]:
    """Every way an MP3 encode is tried, in order: (the extra inputs, the mapping and metadata
    options, with the tags, through libmp3lame). With tags: ID3v2.3 and the cover through
    libmp3lame, then through whatever encoder FFmpeg picks (some builds lack libmp3lame, UVR5 did
    the same with pydub), then the same two without the tags, so a tag never costs the file."""
    attempts: list[tuple[list[str], list[str], bool, bool]] = []
    if tags is not None and not tags.is_empty():
        from uvr6.audio import metadata as M

        inputs, options = M.mp3_tag_arguments(tags, picture_file)
        attempts += [(inputs, options, True, True), (inputs, options, True, False)]
    attempts += [([], [], False, True), ([], [], False, False)]
    return attempts


def _mp3_command(ffmpeg: str, source: list[str], inputs: list[str], options: list[str], mp3_bit_set: str, out_path: str,
                 lame: bool) -> list[str]:
    """The FFmpeg command line of one attempt. ``source`` names the audio input: a file
    (``-i scratch.wav``) or the raw stream on standard input."""
    head = [ffmpeg, "-v", "error", "-nostdin", "-y", *source, *inputs]
    if not inputs:
        head.append("-vn")
    codec = ["-codec:a", "libmp3lame"] if lame else []
    return head + codec + [*options, "-b:a", mp3_bit_set, "-f", "mp3", out_path]


def _mp3_pipe_source(samplerate: int, channels: int) -> list[str]:
    return ["-f", "f32le", "-ar", str(samplerate), "-ac", str(channels), "-i", "pipe:0"]


def _encode_mp3(wav_path: str, out_path: str, mp3_bit_set: str, tags=None) -> bool:
    """FFmpeg encodes the scratch WAV, with the tags (ID3v2.3 and the cover) when there are any.
    Returns whether the tags went in: an encode with tags that fails is tried again without them,
    so a tag never costs the file. Used when ``MP3_PIPE`` is off."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required for MP3 export and was not found. Output was saved as WAV.")
    picture_file = _mp3_picture_file(tags, out_path)
    try:
        last_error = ""
        for inputs, options, with_tags, lame in _mp3_attempts(tags, picture_file):
            try:
                subprocess.run(_mp3_command(ffmpeg, ["-i", wav_path], inputs, options, mp3_bit_set, out_path, lame),
                               capture_output=True, check=True, creationflags=subprocess_no_window_flags())
                return with_tags
            except subprocess.CalledProcessError as e:
                last_error = e.stderr.decode(errors="ignore").strip() or last_error or str(e)
            if with_tags and not lame:
                log.warning("MP3 encode with tags failed for %s (%s), encoding without them", out_path, last_error)
        raise RuntimeError(f"MP3 export failed: {last_error}")
    finally:
        remove_quietly(picture_file)


class _Mp3Encoder:
    """FFmpeg encoding an MP3 from the blocks it is fed on its standard input.

    ``write`` hands each block to the running encoder as raw little endian float32 samples,
    interleaved, which is what a float WAV holds, so the encoder sees the same samples a scratch
    file would give it. The encode overlaps the blocks' arrival. A copy of the stream is kept for a
    retry (the attempts of ``_mp3_attempts``: without the tags, through another encoder), in
    memory up to ``MP3_RETRY_BUFFER_BYTES`` and in a scratch float WAV beside the destination
    beyond that, and dropped as soon as the encode has succeeded. ``close()`` waits for the
    encoder, retries if it failed and returns whether the tags went in; ``abandon()`` kills the
    child and removes everything (a stop, an error)."""

    def __init__(self, ffmpeg: str, out_path: str, samplerate: int, channels: int, mp3_bit_set: str, tags=None):
        self.ffmpeg = ffmpeg
        self.out_path = out_path
        self.samplerate = int(samplerate)
        self.channels = int(channels)
        self.mp3_bit_set = mp3_bit_set
        self.picture_file = _mp3_picture_file(tags, out_path)
        self.attempts = _mp3_attempts(tags, self.picture_file)
        self._kept: list[bytes] = []            # the stream so far, for a retry
        self._kept_bytes = 0
        self._scratch: str | None = None        # the copy beyond the memory bound
        self._scratch_file: sf.SoundFile | None = None
        self._proc: subprocess.Popen | None = None
        self._drain: threading.Thread | None = None
        self._errors: list[bytes] = []
        self._dead = False                      # the child went away under a write: it failed, the retry decides
        self._start(self.attempts[0])

    # --- the child -------------------------------------------------------------------------------
    def _start(self, attempt) -> None:
        inputs, options, _with_tags, lame = attempt
        command = _mp3_command(self.ffmpeg, _mp3_pipe_source(self.samplerate, self.channels), inputs, options,
                               self.mp3_bit_set, self.out_path, lame)
        self._proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                      creationflags=subprocess_no_window_flags())
        self._errors = []
        proc, errors = self._proc, self._errors
        # FFmpeg's standard error is read on a thread of its own: a full pipe would stall the encoder
        self._drain = threading.Thread(target=lambda: errors.append(proc.stderr.read()), name="uvr-mp3-stderr", daemon=True)
        self._drain.start()
        self._dead = False

    def _feed(self, data: bytes) -> None:
        if self._dead:
            return
        try:
            self._proc.stdin.write(data)
        except (BrokenPipeError, OSError):
            # the encoder is gone (it failed on its arguments, say): the rest of the stream is still
            # kept, and close() runs the next attempt over the whole of it
            self._dead = True

    def _finish(self) -> tuple[int, str]:
        """Close the encoder's input, wait for it: (its exit code, what it said)."""
        try:
            self._proc.stdin.close()
        except OSError:
            pass
        code = self._proc.wait()
        self._drain.join()
        error = self._errors[0].decode(errors="ignore").strip() if self._errors else ""
        self._proc = None
        return code, error

    # --- the stream ------------------------------------------------------------------------------
    def write(self, block: np.ndarray) -> None:
        data = np.ascontiguousarray(block, dtype=MP3_SAMPLE_FORMAT).tobytes()
        self._feed(data)
        self._keep(data)

    def _keep(self, data: bytes) -> None:
        if self._scratch is not None:
            self._scratch_file.write(np.frombuffer(data, dtype=MP3_SAMPLE_FORMAT).reshape(-1, self.channels))
            return
        self._kept.append(data)
        self._kept_bytes += len(data)
        if self._kept_bytes > MP3_RETRY_BUFFER_BYTES:
            # a long stem: the copy moves to a scratch float WAV beside the destination (the same
            # samples) and the memory goes
            self._scratch = temp_path_beside(os.path.splitext(self.out_path)[0] + ".wav")
            self._scratch_file = sf.SoundFile(self._scratch, "w", self.samplerate, self.channels, subtype=MP3_SCRATCH_SUBTYPE,
                                              format="WAV")
            for piece in self._kept:
                self._scratch_file.write(np.frombuffer(piece, dtype=MP3_SAMPLE_FORMAT).reshape(-1, self.channels))
            self._kept, self._kept_bytes = [], 0

    def _pieces(self) -> Iterator[bytes]:
        """The stream again, for a retry: from memory, or from the scratch WAV."""
        if self._scratch is None:
            yield from self._kept
            return
        if self._scratch_file is not None:      # the stream is over: the copy is complete
            self._scratch_file.close()
            self._scratch_file = None
        with sf.SoundFile(self._scratch) as copy:
            for block in copy.blocks(blocksize=1 << 16, always_2d=True, dtype="float32"):
                yield np.ascontiguousarray(block, dtype=MP3_SAMPLE_FORMAT).tobytes()

    # --- the end ---------------------------------------------------------------------------------
    def close(self) -> bool:
        """Wait for the encoder, retry the other ways if it failed. Returns whether the tags went in."""
        try:
            code, last_error = self._finish()
            if code == 0:
                return self.attempts[0][2]
            for inputs, options, with_tags, lame in self.attempts[1:]:
                if self.attempts[0][2] and not with_tags and lame:
                    # both ways with the tags failed: said once, and the file is made without them
                    log.warning("MP3 encode with tags failed for %s (%s), encoding without them", self.out_path, last_error)
                self._start((inputs, options, with_tags, lame))
                for piece in self._pieces():
                    self._feed(piece)
                code, error = self._finish()
                if code == 0:
                    return with_tags
                last_error = error or last_error
            raise RuntimeError(f"MP3 export failed: {last_error}")
        finally:
            self._cleanup()

    def abandon(self) -> None:
        """Kill the encoder and remove what it wrote and what was kept for it."""
        try:
            if self._proc is not None:
                self._proc.kill()
                self._finish()
        except Exception:
            pass
        self._cleanup()

    def _cleanup(self) -> None:
        self._kept, self._kept_bytes = [], 0
        if self._scratch_file is not None:
            try:
                self._scratch_file.close()
            except Exception:
                pass
            self._scratch_file = None
        remove_quietly(self._scratch)
        self._scratch = None
        remove_quietly(self.picture_file)
        self.picture_file = None


# ---------------------------------------------------------------------------- the usual call
@dataclass
class WriteResult:
    path: str | None            # where the file landed, None when skipped
    frames: int = 0
    replaced: bool = False      # an existing file was replaced
    renamed: bool = False       # Keep Both: a different name from the one asked for
    note: str = ""              # something the user should hear about the file (MP3 without FFmpeg: saved as WAV)
    peak: float = 0.0           # the loudest sample written (linear), before the format's own limit
    clipped: bool = False       # the peak passed full scale into a format that clips there (integer PCM, FLAC)
    tags_written: bool = False  # the source's metadata went into the file
    tag_problem: str = ""       # why it did not, when it was wanted and could not be written

    @property
    def peak_db(self) -> float:
        return 20.0 * float(np.log10(self.peak)) if self.peak > 0 else -float("inf")


def clipping_note(path: str, peak_db: float, save_format: str, wav_subtype: str, name: str = "") -> str:
    """The one line the console gets when an integer format clipped: what, by how much, and the ways out."""
    if save_format == c.FLAC:
        holder = "FLAC"
    else:
        depth = {"PCM_16": "16 bit", "PCM_24": "24 bit", "PCM_32": "32 bit integer", "PCM_U8": "8 bit", "PCM_S8": "8 bit"}.get(wav_subtype, wav_subtype)
        holder = f"{depth} WAV"
    what = name or os.path.basename(path)
    return tr("Please Note: {what} clipped by {peak_db:.1f} dB ({holder}). "
              "The Limiter, Normalize Output or 32-bit Float WAV prevents this.").format(what=what, peak_db=abs(peak_db),
                                                                                       holder=holder)


MP3_WITHOUT_FFMPEG = tr_noop("FFmpeg is required for MP3 output and was not found: saved as WAV instead.")


def write_output(path: str | os.PathLike, audio, samplerate: int, *, channels: int | None = None,
                 save_format: str = c.WAV, wav_subtype: str = "PCM_16", mp3_bit_set: str = "320k",
                 flac_compression=FLAC_DEFAULT_LEVEL, policy: OutputPolicy | None = None,
                 should_stop: Callable[[], bool] | None = None, tags=None) -> WriteResult:
    """Write ``audio`` (an array ``(frames, channels)`` or an iterable of such blocks) as a final
    output file named for ``path`` in ``save_format``. The policy settles conflicts first, the
    file is encoded beside its destination and moved into place when complete. ``should_stop``
    is polled between blocks: a stop removes the partial file and raises ``CancelledError``.
    ``tags`` (a uvr6.audio.metadata.TagSet) go into the file before it is moved into place."""
    policy = policy if policy is not None else OutputPolicy()
    note = ""
    if save_format == c.MP3 and not find_ffmpeg():
        save_format, note = c.WAV, tr(MP3_WITHOUT_FFMPEG)        # UVR5 left the WAV too, and said so (the console)
        log.warning(MP3_WITHOUT_FFMPEG)
    target = policy.resolve(final_path(path, save_format))
    if target is None:
        return WriteResult(None)
    existed = os.path.exists(target)
    blocks = [audio] if isinstance(audio, np.ndarray) else audio
    if channels is None:
        first = np.asarray(audio) if isinstance(audio, np.ndarray) else None
        if first is None:
            blocks = iter(blocks)
            try:
                first = np.asarray(next(blocks))
            except StopIteration:
                first = np.zeros((0, 2))
            blocks = _chain(first, blocks)
        channels = 1 if first.ndim == 1 else first.shape[1]
    temp = temp_path_beside(target)
    writer = None
    try:
        # one encode call per file in the timings, however many blocks it takes. Pulling a block may
        # be the levels' work, which is timed as theirs, not as encoding
        with timing.stage(timing.ENCODE, call=False):
            writer = AudioFileWriter(temp, samplerate, channels, save_format, wav_subtype, mp3_bit_set, flac_compression,
                                     tags=tags)
        for block in blocks:
            if should_stop is not None and should_stop():
                raise CancelledError("stopped while writing " + os.path.basename(target))
            with timing.stage(timing.ENCODE, call=False):
                writer.write(block)
        with timing.stage(timing.ENCODE):
            writer.close()
            landed = commit(temp, target)
    except BaseException:
        if writer is not None:
            writer.abandon()
        remove_quietly(temp)
        raise
    policy.claim(landed)
    if writer.clipped:
        log.warning("%s peaked at %.2f (linear) into %s %s: clipped at full scale", os.path.basename(landed), writer.peak,
                    save_format, writer.written_subtype)
    return WriteResult(landed, writer.frames, replaced=existed and landed == target,
                       renamed=landed != final_path(path, save_format), note=note, peak=writer.peak, clipped=writer.clipped,
                       tags_written=writer.tags_written, tag_problem=writer.tag_problem)


def _chain(first, rest):
    yield first
    yield from rest


def publish(temp_file: str | os.PathLike, path: str | os.PathLike, save_format: str = c.WAV,
            mp3_bit_set: str = "320k", flac_compression=FLAC_DEFAULT_LEVEL,
            policy: OutputPolicy | None = None, tags=None) -> WriteResult:
    """Make a WAV some library wrote under a temporary name into a final output: the policy
    settles the destination, the file is converted to the output format if needed (streamed, in
    blocks) and moved into place. The temporary file is gone afterwards either way. A WAV that
    gets tags is streamed through the writer too (the INFO chunk belongs in its header)."""
    temp_file = str(temp_file)
    policy = policy if policy is not None else OutputPolicy()
    try:
        target = policy.resolve(final_path(path, save_format))
        if target is None:
            return WriteResult(None)
        existed = os.path.exists(target)
        peak, clipped, tags_written, tag_problem = 0.0, False, False, ""
        if save_format == c.WAV and (tags is None or tags.is_empty()):
            landed = commit(temp_file, target)
            info = sf.info(landed)
            frames = int(info.frames)
        else:
            info = sf.info(temp_file)
            dtype = "float64" if info.subtype == "DOUBLE" else "float32"
            with sf.SoundFile(temp_file) as source:
                result = write_output(target, source.blocks(blocksize=1 << 16, always_2d=True, dtype=dtype),
                                      info.samplerate, channels=info.channels, save_format=save_format,
                                      wav_subtype=info.subtype, mp3_bit_set=mp3_bit_set,
                                      flac_compression=flac_compression, policy=OutputPolicy(default=Decision.REPLACE),
                                      tags=tags)
            landed, frames = result.path, result.frames
            peak, clipped = result.peak, result.clipped
            tags_written, tag_problem = result.tags_written, result.tag_problem
    finally:
        remove_quietly(temp_file)
    policy.claim(landed)
    return WriteResult(landed, frames, replaced=existed and landed == target,
                       renamed=landed != final_path(path, save_format), peak=peak, clipped=clipped,
                       tags_written=tags_written, tag_problem=tag_problem)


__all__ = ["Decision", "OutputConflict", "OutputCancelled", "OutputEvent", "OutputPolicy", "WriteResult", "MP3_WITHOUT_FFMPEG",
           "AudioFileWriter", "write_output", "publish", "commit", "final_path", "unique_path", "temp_path_beside",
           "remove_quietly", "flac_level", "flac_subtype", "flac_encoder_arguments", "holds_headroom", "clipping_note",
           "FLAC_MIN_LEVEL", "FLAC_MAX_LEVEL", "FLAC_DEFAULT_LEVEL", "EXTENSIONS", "TEMP_PREFIX", "FLOAT_SUBTYPES",
           "MP3_SCRATCH_SUBTYPE", "FULL_SCALE"]
