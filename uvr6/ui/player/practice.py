"""Practice mode for the Finished Results player (GitHub issue 2445).

A new key is never made in real time. Every stem of the track on screen that is not a drum stem is
rendered by Rubber Band (the bundled ``rubberband.exe``, R2, through ``pyrb.render``) into a float
WAV in a temporary folder of this session, a few stems side by side, at low priority. The player
keeps playing the original until every stem is ready, then switches all of them at the same frame
(``StemMixer.set_alternates``). The stems on disk are never touched.

What lives here, most of it without Qt:

- the name rules: drum stems are never transposed, vocal stems keep their formants
- the key names after a transpose, the export name, the loop points
- ``render_key``: one key of one track, with a cancel, a progress and frame exact lengths
- ``RenderCache``: the last keys of each track for the session, deleted when the window closes
- ``sweep_stale``: folders a crashed session left behind
- ``detect_track_key``: UVR's own key detector on the song, or on its stems that are not drums
- ``PracticeRenderer``: the Qt side, one render at a time, a newer request drops the older one
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import soundfile as sf

from uvr6.audio import key_tempo as KT
from uvr6.translate import tr     # Qt free: English without an application
from uvr6.ui.player.export import EXTENSIONS, MIX_SUFFIX

log = logging.getLogger(__name__)

MIN_SEMITONES = -12
MAX_SEMITONES = 12
MIN_LOOP_SECONDS = 0.25          # a loop is never shorter (a shorter one is widened)
DEBOUNCE_MS = 400                # the render waits until the Transpose value has been still this long
KEYS_KEPT = 3                    # rendered keys kept per track for the session (0, the original, is free)
TRACKS_KEPT = 2                  # tracks whose rendered keys are kept: the one on screen and the one before it
FOLDER_NAME = "UVR6_Practice"
STALE_SECONDS = 12 * 3600        # a folder of another session this old is left over from a crash
RENDER_MEMORY = 2 * 1024 ** 3    # about what the stems rendered side by side may hold in memory at once
BYTES_PER_FRAME = 8              # a stereo float32 frame, in memory and in the float WAV files

# what the stem names say (UVR's names, the models' names and the community's)
_DRUM_WORDS = {"drum", "drums", "kick", "kicks", "snare", "snares", "tom", "toms", "hihat", "hihats", "hat",
               "hats", "cymbal", "cymbals", "ride", "crash", "percussion", "perc", "overheads"}
_VOCAL_WORDS = {"vocal", "vocals", "vox", "voice", "voices", "lead", "backing", "bv", "choir", "singer",
                "singing", "speech", "dialogue", "dialog"}
_NOT_WORDS = {"no", "without", "instrumental", "inst", "karaoke", "minus"}


class RenderCancelled(Exception):
    """A newer key, a track switch, the bar shut or the window closed: the render is not wanted."""


# --------------------------------------------------------------------------------------------- names
def _words(name: str) -> list[str]:
    text = str(name or "").lower().replace("hi-hat", "hihat").replace("hi hat", "hihat")
    return re.findall(r"[a-z]+", text)


def is_drum_stem(name: str) -> bool:
    """Drums, Kick, Snare, Toms, Hi-Hat, Cymbals, Ride, Crash, Percussion: never transposed. "No
    Drums" and "Instrumental" are not drum stems."""
    words = _words(name)
    if not words or set(words) & _NOT_WORDS:
        return False
    return bool(set(words) & _DRUM_WORDS)


def is_vocal_stem(name: str) -> bool:
    """Vocals, Lead Vocals, Backing Vocals and the like: rendered with their formants kept, so a
    voice moved a few semitones still sounds like the singer. "No Vocals" is not a vocal stem."""
    words = _words(name)
    if not words or set(words) & _NOT_WORDS:
        return False
    return bool(set(words) & _VOCAL_WORDS)


def clamp_semitones(value: int) -> int:
    return int(min(max(int(value), MIN_SEMITONES), MAX_SEMITONES))


def semitone_text(value: int) -> str:
    """"+2", "0", "-3": the Transpose reading and the export name."""
    value = int(value)
    return f"+{value}" if value > 0 else str(value)


def transposed_key(pitch_class: int, mode: str, semitones: int) -> tuple[int, str]:
    """The key after a transpose: the same mode, the tonic moved (a pitch shift moves every note by
    the same amount, so A minor +2 is B minor, never a major key)."""
    return (int(pitch_class) + int(semitones)) % 12, mode


def transposed_key_name(key_text: str, semitones: int) -> str:
    """"A minor" +2 is "B minor", spelled the way UVR's key names spell it. "" for no key."""
    parsed = KT.parse_key(key_text)
    if parsed is None:
        return ""
    return KT.key_name(*transposed_key(parsed[0], parsed[1], semitones))


def mix_suffix(semitones: int) -> str:
    """"(UVR Mix)", or "(UVR Mix +2)" for a mix exported in another key."""
    if not int(semitones):
        return MIX_SUFFIX
    return f"{MIX_SUFFIX[:-1]} {semitone_text(semitones)})"


def transposed_mix_name(source_path: str, save_format: str, semitones: int) -> str:
    """``Song (UVR Mix +2).wav``. At 0 the name ``export.mix_name`` gives."""
    base = os.path.splitext(os.path.basename(source_path))[0] or "mix"
    return f"{base} {mix_suffix(semitones)}{EXTENSIONS.get(save_format, '.wav')}"


# --------------------------------------------------------------------------------------------- the loop
def normalize_loop(a: float | None, b: float | None, duration: float,
                   minimum: float = MIN_LOOP_SECONDS) -> tuple[float, float] | None:
    """A and B as the loop plays them: A the earlier point, both inside the song, at least
    ``minimum`` apart (widened past B, or before A at the song's end). None when either is unset."""
    if a is None or b is None or duration <= 0:
        return None
    a, b = float(a), float(b)
    if b < a:
        a, b = b, a
    a = min(max(a, 0.0), duration)
    b = min(max(b, 0.0), duration)
    if b - a < minimum:
        b = a + minimum
        if b > duration:
            b = duration
            a = max(0.0, b - minimum)
    return a, b


def loop_span(a: float | None, b: float | None, duration: float,
              minimum: float = MIN_LOOP_SECONDS) -> tuple[float, float] | None:
    """What Loop repeats when it is on: A to B, from A to the end of the song with only A set, the
    whole song with neither. None for a song with no length."""
    if duration <= 0:
        return None
    if a is None and b is None:
        return 0.0, float(duration)
    return normalize_loop(0.0 if a is None else a, duration if b is None else b, duration, minimum)


def worker_count(cpus: int | None = None) -> int:
    """Stems rendered side by side: half the processor's cores, at least one (two on a four core
    machine). Each Rubber Band process uses about one core."""
    cpus = cpus if cpus is not None else (os.cpu_count() or 2)
    return max(1, int(cpus) // 2)


def workers_for(frames: int, jobs: int, cpus: int | None = None, memory: int = RENDER_MEMORY) -> int:
    """``worker_count``, held back for long songs. A stem being rendered is in memory about four
    times (the stem, its copy with headroom, Rubber Band's answer, the copy fitted to the frame), so
    a ten minute song on a sixteen core machine would hold several gigabytes with eight side by
    side. Never fewer than one, never more than there are stems to render."""
    per_job = max(1, int(frames)) * BYTES_PER_FRAME * 4
    return max(1, min(worker_count(cpus), max(1, int(jobs)), int(memory) // per_job))


def space_needed(frames: int, jobs: int, workers: int) -> int:
    """The room one key takes in the temporary folder while it renders: a float WAV for every stem,
    and Rubber Band's own two files for each stem being rendered at that moment."""
    return max(0, int(frames)) * BYTES_PER_FRAME * (max(0, int(jobs)) + 2 * max(1, int(workers)))


def fit_frames(y: np.ndarray, frames: int) -> np.ndarray:
    """(n, channels) trimmed or padded with silence to exactly ``frames``, so a rendered stem stays
    on the same frames as the stem it replaces."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        y = y[:, None]
    n = y.shape[0]
    if n == frames:
        return np.ascontiguousarray(y)
    if n > frames:
        return np.ascontiguousarray(y[:frames])
    out = np.zeros((frames, y.shape[1]), dtype=np.float32)
    out[:n] = y
    return out


# --------------------------------------------------------------------------------------------- rendering
@dataclass
class StemSpec:
    """One stem of the track on screen, as the render needs it."""

    index: int                  # the row (and the mixer track) it belongs to
    path: str
    name: str
    partner_path: str = ""      # the De-mudder's version from before it ("" when there is none)

    @property
    def transposed(self) -> bool:
        return not is_drum_stem(self.name)

    @property
    def formant(self) -> bool:
        return is_vocal_stem(self.name)


@dataclass
class RenderedKey:
    """One key of one track, ready to play: the rendered file of every stem that moves (drums do not),
    and of its De-mudder partner."""

    track: tuple
    semitones: int
    files: dict[int, tuple[str, str]] = field(default_factory=dict)    # row -> (stem file, partner file or "")

    def paths(self) -> list[str]:
        return [p for pair in self.files.values() for p in pair if p]

    def complete(self) -> bool:
        return all(os.path.isfile(p) for p in self.paths())


def _read_stem(path: str, samplerate: int, frames: int) -> np.ndarray:
    """A stem as the mixer reads it: stereo float32 at the mixer's rate, exactly ``frames`` long, from
    a file handle of its own (the audio thread keeps reading through the mixer's)."""
    from uvr6.ui.player.mixer import StemTrack

    track = StemTrack(path)
    try:
        track.conform(samplerate)
        return track.read_at(0, frames)
    finally:
        track.close()


def render_stem(path: str, out_path: str, samplerate: int, frames: int, semitones: int, formant: bool,
                cancel=None, progress=None) -> str:
    """One stem moved by ``semitones`` into ``out_path`` (a float WAV, exactly ``frames`` long)."""
    from uvr6.audio import pyrb

    if not os.path.isfile(path):
        # a stem moved or deleted since the window opened it: Export Mix's own sentence, with the
        # file's name, not the whole path
        raise OSError(tr("this stem file is missing or cannot be read: {0}").format(os.path.basename(path)))
    try:
        y = _read_stem(path, samplerate, frames)
        if cancel is not None:
            cancel()
        out = pyrb.render(y, samplerate, semitones=float(semitones), formant=formant, progress=progress,
                          cancel=cancel, low_priority=True)
        del y
    except MemoryError as e:
        raise OSError(tr("not enough memory")) from e
    except AssertionError as e:
        # soundfile checks a short write with an assert (a full disk): said, never an empty reason
        raise OSError(tr("the new key could not be written to the temporary folder")) from e
    # a render cut short (Rubber Band's own file did not fit on the disk) would otherwise be padded
    # with silence below and play as a song that goes quiet part way. A real render comes back
    # within a few frames of the stem's length.
    if out.shape[0] < frames - max(8192, frames // 20):
        raise OSError(tr("Rubber Band did not finish the new key"))
    out = fit_frames(out, frames)
    if cancel is not None:
        cancel()
    partial = out_path + ".part"
    try:
        sf.write(partial, out, int(samplerate), subtype="FLOAT", format="WAV")
        written = int(sf.info(partial).frames)
    except Exception as e:  # noqa: BLE001 (a full disk, a folder a cleaner took: one plain sentence)
        _unlink(partial)
        detail = str(e).strip()
        text = tr("the new key could not be written to the temporary folder")
        raise OSError(f"{text} ({detail})" if detail else text) from e
    if written != int(frames):
        _unlink(partial)
        raise OSError(tr("the new key could not be written to the temporary folder"))
    os.replace(partial, out_path)
    return out_path


def _unlink(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _free_bytes(folder: str) -> int | None:
    """The free room on the drive of ``folder`` (None when it cannot be asked)."""
    try:
        return int(shutil.disk_usage(folder).free)
    except (OSError, ValueError):
        return None


def render_key(stems: list[StemSpec], semitones: int, samplerate: int, frames: int, folder: str, track: tuple = (),
               cancel=None, progress=None, workers: int | None = None, render=render_stem) -> RenderedKey:
    """Every stem that moves (not drums), and its partner, rendered ``semitones`` away into ``folder``,
    ``workers`` at a time. ``cancel()`` raises to stop: the running Rubber Band processes are killed
    and the files of this key are removed. ``progress(fraction)`` is across all of them."""
    os.makedirs(folder, exist_ok=True)
    tag = f"{'p' if semitones > 0 else 'm'}{abs(int(semitones))}_{time.monotonic_ns() % 10**9}"
    jobs: list[tuple[int, str, str, bool]] = []     # (row, source, target, formant), the partner keeps the stem's formant
    for spec in stems:
        if not spec.transposed:
            continue
        jobs.append((spec.index, spec.path, os.path.join(folder, f"{tag}_{spec.index}.wav"), spec.formant))
        if spec.partner_path:
            jobs.append((spec.index, spec.partner_path, os.path.join(folder, f"{tag}_{spec.index}_partner.wav"),
                         spec.formant))
    result = RenderedKey(track=tuple(track), semitones=int(semitones))
    if not jobs:
        if progress is not None:
            progress(1.0)
        return result
    count = max(1, min(int(workers), len(jobs))) if workers else workers_for(frames, len(jobs))
    # a full temporary drive is said before anything is rendered, in one plain sentence
    needed, free = space_needed(frames, len(jobs), count), _free_bytes(folder)
    if free is not None and free < needed:
        raise OSError(tr("not enough free space in the temporary folder ({0} MB needed, {1} MB free)").format(
            -(-needed // 2 ** 20), free // 2 ** 20))
    fractions = [0.0] * len(jobs)
    shown = [-1]                     # the last whole percent reported: the window hears each one once
    lock = threading.Lock()
    stop = threading.Event()

    def check() -> None:
        if stop.is_set():
            raise RenderCancelled()
        if cancel is not None:
            try:
                cancel()
            except BaseException:
                stop.set()
                raise

    def report(i: int, fraction: float) -> None:
        with lock:
            fractions[i] = max(fractions[i], float(fraction))
            total = sum(fractions) / len(fractions)
            percent = int(min(0.99, total) * 100)
            if percent == shown[0]:
                return               # Rubber Band reports many times a second for every stem
            shown[0] = percent
        if progress is not None:
            try:
                progress(min(0.99, total))
            except Exception:  # noqa: BLE001 (a progress display never stops a render)
                pass

    def one(i: int) -> str:
        _row, source, target, formant = jobs[i]
        try:
            check()
            return render(source, target, samplerate, frames, semitones, formant, cancel=check,
                          progress=lambda f, i=i: report(i, f))
        except BaseException:
            stop.set()      # the others stop now, not when their turn comes to be asked how they ended
            raise

    done: list[str] = []
    try:
        with ThreadPoolExecutor(count, thread_name_prefix="uvr6-practice") as pool:
            futures = [pool.submit(one, i) for i in range(len(jobs))]
            error: BaseException | None = None       # the first real failure (a full disk, Rubber Band)
            cancelled: BaseException | None = None
            for future in futures:
                try:
                    done.append(future.result())
                except RenderCancelled as e:
                    stop.set()
                    cancelled = cancelled or e
                except BaseException as e:  # noqa: BLE001 (the first failure stops the others)
                    stop.set()
                    error = error or e
            if error is not None or cancelled is not None:
                raise error if error is not None else cancelled
    except BaseException:
        for _row, _source, target, _formant in jobs:
            for path in (target, target + ".part"):
                try:
                    os.unlink(path)
                except OSError:
                    pass
        raise
    for row, _source, target, _formant in jobs:
        stem_file, partner_file = result.files.get(row, ("", ""))
        if target.endswith("_partner.wav"):
            partner_file = target
        else:
            stem_file = target
        result.files[row] = (stem_file, partner_file)
    if progress is not None:
        progress(1.0)
    return result


# --------------------------------------------------------------------------------------------- the session's files
def session_folder(root: str | None = None) -> str:
    """``<temp>/UVR6_Practice/<process id>``: this session's rendered keys."""
    return os.path.join(root or tempfile.gettempdir(), FOLDER_NAME, str(os.getpid()))


def _process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, int(pid))     # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong(0)
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == 259                               # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)        # signal 0 only asks (POSIX)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def sweep_stale(root: str | None = None, now: float | None = None, alive=_process_alive) -> list[str]:
    """Remove the folders other sessions left behind: their process is gone, or they are older than
    ``STALE_SECONDS``. This session's folder stays. The folders removed."""
    base = os.path.join(root or tempfile.gettempdir(), FOLDER_NAME)
    removed: list[str] = []
    if not os.path.isdir(base):
        return removed
    now = time.time() if now is None else now
    mine = str(os.getpid())
    for name in os.listdir(base):
        path = os.path.join(base, name)
        if name == mine or not os.path.isdir(path):
            continue
        try:
            old = now - os.path.getmtime(path) > STALE_SECONDS
        except OSError:
            continue
        if old or not name.isdigit() or not alive(int(name)):
            shutil.rmtree(path, ignore_errors=True)
            if not os.path.exists(path):
                removed.append(path)
    return removed


class RenderCache:
    """The rendered keys of the session, ``KEYS_KEPT`` per track, the oldest dropped (and its files
    deleted) when a new one comes. ``clear`` deletes everything (the window closes)."""

    def __init__(self, folder: str, kept: int = KEYS_KEPT, tracks: int = TRACKS_KEPT):
        self.folder = folder
        self.kept = max(1, int(kept))
        self.tracks = max(1, int(tracks))
        self._keys: OrderedDict[tuple, OrderedDict[int, RenderedKey]] = OrderedDict()     # the track used last is last

    def get(self, track: tuple, semitones: int) -> RenderedKey | None:
        keys = self._keys.get(tuple(track))
        found = keys.get(int(semitones)) if keys else None
        if found is None:
            return None
        if not found.complete():         # a file went missing (a cleaner, a full disk): render again
            keys.pop(int(semitones), None)
            self._delete(found)
            return None
        keys.move_to_end(int(semitones))
        self._keys.move_to_end(tuple(track))
        return found

    def put(self, rendered: RenderedKey) -> None:
        track = tuple(rendered.track)
        keys = self._keys.setdefault(track, OrderedDict())
        self._keys.move_to_end(track)
        old = keys.pop(rendered.semitones, None)
        if old is not None and old is not rendered:
            self._delete(old)
        keys[rendered.semitones] = rendered
        while len(keys) > self.kept:
            _semitones, dropped = keys.popitem(last=False)
            self._delete(dropped)
        # a run of many songs, each one practiced in another key, would otherwise fill the temporary
        # drive song by song (about 300 MB a key): only the tracks used last keep their keys. The
        # track on screen is always the one used last, so what plays is never among those dropped.
        while len(self._keys) > self.tracks:
            _track, dropped_keys = self._keys.popitem(last=False)
            for dropped in dropped_keys.values():
                self._delete(dropped)

    def keys_of(self, track: tuple) -> list[int]:
        return list(self._keys.get(tuple(track), {}).keys())

    def in_use(self) -> set[str]:
        return {p for keys in self._keys.values() for r in keys.values() for p in r.paths()}

    @staticmethod
    def _delete(rendered: RenderedKey) -> None:
        for path in rendered.paths():
            try:
                os.unlink(path)
            except OSError:
                pass

    def clear(self) -> None:
        for keys in self._keys.values():
            for rendered in keys.values():
                self._delete(rendered)
        self._keys = OrderedDict()
        shutil.rmtree(self.folder, ignore_errors=True)


# --------------------------------------------------------------------------------------------- the key
def detect_track_key(source_path: str, stem_paths: list[tuple[str, str]], cancel=None) -> KT.KeyEstimate | None:
    """The key of a song: from the song itself when it is still on disk, otherwise from its stems
    that are not drums added together (drums and a bare vocal mislead the detector). ``stem_paths``
    is (path, stem name). None when no key is found (silence, noise, too short)."""
    from uvr6.audio.io import load_audio

    if source_path and os.path.isfile(source_path):
        try:
            return KT.analyze_file(source_path, want_key=True, want_tempo=False, cancel=cancel).key
        except Exception as e:  # noqa: BLE001 (the stems are tried next)
            if isinstance(e, RenderCancelled):
                raise
            log.info("practice: no key from the song %s (%s), trying the stems", source_path, e)
    total: np.ndarray | None = None
    for path, name in stem_paths:
        if is_drum_stem(name) or not os.path.isfile(path):
            continue
        try:
            y, _sr = load_audio(path, sr=KT.ANALYSIS_RATE, mono=True)
        except Exception as e:  # noqa: BLE001 (one stem that cannot be read does not hide the others)
            log.info("practice: the key is found without %s (%s)", path, e)
            continue
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        if cancel is not None:
            cancel()
        if total is None:
            total = y.copy()
        else:
            if y.shape[0] > total.shape[0]:
                y, total = total, y
            total[:y.shape[0]] += y
    if total is None:
        return None
    try:
        return KT.analyze_array(total, KT.ANALYSIS_RATE, want_key=True, want_tempo=False, cancel=cancel).key
    except Exception as e:  # noqa: BLE001 (a key that cannot be found is said, never raised)
        if isinstance(e, RenderCancelled):
            raise
        log.info("practice: no key from the stems (%s)", e)
        return None


# --------------------------------------------------------------------------------------------- the Qt side
try:
    from PySide6.QtCore import QObject, Signal
except ImportError:  # pragma: no cover (the window always has Qt)
    QObject = object      # type: ignore[assignment,misc]
    Signal = None         # type: ignore[assignment]


class PracticeRenderer(QObject):
    """One render at a time for the window. ``request`` returns a kept key at once, or starts a
    render and returns None: ``ready(RenderedKey)``, ``failed(str)`` or nothing (it was dropped)
    follows. A newer ``request`` or ``cancel`` drops the running one (its processes are killed, its
    files removed). ``progress(float)`` is across all the stems of the key."""

    progress = Signal(float)
    ready = Signal(object)
    failed = Signal(str)
    _progress_from_thread = Signal(int, float)

    def __init__(self, parent=None, folder: str | None = None, render=render_key):
        super().__init__(parent)
        self.folder = folder or session_folder()
        self.cache = RenderCache(self.folder)
        self._render = render
        self._serial = 0
        self._running: tuple | None = None     # (track, semitones) of the render that counts
        self._stop: threading.Event | None = None
        self._workers: list = []
        self._progress_from_thread.connect(self._on_thread_progress)

    @staticmethod
    def available() -> bool:
        from uvr6.audio import pyrb

        return pyrb.rubberband_available()

    def is_rendering(self) -> bool:
        return self._running is not None

    def pending(self) -> tuple | None:
        """(track, semitones) being rendered, or None."""
        return self._running

    def request(self, track: tuple, stems: list[StemSpec], semitones: int, samplerate: int,
                frames: int) -> RenderedKey | None:
        from uvr6.ui.workers import FunctionWorker

        semitones = clamp_semitones(semitones)
        if self._running == (tuple(track), semitones):
            return None     # this very key is on its way (the value went away and came back): it is not started over
        self.cancel()
        kept = self.cache.get(track, semitones)
        if kept is not None:
            return kept
        self._serial += 1
        serial = self._serial
        stop = threading.Event()
        self._stop = stop
        self._running = (tuple(track), semitones)

        def cancel() -> None:
            if stop.is_set():
                raise RenderCancelled()

        def work():
            return self._render(stems, semitones, samplerate, frames, self.folder, track=tuple(track), cancel=cancel,
                                progress=lambda f: self._progress_from_thread.emit(serial, float(f)))

        # no parent: the thread must never belong to an object that can go before it ends (a QThread
        # deleted while it finishes aborts the whole program). FunctionWorker keeps itself alive while
        # it runs and deletes itself after, and shutdown detaches one that is still finishing.
        worker = FunctionWorker(work, None, on_done=lambda r: self._on_done(serial, r),
                                on_fail=lambda message: self._on_fail(serial, message))
        self._workers.append(worker)
        worker.finished.connect(self._reap)
        worker.start()
        return None

    def cancel(self) -> None:
        """Drop the running render (if any). It ends on its own thread, its files removed."""
        if self._stop is not None:
            self._stop.set()
        self._stop = None
        self._running = None
        self._serial += 1

    def shutdown(self, wait_ms: int = 10000) -> None:
        """The window closes: stop the render, wait for its thread, delete every file of the session."""
        from uvr6.ui.workers import still_running

        self.cancel()
        for worker in list(self._workers):
            if still_running(worker):
                worker.wait(wait_ms)
            if still_running(worker):
                worker.detach()      # its answer is dropped, it deletes itself when it ends
        self._workers = []
        self.cache.clear()

    def _reap(self) -> None:
        from uvr6.ui.workers import still_running

        self._workers = [w for w in self._workers if still_running(w)]

    def _on_thread_progress(self, serial: int, fraction: float) -> None:
        if serial == self._serial and self._running is not None:
            self.progress.emit(fraction)

    def _on_done(self, serial: int, rendered: RenderedKey) -> None:
        if serial != self._serial or self._running is None:
            RenderCache._delete(rendered)       # dropped while it finished: nobody will play it
            return
        self._running = None
        self._stop = None
        self.cache.put(rendered)
        self.ready.emit(rendered)

    def _on_fail(self, serial: int, message: str) -> None:
        if serial != self._serial or self._running is None:
            return      # a dropped render that stopped: not an error
        self._running = None
        self._stop = None
        # the worker says "RuntimeError: Rubber Band failed": the status line says the sentence only.
        # An error with no sentence of its own ("MemoryError: ") keeps its name, so the line is never
        # left without a reason.
        text = re.sub(r"^[A-Za-z_][A-Za-z0-9_.]*(Error|Exception): ?", "", str(message)).strip()
        self.failed.emit(text or str(message).strip().rstrip(":").strip() or "?")
