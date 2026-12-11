"""Rubber Band command line wrapper (UVR5 lib_v5/pyrb.py).

UVR5 used the pyrubberband package on Windows and its own copy elsewhere.
Both shell out to the rubberband CLI. UVR6 keeps one wrapper and finds the
binary through uvr6.platform (bundled next to the app, or on PATH).

``time_stretch`` and ``pitch_shift`` are UVR5's calls, kept as they were
(a 16 bit temporary file per channel, no progress). With the Rubber Band
UVR5 shipped (1.9.2) they produce the files UVR5 produced. The tree ships
4.0.0, whose R2 engine gives different samples for the
same options, and which is told to keep the level of
its input as 1.9.2 did (``legacy_arguments``). ``render`` is the
path for the Key & Tempo Match tool: one render of the whole (multi
channel) file with a tempo and a pitch change together, float temporary
files so nothing is quantised or clipped on the way in, the audio scaled
down by a power of two before the render and back up after it (an exact
operation in floating point) so the CLI never clips its output or restarts
with a lower gain, Rubber Band's own progress read as it goes, and a stop
that kills the process.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import soundfile as sf

from uvr6.platform import find_rubberband, subprocess_no_window_flags
from uvr6.translate import tr_noop

__all__ = ["time_stretch", "pitch_shift", "render", "rubberband_available", "supports_option", "rubberband_version",
           "legacy_arguments", "watched", "RubberBandOptions", "DEFAULT_OPTIONS", "option_arguments", "option_state"]

MISSING_TEXT = ("Rubber Band was not found. Time Stretch and Change Pitch need the rubberband "
                "command line tool next to the application or on the system PATH.")
_PERCENT = re.compile(r"(\d{1,3})%")
_PASS = re.compile(r"Pass\s+(\d+)")
BELOW_NORMAL_PRIORITY = 0x00004000     # Windows BELOW_NORMAL_PRIORITY_CLASS (render(low_priority=True))


def rubberband_available() -> bool:
    return find_rubberband() is not None


def _short_path(path: str) -> str:
    """The 8.3 short form of an existing folder on Windows, "" when there is none."""
    if os.name != "nt":
        return ""
    try:
        import ctypes

        buffer = ctypes.create_unicode_buffer(32768)
        got = ctypes.windll.kernel32.GetShortPathNameW(str(path), buffer, len(buffer))
        return buffer.value if 0 < got < len(buffer) else ""
    except Exception:  # noqa: BLE001 (no short name: the caller falls back)
        return ""


def _rb_temp_dir() -> str:
    """The folder for Rubber Band's temporary files. The Windows build of the tool reads its file
    names in the system's ANSI code page, so a temporary folder under a user name in Cyrillic or
    Chinese letters makes every render fail with exit code 1 (a folder named with a Latin accent
    works on a Western code page). Such a folder is handed over
    by its 8.3 short name, which is plain ASCII, or, where short names are switched off, a UVR folder
    under the Public user folder. The samples are the same either way."""
    folder = tempfile.gettempdir()
    if os.name != "nt" or folder.isascii():
        return folder
    short = _short_path(folder)
    if short and short.isascii():
        return short
    public = os.environ.get("PUBLIC", "")
    if public and public.isascii():
        fallback = os.path.join(public, "UVR6_temp")
        try:
            os.makedirs(fallback, exist_ok=True)
            return fallback
        except OSError:
            pass
    return folder


_HELP_TEXTS: dict[str, str] = {}


def _help_text(binary: str) -> str:
    """The binary's full help, to know which options this version has (R3 came with 3.0). Kept once
    it was read. A failed read (a virus scan holding the file past the timeout on first use) is not
    kept, so the next call asks again instead of losing --fast, --ignore-clipping and Fine until UVR
    restarts."""
    known = _HELP_TEXTS.get(binary)
    if known:
        return known
    try:
        done = subprocess.run([binary, "--full-help"], capture_output=True, text=True, timeout=20,
                              creationflags=subprocess_no_window_flags())
        text = (done.stdout or "") + (done.stderr or "")
    except (OSError, subprocess.SubprocessError):
        return ""
    if text.strip():
        _HELP_TEXTS[binary] = text
    return text


def supports_option(option: str) -> bool:
    """Whether the installed Rubber Band understands ``option`` (``--fine``, ``--formant``...)."""
    binary = find_rubberband()
    return bool(binary) and option in _help_text(binary)


def rubberband_version() -> str:
    binary = find_rubberband()
    if not binary:
        return ""
    try:
        done = subprocess.run([binary, "-V"], capture_output=True, text=True, timeout=20,
                              creationflags=subprocess_no_window_flags())
        return (done.stdout or done.stderr or "").strip().splitlines()[0] if (done.stdout or done.stderr) else ""
    except (OSError, subprocess.SubprocessError, IndexError):
        return ""


def legacy_arguments() -> list[str]:
    """The options that make a newer Rubber Band behave, for UVR5's two calls, as the 1.9.2 UVR5
    shipped did. Each is passed only when the installed version knows it (1.9.2 stops on an unknown
    option).

    ``--fast`` names the R2 engine. A 4.x binary picks its engine from its own file name (R2 as
    ``rubberband``, R3 as ``rubberband-r3``), so without the option a renamed binary would change
    the sound.

    ``--ignore-clipping``: since 3.0 the tool renders again with a lower gain whenever its output
    clips. UVR5's calls render each channel in a process of its own, so each channel would get its
    own gain: a loud master comes out quieter, its stereo balance moves, and each restart doubles
    the render time. With the option the level is the input's, as it is with 1.9.2."""
    return [option for option in ("--fast", "--ignore-clipping") if supports_option(option)]


# --- the Rubber Band options (every option of the command line tool is available in UVR6) ---------
# One object holds every choice, and every Rubber Band tool (Time Stretch, Change Pitch, Key & Tempo
# Match, AutoMashup) hands it to the wrapper. Its defaults add nothing to the command line, so a run
# with them is byte for byte the legacy command (legacy_arguments) and gives its samples.
ENGINE_FASTER = "Faster"           # R2, --fast (the default)
ENGINE_FINER = "Finer"             # R3, --fine (needs Rubber Band 3.0 or newer)
ENGINES = (ENGINE_FASTER, ENGINE_FINER)
WINDOW_STANDARD, WINDOW_LONG, WINDOW_SHORT = "Standard", "Long", "Short"
WINDOWS = (WINDOW_STANDARD, WINDOW_LONG, WINDOW_SHORT)
DETECTOR_COMPOUND, DETECTOR_PERCUSSIVE, DETECTOR_SOFT = "Compound", "Percussive", "Soft"
DETECTORS = (DETECTOR_COMPOUND, DETECTOR_PERCUSSIVE, DETECTOR_SOFT)
TRANSIENTS_ON, TRANSIENTS_OFF, TRANSIENTS_BAND = "On", "Off", "Band-limited"
TRANSIENT_MODES = (TRANSIENTS_ON, TRANSIENTS_OFF, TRANSIENTS_BAND)
CRISPNESS_DEFAULT, CRISPNESS_MIN, CRISPNESS_MAX = 5, 0, 6

# each option field and the flag it needs from the binary (None: no flag of its own)
OPTION_FLAGS = {
    "engine": "--fine", "crispness": "--crisp", "window": "--window-long", "detector": "--detector-perc",
    "transients": "--no-transients", "lamination": "--no-lamination", "smoothing": "--smoothing",
    "formant": "--formant", "centre_focus": "--centre-focus", "ignore_clipping": "--ignore-clipping",
}
# the fields that only act with the R2 engine (the CLI's own "(2)" marks and the crispness note).
# Window is R2 only for Long: Short also acts with R3 (its draft mode).
R2_ONLY = ("crispness", "detector", "transients", "lamination", "smoothing")
# the fields a crispness other than 5 sets by itself (the CLI's crispness table): they are left to it
SET_BY_CRISPNESS = ("window", "detector", "transients", "lamination")


@dataclass(frozen=True)
class RubberBandOptions:
    engine: str = ENGINE_FASTER
    crispness: int = CRISPNESS_DEFAULT
    window: str = WINDOW_STANDARD
    detector: str = DETECTOR_COMPOUND
    transients: str = TRANSIENTS_ON
    lamination: bool = True
    smoothing: bool = False
    formant: bool = False
    centre_focus: bool = False
    ignore_clipping: bool = True

    @property
    def finer(self) -> bool:
        return self.engine == ENGINE_FINER

    @classmethod
    def from_settings(cls, settings, prefix: str, engine: str = ENGINE_FASTER, formant: bool = False) -> "RubberBandOptions":
        """One tool's Rubber Band options: its own tuning keys ("<prefix><option>", such as
        "time_stretch_crispness", uvr6.settings.schema.RB_TOOL_OPTIONS) with its engine and formant choice.
        A key the tool does not have (Centre Focus of Time Stretch) or a value that is none of the choices
        reads the default. The tools never share these settings."""
        def get(key, default):
            # a settings object without the key (an older one, a stand in) reads the default, never False
            try:
                value = settings.get(key) if hasattr(settings, "get") else getattr(settings, key, None)
            except (KeyError, AttributeError):
                value = None
            return default if value is None else value

        def pick(key, choices, default):
            value = get(key, default)
            return value if value in choices else default

        try:
            crisp = int(get(prefix + "crispness", CRISPNESS_DEFAULT))
        except (TypeError, ValueError):
            crisp = CRISPNESS_DEFAULT
        return cls(
            engine=engine if engine in ENGINES else ENGINE_FASTER,
            crispness=min(CRISPNESS_MAX, max(CRISPNESS_MIN, crisp)),
            window=pick(prefix + "window", WINDOWS, WINDOW_STANDARD),
            detector=pick(prefix + "detector", DETECTORS, DETECTOR_COMPOUND),
            transients=pick(prefix + "transients", TRANSIENT_MODES, TRANSIENTS_ON),
            lamination=bool(get(prefix + "lamination", True)),
            smoothing=bool(get(prefix + "smoothing", False)),
            formant=bool(formant),
            centre_focus=bool(get(prefix + "centre_focus", False)),
            ignore_clipping=bool(get(prefix + "ignore_clipping", True)),
        )


DEFAULT_OPTIONS = RubberBandOptions()


def option_state(options: RubberBandOptions, field_name: str, supported=None) -> str:
    """Why the control of ``field_name`` does nothing right now, or "" when it acts. ``supported``
    is ``supports_option`` (a stand in in the tests). The reasons, in the order they are checked:
    the installed Rubber Band lacks the option, Finer ignores it (an R2 only option), or Crispness
    already sets it. The texts are English sources, shown through tr()."""
    supported = supported or supports_option
    flag = OPTION_FLAGS.get(field_name)
    if field_name == "engine":
        return "" if supported("--fine") else MISSING_OPTION_TEXT
    if flag and not supported(flag):
        return MISSING_OPTION_TEXT
    if options.finer and (field_name in R2_ONLY or (field_name == "window" and options.window == WINDOW_LONG)):
        return FINER_IGNORES_TEXT
    if (not options.finer and field_name in SET_BY_CRISPNESS and options.crispness != CRISPNESS_DEFAULT):
        return CRISPNESS_SETS_TEXT
    return ""


MISSING_OPTION_TEXT = tr_noop("The Rubber Band installed on this computer is too old for this option.")
FINER_IGNORES_TEXT = tr_noop("Finer doesn't use this option. It works with Faster only.")
CRISPNESS_SETS_TEXT = tr_noop("Crispness sets this option. Set Crispness to 5 to choose it here.")
ALL_OPTION_FLAGS = ("--fast", "--fine", "--crisp", "--window-long", "--window-short", "--detector-perc", "--detector-soft",
                    "--no-transients", "--bl-transients", "--no-lamination", "--smoothing", "--formant",
                    "--centre-focus", "--ignore-clipping")


def support_known() -> bool:
    """Whether the installed binary's help was read already (``supports_option`` then answers
    without starting it). No binary at all counts as known: there is nothing to read."""
    binary = find_rubberband()
    return not binary or binary in _HELP_TEXTS


def supports_option_cached(option: str) -> bool:
    """``supports_option`` that never starts the binary, for the window's thread: True while the
    help has not been read yet, or when there is no Rubber Band (the window says that once, in its
    own line, instead of graying every option)."""
    binary = find_rubberband()
    if not binary:
        return True
    text = _HELP_TEXTS.get(binary)
    return True if text is None else option in text


def option_arguments(options: RubberBandOptions | None = None, *, clipping: bool = True, supported=None) -> list[str]:
    """The command line options of ``options``, without the binary, the ratio and the files.

    The engine comes first, then --ignore-clipping (only when ``clipping``: UVR5's two calls, whose
    channels render in processes of their own), then the tuning, each only when it differs from
    Rubber Band's own default, is supported by the installed binary and acts with the chosen engine.
    With the defaults this is exactly ``legacy_arguments()``: ``--fast --ignore-clipping``."""
    options = options or DEFAULT_OPTIONS
    supported = supported or supports_option
    args: list[str] = []
    if options.finer and supported("--fine"):
        args.append("--fine")
    elif supported("--fast"):
        args.append("--fast")       # the R2 engine by name, not by the name of the binary (see legacy_arguments)
    finer = options.finer and "--fine" in args
    if clipping and options.ignore_clipping and supported("--ignore-clipping"):
        args.append("--ignore-clipping")
    r2 = not finer
    crisp = options.crispness if r2 else CRISPNESS_DEFAULT
    if crisp != CRISPNESS_DEFAULT and supported("--crisp"):
        args += ["--crisp", str(int(crisp))]
    by_crispness = crisp != CRISPNESS_DEFAULT
    if not by_crispness:
        if options.window == WINDOW_LONG and r2 and supported("--window-long"):
            args.append("--window-long")
        elif options.window == WINDOW_SHORT and supported("--window-short"):
            args.append("--window-short")
        if r2:
            if options.detector == DETECTOR_PERCUSSIVE and supported("--detector-perc"):
                args.append("--detector-perc")
            elif options.detector == DETECTOR_SOFT and supported("--detector-soft"):
                args.append("--detector-soft")
            if options.transients == TRANSIENTS_OFF and supported("--no-transients"):
                args.append("--no-transients")
            elif options.transients == TRANSIENTS_BAND and supported("--bl-transients"):
                args.append("--bl-transients")
            if not options.lamination and supported("--no-lamination"):
                args.append("--no-lamination")
    if r2 and options.smoothing and supported("--smoothing"):
        args.append("--smoothing")
    if options.formant:
        args.append("--formant")    # every Rubber Band has it (1.9.2 too), so it needs no check
    if options.centre_focus and supported("--centre-focus"):
        args.append("--centre-focus")
    return args


# Time Stretch and Change Pitch run UVR5's two calls through spec_utils.augment_array, two channels in
# two threads. ``watched`` hands them the run's Stop and a progress callback for the time they run
# (one job runs at a time). The command line and the files are the same either way, so the samples
# are too: only how the process is waited for differs.
_WATCH = None


@contextmanager
def watched(cancel=None, progress=None):
    """While inside, UVR5's calls (``time_stretch``, ``pitch_shift``) call ``cancel()`` every tenth of
    a second and may be stopped by it (the process is killed, its files removed), and report
    ``progress(fraction)`` from Rubber Band's own progress lines. ``progress`` is called from the
    thread that runs the render."""
    global _WATCH
    previous = _WATCH
    _WATCH = (cancel, progress)
    try:
        yield
    finally:
        _WATCH = previous


def _wait_watched(arguments: list, cancel, progress) -> None:
    """``subprocess.check_call(arguments)`` that polls ``cancel`` and reads the progress percentages
    Rubber Band writes (without ``-q``) to report ``progress``. Raises what ``cancel`` raises, after
    killing the process."""
    import threading

    process = subprocess.Popen(arguments, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                               errors="replace", creationflags=subprocess_no_window_flags())
    state = {"pass": 0}

    def read_progress() -> None:
        assert process.stderr is not None
        for line in process.stderr:
            text = line.strip()
            found = _PASS.search(text)
            if found:
                state["pass"] = max(state["pass"], int(found.group(1)))
                continue
            found = _PERCENT.fullmatch(text)
            if found and progress is not None:
                try:
                    progress(min(0.99, (max(1, state["pass"]) - 1) * 0.5 + min(100, int(found.group(1))) / 200.0))
                except Exception:  # noqa: BLE001 (a progress display is never a reason to stop a render)
                    pass

    reader = threading.Thread(target=read_progress, daemon=True)
    reader.start()
    try:
        while True:
            try:
                code = process.wait(timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                if cancel is not None:
                    cancel()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        reader.join(timeout=5)
    if code != 0:
        raise subprocess.CalledProcessError(code, arguments)


def __rubberband(y, sr, options=None, **kwargs):
    assert sr > 0
    binary = find_rubberband()
    if not binary:
        raise RuntimeError(MISSING_TEXT)

    fd, infile = tempfile.mkstemp(dir=_rb_temp_dir(), suffix=".wav")
    os.close(fd)
    fd, outfile = tempfile.mkstemp(dir=_rb_temp_dir(), suffix=".wav")
    os.close(fd)

    watch = _WATCH
    try:
        # inside the try, so a write that fails (a full temporary drive) still removes both files
        sf.write(infile, y, sr)
        # quiet unless the progress is wanted: -q only silences the console, the render is the same
        # the options (RubberBandOptions): with the defaults exactly legacy_arguments()
        arguments = [binary] + ([] if watch is not None and watch[1] is not None else ["-q"]) + option_arguments(options)
        for key, value in kwargs.items():
            arguments.append(str(key))
            arguments.append(str(value))
        arguments.extend([infile, outfile])
        try:
            if watch is None:
                subprocess.check_call(arguments, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      creationflags=subprocess_no_window_flags())
            else:
                _wait_watched(arguments, *watch)
        except OSError as exc:
            # only the binary failing to start says so: a full temporary drive keeps its own error
            raise RuntimeError("Failed to execute rubberband. Please verify that rubberband-cli is installed.") from exc
        y_out, _ = sf.read(outfile, always_2d=True)
        if y.ndim == 1:
            y_out = np.squeeze(y_out)
    finally:
        for f in (infile, outfile):
            try:
                os.unlink(f)
            except OSError:
                pass
    return y_out


def time_stretch(y, sr, rate, rbargs=None, options=None):
    if rate <= 0:
        raise ValueError("rate must be strictly positive")
    if rate == 1.0:
        return y
    rbargs = dict(rbargs or {})
    rbargs.setdefault("--tempo", rate)
    return __rubberband(y, sr, options, **rbargs)


def pitch_shift(y, sr, n_steps, rbargs=None, options=None):
    if n_steps == 0:
        return y
    rbargs = dict(rbargs or {})
    rbargs.setdefault("--pitch", n_steps)
    return __rubberband(y, sr, options, **rbargs)


# --- the Key & Tempo Match render --------------------------------------------------------------
def headroom_scale(peak: float, target: float = 0.5) -> float:
    """The power of two that brings ``peak`` to ``target`` or below (1.0 when it already is): scaling
    by it and back is exact in floating point, so the render's level is untouched."""
    scale = 1.0
    while peak * scale > target and scale > 2.0 ** -40:
        scale *= 0.5
    return scale


def render_arguments(*, tempo: tuple[float, float] | None = None, time_ratio: float | None = None,
                     semitones: float = 0.0, formant: bool = False, fine: bool = False, centre_focus: bool = False,
                     quiet: bool = False, options: RubberBandOptions | None = None) -> list[str]:
    """The CLI options (without the binary and the files) for one render.

    ``tempo`` is (from BPM, to BPM): Rubber Band's own ``--tempo from:to``, which keeps the
    arithmetic exact; ``time_ratio`` is the plain duration multiple; ``semitones`` the pitch
    change. Options the installed version lacks are dropped (``--fine`` needs 3.0).

    ``options`` (RubberBandOptions) replaces ``fine``, ``formant`` and ``centre_focus`` when given.
    Without it they make the options object.
    ``--ignore-clipping`` is never passed here: this render scales the audio so it never clips."""
    if options is None:
        options = RubberBandOptions(engine=ENGINE_FINER if fine else ENGINE_FASTER, formant=bool(formant),
                                    centre_focus=bool(centre_focus))
    args: list[str] = []
    if quiet:
        args.append("-q")
    args += option_arguments(options, clipping=False)
    if tempo is not None and tempo[0] > 0 and tempo[1] > 0 and abs(tempo[0] - tempo[1]) > 1e-9:
        args += ["--tempo", f"{tempo[0]:.6g}:{tempo[1]:.6g}"]
    elif time_ratio is not None and abs(time_ratio - 1.0) > 1e-9:
        args += ["--time", f"{time_ratio:.9g}"]
    if abs(semitones) > 1e-9:
        args += ["--pitch", f"{semitones:.6g}"]
    return args


def _lines_while_watching(process, cancel):
    """Rubber Band's stderr lines, read by a helper thread, while ``cancel()`` is called every tenth
    of a second on this thread, so a Stop never waits for the next line (which can take seconds
    while Rubber Band writes its file or is starved of the processor). When
    ``cancel()`` raises, the process is killed and the exception goes on. The lines (and so the
    progress) still reach the caller on its own thread."""
    import queue
    import threading

    lines: queue.Queue = queue.Queue()
    done = object()

    def read() -> None:
        assert process.stderr is not None
        try:
            for line in process.stderr:
                lines.put(line)
        finally:
            lines.put(done)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        while True:
            if cancel is not None:
                cancel()
            try:
                line = lines.get(timeout=0.1)
            except queue.Empty:
                continue
            if line is done:
                break
            yield line
        if cancel is not None:
            cancel()
    except BaseException:
        if process.poll() is None:
            process.kill()
            process.wait()
        raise
    finally:
        reader.join(timeout=5)


def render(y: np.ndarray, sr: int, *, tempo: tuple[float, float] | None = None, time_ratio: float | None = None,
           semitones: float = 0.0, formant: bool = False, fine: bool = False, centre_focus: bool = False,
           progress=None, cancel=None, low_priority: bool = False,
           options: RubberBandOptions | None = None) -> np.ndarray:
    """One Rubber Band render of ``y`` (frames, channels): the tempo and pitch change together.

    ``progress(fraction)`` follows Rubber Band's two passes (study, then process); ``cancel()``
    is called every tenth of a second and may raise to stop the render (the process is
    killed, the temporary files removed). Returns (frames, channels) float32 at the input's
    level: a track above 0 dBFS comes back above 0 dBFS."""
    binary = find_rubberband()
    if not binary:
        raise RuntimeError(MISSING_TEXT)
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        y = y[:, None]
    options = render_arguments(tempo=tempo, time_ratio=time_ratio, semitones=semitones, formant=formant, fine=fine,
                               centre_focus=centre_focus, options=options)
    if not any(o in ("--tempo", "--time", "--pitch") for o in options):
        return y.copy()        # nothing to do: Rubber Band itself refuses a render without a ratio
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    scale = headroom_scale(peak)

    fd, infile = tempfile.mkstemp(dir=_rb_temp_dir(), suffix=".wav", prefix="uvr6_rb_in_")
    os.close(fd)
    fd, outfile = tempfile.mkstemp(dir=_rb_temp_dir(), suffix=".wav", prefix="uvr6_rb_out_")
    os.close(fd)
    process = None
    try:
        sf.write(infile, y * np.float32(scale) if scale != 1.0 else y, int(sr), subtype="FLOAT")
        arguments = [binary, *options, infile, outfile]
        # low_priority (Practice mode's renders while the song plays): below normal on Windows, so the
        # render never takes the processor from the audio thread. The samples are the same.
        lower = BELOW_NORMAL_PRIORITY if low_priority and os.name == "nt" else 0
        try:
            process = subprocess.Popen(arguments, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                                       errors="replace", creationflags=subprocess_no_window_flags() | lower)
        except OSError as exc:
            # only a binary that cannot be started is a missing Rubber Band: a full temporary drive
            # (the write above, the read below) keeps its own error
            raise RuntimeError("Failed to execute rubberband. Please verify that rubberband-cli is installed.") from exc
        passes_seen = 0
        last = -1.0
        tail: list[str] = []
        for line in _lines_while_watching(process, cancel):
            text = line.strip()
            if not text:
                continue
            found = _PASS.search(text)
            if found:
                passes_seen = max(passes_seen, int(found.group(1)))
                continue
            found = _PERCENT.fullmatch(text)
            if found and progress is not None:
                pct = min(100, int(found.group(1)))
                pass_index = max(1, passes_seen)
                fraction = (pass_index - 1) * 0.5 + pct / 200.0
                if fraction > last:
                    last = fraction
                    progress(min(0.99, fraction))
            elif not found:
                tail.append(text)
                tail = tail[-6:]
        code = process.wait()
        if code != 0:
            detail = " ".join(tail).strip()
            raise RuntimeError(f"Rubber Band failed (exit code {code}){': ' + detail if detail else ''}")
        out, _ = sf.read(outfile, dtype="float32", always_2d=True)
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        for f in (infile, outfile):
            try:
                os.unlink(f)
            except OSError:
                pass
    if scale != 1.0:
        out *= np.float32(1.0 / scale)
    if progress is not None:
        progress(1.0)
    return out
