"""Signalsmith Stretch as a second engine beside Rubber Band, chosen per tool.

The engine is Signalsmith Stretch 1.4.0 (MIT, Geraint Luff, Signalsmith Audio Ltd), built from the
official source into a small command line program of UVR's own (``tools/signalsmith``). UVR starts it
the way it starts Rubber Band: a temporary file in, a temporary file out, Stop kills the process.
Both channels go through in one pass, in float, so the stereo picture holds and nothing clips.

Rubber Band is the default of every tool. When the program is not there or does not start (a build
that does not include it), the tool uses Rubber Band and the console says so.

Compared with Rubber Band, Signalsmith is cleaner on the whole mix, on vocals, on bass and on the
rest, and worse on drum hits when the music gets faster. So Stem-aware keeps the drums on Rubber Band
(``uvr6.audio.stem_aware``).
"""
from __future__ import annotations

import os
import subprocess
import tempfile

import numpy as np

from uvr6.platform import find_binary, subprocess_no_window_flags
from uvr6.translate import tr_noop

RUBBER_BAND = "Rubber Band"
SIGNALSMITH = "Signalsmith"
ENGINES = (RUBBER_BAND, SIGNALSMITH)
BINARY = "signalsmith_stretch"
# the Engine key of each tool that has one (the Time Stretch & Pitch page), by its key prefix
ENGINE_KEYS = {"time_stretch_": "time_stretch_engine", "pitch_": "pitch_engine", "automashup_": "automashup_engine"}

FELL_BACK_TEXT = tr_noop("Signalsmith could not be started on this computer. Rubber Band was used instead.")
MIN_SECONDS = 1.0       # shorter audio is padded with silence for the render: the stretcher needs a run-in

_WORKS: dict[str, bool] = {}


def find() -> str | None:
    return find_binary(BINARY)


def available() -> bool:
    """Whether the Signalsmith program is there and starts (asked once for each path)."""
    binary = find()
    if not binary:
        return False
    if binary not in _WORKS:
        try:
            done = subprocess.run([binary, "--version"], capture_output=True, text=True, errors="replace", timeout=20,
                                  creationflags=subprocess_no_window_flags())
            _WORKS[binary] = done.returncode == 0 and "Signalsmith" in (done.stdout or "")
        except (OSError, subprocess.SubprocessError):
            _WORKS[binary] = False
    return _WORKS[binary]


def chosen(settings, key: str) -> bool:
    """Whether the Engine setting ``key`` says Signalsmith (any other value is Rubber Band)."""
    try:
        value = settings.get(key) if hasattr(settings, "get") else getattr(settings, key, None)
    except (KeyError, AttributeError):
        value = None
    return value == SIGNALSMITH


def use(settings, key: str, say=None) -> bool:
    """Whether a tool renders with Signalsmith now: its Engine says so and the program starts.
    ``say(text)`` gets the English line for the console when it was chosen and cannot be used."""
    if not chosen(settings, key):
        return False
    if available():
        return True
    if say is not None:
        say(FELL_BACK_TEXT)
    return False


def render(y: np.ndarray, sr: int, *, time_ratio: float | None = None, tempo: tuple[float, float] | None = None,
           semitones: float = 0.0, cheaper: bool = False, formant: bool = False, progress=None, cancel=None) -> np.ndarray:
    """One Signalsmith render of ``y`` (frames, channels): the length and the pitch change together.

    ``time_ratio`` is how many times longer the result is, ``tempo`` (from BPM, to BPM) the same as a
    pair, ``semitones`` the pitch change. ``cheaper`` is the library's quicker preset (Faster),
    ``formant`` keeps the formants in place when the pitch moves. ``cancel()`` is called every tenth
    of a second and may raise to stop (the process is killed, the temporary files removed). Returns
    exactly round(frames * ratio) frames of float32 at the input's level."""
    from uvr6.audio import pyrb

    binary = find()
    if not binary:
        raise RuntimeError("The Signalsmith program was not found.")
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        y = y[:, None]
    ratio = 1.0
    if tempo is not None and tempo[0] > 0 and tempo[1] > 0:
        ratio = float(tempo[0]) / float(tempo[1])
    elif time_ratio is not None:
        ratio = float(time_ratio)
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError(f"Signalsmith cannot stretch by {ratio}")
    semitones = float(semitones) if np.isfinite(semitones) else 0.0
    frames, channels = y.shape
    wanted = int(round(frames * ratio))
    if abs(ratio - 1.0) <= 1e-9 and abs(semitones) <= 1e-9:
        return y.copy()
    if frames == 0 or wanted == 0:
        return np.zeros((wanted, channels), dtype=np.float32)
    if not np.isfinite(y).all():
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    # a run-in for short audio: silence after it, cut off again below
    floor = int(MIN_SECONDS * sr * max(1.0, 1.0 / ratio))
    padded = y if frames >= floor else np.concatenate([y, np.zeros((floor - frames, channels), dtype=np.float32)])

    folder = pyrb._rb_temp_dir()
    fd, infile = tempfile.mkstemp(dir=folder, suffix=".f32", prefix="uvr6_ss_in_")
    os.close(fd)
    fd, outfile = tempfile.mkstemp(dir=folder, suffix=".f32", prefix="uvr6_ss_out_")
    os.close(fd)
    process = None
    try:
        np.ascontiguousarray(padded).tofile(infile)
        arguments = [binary, infile, outfile, str(channels), str(int(sr)), f"{ratio:.12g}", f"{semitones:.6g}"]
        if cheaper:
            arguments.append("--cheaper")
        if formant and abs(semitones) > 1e-9:
            arguments.append("--formant")
        try:
            process = subprocess.Popen(arguments, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                                       errors="replace", creationflags=subprocess_no_window_flags())
        except OSError as exc:
            raise RuntimeError("The Signalsmith program could not be started.") from exc
        tail: list[str] = []
        for line in pyrb._lines_while_watching(process, cancel):
            text = line.strip()
            if not text:
                continue
            found = pyrb._PERCENT.fullmatch(text)
            if found:
                if progress is not None:
                    progress(min(0.99, int(found.group(1)) / 100.0))
            else:
                tail = (tail + [text])[-6:]
        code = process.wait()
        if code != 0:
            detail = " ".join(tail).strip()
            raise RuntimeError(f"Signalsmith failed (exit code {code}){': ' + detail if detail else ''}")
        out = np.fromfile(outfile, dtype=np.float32)
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        for f in (infile, outfile):
            try:
                os.unlink(f)
            except OSError:
                pass
    if out.size % channels:
        raise RuntimeError("Signalsmith wrote a file that is not whole.")
    out = out.reshape(-1, channels)
    done = np.zeros((wanted, channels), dtype=np.float32)
    k = min(wanted, len(out))
    done[:k] = out[:k]
    if progress is not None:
        progress(1.0)
    return done


__all__ = ["RUBBER_BAND", "SIGNALSMITH", "ENGINES", "ENGINE_KEYS", "FELL_BACK_TEXT", "find", "available", "chosen", "use",
           "render"]
