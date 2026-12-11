"""A listening copy of a MIDI file the Audio to MIDI tool wrote.

A MIDI file is a score, not sound, so the Finished Results player cannot play it as it is.
This module turns the transcribed notes into a plain piano sound (and simple drum
sounds for the drum notes) and keeps the result as a sound file in the temporary folder, never in
the output folder: what the user asked for is the MIDI file, and this copy is only there so it can
be heard without another program.

Everything here is numpy. Nothing is downloaded and no sound font is needed. A fault while the copy
is made is never a fault of the run: the caller leaves the copy out and the player stays as it was.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import time

import numpy as np

RATE = 44100
FOLDER_NAME = "UVR6 MIDI listening copies"
EXT = ".flac"
MAX_SECONDS = 20 * 60            # a longer file gets no listening copy (memory)
MAX_NOTE_SECONDS = 8.0           # a held note has died away by then
MAX_RENDER_SECONDS = 60.0        # the making of the copy never holds the end of a run longer than this
ORIGIN_NAME = "made from.txt"    # beside the copy: the MIDI file it belongs to
KEEP_DAYS = 3                    # older listening copies are removed when a new one is written
PEAK = 0.7
_RELEASE = 0.08                  # the fade after a note ends, seconds
_ATTACK = 0.004

# General MIDI drum notes
_KICKS = {35, 36}
_SNARES = {37, 38, 39, 40}
_CLOSED_HATS = {42, 44}
_OPEN_HATS = {46}
_TOMS = {41, 43, 45, 47, 48, 50}
_CYMBALS = {49, 51, 52, 53, 55, 57, 59}


def _ends(notes) -> float:
    return max((float(n.offset) for n in notes), default=0.0)


def _piano(pitch: int, seconds: float, rate: int) -> np.ndarray:
    """One piano like note: a few harmonics that die away, the higher the sooner."""
    freq = 440.0 * 2.0 ** ((int(pitch) - 69) / 12.0)
    held = min(max(float(seconds), 0.03), MAX_NOTE_SECONDS)
    count = int((held + _RELEASE) * rate)
    t = np.arange(count, dtype=np.float32) / rate
    wave = np.zeros(count, dtype=np.float32)
    for harmonic, level in ((1, 1.0), (2, 0.45), (3, 0.22), (4, 0.1)):
        f = freq * harmonic
        if f >= rate * 0.45:
            break
        wave += level * np.sin(2.0 * np.pi * f * t) * np.exp(-t * (1.1 + 0.9 * harmonic + freq / 600.0))
    _shape(wave, held, rate)
    return wave


def _shape(wave: np.ndarray, held: float, rate: int) -> None:
    """A short rise at the start and a fade from the note's end, in place: no clicks."""
    rise = min(int(_ATTACK * rate), len(wave))
    if rise > 1:
        wave[:rise] *= np.linspace(0.0, 1.0, rise, dtype=np.float32)
    start = min(int(held * rate), len(wave))
    tail = len(wave) - start
    if tail > 0:
        wave[start:] *= np.linspace(1.0, 0.0, tail, dtype=np.float32)


def _drum(pitch: int, rate: int, rng: np.random.Generator) -> np.ndarray:
    """A simple sound for one drum note: a falling sine for a kick, noise for the rest."""
    pitch = int(pitch)
    if pitch in _KICKS:
        seconds, kind = 0.22, "kick"
    elif pitch in _SNARES:
        seconds, kind = 0.18, "snare"
    elif pitch in _CLOSED_HATS:
        seconds, kind = 0.05, "hat"
    elif pitch in _OPEN_HATS:
        seconds, kind = 0.25, "hat"
    elif pitch in _TOMS:
        seconds, kind = 0.25, "tom"
    elif pitch in _CYMBALS:
        seconds, kind = 0.6, "hat"
    else:
        seconds, kind = 0.06, "hat"
    count = int(seconds * rate)
    t = np.arange(count, dtype=np.float32) / rate
    fade = np.exp(-t * (5.0 / seconds))
    if kind == "kick":
        wave = np.sin(2.0 * np.pi * (48.0 * t + 55.0 * (1.0 - np.exp(-t * 28.0)) / 28.0 * 4.0)) * fade * 1.4
    elif kind == "tom":
        base = 80.0 + 6.0 * (pitch - 41)
        wave = np.sin(2.0 * np.pi * (base * t + base * 0.5 * (1.0 - np.exp(-t * 20.0)) / 20.0)) * fade
    else:
        noise = rng.standard_normal(count).astype(np.float32)
        if kind == "hat":
            noise = np.diff(noise, prepend=noise[:1])          # the low end taken out
            wave = noise * fade * 0.35
        else:
            wave = (noise * 0.5 + np.sin(2.0 * np.pi * 185.0 * t)) * fade * 0.7
    wave = wave.astype(np.float32)
    _shape(wave, max(seconds - 0.01, 0.01), rate)
    return wave


def render(groups, rate: int = RATE, cancel=None, budget: float | None = MAX_RENDER_SECONDS) -> np.ndarray | None:
    """The notes of ``groups`` (the ``(label, notes)`` pairs the tool wrote into the MIDI file) as
    one mono float32 signal. None when there is nothing to hear, the file is too long, or the work
    took longer than ``budget`` seconds (a file with tens of thousands of long notes)."""
    notes = [note for _label, group in groups for note in group]
    notes = [n for n in notes if float(n.onset) >= 0.0 and (n.is_drum or float(n.offset) > float(n.onset))]
    if not notes:
        return None
    seconds = max(_ends(notes), max(float(n.onset) for n in notes)) + 1.0
    if seconds > MAX_SECONDS:
        return None
    out = np.zeros(int(seconds * rate) + 1, dtype=np.float32)
    rng = np.random.default_rng(0)
    started = time.monotonic()
    for index, note in enumerate(notes):
        if index % 200 == 0:
            if cancel is not None:
                cancel.check()
            if budget is not None and time.monotonic() - started > budget:
                return None
        if note.is_drum:
            wave = _drum(note.pitch, rate, rng) * 0.5
        else:
            wave = _piano(note.pitch, float(note.offset) - float(note.onset), rate) * 0.25
        start = int(float(note.onset) * rate)
        end = min(start + len(wave), len(out))
        if end > start:
            out[start:end] += wave[:end - start]
    peak = float(np.max(np.abs(out)))
    if not np.isfinite(peak) or peak <= 0.0:
        return None
    out *= PEAK / peak
    return out


def folder() -> str:
    return os.path.join(tempfile.gettempdir(), FOLDER_NAME)


def preview_path(midi_path: str) -> str:
    """Where the listening copy of the MIDI file ``midi_path`` is kept. The folder is named by the
    file's place, size and time of writing, so two files of one name in two output folders never
    share a copy, and a MIDI file written again gets a new copy (the old one may still be open in
    the player, and is never the one played for the new file). OSError when the file is gone."""
    full = os.path.normcase(os.path.abspath(str(midi_path)))
    info = os.stat(full)
    text = f"{full}|{info.st_size}|{info.st_mtime_ns}"
    key = hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest()[:12]
    base = os.path.splitext(os.path.basename(str(midi_path)))[0]
    return os.path.join(folder(), key, base + EXT)


def preview_for(midi_path: str) -> str | None:
    """The listening copy of ``midi_path`` as it is now, or None."""
    try:
        path = preview_path(midi_path)
        return path if os.path.isfile(path) else None
    except (OSError, ValueError):
        return None


def made_from(copy_path: str) -> str | None:
    """The MIDI file a listening copy belongs to, or None when ``copy_path`` is not one. The
    player uses it so Open Output Folder and its saves go to the user's folder, not to this one."""
    try:
        full = os.path.abspath(str(copy_path))
        home = os.path.abspath(folder())
        if os.path.normcase(os.path.dirname(os.path.dirname(full))) != os.path.normcase(home):
            return None
        with open(os.path.join(os.path.dirname(full), ORIGIN_NAME), encoding="utf-8") as f:
            origin = f.read().strip()
        return origin or None
    except (OSError, ValueError):
        return None


def is_copy(path: str) -> bool:
    """Whether ``path`` lies in the listening copies' folder (a copy is never a stem)."""
    try:
        full = os.path.abspath(str(path))
        return os.path.normcase(os.path.dirname(os.path.dirname(full))) == os.path.normcase(os.path.abspath(folder()))
    except (OSError, ValueError):
        return False


def _forget_old(now: float | None = None) -> None:
    root = folder()
    limit = (now if now is not None else time.time()) - KEEP_DAYS * 86400
    try:
        names = os.listdir(root)
    except OSError:
        return
    for name in names:
        full = os.path.join(root, name)
        try:
            if os.path.isdir(full) and os.path.getmtime(full) < limit:
                shutil.rmtree(full, ignore_errors=True)
        except OSError:
            continue


def write_preview(groups, midi_path: str, cancel=None, rate: int = RATE) -> str | None:
    """Make the listening copy of the MIDI file just written. Returns its path, or None when there
    is nothing to hear. Raises what went wrong: the caller decides that it never fails the run."""
    import soundfile as sf

    signal = render(groups, rate, cancel)
    if signal is None:
        return None
    path = preview_path(midi_path)
    _forget_old()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temp = path + ".part"
    try:
        sf.write(temp, np.stack([signal, signal], axis=1), rate, format="FLAC", subtype="PCM_16")
        os.replace(temp, path)
        with open(os.path.join(os.path.dirname(path), ORIGIN_NAME), "w", encoding="utf-8") as f:
            f.write(os.path.abspath(str(midi_path)))
    except BaseException:
        try:
            os.remove(temp)
        except OSError:
            pass
        raise
    return path


def playable(files) -> list:
    """The files of a run the Finished Results player can play: a MIDI file gives way to its
    listening copy, and is left out when it has none."""
    out = []
    for path in files:
        if str(path).lower().endswith((".mid", ".midi")):
            copy = preview_for(str(path))
            if copy:
                out.append(copy)
        else:
            out.append(path)
    return out
