"""Audio to MIDI: a song or a stem written out as a MIDI file, as an Audio Tool.

The file is loaded at its own rate, mixed to mono and handed to the transcription backend
(MuScriptor: 16 kHz inside, five second pieces, one note list). The notes are written as a
standard MIDI file named ``{base}_(MIDI).mid`` beside the other outputs, one track per instrument.
The model gives no note velocity, so every note has the same one.

Stem-aware separates the song first with the model of the Settings Guide's choice (the shared stem
cache, so a song is separated once a session) and transcribes each stem by itself, each told which
instruments it may hold: the drum stem can only give drums, the bass stem only bass. The tracks of
one file then carry the stem's name. With no model that makes 4 stems installed, the tool says so
in one line and transcribes the whole song: it never stops a run to ask.

The tempo written into the file is UVR's own detector's (Key and Tempo Match's), so the bars of a
DAW land near the song's. Notes keep their real times whatever the tempo says.

A MIDI file is not audio: it goes through the conflict policy and the safe move like every output,
but not through the output levels, the output format or the results player.
"""
from __future__ import annotations

import math
import os

import numpy as np

from uvr6 import constants as c
from uvr6.audio import output as O
from uvr6.audio.io import load_audio
from uvr6.inference import device as devices
from uvr6.inference import progress as progress_mod
from uvr6.inference.midi_model_data import MidiModelData
from uvr6.inference.model_cache import ModelCache
from uvr6.inference.progress import CancelToken, ProgressReporter
from uvr6.settings import Settings
from uvr6.tools import ToolOptions
from uvr6.translate import tr, tr_noop

MIDI_STEM = "MIDI"
MIDI_EXT = ".mid"
DEFAULT_BPM = 120.0
# a file whose rate shares less than this with 16000 is read at FALLBACK_RATE (see midi_process)
ODD_RATE_GCD = 25
FALLBACK_RATE = 44100
# the order the stems take in the file, and what each is called there (stem names stay English in every language)
STEM_ORDER = ("vocals", "drums", "bass", "guitar", "piano", "other")
STEM_LABELS = {"vocals": "Vocals", "drums": "Drums", "bass": "Bass", "guitar": "Guitar", "piano": "Piano", "other": "Other"}
NO_STEM_MODEL_LINE = tr_noop("Stem-aware needs a model that makes 4 or more stems, and none is installed. "
                             "Transcribing the whole song instead.")
# the DirectML child process and the command line have no stem cache: said, and the whole song is done
STEMS_NOT_HERE_LINE = tr_noop("Stem-aware is not available for this run. Transcribing the whole song instead.")
# said once when the graphics card cannot run the model the way the CPU does (the backend's self test)
GPU_FALLBACK_LINE = tr_noop("Audio to MIDI is using the CPU, because {reason}. This is slower, and the result is the same.")
# out of memory on the card never ends the run in an error: the CPU finishes it
OUT_OF_MEMORY_LINE = tr_noop("The graphics card ran out of memory. Audio to MIDI is using the CPU for this file, which is slower.")
FALLBACK_REASONS = {
    "the graphics card gave different results than the CPU": tr_noop("the graphics card gave different results than the CPU"),
    "the graphics card gave results that are not numbers": tr_noop("the graphics card gave results that are not numbers"),
    "the graphics card could not run the model": tr_noop("the graphics card could not run the model"),
}


def midi_device(settings: Settings) -> tuple:
    """(device choice, is_compatible_gpu): DirectML falls back to the CPU, as for the other tool models."""
    choice = devices.select_device(settings.is_gpu_conversion, settings.device_set, settings.is_use_directml)
    if choice.is_using_directml:
        return devices.select_device(False), False
    return choice, True


def cache_key(model_data: MidiModelData, device) -> tuple:
    return ("midi", str(model_data.model_path), str(device))


def _mono(audio: np.ndarray) -> np.ndarray:
    """One channel, float32: the mean of the channels of (channels, frames) or (frames, channels)."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        return audio
    axis = 0 if audio.shape[0] <= audio.shape[1] else 1
    return np.ascontiguousarray(audio.mean(axis=axis), dtype=np.float32)


def _allowed(stem_list, choice_list):
    """The instruments a pass may write: None for any, a list, or an empty list for nothing to do."""
    if stem_list is None:
        return choice_list
    if choice_list is None:
        return list(stem_list)
    return [name for name in stem_list if name in set(choice_list)]


def detect_bpm(mono: np.ndarray, rate: int, cancel: CancelToken | None = None) -> float | None:
    """The song's tempo by UVR's detector, None when it cannot say (a clip too short, silence)."""
    from uvr6.audio import key_tempo

    try:
        analysis = key_tempo.analyze_array(mono, int(rate), want_key=False, want_tempo=True,
                                           cancel=cancel.check if cancel is not None else None)
    except progress_mod.CancelledError:
        raise
    except Exception:  # noqa: BLE001 (no tempo is an answer: the file is written at the default)
        return None
    tempo = getattr(analysis, "tempo", None)
    bpm = float(getattr(tempo, "bpm", 0.0) or 0.0)
    return bpm if 20.0 <= bpm <= 400.0 else None


def write_midi(data: bytes, save_path: str, options: ToolOptions) -> str | None:
    """``data`` as the output named ``save_path``: the conflict policy (nothing is ever silently
    written over, an input never), a temporary file beside it, one move. None when skipped."""
    policy = options.finisher.policy
    path = policy.resolve(save_path)
    note = getattr(options.finisher, "_note_policy", None)
    if path is None:
        if note is not None:
            note()                      # the console says the file was skipped
        return None
    temp = O.temp_path_beside(path)
    try:
        with open(temp, "wb") as f:
            f.write(data)
        final = O.commit(temp, path)
    except BaseException:
        O.remove_quietly(temp)
        raise
    policy.claim(final)
    if note is not None:
        note()
    return final


def _stems_ready() -> bool:
    """Whether the shared stem cache can separate in this process. The main window sets it up. The
    DirectML child process and the command line do not, and a separation there would end the run
    in an error."""
    from uvr6.audio import stem_cache

    return getattr(stem_cache, "_ENV", {}).get("paths") is not None


def _load_model(model_cache: ModelCache, model_data: MidiModelData, device, reporter: ProgressReporter, cancel: CancelToken):
    """The model on ``device``, or on the CPU when the card has no room for it (one console line).
    A file that is not a MuScriptor model is said in the words the other model tools use."""
    from uvr6.inference.backends import muscriptor as B
    from uvr6.inference.progress import CancelledError
    from uvr6.inference.recovery import MODEL_COMPAT, plain_error

    def invalid(error: BaseException):
        text = tr("{name} is not a valid model.").format(name=model_data.midi_model_name)
        return plain_error(RuntimeError, text, MODEL_COMPAT)

    try:
        return model_cache.get_or_load(cache_key(model_data, device),
                                       lambda: B.load_muscriptor_model_checked(model_data.model_path, device, cancel=cancel))
    except Exception as e:  # noqa: BLE001
        # Stop and out of memory keep their own endings. Anything else came from a file that is not
        # a model (a cut copy, random bytes, an empty file: the reader can raise almost any type), and
        # the error log keeps the original as the cause.
        if isinstance(e, (CancelledError, MemoryError)):
            raise
        if not B._is_out_of_memory(e):
            raise invalid(e) from e
        if str(device) == "cpu":
            raise
    # outside the handler, so the failed load holds nothing on the card any more
    reporter.write_to_console(tr(OUT_OF_MEMORY_LINE) + "\n", "")
    devices.clear_gpu_cache()
    return model_cache.get_or_load(cache_key(model_data, "cpu") + ("after out of memory",),
                                   lambda: B.load_muscriptor_model(model_data.model_path, "cpu"))


def midi_process(settings: Settings, audio_file: str, export_dir: str, reporter: ProgressReporter,
                 cancel: CancelToken, model_data: MidiModelData, audio_file_base: str,
                 options: ToolOptions | None = None, model_cache: ModelCache | None = None,
                 device=None, registry=None, progress=None) -> list:
    """Transcribe one file. Returns the paths written (one .mid, or none when skipped)."""
    from uvr6.inference.backends import muscriptor as B

    options = options or ToolOptions.from_settings(settings)
    cancel.check()
    if not model_data.model_status:
        raise RuntimeError(f"{model_data.midi_model_name} is not a valid MIDI model.")
    if device is None:
        device = midi_device(settings)[0].device
    model_cache = model_cache if model_cache is not None else ModelCache()

    def tell(fraction: float) -> None:
        if progress is not None:
            progress(min(max(float(fraction), 0.0), 1.0))

    def span(start: float, width: float):
        return lambda fraction: tell(start + width * min(max(float(fraction), 0.0), 1.0))

    choice_list = B.choice_instruments(str(getattr(settings, "midi_instruments", c.MIDI_INSTRUMENTS[0])))
    audio_data, file_rate = load_audio(audio_file, sr=None, mono=False)
    if math.gcd(int(file_rate), 16000) < ODD_RATE_GCD:
        # an odd rate (44101 Hz, 8363 Hz) shares almost nothing with the model's 16 kHz, and the
        # resampler would build one filter per phase: gigabytes, and minutes with no Stop. The file
        # is read at 44.1 kHz instead, which the decoder's own resampler does.
        audio_data, file_rate = load_audio(audio_file, sr=FALLBACK_RATE, mono=False)
    mono = _mono(audio_data)
    rate = int(file_rate)
    groups: list = []

    # The separation runs before the MIDI model is loaded, so the two networks are never on the
    # card together (the separation goes through the application's own cache).
    stems, stem_rate = None, rate
    if bool(getattr(settings, "midi_stem_aware", False)):
        from uvr6.tools import stem_aware_tool

        stem_model = stem_aware_tool.chosen(settings, registry)
        if stem_model is None:
            reporter.write_to_console(tr(NO_STEM_MODEL_LINE) + "\n", "")
        elif not _stems_ready():
            reporter.write_to_console(tr(STEMS_NOT_HERE_LINE) + "\n", "")
        else:
            from uvr6.audio import stem_cache

            stems, stem_rate = stem_cache.separate(audio_file, stem_model, check=cancel.check, progress=span(0.0, 0.4),
                                                   gpu=bool(settings.get("is_gpu_conversion")))
            stems = stem_aware_tool.plain_stems(stems)
    cancel.check()

    model = _load_model(model_cache, model_data, device, reporter, cancel)
    reason = str(getattr(model, "fallback_reason", "") or "")
    if reason and not getattr(model, "fallback_told", False):
        model.fallback_told = True
        head, _, tail = reason.partition(" (")
        text = tr(FALLBACK_REASONS[head]) if head in FALLBACK_REASONS else head
        reporter.write_to_console(tr(GPU_FALLBACK_LINE).format(reason=text + (" (" + tail if tail else "")) + "\n", "")
    cancel.check()

    def transcribe(audio, audio_rate, allowed, report):
        nonlocal model
        try:
            return B.transcribe(model, audio, audio_rate, instruments=allowed, cancel=cancel, progress=report)
        except Exception as e:  # noqa: BLE001
            if not B._is_out_of_memory(e) or isinstance(e, MemoryError) or str(getattr(model, "device", "cpu")) == "cpu":
                raise
        # outside the handler, so the failed pass holds nothing on the card any more
        reporter.write_to_console(tr(OUT_OF_MEMORY_LINE) + "\n", "")
        model = model_cache.get_or_load(cache_key(model_data, "cpu") + ("after out of memory",),
                                        lambda: B.load_muscriptor_model(model_data.model_path, "cpu"))
        return B.transcribe(model, audio, audio_rate, instruments=allowed, cancel=cancel, progress=report)

    if stems is not None:
        names = [name for name in STEM_ORDER if name in stems] + sorted(name for name in stems if name not in STEM_ORDER)
        # The model reads an instrument list as "these are playing", so the long list of the rest
        # stem would make it write horns and flutes for a guitar. The
        # rest stem is therefore transcribed freely, and what belongs to the stems beside it is
        # left out afterwards.
        beside = set(B.stem_instruments("drums") + B.stem_instruments("bass") + B.stem_instruments("vocals"))
        work = []
        for name in names:
            allowed = _allowed(B.stem_instruments(name), choice_list)
            if allowed is not None and not allowed:
                continue                    # the Instruments choice leaves this stem nothing to write
            left_out = set()
            if name == "other" and choice_list is None:
                allowed, left_out = None, beside
            work.append((name, allowed, left_out))
        for index, (name, allowed, left_out) in enumerate(work):
            cancel.check()
            label = STEM_LABELS.get(name, str(name).title())
            progress_mod.detail(reporter, tr("Transcribing the {stem} stem.").format(stem=label))
            notes = transcribe(_mono(stems[name]), int(stem_rate), allowed,
                               span(0.4 + 0.55 * index / len(work), 0.55 / len(work)))
            if left_out:
                notes = [note for note in notes if getattr(note, "instrument", "") not in left_out]
            if notes:
                groups.append((label, notes))
    else:
        notes = transcribe(mono, rate, choice_list, span(0.0, 0.95))
        if notes:
            groups.append(("", notes))
    cancel.check()

    bpm = None
    if bool(getattr(settings, "midi_detect_tempo", True)):
        bpm = detect_bpm(mono, rate, cancel)
        if bpm is not None:
            progress_mod.detail(reporter, tr("Tempo written into the file: {bpm} BPM.").format(bpm=f"{bpm:.1f}"))
    count = sum(len(notes) for _label, notes in groups)
    data = B.notes_to_midi_bytes(groups, bpm=bpm if bpm is not None else DEFAULT_BPM)
    cancel.check()
    save_path = os.path.join(export_dir, f"{options.is_testing_audio}{audio_file_base}_({MIDI_STEM}){MIDI_EXT}")
    final_path = write_midi(data, save_path, options)
    tell(1.0)
    if not final_path:
        return []
    if not count:
        reporter.write_to_console(tr("No notes were found in this file. The MIDI file is empty.") + "\n", "")
    reporter.write_to_console(tr("Saved {name} ({count} notes).").format(name=os.path.basename(final_path), count=count) + "\n", "")
    if count:
        _listening_copy(groups, final_path, cancel)
    return [final_path]


def _listening_copy(groups, midi_path: str, cancel: CancelToken) -> None:
    """The sound file Finished Results plays for this MIDI file (uvr6.audio.midi_preview), kept in
    the temporary folder. Never a fault of the run: the MIDI file is written, and when the copy
    cannot be made (or Stop was pressed) the player has nothing to play."""
    try:
        from uvr6.audio import midi_preview

        midi_preview.write_preview(groups, midi_path, cancel)
    except Exception:  # noqa: BLE001
        return
