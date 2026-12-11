"""Time Stretch and Change Pitch (UVR5 AudioTools.pitch_or_time_shift).

Both go through spec_utils.augment_audio: Rubber Band for stretching and
for pitch shifting with time correction, a plain resample for pitch
shifting without it. The Rubber Band binary is required for the first two
(bundled on Windows and macOS, the rubberband-cli package on Linux).
"""
from __future__ import annotations

import os
import threading

from uvr6 import constants as c
from uvr6.audio import pyrb, signalsmith, spec_utils
from uvr6.inference import timing
from uvr6.inference.outputs import StemOutput
from uvr6.inference.progress import CancelToken, ProgressReporter
from uvr6.settings import Settings
from uvr6.tools import ToolOptions
from uvr6.translate import tr, tr_noop

# shown through tr() in the start check (uvr6.tools.runner.validate_tool_job), raised in English
RUBBERBAND_MISSING_TEXT = tr_noop(
    "Time Stretch and Change Pitch need the Rubber Band command line tool (rubberband). "
    "It is bundled with the Windows and macOS builds. On Linux install the rubberband-cli "
    "package, or put the rubberband binary next to the application or on the PATH."
)


def needs_rubberband(settings: Settings, tool: str) -> bool:
    """Time Stretch always, Change Pitch only with time correction (the resample path does not)."""
    if tool == c.TIME_STRETCH:
        return True
    if tool == c.CHANGE_PITCH:
        return bool(settings.is_time_correction)
    return False


def engine_key(tool: str) -> str:
    """The Engine setting of Time Stretch or Change Pitch."""
    return "time_stretch_engine" if tool == c.TIME_STRETCH else "pitch_engine"


def uses_signalsmith(settings, tool: str, say=None) -> bool:
    """Whether ``tool`` renders with Signalsmith now: its Engine says so, the program starts, and it is
    not Change Pitch under Resample (no engine runs there). ``say(text)`` gets the English console line
    when Signalsmith was chosen and Rubber Band is used instead."""
    if tool not in (c.TIME_STRETCH, c.CHANGE_PITCH) or not needs_rubberband(settings, tool):
        return False
    return signalsmith.use(settings, engine_key(tool), say)


def check_rubberband(settings: Settings, tool: str) -> str | None:
    """A problem text when the tool needs Rubber Band and it is missing, else None. With Signalsmith as
    the tool's engine, and working, Rubber Band is not needed."""
    if needs_rubberband(settings, tool) and not pyrb.rubberband_available() and not uses_signalsmith(settings, tool):
        return RUBBERBAND_MISSING_TEXT
    return None


# Change Pitch's Quality box: three choices over two keys. Resample
# is Time Correction off (is_time_correction False, the resample path). Faster and Finer are Time
# Correction on with the Rubber Band engine in pitch_quality. is_time_correction stays the key the
# resample path, the presets and the command line read, so an older preset or script means what it meant.
PITCH_RESAMPLE = "Resample"
# Stem-aware: one more Quality choice of both tools. The song is separated first and
# each stem goes through Rubber Band with its own settings (uvr6.tools.stem_aware_tool). It keeps the
# length for Change Pitch, so it is Time Correction on, like Faster and Finer.
STEM_AWARE = "Stem-aware"
RUBBERBAND_QUALITIES = (pyrb.ENGINE_FASTER, pyrb.ENGINE_FINER, STEM_AWARE)
TIME_MODES = RUBBERBAND_QUALITIES
PITCH_MODES = (PITCH_RESAMPLE,) + RUBBERBAND_QUALITIES


def is_stem_aware(settings, tool: str) -> bool:
    """Whether ``tool`` (Time Stretch or Change Pitch) is set to Stem-aware now."""
    if tool == c.TIME_STRETCH:
        return settings.get("time_stretch_quality") == STEM_AWARE
    return bool(settings.is_time_correction) and settings.get("pitch_quality") == STEM_AWARE


def pitch_mode(settings) -> str:
    """The Change Pitch Quality box's choice from its two keys."""
    if not settings.is_time_correction:
        return PITCH_RESAMPLE
    quality = settings.get("pitch_quality")
    return quality if quality in RUBBERBAND_QUALITIES else pyrb.ENGINE_FASTER


def pitch_mode_values(mode: str) -> dict:
    """The keys the Change Pitch Quality box writes for ``mode``. Resample keeps pitch_quality as it
    is, so going back to Rubber Band finds the engine chosen before."""
    if mode == PITCH_RESAMPLE:
        return {"is_time_correction": False}
    return {"is_time_correction": True, "pitch_quality": mode if mode in RUBBERBAND_QUALITIES else pyrb.ENGINE_FASTER}


def rubberband_options(settings, tool: str) -> pyrb.RubberBandOptions:
    """The Rubber Band options of Time Stretch or Change Pitch: the tool's own engine (and formants
    for Change Pitch) and its own tuning keys (time_stretch_... or pitch_..., never another tool's).
    Centre Focus has no key here: these two tools render each channel as a mono file of its own,
    where it does nothing."""
    if tool == c.TIME_STRETCH:
        prefix, engine, formant = "time_stretch_", settings.get("time_stretch_quality"), False
    else:
        prefix, engine, formant = "pitch_", settings.get("pitch_quality"), bool(settings.get("pitch_formant"))
    if engine not in pyrb.ENGINES:
        engine = pyrb.ENGINE_FASTER         # Stem-aware sets each stem's options itself: these are not used then
    return pyrb.RubberBandOptions.from_settings(settings, prefix, engine=engine, formant=formant)


def pitch_or_time_shift(settings: Settings, audio_file: str, export_dir: str, reporter: ProgressReporter,
                        cancel: CancelToken, tool: str, audio_file_base: str,
                        options: ToolOptions | None = None) -> list[StemOutput]:
    options = options or ToolOptions.from_settings(settings)
    cancel.check()
    problem = check_rubberband(settings, tool)
    if problem:
        raise RuntimeError(problem)

    is_time_correction = True
    rate = float(settings.time_stretch_rate) if tool == c.TIME_STRETCH else float(settings.pitch_rate)
    is_pitch = False if tool == c.TIME_STRETCH else True
    if is_pitch:
        is_time_correction = True if settings.is_time_correction else False
    file_text = c.TIME_TEXT if tool == c.TIME_STRETCH else c.PITCH_TEXT
    save_path = os.path.join(export_dir, f"{options.is_testing_audio}{audio_file_base}{file_text}.wav")

    # Rubber Band renders the two channels in two processes at once (spec_utils.augment_array): the
    # bar follows the slower of the two, and Stop ends both within a tenth of a second
    fractions: dict[int, float] = {}
    shown = [0.0]
    lock = threading.Lock()

    def progress(fraction: float) -> None:
        with lock:      # one thread at a time reaches the reporter
            fractions[threading.get_ident()] = fraction
            done = min(fractions.values()) if len(fractions) >= 2 else 0.0
            if done > shown[0]:
                shown[0] = done
                reporter.set_progress_bar(0.02, 0.9 * done)

    # the tool's Engine: Signalsmith when chosen and working, else Rubber Band, said once
    by_signalsmith = uses_signalsmith(settings, tool, say=lambda text: reporter.write_to_console(f"{tr(text)}\n", ""))
    if is_stem_aware(settings, tool):
        # separate, Rubber Band for each stem, sum: one bar over both halves, Stop in either
        from uvr6.tools import stem_aware_tool

        with timing.stage(timing.PROCESS):
            wav_mix, sr = stem_aware_tool.render_file(
                settings, audio_file, time_ratio=1.0 if is_pitch else 1.0 / rate, semitones=rate if is_pitch else 0.0,
                cancel=cancel.check, progress=lambda fraction: reporter.set_progress_bar(0.02, 0.9 * fraction),
                signalsmith_on=by_signalsmith)
    elif by_signalsmith:
        # the whole mix through Signalsmith, both channels in one pass. Faster is its quick preset,
        # Finer its best one, and Preserve Formants is its own formant switch
        import numpy as np

        with timing.stage(timing.PROCESS):
            wav, sr = spec_utils._load_audio(audio_file, sr=44100, mono=False)
            cancel.check()
            if wav.ndim == 1:
                wav = np.asfortranarray([wav, wav])
            quality = settings.get("pitch_quality") if is_pitch else settings.get("time_stretch_quality")
            out = signalsmith.render(
                np.ascontiguousarray(wav.T, dtype=np.float32), int(sr), time_ratio=1.0 if is_pitch else 1.0 / rate,
                semitones=rate if is_pitch else 0.0, cheaper=quality != pyrb.ENGINE_FINER,
                formant=bool(is_pitch and settings.get("pitch_formant")), cancel=cancel.check,
                progress=lambda fraction: reporter.set_progress_bar(0.02, 0.9 * fraction))
            wav_mix = np.asfortranarray(out.T)
    else:
        with timing.stage(timing.PROCESS), pyrb.watched(cancel.check, progress):
            wav_mix, sr = spec_utils.augment_array(audio_file, rate, is_pitch=is_pitch, is_time_correction=is_time_correction,
                                                  cancel=cancel.check, options=rubberband_options(settings, tool))
    stem = "Time Stretched" if tool == c.TIME_STRETCH else "Pitch Shifted"
    final = options.write(save_path, wav_mix.T, sr, label=stem, source_path=audio_file)
    return [StemOutput(source_path=audio_file, stem=stem, path=final)] if final else []
