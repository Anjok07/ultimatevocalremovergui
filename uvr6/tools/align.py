"""Align Inputs.

Track B (file 2) is aligned to Track A (file 1). The aligned track is written
as ``{file2}_(Aligned).wav`` when Save Aligned Track is on and the difference
(A minus the aligned, matched B: the inverted track UVR has always written)
as ``{file1}_(Inverted).wav`` when Create Difference Track is on.

The engine is uvr6.audio.alignment: a sample rate
aware pipeline with a global offset from generalized cross correlation,
sub-sample refinement, clock drift and local timing correction, polarity,
level and EQ matching and a report. The UVR5 code path (spec_utils.align_audio
with Time Window, Intro Analysis, Volume Adjustment, phase shifts, Match
Silence and Spectral Match) stays as the Legacy (UVR5) mode, so a result
UVR5 produced can still be reproduced.

The UVR5 settings map onto the engine when a settings file without the
engine's keys is loaded (``legacy_align_values``): the phase option
becomes the polarity, Spectral Match becomes global EQ matching, Volume
Adjustment "None" turns level matching off and Time Window "None" turns
local timing off.
"""
from __future__ import annotations

import os
from dataclasses import fields

import numpy as np

from uvr6 import constants as c
from uvr6.audio import alignment as al
from uvr6.audio import spec_utils
from uvr6.audio.io import load_audio
from uvr6.inference import timing
from uvr6.inference.outputs import StemOutput
from uvr6.inference.progress import CancelToken, ProgressReporter
from uvr6.settings import Settings
from uvr6.tools import ToolOptions, command_text
from uvr6.translate import tr, tr_noop

LEGACY_MIN_SECONDS = 2.0
LEGACY_SHORT_TEXT = tr_noop("Track A or Track B is too short for the Legacy (UVR5) alignment, which needs at least "
                            "two seconds of each. Choose another alignment mode, or use longer files.")

ALIGNED_SUFFIX = "_(Aligned)"
INVERTED_SUFFIX = "_(Inverted)"

# settings key -> AlignmentSettings field
ALIGN_FIELDS = {
    "align_global_method": "global_method",
    "align_max_offset": "max_offset_s",
    "align_subsample": "subsample",
    "align_drift": "drift_correction",
    "align_local_timing": "local_timing",
    "align_local_range_ms": "local_range_ms",
    "align_block_ms": "block_ms",
    "align_interpolation": "interpolation",
    "align_polarity": "polarity",
    "align_level": "level",
    "align_manual_gain_db": "manual_gain_db",
    "align_eq_match": "eq_match",
    "align_eq_segment_s": "eq_segment_s",
    "align_eq_fit": "eq_fit",
    "align_min_confidence": "min_confidence",
    "align_strict": "strict",
    "align_save_difference": "difference",
}
# the keys a mode preset writes (the quality gate and the outputs stay the user's)
MODE_KEYS = {key: field for key, field in ALIGN_FIELDS.items()
             if field in al.MODE_VALUES[al.MODE_STANDARD]}


def mode_values(mode: str) -> dict:
    """The settings a mode preset writes, keyed by settings key (empty for Custom and Legacy)."""
    values = al.MODE_VALUES.get(mode)
    if not values:
        return {}
    return {key: values[field] for key, field in MODE_KEYS.items()}


def mode_of(settings: Settings) -> str:
    """The stored mode, or Custom when its values no longer match the preset."""
    mode = str(settings.align_mode or al.MODE_STANDARD)
    if mode not in al.ALIGN_MODES:
        return al.MODE_STANDARD
    expected = mode_values(mode)
    for key, value in expected.items():
        if _coerce(key, settings.get(key)) != _coerce(key, value):
            return al.MODE_CUSTOM
    return mode


def _coerce(key: str, value):
    """Numbers compare as numbers whatever type the settings file kept them in."""
    field = ALIGN_FIELDS.get(key)
    kind = _FIELD_TYPES.get(field, str)
    try:
        if kind is bool:
            return bool(value) if not isinstance(value, str) else value.strip().lower() in ("1", "true", "yes", "on")
        if kind is float:
            return round(float(value), 6)
        if kind is int:
            return int(float(value))
    except (TypeError, ValueError):
        return None
    return str(value)


_FIELD_TYPES = {f.name: f.type if isinstance(f.type, type) else {"bool": bool, "float": float, "int": int, "str": str}.get(str(f.type), str)
                for f in fields(al.AlignmentSettings)}


def alignment_settings(settings: Settings) -> al.AlignmentSettings:
    """The engine settings from the stored keys. The keys are the truth: choosing a mode in the
    window writes the mode's values into them, and editing a value turns the mode into Custom."""
    out = al.AlignmentSettings()
    for key, field in ALIGN_FIELDS.items():
        value = _coerce(key, settings.get(key))
        if value is None:
            continue
        setattr(out, field, value)
    return out


def legacy_align_values(values: dict) -> dict:
    """The engine's keys a settings file with only UVR5's keys implies (only the keys it lacks)."""
    out: dict = {}
    if "align_polarity" not in values and "phase_option" in values:
        phase = str(values.get("phase_option"))
        out["align_polarity"] = {c.AUTO_PHASE: al.POLARITY_AUTO, c.POSITIVE_PHASE: al.POLARITY_NORMAL,
                                 c.NEGATIVE_PHASE: al.POLARITY_INVERTED, c.OFF_PHASE: al.POLARITY_NORMAL}.get(phase, al.POLARITY_AUTO)
    if "align_eq_match" not in values and values.get("is_spec_match"):
        out["align_eq_match"] = al.EQ_GLOBAL
    if "align_level" not in values and str(values.get("db_analysis", "")) == "None":
        out["align_level"] = al.LEVEL_NONE
    if "align_local_timing" not in values and str(values.get("time_window", "")) == "None":
        out["align_local_timing"] = al.LOCAL_OFF
    if out and "align_mode" not in values:
        out["align_mode"] = al.MODE_CUSTOM
    return out


def align_settings(settings: Settings) -> dict:
    """The AudioTools attributes UVR5 derived from the align dropdowns (the Legacy mode)."""
    return {
        "align_window": c.TIME_WINDOW_MAPPER[str(settings.time_window)],
        "align_intro_val": c.INTRO_MAPPER[str(settings.intro_analysis)],
        "db_analysis": c.VOLUME_MAPPER[str(settings.db_analysis)],
        "phase_option": settings.phase_option,
        "phase_shifts": c.PHASE_SHIFTS_OPT[str(settings.phase_shifts)],
        "is_save_aligned": bool(settings.is_save_align),
        "is_match_silence": bool(settings.is_match_silence),
        "is_spec_match": bool(settings.is_spec_match),
    }


def output_paths(audio_inputs: tuple[str, str], export_dir: str, options: ToolOptions) -> tuple[str, str]:
    file1, file2 = audio_inputs
    base1 = f"{options.is_testing_audio}{os.path.splitext(os.path.basename(file1))[0]}"
    base2 = f"{options.is_testing_audio}{os.path.splitext(os.path.basename(file2))[0]}"
    return (os.path.join(export_dir, f"{base2}{ALIGNED_SUFFIX}.wav"),
            os.path.join(export_dir, f"{base1}{INVERTED_SUFFIX}.wav"))


def align_inputs(settings: Settings, audio_inputs: tuple[str, str], export_dir: str, reporter: ProgressReporter,
                 cancel: CancelToken, options: ToolOptions | None = None, origins=None) -> list[StemOutput]:
    """``origins``: the processing ranges the two inputs were cut from, (range of A,
    range of B), each (start, end) seconds or None. The alignment runs on the clips as given; the
    report then also says where the offset lands in the source files, so a range never changes
    what an offset means."""
    options = options or ToolOptions.from_settings(settings)
    cancel.check()
    if str(settings.align_mode) == al.MODE_LEGACY:
        return align_inputs_legacy(settings, audio_inputs, export_dir, reporter, cancel, options)
    file1, file2 = audio_inputs
    aligned_path, inverted_path = output_paths(audio_inputs, export_dir, options)
    engine = alignment_settings(settings)
    save_aligned = bool(settings.is_save_align)
    if not save_aligned and not engine.difference:
        command_text(reporter, tr("Nothing to write: turn on Save Aligned Track or Create Difference Track.\n"))
        return []

    def say(text: str) -> None:
        reporter.write_to_console(f"{text}\n", "")

    def progress(fraction: float) -> None:
        cancel.check()
        reporter.set_progress_bar(0.05, 0.85 * fraction)

    a, sr_a = load_audio(file1, sr=None, mono=False)
    cancel.check()
    b, sr_b = load_audio(file2, sr=None, mono=False)
    cancel.check()
    a = np.ascontiguousarray(np.atleast_2d(a).T)     # (frames, channels)
    b = np.ascontiguousarray(np.atleast_2d(b).T)
    with timing.stage(timing.PROCESS):
        result = al.align_arrays(a, b, int(sr_a), engine, sr_b=int(sr_b), log=say, progress=progress, cancel=cancel.check)
    report = result.report
    say(tr("Alignment report"))
    for line in report.lines():
        say(f"  {line}")
    for line in source_timeline_lines(report, origins):
        say(f"  {line}")

    # The output levels are bypassed on purpose: the aligned track must sit at Track A's level
    # (that is what the matching did) and the difference is their subtraction.
    outputs: list[StemOutput] = []
    detail = report.summary()
    if save_aligned:
        final = options.write_raw(aligned_path, result.aligned, int(sr_a), label="Aligned", source_path=file2)
        if final:
            outputs.append(StemOutput(source_path=file2, stem="Aligned", path=final, detail=detail))
    if engine.difference and result.difference is not None:
        final = options.write_raw(inverted_path, result.difference, int(sr_a), label="Inverted", source_path=file1)
        if final:
            outputs.append(StemOutput(source_path=file1, stem="Inverted", path=final, detail=detail))
    reporter.set_progress_bar(0.05, 0.95)
    return outputs


def source_timeline_lines(report: al.AlignmentReport, origins) -> list[str]:
    """Where the measured offset lands in the source files when the inputs were ranges of them:
    the clip offset plus the difference of the ranges' starts. Nothing when no range was used."""
    if not origins:
        return []
    try:
        range_a, range_b = origins
    except (TypeError, ValueError):
        return []
    if not range_a and not range_b:
        return []
    start_a = float(range_a[0]) if range_a else 0.0
    start_b = float(range_b[0]) if range_b else 0.0
    from uvr6.audio.io import clock_tag

    lines = [tr("Ranges: Track A from {start_a}, Track B from {start_b} (the offset above is between the ranges)").format(
        start_a=clock_tag(start_a), start_b=clock_tag(start_b))]
    source_ms = report.offset_ms + (start_b - start_a) * 1000.0
    side = tr("late") if source_ms > 0 else tr("early")
    if abs(source_ms) < 0.0005:
        lines.append(tr("In the source files: Track B's content is in time with Track A's"))
    else:
        lines.append(tr("In the source files: Track B's content is {source_ms:.3f} ms {side} of Track A's").format(
            source_ms=abs(source_ms), side=side))
    return lines


def align_inputs_legacy(settings: Settings, audio_inputs: tuple[str, str], export_dir: str, reporter: ProgressReporter,
                        cancel: CancelToken, options: ToolOptions) -> list[StemOutput]:
    """UVR5 AudioTools.align_inputs over spec_utils.align_audio, unchanged."""
    file1, file2 = audio_inputs
    # UVR5's alignment compares a second of each track from one second in, and fails with a bare
    # numpy error on a shorter file: a plain message is raised first
    from uvr6.audio.io import get_duration

    try:
        too_short = min(get_duration(file1), get_duration(file2)) < LEGACY_MIN_SECONDS
    except Exception:  # noqa: BLE001 (a file that cannot be measured is the run's to report)
        too_short = False
    if too_short:
        from uvr6.inference.recovery import plain_error

        raise plain_error(ValueError, LEGACY_SHORT_TEXT)
    aligned_path, inverted_path = output_paths(audio_inputs, export_dir, options)
    params = align_settings(settings)

    # align_audio writes its WAVs itself: it gets temporary names beside the destinations, and the
    # finisher makes each one final (the output format, the conflict policy, the safe move).
    temps = {aligned_path: options.temp_path(aligned_path), inverted_path: options.temp_path(inverted_path)}
    written: dict[str, str | None] = {}

    def save_format(temp: str) -> None:
        for final, candidate in temps.items():
            if candidate == temp:
                written[final] = options.publish(temp, final, label="Aligned" if final == aligned_path else "Inverted",
                                                 source_path=file2 if final == aligned_path else file1)

    def set_progress_bar(step, inference_iterations=0):
        # time_correction calls this every 120 windows, which makes it the cancel point.
        cancel.check()
        reporter.set_progress_bar(step, inference_iterations)

    # The phase check correlates the first 1000 samples and the window merge divides by the
    # overlap count. Both hit 0 / 0 on leading silence, which UVR5 printed warnings for and
    # then handled (np.where keeps the other branch). Values are unchanged, the warnings are not.
    try:
        with np.errstate(divide="ignore", invalid="ignore"), timing.stage(timing.PROCESS):
            spec_utils.align_audio(file1,
                               file2,
                               temps[aligned_path],
                               temps[inverted_path],
                               options.wav_type_set,
                               params["is_save_aligned"],
                               lambda text, new_line="": command_text(reporter, text, new_line),
                               save_format,
                               align_window=params["align_window"],
                               align_intro_val=params["align_intro_val"],
                               db_analysis=params["db_analysis"],
                               set_progress_bar=set_progress_bar,
                               phase_option=params["phase_option"],
                               phase_shifts=params["phase_shifts"],
                               is_match_silence=params["is_match_silence"],
                               is_spec_match=params["is_spec_match"])
    finally:
        from uvr6.audio.output import remove_quietly

        for temp in temps.values():
            remove_quietly(temp)    # whatever was not published (an error, a stop)

    outputs: list[StemOutput] = []
    if written.get(aligned_path):
        outputs.append(StemOutput(source_path=file2, stem="Aligned", path=written[aligned_path], detail=tr("Legacy (UVR5) mode")))
    if written.get(inverted_path):
        outputs.append(StemOutput(source_path=file1, stem="Inverted", path=written[inverted_path], detail=tr("Legacy (UVR5) mode")))
    return outputs


__all__ = ["align_inputs", "align_inputs_legacy", "source_timeline_lines", "align_settings", "alignment_settings", "legacy_align_values",
           "mode_values", "mode_of", "output_paths", "ALIGN_FIELDS", "MODE_KEYS", "ALIGNED_SUFFIX", "INVERTED_SUFFIX"]
