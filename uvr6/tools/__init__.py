"""Audio Tools: Manual Ensemble, Time Stretch, Change Pitch, Align Inputs,
Key & Tempo Match, Matchering, Phase Swapper and Apollo Restore.

UVR5 ran these from MainWindow.process_tool_start with an AudioTools object
holding the per run options. UVR6 keeps the same split: runner.py is the
orchestration (console text, file numbering, verification, Save to Input
Path, sample mode) and one module per tool does the work on top of
spec_utils, the Ensembler, matchering and the Apollo backend.

ToolOptions is the attribute bundle UVR5's AudioTools built from the Tk
variables: one time stamp per run, the WAV subtype, the Settings Test Mode
prefix and the output format conversion. Every tool function takes it as
an optional argument so a single run shares one time stamp across files.

Nothing in this package imports Qt. ALL_AUDIO_TOOLS lists the eight tools
for every platform (UVR5's AUDIO_TOOL_OPTIONS hid Time Stretch, Change
Pitch, Phase Swapper and Apollo Restore on Linux because Rubber Band was
not bundled there). Time Stretch, Change Pitch with time correction and
Key & Tempo Match need the rubberband binary and say so when it is missing.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

from uvr6 import constants as c
from uvr6.audio.io import convert_format
from uvr6.inference.model_data import settings_wav_subtype
from uvr6.inference.progress import ProgressReporter
from uvr6.settings import Settings

# UVR5's AUDIO_TOOL_OPTIONS on Windows and macOS. UVR6 offers them everywhere.
ALL_AUDIO_TOOLS = (c.MANUAL_ENSEMBLE, c.TIME_STRETCH, c.CHANGE_PITCH, c.ALIGN_INPUTS, c.KEY_TEMPO_MATCH, c.AUTOMASHUP,
                   c.MATCH_INPUTS,
                   c.APOLLO_RESTORE, c.PHASE_REPAIR, c.MEDLEYVOX_SEPARATE, c.UNIVERSR_UPSCALE, c.HISTORICAL_DENOISE,
                   c.AUDIOSR_UPSCALE, c.AUDIO_TO_MIDI)
# Tools that take two files per job entry (UVR5 "is_dual").
DUAL_TOOLS = (c.ALIGN_INPUTS, c.KEY_TEMPO_MATCH, c.MATCH_INPUTS, c.PHASE_REPAIR)
# The two file tools that call their files Track A and Track B (the others: target and reference).
TRACK_TOOLS = (c.ALIGN_INPUTS, c.KEY_TEMPO_MATCH)
# Tools that take one file at a time and honor Sample Mode.
SINGLE_FILE_TOOLS = (c.TIME_STRETCH, c.CHANGE_PITCH, c.APOLLO_RESTORE, c.MEDLEYVOX_SEPARATE, c.UNIVERSR_UPSCALE,
                     c.HISTORICAL_DENOISE, c.AUDIOSR_UPSCALE, c.AUDIO_TO_MIDI)


@dataclass
class ToolOptions:
    """UVR5 AudioTools attributes shared by every tool, plus the run's OutputFinisher, which is how
    a tool writes a file: the output levels (Normalize Output, the limiter) when they apply, the
    output format, the conflict policy (nothing is ever silently overwritten) and the safe write."""

    time_stamp: int
    wav_type_set: str
    is_normalization: bool
    is_testing_audio: str      # "" or "<time_stamp>_" (Settings Test Mode prefix)
    save_format: str
    mp3_bit_set: str
    finisher: object = None    # an OutputFinisher (made from the settings when None)

    @classmethod
    def from_settings(cls, settings: Settings, time_stamp: int | None = None, finisher=None) -> "ToolOptions":
        from uvr6.inference.finishing import OutputFinisher

        time_stamp = round(time.time()) if time_stamp is None else int(time_stamp)
        return cls(
            time_stamp=time_stamp,
            wav_type_set=settings_wav_subtype(settings),
            is_normalization=bool(settings.is_normalization),
            is_testing_audio=f"{time_stamp}_" if settings.is_testing_audio else "",
            save_format=settings.save_format,
            mp3_bit_set=settings.mp3_bit_set,
            finisher=finisher if finisher is not None else OutputFinisher.from_settings(settings),
        )

    def _sync(self):
        f = self.finisher
        f.save_format, f.mp3_bit_set, f.wav_subtype = self.save_format, self.mp3_bit_set, self.wav_type_set
        return f

    def write(self, save_path: str, source, samplerate: int, *, label: str = "", source_path: str = "") -> str | None:
        """Write ``source`` (frames, channels) as the final output named ``save_path``: the output
        levels, the output format, the conflict policy. Returns where it landed, None if skipped."""
        return self._sync().submit(save_path, source, samplerate, label=label, source_path=source_path, hold=False)

    def write_raw(self, save_path: str, source, samplerate: int, *, label: str = "", source_path: str = "") -> str | None:
        """The same without the levels, for a tool whose output level is the point of the tool."""
        return self._sync().write_raw(save_path, source, samplerate, label=label, source_path=source_path)

    def alias_source(self, clip_path: str, source_path: str) -> None:
        """A clip cut from ``source_path`` (a processing range) is that track for the metadata."""
        self.finisher.alias_source(clip_path, source_path)

    def temp_path(self, save_path: str) -> str:
        """Where a library that writes its own WAV should write the file ``publish`` then finishes."""
        return self._sync().temp_path(save_path)

    def publish(self, temp_file: str, save_path: str, *, label: str = "", source_path: str = "") -> str | None:
        """A WAV a library wrote to ``temp_file``: the output format, the policy, the safe move."""
        return self._sync().publish(temp_file, save_path, label=label, source_path=source_path)

    def finish(self, source, samplerate: int, path: str = ""):
        """The output levels alone for ``source`` (frames, channels), in memory."""
        finished, _ = self.finisher.finish_array(source, samplerate, path=path)
        return finished

    def convert(self, save_path: str) -> str:
        """UVR5 AudioTools.save_format: WAV to FLAC or MP3 when asked. Returns the final path. Kept
        for files that are already final and in place (the writer converts streams itself)."""
        return convert_format(save_path, self.save_format, self.mp3_bit_set)


def command_text(reporter: ProgressReporter, text: str, new_line: str = "") -> None:
    """UVR5 process_tool_start's command_Text: the base text ("File 1/1"), one space, the text.
    UVR5 wrote two spaces when the base text ended with one ("File 1/1  Process starting...")."""
    base = str(reporter.base_text).rstrip()
    reporter.write_to_console(f"{new_line}{base} {text}" if base else f"{new_line}{text}", "")


def base_name(path: str) -> str:
    """File name without directory or extension (UVR5 get_audio_file_base)."""
    return os.path.splitext(os.path.basename(path))[0]
