"""Key & Tempo Match: Track A rendered in Track B's key and tempo.

Track A is the track to change, Track B the reference. The keys and tempos
come from the UI's analysis (the user may have edited them, or chosen the
half or double time reading) when the job carries them for this pair, and
from the analysis here otherwise (a batch of pairs, or a pair that was
never analysed). The plan (uvr6.audio.key_tempo.match_plan) turns them into
a pitch shift in semitones and a tempo ratio, which one Rubber Band render
applies together (uvr6.audio.pyrb.render): no pitch render to a temporary
file followed by a tempo render. The output goes through the run's
finisher like every tool's: the output levels, the format, the conflict
policy, the safe write, with Track A as the metadata source.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from uvr6.audio import key_tempo as kt
from uvr6.audio import pyrb
from uvr6.audio.io import load_audio
from uvr6.inference import timing
from uvr6.inference.outputs import StemOutput
from uvr6.inference.progress import CancelToken, ProgressReporter
from uvr6.settings import Settings
from uvr6.tools import ToolOptions
from uvr6.translate import tr, tr_noop

QUALITY_STANDARD = "Standard"
QUALITY_FINE = "Fine"
QUALITIES = (QUALITY_FINE, QUALITY_STANDARD)

# shown through tr() in the start check (uvr6.tools.runner.validate_tool_job), raised in English
RUBBERBAND_MISSING_TEXT = tr_noop(
    "Key & Tempo Match needs the Rubber Band command line tool (rubberband). It is bundled with the "
    "Windows and macOS builds. On Linux install the rubberband-cli package, or put the rubberband binary "
    "next to the application or on the PATH."
)
NOTHING_ON_TEXT = tr_noop("Turn on Match Key to Track B or Match Tempo to Track B (or both) for Key & Tempo Match.")
# shown in the error dialog as they are (recovery.plain_error)
KEY_NOT_FOUND_TEXT = tr_noop("Key & Tempo Match could not find the key of both tracks. Press Analyze Both in the "
                             "Key & Tempo Match tool and check the keys, or type them in yourself, then try again.")
TEMPO_NOT_FOUND_TEXT = tr_noop("Key & Tempo Match could not find the tempo of both tracks. Press Analyze Both in the "
                               "Key & Tempo Match tool and check the tempos, or type them in yourself, then try again.")
FAR_TEMPO_TEXT = tr_noop("The two tempos are too far apart: Track A would play more than 20 times faster or slower. "
                         "Please check the BPM of both tracks (the half and double buttons can help), then try again.")
# the reach of Time Stretch (runner.RATE_MIN, RATE_MAX): a typed 400 against 1 BPM would otherwise
# render a 4 minute song into about 26 hours of audio in the temporary folder before anything fails
TEMPO_RATIO_MIN, TEMPO_RATIO_MAX = 0.05, 20.0


@dataclass
class TrackValues:
    """What is known about one track: its key (pitch class, mode) and tempo, 0 when unknown, and
    the confidences of the analysis they came from (0 when typed by hand)."""
    key: tuple[int, str] | None = None
    bpm: float = 0.0
    key_confidence: float = 0.0
    tempo_confidence: float = 0.0

    @property
    def key_name(self) -> str:
        return kt.key_name(*self.key) if self.key else ""

    def describe(self) -> str:
        parts = []
        if self.key:
            # the key name itself stays English: it is a value (parse_key reads it back, the picker lists it)
            parts.append(tr("{key_name} (key {key_confidence:.0f}%)").format(key_name=self.key_name,
                                                                              key_confidence=self.key_confidence)
                         if self.key_confidence else self.key_name)
        if self.bpm > 0:
            parts.append(tr("{bpm:g} BPM (tempo {tempo_confidence:.0f}%)").format(bpm=self.bpm,
                                                                                  tempo_confidence=self.tempo_confidence)
                         if self.tempo_confidence else tr("{bpm:g} BPM").format(bpm=self.bpm))
        return ", ".join(parts) if parts else tr("not analyzed")

    @classmethod
    def from_analysis(cls, analysis: kt.TrackAnalysis) -> "TrackValues":
        key = (analysis.key.pitch_class, analysis.key.mode) if analysis.key is not None else None
        bpm = analysis.tempo.bpm if analysis.tempo is not None else 0.0
        return cls(key=key, bpm=float(bpm), key_confidence=analysis.key.confidence if analysis.key else 0.0,
                   tempo_confidence=analysis.tempo.confidence if analysis.tempo else 0.0)


@dataclass
class KeyTempoRequest:
    """The UI's values for one pair, carried by the job: used when the pair being processed is this one."""
    pair: tuple[str, str]
    a: TrackValues = field(default_factory=TrackValues)
    b: TrackValues = field(default_factory=TrackValues)

    def matches(self, pair: tuple[str, str]) -> bool:
        return tuple(pair) == tuple(self.pair)


def quality_is_fine(settings: Settings) -> bool:
    return str(getattr(settings, "keytempo_quality", QUALITY_FINE)) != QUALITY_STANDARD


def plan_for(settings: Settings, a: TrackValues, b: TrackValues) -> kt.MatchPlan:
    return kt.match_plan(a.key, b.key, a.bpm, b.bpm, bool(settings.keytempo_match_key), bool(settings.keytempo_match_tempo))


def output_path(track_a: str, export_dir: str, options: ToolOptions, plan: kt.MatchPlan) -> str:
    base = f"{options.is_testing_audio}{os.path.splitext(os.path.basename(track_a))[0]}"
    return os.path.join(export_dir, f"{base}{plan.suffix()}.wav")


def _complete(values: TrackValues, path: str, want_key: bool, want_tempo: bool, cancel: CancelToken,
              say, label: str, audio: tuple | None = None) -> TrackValues:
    """Fill in whatever the plan needs and the UI did not supply (or supplied as unknown). With
    ``audio`` (the track decoded already, (array, rate)) the analysis works on that decode: the
    same downmix and the same resample analyze_file would perform on a fresh one."""
    need_key = want_key and values.key is None
    need_tempo = want_tempo and values.bpm <= 0
    if not need_key and not need_tempo:
        return values
    with timing.stage(timing.PROCESS):
        if audio is not None:
            analysis = kt.analyze_array(audio[0], audio[1], path=path, want_key=need_key, want_tempo=need_tempo, cancel=cancel.check)
        else:
            analysis = kt.analyze_file(path, want_key=need_key, want_tempo=need_tempo, cancel=cancel.check)
    found = TrackValues.from_analysis(analysis)
    if need_key:
        values.key, values.key_confidence = found.key, found.key_confidence
    if need_tempo:
        values.bpm, values.tempo_confidence = found.bpm, found.tempo_confidence
    say(tr("{label} analyzed: {found}").format(label=label, found=found.describe()))
    return values


def key_tempo_inputs(settings: Settings, audio_inputs: tuple[str, str], export_dir: str, reporter: ProgressReporter,
                     cancel: CancelToken, options: ToolOptions | None = None,
                     request: KeyTempoRequest | None = None, source_pair: tuple[str, str] | None = None) -> list[StemOutput]:
    """``audio_inputs`` are the files to run on (a range of a track runs as a clip of it),
    ``source_pair`` the tracks the user chose, which is what the window's analysis (``request``)
    refers to: the key and tempo of a clip are those of its track."""
    options = options or ToolOptions.from_settings(settings)
    cancel.check()
    if not pyrb.rubberband_available():
        raise RuntimeError(RUBBERBAND_MISSING_TEXT)
    match_key, match_tempo = bool(settings.keytempo_match_key), bool(settings.keytempo_match_tempo)
    if not match_key and not match_tempo:
        raise RuntimeError(NOTHING_ON_TEXT)
    track_a, track_b = audio_inputs

    def say(text: str) -> None:
        reporter.write_to_console(f"{text}\n", "")

    if request is not None and (request.matches(audio_inputs) or (source_pair is not None and request.matches(source_pair))):
        a, b = TrackValues(**vars(request.a)), TrackValues(**vars(request.b))
    else:
        a, b = TrackValues(), TrackValues()
    reporter.set_progress_bar(0.02)
    # Track A decoded once: the render wants it at its own rate in stereo, and the
    # analysis derives its mono 22050 Hz signal from that decode the way analyze_file would
    y, sr = load_audio(track_a, sr=None, mono=False)
    cancel.check()
    a = _complete(a, track_a, match_key, match_tempo, cancel, say, tr("Track A"), audio=(y, int(sr)))
    reporter.set_progress_bar(0.10)
    b = _complete(b, track_b, match_key, match_tempo, cancel, say, tr("Track B"))
    reporter.set_progress_bar(0.18)
    say(tr("Track A: {values}").format(values=a.describe()))
    say(tr("Track B: {values}").format(values=b.describe()))
    plan = plan_for(settings, a, b)
    for note in plan.notes:
        say(tr("Note: {note}").format(note=note))
    if (match_key and not plan.match_key) or (match_tempo and not plan.match_tempo):
        from uvr6.inference.recovery import plain_error

        raise plain_error(RuntimeError, KEY_NOT_FOUND_TEXT if match_key and not plan.match_key else TEMPO_NOT_FOUND_TEXT)
    if plan.changes_tempo:
        if not (TEMPO_RATIO_MIN <= plan.ratio <= TEMPO_RATIO_MAX):
            from uvr6.inference.recovery import plain_error

            raise plain_error(ValueError, FAR_TEMPO_TEXT)
    say(tr("Plan: {plan}").format(plan=plan.describe()))
    if plan.is_identity:
        say(tr("Nothing to change: Track A already matches Track B."))
        return []

    y = np.ascontiguousarray(np.atleast_2d(y).T)      # (frames, channels)

    def progress(fraction: float) -> None:
        reporter.set_progress_bar(0.2, 0.7 * fraction)

    fine = quality_is_fine(settings)
    if fine and not pyrb.supports_option("--fine"):
        say(tr("This Rubber Band has no Fine (R3) engine (it needs version 3.0 or newer): rendering with the "
               "Standard engine."))
    # this tool's own Rubber Band tuning (keytempo_...) with its Render Quality and
    # Preserve Formants. Their defaults add nothing to the command.
    rb_options = pyrb.RubberBandOptions.from_settings(settings, "keytempo_", engine=pyrb.ENGINE_FINER if fine else pyrb.ENGINE_FASTER,
                                                      formant=bool(settings.keytempo_formant))
    with timing.stage(timing.PROCESS):
        rendered = pyrb.render(y, int(sr), tempo=(plan.tempo_from, plan.tempo_to) if plan.changes_tempo else None,
                               semitones=float(plan.semitones) if plan.changes_pitch else 0.0,
                               formant=bool(settings.keytempo_formant), fine=fine, progress=progress, cancel=cancel.check,
                               options=rb_options)
    del y
    save_path = output_path(track_a, export_dir, options, plan)
    final = options.write(save_path, rendered, int(sr), label=plan.stem(), source_path=track_a)
    reporter.set_progress_bar(0.95)
    if not final:
        return []
    return [StemOutput(source_path=track_a, stem=plan.stem(), path=final, detail=plan.describe())]


__all__ = ["KeyTempoRequest", "TrackValues", "key_tempo_inputs", "plan_for", "output_path", "quality_is_fine",
           "QUALITIES", "QUALITY_FINE", "QUALITY_STANDARD", "RUBBERBAND_MISSING_TEXT", "NOTHING_ON_TEXT"]
