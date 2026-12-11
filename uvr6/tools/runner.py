"""Audio Tools orchestration (UVR5 MainWindow.process_tool_start).

An AudioToolJob names the tool and the inputs. run_audio_tool() walks the
inputs in UVR5's order with UVR5's console text, file numbering, input
verification, Save to Input Path handling and Sample Mode, calls the tool
module for each and returns a JobResult (the same record the separation
pipeline returns) listing every file written.

Nothing here touches the UI. The Qt worker wraps this function the way it
wraps run_separation.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import sys
import time
from dataclasses import dataclass, field

from uvr6 import constants as c
from uvr6.audio.io import clock_tag, create_range_clip, create_sample, verify_audio
from uvr6.inference import messages as M
from uvr6.inference import resources, timing
from uvr6.inference.apollo_model_data import ApolloModelData
from uvr6.inference.medleyvox_model_data import MedleyVoxModelData
from uvr6.inference.universr_model_data import UniverSRModelData
from uvr6.inference.midi_model_data import MidiModelData
from uvr6.inference.historical_denoiser_model_data import HistoricalDenoiserModelData
from uvr6.inference.audiosr_model_data import AudioSRModelData
from uvr6.inference import process_log, recovery
from uvr6.inference.job import keep_error, log_failure
from uvr6.inference.model_cache import ModelCache
from uvr6.inference.outputs import StemOutput
from uvr6.inference.pipeline import JobResult, elapsed_text
from uvr6.inference.progress import CancelledError, ProgressReporter
from uvr6.models.metadata import MetadataTables
from uvr6.models.registry import ModelRegistry
from uvr6.paths import AppPaths
from uvr6.settings import Settings
from uvr6.translate import tr
from uvr6.tools import references
from uvr6.inference.finishing import OutputFinisher
from uvr6.tools import ALL_AUDIO_TOOLS, DUAL_TOOLS, SINGLE_FILE_TOOLS, TRACK_TOOLS, ToolOptions, base_name, command_text
from uvr6.tools.align import align_inputs
from uvr6.tools.apollo_restore import apollo_device, apollo_process
from uvr6.tools.medleyvox_separate import medleyvox_device, medleyvox_process
from uvr6.tools.universr_upscale import universr_device, universr_process
from uvr6.tools.audio_to_midi import midi_device, midi_process
from uvr6.tools.historical_denoise import denoiser_device, historical_denoise_process
from uvr6.tools.audiosr_upscale import audiosr_device, audiosr_process
from uvr6.tools.key_tempo_tool import NOTHING_ON_TEXT, RUBBERBAND_MISSING_TEXT as KEYTEMPO_RUBBERBAND_TEXT, key_tempo_inputs
from uvr6.tools.manual_ensemble import ensemble_manual
from uvr6.tools.matchering_tool import MATCHERING_MISSING_TEXT, match_inputs
from uvr6.tools.phase_swap import phase_repair_inputs
from uvr6.tools.time_pitch import RUBBERBAND_MISSING_TEXT as TIME_PITCH_RUBBERBAND_TEXT, check_rubberband, pitch_or_time_shift

log = logging.getLogger(__name__)


def _job_inputs(job) -> list:
    """Every file the job reads: its files, both files of every pair, and the files of the rows of
    a batch plan."""
    found = [str(p) for p in (job.input_paths or []) if p]
    for pair in job.input_pairs or []:
        found.extend(str(p) for p in (pair or ()) if p)
    plan = getattr(job, "batch_plan", None)
    for row in getattr(plan, "rows", None) or []:
        found.extend(str(p) for p in (getattr(row, "files", None) or []) if p)
    return found


@dataclass
class AudioToolJob:
    """What to run.

    input_paths   files for Manual Ensemble, Time Stretch, Change Pitch and Apollo Restore
    input_pairs   (file 1, file 2) pairs for Align Inputs, Key & Tempo Match, Matchering and Phase
                  Swapper, built by the UI from DualBatch_inputPaths or (fileOneEntry_Full, fileTwoEntry_Full)
    """
    settings: Settings
    tool: str
    input_paths: list[str] = field(default_factory=list)
    input_pairs: list[tuple[str, str]] = field(default_factory=list)
    # input path -> (start, end) seconds for the single file tools: the Input Manager's processing
    # range, which wins over Sample Mode for that track (see uvr6.inference.pipeline.SeparationJob)
    ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    # a Batch Manual Ensemble plan (uvr6.tools.batch_ensemble.BatchEnsemblePlan): when set, the Manual
    # Ensemble tool runs the plan song by song instead of merging input_paths
    batch_plan: object = None
    # the Key & Tempo Match window's analysis of its pair (uvr6.tools.key_tempo_tool.KeyTempoRequest),
    # keys and tempos as detected or edited; other pairs are analysed by the tool
    key_tempo: object = None
    # per pair of the two file tools, aligned with input_pairs: (range of file 1, range of file 2),
    # each (start, end) seconds or None. A range is cut to a clip for the run, the
    # file itself is only read, and the outputs are named for the range.
    pair_ranges: list = field(default_factory=list)

    def ranges_of_pair(self, index: int) -> tuple:
        """(range of file 1, range of file 2) of pair ``index`` (None, None when there is none)."""
        if 0 <= index < len(self.pair_ranges):
            pair = self.pair_ranges[index]
            if pair is not None and len(pair) == 2:
                return (_range_or_none(pair[0]), _range_or_none(pair[1]))
        return (None, None)

    @property
    def export_path(self) -> str:
        return self.settings.export_path

    @property
    def is_dual(self) -> bool:
        return self.tool in DUAL_TOOLS


def _range_or_none(value) -> tuple[float, float] | None:
    """A (start, end) range as stored (a tuple, a list), None when it is not one."""
    try:
        start, end = float(value[0]), float(value[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    return (start, end) if end > start >= 0.0 else None


# the ranges Time Stretch and Change Pitch honor: Rubber Band takes any positive ratio and any
# number of semitones, these keep a typo from asking for a thousand octaves
RATE_MIN, RATE_MAX = 0.05, 20.0
SEMITONE_MIN, SEMITONE_MAX = -48.0, 48.0


def process_get_baseText(total_files: int, file_num: int, is_dual: bool = False) -> str:
    """UVR5 process_get_baseText: "File 1/3 " or "Files 1/3 " for the two file tools."""
    if is_dual:
        return tr("Files {file_num}/{total_files} ").format(file_num=file_num, total_files=total_files)
    return tr("File {file_num}/{total_files} ").format(file_num=file_num, total_files=total_files)


def validate_tool_job(job: AudioToolJob) -> str | None:
    """UVR5's pre flight checks for the Audio Tools, as one readable problem or None."""
    s = job.settings
    tool = job.tool
    if tool not in ALL_AUDIO_TOOLS:
        return tr("Unknown audio tool: {tool}").format(tool=tool)

    if job.is_dual:
        pairs = [p for p in job.input_pairs if p is not None and len(p) == 2 and p[0] and p[1]]
        if not pairs:
            return tr("Not enough files to process. {tool} needs two input files.").format(tool=tool)
        # refused only when no pair has both files: the run skips a broken pair with a console
        # line, wherever it is in the batch
        if not any(os.path.isfile(a) and os.path.isfile(b) for a, b in pairs):
            return tr("No valid input files were selected.")
    elif tool == c.MANUAL_ENSEMBLE and job.batch_plan is not None:
        problem = job.batch_plan.validate()
        if problem:
            return problem
    elif tool == c.AUTOMASHUP:
        # the songs are the AutoMashup window's, not the main window's inputs
        from uvr6.tools.automashup_tool import ALL_MUTED_TEXT, MISSING_FILE_TEXT, NEEDS_TRACKS_TEXT
        from uvr6.tools.automashup_tool import STORE, adopt_selected_main, main_track, remix_tracks, tracks_from_settings

        # Save Remix in the AutoMashup window hands over a remix that is already made: its songs
        # were checked when it was made, and the list may have changed since
        if STORE.pending() is None:
            adopt_selected_main(s)
            songs = tracks_from_settings(s)
            main = main_track(songs)
            if main is None or len(songs) < 2:
                return tr(NEEDS_TRACKS_TEXT)
            if not remix_tracks(songs):
                return tr(ALL_MUTED_TEXT)
            from uvr6.audio.io import get_duration
            from uvr6.tools.automashup_tool import SHORT_SONG_TEXT

            for song in [main] + remix_tracks(songs):
                if not os.path.isfile(song.path):
                    return tr(MISSING_FILE_TEXT).format(name=os.path.basename(song.path))
                # AutoMashup needs 3 seconds to find a beat and a key
                try:
                    too_short = get_duration(song.path) < 3.0
                except Exception:  # noqa: BLE001 (a file that cannot be measured is the run's to report)
                    too_short = False
                if too_short:
                    return tr(SHORT_SONG_TEXT).format(name=os.path.basename(song.path))
    else:
        if not job.input_paths or not os.path.isfile(job.input_paths[0]):
            return tr("No valid input files were selected.")
        if tool == c.MANUAL_ENSEMBLE and len(job.input_paths) <= 1:
            return tr("Not enough files to process. Manual Ensemble needs at least two files.")

    if not s.is_save_to_input_path:
        if not os.path.isdir(s.export_path):
            return tr("The export folder does not exist. Please choose an output folder.")
        if not c.can_write_to_directory(s.export_path):
            return tr("The export folder is not writable.")

    if tool == c.TIME_STRETCH:
        try:
            rate = float(s.time_stretch_rate)
        except (TypeError, ValueError):
            return tr("The time stretch rate must be a number.")
        if not (rate == rate) or rate <= 0:
            return tr("The time stretch rate must be greater than 0.")
        if not (RATE_MIN <= rate <= RATE_MAX):
            return tr("The time stretch rate must be between {RATE_MIN:g} and {RATE_MAX:g}.").format(RATE_MIN=RATE_MIN,
                                                                                           RATE_MAX=RATE_MAX)
    if tool == c.CHANGE_PITCH:
        try:
            semitones = float(s.pitch_rate)
        except (TypeError, ValueError):
            return tr("The pitch shift must be a number of semitones.")
        if not (semitones == semitones) or not (SEMITONE_MIN <= semitones <= SEMITONE_MAX):
            return tr("The pitch shift must be between {SEMITONE_MIN:g} and {SEMITONE_MAX:g} semitones.").format(
                SEMITONE_MIN=SEMITONE_MIN, SEMITONE_MAX=SEMITONE_MAX)
    if tool == c.PHASE_REPAIR:
        try:
            low, high = int(float(s.phase_low_cutoff)), int(float(s.phase_high_cutoff))
        except (TypeError, ValueError):
            return tr("The phase cutoffs must be whole numbers of hertz.")
        if low < 0 or high <= low:
            return tr("The low cutoff must be at least 0 Hz and the high cutoff above the low one.")
    if check_rubberband(s, tool):
        return tr(TIME_PITCH_RUBBERBAND_TEXT)
    if tool == c.KEY_TEMPO_MATCH:
        if not s.keytempo_match_key and not s.keytempo_match_tempo:
            return tr(NOTHING_ON_TEXT)
        from uvr6.audio import pyrb

        if not pyrb.rubberband_available():
            return tr(KEYTEMPO_RUBBERBAND_TEXT)
    if tool == c.MATCH_INPUTS and importlib.util.find_spec("matchering") is None:
        return tr(MATCHERING_MISSING_TEXT)

    if tool == c.APOLLO_RESTORE:
        if s.apollo_model in (c.CHOOSE_MODEL, c.NO_MODEL, "", None):
            return tr("Please choose an Apollo model.")
        try:
            chunk, overlap = int(float(s.apollo_chunk_size)), int(float(s.apollo_overlap))
        except (TypeError, ValueError):
            return tr("The Apollo chunk size and overlap must be whole numbers.")
        if chunk < 1 or overlap < 0:
            return tr("The Apollo chunk size must be at least 1 and the overlap at least 0.")
    if tool == c.MEDLEYVOX_SEPARATE:
        if getattr(s, "medleyvox_model", None) in (c.CHOOSE_MODEL, c.NO_MODEL, "", None):
            return tr("Please choose a MedleyVox model.")
    if tool == c.HISTORICAL_DENOISE:
        if getattr(s, "historical_denoiser_model", None) in (c.CHOOSE_MODEL, c.NO_MODEL, "", None):
            return tr("Please choose a denoiser model.")
    if tool == c.UNIVERSR_UPSCALE:
        if getattr(s, "universr_model", None) in (c.CHOOSE_MODEL, c.NO_MODEL, "", None):
            return tr("Please choose a UniverSR model.")
        try:
            steps, seed = int(float(getattr(s, "universr_ode_steps", 4))), int(float(getattr(s, "universr_seed", 0)))
            guidance = float(getattr(s, "universr_guidance", 1.5))
        except (TypeError, ValueError):
            return tr("The UniverSR ODE steps and seed must be whole numbers and the guidance scale a number.")
        if steps < 1 or seed < 0 or guidance < 0:
            return tr("The UniverSR ODE steps must be at least 1, the seed and the guidance scale at least 0.")
        if str(getattr(s, "universr_ode_method", "midpoint")).lower() not in c.UNIVERSR_ODE_METHODS:
            return tr("The UniverSR ODE method must be euler, midpoint or rk4.")
    if tool == c.AUDIOSR_UPSCALE:
        if getattr(s, "audiosr_model", None) in (c.CHOOSE_MODEL, c.NO_MODEL, "", None):
            return tr("Please choose an AudioSR model.")
        try:
            steps, seed = int(float(getattr(s, "audiosr_steps", 50))), int(float(getattr(s, "audiosr_seed", 42)))
            guidance = float(getattr(s, "audiosr_guidance", 3.5))
        except (TypeError, ValueError):
            return tr("The AudioSR DDIM steps and seed must be whole numbers and the guidance scale a number.")
        if steps < 1 or seed < 0 or guidance < 0:
            return tr("The AudioSR DDIM steps must be at least 1, the seed and the guidance scale at least 0.")
    if tool == c.AUDIO_TO_MIDI:
        if getattr(s, "midi_model", None) in (c.CHOOSE_MODEL, c.NO_MODEL, "", None):
            return tr("Please choose a MIDI model.")
    return None


def run_audio_tool(job: AudioToolJob, paths: AppPaths, registry: ModelRegistry, metadata: MetadataTables,
                   reporter: ProgressReporter, model_cache: ModelCache | None = None) -> JobResult:
    s = job.settings
    stime = time.perf_counter()
    result = JobResult(ok=False)
    made_clips: dict[str, str] = {}     # every range or sample clip of the run and its track
    model_cache = model_cache if model_cache is not None else ModelCache()
    cancel = reporter.cancel_token
    # the stage timings of the tools, the same clock as a separation: the decode,
    # the model, the render, the encode, in the log after every run and in the console when asked
    show_timings = bool(getattr(s, "is_show_timings", False))
    if hasattr(reporter, "begin_run"):
        reporter.begin_run(show_timings)
    # the device is synchronized at stage ends only for a benchmark: the timings of
    # a normal run cost a clock read, and the Process Log gets them whether the console shows them
    timer = timing.JobTiming(sync=bool(getattr(s, "is_benchmark_mode", False)))
    result.timings = timer
    timing.activate(timer)
    plog = process_log.LOG
    plog.begin_run("Audio Tools", str(job.tool))
    done_inputs: set[str] = set()     # the single file inputs written (a failed run reports the rest as remaining)
    plog.line(f"input: {os.path.basename(str(job.input_paths[0] or '')) if job.input_paths else ''}"
              + (f" and {len(job.input_paths) - 1} more ({len(job.input_paths)} files)" if len(job.input_paths) > 1 else ""))
    state = "failed"
    tool = job.tool
    is_dual = tool in DUAL_TOOLS
    is_manual_ensemble = tool == c.MANUAL_ENSEMBLE
    multiple_files = is_manual_ensemble
    is_model_sample_mode = bool(s.model_sample_mode)
    is_save_to_input_path = bool(s.is_save_to_input_path)
    is_output_path_writable = True
    is_apollo_fail = False
    error_text_console = ""
    process_complete_text = tr(M.PROCESS_COMPLETE)
    prog_start = 2
    processed_count = 0
    failed_count = 0
    options = ToolOptions.from_settings(s, finisher=OutputFinisher.from_settings(
        s, reporter=reporter, show_details=bool(getattr(s, "is_show_timings", False))))
    result.output_policy = options.finisher.policy
    # an Audio Tool never writes over one of its own inputs: a tool run on its earlier output with
    # Replace chosen would lose that input
    options.finisher.policy.protect(_job_inputs(job))
    export_dir = s.export_path
    apollo_model_data: ApolloModelData | None = None
    medleyvox_model_data: MedleyVoxModelData | None = None
    universr_model_data: UniverSRModelData | None = None
    midi_model_data: MidiModelData | None = None
    audiosr_model_data: AudioSRModelData | None = None
    denoiser_model_data: HistoricalDenoiserModelData | None = None
    device = None

    def write(text: str) -> None:
        reporter.write_to_console(text, "")

    def time_elapsed() -> str:
        return elapsed_text(stime)

    def process_failed_text() -> None:
        write(f"\n\n{tr(M.PROCESS_FAILED)}")
        write(time_elapsed())

    def fallback_export_dir() -> str:
        # an empty last_export_path (no folder ever chosen) would be the working folder
        fallback = (s.last_export_path if s.last_export_path and c.can_write_to_directory(s.last_export_path)
                    else str(paths.default_export_dir))
        os.makedirs(fallback, exist_ok=True)
        return fallback

    def invalid_model(name: str) -> None:
        """The chosen model of a model tool is not installed (deleted, renamed, from another machine):
        the console says so, and the run ends as failed with the error the dialog and the Error Log
        show."""
        command_text(reporter, tr("{name} is not a valid model.").format(name=name), "\n")
        raise RuntimeError(f"Model Missing: {name} is not a valid model. Please verify the model is present "
                           "in the models folder, or choose another model.")

    def get_audio_file_base(audio_file) -> str:
        if is_manual_ensemble:
            return base_name(inputPaths[0])
        if is_dual:
            return base_name(audio_file[0])
        return base_name(audio_file)

    ref_windows: dict = {}      # the part of each input this file ran on, for the player's references

    def record(outputs: list[StemOutput], source_file: str) -> None:
        try:
            references.attach(tool, outputs, source_file, ref_windows)
        except Exception:  # noqa: BLE001 (the player's comparison rows never stop a run)
            log.exception("results player references")
        for output in outputs:
            if tool in SINGLE_FILE_TOOLS:
                output.source_path = source_file  # Sample Mode ran on a clip, the player wants the original
            result.outputs.add(output)
            result.written_files.append(output.path)
        options.finisher.flush()    # the levels of this file's outputs, told once

    def remove_sample(audio_file, source_file) -> None:
        """Sample Mode and a processing range work on a temporary clip, dropped once the file is done."""
        if isinstance(audio_file, str) and audio_file != source_file and os.path.isfile(audio_file):
            os.remove(audio_file)

    # an empty entry (a None, a half pair) is left out here, as validate_tool_job does
    inputPaths = ([tuple(pair) for pair in (job.input_pairs or []) if pair and len(pair) == 2 and pair[0] and pair[1]]
                  if is_dual else [p for p in (job.input_paths or []) if p])
    from uvr6.inference import stop_watch

    # Stop is seen between a network's layers (a tool without a network never loads torch for it)
    stop_hook = stop_watch.start(cancel, load_torch=False)
    if "torch" in sys.modules:
        from uvr6.inference import amd_setup

        amd_setup.configure_torch()   # the AMD build on Windows (nothing in any other build)

    try:
        if is_dual and not inputPaths:
            write(tr(M.NOT_ENOUGH_ERROR_TEXT))
            return result

        if is_manual_ensemble and job.batch_plan is not None:
            from uvr6.tools.batch_ensemble import run_batch_plan

            plan = job.batch_plan
            problem = plan.validate()
            if problem:
                write(f"{problem}\n")
                return result
            row_export_dir = None
            if is_save_to_input_path:
                # Use Input Folder: every song's output goes beside that song's own first file,
                # resolved per song, never once from the first song of the batch
                def row_export_dir(row) -> str:
                    nonlocal is_output_path_writable
                    first = next((f for f in row.files if f), "")
                    folder = os.path.dirname(first)
                    if first and c.can_write_to_directory(folder):
                        return folder
                    is_output_path_writable = False
                    return fallback_export_dir()
            reporter.total_steps = 1
            reporter.iteration = 1      # one pass over the plan: set_progress_bar maps 0..1 onto the bar
            reporter.on_progress(prog_start)
            recorded_before = len(options.finisher.outputs.outputs)
            outputs: list[StemOutput] = []
            landed: list[StemOutput] = []       # each song's output the moment it is written
            try:
                outputs = run_batch_plan(plan, s, export_dir, reporter, cancel, options, export_dir_for=row_export_dir,
                                         on_output=landed.append)
            finally:
                # every song written is listed, also when a later song stops the batch: the plan's own
                # records (with their details) first, then what the finisher saw land
                listed: set[str] = set()
                for output in list(outputs) + landed + options.finisher.outputs.outputs[recorded_before:]:
                    if output.path in listed:
                        continue
                    listed.add(output.path)
                    result.outputs.add(output)
                    result.written_files.append(output.path)
            options.finisher.flush()
            reporter.on_progress(100)
            if outputs:
                write(f"{tr(M.PROCESS_COMPLETE)}{time_elapsed()}")
                result.ok = True
                state = "completed"
            else:
                write(f"\n{tr(M.PROCESS_FAILED)}")
                write(time_elapsed())
                result.ok = False
                state = "failed: no song of the plan was written"
            reporter.on_file_done(1, 1, list(result.written_files))
            return result

        if tool == c.AUTOMASHUP:
            # one remix of the AutoMashup window's songs (its main track and remix tracks are in the
            # settings, uvr6.tools.automashup_tool), written beside the main track with Use Input Folder
            from uvr6.tools.automashup_tool import STORE, automashup_run, main_track, tracks_from_settings

            handed = STORE.pending()        # Save Remix: the remix to write, beside its own main track
            main = main_track(tracks_from_settings(s))
            main_path = handed.main_path if handed is not None else (main.path if main is not None else "")
            if is_save_to_input_path and main_path:
                folder = os.path.dirname(main_path)
                if c.can_write_to_directory(folder):
                    export_dir = folder
                else:
                    is_output_path_writable = False
                    export_dir = fallback_export_dir()
            reporter.total_steps = 1
            reporter.iteration = 1
            reporter.on_progress(prog_start)
            command_text(reporter, f"{tr(M.PROCESS_STARTING_TEXT)}\n")
            outputs = automashup_run(s, export_dir, reporter, cancel, options)
            for output in outputs:
                result.outputs.add(output)
                result.written_files.append(output.path)
            options.finisher.flush()
            reporter.on_progress(100)
            if outputs:
                write(f"{tr(M.DONE)}\n")
                write(f"{tr(M.PROCESS_COMPLETE)}{time_elapsed()}")
                result.ok = True
                state = "completed"
            else:
                write(f"\n{tr(M.PROCESS_FAILED)}")
                write(time_elapsed())
            reporter.on_file_done(1, 1, list(result.written_files))
            return result

        total_files = len(inputPaths)
        reporter.total_steps = max(1, total_files)   # UVR5 true_model_count is 1 for the tools
        reporter.iteration = 0
        reporter.base_text = ""

        if tool in (c.TIME_STRETCH, c.CHANGE_PITCH):
            reporter.on_progress(prog_start)
        elif tool == c.APOLLO_RESTORE:
            from uvr6.inference import performance

            profile = performance.apply(s, keys=performance.MEMORY_KEYS[c.APOLLO_TYPE])
            if show_timings and profile.values and profile.notes:     # Verbose Mode only
                write(f"{performance.console_line(profile)}\n")
            apollo_model_data = ApolloModelData(s.apollo_model, s, paths, registry, metadata)
            choice, is_compatible_gpu = apollo_device(s)
            device = choice.device
            result.backend = choice.backend
            if not is_compatible_gpu:
                write(f"{M.DIRECT_ML_INCOM(c.APOLLO_TYPE)}...\n")
            reporter.on_progress(0)
        elif tool == c.MEDLEYVOX_SEPARATE:
            medleyvox_model_data = MedleyVoxModelData(s.medleyvox_model, s, paths, registry, metadata)
            choice, is_compatible_gpu = medleyvox_device(s)
            device = choice.device
            result.backend = choice.backend
            if not is_compatible_gpu:
                write(f"{M.DIRECT_ML_INCOM(c.MEDLEYVOX_TYPE)}...\n")
            reporter.on_progress(0)
        elif tool == c.AUDIOSR_UPSCALE:
            audiosr_model_data = AudioSRModelData(s.audiosr_model, s, paths, registry, metadata)
            choice, is_compatible_gpu = audiosr_device(s)
            device = choice.device
            result.backend = choice.backend
            if not is_compatible_gpu:
                write(f"{M.DIRECT_ML_INCOM(c.AUDIOSR_TYPE)}...\n")
            reporter.on_progress(0)
        elif tool == c.AUDIO_TO_MIDI:
            midi_model_data = MidiModelData(s.midi_model, s, paths, registry, metadata)
            choice, is_compatible_gpu = midi_device(s)
            device = choice.device
            result.backend = choice.backend
            if not is_compatible_gpu:
                write(f"{M.DIRECT_ML_INCOM(c.AUDIO_TO_MIDI)}...\n")
            reporter.on_progress(0)
        elif tool == c.UNIVERSR_UPSCALE:
            universr_model_data = UniverSRModelData(s.universr_model, s, paths, registry, metadata)
            choice, is_compatible_gpu = universr_device(s)
            device = choice.device
            result.backend = choice.backend
            if not is_compatible_gpu:
                write(f"{M.DIRECT_ML_INCOM(c.UNIVERSR_TYPE)}...\n")
            reporter.on_progress(0)
        elif tool == c.HISTORICAL_DENOISE:
            denoiser_model_data = HistoricalDenoiserModelData(s.historical_denoiser_model, s, paths, registry, metadata)
            choice, is_compatible_gpu = denoiser_device(s)
            device = choice.device
            result.backend = choice.backend
            if not is_compatible_gpu:
                write(f"{M.DIRECT_ML_INCOM(c.HISTORICAL_DENOISER_TYPE)}...\n")
            reporter.on_progress(0)
        elif is_manual_ensemble:
            if total_files <= 1:
                write(tr(M.NOT_ENOUGH_ERROR_TEXT))
                return result
            if is_save_to_input_path:
                first_file_dir = os.path.dirname(inputPaths[0])
                if c.can_write_to_directory(first_file_dir):
                    export_dir = first_file_dir
                else:
                    is_output_path_writable = False
                    export_dir = fallback_export_dir()
        elif is_dual:
            reporter.on_progress(prog_start)

        for file_num, audio_file in enumerate(inputPaths, start=1):
            cancel.check()
            timer.begin_file(os.path.basename(audio_file[0] if is_dual else audio_file))
            if is_save_to_input_path and not is_manual_ensemble:
                export_dir = os.path.dirname(audio_file[0] if is_dual else audio_file)
                # each file's folder is judged on its own: one unwritable folder does not send the
                # files after it to the fallback folder
                is_output_path_writable = True
                if not c.can_write_to_directory(export_dir):
                    is_output_path_writable = False
                    export_dir = fallback_export_dir()
            reporter.iteration += 1
            base = (100 / total_files)
            audio_file_base = get_audio_file_base(audio_file)
            base_text = process_get_baseText(total_files=total_files, file_num=total_files if multiple_files else file_num,
                                             is_dual=is_dual)
            reporter.base_text = base_text
            source_file = audio_file
            file_outputs_start = len(result.written_files)

            if is_dual or is_manual_ensemble:
                check_files = list(inputPaths) if is_manual_ensemble else list(audio_file)
                bad_files = [f for f in check_files if not verify_audio(f)[0]]
                if bad_files:
                    for file in bad_files:
                        error_text_console = f'{base_text}"{os.path.basename(file)}" {tr(M.MISSING_MESS_TEXT)}\n'
                        write(error_text_console)
                        result.failed_inputs.append(file)
                    failed_count += 1
                    if is_manual_ensemble:
                        break
                    continue   # UVR5 stopped the whole batch here, UVR6 goes on to the next pair
            else:
                ok, verify_error = verify_audio(audio_file)
                if not ok:
                    error_text_console = f'{base_text}"{os.path.basename(audio_file)}" {tr(M.MISSING_MESS_TEXT)}\n'
                    if total_files >= 2:
                        write(f"\n{error_text_console}")
                    log.warning("skipping %s: %s", audio_file, verify_error)
                    result.failed_inputs.append(audio_file)
                    failed_count += 1
                    continue

            if not is_output_path_writable:
                write(f"{base_text}: {tr(M.INPUT_DIR_FAIL_TEXT)}")

            clips: list[str] = []      # the range clips of this pair, dropped once the pair is done
            ref_windows.clear()
            if tool in SINGLE_FILE_TOOLS:
                track_range = job.ranges.get(audio_file) if job.ranges else None
                if track_range:
                    ref_windows[source_file] = (float(track_range[0]), float(track_range[1]))
                    # a range wins over Sample Mode, and the output is named for it (two ranges of one
                    # track never overwrite each other); a sample keeps UVR5's name, the track's own
                    audio_file = create_range_clip(audio_file, paths.sample_clip_dir, track_range[0], track_range[1])
                    audio_file_base = get_audio_file_base(audio_file)
                elif is_model_sample_mode:
                    try:
                        from uvr6.audio.io import sample_window

                        at, length = sample_window(audio_file, int(s.model_sample_mode_duration))
                        ref_windows[source_file] = (float(at), float(at + length))
                    except Exception:  # noqa: BLE001 (the reference then plays the whole track)
                        log.exception("sample window")
                    audio_file = create_sample(audio_file, paths.sample_clip_dir, int(s.model_sample_mode_duration))
                if audio_file != source_file:
                    made_clips[audio_file] = source_file
                    options.alias_source(audio_file, source_file)    # the clip carries the track's metadata
                write(f'{M.NEW_LINE if file_num != 1 else M.NO_LINE}{base_text}"{os.path.basename(audio_file)}".{M.NEW_LINE}')
            elif is_dual:
                text_write = (tr("Track A"), tr("Track B")) if tool in TRACK_TOOLS else (tr("Target"), tr("Reference"))
                if audio_file[0] != audio_file[1]:
                    write(f'{base_text}{text_write[0]}: "{os.path.basename(audio_file[0])}"{M.NEW_LINE}')
                    write(f'{base_text}{text_write[1]}: "{os.path.basename(audio_file[1])}"{M.NEW_LINES}')
                else:
                    write(f'{base_text}{text_write[0]} & {text_write[1]} {tr(M.SIMILAR_TEXT)}{M.NEW_LINES}')
                    continue    # skipped, and the run still completes, as in UVR5
                # the processing ranges of the pair: each side with a range runs as a
                # clip of that range, named for it, and the console says where each clip starts in
                # its track so the offsets below keep their meaning in the source timeline
                ranges = job.ranges_of_pair(file_num - 1)
                pair_files = list(audio_file)
                for side, (path, track_range) in enumerate(zip(pair_files, ranges)):
                    if track_range:
                        ref_windows[path] = (float(track_range[0]), float(track_range[1]))
                        clip = create_range_clip(path, paths.sample_clip_dir, track_range[0], track_range[1])
                        made_clips[clip] = path
                        options.alias_source(clip, path)
                        clips.append(clip)
                        pair_files[side] = clip
                        write(tr('{base_text}{track} range: {start} to {end} of "{name}"{new_line}').format(
                            base_text=base_text, track=text_write[side], start=clock_tag(track_range[0]),
                            end=clock_tag(track_range[1]), name=os.path.basename(path), new_line=M.NEW_LINE))
                if clips:
                    write(M.NEW_LINE)
                audio_file = tuple(pair_files)
            elif is_manual_ensemble:
                for n, i in enumerate(inputPaths):
                    write(tr('File {number} "{name}"{new_line}').format(number=n + 1, name=os.path.basename(i), new_line=M.NEW_LINE))
                write(M.NEW_LINE)

            if not is_dual:
                command_text(reporter, tr(M.PROCESS_STARTING_TEXT))

            outputs: list[StemOutput] = []

            if is_manual_ensemble:
                reporter.on_progress(50)
                outputs = ensemble_manual(s, inputPaths, export_dir, reporter, cancel, paths, audio_file_base, options)
                reporter.on_progress(100)
                write(tr(M.DONE))
                record(outputs, source_file)
                processed_count += 1
                reporter.on_file_done(file_num, total_files, result.written_files[file_outputs_start:])
                break

            if is_dual:
                process_complete_text = tr(M.PROCESS_COMPLETE_2)
                try:
                    if tool == c.MATCH_INPUTS:
                        outputs = match_inputs(s, audio_file, export_dir, reporter, cancel, options)
                    elif tool == c.PHASE_REPAIR:
                        outputs = phase_repair_inputs(s, audio_file, export_dir, reporter, cancel, options)
                    elif tool == c.KEY_TEMPO_MATCH:
                        command_text(reporter, f"{tr(M.PROCESS_STARTING_TEXT)}\n")
                        outputs = key_tempo_inputs(s, audio_file, export_dir, reporter, cancel, options, request=job.key_tempo,
                                                   source_pair=tuple(source_file))
                    else:
                        command_text(reporter, f"{tr(M.PROCESS_STARTING_TEXT)}\n")
                        outputs = align_inputs(s, audio_file, export_dir, reporter, cancel, options,
                                               origins=job.ranges_of_pair(file_num - 1))
                except Exception as e:
                    # a pair the tool turns down with a plain reason (no key found, a silent or too long
                    # file) is that pair's failure in a batch: its reason goes to the console and the
                    # next pair runs. UVR5 stopped the whole batch. A lone
                    # pair, and every other error (out of memory among them), still stops the run.
                    if total_files < 2 or recovery.user_message_category(e) is None:
                        raise
                    write(f"{base_text}{tr(str(e))}{M.NEW_LINES}")
                    plog.line(f"pair {file_num} not processed: {e}")
                    result.failed_inputs.extend(str(p) for p in source_file)
                    failed_count += 1
                    for clip in clips:
                        if os.path.isfile(clip):
                            os.remove(clip)
                    continue
                reporter.on_progress(base * file_num)
                write(f"{tr(M.DONE)}\n")
                for output in outputs:
                    # the player and the record want the track, not the clip it ran on
                    for clip, original in zip(audio_file, source_file):
                        if output.source_path == clip:
                            output.source_path = original
                for clip in clips:
                    if os.path.isfile(clip):
                        os.remove(clip)

            if tool in (c.TIME_STRETCH, c.CHANGE_PITCH):
                outputs = pitch_or_time_shift(s, audio_file, export_dir, reporter, cancel, tool, audio_file_base, options)
                reporter.on_progress(base * file_num)
                write(tr(M.DONE))

            if tool == c.APOLLO_RESTORE:
                if not apollo_model_data.model_status:
                    if apollo_model_data.apollo_model_name == c.CHOOSE_MODEL:
                        command_text(reporter, tr("Please choose a model!"), "\n")
                    else:
                        remove_sample(audio_file, source_file)
                        invalid_model(apollo_model_data.apollo_model_name)
                    is_apollo_fail = True
                    remove_sample(audio_file, source_file)
                    break

                outputs = apollo_process(s, audio_file, export_dir, reporter, cancel, apollo_model_data, audio_file_base,
                                         options, model_cache=model_cache, device=device)
                reporter.on_progress(base * file_num)
                write(tr(M.DONE))

            if tool == c.MEDLEYVOX_SEPARATE:
                if not medleyvox_model_data.model_status:
                    if medleyvox_model_data.medleyvox_model_name == c.CHOOSE_MODEL:
                        command_text(reporter, tr("Please choose a model!"), "\n")
                    else:
                        remove_sample(audio_file, source_file)
                        invalid_model(medleyvox_model_data.medleyvox_model_name)
                    is_apollo_fail = True
                    remove_sample(audio_file, source_file)
                    break

                outputs = medleyvox_process(s, audio_file, export_dir, reporter, cancel, medleyvox_model_data, audio_file_base,
                                            options, model_cache=model_cache, device=device)
                reporter.on_progress(base * file_num)
                write(tr(M.DONE))

            if tool == c.AUDIOSR_UPSCALE:
                if not audiosr_model_data.model_status:
                    if audiosr_model_data.audiosr_model_name == c.CHOOSE_MODEL:
                        command_text(reporter, tr("Please choose a model!"), "\n")
                    else:
                        remove_sample(audio_file, source_file)
                        invalid_model(audiosr_model_data.audiosr_model_name)
                    is_apollo_fail = True
                    remove_sample(audio_file, source_file)
                    break

                outputs = audiosr_process(s, audio_file, export_dir, reporter, cancel, audiosr_model_data, audio_file_base,
                                          options, model_cache=model_cache, device=device)
                reporter.on_progress(base * file_num)
                write(tr(M.DONE))

            if tool == c.AUDIO_TO_MIDI:
                if not midi_model_data.model_status:
                    if midi_model_data.midi_model_name == c.CHOOSE_MODEL:
                        command_text(reporter, tr("Please choose a model!"), "\n")
                    else:
                        remove_sample(audio_file, source_file)
                        invalid_model(midi_model_data.midi_model_name)
                    is_apollo_fail = True
                    remove_sample(audio_file, source_file)
                    break

                file_start = base * (file_num - 1)
                midi_files = midi_process(s, audio_file, export_dir, reporter, cancel, midi_model_data, audio_file_base,
                                          options, model_cache=model_cache, device=device, registry=registry,
                                          progress=lambda fraction, start=file_start, width=base: reporter.on_progress(start + width * fraction))
                # a MIDI file is not audio: it counts as a written file and stays out of the results player
                result.written_files.extend(midi_files)
                outputs = []
                reporter.on_progress(base * file_num)
                write(tr(M.DONE))

            if tool == c.UNIVERSR_UPSCALE:
                if not universr_model_data.model_status:
                    if universr_model_data.universr_model_name == c.CHOOSE_MODEL:
                        command_text(reporter, tr("Please choose a model!"), "\n")
                    else:
                        remove_sample(audio_file, source_file)
                        invalid_model(universr_model_data.universr_model_name)
                    is_apollo_fail = True
                    remove_sample(audio_file, source_file)
                    break

                outputs = universr_process(s, audio_file, export_dir, reporter, cancel, universr_model_data, audio_file_base,
                                           options, model_cache=model_cache, device=device)
                reporter.on_progress(base * file_num)
                write(tr(M.DONE))

            if tool == c.HISTORICAL_DENOISE:
                if not denoiser_model_data.model_status:
                    if denoiser_model_data.denoiser_model_name == c.CHOOSE_MODEL:
                        command_text(reporter, tr("Please choose a model!"), "\n")
                    else:
                        remove_sample(audio_file, source_file)
                        invalid_model(denoiser_model_data.denoiser_model_name)
                    is_apollo_fail = True
                    remove_sample(audio_file, source_file)
                    break

                outputs = historical_denoise_process(s, audio_file, export_dir, reporter, cancel, denoiser_model_data,
                                                     audio_file_base, options, model_cache=model_cache, device=device)
                reporter.on_progress(base * file_num)
                write(tr(M.DONE))

            record(outputs, source_file)
            processed_count += 1
            if isinstance(source_file, str):
                done_inputs.add(source_file)
            remove_sample(audio_file, source_file)
            reporter.on_file_done(file_num, total_files, result.written_files[file_outputs_start:])

        if failed_count and not processed_count:
            # Nothing ran. UVR5 wrote this for a single bad file, the two file tools only print the missing lines.
            if not is_dual:
                if total_files == 1 and not is_manual_ensemble:
                    write(f"{error_text_console}\n{tr(M.PROCESS_FAILED)}")
                else:
                    write(f"\n{tr(M.PROCESS_FAILED)}")
            write(time_elapsed())
            result.ok = False
            state = "failed: no input could be processed"
        elif not is_apollo_fail:
            write(f"{process_complete_text}{time_elapsed()}")
            result.ok = True
            state = "completed"
        else:
            state = "failed: the model could not run"

    except CancelledError:
        reporter.write_to_console(tr(M.PROCESS_STOPPED_BY_USER), "")
        result.cancelled = True
        state = "stopped by the user"
    except Exception as e:
        log_failure(log, "audio tool failed", e)      # as text: a kept record would keep the frames
        process_failed_text()
        result.error = keep_error(e)
        # the failure report names the model of whichever model tool ran, not Apollo's alone
        tool_model = next((data for data in (apollo_model_data, medleyvox_model_data, universr_model_data, audiosr_model_data,
                                             denoiser_model_data, midi_model_data) if data is not None), None)
        result.report = recovery.report_for(result.error, result.backend, str(getattr(tool_model, "model_basename", "") or ""))
        result.remaining_inputs = [p for p in job.input_paths if isinstance(p, str) and p not in done_inputs]
        state = f"failed: {result.report.failure.category} ({recovery.one_line(result.error)})"
        for line in result.report.log_lines():
            plog.line(line)
    finally:
        stop_hook.stop()
        if result.cancelled or result.error is not None:
            # what a pair or a file wrote before the Stop or the error (Align's Aligned before its
            # Inverted, say) is on disk: it is listed, for the track it came from
            listed = set(result.written_files)
            for output in list(options.finisher.outputs.outputs):
                if output.path in listed or not os.path.isfile(output.path):
                    continue
                listed.add(output.path)
                output.source_path = made_clips.get(output.source_path, output.source_path)
                result.outputs.add(output)
                result.written_files.append(output.path)
        options.finisher.discard()
        for clip in made_clips:
            # the clips of a file that stopped or failed are removed here
            if os.path.isfile(clip):
                try:
                    os.remove(clip)
                except OSError:
                    pass
        ended = (resources.JobEnd.FAILED if result.error is not None
                 else resources.JobEnd.STOPPED if result.cancelled else resources.JobEnd.DONE)
        plog.line(f"cache: {model_cache.settle(resources.ResourcePolicy.from_settings(s), state=ended)}")
        timer.end_job()
        timing.activate(None)
        log.debug("timing: %s", timer.summary())
        if timer.files:
            for item in timer.files:
                plog.line(f"timing: {item.line()}")
            plog.line(f"timing: {timer.summary()}")
            if show_timings:
                write("\n\n" + "\n".join(timer.console_lines()))
        from uvr6.inference import run_clock

        result.elapsed = run_clock.elapsed(stime)
        plog.end_run(f"{state} in {process_log.seconds(result.elapsed)}")
        seen: set[str] = set()
        result.written_files = [f for f in result.written_files
                                if os.path.isfile(f) and not (f in seen or seen.add(f))]
        result.outputs = result.outputs.existing()

    return result
