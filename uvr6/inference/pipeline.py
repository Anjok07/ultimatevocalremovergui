"""The separation pipeline (UVR5 MainWindow.process_start).

A SeparationJob describes what to run. run_separation() walks every input
file and every model, exactly in UVR5's order, reporting through a
ProgressReporter and stopping cleanly on its cancel token. It returns a
JobResult listing the files written.

Nothing here touches the UI. The Qt worker wraps this function, and the
CLI calls it directly.
"""
from __future__ import annotations

from uvr6.inference import progress as progress_mod

import logging
import os
import shutil
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

from uvr6 import constants as c
from uvr6.audio.io import create_range_clip, create_sample, decode_cache, remove_clip, verify_audio
from uvr6.inference import chain
from uvr6.inference import messages as M
from uvr6.inference import performance
from uvr6.inference import process_log
from uvr6.inference import recovery
from uvr6.inference import resources
from uvr6.inference import timing
from uvr6.inference.backends import separator_for
from uvr6.inference.device import clear_gpu_cache
from uvr6.inference.backends.base import ProcessData, SourceCache
from uvr6.inference.context import EnsembleSelection, JobContext, StemLabels
from uvr6.inference.ensemble import Ensembler, extract_stems
from uvr6.inference.finishing import OutputFinisher
from uvr6.inference.job import JobResult, SeparationJob, expand_input_paths, keep_error, log_failure, storage_check, validate_job  # noqa: F401 (the pipeline's public names)
from uvr6.inference.job import long_path_warning, song_folder_name  # noqa: F401
from uvr6.inference.model_cache import ModelCache
from uvr6.inference.model_data import ModelData, settings_wav_subtype
from uvr6.inference.outputs import ResultBundle, StemOutput, stem_from_filename
from uvr6.inference.progress import CancelledError, ProgressReporter
from uvr6.models.metadata import MetadataTables
from uvr6.models.registry import ModelRegistry
from uvr6.paths import AppPaths
from uvr6.settings import Settings
from uvr6.translate import tr

log = logging.getLogger(__name__)


def elapsed_text(start: float) -> str:
    """Time Elapsed of the run, processing only: a question's wait for the user is left out (run_clock)."""
    from uvr6.inference import run_clock

    return tr("Time Elapsed: {elapsed}").format(elapsed=time.strftime("%H:%M:%S", time.gmtime(int(run_clock.elapsed(start)))))


def run_header(plog: process_log.ProcessLog, settings, models: list, input_paths: list[str], profile, workflow: str) -> str:
    """The first lines of a run's block in the Process Log: what runs on what. Returns the backend."""
    from uvr6.inference import capabilities as caps
    from uvr6.inference import device as devices

    first = models[0] if models else None
    backend = recovery.backend_of(first) if first is not None else "cpu"
    try:
        choice = devices.select_device(bool(settings.is_gpu_conversion), getattr(settings, "device_set", c.DEFAULT),
                                       bool(getattr(settings, "is_use_directml", False)))
        device_text = f"{devices.backend_label(choice.backend)} ({choice.device})"
        lacking = caps.missing(choice.device) if choice.backend != "cpu" else []
    except Exception:
        device_text, lacking = backend, []
    count = len(input_paths)
    name = os.path.basename(input_paths[0]) if input_paths else ""
    plog.line(f"input: {name}" + (f" and {count - 1} more ({count} files)" if count > 1 else ""))
    for model in models:
        family = getattr(model, "process_method", "") or workflow
        if getattr(model, "mdx_model_type", None):
            family = f"{family}, {model.mdx_model_type}"
        plog.line(f"model: {getattr(model, 'model_basename', getattr(model, 'model_name', '?'))} ({family})")
    plog.line(f"backend: {device_text}" + (f", CPU fallback for {', '.join(lacking)}" if lacking else ""))
    if backend != "cpu":
        from uvr6.inference import amd_older

        older = amd_older.note()        # "" on every card but an RX 5000 or RX 6000 on the ROCm build
        if older:
            plog.line(f"note: {older}")
    plog.line(f"profile: {profile.describe()}" if profile is not None else "profile: none")
    return backend


def default_stem_labels(job: SeparationJob, models: list[ModelData]) -> StemLabels:
    """What the "Only" checkboxes would say for this run."""
    if job.process_method == c.ENSEMBLE_MODE:
        if job.ensemble.is_4_stem or job.ensemble.is_multi_stem:
            return StemLabels()
        return StemLabels.for_stem(job.ensemble.primary_stem, job.ensemble.secondary_stem)
    if job.process_method == c.DEMUCS_ARCH_TYPE:
        return StemLabels.for_stem(job.settings.demucs_stems if job.settings.demucs_stems != c.ALL_STEMS else None)
    if models and models[0].model_status:
        model = models[0]
        if model.process_method == c.MDX_ARCH_TYPE and model.mdx_stem_count >= 3:
            return StemLabels.for_stem(job.settings.mdx_stems if job.settings.mdx_stems != c.ALL_STEMS else None)
        return StemLabels.for_stem(model.primary_stem)
    return StemLabels()


def build_context(job: SeparationJob, paths: AppPaths, registry: ModelRegistry, metadata: MetadataTables) -> JobContext:
    ctx = JobContext(paths=paths, registry=registry, metadata=metadata, process_method=job.process_method,
                     ensemble=job.ensemble, param_resolver=job.param_resolver)
    if job.stem_labels is not None:
        ctx.stem_labels = job.stem_labels
    else:
        # The labels depend on the main model's stems, so resolve it once with a dry check.
        probe_ctx = JobContext(paths=paths, registry=registry, metadata=metadata, process_method=job.process_method,
                               ensemble=job.ensemble)
        probe = assemble_models(job, probe_ctx, is_dry_check=True)
        ctx.stem_labels = default_stem_labels(job, probe)
    return ctx


def assemble_models(job: SeparationJob, ctx: JobContext, is_dry_check: bool = False) -> list[ModelData]:
    """UVR5 assemble_model_data for a run."""
    s = job.settings
    if job.process_method == c.ENSEMBLE_MODE:
        return [ModelData(tag, s, ctx, is_dry_check=is_dry_check) for tag in job.ensemble.selected_models]
    if job.process_method == c.VR_ARCH_PM:
        return [ModelData(s.vr_model, s, ctx, c.VR_ARCH_TYPE, is_dry_check=is_dry_check)]
    if job.process_method == c.MDX_ARCH_TYPE:
        return [ModelData(s.mdx_net_model, s, ctx, c.MDX_ARCH_TYPE, is_dry_check=is_dry_check)]
    if job.process_method == c.DEMUCS_ARCH_TYPE:
        return [ModelData(s.demucs_model, s, ctx, c.DEMUCS_ARCH_TYPE, is_dry_check=is_dry_check)]
    raise ValueError(f"process method {job.process_method!r} is not a separation method")


def all_model_names(models: list[ModelData]) -> list:
    """UVR5 cached_source_model_list_check: every model basename that will run,
    so a model used twice in one file can reuse its sources."""
    def primary(pm):
        return [m.model_basename if m.process_method == pm else None for m in models]

    def secondary(pm):
        return [m.secondary_model.model_basename if m.is_secondary_model_activated and m.process_method == pm and m.secondary_model is not None else None for m in models]

    names = primary(c.VR_ARCH_TYPE) + primary(c.MDX_ARCH_TYPE) + primary(c.DEMUCS_ARCH_TYPE)
    names += secondary(c.VR_ARCH_TYPE) + secondary(c.MDX_ARCH_TYPE)
    demucs_secondary = secondary(c.DEMUCS_ARCH_TYPE)
    for model in models:
        if model.process_method == c.DEMUCS_ARCH_TYPE and model.is_demucs_4_stem_secondaries:
            if not model.is_4_stem_ensemble:
                demucs_secondary = model.secondary_model_4_stem_model_names_list
                break
            demucs_secondary = demucs_secondary + list(model.secondary_model_4_stem_model_names_list)
    names += demucs_secondary
    names += [model.pre_proc_model.model_basename if model.pre_proc_model else None for model in models]
    return names


@dataclass
class _FileRun:
    """One input of a run: what the per model and the merge steps need to know about it."""
    num: int
    source_path: str            # the file the user chose
    audio_file: str             # the file the models read (a sample clip in Sample Mode)
    export_path: str            # where this file's stems go (the ensemble run folder for ensembles)
    save_dir: str               # where the merged ensemble outputs go (the input folder with Save to Input Path)
    base: str = ""              # UVR5's audio_file_base before the model name is added
    source_cache: SourceCache = field(default_factory=SourceCache)
    outputs_start: int = 0      # index into result.written_files when the file began
    ok: bool = True
    error_text: str = ""
    verify_error: str = ""      # why the input could not be read (for the Error Log)
    clock:timing.FileTiming | None = None
    finished: bool = False      # its outputs are written (a failed run reports the rest as remaining)


SCHEDULE_AUTO = "auto"
SCHEDULE_FILE = "file"      # file by file, every model per file (UVR5's order)
SCHEDULE_MODEL = "model"    # model by model over every file, then the merges (ensemble batches)

# A model by model ensemble keeps every file's per model stems on disk until the merges. The
# estimate below is checked against the free space of the folder they go to, keeping this much
# free for the merged outputs and everything else on the drive.
DISK_SAFETY_MARGIN = 2 * 1024 ** 3
_BYTES_PER_SAMPLE = {"PCM_U8": 1, "PCM_16": 2, "PCM_24": 3, "PCM_32": 4, "FLOAT": 4, "DOUBLE": 8}


def ensemble_temp_estimate(input_paths: list[str], models: list[ModelData], wav_subtype: str,
                           is_4_stem: bool, sample_seconds: float | None = None,
                           ranges: dict[str, tuple[float, float]] | None = None) -> int:
    """Bytes the per model stems of a model by model ensemble take at their peak: every file, every
    model, every stem the model writes, as 44.1 kHz stereo WAV in the job's sample format. A track
    with a processing range counts for its range, the others for their length or the sample clip."""
    from uvr6.audio.io import get_duration

    seconds = 0.0
    for path in input_paths:
        track_range = ranges.get(path) if ranges else None
        if track_range:
            seconds += max(0.0, float(track_range[1]) - float(track_range[0]))
            continue
        try:
            duration = float(get_duration(path))
        except Exception:
            duration = 600.0    # unreadable here: assume a long track, the verification later says more
        if sample_seconds is not None:
            duration = min(duration, float(sample_seconds))
        seconds += duration
    stems_per_model = 0
    for model in models:
        if is_4_stem:
            stems_per_model += max(4, len(getattr(model, "demucs_source_list", None) or ()) or 4)
        else:
            stems_per_model += 2
    bytes_per_second = 44100 * 2 * _BYTES_PER_SAMPLE.get(wav_subtype, 4)
    return int(seconds * bytes_per_second * stems_per_model)


def free_disk_bytes(folder: str | os.PathLike) -> int:
    """Free bytes on the drive that holds ``folder`` (the nearest existing parent)."""
    path = Path(folder)
    while not path.exists() and path.parent != path:
        path = path.parent
    return shutil.disk_usage(str(path)).free


def choose_ensemble_schedule(estimate_bytes: int, free_bytes: int, margin: int = DISK_SAFETY_MARGIN) -> tuple[str, str]:
    """Model by model when the per model stems fit with the margin to spare, file by file otherwise.
    Returns the schedule and the reason, for the log and the timings."""
    mb = 1024 ** 2
    if estimate_bytes + margin <= free_bytes:
        return SCHEDULE_MODEL, (f"model by model: the per model stems need about {estimate_bytes // mb} MB, "
                                f"{free_bytes // mb} MB free, {margin // mb} MB kept in reserve")
    return SCHEDULE_FILE, (f"file by file: the per model stems of a model by model run would need about "
                           f"{estimate_bytes // mb} MB with {free_bytes // mb} MB free ({margin // mb} MB kept in reserve)")


def _fresh_alternates(paths) -> str:
    """This process's folder for the second versions of outputs (the instrumental before the
    De-mudder), emptied: only the latest run's are kept. "" when it cannot be made (then none are
    kept, and the run is otherwise the same)."""
    import shutil

    try:
        folder = paths.alternates_dir
        if folder.parent.parent != paths.temp_dir:
            return ""
        if folder.is_dir() and not folder.is_symlink():
            shutil.rmtree(folder, ignore_errors=True)
        folder = folder / f"{time.time_ns():x}"
        folder.mkdir(parents=True, exist_ok=True)
        return str(folder)
    except (OSError, AttributeError) as e:
        log.debug("no folder for second versions of outputs: %s", e)
        return ""


def _run_start_line(settings, models, profile, backend) -> str:
    device = profile.device
    free = f"{device.free_bytes / 2 ** 30:.1f}" if getattr(device, "free_bytes", -1) >= 0 else "?"
    total = f"{device.memory_bytes / 2 ** 30:.1f}" if device.memory_bytes else "?"
    names = ", ".join(str(getattr(m, "model_basename", "") or getattr(m, "model_name", "")) for m in list(models)[:6])
    value = lambda key: getattr(settings, key, "?")  # noqa: E731
    return (f"models [{names}] on {backend} ({device.name}), profile {profile.profile}, batch size "
            f"{value('batch_size')} / {value('mdx_batch_size')}, segment {value('mdx_segment_size')}, "
            f"overlap {value('overlap_mdx23')}, GPU memory free {free} of {total} GiB")


def run_separation(job: SeparationJob, paths: AppPaths, registry: ModelRegistry, metadata: MetadataTables,
                   reporter: ProgressReporter, model_cache: ModelCache | None = None,
                   schedule: str = SCHEDULE_AUTO) -> JobResult:
    """Run every input through every model of the job and write the stems.

    A single model runs file by file. An ensemble over several files runs model by
    model: every file goes through the first model, then every file through the
    second, so each network is loaded once per job instead of once per file (the
    cache holds one network, as UVR5 kept one on the device). The files are merged
    afterwards in their original order, so the written files, the results and the
    progress are the same as the file by file order would give. ``schedule`` forces
    one order or the other."""
    s = job.settings
    stime = time.perf_counter()
    result = JobResult(ok=False)
    model_cache = model_cache if model_cache is not None else ModelCache()
    is_ensemble = False
    is_model_sample_mode = s.model_sample_mode
    is_save_to_input_path = s.is_save_to_input_path
    ensemble = None
    finisher = None
    files: list[_FileRun] = []
    # The main console is for the user: the details (the profile's choices, the schedule, the stage
    # timings, the finishing details) show there only when asked. The Process Log
    # gets them always. Synchronizing the device at every stage end is a benchmark's business: the
    # timings of a normal run read the host clock and nothing else.
    details = bool(getattr(s, "is_show_timings", False))
    timer = timing.JobTiming(sync=bool(getattr(s, "is_benchmark_mode", False)))
    result.timings = timer
    timing.activate(timer)
    plog = process_log.LOG
    workflow = "Ensemble" if job.process_method == c.ENSEMBLE_MODE else "Separation"
    plog.begin_run(workflow, str(job.process_method) if job.process_method != c.ENSEMBLE_MODE else
                   f"{len(job.ensemble.selected_models) if job.ensemble is not None else 0} models, {job.ensemble.algorithm if job.ensemble is not None else ''}")
    current: dict = {"run": None, "model": None}     # the file and the model in progress, for the error report
    state = "failed"
    guarding = False        # a GPU run is marked as in progress (uvr6.inference.gpu_guard)
    from uvr6.inference import amd_setup, stop_watch

    amd_setup.configure_torch()       # the AMD build on Windows (nothing in any other build)
    stop_hook = stop_watch.start(reporter.cancel_token)     # Stop is seen between a network's layers

    try:
        # the performance profile: the batch sizes (and the segments under Conservative Memory) this
        # device gets, written into the job's copy of the settings before the models read them
        profile = performance.apply(s)
        result.profile = profile
        if hasattr(reporter, "begin_run"):
            reporter.begin_run(details)
        if details and ((profile.values and profile.notes) or getattr(profile, "policy", "")):
            reporter.write_to_console(f"{performance.console_line(profile)}\n", "")
        elif getattr(profile, "caution", ""):
            reporter.write_to_console(f"{tr(M.SEGMENT_BY_HAND) if 'Segment Size' in profile.caution else tr(M.LOW_GPU_MEMORY)}\n", "")
        from uvr6.inference import device as devices
        from uvr6.inference import gpu_guard

        # GPU Safe Mode (uvr6.inference.gpu_guard): what this run does to go easy on the card
        protection = gpu_guard.decide(s, profile.device, paths)
        result.protection = protection
        gpu_guard.apply_batches(s, protection)
        if protection.console_line():
            reporter.write_to_console(f"{tr(M.GPU_SAFE_MODE_ON)}\n", "")
            progress_mod.detail(reporter, protection.console_line())
            progress_mod.point_to_log(reporter)
        card = devices.unsupported_card(bool(getattr(s, "is_gpu_conversion", False)), getattr(s, "device_set", c.DEFAULT),
                                        bool(getattr(s, "is_use_directml", False)))
        if card:
            reporter.write_to_console(f"{tr(M.GPU_UNSUPPORTED).format(card)}\n{tr(M.GPU_UNSUPPORTED_NOTE)}\n", "")
            plog.line(f"device: {card} is not supported by this build of torch, the CPU is used")
        if devices.gpu_failed() and bool(getattr(s, "is_gpu_conversion", False)):
            reporter.write_to_console(f"{tr(M.GPU_STOPPED)}\n", "")
        ctx = build_context(job, paths, registry, metadata)
        models = assemble_models(job, ctx)
        wav_type_set = settings_wav_subtype(s)
        result.backend = run_header(plog, s, models, list(job.input_paths), profile, workflow)
        # one line on disk before the first call to the device: if the machine stops here, the log
        # still says which run was starting, on what, and with how much memory free
        start_line = _run_start_line(s, models, profile, result.backend)
        log.info("run starting: %s", start_line)
        if profile.device.is_gpu:
            # the file that says a GPU run is in progress: if the machine stops here, the next run
            # finds it. Then the memory guard and the rest between chunks, when the mode asks.
            first = models[0] if models else None
            gpu_guard.begin_run(paths, start_line, str(getattr(first, "model_basename", "") or getattr(first, "model_name", "") or ""))
            guarding = True
            gpu_guard.limit_memory(s, protection)
            if protection.rest_share:
                reporter.rest = gpu_guard.Rest(protection.rest_share)
            plog.line(protection.log_line())

        for model in models:
            if not model.model_status:
                why = getattr(model, "config_problem", "")
                if why:
                    # its config was refused for a number no model has: the Error Log names the number
                    raise RuntimeError(f"Model Missing: {model.model_name} has a config UVR does not use. {why}")
                raise RuntimeError(f"Model Missing: {model.model_name} was not found or has no settings. "
                                   "Please verify the model is present in the models folder.")

        # the last stage of every stem: the output levels, the WAV, the output format, the record
        finisher = OutputFinisher.from_settings(s, written=result.written_files, outputs=result.outputs,
                                               reporter=reporter, show_details=details,
                                               alternate_dir=(_fresh_alternates(paths)
                                                              if getattr(job, "keep_alternates", True) else ""))
        result.levels = finisher.levels
        result.output_policy = finisher.policy
        # an output never takes the place of a file this run reads: Replace on one keeps both
        finisher.policy.protect(job.input_paths)

        if job.process_method == c.ENSEMBLE_MODE:
            # with Save to Input Path the run folders go beside each input (prepare), never an
            # empty one in the export folder
            ensemble = Ensembler(s, paths, job.ensemble, wav_type_set, is_save_input_dir=bool(is_save_to_input_path),
                                 finisher=finisher)
            is_ensemble = True

        list_all_models = all_model_names(models)
        # the name each ensemble model's stems carry in the run folder: its file name, numbered when
        # two models share one (VR_Models/X.pth and MDX_Net_Models/X.onnx), so neither overwrites the other
        basename_counts: dict = {}
        for mm in models:
            basename_counts[mm.model_basename] = basename_counts.get(mm.model_basename, 0) + 1

        def ensemble_file_tag(model_num: int, model: ModelData) -> str:
            name = str(model.model_basename)
            return name if basename_counts.get(model.model_basename, 0) <= 1 else f"{name}_{model_num}"

        if is_ensemble and job.ensemble.weights and len(models) == len(job.ensemble.selected_models):
            # how many times each model counts in an average, by the name its stems carry
            ensemble.file_weights = {ensemble_file_tag(model_num, mm): job.ensemble.weight_of(tag) for model_num, (mm, tag)
                                     in enumerate(zip(models, job.ensemble.selected_models), start=1)}

        true_model_4_stem_count = sum(mm.demucs_4_stem_added_count if mm.process_method == c.DEMUCS_ARCH_TYPE else 0 for mm in models)
        # two steps per model that really runs a Pre-process Model (Demucs or a multi-stem model with
        # Vocals): the vocal model's run and the run on its instrumental. The flag alone is also set
        # on models that never get one (a two stem model in an ensemble), so it is not counted.
        true_model_pre_proc_model_count = sum(2 if getattr(mm, "pre_proc_model", None) is not None else 0 for mm in models)
        true_model_count = (sum(2 if mm.is_secondary_model_activated else 1 for mm in models)
                            + true_model_4_stem_count + true_model_pre_proc_model_count + chain.determine_voc_split(s, ctx, models))

        input_paths = list(job.input_paths)
        total = len(input_paths)
        reporter.total_steps = max(1, true_model_count * total)
        reporter.iteration = 0

        # nothing the user asked for is skipped without a word (see chain.missing_enhancement_notes)
        result.notes = chain.missing_enhancement_notes(s, ctx, models)
        for text in result.notes:
            # the console gets the first sentence (what happens in this run), the Process Log all of it
            reporter.write_to_console(tr("Note: {note}\n").format(note=chain.short_note(chain.shown(text))), "")
            plog.line(f"note: {text}")

        def prepare(file_num: int, audio_file: str) -> _FileRun:
            """Verify the input, cut the sample clip, settle its export folder and base name."""
            run = _FileRun(num=file_num, source_path=audio_file, audio_file=audio_file,
                           export_path=ensemble.ensemble_folder_name if is_ensemble else s.export_path,
                           save_dir=s.export_path, outputs_start=len(result.written_files))
            base_text = tr("File {file_num}/{total} ").format(file_num=file_num, total=total)
            reporter.base_text = base_text
            ok, verify_error = verify_audio(audio_file)
            if not ok:
                run.error_text = f'{base_text}"{os.path.basename(audio_file)}" {tr(M.MISSING_MESS_TEXT)}\n'
                run.verify_error = verify_error
                if total >= 2:
                    reporter.write_to_console(f"\n{run.error_text}", "")
                log.warning("skipping %s: %s", audio_file, verify_error)
                reporter.iteration += true_model_count
                result.failed_inputs.append(audio_file)
                run.ok = False
                return run
            if finisher is not None:
                finisher.prefetch_tags(audio_file)    # the source's tags on a thread, beside the model load and the first chunks
            track_range = job.ranges.get(audio_file) if job.ranges else None
            if track_range:
                # an explicit range wins over Sample Mode for this track
                run.audio_file = create_range_clip(audio_file, paths.sample_clip_dir, track_range[0], track_range[1])
            elif is_model_sample_mode:
                run.audio_file = create_sample(audio_file, paths.sample_clip_dir, int(s.model_sample_mode_duration))
            if run.audio_file != audio_file and finisher is not None:
                finisher.alias_source(run.audio_file, audio_file)    # the clip carries the track's metadata
            reporter.write_to_console(f'{M.NEW_LINE if file_num != 1 else M.NO_LINE}{base_text}"{os.path.basename(run.audio_file)}".{M.NEW_LINE}', "")

            if is_save_to_input_path:
                audiofile_path = os.path.dirname(audio_file)
                if not c.can_write_to_directory(audiofile_path):
                    # an empty last_export_path (no folder ever chosen) would be the working folder
                    fallback = (s.last_export_path if s.last_export_path and c.can_write_to_directory(s.last_export_path)
                                else str(paths.default_export_dir))
                    os.makedirs(fallback, exist_ok=True)
                    audiofile_path = fallback
                    reporter.write_to_console(tr(M.INPUT_DIR_FAIL_TEXT))
                s.export_path = audiofile_path
                run.save_dir = audiofile_path
                run.export_path = ensemble.save_to_input_dir_ensemble(audiofile_path) if is_ensemble else audiofile_path

            base = f"{file_num}_{os.path.splitext(os.path.basename(run.audio_file))[0]}"
            run.base = base if not s.is_testing_audio or is_ensemble else f"{round(time.time())}_{base}"
            return run

        def run_model(run: _FileRun, current_model_num: int, current_model: ModelData) -> None:
            """One model over one file: UVR5's inner loop body."""
            reporter.check_cancelled()
            reporter.iteration += 1
            reporter.base_text = tr("File {file_num}/{total} ").format(file_num=run.num, total=total)
            current["run"], current["model"] = run, current_model

            if is_ensemble:
                reporter.write_to_console(tr("Ensemble Mode - {model_basename} - Model {current_model_num}/{count}").format(
                    model_basename=current_model.model_basename, current_model_num=current_model_num, count=len(models)) + M.NEW_LINES, "")
            if not current_model.is_direct_ml_compatible:
                reporter.write_to_console(f"{M.DIRECT_ML_INCOM(current_model.mdx_model_type)}.\n")
            if not current_model.is_mps_compatible:
                reporter.write_to_console(f"{M.MPS_INCOM(current_model.mdx_model_type)}.\n")

            model_name_text = f"({current_model.model_basename})" if not is_ensemble else ""
            reporter.write_to_console(f"{tr(M.LOADING_MODEL_TEXT)} {model_name_text}...")

            audio_file_base = run.base if not is_ensemble else f"{run.base}_{ensemble_file_tag(current_model_num, current_model)}"
            if not is_ensemble:
                audio_file_base = audio_file_base if not s.is_add_model_name else f"{audio_file_base}_{current_model.model_basename}"

            export_path = run.export_path
            if s.is_create_model_folder and not is_ensemble:
                # this file's own folder (Use Input Folder resolves it per file in prepare), never
                # the shared settings' export path, which a batch prepared ahead may have moved on
                export_path = os.path.join(Path(run.save_dir), current_model.model_basename, song_folder_name(run.audio_file))
                os.makedirs(export_path, exist_ok=True)

            process_data = ProcessData(
                export_path=export_path,
                audio_file_base=audio_file_base,
                audio_file=run.audio_file,
                reporter=reporter,
                source_cache=run.source_cache,
                list_all_models=list_all_models,
                is_ensemble_master=is_ensemble,
                is_4_stem_ensemble=bool(is_ensemble and job.ensemble.main_stem in [c.FOUR_STEM_ENSEMBLE, c.MULTI_STEM_ENSEMBLE]),
                model_cache=model_cache,
                written_files=result.written_files,
                outputs=result.outputs,
                finisher=finisher,
            )

            # the recoveries: a device that cannot hold the model's batch or segment gets a smaller
            # one and another go (performance.oom_fallback), and a recognized hardware limitation of
            # an accelerator gets one run of the same model on the CPU (recovery), the console and
            # the Process Log told each time
            started = time.perf_counter()
            mark = finisher.mark()

            def attempt():
                # a rerun starts from what the model's first attempt found: the stems a failed attempt
                # already wrote go, so nothing is written twice
                finisher.rollback(mark)
                return separator_for(current_model, process_data).separate()

            recovery.run_model_with_recovery(attempt, current_model,
                                             reporter=reporter, clear_cache=clear_gpu_cache, process_log=plog)
            # processing only, as the run's total: the time a question waited on the user is left out (run_clock)
            from uvr6.inference import run_clock

            plog.line(f"file {run.num}/{total} {os.path.basename(run.audio_file)}: {current_model.model_basename} "
                      f"in {process_log.seconds(run_clock.elapsed(started))}")

            if is_ensemble:
                reporter.write_to_console("\n", "")

        def merge(run: _FileRun) -> None:
            """Ensemble the per model stems of one file into its final outputs."""
            reporter.base_text = tr("File {file_num}/{total} ").format(file_num=run.num, total=total)
            if is_save_to_input_path:
                # the merged files of this input go beside it (the per model files are already in its run folder)
                ensemble.save_to_input_dir_ensemble(run.save_dir)
            reporter.write_to_console(tr(M.ENSEMBLING_OUTPUTS))

            # the merged outputs go through the finisher (levels, format, the record); what comes back
            # is the per model files kept by Save All Outputs, recorded under their models
            def merged(kept: list[str]) -> None:
                for path in kept:
                    result.written_files.append(path)
                    result.outputs.add(StemOutput(source_path=run.audio_file, stem=stem_from_filename(path) or "", path=path,
                                                  group=model_of_kept_file(path), model_name=model_of_kept_file(path)))

            def model_of_kept_file(path: str) -> str:
                """The model a kept per model file came from (its name carries the model, UVR5's way)."""
                name = os.path.basename(path)
                for model in sorted((m.model_basename for m in models), key=len, reverse=True):
                    if f"_{model}_" in name:
                        return model
                return ""

            export_path = run.export_path
            with timing.stage(timing.ENSEMBLE_MERGE):
                if job.ensemble.main_stem in [c.FOUR_STEM_ENSEMBLE, c.MULTI_STEM_ENSEMBLE]:
                    for output_stem in extract_stems(run.base, export_path):
                        merged(ensemble.ensemble_outputs(run.base, export_path, output_stem, run.audio_file, is_4_stem=True))
                else:
                    if not s.is_secondary_stem_only:
                        merged(ensemble.ensemble_outputs(run.base, export_path, c.PRIMARY_STEM, run.audio_file))
                    if not s.is_primary_stem_only:
                        merged(ensemble.ensemble_outputs(run.base, export_path, c.SECONDARY_STEM, run.audio_file))
                        merged(ensemble.ensemble_outputs(run.base, export_path, c.SECONDARY_STEM, run.audio_file, is_inst_mix=True))
            reporter.write_to_console(tr(M.DONE), "")

        def finish(run: _FileRun) -> None:
            finisher.flush()    # the stems held for one linked gain are written now, and the levels reported
            if run.audio_file != run.source_path and os.path.isfile(run.audio_file):
                remove_clip(run.audio_file)   # the sample clip or the range clip, never the source
            # No allocator purge here: the cached blocks are exactly what the next file reuses.
            # The model cache purges when it drops a model, and the job purges when it ends.
            timer.end_file()
            run.finished = True
            if run.clock is not None:
                log.debug("timing: %s", run.clock.line())
                plog.line(f"timing: {run.clock.line()}")
            # The file's cached sources (the mix and the stems a model used twice kept for the
            # other separators of this file) are only read by separators built for this file,
            # all of which have run by now: released here, so a batch does not keep every
            # finished file's stems until the job ends.
            run.source_cache.clear()
            reporter.on_file_done(run.num, total, result.written_files[run.outputs_start:])

        if schedule == SCHEDULE_AUTO:
            if is_ensemble and total > 1:
                # the per model stems of every file wait on disk for the merges: make sure they fit
                is_4 = job.ensemble.main_stem in [c.FOUR_STEM_ENSEMBLE, c.MULTI_STEM_ENSEMBLE]
                estimate = ensemble_temp_estimate(input_paths, models, wav_type_set, is_4,
                                                  float(s.model_sample_mode_duration) if is_model_sample_mode else None,
                                                  ranges=job.ranges)
                chosen, reason = choose_ensemble_schedule(estimate, free_disk_bytes(ensemble.ensemble_folder_name))
                model_major = chosen == SCHEDULE_MODEL
            else:
                model_major = False
                reason = "file by file: one input" if is_ensemble else "file by file: one model"
        else:
            model_major = schedule == SCHEDULE_MODEL and is_ensemble
            reason = f"{'model by model' if model_major else 'file by file'}: as asked"
        result.schedule = SCHEDULE_MODEL if model_major else SCHEDULE_FILE
        result.schedule_reason = reason
        timer.note = reason
        if is_ensemble and total > 1:
            log.info("ensemble schedule %s", reason)
            plog.line(f"schedule: {reason}")
            if details:
                reporter.write_to_console(f"Ensemble schedule: {reason}\n", "")
        if not model_major:
            # file by file, UVR5's order
            for file_num, audio_file in enumerate(input_paths, start=1):
                reporter.check_cancelled()
                clock = timer.begin_file(os.path.basename(audio_file))
                run = prepare(file_num, audio_file)
                run.clock = clock
                files.append(run)
                if not run.ok:
                    timer.end_file()
                    continue
                # A file that runs more than one model (a secondary model, a pre process model, a
                # vocal splitter, the 4 stem secondaries, the models of a file by file ensemble) is
                # decoded once: the later models get the same array from memory, and the entries go
                # when its models are done (uvr6.audio.io.decode_cache). A single model file keeps
                # its one decode and pays nothing.
                decode_once = decode_cache() if true_model_count > 1 else nullcontext()
                with decode_once:
                    for current_model_num, current_model in enumerate(models, start=1):
                        run_model(run, current_model_num, current_model)
                if is_ensemble:
                    merge(run)
                finish(run)
        else:
            # model by model: each network is loaded once for the whole batch
            for file_num, audio_file in enumerate(input_paths, start=1):
                reporter.check_cancelled()
                clock = timer.begin_file(os.path.basename(audio_file))
                run = prepare(file_num, audio_file)
                run.clock = clock
                timer.pause_file()
                files.append(run)
            for current_model_num, current_model in enumerate(models, start=1):
                for run in files:
                    if run.ok:
                        timer.resume_file(run.clock)
                        run_model(run, current_model_num, current_model)
                        timer.pause_file()
            for run in files:
                if run.ok:
                    timer.resume_file(run.clock)
                    merge(run)
                    finish(run)

        if is_ensemble:
            ensemble.remove_empty_run_folder()

        if files and not any(f.ok for f in files):
            # no input could be read: the run failed, with an error the dialog and the Error Log
            # show (the console's "please see error log" points at something). A batch with only
            # unreadable inputs is no success either.
            if total == 1:
                reporter.write_to_console(files[0].error_text, "")
                raise RuntimeError(f'Error opening "{os.path.basename(files[0].source_path)}": the file is missing or '
                                   f"corrupted, or UVR cannot read its format. ({files[0].verify_error})")
            raise RuntimeError(f"Error opening the inputs: none of the {len(files)} files could be read. They are missing "
                               f"or corrupted, or UVR cannot read their format. (First file: "
                               f'"{os.path.basename(files[0].source_path)}", {files[0].verify_error})')
        else:
            reporter.set_progress_bar(1.0)
            reporter.write_to_console(tr(M.PROCESS_COMPLETE), "")
            reporter.write_to_console(elapsed_text(stime), "")
            result.ok = True
            state = "completed"

    except CancelledError:
        reporter.write_to_console(tr(M.PROCESS_STOPPED_BY_USER), "")
        result.cancelled = True
        state = "stopped by the user"
    except Exception as e:
        log_failure(log, "separation failed", e)      # as text: a kept record would keep the frames
        reporter.write_to_console(f"\n\n{tr(M.PROCESS_FAILED)}", "")
        reporter.write_to_console(elapsed_text(stime), "")
        getattr(e, "__dict__", {}).pop("uvr_model_data", None)     # the out of memory recovery's note of the model, not kept
        result.error = keep_error(e)     # the traceback as text: its frames would keep the network alive
        model = current["model"]
        result.report = recovery.report_for(result.error, result.backend,
                                            str(getattr(model, "model_basename", "")) if model is not None else "")
        done = {f.source_path for f in files if f.ok and f.finished}
        result.remaining_inputs = [p for p in job.input_paths if p not in done]
        state = f"failed: {result.report.failure.category} ({recovery.one_line(result.error)})"
        for line in result.report.log_lines():
            plog.line(line)
    finally:
        stop_hook.stop()
        if guarding:
            # the run ended in a way UVR saw (done, stopped, an error it caught): not a crash
            from uvr6.inference import gpu_guard as _guard

            rest = getattr(reporter, "rest", None)
            if rest is not None and rest.pauses:
                plog.line(f"GPU Safe Mode: rested the card {rest.rested:.1f} s in {rest.pauses} pauses")
            reporter.rest = None
            _guard.release_memory()
            _guard.end_run(paths)
        if finisher is not None:
            finisher.discard()      # stems parked for a linked gain by a run that did not finish
        if is_ensemble and ensemble is not None and (result.cancelled or result.error is not None):
            ensemble.discard_run_folder()   # the per model stems of a run that will never be merged
        # sample and range clips of files that never finished (a stop, an error) do not pile up,
        # and neither do their cached sources
        for run in files:
            run.source_cache.clear()
            if run.audio_file != run.source_path and os.path.isfile(run.audio_file):
                try:
                    remove_clip(run.audio_file)
                except OSError:
                    pass
        # The job owns the one purge of a run. The cache settles by how the run ended (the resource
        # policy): done or stopped keeps the networks and the allocator's blocks unless
        # memory pressure or the Conservative Memory profile says otherwise, a failure releases
        # everything and purges, an out of memory error's leftovers included. The error path above
        # does not purge on its own (that would do the same work twice).
        ended = (resources.JobEnd.FAILED if result.error is not None
                 else resources.JobEnd.STOPPED if result.cancelled else resources.JobEnd.DONE)
        plog.line(f"cache: {model_cache.settle(resources.ResourcePolicy.from_settings(s), state=ended)}")
        timer.end_job()
        timing.activate(None)
        log.debug("timing: %s", timer.summary())
        if timer.files:
            plog.line(f"timing: {timer.summary()}")
            if details:
                reporter.write_to_console("\n\n" + "\n".join(timer.console_lines()), "")
        from uvr6.inference import run_clock

        result.elapsed = run_clock.elapsed(stime)
        plog.end_run(f"{state} in {process_log.seconds(result.elapsed)}")
        # Ensemble runs delete their per model files unless Save All Outputs is on.
        seen: set[str] = set()
        result.written_files = [f for f in result.written_files
                                if os.path.isfile(f) and not (f in seen or seen.add(f))]
        seen_outputs: set[str] = set()
        result.outputs = ResultBundle([o for o in result.outputs.outputs
                                       if os.path.isfile(o.path) and not (o.path in seen_outputs or seen_outputs.add(o.path))])

    return result
