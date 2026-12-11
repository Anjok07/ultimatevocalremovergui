"""What a separation job is, and the checks a window makes before starting one.

These are the pieces of the pipeline the window needs while it is being built: a dataclass to
describe a run, the input expansion, the free space and settings checks. They live here, away
from the pipeline, so importing them costs nothing. The pipeline itself (``uvr6.inference.pipeline``)
pulls in torch and every backend, and the window imports it only when the first job starts,
on the worker thread (the first paint does not wait for torch).
"""
from __future__ import annotations

import logging
import os
import shutil
import traceback
from dataclasses import dataclass, field

from uvr6 import constants as c
from uvr6.inference import timing
from uvr6.inference.context import EnsembleSelection, StemLabels
from uvr6.inference.outputs import ResultBundle
from uvr6.settings import Settings
from uvr6.translate import tr


@dataclass
class SeparationJob:
    settings: Settings
    input_paths: list[str]
    process_method: str
    ensemble: EnsembleSelection = field(default_factory=EnsembleSelection)
    stem_labels: StemLabels | None = None
    param_resolver: object = None
    # input path -> (start, end) seconds: the part of that track to process (the Input Manager's
    # range). A track with a range is cut to it, non destructively, and Sample Mode is not applied
    # to it. Tracks without a range follow Sample Mode.
    ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    # False for a separation a tool runs inside itself (uvr6.audio.stem_cache): it keeps no
    # version from before the De-mudder and leaves the last run's alone
    keep_alternates: bool = True


@dataclass
class JobResult:
    ok: bool
    written_files: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)                        # what was asked for and could not be done (a model not installed)
    failed_inputs: list[str] = field(default_factory=list)
    elapsed: float = 0.0
    error: BaseException | None = None
    cancelled: bool = False
    settings_dump: str = ""
    outputs: ResultBundle = field(default_factory=ResultBundle)   # per source file, per stem (results player)
    timings: timing.JobTiming = field(default_factory=timing.JobTiming)   # stage times per file
    schedule: str = "file"                                                # the order the run took (file or model major)
    schedule_reason: str = ""                                             # why, in a line (the timings show it)
    levels: object = None                                                 # the LevelSettings the outputs were written with
    output_policy: object = None                                          # the OutputPolicy: what happened at file conflicts
    profile: object = None                                                # the performance.ProfilePlan the run used
    protection: object = None                                             # the gpu_guard.Protection the run used
    backend: str = "cpu"                                                  # what the run computed on (cuda, mps, directml, cpu)
    report: object = None                                                 # a recovery.Report when the run failed
    remaining_inputs: list[str] = field(default_factory=list)             # the inputs a failed run never finished, the failing one first


# UVR5's extensions, compared without regard to case (the Windows file dialog offers "Take 1.Wav" and
# "MIX.AIFF" under its filter), plus ".aif", the AIFF extension Logic and GarageBand write
INPUT_EXT = tuple(sorted({"." + e.lower().lstrip(".") for e in c.FFMPEG_EXT} | {".aif"}))


def expand_input_paths(paths: list[str], accept_any: bool = False) -> list[str]:
    """UVR5 process_input_selections: files as given, folders walked recursively."""
    ext = INPUT_EXT if not accept_any else c.ANY_EXT
    out: list[str] = []
    seen: set[str] = set()

    def add(path: str) -> None:
        # one song once: a file chosen as "C:/Music/a.wav" and found again by a folder walk as
        # "C:/Music\a.wav" is the same file
        key = path_key(path)
        if key not in seen:
            seen.add(key)
            out.append(path)

    for p in paths:
        if os.path.isfile(p):
            if p.lower().endswith(ext):
                add(p)
        for root, _, files in os.walk(p):
            for f in files:
                if f.lower().endswith(ext):
                    full = os.path.join(root, f)
                    if os.path.isfile(full):
                        add(full)
    return out


def path_key(path: str) -> str:
    """A path as the disk sees it, for telling whether two spellings name one file (the slashes, and
    the case on Windows)."""
    return os.path.normcase(os.path.normpath(str(path)))


def validate_job(job: SeparationJob) -> str | None:
    """UVR5 process_initialize checks. Returns an error message or None."""
    s = job.settings
    if not any(os.path.isfile(p) for p in job.input_paths):
        return tr("No valid input files were selected.")
    if not s.is_save_to_input_path:
        if not os.path.isdir(s.export_path):
            return tr("The export folder does not exist. Please choose an output folder.")
        if not c.can_write_to_directory(s.export_path):
            return tr("The export folder is not writable.")
    if job.process_method == c.ENSEMBLE_MODE and len(job.ensemble.selected_models) <= 1:
        return tr("Select at least two models for an ensemble.")
    chosen = {c.VR_ARCH_PM: s.vr_model, c.MDX_ARCH_TYPE: s.mdx_net_model, c.DEMUCS_ARCH_TYPE: s.demucs_model}.get(job.process_method)
    if chosen is not None and chosen == c.CHOOSE_MODEL:
        return tr("Please choose a model.")
    return None


def storage_check(path: str) -> tuple[bool, str]:
    """UVR5 process_storage_check: refuse under 2 GB free, warn under 9 GB."""
    try:
        total, used, free = shutil.disk_usage(path if os.path.isdir(path) else os.path.expanduser("~"))
    except OSError:
        return True, ""
    free_gb = int(free / 1.074e+9)
    details = tr("Detected Free Space: {free_gb} GB").format(free_gb=free_gb)
    if free_gb <= 2:
        return False, tr("Not enough free storage to continue.\n{details}").format(details=details)
    if 3 <= free_gb <= 8:
        return True, tr("Low storage warning.\n{details}").format(details=details)
    return True, ""


def song_folder_name(audio_file: str) -> str:
    """The folder Generate Model Folders makes for one song: its name without the extension and
    without trailing spaces or dots. Windows drops those when it makes the folder, so a save into
    the name with them would fail after the whole run (UVR5 issues 386, 790, 1367, 2231)."""
    name = os.path.splitext(os.path.basename(str(audio_file)))[0]
    return name.rstrip(" .") or "audio"


WINDOWS_PATH_LIMIT = 260
_STEM_ALLOWANCE = 24            # "_(Instrumental).wav" and the like, the longest stem tag with its extension
_MODEL_ALLOWANCE = 40           # a model name when the job does not say which


def _longest_output_path(job: SeparationJob, path: str, num: int) -> int:
    s = job.settings
    folder = os.path.dirname(os.path.abspath(path)) if getattr(s, "is_save_to_input_path", False) else str(s.export_path)
    song = os.path.splitext(os.path.basename(path))[0]
    chosen = {c.VR_ARCH_PM: getattr(s, "vr_model", ""), c.MDX_ARCH_TYPE: getattr(s, "mdx_net_model", ""),
              c.DEMUCS_ARCH_TYPE: getattr(s, "demucs_model", "")}.get(job.process_method, "")
    model = os.path.splitext(str(chosen or ""))[0] if chosen and chosen != c.CHOOSE_MODEL else "m" * _MODEL_ALLOWANCE
    length = len(os.path.abspath(folder)) + 1 + len(f"{num}_{song}") + _STEM_ALLOWANCE
    if getattr(s, "is_add_model_name", False):
        length += 1 + len(model)
    if getattr(s, "is_create_model_folder", False) and job.process_method != c.ENSEMBLE_MODE:
        length += len(model) + 1 + len(song_folder_name(path)) + 1
    if job.process_method == c.ENSEMBLE_MODE:
        length += 1 + _MODEL_ALLOWANCE      # the ensemble's own folder and the model tag in each name
    return length


def long_path_warning(job: SeparationJob, windows: bool | None = None) -> str:
    """A warning before the run when an output path would pass Windows' 260 character limit, else "".
    Such a file fails to save after the whole separation (UVR5 issues 1310, 1755, 2376, 2448)."""
    if not (os.name == "nt" if windows is None else windows):
        return ""
    worst, worst_path = 0, ""
    for num, path in enumerate(job.input_paths, start=1):
        length = _longest_output_path(job, path, num)
        if length > worst:
            worst, worst_path = length, path
    if worst < WINDOWS_PATH_LIMIT:
        return ""
    return tr("The output files for {name} would have a path of about {length} characters, and Windows "
              "allows 260. They may fail to save at the end of the run. Choose a shorter output folder "
              "or shorten the file name.").format(name=os.path.basename(worst_path), length=worst)


def keep_error(e: BaseException) -> BaseException:
    """The exception a failed job hands back, with its traceback kept as text and its frames let go.

    A traceback holds every frame of the failed run and all their locals: the network, the
    mixture, the chunk that was in flight. Kept on the result (the window shows the error and keeps
    the last result for the error log), those would stay alive for the life of the window, on the
    device for a GPU run, which is exactly the memory an out of memory recovery needs back.
    The log already has the full traceback as text (``log_failure``), the error
    log dialog reads ``traceback_text``."""
    seen = set()
    current = e
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if getattr(current, "traceback_text", None) is None:
            current.traceback_text = "".join(traceback.format_tb(current.__traceback__))
        current.with_traceback(None)
        current = current.__cause__ or current.__context__
    return e


def log_failure(logger: logging.Logger, what: str, e: BaseException) -> None:
    """Log a failed job's traceback as text, chained causes included (what ``logger.exception``
    prints), before ``keep_error`` lets the frames go.

    ``logger.exception`` would hand the live traceback to the logging system inside the record
    (``exc_info``), and a handler that keeps records (a memory handler, a test's log capture)
    would keep every frame of the failed run with it, the network, the mixture and the chunk in
    flight included, however carefully the job's own error dropped them."""
    logger.error("%s\n%s", what, "".join(traceback.format_exception(e)).rstrip("\n"))


__all__ = ["SeparationJob", "JobResult", "INPUT_EXT", "expand_input_paths", "validate_job", "storage_check", "keep_error",
           "log_failure", "song_folder_name", "long_path_warning"]
