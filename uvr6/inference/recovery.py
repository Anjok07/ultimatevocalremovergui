"""Classified failures, and the recovery UVR attempts for the ones it recognizes.

UVR should recover from known hardware limitations instead of asking the user
to understand them. Two layers do that:

1. The capability table (uvr6.inference.capabilities) answers, before a hot
   loop starts, what the device can do, and the backends take their
   compatible path for what it cannot (MDX-Net blends on the host where the
   device has no float64, the spectral transforms detour to the CPU where
   the device has no FFT). Nothing fails, nothing is retried, one line goes
   to the Process Log.

2. This module is the net under that table: a model that still fails on an
   accelerator with an error UVR RECOGNIZES as a hardware limitation (an
   operator MPS has not implemented, a float64 tensor it cannot hold, a
   complex transform it lacks) runs once more on the CPU, the same model
   with the same settings and the same algorithm, and the Process Log and
   the console say so. Once: a second failure is reported, never retried
   again. An out of memory error keeps its own recovery (the memory settings
   step down, uvr6.inference.performance.oom_fallback).

Only recognized failures are recovered. An unknown TypeError, a bug, a
corrupt file: those stay visible, classified for the dialog but never
retried, so a programming error is never masked as a compatibility problem.

``classify`` turns any exception into a Failure with a user facing category
(the title of the error dialog), a kind (a short key the Error Log
uses) and a detail line for the Process Log. The friendly explanation
under the title comes from uvr6.ui.dialogs.error_text, UVR5's table.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from uvr6.translate import tr, tr_noop

log = logging.getLogger(__name__)

# the user facing categories: the titles of the error dialog
APPLE_GPU = "Apple GPU Compatibility Issue"
GPU_COMPAT = "GPU Compatibility Issue"
GPU_FAILURE = "Graphics Card Stopped Responding"
GPU_MEMORY = "Not Enough GPU Memory"
SYSTEM_MEMORY = "Not Enough Memory"
MODEL_COMPAT = "Model Problem"
AUDIO_FILE = "Audio File Problem"
OUTPUT_PERMISSION = "Output or Permission Problem"
MISSING_DEPENDENCY = "Missing Component"
UNEXPECTED = "Unexpected Processing Error"
CANCELLED = "Stopped"

CATEGORIES = (APPLE_GPU, GPU_COMPAT, GPU_FAILURE, GPU_MEMORY, SYSTEM_MEMORY, MODEL_COMPAT, AUDIO_FILE, OUTPUT_PERMISSION,
              MISSING_DEPENDENCY, UNEXPECTED)

# What MPS says when it cannot do something. Each marker is a recognized hardware limitation, not
# a bug: the model can run on the CPU instead. The float64 and complex ones are what the capability
# table prevents before a run, and they stay here for the operations the table does not know about.
MPS_MARKERS = (
    ("mps_float64", "Cannot convert a MPS Tensor to float64"),
    ("mps_float64", "MPS framework doesn't support float64"),
    ("mps_float64", "does not support float64"),
    ("mps_op", "is not currently implemented for the MPS device"),
    ("mps_op", "not currently supported on the MPS backend"),
    ("mps_op", "is not supported on MPS"),
    ("mps_op", "not implemented for 'MPS'"),
    # torch 2.11 on macOS 14 and older, for a convolution whose output is longer than 65,536 samples: Demucs v3 and
    # v4 on their time branch ("Output channels > 65536 not supported at the MPS device.", 14 December 2026)
    ("mps_op", "not supported at the MPS device"),
    ("mps_complex", "Complex types are not supported on MPS"),
    ("mps_complex", "MPS does not support complex"),
    ("mps_complex", "not supported for complex on MPS"),
)
# The graphics driver or the device itself stopped (a driver reset, a lost device, a library call
# that failed on the card). Not a limitation of the model: nothing is run again on that device in
# this session, and nothing is run again at all by UVR itself (the user decides, with the facts).
# Checked before GPU_MARKERS, whose last CUDA marker is the line PyTorch adds to nearly every
# CUDA error.
GPU_FAILURE_MARKERS = (
    ("gpu_lost", "CUDA error: unknown error"),
    ("gpu_lost", "GPU is lost"),
    ("gpu_lost", "unspecified launch failure"),
    ("gpu_lost", "an illegal memory access was encountered"),
    ("gpu_lost", "CUDA error: misaligned address"),
    ("gpu_lost", "CUDA error: hardware"),
    ("gpu_lost", "uncorrectable ECC error"),
    ("gpu_lost", "CUDNN_STATUS_EXECUTION_FAILED"),
    ("gpu_lost", "CUDNN_STATUS_INTERNAL_ERROR"),
    ("gpu_lost", "CUBLAS_STATUS_EXECUTION_FAILED"),
    ("gpu_lost", "CUBLAS_STATUS_INTERNAL_ERROR"),
    ("gpu_lost", "CUDA failure 999"),
    ("gpu_lost", "CUDA driver error"),
    ("gpu_lost", "HIP error: unknown error"),
    # DirectML's driver resets, from UVR5's GitHub issues
    ("gpu_lost", "GPU device instance has been suspended"),
    ("gpu_lost", "GPU will not respond to more commands"),
    ("gpu_lost", "DXGI_ERROR_DEVICE_REMOVED"),
    ("gpu_lost", "DXGI_ERROR_DEVICE_HUNG"),
    ("gpu_lost", "DXGI_ERROR_DEVICE_RESET"),
    # the same driver reset on a Windows that is not in English: the sentence is translated, the name of the
    # call it points to is not (issues 2334 and 2348, Italian: "Istanza del dispositivo GPU sospesa. Utilizzare
    # GetDeviceRemovedReason per determinare l'azione appropriata.")
    ("gpu_lost", "GetDeviceRemovedReason"),
)
# DirectML stopping on one model with no reason given (Intel Iris Xe and Arc, Radeon cards in UVR5's
# issues): a RuntimeError with these words or none at all, on the DirectML backend only. The same
# model runs on the CPU instead, and the card stays in use for the others.
DML_ERROR_TEXTS = ("The parameter is incorrect", "Unspecified error")
# the same for the other accelerators: a kernel the build cannot run, an operator DirectML lacks
GPU_MARKERS = (
    ("gpu_kernel", "no kernel image is available for execution on the device"),
    ("gpu_kernel", "CUDNN error executing cudnnSetTensorNdDescriptor"),
    ("gpu_kernel", "CUDA kernel errors might be asynchronously reported"),
    ("dml_op", "not currently supported on the DML backend"),    # torch-directml: "The operator 'aten::...' is ..."
    ("dml_op", "DML backend"),
)
MODEL_MARKERS = (
    ("model_missing", "Model Missing"),
    ("model_missing", "[ONNXRuntimeError] : 3 : NO_SUCHFILE"),
    ("model_missing", "is neither a single pre-trained model or a bag of models."),
    ("model_settings", "Got invalid dimensions for input"),
    ("model_settings", "h1_shape[3] must be greater than h2_shape[3]"),
    ("model_settings", "size mismatch for"),
    ("model_settings", "Missing key(s) in state_dict"),
    ("model_settings", "Unexpected key(s) in state_dict"),
    ("model_file", "PytorchStreamReader failed"),
    ("model_file", "invalid load key"),
    ("model_file", "[ONNXRuntimeError] : 7 : INVALID_PROTOBUF"),
)
AUDIO_MARKERS = (
    ("audio_format", "Format not recognised"),
    ("audio_format", "Error opening"),
    ("audio_format", "could not be verified"),
    ("audio_format", "is not a valid audio file"),
    ("audio_channels", "Mono or stereo"),
    ("audio_invalid", "Audio buffer is not finite everywhere"),
    ("audio_size", "array is too big"),
    ("audio_missing", "FileNotFoundError"),
    ("audio_missing", "No such file or directory"),
)
OUTPUT_MARKERS = (
    ("disk_full", "No space left on device"),
    ("disk_full", "Insufficient Storage"),
    ("permission", "PermissionError"),
    ("permission", "Permission denied"),
    ("permission", "Read-only file system"),
    ("permission", "Errno 13"),
    ("permission", "is not writable"),
    ("write_failed", "sf.write"),
    ("write_failed", "Could not write"),
)
DEPENDENCY_MARKERS = (
    ("ffmpeg", "FFmpeg"),
    ("ffmpeg", "ffmpeg"),
    ("rubberband", "Rubber Band"),
    ("rubberband", "rubberband"),
    ("module", "ModuleNotFoundError"),
    ("module", "No module named"),
    ("module", "DLL load failed"),
)

ACCELERATORS = ("cuda", "mps", "directml", "privateuseone", "rocm")
DIRECTML_BACKENDS = ("directml", "privateuseone")


@dataclass(frozen=True)
class Failure:
    category: str          # one of CATEGORIES (the dialog's title)
    kind: str              # a short key: mps_float64, mps_op, oom, model_missing, audio_format, ...
    recoverable: bool      # UVR knows a compatibility path for it (the CPU run of the same model)
    detail: str            # one line for the Process Log and the Error Log

    @property
    def is_hardware(self) -> bool:
        return self.category in (APPLE_GPU, GPU_COMPAT, GPU_MEMORY)


@dataclass
class Attempt:
    """One recovery step taken for one model: what failed, what UVR did, how it ended."""
    kind: str
    model: str
    backend: str
    action: str
    outcome: str = "pending"      # recovered, failed
    error: str = ""               # what was wrong, in words (the Failure's detail)
    original: str = ""            # the original exception, one line
    final_error: str = ""         # the error of the retry when it failed too

    def line(self) -> str:
        text = f"{self.model} on {self.backend}: {self.error} ({self.original}). {self.action}"
        if self.outcome == "recovered":
            return f"{text}: recovered."
        if self.outcome == "failed":
            return f"{text}: failed too ({self.final_error})."
        return text


def one_line(error: BaseException, limit: int = 220) -> str:
    """The exception as one line: its class and the first line of its message, cut short."""
    text = str(error).strip().splitlines()
    first = text[0] if text else ""
    line = f"{type(error).__name__}: {first}" if first else type(error).__name__
    return line if len(line) <= limit else line[: limit - 3] + "..."


def _message_text(error: BaseException) -> str:
    """The text the markers are matched against: the class, the message and the traceback text a
    job's error carries (uvr6.inference.job.keep_error), the way UVR5 matched its table."""
    parts = [type(error).__name__, str(error)]
    traceback_text = getattr(error, "traceback_text", None)
    if traceback_text:
        parts.append(str(traceback_text))
    seen = {id(error)}
    cause = error.__cause__ or error.__context__
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        parts.append(f"{type(cause).__name__}: {cause}")
        cause = cause.__cause__ or cause.__context__
    return "\n".join(parts)


def _find(markers, text: str) -> str | None:
    for kind, marker in markers:
        if marker in text:
            return kind
    return None


def _op_name(text: str) -> str:
    """The operator an "is not currently implemented" message names ('aten::_fft_r2c')."""
    found = re.search(r"'(aten::[A-Za-z0-9_.]+)'", text)
    if found:
        return found.group(1)
    found = re.search(r"operator '([^']+)'", text)
    return found.group(1) if found else ""


USER_MESSAGE_ATTR = "uvr_user_message_category"


def plain_error(exc_type: type, text: str, category: str = AUDIO_FILE) -> BaseException:
    """An exception whose message is written for the user, such as an Audio Tool turning down a file
    that is too short or silent. The error dialog shows the message itself under ``category``
    instead of the unexpected error text. The type is kept, so code that catches it still does."""
    error = exc_type(text)
    setattr(error, USER_MESSAGE_ATTR, category)
    return error


def user_message_category(error: BaseException) -> str | None:
    """The category of an error made by ``plain_error``, else None."""
    category = getattr(error, USER_MESSAGE_ATTR, None)
    return category if isinstance(category, str) and category else None


def classify(error: BaseException, backend: str = "cpu") -> Failure:
    """The category, kind and detail of ``error`` for a run on ``backend`` (cuda, mps, directml,
    cpu). A message written for the user first, then memory (an out of memory error can mention
    anything), then the accelerator limitations, the model, the audio, the output, the
    dependencies, else unexpected."""
    from uvr6.inference import performance

    category = user_message_category(error)
    if category is not None:
        return Failure(category, "user_message", False, one_line(error))
    backend = str(backend or "cpu").lower()
    text = _message_text(error)
    lower = text.lower()

    if performance.is_oom_error(error):
        on_device = backend in ACCELERATORS and "defaultcpuallocator" not in lower and not isinstance(error, MemoryError)
        if "mps backend out of memory" in lower:
            on_device = True
        category = GPU_MEMORY if on_device else SYSTEM_MEMORY
        where = "the GPU" if on_device else "system memory"
        return Failure(category, "oom", False, f"ran out of {where}: {one_line(error)}")

    kind = _find(MPS_MARKERS, text)
    if kind is not None:
        op = _op_name(text)
        if kind == "mps_float64":
            detail = "Apple MPS does not support float64 (double precision) tensors"
        elif kind == "mps_complex":
            detail = "Apple MPS does not support the complex transform this model needs"
        else:
            detail = f"Apple MPS has not implemented {op}" if op else "Apple MPS has not implemented an operation this model needs"
        # recoverable on an accelerator: the same model runs on the CPU instead. Seen while already
        # on the CPU it is reported as it is.
        return Failure(APPLE_GPU, kind, backend == "mps", detail)

    kind = _find(GPU_FAILURE_MARKERS, text)
    if kind is not None and backend in ACCELERATORS:
        from uvr6.inference import device as devices

        devices.mark_gpu_failed(one_line(error))
        return Failure(GPU_FAILURE, kind, False, f"the graphics driver or the GPU stopped responding: {one_line(error)}")

    kind = _find(GPU_MARKERS, text)
    if kind is not None and backend in ACCELERATORS:
        op = _op_name(text)
        if kind == "dml_op":
            detail = f"DirectML cannot run {op}" if op else "DirectML cannot run an operation this model needs"
        else:
            detail = f"the GPU build cannot run this model: {one_line(error)}"
        return Failure(GPU_COMPAT, kind, True, detail)

    # an older Radeon card on the ROCm build (experimental, uvr6.inference.amd_older): GPU code
    # missing for its chip. None on every other card, which keeps its handling below unchanged.
    if backend in ACCELERATORS:
        from uvr6.inference import amd_older

        kind = amd_older.kernel_failure(text)
        if kind is not None:
            return Failure(GPU_COMPAT, kind, True,
                           f"this older Radeon card has no GPU code for part of this model: {one_line(error)}")

    if backend in DIRECTML_BACKENDS and type(error) is RuntimeError:
        said = one_line(error)
        if not str(error).strip() or any(words in said for words in DML_ERROR_TEXTS):
            return Failure(GPU_COMPAT, "dml_error", True,
                           f"DirectML stopped on this model: {said}" if str(error).strip() else "DirectML stopped on this model with no message")

    kind = _find(MODEL_MARKERS, text)
    if kind is not None:
        return Failure(MODEL_COMPAT, kind, False, one_line(error))

    kind = _find(AUDIO_MARKERS, text)
    if kind is not None:
        return Failure(AUDIO_FILE, kind, False, one_line(error))

    kind = _find(OUTPUT_MARKERS, text)
    if kind is not None:
        return Failure(OUTPUT_PERMISSION, kind, False, one_line(error))

    kind = _find(DEPENDENCY_MARKERS, text)
    if kind is not None:
        return Failure(MISSING_DEPENDENCY, kind, False, one_line(error))

    if isinstance(error, (ImportError, ModuleNotFoundError)):
        return Failure(MISSING_DEPENDENCY, "module", False, one_line(error))
    if isinstance(error, PermissionError):
        return Failure(OUTPUT_PERMISSION, "permission", False, one_line(error))
    if isinstance(error, FileNotFoundError):
        return Failure(AUDIO_FILE, "audio_missing", False, one_line(error))
    return Failure(UNEXPECTED, "unexpected", False, one_line(error))


# --- the recovery of one model run --------------------------------------------------------------
def backend_of(model_data) -> str:
    """The backend a model will run on, from its own device settings (what Separator does)."""
    try:
        from uvr6.inference import device as devices

        choice = devices.select_device(int(getattr(model_data, "is_gpu_conversion", -1)) >= 0,
                                       getattr(model_data, "device_set", "Default"),
                                       bool(getattr(model_data, "is_use_directml", False)))
        return choice.backend
    except Exception:
        return "cpu"


def run_model_with_recovery(run, model_data, reporter=None, clear_cache=None, process_log=None) -> list[Attempt]:
    """Run one model (``run()``, which builds the separator and separates) with UVR's recoveries:
    the out of memory steps of ``performance.oom_fallback``, then, for a RECOGNIZED hardware
    limitation of an accelerator, one more run of the same model on the CPU. Returns the attempts
    taken (empty when the first run went through). A failure that is not recognized passes straight
    through, classified for the dialog by whoever catches it, never retried here."""
    from uvr6.inference import performance

    model = str(getattr(model_data, "model_basename", "") or getattr(model_data, "model_name", "") or "model")
    backend = backend_of(model_data)
    attempts: list[Attempt] = []
    try:
        performance.oom_fallback(run, model_data, reporter=reporter, clear_cache=clear_cache)
        return attempts
    except Exception as error:
        failure = classify(error, backend)
        # the card is full with every step taken (the sums in main memory, a batch of one, the guard lifted,
        # nothing smaller left or nobody to ask) and the user did not say stop: the model runs on the CPU, in
        # main memory. Slow, and it finishes: no out of memory error when system memory can be used instead
        card_full = failure.kind == "oom" and failure.category == GPU_MEMORY and not getattr(error, "uvr_oom_declined", False)
        if not ((failure.recoverable or card_full) and backend in ACCELERATORS):
            raise
        attempt = Attempt(failure.kind, model, backend, "UVR ran the model again on the CPU", error=failure.detail,
                          original=one_line(error))
        attempts.append(attempt)
        log.warning("%s on %s: %s, running it again on the CPU", model, backend, failure.detail)
        if process_log is not None:
            process_log.line(f"fallback: {failure.detail} ({one_line(error)})")
            process_log.line(f"fallback: running {model} again on the CPU")
        if reporter is not None:
            from uvr6.inference import messages as M
            from uvr6.inference import progress

            progress.detail(reporter, f"{backend_name(backend)} could not run part of this model: {failure.detail}")
            restart_lines(reporter, tr(M.GPU_FALLBACK).format(tr(backend_name(backend))), model)
            progress.point_to_log(reporter)
        if clear_cache is not None:
            try:
                clear_cache()
            except Exception:
                pass
        # the CPU, for this model of this job and every model it runs (a secondary model, the 4 stem
        # secondaries, the pre-process model, the vocal splitter): each picks its device from its
        # own settings, and the failing step may be any of them
        for chained in chain_models(model_data):
            chained.is_gpu_conversion = -1
        try:
            performance.oom_fallback(run, model_data, reporter=reporter, clear_cache=clear_cache)
        except Exception as final:
            attempt.outcome = "failed"
            attempt.final_error = one_line(final)
            if process_log is not None:
                process_log.line(f"fallback: the CPU run failed too ({attempt.final_error})")
            final.recovery_attempts = attempts + list(getattr(final, "recovery_attempts", []))
            final.first_failure = failure
            raise
        attempt.outcome = "recovered"
        if process_log is not None:
            process_log.line(f"fallback: {model} finished on the CPU")
        if reporter is not None:
            reporter.write_to_console(tr("Done on the CPU.\n"), "")
        return attempts


def chain_models(model_data) -> list:
    """``model_data`` and every model its run starts (each once): the secondary model, the 4 stem
    secondaries, the pre-process model, the vocal splitter, and theirs."""
    found: list = []
    pending = [model_data]
    while pending:
        model = pending.pop(0)
        if model is None or any(model is seen for seen in found):
            continue
        found.append(model)
        pending.append(getattr(model, "secondary_model", None))
        pending.extend(getattr(model, "secondary_model_4_stem", None) or [])
        pending.append(getattr(model, "pre_proc_model", None))
        pending.append(getattr(model, "vocal_split_model", None))
    return found


def restart_lines(reporter, message: str, model: str = "") -> None:
    """A model is started again in the middle of a step (a fallback to the CPU, a smaller batch
    after an out of memory error). The console is in the middle of "Running inference...": that
    line is ended, the message gets a line of its own, and the "Loading model" line is written
    again, because the rerun's first " Done!" finishes it. ``message`` comes translated."""
    from uvr6.inference import messages as M

    if getattr(reporter, "_line_open", False):
        reporter.write_to_console("\n", "")
    reporter.write_to_console(f"{message}\n", "")
    name = f" ({model})" if model else ""
    reporter.write_to_console(f"{tr(M.LOADING_MODEL_TEXT)}{name}...")


def backend_name(backend: str) -> str:
    """The backend as the console names it ("Apple MPS could not run..."): a sentence can start with it.
    In English (the Process Log): the console shows ``tr(backend_name(...))``."""
    return {"mps": "Apple MPS", "cuda": tr_noop("The GPU"), "directml": "DirectML", "privateuseone": "DirectML",
            "rocm": tr_noop("The GPU"), "cpu": tr_noop("The CPU")}.get(str(backend).lower(), tr_noop("The GPU"))


@dataclass
class Report:
    """What the dialog and the Error Log get for a failed run: the classification of the final
    error, the backend, the model and the recovery attempts (uvr6.inference.pipeline fills it)."""
    failure: Failure
    backend: str = "cpu"
    model: str = ""
    attempts: list = field(default_factory=list)
    error: BaseException | None = None

    @property
    def attempted(self) -> bool:
        return bool(self.attempts)

    @property
    def retry_on_cpu_possible(self) -> bool:
        """"Retry on CPU" is offered when the run was on an accelerator and the failure is one of
        the hardware categories, unless the CPU was already tried for the failing model."""
        if self.backend not in ACCELERATORS or not self.failure.is_hardware:
            return False
        return not any(a.outcome == "failed" for a in self.attempts)

    def log_lines(self) -> list[str]:
        from uvr6.inference import device as devices

        lines = [f"Category: {self.failure.category} ({self.failure.kind})", f"Backend: {devices.backend_label(self.backend)}"]
        if self.model:
            lines.append(f"Model: {self.model}")
        if self.attempts:
            lines.append("Recovery attempted:")
            lines.extend(f"  {a.line()}" for a in self.attempts)
        else:
            lines.append("Recovery attempted: none (not a recognized hardware limitation)"
                         if not self.failure.recoverable else "Recovery attempted: none")
        if self.error is not None:
            lines.append(f"Final error: {one_line(self.error)}")
        return lines


def report_for(error: BaseException, backend: str = "cpu", model: str = "") -> Report:
    """The Report of a job's final error (the attempts ride on the exception when a recovery ran)."""
    failure = getattr(error, "first_failure", None)
    final = classify(error, backend)
    attempts = list(getattr(error, "recovery_attempts", []))
    # a CPU retry that failed for another reason keeps the hardware category of the first failure,
    # with the final error on record: the user sees what started it, the log sees both
    shown = failure if isinstance(failure, Failure) and attempts else final
    return Report(shown, backend=backend, model=model or (attempts[0].model if attempts else ""), attempts=attempts, error=error)
