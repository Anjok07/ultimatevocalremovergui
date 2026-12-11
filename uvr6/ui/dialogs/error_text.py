"""Friendly error text, ported from UVR5 ``gui_data/error_handling.py``.

UVR5 matched substrings of the exception text and traceback against a table
of known failures so the dialog could tell the user what to do instead of
dumping a stack trace on them. The table is kept verbatim where the failure
still exists in UVR6 and extended for the backends UVR6 added (ROCm, MPS,
soundfile, the "Model Missing" check the pipeline raises before loading).
"""
from __future__ import annotations

import traceback

CUDA_MEMORY_ERROR = "CUDA out of memory"
CUDA_RUNTIME_ERROR = "CUDNN error executing cudnnSetTensorNdDescriptor"
DEMUCS_MODEL_MISSING_ERROR = "is neither a single pre-trained model or a bag of models."
FFMPEG_MISSING_ERROR = "FFmpeg"
FILE_MISSING_ERROR = "FileNotFoundError"
MDX_MEMORY_ERROR = "onnxruntime::CudaCall CUDA failure 2: out of memory"
MDX_MODEL_MISSING = "[ONNXRuntimeError] : 3 : NO_SUCHFILE"
MDX_MODEL_SETTINGS_ERROR = "Got invalid dimensions for input"
MDX_RUNTIME_ERROR = "onnxruntime::BFCArena::AllocateRawInternal"
MODULE_ERROR = "ModuleNotFoundError"
WINDOW_SIZE_ERROR = "h1_shape[3] must be greater than h2_shape[3]"
SF_WRITE_ERROR = "sf.write"
SYSTEM_MEMORY_ERROR = "DefaultCPUAllocator: not enough memory"
MISSING_MODEL_ERROR = "Model Missing"
ARRAY_SIZE_ERROR = "array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum possible size."
GPU_INCOMPATIBLE_ERROR = "no kernel image is available for execution on the device"
SELECT_CORRECT_GPU = "CUDA kernel errors might be asynchronously reported at some other API call"
MPS_MEMORY_ERROR = "MPS backend out of memory"
ROCM_MEMORY_ERROR = "HIP out of memory"
AUDIO_NOT_FINITE_ERROR = "Audio buffer is not finite everywhere"
UNSUPPORTED_CHANNELS_ERROR = "Mono or stereo"
NO_SPACE_ERROR = "No space left on device"
PERMISSION_ERROR = "PermissionError"
SOUNDFILE_FORMAT_ERROR = "Format not recognised"
STORAGE_ERROR = "Error opening"

CONTACT_DEV = "If this error persists, please report it on the UVR GitHub page (linked under Resources in the Help Guide) and attach the Error Log."

GPU_MEMORY_TEXT = ("Your graphics card (GPU) ran out of memory while running this model.\n\n"
                   "Please do the following:\n\n"
                   "1. Close any other programs that use the graphics card.\n"
                   "2. Choose Conservative Memory under Performance Profile, on the General page of the Settings "
                   "Guide.\n"
                   "3. Then try again.\n\n"
                   "If it still runs out of memory, choose Custom under Performance Profile and lower the Segment Size "
                   "(MDX-Net, Roformer and MDX23C), the Segment (Demucs) or the Window Size (VR). For Roformer and MDX23C "
                   "models, turn off Segment Default on the Roformer & MDX23C page first.\n\n"
                   "If the error persists, turn off GPU Conversion in Run Options. Processing on the CPU is "
                   "slower, but it is not limited by the graphics card's memory.")

ERROR_MAPPER = {
    CUDA_MEMORY_ERROR: GPU_MEMORY_TEXT,
    MPS_MEMORY_ERROR:
        ("This Mac ran out of graphics memory while running this model.\n\n"
         "Please do the following:\n\n"
         "1. Close any other programs you are not using.\n"
         "2. Choose Conservative Memory under Performance Profile, on the General page of the Settings Guide.\n"
         "3. Then try again.\n\n"
         "If it still runs out of memory, choose Custom under Performance Profile and lower the Segment Size (MDX-Net, "
         "Roformer and MDX23C), the Segment (Demucs) or the Window Size (VR). For Roformer and MDX23C models, turn off "
         "Segment Default on the Roformer & MDX23C page first.\n\n"
         "If the error persists, turn off GPU Conversion in Run Options and run it on the CPU, which is slower."),
    ROCM_MEMORY_ERROR: GPU_MEMORY_TEXT,
    CUDA_RUNTIME_ERROR:
        ("Your computer could not process this audio file at the selected Segment Size.\n\n"
         "Please do the following:\n\n"
         "1. Lower the Segment Size.\n"
         "2. Then try again.\n\n"
         f"{CONTACT_DEV}"),
    DEMUCS_MODEL_MISSING_ERROR:
        ("UVR could not find the files of the selected Demucs model.\n\n"
         "Please do the following:\n\n"
         "1. Download the model again from the Download Center.\n"
         "2. If you added the model yourself, make sure all of its files are in the Demucs models folder. Open "
         "Models Folder on the Demucs page of the Settings Guide takes you there.\n"
         "3. Then try again."),
    SOUNDFILE_FORMAT_ERROR:
        ("UVR could not open this file. Either its format is not supported, or FFmpeg, the program UVR uses to "
         "read less common formats, is missing.\n\n"
         "Please do the following:\n\n"
         "1. Make sure the file is an audio or video file that FFmpeg can read.\n"
         "2. If FFmpeg is missing, install it. The FFmpeg entry under Resources in the Help Guide links to an "
         "installation guide.\n"
         "3. Restart UVR, then try again.\n\n"
         "Please Note: Until FFmpeg is installed, UVR can still open WAV, FLAC, OGG, AIFF and MP3 files.\n\n"
         f"{CONTACT_DEV}"),
    FFMPEG_MISSING_ERROR:
        ("UVR could not open this file. Either its format is not supported, or FFmpeg, the program UVR uses to "
         "read less common formats, is missing.\n\n"
         "Please do the following:\n\n"
         "1. Make sure the file is an audio or video file that FFmpeg can read.\n"
         "2. If FFmpeg is missing, install it. The FFmpeg entry under Resources in the Help Guide links to an "
         "installation guide.\n"
         "3. Restart UVR, then try again.\n\n"
         "Please Note: Until FFmpeg is installed, UVR can still open WAV, FLAC, OGG, AIFF and MP3 files.\n\n"
         f"{CONTACT_DEV}"),
    UNSUPPORTED_CHANNELS_ERROR:
        ("This file has more than two audio channels. UVR works with mono and stereo audio only.\n\n"
         "Please do the following:\n\n"
         "1. Convert the file to stereo.\n"
         "2. Then try again."),
    AUDIO_NOT_FINITE_ERROR:
        ("The model produced invalid audio for this file, so UVR could not continue.\n\n"
         "Please do the following:\n\n"
         "1. Try a different Window Size or Segment Size.\n"
         "2. Turn off GPU Conversion in Run Options and try again.\n"
         "3. Try a different model.\n\n"
         f"{CONTACT_DEV}"),
    NO_SPACE_ERROR:
        ("The drive UVR is saving to is out of space.\n\n"
         "Please do the following:\n\n"
         "1. Free up space on that drive, or choose an output folder on another drive.\n"
         "2. Then try again."),
    PERMISSION_ERROR:
        ("UVR does not have permission to read or write one of the files in this run.\n\n"
         "Please do the following:\n\n"
         "1. Make sure the input files can be opened and the output folder can be written to.\n"
         "2. Close any other program that has these files open.\n"
         "3. Then try again."),
    FILE_MISSING_ERROR:
        ("UVR could not find a file it needed for this run. The Error Log usually names the file.\n\n"
         "Please do the following:\n\n"
         "1. Make sure your input files have not been moved, renamed or deleted since you added them.\n"
         "2. Make sure the output folder still exists.\n"
         "3. Then try again.\n\n"
         f"{CONTACT_DEV}"),
    MDX_MEMORY_ERROR: GPU_MEMORY_TEXT,
    MDX_MODEL_MISSING:
        ("UVR could not find this MDX-Net model on your computer.\n\n"
         "Please do the following:\n\n"
         "1. Make sure the model is still in the MDX-Net models folder. Open Models Folder on the MDX-Net page of "
         "the Settings Guide takes you there.\n"
         "2. If it is missing, download it again from the Download Center, or add it again if you installed it "
         "yourself.\n"
         "3. Then try again.\n\n"
         "If the error persists, please reinstall UVR or report the issue."),
    MDX_MODEL_SETTINGS_ERROR:
        ("The settings UVR has for this MDX-Net model do not match the model.\n\n"
         "Please do the following:\n\n"
         "1. Choose the model, then choose Edit Model Config at the bottom of the model list.\n"
         "2. In the Model Settings window, check the N_FFT Scale, Dim_f and Dim_t values. The page you downloaded "
         "the model from normally lists them.\n"
         "3. Then try again."),
    MDX_RUNTIME_ERROR: GPU_MEMORY_TEXT,
    WINDOW_SIZE_ERROR:
        ("The selected Window Size does not work with this model.\n\n"
         "Please do the following:\n\n"
         "1. Choose a different Window Size. 512 is the default.\n"
         "2. Then try again."),
    SF_WRITE_ERROR:
        ("UVR could not save an audio file.\n\n"
         "This could be due to one of the following:\n\n"
         "1. The drive you are saving to is low on space.\n"
         "2. The output folder no longer exists.\n"
         "3. UVR does not have permission to write to that folder.\n\n"
         "Please check each of these, then try again."),
    STORAGE_ERROR:
        ("UVR could not open an audio file.\n\n"
         "This could be due to one of the following:\n\n"
         "1. The input file is damaged, or it is not an audio file.\n"
         "2. The drive you are saving to is low on space.\n"
         "3. The output folder no longer exists.\n"
         "4. UVR does not have permission to use the file or the folder.\n\n"
         "Please check each of these, then try again."),
    SYSTEM_MEMORY_ERROR:
        ("Your computer ran out of memory (RAM) while running this model.\n\n"
         "Please do the following:\n\n"
         "1. Restart UVR.\n"
         "2. Close any other programs that use a lot of memory.\n"
         "3. Choose Conservative Memory under Performance Profile, on the General page of the Settings Guide.\n"
         "4. Then try again.\n\n"
         "If it still runs out of memory, choose Custom under Performance Profile and lower the Segment Size (MDX-Net, "
         "Roformer and MDX23C), the Segment (Demucs) or the Window Size (VR). For Roformer and MDX23C models, turn off "
         "Segment Default on the Roformer & MDX23C page first.\n\n"
         "If the error persists, this computer may not have enough memory for this model, or its processor may not "
         "be supported."),
    MISSING_MODEL_ERROR:
        ("UVR could not find the chosen model, or the model has no settings yet.\n\n"
         "Please do the following:\n\n"
         "1. Make sure every model you selected is still in the models folder. Open Models Folder on the General "
         "page of the Settings Guide takes you there.\n"
         "2. If a model is missing, download it again from the Download Center.\n"
         "3. If you installed the model yourself, choose it and use Edit Model Config at the bottom of the model "
         "list to give it its settings.\n"
         "4. Then try again."),
    GPU_INCOMPATIBLE_ERROR:
        ("This model cannot run on your graphics card with this build of UVR.\n\n"
         "Please turn off GPU Conversion in Run Options and try again. UVR will then use the CPU, which is slower."),
    SELECT_CORRECT_GPU:
        ("UVR may be using the wrong graphics card.\n\n"
         "Please do the following:\n\n"
         "1. Open the Settings Guide and go to the General page.\n"
         "2. Under Device and Performance, choose the right card in GPU Device.\n"
         "3. Then try again."),
    ARRAY_SIZE_ERROR:
        ("This audio file is too large for UVR to load in its current form.\n\n"
         "Please convert it to another format, then try again."),
    MODULE_ERROR:
        ("A component UVR needs is missing from this installation.\n\n"
         "Please reinstall UVR, then try again. If you run UVR from its source code, install the missing Python "
         "package instead. The Error Log names it.\n\n"
         f"{CONTACT_DEV}"),
}


def _exception_text(exception: BaseException) -> str:
    # a job's error carries its traceback as text (uvr6.inference.job.keep_error): its frames are gone
    traceback_text = getattr(exception, "traceback_text", None)
    if traceback_text is None:
        traceback_text = "".join(traceback.format_tb(exception.__traceback__))
    return f'{type(exception).__name__}: "{exception}"\n{traceback_text}'


# What the dialog says under its category title for the hardware categories: the
# user is told what UVR did, not what the operator was. The exception and the traceback stay in the
# Error Log.
APPLE_GPU_TEXT = ("Part of this model cannot run on the Apple GPU (MPS), and UVR could not work around it, so the "
                  "run stopped.\n\n"
                  "You can run the model on the CPU instead. It is slower, but the result is the same. To do that, "
                  "turn off GPU Conversion in Run Options whenever you use this model.")
APPLE_GPU_CPU_FAILED_TEXT = ("Part of this model cannot run on the Apple GPU (MPS). UVR attempted its "
                             "compatibility path and ran the model again on the CPU, which failed as well.\n\n"
                             "Please do the following:\n\n"
                             "1. Try a different Segment Size, then run it again.\n"
                             "2. If it still fails, try another model.\n\n"
                             "The Error Log has both errors. If this happens again, please report it and attach "
                             "the Error Log.")
GPU_COMPAT_TEXT = ("Part of this model cannot run on your graphics card (GPU), and UVR could not work around it, "
                   "so the run stopped.\n\n"
                   "You can run the model on the CPU instead. It is slower, but the result is the same. To do "
                   "that, turn off GPU Conversion in Run Options whenever you use this model.")
GPU_COMPAT_CPU_FAILED_TEXT = ("Part of this model cannot run on your graphics card (GPU), so UVR ran the model "
                              "again on the CPU, and that run failed as well.\n\n"
                              "Please do the following:\n\n"
                              "1. Try a different Segment Size, then run it again.\n"
                              "2. If it still fails, try another model.\n\n"
                              "The Error Log has both errors. If this happens again, please report it and attach "
                              "the Error Log.")
GPU_FAILURE_TEXT = ("Your graphics card or its driver stopped responding during this run. This is a problem "
                    "between the driver, the card and your system. It was not caused by your audio file.\n\n"
                    "Please Note: UVR will not use the GPU again until you restart it. Until then, every run uses "
                    "the CPU.\n\n"
                    "Please do the following:\n\n"
                    "1. Update or reinstall your graphics driver.\n"
                    "2. Close any other programs that use the graphics card.\n"
                    "3. Choose Conservative Memory under Performance Profile, on the General page of the Settings "
                    "Guide.\n"
                    "4. Restart UVR, then try again.\n\n"
                    "If it happens again, please include the files in UVR's log folder with your report. Open Log "
                    "Folder on the Error Log page takes you there.")
UNEXPECTED_TEXT = ("Something went wrong during processing, and UVR does not have a specific explanation for this "
                   "error. The run stopped, and the full details are in the Error Log.\n\n"
                   "Please do the following:\n\n"
                   "1. Try the run again.\n"
                   "2. If it fails the same way, try another model or another file to see whether the problem "
                   "follows one of them.\n\n"
                   "If the error persists, please report it on the UVR GitHub page (linked under Resources in the "
                   "Help Guide) and attach the Error Log. It already includes the Process Log of your recent runs.")


def friendly_error(exception: BaseException, report=None, english: bool = False) -> str:
    """Return the user facing explanation for ``exception`` (UVR5 ``error_dialouge``). With a
    ``report`` (uvr6.inference.recovery.Report) the hardware categories get their own words.
    ``english`` keeps it untranslated, for the Error Log (the developer reads the logs users send)."""
    from uvr6.ui.i18n import tr as translate

    def tr(text: str) -> str:
        return text if english else translate(text)

    if report is not None:
        from uvr6.inference import recovery as R

        category = report.failure.category
        cpu_failed = any(getattr(a, "outcome", "") == "failed" for a in report.attempts)
        if category == R.APPLE_GPU:
            return tr(APPLE_GPU_CPU_FAILED_TEXT if cpu_failed else APPLE_GPU_TEXT)
        if category == R.GPU_COMPAT:
            return tr(GPU_COMPAT_CPU_FAILED_TEXT if cpu_failed else GPU_COMPAT_TEXT)
        if category == R.GPU_FAILURE:
            return tr(GPU_FAILURE_TEXT)
    from uvr6.inference.recovery import user_message_category

    if user_message_category(exception) is not None:
        return tr(str(exception))     # an Audio Tool's own sentence about the file
    message = _exception_text(exception)
    for needle, text in ERROR_MAPPER.items():
        if needle in message:
            return tr(text)
    if report is not None:
        return tr(UNEXPECTED_TEXT)
    return tr("UVR stopped because of an error it does not recognize ({0}). The full details are in the Error Log.").format(type(exception).__name__) + "\n\n" + tr(CONTACT_DEV)


def error_title(report=None) -> str:
    """The dialog's title: the failure's category, or UVR5's plain "Error" without a report."""
    from uvr6.ui.i18n import tr

    return tr(report.failure.category) if report is not None else tr("Error")


def error_log_text(process_method: str, exception: BaseException, settings_dump: str = "", report=None) -> str:
    """Return the full text for the error log page (UVR5 ``error_text``), with the
    record of what UVR knew and tried: the category, the backend, the model, the recovery attempts
    with their outcome, and the final error. Always in English, whatever language the window
    shows: the developer reads these logs."""
    from datetime import datetime

    message = _exception_text(exception)
    friendly = friendly_error(exception, report, english=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    text = f"Last Error Received:\n\nProcess: {process_method}\n\n{friendly}\n\n"
    if report is not None:
        text += "What UVR Found:\n\n" + "\n".join(report.log_lines()) + "\n\n"
    text += f"Raw Error Details:\n\n{message}\nError Time Stamp [{stamp}]\n"
    settings_dump = without_private_settings(settings_dump)
    if settings_dump:
        text += f"\nFull Application Settings:\n\n{settings_dump}\n"
    return text


# Settings that never go into the Error Log or last_error.txt, which users send to others. UVR5
# left its download code out of the same dump (UVR.py, process_end_error).
PRIVATE_SETTINGS = ("user_code",)


def without_private_settings(settings_dump: str) -> str:
    """The settings dump (the JSON of the settings) without the private settings."""
    import json

    if not settings_dump or not any(key in settings_dump for key in PRIVATE_SETTINGS):
        return settings_dump
    try:
        data = json.loads(settings_dump)
    except ValueError:
        return settings_dump
    if not isinstance(data, dict):
        return settings_dump
    for key in PRIVATE_SETTINGS:
        data.pop(key, None)
    return json.dumps(data, indent=2)
