"""Console messages the inference layer writes (UVR5 gui_data/constants.py).

The constants stay plain English literals: the console shows them through ``tr(M.NAME)``, and
tools/i18n/extract_strings.py reads them from here. The functions translate their own template."""
from __future__ import annotations

from uvr6.translate import tr

NEW_LINES = "\n\n"
NEW_LINE = "\n"
NO_LINE = ""
DONE = " Done!\n"
PROCESS_COMPLETE = "\nProcess complete\n"
PROCESS_COMPLETE_2 = "Process complete\n"
PROCESS_FAILED = "Process failed, please see error log\n"
PROCESS_STARTING_TEXT = "Process starting... "
PROCESS_STOPPED_BY_USER = "\n\nProcess stopped by user."
MISSING_MESS_TEXT = "is missing or corrupted."
SIMILAR_TEXT = "are the same."
NOT_ENOUGH_ERROR_TEXT = "Not enough files to process.\n"
LOADING_MODEL_TEXT = "Loading model"
INPUT_DIR_FAIL_TEXT = "The input file's folder is not writable. Saving to your last output folder instead...\n"
# fallbacks, in UVR5's words ("DirectML is incompatible with ... Defaulting to CPU")
GPU_FALLBACK = "{0} could not run this model. Defaulting to CPU."
GPU_STOPPED = "The GPU stopped responding. Defaulting to CPU until UVR is restarted."
GPU_UNSUPPORTED = "This version of UVR does not support the {0}. Defaulting to CPU."
GPU_UNSUPPORTED_NOTE = "Please Note: UVR has a second installer for NVIDIA cards that supports this one."
OUT_OF_MEMORY_RETRY = "Not enough GPU memory. Retrying with lower settings."
OUT_OF_MEMORY_STOP = "Not enough GPU memory to continue with the chosen settings."
GPU_SAFE_MODE_ON = "GPU Safe Mode is on for this run. Processing will take longer."
LOW_GPU_MEMORY = "GPU memory is low. Processing one chunk at a time."
SEGMENT_BY_HAND = "Segment Size is set manually. Processing one chunk at a time."
ENSEMBLING_OUTPUTS = "Ensembling outputs..."
SAVING_STEM = ("Saving ", " stem...")     # UVR5's pieces, the console uses SAVING_STEM_TEXT

INFERENCE_STEP_1 = "Running inference..."
INFERENCE_STEP_1_SEC = "Running inference (secondary model)..."
INFERENCE_STEP_1_PRE = "Running inference (pre-process model)..."
INFERENCE_STEP_1_VOC_S = "Splitting vocals..."
INFERENCE_STEP_2 = "Inference complete."
INFERENCE_STEP_2_SEC_CACHED = "Loading cached secondary model source(s)... Done!\n"
INFERENCE_STEP_2_PRIMARY_CACHED = " Model cache loaded.\n"
INFERENCE_STEP_DEVERBING = " Deverbing..."
# Process Left and Right Separately is on and runs for this model and file
SPLIT_CHANNELS_TEXT = " Processing the left and right channels separately..."


def INFERENCE_STEP_1_4_STEM(stem):
    return tr("Running inference (secondary model for {stem})...").format(stem=stem)


def INFERENCE_STEP_2_PRE(pm, m):
    return tr("Loading pre-process model ({pm}: {m})...").format(pm=pm, m=m)


def INFERENCE_STEP_2_SEC(pm, m):
    return tr("Loading secondary model ({pm}: {m})...").format(pm=pm, m=m)


def INFERENCE_STEP_2_VOC_S(pm, m):
    return tr("Loading vocal splitter model ({pm}: {m})...").format(pm=pm, m=m)


def INFERENCE_STEP_2_SEC_CACHED_MODOEL(pm, m):
    return tr("Secondary model ({pm}: {m}) cache loaded.\n").format(pm=pm, m=m)


def INFERENCE_STEP_2_PRE_CACHED_MODOEL(pm, m):
    return tr("Pre-process model ({pm}: {m}) cache loaded.\n").format(pm=pm, m=m)


def DIRECT_ML_INCOM(m):
    return tr("DirectML is incompatible with {m}. Defaulting to CPU.").format(m=m)


def MPS_INCOM(m):
    return tr("MPS is incompatible with {m}. Defaulting to CPU.").format(m=m)


def NEW_UPDATE_FOUND_TEXT(version):
    return tr("\n\nNew update found: {version}\n\nPress Check for Updates at the bottom of the General page in the Settings Guide "
              "to get it.").format(version=version)


def UPDATE_DOWNLOADING_TEXT(version):
    return tr("New update found: {version}. It is downloading in the background and installs when you close UVR.").format(
        version=version)


def UPDATE_READY_AT_CLOSE_TEXT(version):
    return tr("UVR {version} is downloaded. It installs when you close UVR, or press Restart to Update on the "
              "General page of the Settings Guide to install it now.").format(version=version)


def UPDATE_KEEP_WORKING_TEXT(version):
    return tr("UVR {version} is downloading in the background. You can keep working, and UVR says here when it's "
              "ready.").format(version=version)


def UPDATE_DOWNLOAD_FAILED_TEXT(version):
    return tr("UVR {version} could not be downloaded right now. UVR tries again the next time it opens, or press Check "
              "for Updates on the General page.").format(version=version)


def SAVING_STEM_TEXT(stem):
    return tr("Saving {stem} stem...").format(stem=stem)
