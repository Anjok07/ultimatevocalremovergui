"""UVR vocabulary: stems, process methods, option lists, defaults.

Names are kept from UVR5's gui_data/constants.py so the ported inference
code and saved settings read the same. UI strings (help hints, dialog
text) live in uvr6.ui.strings instead of here.
"""
from __future__ import annotations

import platform
import re
from pathlib import Path

# ---------------------------------------------------------------- platform
OPERATING_SYSTEM = platform.system()
SYSTEM_ARCH = platform.platform()
SYSTEM_PROC = platform.processor()
ARM = "arm"
IS_WINDOWS = OPERATING_SYSTEM == "Windows"
IS_MACOS = OPERATING_SYSTEM == "Darwin"
IS_LINUX = OPERATING_SYSTEM == "Linux"
IS_APPLE_SILICON = IS_MACOS and (SYSTEM_PROC == ARM or ARM in SYSTEM_ARCH)

CPU = "cpu"
CUDA_DEVICE = "cuda"
DIRECTML_DEVICE = "privateuseone"
MPS_DEVICE = "mps"

DEFAULT = "Default"
DEF_OPT = DEFAULT
AUTO_SELECT = "Auto"
CALCULATE_SELECT = "Calculate"
USER_INPUT = "User Input"
OPT_SEPARATOR = "─" * 70
OPT_SEPARATOR_SAVE = "─" * 30

# ---------------------------------------------------------------- process methods
VR_ARCH_TYPE = "VR Arc"
MDX_ARCH_TYPE = "MDX-Net"
DEMUCS_ARCH_TYPE = "Demucs"
VR_ARCH_PM = "VR Architecture"
ENSEMBLE_MODE = "Ensemble Mode"
AUDIO_TOOLS = "Audio Tools"
APOLLO_TYPE = "Apollo"
MEDLEYVOX_TYPE = "MedleyVox"            # a voice separation tool model folder
UNIVERSR_TYPE = "UniverSR"              # an audio upscaling tool model folder
AUDIOSR_TYPE = "AudioSR"                # the latent diffusion upscaler tool model folder
HISTORICAL_DENOISER_TYPE = "Historical Denoiser"   # the old recording denoiser tool model folder
MIDI_TYPE = "MIDI"                      # the music to MIDI transcription tool model folder (MuScriptor)
ENSEMBLE_STEM_CHECK = "Ensemble Stem"
ENSEMBLE_CHECK = "ensemble check"
KARAOKEE_CHECK = "kara check"
SECONDARY_MODEL = "Secondary Model"
PROCESS_METHODS = (VR_ARCH_PM, MDX_ARCH_TYPE, DEMUCS_ARCH_TYPE, ENSEMBLE_MODE, AUDIO_TOOLS)
MULTI_STEM_NETS = [MDX_ARCH_TYPE, DEMUCS_ARCH_TYPE]
ENSEMBLE_PARTITION = ": "

# ---------------------------------------------------------------- demucs versions
DEMUCS_V1 = "v1"
DEMUCS_V2 = "v2"
DEMUCS_V3 = "v3"
DEMUCS_V4 = "v4"
VERSION_LIST_DEMUCS = [DEMUCS_V3, DEMUCS_V4]
DEMUCS_V3_ARCH_TYPE = "Demucs v3"
DEMUCS_V4_ARCH_TYPE = "Demucs v4"
DEMUCS_NEWER_ARCH_TYPES = [DEMUCS_V3_ARCH_TYPE, DEMUCS_V4_ARCH_TYPE]
DEMUCS_V1_TAG = "v1 | "
DEMUCS_V2_TAG = "v2 | "
DEMUCS_V3_TAG = "v3 | "
DEMUCS_V4_TAG = "v4 | "
DEMUCS_NEWER_TAGS = [DEMUCS_V3_TAG, DEMUCS_V4_TAG]
DEMUCS_VERSION_MAPPER = {
    DEMUCS_V1: DEMUCS_V1_TAG,
    DEMUCS_V2: DEMUCS_V2_TAG,
    DEMUCS_V3: DEMUCS_V3_TAG,
    DEMUCS_V4: DEMUCS_V4_TAG,
}
DEMUCS_6_STEM_MODEL = "htdemucs_6s"
DEMUCS_UVR_MODEL = "UVR_Model"
STEMS_KEY = "stems"
VERSION_KEY = "version"

# ---------------------------------------------------------------- model metadata keys
IS_KARAOKEE = "is_karaoke"
IS_BV_MODEL = "is_bv_model"
IS_BV_MODEL_REBAL = "is_bv_model_rebalanced"
NO_MODEL = "No Model Selected"
CHOOSE_MODEL = "Choose Model"
DOWNLOAD_MORE = "Download More Models"
OPEN_MODELS_FOLDER = "Open Model Folder"
INSTALL_NEW_MODEL = "Install Model"
CHANGE_A_MODEL_DEFAULT = "Edit Model Config"
MANAGE_MODELS = "Manage Models"
INPUT_STEM_NAME = "Input Stem Name"

MDX23C_MODEL_TYPE = "MDX23C"
BSRO_MODEL_TYPE = "BS-Roformer"
BSRO_NEW_MODEL_TYPE, BSRO_NEW_MODEL_TYPE_ = "BS-Roformer v2", "BS-Roformer New"
MELRO_MODEL_TYPE = "MelBand-Roformer"
MELRO_NEW_MODEL_TYPE, MELRO_NEW_MODEL_TYPE_ = "MelBand-Roformer v2", "MelBand-Roformer New"
SCNET_MODEL_TYPE = "SCNet"
BANDIT_MODEL_TYPE = "Bandit"
BANDIT_2_MODEL_TYPE, BANDIT_2_MODEL_TYPE_ = "Bandit v2", "Bandit 2"
SET_MODEL_TYPE_MENU = (
    MDX23C_MODEL_TYPE,
    SCNET_MODEL_TYPE,
    BANDIT_MODEL_TYPE,
    BANDIT_2_MODEL_TYPE,
    BSRO_MODEL_TYPE,
    BSRO_NEW_MODEL_TYPE,
    MELRO_MODEL_TYPE,
    MELRO_NEW_MODEL_TYPE,
)

# ---------------------------------------------------------------- file extensions
BIN_EXT = ".bin"
ONNX = ".onnx"
CKPT = ".ckpt"
CKPT_C = ".ckptc"
YAML = ".yaml"
PTH = ".pth"
PT_EXT = ".pt"
TH_EXT = ".th"
JSON = ".json"
ALIAS_EXT = ".uvralias"

# ---------------------------------------------------------------- stems
ALL_STEMS = "All Stems"
VOCAL_STEM = "Vocals"
INST_STEM = "Instrumental"
OTHER_STEM = "Other"
BASS_STEM = "Bass"
DRUM_STEM = "Drums"
GUITAR_STEM = "Guitar"
PIANO_STEM = "Piano"
SYNTH_STEM = "Synthesizer"
STRINGS_STEM = "Strings"
WOODWINDS_STEM = "Woodwinds"
BRASS_STEM = "Brass"
WIND_INST_STEM = "Wind Inst"
NO_OTHER_STEM = "No Other"
NO_BASS_STEM = "No Bass"
NO_DRUM_STEM = "No Drums"
NO_GUITAR_STEM = "No Guitar"
NO_PIANO_STEM = "No Piano"
NO_SYNTH_STEM = "No Synthesizer"
NO_STRINGS_STEM = "No Strings"
NO_WOODWINDS_STEM = "No Woodwinds"
NO_WIND_INST_STEM = "No Wind Inst"
NO_BRASS_STEM = "No Brass"
PRIMARY_STEM = "Primary Stem"
SECONDARY_STEM = "Secondary Stem"
LEAD_VOCAL_STEM = "lead_only"
BV_VOCAL_STEM = "backing_only"
LEAD_VOCAL_STEM_I = "with_lead_vocals"
BV_VOCAL_STEM_I = "with_backing_vocals"
LEAD_VOCAL_STEM_LABEL = "Lead Vocals"
BV_VOCAL_STEM_LABEL = "Backing Vocals"
NOISE_STEM = "Noise"
REVERB_STEM = "Reverb"
SIMILARITY_STEM = "Similarity"
NO_SIMILARITY_STEM = "Difference"
NO_STEM = "No "

VOCAL_STEM_ONLY = f"{VOCAL_STEM} Only"
INST_STEM_ONLY = f"{INST_STEM} Only"
PRIMARY_STEM_ONLY = f"{PRIMARY_STEM} Only"
IS_SAVE_INST_ONLY = "save_only_inst"
IS_SAVE_VOC_ONLY = "save_only_voc"

DEVERB_MAPPER = {
    "Main Vocals Only": VOCAL_STEM,
    "Lead Vocals Only": LEAD_VOCAL_STEM_LABEL,
    "Backing Vocals Only": BV_VOCAL_STEM_LABEL,
    "All Vocal Types": "ALL",
}
BALANCE_VALUES = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

DEMUCS_2_SOURCE = ["instrumental", "vocals"]
DEMUCS_4_SOURCE = ["drums", "bass", "other", "vocals"]
DEMUCS_6_SOURCE = ["drums", "bass", "other", "vocals", "guitar", "piano"]
DEMUCS_2_SOURCE_MAPPER = {INST_STEM: 0, VOCAL_STEM: 1}
DEMUCS_4_SOURCE_MAPPER = {BASS_STEM: 0, DRUM_STEM: 1, OTHER_STEM: 2, VOCAL_STEM: 3}
DEMUCS_6_SOURCE_MAPPER = {BASS_STEM: 0, DRUM_STEM: 1, OTHER_STEM: 2, VOCAL_STEM: 3, GUITAR_STEM: 4, PIANO_STEM: 5}
DEMUCS_4_SOURCE_LIST = [BASS_STEM, DRUM_STEM, OTHER_STEM, VOCAL_STEM]
DEMUCS_6_SOURCE_LIST = [BASS_STEM, DRUM_STEM, OTHER_STEM, VOCAL_STEM, GUITAR_STEM, PIANO_STEM]

STEM_SET_MENU = (
    VOCAL_STEM, INST_STEM, OTHER_STEM, BASS_STEM, DRUM_STEM, GUITAR_STEM, PIANO_STEM,
    SYNTH_STEM, STRINGS_STEM, WOODWINDS_STEM, BRASS_STEM, WIND_INST_STEM, NOISE_STEM, REVERB_STEM,
)
STEM_SET_MENU_ONLY = list(STEM_SET_MENU) + [OPT_SEPARATOR_SAVE, INPUT_STEM_NAME]
STEM_SET_MENU_2 = (
    OTHER_STEM, BASS_STEM, DRUM_STEM, GUITAR_STEM, PIANO_STEM, SYNTH_STEM, STRINGS_STEM,
    WOODWINDS_STEM, BRASS_STEM, WIND_INST_STEM, NOISE_STEM, REVERB_STEM,
)

STEM_PAIR_MAPPER = {
    VOCAL_STEM: INST_STEM,
    INST_STEM: VOCAL_STEM,
    SIMILARITY_STEM: NO_SIMILARITY_STEM,
    NO_SIMILARITY_STEM: SIMILARITY_STEM,
    LEAD_VOCAL_STEM: BV_VOCAL_STEM,
    BV_VOCAL_STEM: LEAD_VOCAL_STEM,
    PRIMARY_STEM: SECONDARY_STEM,
}

NON_ACCOM_STEMS = (
    VOCAL_STEM, OTHER_STEM, BASS_STEM, DRUM_STEM, GUITAR_STEM, PIANO_STEM,
    SYNTH_STEM, STRINGS_STEM, WOODWINDS_STEM, BRASS_STEM, WIND_INST_STEM,
)
MDX_NET_FREQ_CUT = [VOCAL_STEM, INST_STEM]

DEMUCS_4_STEM_OPTIONS = (ALL_STEMS, VOCAL_STEM, OTHER_STEM, BASS_STEM, DRUM_STEM)
DEMUCS_6_STEM_OPTIONS = (ALL_STEMS, VOCAL_STEM, OTHER_STEM, BASS_STEM, DRUM_STEM, GUITAR_STEM, PIANO_STEM)
DEMUCS_2_STEM_OPTIONS = (VOCAL_STEM, INST_STEM)
DEMUCS_4_STEM_CHECK = (OTHER_STEM, BASS_STEM, DRUM_STEM)

# ---------------------------------------------------------------- ensemble
CHOOSE_STEM_PAIR = "Choose Stem Pair"
VOCAL_PAIR = f"{VOCAL_STEM}/{INST_STEM}"
INST_PAIR = f"{INST_STEM}/{VOCAL_STEM}"
OTHER_PAIR = f"{OTHER_STEM}/{NO_OTHER_STEM}"
DRUM_PAIR = f"{DRUM_STEM}/{NO_DRUM_STEM}"
BASS_PAIR = f"{BASS_STEM}/{NO_BASS_STEM}"
FOUR_STEM_ENSEMBLE = "4 Stem Ensemble"
MULTI_STEM_ENSEMBLE = "Multi-stem Ensemble"
ENSEMBLE_MAIN_STEM = (CHOOSE_STEM_PAIR, VOCAL_PAIR, OTHER_PAIR, DRUM_PAIR, BASS_PAIR, FOUR_STEM_ENSEMBLE, MULTI_STEM_ENSEMBLE)

MIN_SPEC = "Min Spec"
MAX_SPEC = "Max Spec"
AUDIO_AVERAGE = "Average"
MAX_MIN = f"{MAX_SPEC}/{MIN_SPEC}"
MAX_MAX = f"{MAX_SPEC}/{MAX_SPEC}"
MAX_AVE = f"{MAX_SPEC}/{AUDIO_AVERAGE}"
MIN_MAX = f"{MIN_SPEC}/{MAX_SPEC}"
MIN_MIX = f"{MIN_SPEC}/{MIN_SPEC}"
MIN_AVE = f"{MIN_SPEC}/{AUDIO_AVERAGE}"
AVE_MAX = f"{AUDIO_AVERAGE}/{MAX_SPEC}"
AVE_MIN = f"{AUDIO_AVERAGE}/{MIN_SPEC}"
AVE_AVE = f"{AUDIO_AVERAGE}/{AUDIO_AVERAGE}"
ENSEMBLE_TYPE = (MAX_MIN, MAX_MAX, MAX_AVE, MIN_MAX, MIN_MIX, MIN_AVE, AVE_MAX, AVE_MIN, AVE_AVE)
ENSEMBLE_TYPE_4_STEM = (MAX_SPEC, MIN_SPEC, AUDIO_AVERAGE)
# the complete set (uvr6.audio.ensemble_algorithms has the semantics and the labels)
MEDIAN_SPEC = "Median Spec"
AVERAGE_SPEC = "Average Spec"
MAX_WAVE = "Max Wave"
MIN_WAVE = "Min Wave"
MEDIAN_WAVE = "Median Wave"
ENSEMBLE_ALGORITHMS = (MAX_SPEC, MIN_SPEC, MEDIAN_SPEC, AVERAGE_SPEC, MAX_WAVE, MIN_WAVE, MEDIAN_WAVE, AUDIO_AVERAGE)
ENSEMBLE_TYPE_ALL = ENSEMBLE_TYPE + tuple(f"{k}/{k}" for k in (MEDIAN_SPEC, AVERAGE_SPEC, MAX_WAVE, MIN_WAVE, MEDIAN_WAVE))
ENSEMBLE_TYPE_4_STEM_ALL = ENSEMBLE_ALGORITHMS
CHOOSE_ENSEMBLE_OPTION = "Choose Option"
SAVE_ENSEMBLE = "Save Ensemble"
CLEAR_ENSEMBLE = "Clear Selection(s)"
ENSEMBLE_OPTIONS = [OPT_SEPARATOR_SAVE, SAVE_ENSEMBLE, CLEAR_ENSEMBLE]

# ---------------------------------------------------------------- audio tools
MANUAL_ENSEMBLE = "Manual Ensemble"
TIME_STRETCH = "Time Stretch"
CHANGE_PITCH = "Change Pitch"
ALIGN_INPUTS = "Align Inputs"
MATCH_INPUTS = "Matchering"
PHASE_REPAIR = "Phase Swapper"
APOLLO_RESTORE = "Apollo Restore"
MEDLEYVOX_SEPARATE = "Separate Voices (MedleyVox)"
UNIVERSR_UPSCALE = "Upscale Audio (UniverSR)"         # 8 to 24 kHz content to 48 kHz
AUDIOSR_UPSCALE = "Upscale Audio (AudioSR)"           # any bandwidth to 48 kHz by latent diffusion
HISTORICAL_DENOISE = "Denoise Recording (Historical)"  # the two stage U-Net for old recordings
KEY_TEMPO_MATCH = "Key & Tempo Match"      # Track A to Track B's key and tempo
AUTOMASHUP = "AutoMashup"                  # the remixer: a main track remixed with other songs
AUDIO_TO_MIDI = "Audio to MIDI"            # a song or a stem written out as a MIDI file
COMBINE_INPUTS = "Combine Inputs"
# Every tool runs on every platform: the two Rubber Band tools check for the
# binary when they start and say how to install it.
AUDIO_TOOL_OPTIONS = (MANUAL_ENSEMBLE, TIME_STRETCH, CHANGE_PITCH, ALIGN_INPUTS, KEY_TEMPO_MATCH, AUTOMASHUP, MATCH_INPUTS,
                      APOLLO_RESTORE, PHASE_REPAIR, MEDLEYVOX_SEPARATE, UNIVERSR_UPSCALE, HISTORICAL_DENOISE, AUDIOSR_UPSCALE,
                      AUDIO_TO_MIDI)
# Audio to MIDI: which instruments the transcription may write (All Instruments lets the model decide)
MIDI_INSTRUMENTS = ("All Instruments", "Piano", "Guitar", "Bass", "Drums", "Vocals")
# the historical denoiser's published networks work at 22.05 kHz (the PyTorch port) or 44.1 kHz (the paper)
HISTORICAL_DENOISER_RATES = (22050, 44100)
MEDLEYVOX_MODES = ("Whole file", "Chunked")     # the reference's whole file run, or its ola chunking
# UniverSR: the content bandwidth the model is told (Auto reads it from an 8, 12, 16 or 24 kHz file), the
# fixed grid ODE methods its solver offers
UNIVERSR_BANDWIDTHS = ("Auto (file rate)", "8 kHz", "12 kHz", "16 kHz", "24 kHz")
UNIVERSR_ODE_METHODS = ("euler", "midpoint", "rk4")
# what the ODE Method dropdown shows for each saved name. The setting keeps the solver's own
# lower case names
UNIVERSR_ODE_METHOD_LABELS = {"euler": "Euler", "midpoint": "Midpoint", "rk4": "RK4"}
# AudioSR: the entry point's whole file pass or its 15 s chunking, what a stereo file's channels are, and the
# cutoff the low pass front end uses (Auto is the reference's detector). The box lists these and takes any
# typed frequency (uvr6.settings.frequency)
AUDIOSR_MODES = ("Chunked", "Whole file")
AUDIOSR_CHANNEL_MODES = ("Each channel", "Mid and side")
AUDIOSR_CUTOFFS = ("Auto", "4 kHz", "6 kHz", "8 kHz", "10 kHz", "12 kHz", "16 kHz", "20 kHz")
# Apollo Restore: where the input is cut before the model hears it, from the same kind of box (Off is UVR5's)
APOLLO_CUTOFFS = ("Off", "8 kHz", "10 kHz", "12 kHz", "14 kHz", "16 kHz", "17 kHz", "18 kHz", "20 kHz")
MANUAL_ENSEMBLE_OPTIONS = (MIN_SPEC, MAX_SPEC, AUDIO_AVERAGE, COMBINE_INPUTS)
MANUAL_ENSEMBLE_OPTIONS_ALL = ENSEMBLE_ALGORITHMS + (COMBINE_INPUTS,)
TIME_TEXT = "_time_stretched"
PITCH_TEXT = "_pitch_shifted"
TIME_PITCH = ("1.0", "2.0", "3.0", "4.0")
PHASE_LOW_CUT = ("500", "700")
PHASE_HIGH_CUT = ("5000", "7000")

# ---------------------------------------------------------------- option lists
CHUNKS = (AUTO_SELECT, "1", "5", "10", "15", "20", "25", "30", "35", "40", "45", "50",
          "55", "60", "65", "70", "75", "80", "85", "90", "95", "Full")
BATCH_SIZE = (DEF_OPT, "2", "3", "4", "5", "6", "7", "8", "9", "10")
VOL_COMPENSATION = (AUTO_SELECT, CALCULATE_SELECT)
MARGIN_SIZE = ("44100", "22050", "11025")
DEMUCS_SEGMENTS = (DEF_OPT, "1", "5", "10", "15", "20", "25", "30", "35", "40", "45", "50",
                   "55", "60", "65", "70", "75", "80", "85", "90", "95", "100")
DEMUCS_SHIFTS = tuple(range(0, 21))
SEMITONE_SEL = tuple(range(-12, 13))
NOUT_SEL = (8, 16, 32, 48, 64)
NOUT_LSTM_SEL = (64, 128)
DEMUCS_OVERLAP = (0.25, 0.50, 0.75, 0.99)
MDX_OVERLAP = (DEF_OPT, 0.25, 0.50, 0.75, 0.99)
MDX23_OVERLAP = range(2, 51)
APOLLO_OVERLAP = range(0, 51)
VR_AGGRESSION = range(0, 51)
APOLLO_CHUNK = range(1, 51)
VR_WINDOW = ("320", "512", "1024")
VR_CROP = ("256", "512", "1024")
POST_PROCESSES_THREASHOLD_VALUES = ("0.1", "0.2", "0.3")
MDX_POP_STEMS = ("Vocals", "Instrumental", "Other", "Drums", "Bass")
MDX_POP_NFFT = ("4096", "5120", "6144", "7680", "8192", "16384")
MDX_POP_DIMF = ("2048", "3072", "4096")
DENOISE_NONE, DENOISE_S, DENOISE_M = "None", "Standard", "Denoise Model"
MDX_DENOISE_OPTION = [DENOISE_NONE, DENOISE_S, DENOISE_M]
MDX_SEGMENTS = [DEFAULT] + list(range(32, 4000 + 1, 32))

DEMUD_PHASE_ROTATE = "Phase Rotate"
DEMUD_PHASE_INVERT = "Phase Remix"
DEMUD_COMBINE_METHODS = "Combine Methods"
DEMUD_OPTIONS = (DEMUD_PHASE_ROTATE, DEMUD_PHASE_INVERT, DEMUD_COMBINE_METHODS)

# Align tool mappers
TIME_WINDOW_MAPPER = {
    "None": None,
    "1": [0.0625], "2": [0.125], "3": [0.25], "4": [0.5], "5": [0.75], "6": [1], "7": [2],
    "Shifts: Low": [0.0625, 0.5],
    "Shifts: Medium": [0.0625, 0.125, 0.5],
    "Shifts: High": [0.0625, 0.125, 0.25, 0.5],
}
INTRO_MAPPER = {
    "Default": [10], "1": [8], "2": [6], "3": [4], "4": [2],
    "Shifts: Low": [1, 10], "Shifts: Medium": [1, 10, 8], "Shifts: High": [1, 10, 8, 6, 4],
}
VOLUME_MAPPER = {
    "None": (0, [0]),
    "Low": (-4, range(0, 8)),
    "Medium": (-6, range(0, 12)),
    "High": (-6, [x * 0.5 for x in range(0, 25)]),
    "Very High": (-10, [x * 0.5 for x in range(0, 41)]),
}
NONE_P = "None"
VLOW_P = "Shifts: Very Low"
LOW_P = "Shifts: Low"
MED_P = "Shifts: Medium"
HIGH_P = "Shifts: High"
VHIGH_P = "Shifts: Very High"
VMAX_P = "Shifts: Maximum"
PHASE_SHIFTS_OPT = {NONE_P: 190, VLOW_P: 180, LOW_P: 90, MED_P: 45, HIGH_P: 20, VHIGH_P: 10, VMAX_P: 1}
AUTO_PHASE = "Automatic"
POSITIVE_PHASE = "Positive Phase"
NEGATIVE_PHASE = "Negative Phase"
OFF_PHASE = "Native Phase"
ALIGN_PHASE_OPTIONS = [AUTO_PHASE, POSITIVE_PHASE, NEGATIVE_PHASE, OFF_PHASE]

# ---------------------------------------------------------------- output
WAV = "WAV"
FLAC = "FLAC"
MP3 = "MP3"
MP3_BIT_RATES = ("32k", "48k", "64k", "96k", "128k", "160k", "224k", "256k", "320k")
WAV_TYPE = ("PCM_U8", "PCM_16", "PCM_24", "PCM_32", "32-bit Float", "64-bit Float")
GPU_DEVICE_NUM_OPTS = (DEFAULT, "0", "1", "2", "3", "4", "5", "6", "7", "8")

SELECT_SAVED_SET = "Choose Option"
SAVE_SETTINGS = "Save Current Settings"
RESET_TO_DEFAULT = "Reset to Default"
SAVE_SET_OPTIONS = [OPT_SEPARATOR_SAVE, SAVE_SETTINGS, RESET_TO_DEFAULT]
VR_ARCH_SETTING_LOAD = "Load for VR Arch"
MDX_SETTING_LOAD = "Load for MDX-Net"
DEMUCS_SETTING_LOAD = "Load for Demucs"
ALL_ARCH_SETTING_LOAD = "Load for Full Application"

# ---------------------------------------------------------------- input files
FFMPEG_EXT = (".aac", ".aiff", ".alac", ".flac", ".FLAC", ".mov", ".mp4", ".MP4",
              ".m4a", ".M4A", ".mp2", ".mp3", "MP3", ".mpc", ".mpc8",
              ".mpeg", ".ogg", ".OGG", ".tta", ".wav", ".wave", ".WAV", ".WAVE", ".wma", ".webm",
              ".eac3", ".mkv", ".opus", ".OPUS")
ANY_EXT = ""

# ---------------------------------------------------------------- input validation
REG_PITCH = r"^[-+]?(1[0]|[0-9]([.][0-9]*)?)$"
REG_TIME = r"^[+]?(1[0]|[0-9]([.][0-9]*)?)$"
REG_COMPENSATION = r"\b^(1[0]|[0-9]([.][0-9]*)?|Auto|Calculate|None)$\b"
REG_THES_POSTPORCESS = r"\b^([0]([.][0-9]{0,6})?)$\b"
REG_MARGIN = r"\b^[0-9]*$\b"
REG_SEGMENTS = r"\b^(200|1[0-9][0-9]|[1-9][0-9]?|Default)$\b"
REG_SAVE_INPUT = r"\b^([a-zA-Z0-9 -]{0,25})$\b"
REG_APOLLO_SAVE_INPUT = r"\b^([a-zA-Z0-9 -]{0,20})$\b"
REG_INPUT_STEM_NAME = r"^(No )?[a-zA-Z]+( [a-zA-Z]+){0,2}$"
REG_SEMITONES = r"^-?(20\.00|[01]?\d(\.\d{1,2})?|20)$"
REG_AGGRESSION = r"^[-+]?[0-9]\d*?$"
REG_CHUNK_APO = r"^[1-9]\d*$"
REG_OVERLAP_APO = r"^[0-9]\d*$"
REG_WINDOW = r"\b^[0-9]{0,4}$\b"
REG_SHIFTS = r"\b^[0-9]*$\b"
REG_BATCHES = r"\b^([0-9]*?|Default)$\b"
REG_OVERLAP = r"\b^([0]([.][0-9]{0,6})?|Default)$\b"
REG_OVERLAP23 = r"\b^([1][0-9]|[2-9][0-9]*|Default)$\b"
REG_MDX_SEG = r"\b(?:" + "|".join(str(num) for num in range(32, 1000001, 32)) + r"|Default)$\b"
REG_ALIGN = r"^[-+]?[0-9]\d*?$"
REG_VOL_COMP = r"^\d+\.\d{1,9}$"

# ---------------------------------------------------------------- helpers


def demucs_output_map(sources) -> dict:
    """Stem name to row of the separated array, for a Demucs model whose file lists ``sources``
    (any number of them). UVR swaps the first two rows after separating (demix_demucs, as UVR5
    did), so the standard four and six stem models give DEMUCS_4_SOURCE_MAPPER and
    DEMUCS_6_SOURCE_MAPPER exactly, in the same order."""
    rows = list(range(len(sources)))
    if len(rows) >= 2:
        rows[0], rows[1] = 1, 0
    pairs = [(str(name).strip().capitalize(), row) for name, row in zip(sources, rows)]
    return dict(sorted(pairs, key=lambda pair: pair[1]))


def secondary_stem(stem: str) -> str:
    """The complementary stem name (Vocals -> Instrumental, Drums -> No Drums)."""
    stem = stem if stem else NO_STEM
    if stem in STEM_PAIR_MAPPER:
        result = stem
        for key, value in STEM_PAIR_MAPPER.items():
            if stem in key:
                result = value
        return result
    return stem.replace(NO_STEM, "") if NO_STEM in stem else f"{NO_STEM}{stem}"


def can_write_to_directory(directory_path) -> bool:
    path = Path(directory_path)
    if not path.exists() or not path.is_dir():
        return False
    # a test file of a name no other file has, so a file already in the folder is never
    # written over or deleted
    import os
    import tempfile

    try:
        fd, test_file = tempfile.mkstemp(prefix=".write_test", suffix=".tmp", dir=str(path))
        with os.fdopen(fd, "w") as f:
            f.write("test")
        os.unlink(test_file)
        return True
    except OSError:
        return False


def capitalize_words(s: str) -> str:
    return " ".join(word.capitalize() for word in s.split(" "))


def shorten_string(input_string: str, max_length: int = 43, truncation_marker: str = "..)") -> str:
    if len(input_string) <= max_length:
        return input_string
    return input_string[: max_length - len(truncation_marker)] + truncation_marker


def is_valid_input(pattern: str, value: str) -> bool:
    return re.fullmatch(pattern, str(value)) is not None


# ---------------------------------------------------------------- download center (UVR5 values)
DOWNLOAD_FAILED = "Download Failed"
DOWNLOAD_STOPPED = "Download Stopped"
DOWNLOAD_COMPLETE = "Download Complete"
DOWNLOAD_UPDATE_COMPLETE = "Update Download Complete"
NO_CONNECTION = "No Internet Connection"
VIP_SELECTION = "VIP:"
NO_NEW_MODELS = "All Available Models Downloaded"
SINGLE_DOWNLOAD = "Downloading Item 1/1..."
DOWNLOADING_ITEM = "Downloading Item"
FILE_EXISTS = "File already exists!"
DOWNLOADING_UPDATE = "Downloading Update..."
ALL_TYPES = "ALL"

# ---------------------------------------------------------------- links (UVR5 values)
DOWNLOAD_CHECKS = "https://raw.githubusercontent.com/TRvlvr/application_data/main/filelists/download_checks.json"
MDX_MODEL_DATA_LINK = "https://raw.githubusercontent.com/TRvlvr/application_data/main/mdx_model_data/model_data_new.json"
VR_MODEL_DATA_LINK = "https://raw.githubusercontent.com/TRvlvr/application_data/main/vr_model_data/model_data_new.json"
MDX23_CONFIG_CHECKS = "https://raw.githubusercontent.com/TRvlvr/application_data/main/mdx_model_data/mdx_c_configs/"
BULLETIN_CHECK = "https://raw.githubusercontent.com/TRvlvr/application_data/main/bulletin.txt"
DEMUCS_MODEL_NAME_DATA_LINK = "https://raw.githubusercontent.com/TRvlvr/application_data/main/demucs_model_data/model_name_mapper.json"
MDX_MODEL_NAME_DATA_LINK = "https://raw.githubusercontent.com/TRvlvr/application_data/main/mdx_model_data/model_name_mapper.json"

# ---------------------------------------------------------------- UVR6's own notices
# The update notice and the bulletin of UVR6. UVR5 reads neither, and UVR6 never reads UVR5's
# update notice, so each application is told about its own updates only (uvr6/update_check.py).
UVR6_DATA_LINK = "https://raw.githubusercontent.com/Anjok07/uvr6_application_data/main/"
UPDATE_NOTICE_LINK = UVR6_DATA_LINK + "update_notice.json"
UVR6_BULLETIN_LINK = UVR6_DATA_LINK + "bulletin.txt"

# ---------------------------------------------------------------- download repos (UVR5 values)
NORMAL_REPO = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/"
UPDATE_REPO = "https://github.com/TRvlvr/model_repo/releases/download/uvr_update_patches/"

# ---------------------------------------------------------------- project links (UVR5 values)
UVR_GITHUB_LINK = "https://github.com/Anjok07/ultimatevocalremovergui"
UVR_RELEASES_LINK = UVR_GITHUB_LINK + "/releases/latest"
ISSUE_LINK = "https://github.com/Anjok07/ultimatevocalremovergui/issues/new"
DONATE_LINK_BMAC = "https://www.buymeacoffee.com/uvr5"
DONATE_LINK_PATREON = "https://www.patreon.com/uvr"

# ---------------------------------------------------------------- help window links (UVR5 menu_help values)
XMINUS_LINK = "https://x-minus.pro/ai"
UVR_ONLINE_LINK = "https://uvronline.app/ai"
MVSEP_LEADERBOARD_LINK = "https://mvsep.com/quality_checker/leaderboard.php"
FFMPEG_INSTALL_LINK = "https://www.wikihow.com/Install-FFmpeg-on-Windows"
RUBBERBAND_LINK = "https://breakfastquay.com/rubberband/"
MATCHERING_LINK = "https://github.com/sergree/matchering"
VOCAL_REMOVER_LINK = "https://github.com/tsurumeso/vocal-remover"
KUIELAB_LINK = "https://github.com/kuielab"
DEMUCS_LINK = "https://github.com/facebookresearch/demucs"
