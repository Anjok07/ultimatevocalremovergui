"""The UVR settings record.

One key per UVR5 setting, same names, same defaults, so data.pkl, saved
settings presets and saved ensembles load unchanged. Values keep the loose
types UVR5 stored (numbers often arrive as strings from the old entry
widgets) and the inference layer converts them the way ModelData did.

Usage:
    settings = Settings()                 # defaults
    settings.window_size = 1024           # attribute access, validated key
    settings.to_dict() / Settings.from_dict(d)
"""
from __future__ import annotations

import copy
from typing import Any

from uvr6 import constants as c
from uvr6.settings.frequency import frequency_text, held, parse_frequency

SETTINGS_VERSION = 1

# The Rubber Band tuning, kept SEPARATE for each tool, so that nothing a user sets in one tool
# changes how another tool sounds. Each tool has its own key per option, "<prefix><option>": time_stretch_crispness,
# pitch_crispness, keytempo_crispness, automashup_crispness and so on. Every default adds nothing to the
# command line. Ignore Clipping belongs to the two tools whose channels
# render one by one (the render path never clips), Centre Focus to the two that render a stereo file.
RB_TUNING_DEFAULTS: dict[str, Any] = {"crispness": 5, "window": "Standard", "detector": "Compound", "transients": "On",
                                      "lamination": True, "smoothing": False}
RB_TOOL_OPTIONS: dict[str, dict[str, Any]] = {
    "time_stretch_": {**RB_TUNING_DEFAULTS, "ignore_clipping": True},
    "pitch_": {**RB_TUNING_DEFAULTS, "ignore_clipping": True},
    "keytempo_": {**RB_TUNING_DEFAULTS, "centre_focus": False},
    "automashup_": {**RB_TUNING_DEFAULTS, "centre_focus": False},
}
# the keys of the earlier shared set, copied once into every tool's keys (migrate_shared_rubberband)
RB_SHARED_PREFIX = "rubberband_"
RB_SHARED_OPTIONS = ("crispness", "window", "detector", "transients", "lamination", "smoothing", "ignore_clipping",
                     "centre_focus")


def rb_key(prefix: str, option: str) -> str:
    return f"{prefix}{option}"


def rb_tool_keys(prefix: str) -> tuple[str, ...]:
    """The tuning keys of one tool, in the order its controls show them."""
    return tuple(rb_key(prefix, option) for option in RB_TOOL_OPTIONS[prefix])


def migrate_shared_rubberband(data: dict[str, Any]) -> dict[str, Any]:
    """A file or a preset written with the shared "rubberband_<option>" keys: each value is copied into
    every tool's own key the data does not have yet, and the shared keys go. Nothing a user set is lost."""
    shared = {option: data[RB_SHARED_PREFIX + option] for option in RB_SHARED_OPTIONS if RB_SHARED_PREFIX + option in data}
    if not shared:
        return data
    out = {key: value for key, value in data.items() if not key.startswith(RB_SHARED_PREFIX)}
    for option, value in shared.items():
        for prefix, options in RB_TOOL_OPTIONS.items():
            if option in options:
                out.setdefault(rb_key(prefix, option), value)
    return out


# Verbatim from UVR5 gui_data/constants.py DEFAULT_DATA.
DEFAULT_DATA: dict[str, Any] = {
    "chosen_process_method": c.MDX_ARCH_TYPE,
    "vr_model": c.CHOOSE_MODEL,
    "aggression_setting": 5,
    "window_size": 512,
    "mdx_segment_size": c.DEF_OPT,
    "batch_size": c.DEF_OPT,
    "crop_size": 256,
    "is_tta": False,
    "is_output_image": False,
    "is_post_process": False,
    "is_high_end_process": False,
    "post_process_threshold": 0.2,
    "vr_voc_inst_secondary_model": c.NO_MODEL,
    "vr_other_secondary_model": c.NO_MODEL,
    "vr_bass_secondary_model": c.NO_MODEL,
    "vr_drums_secondary_model": c.NO_MODEL,
    "vr_is_secondary_model_activate": False,
    "vr_voc_inst_secondary_model_scale": 0.9,
    "vr_other_secondary_model_scale": 0.7,
    "vr_bass_secondary_model_scale": 0.5,
    "vr_drums_secondary_model_scale": 0.5,
    "demucs_model": c.CHOOSE_MODEL,
    "segment": c.DEMUCS_SEGMENTS[0],
    "overlap": c.DEMUCS_OVERLAP[0],
    "overlap_mdx": c.MDX_OVERLAP[0],
    "overlap_mdx23": "2",
    "shifts": 2,
    "chunks_demucs": c.CHUNKS[0],
    "margin_demucs": 44100,
    "is_chunk_demucs": False,
    "is_chunk_mdxnet": False,
    "is_primary_stem_only_Demucs": False,
    "is_secondary_stem_only_Demucs": False,
    "is_split_mode": True,
    "is_demucs_combine_stems": True,
    "is_mdx23_combine_stems": True,
    "demucs_voc_inst_secondary_model": c.NO_MODEL,
    "demucs_other_secondary_model": c.NO_MODEL,
    "demucs_bass_secondary_model": c.NO_MODEL,
    "demucs_drums_secondary_model": c.NO_MODEL,
    "demucs_is_secondary_model_activate": False,
    "demucs_voc_inst_secondary_model_scale": 0.9,
    "demucs_other_secondary_model_scale": 0.7,
    "demucs_bass_secondary_model_scale": 0.5,
    "demucs_drums_secondary_model_scale": 0.5,
    "demucs_stems": c.ALL_STEMS,
    "demucs_pre_proc_model": c.NO_MODEL,
    "is_demucs_pre_proc_model_activate": False,
    "is_demucs_pre_proc_model_inst_mix": False,
    "mdx_net_model": c.CHOOSE_MODEL,
    "chunks": c.CHUNKS[0],
    "margin": 44100,
    "compensate": c.AUTO_SELECT,
    "is_denoise": False,
    "denoise_option": "None",
    "phase_option": c.AUTO_PHASE,
    "phase_shifts": c.NONE_P,
    "is_save_align": False,
    "is_match_frequency_pitch": True,
    "is_demud": False,
    "is_match_silence": True,
    "is_spec_match": False,
    # Align Inputs: the alignment engine's mode and its Advanced Controls. The
    # UVR5 keys above stay for the Legacy (UVR5) mode and for presets written before.
    "align_mode": "Standard",
    "align_save_difference": True,
    "align_global_method": "Automatic",
    "align_max_offset": 30.0,
    "align_subsample": True,
    "align_drift": True,
    "align_local_timing": "Automatic",
    "align_local_range_ms": 15.0,
    "align_block_ms": 100.0,
    "align_interpolation": "High",
    "align_polarity": "Automatic",
    "align_level": "Automatic",
    "align_manual_gain_db": 0.0,
    "align_eq_match": "Off",
    "align_eq_segment_s": 30.0,
    "align_eq_fit": "Best Matches",
    "align_min_confidence": 25.0,
    "align_strict": False,
    # Output: the source's tags (title, artist, album, art...) carried to the outputs
    "is_preserve_metadata": True,
    # Performance profile: the batch sizes (and under Conservative Memory the segment
    # sizes) a run uses, from the device's memory; Custom is the Advanced Controls as they are
    "performance_profile": "Auto (Recommended)",
    # GPU Safe Mode (uvr6.inference.gpu_guard): Auto, On or Off. The machine's
    # own business, like the window preferences: never part of a preset.
    "gpu_safe_mode": "Auto (Recommended)",
    # Key & Tempo Match: what is matched and how it is rendered. The detected keys
    # and tempos belong to the tracks, not to the settings.
    "keytempo_match_key": True,
    "keytempo_match_tempo": True,
    "keytempo_quality": "Fine",
    "keytempo_formant": False,
    # AutoMashup: the songs of its window (a list of dicts: path, main, kind,
    # level_db, muted, solo, uvr6.tools.automashup_tool.MashupTrack) and the few choices that shape it
    "automashup_tracks": [],
    "automashup_amount": "Medium",
    "automashup_verses": False,
    "automashup_section_bars": "8",
    "automashup_chorus_layers": "2",
    "automashup_match_key": True,
    "automashup_variation": 0,
    # its Fine Tuning (matching, layering, flow). Every number is "Automatic" until the user sets it
    # (every knob has Automatic as its own choice, the default): AutoMashup
    # then uses its own value for these songs (AUTOMASHUP_AUTOMATIC below). A number the user set is
    # stored as the text its box shows ("12", "-3.5"), like the boxes that hold "Default".
    "automashup_max_stretch": "Automatic",      # percent of tempo change a remix track may get
    "automashup_max_shift": "Automatic",        # semitones a remix track may move (with Match Key on)
    "automashup_min_score": "Automatic",        # how well a part must fit to be placed, 0 to 1
    "automashup_part_level": "Automatic",       # dB, a part against the main track once matched in loudness
    "automashup_main_dip": "Automatic",         # dB, how far the main track dips under a part
    "automashup_low_cut": "Automatic",          # Hz, the low cut on a part (a bass part takes the low end instead)
    "automashup_fade_bars": "Automatic",        # bars, the fade in and out of a part
    "automashup_auto_fades": True,      # skip the long fade where a part starts or ends strongly
    "automashup_keep_phrases": True,    # prefer the next phrase of the same song
    # Remix Drums: off, a remix track's drums only set its beat and
    # stay out of the mix, the main song keeping its own. A saved file without the key gets Off
    "automashup_remix_drums": "Main drums",     # On, Main drums or Off, Main drums by default
    # Matchering: the two switches of the library's own result writer. The
    # defaults are the library's.
    "matchering_limiter": True,
    "matchering_normalize": True,
    # Matchering options: "Standard" is the library's own
    # value, not passed. Output Ceiling defaults to -1.0 dB (headroom
    # for MP3, AAC and streaming encodes), every other option to the library's plain call.
    "matchering_what": "Loudness and Tone",
    "matchering_tone_amount": 100,
    "matchering_ceiling": "-1.0 dB",
    "matchering_keep_width": False,
    "matchering_tone_detail": "Standard",
    "matchering_release": "Standard",
    # Ensemble spectrogram settings: the frame size and hop of the spectral
    # algorithms, and how inputs of different lengths meet
    "ensemble_fft_size": 2048,
    "ensemble_hop_divisor": 2,
    "ensemble_trim_shortest": False,
    # Ensemble Mode: how many times a model counts in an average (model -> a whole number from 2 to
    # 10). A model that is not here counts once, so the empty table is an unweighted ensemble
    "ensemble_model_weights": {},
    # Shift averaging: Standard is each architecture's own (Demucs' shifts, nothing
    # for the others), BigShifts turns the whole input by a step per pass and averages
    "shift_averaging": "Standard",
    "bigshifts_passes": 3,
    "bigshifts_step": 1.0,
    # Process Left and Right Separately: each channel of a stereo song runs through a stereo
    # network alone, as dual mono, and the two results are put back together (twice the time)
    "is_split_channels": False,
    # Settings > Interface: UVR's own windows open centered on the main window and move with it
    "is_keep_windows_centered": True,
    "is_mdx_c_seg_def": True,
    "is_mdx_c_seg_def_check": True,
    "is_use_torch_inference_mode": False,
    # UVR6 addition. UVR5's working tree hard wired ONNX Runtime off for MDX-Net
    # models (is_use_onnx_model) and converts them to torch instead. Off by default.
    "is_use_onnx_runtime": False,
    # UVR6 additions: how the window looks. Never part of a preset.
    "ui_scale": 1.0,                 # UI scale factor (see uvr6.ui.theme.SCALE_OPTIONS)
    "ui_theme": "UVR Dark",          # a name from uvr6.ui.theme.THEMES
    "ui_font": "",                   # "" for the theme's own font, or a name from uvr6.ui.theme.FONT_CHOICES
    "ui_language": "system",         # "system", "en", a shipped translation code, or "pack:<code>" for an installed language pack
    "is_show_advanced_main": False,  # the Advanced Controls drawer (architecture tuning) is open
    "is_open_results_player": False, # open the Finished Results player when a job completes
    "is_audible_scrub": False,       # the sound follows a drag across a waveform (off: silent until the release)
    "is_animate_banner": True,       # the wave banner moves (off: one still frame)
    "stop_icon": "Circle",           # the Stop button's icon on the main window (Settings, General): Circle or Square
    "is_splash_progress": True,      # the startup screen shows its bar and its line of text (off: the logo and the waves)
    "default_export_path": "",       # "Save Current Output Path as Default" / "Restore Default Output Path"
    "is_confirm_stop": True,         # Stop asks "Are you sure?" first (Settings, General). On by default: a
                                     # slip of the mouse must not end a long run
    "is_offer_crash_report": True,   # at the start after a crash UVR offers to save a report (Settings, General)
    "is_auto_update_app": True,      # Update UVR Automatically (Settings, General, Windows): a new version downloads in
                                     # the background and installs as UVR closes. Off: the Update Found box at start.
                                     # On by default, but it acts only once the user said yes (is_auto_update_asked)
    "is_auto_update_asked": False,   # the question at start about Update UVR Automatically was answered (or the box
                                     # clicked): until then nothing downloads or installs by itself
    "is_old_windows_told": False,    # Don't show this again, in the box at start on a Windows too old for DirectML
    "is_daily_count": True,          # Count this copy (Settings, General): once a day an installed
                                     # UVR adds one to a public count on GitHub, nothing about the user (uvr6/daily_count.py)
    "is_show_timings": False,        # "Verbose Mode" (Settings, General): the profile's choices, the
                                     # schedule, the stage timings and the finishing details (the Process Log has
                                     # them always). Off by default: the console is for the user
    "is_benchmark_mode": False,      # the device is synchronized at every stage end so the timings are exact: for
                                     # benchmarking, never set from the window
    "is_reduce_motion": False,       # no sliding drawer and a still banner (accessibility)
    "is_screen_reader_announcements": True,   # the run's start, quarters, end, errors and the Settings Guide's status
                                              # messages are announced to the screen reader
    "is_high_contrast_outlines": False,       # every control's border in the theme's text_faint instead of the quiet
                                              # border token: a stronger outline, the palette untouched
    "input_ranges": {},              # input path -> [start, end] seconds: the Input Manager's processing ranges
    "audio_tool_ranges": {},         # the same for Select Audio's files (the single-file Audio Tools)
    "dual_ranges": [],               # per pair of the two file tools: [[start, end] or null, [start, end] or null]
    # Output levels (is_normalization, UVR5's key, is the Normalize Output switch): the peak of every written
    # stem goes to the target, by one gain per file (Linked) or per stem; the limiter is the last stage.
    "normalize_target_db": 0.0,      # dBFS the loudest sample is moved to when Normalize Output is on
    "normalize_mode": "Linked",      # "Linked" (one gain for every stem of a file) or "Per Stem"
    "is_limiter": False,             # limit every written stem to limiter_ceiling_db
    "limiter_ceiling_db": 0.0,       # dBFS, never above 0.0
    "limiter_true_peak": False,      # the limiter looks between the samples (4 times oversampled)
    "is_invert_spec": False,
    "is_deverb_vocals": False,
    "deverb_vocal_opt": "Main Vocals Only",
    "voc_split_save_opt": "Lead Only",
    "is_mixer_mode": False,
    "mdx_batch_size": c.DEF_OPT,
    "mdx_voc_inst_secondary_model": c.NO_MODEL,
    "mdx_other_secondary_model": c.NO_MODEL,
    "mdx_bass_secondary_model": c.NO_MODEL,
    "mdx_drums_secondary_model": c.NO_MODEL,
    "mdx_is_secondary_model_activate": False,
    "mdx_voc_inst_secondary_model_scale": 0.9,
    "mdx_other_secondary_model_scale": 0.7,
    "mdx_bass_secondary_model_scale": 0.5,
    "mdx_drums_secondary_model_scale": 0.5,
    "mdx_stems": c.ALL_STEMS,
    "is_save_all_outputs_ensemble": True,
    "is_append_ensemble_name": False,
    "apollo_overlap": "2",
    "apollo_chunk_size": "5",
    "apollo_cutoff": c.APOLLO_CUTOFFS[0],       # Off: the input reaches the model as it is
    "apollo_model": c.CHOOSE_MODEL,
    "medleyvox_model": c.CHOOSE_MODEL,
    "medleyvox_mode": c.MEDLEYVOX_MODES[1],     # Chunked. A saved Whole file stays
    "universr_model": c.CHOOSE_MODEL,
    "historical_denoiser_model": c.CHOOSE_MODEL,
    "audiosr_model": c.CHOOSE_MODEL,
    "audiosr_steps": 50,
    "audiosr_guidance": 3.5,
    "audiosr_seed": 42,
    "audiosr_cutoff": c.AUDIOSR_CUTOFFS[0],
    "audiosr_mode": c.AUDIOSR_MODES[0],
    "audiosr_channels": c.AUDIOSR_CHANNEL_MODES[0],
    "midi_model": c.CHOOSE_MODEL,
    "midi_instruments": c.MIDI_INSTRUMENTS[0],
    "midi_stem_aware": False,
    "midi_detect_tempo": True,
    "universr_bandwidth": c.UNIVERSR_BANDWIDTHS[0],
    "universr_ode_method": "midpoint",
    "universr_ode_steps": 4,
    "universr_guidance": 1.5,
    "universr_seed": 0,
    "chosen_audio_tool": c.AUDIO_TOOL_OPTIONS[0],
    "choose_algorithm": c.MANUAL_ENSEMBLE_OPTIONS[0],
    "time_stretch_rate": 0.75,      # three quarters speed (UVR5 had 2.0). A saved value stays
    "pitch_rate": 2.0,
    "is_time_correction": True,
    # Rubber Band options. Each default adds nothing to the command line, so the
    # samples are unchanged: R2 (Faster), crispness 5, the level of the input kept (--ignore-clipping).
    # Change Pitch's Quality box is is_time_correction (Resample when off) plus pitch_quality.
    "time_stretch_quality": "Faster",
    "pitch_quality": "Faster",
    # the model Stem-aware separates with (the Time Stretch & Pitch page): Automatic is the best installed one
    "stem_aware_model": "Automatic",
    "pitch_formant": False,
    # AutoMashup's own engine and formants (the Time Stretch & Pitch page). Finer is the default
    # (the best sounding remix out of the box)
    "automashup_quality": "Finer",
    "automashup_formant": False,
    # the engine of Time Stretch, Change Pitch and AutoMashup (the Time Stretch & Pitch page):
    # Rubber Band is the default, Signalsmith is the second engine (uvr6.audio.signalsmith)
    "time_stretch_engine": "Rubber Band",
    "pitch_engine": "Rubber Band",
    "automashup_engine": "Rubber Band",
    # each tool's own Rubber Band tuning (RB_TOOL_OPTIONS above)
    **{rb_key(prefix, option): value for prefix, options in RB_TOOL_OPTIONS.items() for option, value in options.items()},
    "is_gpu_conversion": True,
    "is_primary_stem_only": False,
    "is_secondary_stem_only": False,
    "is_testing_audio": False,
    "is_auto_update_model_params": True,
    "is_add_model_name": False,
    "is_accept_any_input": False,
    "is_save_to_input_path": False,
    "is_task_complete": False,
    "is_normalization": False,
    "is_use_directml": False,
    "is_wav_ensemble": False,
    "is_create_model_folder": False,
    "mp3_bit_set": "320k",
    "flac_compression_level": 5,     # FLAC encoder effort 0 (fastest) to 8 (smallest files), lossless at every level
    "semitone_shift": "0",
    "save_format": c.WAV,
    "wav_type_set": "PCM_16",
    "device_set": c.DEFAULT,
    "user_code": "",
    "export_path": "",
    "last_export_path": "",
    "input_paths": [],
    # the Audio Tools' own input list: Separation and Ensemble keep input_paths
    "audio_tool_inputs": [],
    # Manual Ensemble's own files (the split by kind). AutoMashup's songs live
    # only in automashup_tracks, the single-file tools keep sharing audio_tool_inputs
    "manual_ensemble_inputs": [],
    "lastDir": None,
    "time_window": "3",
    "phase_low_cutoff": "500",
    "phase_high_cutoff": "5000",
    "phase_scale_factor": 0.8,       # UVR5's blend (0.1 of the reference's phase at the bottom, 0.9 at the top)
    "intro_analysis": c.DEFAULT,
    "db_analysis": "Medium",
    "fileOneEntry": "",
    "fileOneEntry_Full": "",
    "fileTwoEntry": "",
    "fileTwoEntry_Full": "",
    "DualBatch_inputPaths": [],
    "model_hash_table": {},
    "help_hints_var": True,
    "set_vocal_splitter": c.NO_MODEL,
    "is_set_vocal_splitter": False,
    "is_save_inst_set_vocal_splitter": False,
    "model_sample_mode": False,
    "model_sample_mode_duration": 30,
    "demudder_method": c.DEMUD_COMBINE_METHODS,
}

# The range of every number setting that has a control, the control's own minimum and maximum.
# A value outside it, from a settings file, a preset or a UVR5
# value, is brought to the nearest bound when it is loaded or applied, so the run uses the value
# the control shows. The controls must agree with this table. Settings stored as text ("Default", "Auto", the segment sizes) and the number
# settings without a control (crop_size, margin, margin_demucs, ensemble_fft_size,
# ensemble_hop_divisor, automashup_variation, ui_scale) are not here and are never clamped.
NUMBER_RANGES: dict[str, tuple[float, float]] = {
    "aggression_setting": (-100, 100),
    "window_size": (32, 8192),
    "post_process_threshold": (0.0, 0.99),
    "shifts": (0, 20),
    "overlap": (0.001, 0.999),
    "bigshifts_passes": (1, 20),
    "bigshifts_step": (0.05, 30.0),
    "time_stretch_rate": (0.05, 20.0),
    "pitch_rate": (-48.0, 48.0),
    **{rb_key(prefix, "crispness"): (0, 6) for prefix in RB_TOOL_OPTIONS},
    "flac_compression_level": (0, 8),
    "normalize_target_db": (-60.0, 0.0),
    "limiter_ceiling_db": (-20.0, 0.0),
    "model_sample_mode_duration": (1, 120),
    "align_max_offset": (0.1, 600.0),
    "align_local_range_ms": (1.0, 100.0),
    "align_block_ms": (20.0, 1000.0),
    "align_manual_gain_db": (-60.0, 60.0),
    "align_eq_segment_s": (2.0, 300.0),
    "align_min_confidence": (0.0, 100.0),
    "universr_ode_steps": (1, 64),
    "universr_guidance": (0.0, 10.0),
    "universr_seed": (0, 999999),
    "audiosr_steps": (1, 500),
    "audiosr_guidance": (0.0, 20.0),
    "audiosr_seed": (0, 999999),
    "matchering_tone_amount": (0, 100),
    "phase_scale_factor": (0.0, 3.0),
    **{f"{arch}_{stem}_secondary_model_scale": (0.0, 1.0)
       for arch in ("vr", "mdx", "demucs") for stem in ("voc_inst", "other", "bass", "drums")},
}


# The choices of every setting whose box offers a fixed list, as the box stores them (the English
# source values, never the translated text). A saved value that is none of them comes
# back as the same choice written another way (another case: "mp3" is "MP3") or, failing that, as
# the default. Left out on purpose: lists that depend on the machine or the install (GPU Device,
# the model pickers), and the two boxes that show another text than they store (Manual Ensemble's
# algorithm, stored in UVR5's names such as "Min Spec", and AutoMashup's Section Length, stored as
# "8" and shown as "8 bars"). The boxes must agree with this table.
CHOICES: dict[str, tuple[str, ...]] = {
    "save_format": ("WAV", "FLAC", "MP3"),
    "wav_type_set": ("PCM_U8", "PCM_16", "PCM_24", "PCM_32", "32-bit Float", "64-bit Float"),
    "mp3_bit_set": ("32k", "48k", "64k", "96k", "128k", "160k", "224k", "256k", "320k"),
    "normalize_mode": ("Linked", "Per Stem"),
    "performance_profile": ("Auto (Recommended)", "Conservative Memory", "Maximum Throughput", "Custom"),
    "gpu_safe_mode": ("Auto (Recommended)", "On", "Off"),
    "stop_icon": ("Circle", "Square"),
    "denoise_option": ("None", "Standard", "Denoise Model"),
    "demudder_method": ("Phase Rotate", "Phase Remix", "Combine Methods"),
    "deverb_vocal_opt": ("Main Vocals Only", "Lead Vocals Only", "Backing Vocals Only", "All Vocal Types"),
    "shift_averaging": ("Off", "Standard", "BigShifts"),
    "chosen_audio_tool": ("Manual Ensemble", "Time Stretch", "Change Pitch", "Align Inputs", "Key & Tempo Match", "AutoMashup",
                          "Matchering", "Apollo Restore", "Phase Swapper", "Separate Voices (MedleyVox)",
                          "Upscale Audio (UniverSR)", "Denoise Recording (Historical)", "Upscale Audio (AudioSR)", "Audio to MIDI"),
    "align_mode": ("Standard", "Precise", "Quick", "Legacy (UVR5)", "Custom"),
    "align_eq_match": ("Off", "Global", "Segmented"),
    "align_eq_fit": ("Best Matches", "Whole Track"),
    "align_global_method": ("Automatic", "Cross Correlation", "Phase Correlation", "Off"),
    "align_interpolation": ("Standard", "High", "Best"),
    "align_level": ("Automatic", "Adaptive", "Manual", "None"),
    "align_local_timing": ("Automatic", "Manual Range", "Off"),
    "align_polarity": ("Automatic", "Normal", "Inverted"),
    "db_analysis": ("None", "Low", "Medium", "High", "Very High"),
    "intro_analysis": ("Default", "1", "2", "3", "4", "Shifts: Low", "Shifts: Medium", "Shifts: High"),
    "phase_option": ("Automatic", "Positive Phase", "Negative Phase", "Native Phase"),
    "phase_shifts": ("None", "Shifts: Very Low", "Shifts: Low", "Shifts: Medium", "Shifts: High", "Shifts: Very High",
                     "Shifts: Maximum"),
    "time_window": ("None", "1", "2", "3", "4", "5", "6", "7", "Shifts: Low", "Shifts: Medium", "Shifts: High"),
    "keytempo_quality": ("Fine", "Standard"),
    "time_stretch_quality": ("Faster", "Finer", "Stem-aware"),
    "automashup_quality": ("Faster", "Finer", "Stem-aware"),
    "time_stretch_engine": ("Rubber Band", "Signalsmith"),
    "pitch_engine": ("Rubber Band", "Signalsmith"),
    "automashup_engine": ("Rubber Band", "Signalsmith"),
    "automashup_remix_drums": ("On", "Main drums", "Off"),
    # pitch_quality is not here: its box shows three choices over two keys (Resample is
    # is_time_correction off), and uvr6.tools.time_pitch.pitch_mode reads any other value as Faster
    **{rb_key(prefix, option): choices for prefix in RB_TOOL_OPTIONS
       for option, choices in (("window", ("Standard", "Long", "Short")), ("detector", ("Compound", "Percussive", "Soft")),
                               ("transients", ("On", "Off", "Band-limited")))},
    "medleyvox_mode": ("Whole file", "Chunked"),
    "audiosr_mode": ("Chunked", "Whole file"),
    "audiosr_channels": ("Each channel", "Mid and side"),
    "midi_instruments": ("All Instruments", "Piano", "Guitar", "Bass", "Drums", "Vocals"),
    "universr_bandwidth": ("Auto (file rate)", "8 kHz", "12 kHz", "16 kHz", "24 kHz"),
    "universr_ode_method": ("euler", "midpoint", "rk4"),
    "automashup_amount": ("Light", "Medium", "Full"),
    "automashup_chorus_layers": ("1", "2", "3"),
    "matchering_what": ("Loudness and Tone", "Loudness only", "Tone only"),
    "matchering_ceiling": ("Standard", "-0.1 dB", "-0.3 dB", "-0.5 dB", "-1.0 dB"),
    "matchering_tone_detail": ("Smooth", "Standard", "Detailed"),
    "matchering_release": ("Fast", "Standard", "Slow"),
}


# The spin boxes that store their value as text: (minimum, maximum, decimals, the
# special text the minimum stands for, or None). Read from the boxes. A value equal to the special
# text, in English or in the Spanish or French an older build may have saved, is stored as the
# English special. A number is brought into the range and written back as the box writes it
# ("256", "0.25", "-20"), and in a box whose minimum is the special, a number at or below the
# minimum is the special, never the number. Anything else becomes the default. compensate is an
# editable box that keeps its text and is not here.
TEXT_NUMBER_RANGES: dict[str, tuple[float, float, int, str | None]] = {
    "mdx_segment_size": (0, 1000000, 0, c.DEF_OPT),
    "segment": (0, 200, 0, c.DEF_OPT),
    "batch_size": (0, 64, 0, c.DEF_OPT),
    "mdx_batch_size": (0, 64, 0, c.DEF_OPT),
    "overlap_mdx": (0.0, 0.999, 3, c.DEF_OPT),
    "overlap_mdx23": (2, 100, 0, None),
    "apollo_chunk_size": (1, 120, 0, None),
    "apollo_overlap": (0, 50, 0, None),
    "phase_low_cutoff": (0, 24000, 0, None),
    "phase_high_cutoff": (0, 24000, 0, None),
    "semitone_shift": (-20.0, 20.0, 1, None),
    # AutoMashup's Fine Tuning: the box's minimum, one step under the lowest value the knob takes,
    # stands for Automatic (AUTOMASHUP_AUTOMATIC holds the real ranges)
    "automashup_max_stretch": (-1, 20, 0, "Automatic"),
    "automashup_max_shift": (-1, 6, 0, "Automatic"),
    "automashup_min_score": (-0.05, 1.0, 2, "Automatic"),
    "automashup_part_level": (-12.5, 6.0, 1, "Automatic"),
    "automashup_main_dip": (-12.5, 0.0, 1, "Automatic"),
    "automashup_low_cut": (30, 500, 0, "Automatic"),
    "automashup_fade_bars": (0.0, 4.0, 2, "Automatic"),
}
AUTOMATIC = "Automatic"
# AutoMashup's Fine Tuning numbers: (what Automatic starts from, the lowest and the highest value a
# user can set, the step of the box). uvr6.tools.automashup_tool.settings_of reads the run's values
# through this table, and the AutoMashup window builds its boxes from it.
AUTOMASHUP_AUTOMATIC: dict[str, tuple[float, float, float, float]] = {
    "automashup_max_stretch": (8.0, 0.0, 20.0, 1.0),
    "automashup_max_shift": (2.0, 0.0, 6.0, 1.0),
    "automashup_min_score": (0.5, 0.0, 1.0, 0.05),
    "automashup_part_level": (-2.0, -12.0, 6.0, 0.5),
    "automashup_main_dip": (-3.5, -12.0, 0.0, 0.5),
    "automashup_low_cut": (160.0, 40.0, 500.0, 10.0),
    "automashup_fade_bars": (1.0, 0.25, 4.0, 0.25),
}
# The cutoff boxes, which list frequencies and take a typed one: the word each stores for "no fixed
# frequency". The value is that word or a text such as "12.5 kHz" (uvr6.settings.frequency).
FREQUENCY_SETTINGS: dict[str, str] = {"audiosr_cutoff": c.AUDIOSR_CUTOFFS[0], "apollo_cutoff": c.APOLLO_CUTOFFS[0]}
# the special texts as the Spanish and French catalogs wrote "Default", folded
_SPECIAL_SPELLINGS = {c.DEF_OPT: {"default", "predeterminado", "par défaut", "par defaut"},
                      "Automatic": {"automatic", "auto", "automático", "automatico", "automatique"}}


def _box_text(number: float, decimals: int) -> str:
    """A number as ``Binder.bind_spin`` writes it for a box of ``decimals``: "256", "0.25", "-20"."""
    if decimals:
        text = f"{float(number):.{decimals}f}".rstrip("0").rstrip(".")
    else:
        text = str(int(round(number)))
    return text if text not in ("", "-0") else "0"


def clamp_frequency(key: str, value: Any) -> tuple[Any, bool]:
    """``value`` of a cutoff box (FREQUENCY_SETTINGS) as the box stores it, and whether it changed: the
    word, or the frequency brought into the range. What names neither becomes the default."""
    word = FREQUENCY_SETTINGS[key]
    if isinstance(value, str) and value.strip().casefold() == word.casefold():
        return word, value != word
    hz = parse_frequency(value)
    if hz is None:
        return DEFAULT_DATA[key], True
    text = frequency_text(held(hz)) if hz else word
    return text, value != text


def clamp_text_number(key: str, value: Any) -> tuple[Any, bool]:
    """``value`` of a spin box that stores text (TEXT_NUMBER_RANGES), as the box would hold it, and
    whether it changed. Other keys and values that are not text come back as they are."""
    import math

    if key in FREQUENCY_SETTINGS:
        return clamp_frequency(key, value)
    bounds = TEXT_NUMBER_RANGES.get(key)
    if bounds is None or not isinstance(value, str):
        return value, False
    low, high, decimals, special = bounds
    folded = value.strip().casefold()
    if special is not None and folded in _SPECIAL_SPELLINGS.get(special, {special.casefold()}):
        return (special, value != special)
    try:
        number = float(value.strip().replace(",", "."))
    except ValueError:
        return DEFAULT_DATA[key], True
    if math.isnan(number):
        return DEFAULT_DATA[key], True
    if special is not None and number <= low:
        return special, True
    if low <= number <= high:
        if "," in value:                      # a decimal comma: written back with the dot the box writes
            return _box_text(number, decimals), True
        return value, False
    return _box_text(low if number < low else high, decimals), True


def clamp_choice(key: str, value: Any) -> tuple[Any, bool]:
    """``value`` as one of ``key``'s CHOICES, and whether it changed: the same choice in another
    case becomes its stored spelling, anything else becomes the default. A key without a fixed
    list, or a value that is not text, comes back as it is (the kind check is the store's)."""
    choices = CHOICES.get(key)
    if choices is None or not isinstance(value, str) or value in choices:
        return value, False
    folded = value.strip().casefold()
    for choice in choices:
        if choice.casefold() == folded:
            return choice, True
    return DEFAULT_DATA[key], True


def clamp_number(key: str, value: Any) -> tuple[Any, bool]:
    """``value`` brought into the range of ``key``'s control, and whether it changed. Only numbers
    of the settings in NUMBER_RANGES move: a text, a switch or any other key comes back as it is.
    A value past a bound becomes that bound (what the control already shows), never the default,
    and a whole number setting stays a whole number. A NaN, which has no nearest bound, becomes
    the default."""
    import math

    bounds = NUMBER_RANGES.get(key)
    if bounds is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return value, False
    low, high = bounds
    if isinstance(value, float) and math.isnan(value):
        return DEFAULT_DATA[key], True
    if low <= value <= high:
        return value, False
    clamped = low if value < low else high
    if isinstance(DEFAULT_DATA.get(key), int) and not isinstance(DEFAULT_DATA.get(key), bool):
        clamped = int(clamped)
    return clamped, True

# Keys that belong to one architecture. Used by the "Load for ..." preset
# actions and Reset to Default (mirrors UVR5 load_saved_settings).
VR_KEYS = (
    "vr_model", "aggression_setting", "window_size", "mdx_segment_size", "batch_size", "crop_size",
    "is_tta", "is_output_image", "is_post_process", "is_high_end_process", "post_process_threshold",
    "vr_voc_inst_secondary_model", "vr_other_secondary_model", "vr_bass_secondary_model",
    "vr_drums_secondary_model", "vr_is_secondary_model_activate", "vr_voc_inst_secondary_model_scale",
    "vr_other_secondary_model_scale", "vr_bass_secondary_model_scale", "vr_drums_secondary_model_scale",
)
DEMUCS_KEYS = (
    "demucs_model", "segment", "overlap", "shifts", "chunks_demucs", "margin_demucs", "is_chunk_demucs",
    "is_chunk_mdxnet", "is_primary_stem_only_Demucs", "is_secondary_stem_only_Demucs", "is_split_mode",
    "is_demucs_combine_stems", "is_mdx23_combine_stems", "demucs_voc_inst_secondary_model",
    "demucs_other_secondary_model", "demucs_bass_secondary_model", "demucs_drums_secondary_model",
    "demucs_is_secondary_model_activate", "demucs_voc_inst_secondary_model_scale",
    "demucs_other_secondary_model_scale", "demucs_bass_secondary_model_scale",
    "demucs_drums_secondary_model_scale", "demucs_stems", "mdx_stems", "demucs_pre_proc_model",
    "is_demucs_pre_proc_model_activate", "is_demucs_pre_proc_model_inst_mix",
)
MDX_KEYS = (
    "mdx_net_model", "chunks", "margin", "compensate", "denoise_option", "is_match_frequency_pitch",
    "is_demud", "overlap_mdx", "overlap_mdx23", "is_mdx_c_seg_def", "is_use_torch_inference_mode",
    "is_use_onnx_runtime", "is_invert_spec", "is_mixer_mode", "mdx_batch_size", "mdx_voc_inst_secondary_model",
    "mdx_other_secondary_model", "mdx_bass_secondary_model", "mdx_drums_secondary_model",
    "mdx_is_secondary_model_activate", "mdx_voc_inst_secondary_model_scale",
    "mdx_other_secondary_model_scale", "mdx_bass_secondary_model_scale", "mdx_drums_secondary_model_scale",
)
GENERAL_KEYS = (
    "is_save_all_outputs_ensemble", "is_append_ensemble_name", "choose_algorithm", "time_stretch_rate",
    "pitch_rate", "is_time_correction", "is_primary_stem_only", "is_secondary_stem_only",
    "is_testing_audio", "is_auto_update_model_params", "is_add_model_name", "is_accept_any_input",
    "is_save_to_input_path", "last_export_path", "is_task_complete", "is_create_model_folder",
    "mp3_bit_set", "flac_compression_level", "semitone_shift", "save_format", "wav_type_set", "device_set", "user_code",
    "phase_option", "phase_shifts", "is_save_align", "time_window", "phase_low_cutoff",
    "phase_high_cutoff", "phase_scale_factor", "is_match_silence", "is_spec_match", "intro_analysis", "db_analysis",
    "fileOneEntry", "fileOneEntry_Full", "fileTwoEntry", "fileTwoEntry_Full",
    "align_mode", "align_save_difference", "align_global_method", "align_max_offset", "align_subsample",
    "align_drift", "align_local_timing", "align_local_range_ms", "align_block_ms", "align_interpolation",
    "align_polarity", "align_level", "align_manual_gain_db", "align_eq_match", "align_eq_segment_s", "align_eq_fit",
    "align_min_confidence", "align_strict",
    "ensemble_fft_size", "ensemble_hop_divisor", "ensemble_trim_shortest",
    "shift_averaging", "bigshifts_passes", "bigshifts_step", "is_split_channels",
    "keytempo_match_key", "keytempo_match_tempo", "keytempo_quality", "keytempo_formant",
    "time_stretch_quality", "pitch_quality", "pitch_formant", "stem_aware_model", "automashup_quality", "automashup_formant",
    "time_stretch_engine", "pitch_engine", "automashup_engine",
    *(key for prefix in RB_TOOL_OPTIONS for key in rb_tool_keys(prefix)),
    "automashup_amount", "automashup_verses", "automashup_section_bars", "automashup_chorus_layers",
    "automashup_match_key", "automashup_max_stretch", "automashup_max_shift", "automashup_min_score",
    "automashup_part_level", "automashup_main_dip", "automashup_low_cut", "automashup_fade_bars",
    "automashup_auto_fades", "automashup_keep_phrases", "automashup_remix_drums",
    "matchering_limiter", "matchering_normalize", "matchering_what", "matchering_tone_amount", "matchering_ceiling",
    "matchering_keep_width", "matchering_tone_detail", "matchering_release",
    "is_preserve_metadata", "performance_profile",
)
MATCHERING_KEYS = ("matchering_limiter", "matchering_normalize", "matchering_what", "matchering_tone_amount",
                   "matchering_ceiling", "matchering_keep_width", "matchering_tone_detail", "matchering_release")
KEYTEMPO_KEYS = ("keytempo_match_key", "keytempo_match_tempo", "keytempo_quality", "keytempo_formant")
# the Rubber Band keys of Time Stretch, Change Pitch and Key & Tempo Match (AutoMashup's start with
# automashup_ and are counted with its own)
RUBBERBAND_KEYS = ("time_stretch_quality", "pitch_quality", "pitch_formant",
                   *rb_tool_keys("time_stretch_"), *rb_tool_keys("pitch_"), *rb_tool_keys("keytempo_"))
AUTOMASHUP_KEYS = ("automashup_amount", "automashup_verses", "automashup_section_bars", "automashup_chorus_layers",
                   "automashup_match_key", "automashup_max_stretch", "automashup_max_shift", "automashup_min_score",
                   "automashup_part_level", "automashup_main_dip", "automashup_low_cut", "automashup_fade_bars",
                   "automashup_auto_fades", "automashup_keep_phrases", "automashup_remix_drums")
OUTPUT_KEYS = ("is_preserve_metadata", "performance_profile")
ENSEMBLE_SETTING_KEYS = ("ensemble_fft_size", "ensemble_hop_divisor", "ensemble_trim_shortest", "ensemble_model_weights")
AUGMENT_KEYS = ("shift_averaging", "bigshifts_passes", "bigshifts_step", "is_split_channels")
ALIGN_KEYS = (
    "align_mode", "align_save_difference", "align_global_method", "align_max_offset", "align_subsample",
    "align_drift", "align_local_timing", "align_local_range_ms", "align_block_ms", "align_interpolation",
    "align_polarity", "align_level", "align_manual_gain_db", "align_eq_match", "align_eq_segment_s", "align_eq_fit",
    "align_min_confidence", "align_strict",
)
# Always loaded from a preset, whatever architecture filter is active.
SHARED_KEYS = (
    "is_gpu_conversion", "is_normalization", "normalize_target_db", "normalize_mode", "is_limiter",
    "limiter_ceiling_db", "limiter_true_peak", "is_preserve_metadata", "performance_profile", "is_use_directml",
    "is_wav_ensemble", "help_hints_var",
    "set_vocal_splitter", "is_set_vocal_splitter", "is_save_inst_set_vocal_splitter", "deverb_vocal_opt",
    "voc_split_save_opt", "is_deverb_vocals", "demudder_method", "apollo_overlap", "apollo_chunk_size", "apollo_cutoff",
    "apollo_model", "model_sample_mode", "model_sample_mode_duration", "medleyvox_model", "medleyvox_mode",
    "universr_model", "universr_bandwidth", "universr_ode_method", "universr_ode_steps", "universr_guidance", "universr_seed",
    "historical_denoiser_model",
    "audiosr_model", "audiosr_steps", "audiosr_guidance", "audiosr_seed", "audiosr_cutoff", "audiosr_mode", "audiosr_channels",
    "midi_model", "midi_instruments", "midi_stem_aware", "midi_detect_tempo",
)
# Session state UVR5 kept in data.pkl but never wrote into a preset.
SESSION_ONLY_KEYS = (
    "chosen_process_method", "input_paths", "audio_tool_inputs", "manual_ensemble_inputs", "lastDir", "export_path", "DualBatch_inputPaths",
    "model_hash_table", "last_export_path", "time_window", "phase_low_cutoff", "phase_high_cutoff",
    "phase_scale_factor", "intro_analysis", "db_analysis", "fileOneEntry", "fileOneEntry_Full", "fileTwoEntry",
    "fileTwoEntry_Full",
    # UVR6 window preferences live with the user, not in a preset.
    "ui_scale", "ui_theme", "ui_font", "ui_language", "is_show_advanced_main", "is_open_results_player", "is_audible_scrub", "is_animate_banner",
    "default_export_path", "is_show_timings", "is_confirm_stop", "is_offer_crash_report", "is_auto_update_app", "is_reduce_motion", "input_ranges", "audio_tool_ranges", "is_keep_windows_centered",
    "dual_ranges", "is_benchmark_mode", "is_screen_reader_announcements", "is_high_contrast_outlines",
    "gpu_safe_mode", "is_auto_update_asked", "is_old_windows_told", "is_daily_count", "stop_icon", "is_splash_progress",
    # AutoMashup's songs and its variation belong to the session, not to a preset
    "automashup_tracks", "automashup_variation",
    # the weights go with the ticked models of an ensemble (a saved ensemble keeps them), not with a preset
    "ensemble_model_weights",
)
UI_KEYS = ("ui_scale", "ui_theme", "ui_font", "ui_language", "is_show_advanced_main", "is_open_results_player", "is_audible_scrub", "is_animate_banner",
           "default_export_path", "is_show_timings", "is_confirm_stop", "is_offer_crash_report", "is_auto_update_app", "is_reduce_motion", "input_ranges", "audio_tool_ranges", "is_keep_windows_centered",
           "dual_ranges", "is_benchmark_mode", "is_screen_reader_announcements", "is_high_contrast_outlines",
           "gpu_safe_mode", "is_auto_update_asked", "is_old_windows_told", "is_daily_count", "stop_icon", "is_splash_progress")


class Settings:
    """All UVR settings as attributes. Unknown keys are rejected on write
    and preserved (in ``extra``) on read, so a newer file is never trimmed
    by an older build."""

    KEYS = tuple(DEFAULT_DATA.keys())

    def __init__(self, data: dict[str, Any] | None = None):
        object.__setattr__(self, "_values", copy.deepcopy(DEFAULT_DATA))
        object.__setattr__(self, "extra", {})
        if data:
            self.update(data)

    # --- attribute access ---------------------------------------------------
    def __getattr__(self, key: str) -> Any:
        values = object.__getattribute__(self, "_values")
        try:
            return values[key]
        except KeyError:
            raise AttributeError(key) from None

    def __setattr__(self, key: str, value: Any) -> None:
        if key not in DEFAULT_DATA:
            raise AttributeError(f"Unknown setting: {key}")
        self._values[key] = value

    def __getitem__(self, key: str) -> Any:
        return self._values[key]

    def __setitem__(self, key: str, value: Any) -> None:
        setattr(self, key, value)

    def __contains__(self, key: str) -> bool:
        return key in self._values

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Settings) and self._values == other._values

    def __repr__(self) -> str:
        return f"Settings({self._values['chosen_process_method']!r}, ...)"

    def get(self, key: str, default: Any = None) -> Any:
        return self._values.get(key, default)

    # --- conversion -----------------------------------------------------------
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Settings":
        return cls(data)

    @classmethod
    def defaults(cls) -> "Settings":
        return cls()

    def update(self, data: dict[str, Any]) -> None:
        for key, value in data.items():
            if key == "settings_version":
                continue
            if key in DEFAULT_DATA:
                self._values[key] = copy.deepcopy(value)
            else:
                self.extra[key] = copy.deepcopy(value)

    def to_dict(self) -> dict[str, Any]:
        out = copy.deepcopy(self._values)
        out.update(copy.deepcopy(self.extra))
        return out

    def copy(self) -> "Settings":
        return Settings(self.to_dict())

    def preset_dict(self) -> dict[str, Any]:
        """What 'Save Current Settings' writes: everything except session state."""
        return {k: copy.deepcopy(v) for k, v in self._values.items() if k not in SESSION_ONLY_KEYS}

    # --- typed readers used by the inference layer (ModelData conversions) ----
    def as_int(self, key: str, default_token: str = c.DEF_OPT, default_value: int = 1) -> int:
        value = self._values[key]
        if value == default_token:
            return default_value
        return int(float(value))

    def as_float(self, key: str) -> float:
        return float(self._values[key])


__all__ = [
    "DEFAULT_DATA", "SETTINGS_VERSION", "Settings", "VR_KEYS", "MDX_KEYS", "DEMUCS_KEYS",
    "GENERAL_KEYS", "SHARED_KEYS", "SESSION_ONLY_KEYS", "UI_KEYS", "ALIGN_KEYS", "ENSEMBLE_SETTING_KEYS",
    "AUGMENT_KEYS", "KEYTEMPO_KEYS", "RUBBERBAND_KEYS", "RB_TOOL_OPTIONS", "RB_TUNING_DEFAULTS", "rb_key", "rb_tool_keys",
           "migrate_shared_rubberband", "AUTOMASHUP_KEYS", "OUTPUT_KEYS", "NUMBER_RANGES", "AUTOMATIC", "AUTOMASHUP_AUTOMATIC", "clamp_number", "CHOICES", "clamp_choice", "TEXT_NUMBER_RANGES", "clamp_text_number",
           "FREQUENCY_SETTINGS", "clamp_frequency",
]


# What a first-time user starts with where it differs from DEFAULT_DATA, applied once when the app
# starts with no settings file and by every reset. The text sizes stay UVR6's own.
# The Finished Results player opens by itself when a run ends:
# DEFAULT_DATA keeps it off so a window built from the bare defaults opens nothing by itself.
FIRST_RUN_VALUES: dict[str, Any] = {"is_open_results_player": True}


def user_default(key: str) -> Any:
    """The value a key starts at for a new user and goes back to on a reset."""
    if key in FIRST_RUN_VALUES:
        return copy.deepcopy(FIRST_RUN_VALUES[key])
    return copy.deepcopy(DEFAULT_DATA[key])
