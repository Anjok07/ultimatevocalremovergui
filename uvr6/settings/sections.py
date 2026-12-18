"""The parts of UVR that can be reset on their own, so a user can keep the settings of some parts of
the application and reset the others.

One table is the truth for every partial reset:

- ``SECTIONS``: a section id, its English label and the setting keys it holds. Every key of
  ``DEFAULT_DATA`` is in exactly one section, or in ``KEEP``.
- ``KEEP``: the keys no partial reset ever touches, with the reason. What the user chose to run
  (the workflow, the tool, the model, the stems), the input list, the output folder, the theme, the
  language, the text size and the accessibility switches. Reset All Settings to Default on the
  General page still puts every key back.
- ``PAGE_SECTIONS``: the sections Reset This Page resets on each Settings Guide page.
- ``DRAWER_SECTIONS``: the sections each Advanced Controls drawer's "Reset ... to Defaults" link
  resets, and the name the link carries.

The rule behind the table: what you chose to work on and with stays, how it is processed and
written goes back to its default. A key shown in several places (TTA, Shift Averaging, the MDX
Segment Size) is in one small shared section that every page and drawer showing it includes, and
the confirmation says it is shared.

A key must never be in no section or in two, and a page or a drawer must never show a control
whose key its sections do not hold. For a new option, add its key to a section here (or to
KEEP, with a reason).

No Qt here: the window asks ``reset_sections`` and refreshes its controls itself.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Iterable

from uvr6.settings.schema import DEFAULT_DATA, clamp_choice, clamp_number, clamp_text_number, rb_tool_keys
from uvr6.translate import tr, tr_noop


@dataclass(frozen=True)
class Section:
    label: str                  # English source, translated where shown
    keys: tuple[str, ...]
    shared: str = ""            # "shared": the keys serve several model types, the confirmation lists them apart


def _secondary_keys() -> tuple[str, ...]:
    out: list[str] = []
    for prefix in ("vr", "mdx", "demucs"):
        for stem in ("voc_inst", "other", "bass", "drums"):
            out.append(f"{prefix}_{stem}_secondary_model")
        for stem in ("voc_inst", "other", "bass", "drums"):
            out.append(f"{prefix}_{stem}_secondary_model_scale")
        out.append(f"{prefix}_is_secondary_model_activate")
    return tuple(out)


SECTIONS: dict[str, Section] = {
    "vr": Section(tr_noop("VR Architecture"), (
        "aggression_setting", "window_size", "batch_size", "crop_size", "is_output_image", "is_post_process",
        "is_high_end_process", "post_process_threshold")),
    "mdx": Section(tr_noop("MDX-Net"), (
        "compensate", "overlap_mdx", "denoise_option", "is_denoise", "is_match_frequency_pitch", "is_use_onnx_runtime",
        "chunks", "margin", "is_chunk_mdxnet", "is_mixer_mode")),
    "roformer": Section(tr_noop("Roformer & MDX23C"), (
        "mdx_batch_size", "overlap_mdx23", "is_mdx_c_seg_def", "is_mdx_c_seg_def_check", "is_use_torch_inference_mode",
        "is_mdx23_combine_stems")),
    "mdx_shared": Section(tr_noop("Segment Size and De-mudder"), ("mdx_segment_size", "is_demud", "demudder_method"), "shared"),
    "pitch_invert": Section(tr_noop("Shift Conversion Pitch and Spectral Inversion"), ("semitone_shift", "is_invert_spec"),
                            "shared"),
    "demucs": Section(tr_noop("Demucs"), (
        "segment", "overlap", "shifts", "chunks_demucs", "margin_demucs", "is_chunk_demucs", "is_split_mode",
        "is_demucs_combine_stems")),
    "tta": Section(tr_noop("TTA (Test Time Augmentation)"), ("is_tta",), "shared"),
    "shift_averaging": Section(tr_noop("Shift Averaging"), ("shift_averaging", "bigshifts_passes", "bigshifts_step"), "shared"),
    "split_channels": Section(tr_noop("Process Left and Right Separately"), ("is_split_channels",), "shared"),
    "secondary": Section(tr_noop("Secondary Models"), _secondary_keys()),
    "preproc": Section(tr_noop("Pre-process & Vocal Split"), (
        "demucs_pre_proc_model", "is_demucs_pre_proc_model_activate", "is_demucs_pre_proc_model_inst_mix",
        "set_vocal_splitter", "is_set_vocal_splitter", "is_save_inst_set_vocal_splitter", "is_deverb_vocals",
        "deverb_vocal_opt", "voc_split_save_opt")),
    "ensemble": Section(tr_noop("Ensemble"), (
        "is_save_all_outputs_ensemble", "is_append_ensemble_name", "is_wav_ensemble", "ensemble_fft_size",
        "ensemble_hop_divisor", "ensemble_trim_shortest", "ensemble_model_weights")),
    "align": Section(tr_noop("Align Inputs"), (
        "align_mode", "align_save_difference", "align_global_method", "align_max_offset", "align_subsample",
        "align_drift", "align_local_timing", "align_local_range_ms", "align_block_ms", "align_interpolation",
        "align_polarity", "align_level", "align_manual_gain_db", "align_eq_match", "align_eq_segment_s", "align_eq_fit",
        "align_min_confidence", "align_strict", "is_save_align",
        # the Legacy (UVR5) mode's own settings
        "phase_option", "phase_shifts", "time_window", "intro_analysis", "db_analysis", "is_match_silence",
        "is_spec_match")),
    # each tool's own Rubber Band options: a reset of one tool never touches another's
    "time_stretch": Section(tr_noop("Time Stretch"), ("time_stretch_engine", *rb_tool_keys("time_stretch_"))),
    "change_pitch": Section(tr_noop("Change Pitch"), ("pitch_engine", "pitch_formant", *rb_tool_keys("pitch_"))),
    "keytempo_rb": Section(tr_noop("Key & Tempo Match Rendering"), rb_tool_keys("keytempo_")),
    "automashup_render": Section(tr_noop("AutoMashup Rendering"),
                                 ("automashup_engine", "automashup_quality", "automashup_formant",
                                  *rb_tool_keys("automashup_"))),
    "keytempo": Section(tr_noop("Key & Tempo Match"), (
        "keytempo_match_key", "keytempo_match_tempo", "keytempo_quality", "keytempo_formant")),
    "matchering": Section(tr_noop("Matchering"), (
        "matchering_limiter", "matchering_normalize", "matchering_what", "matchering_tone_amount", "matchering_ceiling",
        "matchering_keep_width", "matchering_tone_detail", "matchering_release")),
    "automashup": Section(tr_noop("AutoMashup"), (
        "automashup_amount", "automashup_verses", "automashup_section_bars", "automashup_chorus_layers",
        "automashup_match_key", "automashup_max_stretch", "automashup_max_shift", "automashup_min_score",
        "automashup_part_level", "automashup_main_dip", "automashup_low_cut", "automashup_fade_bars",
        "automashup_auto_fades", "automashup_keep_phrases", "automashup_remix_drums")),
    "apollo": Section(tr_noop("Apollo Restore"), ("apollo_chunk_size", "apollo_overlap", "apollo_cutoff")),
    "phase_swapper": Section(tr_noop("Phase Swapper"), ("phase_scale_factor",)),
    "medleyvox": Section(tr_noop("MedleyVox"), ("medleyvox_mode",)),
    "universr": Section(tr_noop("UniverSR"), (
        "universr_bandwidth", "universr_ode_method", "universr_ode_steps", "universr_guidance", "universr_seed")),
    "audiosr": Section(tr_noop("AudioSR"), (
        "audiosr_mode", "audiosr_cutoff", "audiosr_channels", "audiosr_steps", "audiosr_guidance", "audiosr_seed")),
    "midi": Section(tr_noop("Audio to MIDI"), ("midi_instruments", "midi_stem_aware", "midi_detect_tempo")),
    # the General page, by its own group headings
    "output_format": Section(tr_noop("Output Format"), (
        "save_format", "wav_type_set", "mp3_bit_set", "flac_compression_level", "is_preserve_metadata")),
    "output_levels": Section(tr_noop("Output Levels"), (
        "is_normalization", "normalize_target_db", "normalize_mode", "is_limiter", "limiter_ceiling_db",
        "limiter_true_peak")),
    "general_process": Section(tr_noop("General Process Settings"), (
        "is_testing_audio", "is_add_model_name", "is_create_model_folder",
        "is_accept_any_input", "is_task_complete", "help_hints_var", "is_auto_update_model_params")),
    "device": Section(tr_noop("Device and Performance"), (
        "device_set", "is_gpu_conversion", "is_use_directml", "performance_profile", "gpu_safe_mode")),
    "interface": Section(tr_noop("Interface"), (
        "is_animate_banner", "is_keep_windows_centered", "is_open_results_player", "is_audible_scrub",
        "is_show_timings", "is_confirm_stop", "is_offer_crash_report", "is_auto_update_app",
        "is_auto_update_asked", "is_old_windows_told", "is_daily_count", "stop_icon", "is_splash_progress")),
    "sample_mode": Section(tr_noop("Sample Mode"), ("model_sample_mode", "model_sample_mode_duration")),
}

# Never reset by a partial reset (Reset All Settings to Default still resets them)
KEEP: dict[str, tuple[str, tuple[str, ...]]] = {
    "choice": ("What the user chose to run: a reset of the tuning never loses the model, the tool, the "
               "workflow or the stems (the stems also follow the chosen model).", (
        "chosen_process_method", "chosen_audio_tool", "vr_model", "mdx_net_model", "demucs_model", "apollo_model",
        "medleyvox_model", "universr_model", "historical_denoiser_model", "audiosr_model", "midi_model", "demucs_stems", "mdx_stems",
        "is_primary_stem_only", "is_secondary_stem_only", "is_primary_stem_only_Demucs",
        "is_secondary_stem_only_Demucs")),
    "tool_surface": ("The values on the decision row of Manual Ensemble, Time Stretch, Change Pitch and Phase "
                     "Swapper (the Rate, the Semitones and both Quality boxes among them): they sit on the "
                     "main window and one click changes them.", (
        "choose_algorithm", "time_stretch_rate", "pitch_rate", "is_time_correction", "phase_low_cutoff",
        "phase_high_cutoff", "time_stretch_quality", "pitch_quality", "stem_aware_model")),
    "output_folder": ("The output folder stays, and Use Input Folder, which decides where files are written.",
                      ("export_path", "default_export_path", "last_export_path", "is_save_to_input_path")),
    "inputs": ("The input list stays, with AutoMashup's songs and its version.", (
        "input_paths", "audio_tool_inputs", "manual_ensemble_inputs", "lastDir", "DualBatch_inputPaths", "input_ranges", "audio_tool_ranges", "dual_ranges", "fileOneEntry",
        "fileOneEntry_Full", "fileTwoEntry", "fileTwoEntry_Full", "automashup_tracks", "automashup_variation")),
    "appearance": ("The theme, the language and the text size stay, and the Advanced Controls stay open or "
                   "shut (a page reset never hides the drawer the user is working in).",
                   ("ui_theme", "ui_font", "ui_language", "ui_scale", "is_show_advanced_main")),
    "accessibility": ("Like the text size, a user who needs them never loses them to a page reset.", (
        "is_reduce_motion", "is_screen_reader_announcements", "is_high_contrast_outlines")),
    "data": ("Not settings a user tunes.", ("model_hash_table", "user_code", "is_benchmark_mode")),
}

# the Settings Guide page keys (uvr6.ui.pages, written out: this module never imports the window,
# so the two must be kept the same)
PAGE_SECTIONS: dict[str, tuple[str, ...]] = {
    "General": ("output_format", "output_levels", "general_process", "device", "interface", "sample_mode"),
    "VR Architecture": ("vr", "tta", "split_channels"),
    "MDX-Net": ("mdx", "mdx_shared", "pitch_invert", "tta", "shift_averaging", "split_channels"),
    "Roformer & MDX23C": ("roformer", "mdx_shared", "pitch_invert", "tta", "shift_averaging", "split_channels"),
    "Demucs": ("demucs", "pitch_invert", "tta", "shift_averaging", "split_channels"),
    "Ensemble": ("ensemble",),
    "Secondary Models": ("secondary",),
    "Pre-process & Vocal Split": ("preproc",),
    "Align Inputs": ("align", "keytempo", "matchering"),
    "Time Stretch & Pitch": ("time_stretch", "change_pitch", "keytempo", "keytempo_rb", "automashup_render"),
}

# drawer id -> (the name in "Reset {name} to Defaults", the sections it resets). A family drawer
# resets what its page resets, so one sentence explains both.
DRAWER_SECTIONS: dict[str, tuple[str, tuple[str, ...]]] = {
    "vr": (tr_noop("VR Architecture"), PAGE_SECTIONS["VR Architecture"]),
    "mdx": (tr_noop("MDX-Net"), PAGE_SECTIONS["MDX-Net"]),
    "roformer": (tr_noop("Roformer & MDX23C"), PAGE_SECTIONS["Roformer & MDX23C"]),
    "demucs": (tr_noop("Demucs"), PAGE_SECTIONS["Demucs"]),
    "ensemble": (tr_noop("Ensemble"), ("ensemble",)),
    "align": (tr_noop("Align Inputs"), ("align",)),
    "matchering": (tr_noop("Matchering"), ("matchering",)),
    "keytempo": (tr_noop("Key & Tempo Match"), ("keytempo", "keytempo_rb")),
    "automashup": (tr_noop("AutoMashup"), ("automashup", "automashup_render")),
    "time_stretch": (tr_noop("Time Stretch"), ("time_stretch",)),
    "change_pitch": (tr_noop("Change Pitch"), ("change_pitch",)),
    "apollo": (tr_noop("Apollo Restore"), ("apollo", "tta")),
    "phase_swapper": (tr_noop("Phase Swapper"), ("phase_swapper",)),
    "medleyvox": (tr_noop("MedleyVox"), ("medleyvox",)),
    "audiosr": (tr_noop("AudioSR"), ("audiosr",)),
    "universr": (tr_noop("UniverSR"), ("universr",)),
    "midi": (tr_noop("Audio to MIDI"), ("midi",)),
}

RESET_LINK_TEXT = tr_noop("Reset {0} to Defaults")
RESET_PAGE_TEXT = tr_noop("Reset This Page")
# the drawer's link when its full name does not fit (never "Reset to Default", Saved Settings' own
# command, which also resets the model)
RESET_SHORT_TEXT = tr_noop("Reset These Settings")
SHARED_TEXT = tr_noop("These settings are shared with other model types. They will go back to their defaults "
                      "everywhere they are used:")


def keep_keys() -> set[str]:
    return {key for _reason, keys in KEEP.values() for key in keys}


def section_keys(section_ids: Iterable[str]) -> tuple[str, ...]:
    """The keys of the sections, in table order, each once. An unknown id raises KeyError."""
    out: list[str] = []
    for sid in section_ids:
        for key in SECTIONS[sid].keys:
            if key not in out:
                out.append(key)
    return tuple(out)


def default_value(key: str) -> Any:
    """The default of a key as a control shows it (the clamps leave every
    default unchanged, and it is passed through them anyway)."""
    from uvr6.settings.schema import user_default

    value = user_default(key)
    for clamp in (clamp_number, clamp_choice, clamp_text_number):
        value, _changed = clamp(key, value)
    return value


def would_change(settings, section_ids: Iterable[str]) -> list[str]:
    """The keys of the sections that are not at their default now."""
    return [key for key in section_keys(section_ids) if settings.get(key) != default_value(key)]


def reset_sections(settings, section_ids: Iterable[str]) -> list[str]:
    """Write the default of every key of the sections and return the keys whose value changed.
    Never touches a key outside them."""
    changed: list[str] = []
    for key in section_keys(section_ids):
        value = default_value(key)
        if settings.get(key) != value:
            settings[key] = value
            changed.append(key)
    return changed


def drawer_sections(drawer_id: str) -> tuple[str, ...]:
    return DRAWER_SECTIONS[drawer_id][1]


def page_sections(page: str) -> tuple[str, ...]:
    return PAGE_SECTIONS.get(page, ())


def reset_link_text(drawer_id: str) -> str:
    """The drawer's link in the window's language: "Reset Matchering to Defaults"."""
    return tr(RESET_LINK_TEXT).format(tr(DRAWER_SECTIONS[drawer_id][0]))


def section_lines(section_ids: Iterable[str]) -> str:
    """The list in a confirmation: the part's own settings, then, in a block of their own, the ones
    shared with other model types (one sentence for them, not one each)."""
    ids = list(section_ids)
    own = [SECTIONS[sid] for sid in ids if not SECTIONS[sid].shared]
    shared = [SECTIONS[sid] for sid in ids if SECTIONS[sid].shared]
    blocks: list[str] = []
    if own:
        blocks.append("\n".join("- " + tr(section.label) for section in own))
    if shared:
        blocks.append(tr(SHARED_TEXT) + "\n" + "\n".join("- " + tr(section.label) for section in shared))
    return "\n\n".join(blocks)


__all__ = ["Section", "SECTIONS", "KEEP", "PAGE_SECTIONS", "DRAWER_SECTIONS", "RESET_LINK_TEXT", "RESET_PAGE_TEXT", "RESET_SHORT_TEXT",
           "keep_keys", "section_keys", "default_value", "would_change", "reset_sections", "drawer_sections",
           "page_sections", "reset_link_text", "section_lines"]
