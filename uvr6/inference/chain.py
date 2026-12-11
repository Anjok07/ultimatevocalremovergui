"""Model chains: secondary models, Demucs pre process models, the vocal
splitter, and which stems the user asked to keep.

These correspond to methods of UVR5's MainWindow (process_determine_secondary_model,
process_determine_demucs_pre_proc_model, process_determine_vocal_split_model,
check_only_selection_stem, determine_voc_split, model_list), written as pure
functions of the settings and the job context.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from uvr6 import constants as c
from uvr6.inference.context import JobContext
from uvr6.settings import Settings
from uvr6.translate import tr, tr_noop

if TYPE_CHECKING:
    from uvr6.inference.model_data import ModelData


def _secondary_model_vars(settings: Settings, process_method: str) -> dict:
    prefix = {c.VR_ARCH_TYPE: "vr", c.MDX_ARCH_TYPE: "mdx", c.DEMUCS_ARCH_TYPE: "demucs"}[process_method]
    return {
        "voc_inst_secondary_model": settings[f"{prefix}_voc_inst_secondary_model"],
        "other_secondary_model": settings[f"{prefix}_other_secondary_model"],
        "bass_secondary_model": settings[f"{prefix}_bass_secondary_model"],
        "drums_secondary_model": settings[f"{prefix}_drums_secondary_model"],
        "is_secondary_model_activate": settings[f"{prefix}_is_secondary_model_activate"],
        "voc_inst_secondary_model_scale": settings[f"{prefix}_voc_inst_secondary_model_scale"],
        "other_secondary_model_scale": settings[f"{prefix}_other_secondary_model_scale"],
        "bass_secondary_model_scale": settings[f"{prefix}_bass_secondary_model_scale"],
        "drums_secondary_model_scale": settings[f"{prefix}_drums_secondary_model_scale"],
    }


def determine_secondary_model(settings: Settings, ctx: JobContext, process_method: str,
                              main_model_primary_stem: str | None, is_primary_stem_only: bool = False,
                              is_secondary_stem_only: bool = False):
    """The secondary model for a stem, as (ModelData or None, scale or None)."""
    from uvr6.inference.model_data import ModelData

    secondary_model_scale = None
    secondary_model_name = c.NO_MODEL
    if process_method not in (c.VR_ARCH_TYPE, c.MDX_ARCH_TYPE, c.DEMUCS_ARCH_TYPE):
        return None, None
    v = _secondary_model_vars(settings, process_method)

    if main_model_primary_stem in [c.VOCAL_STEM, c.INST_STEM]:
        secondary_model_name = v["voc_inst_secondary_model"]
        secondary_model_scale = v["voc_inst_secondary_model_scale"]
    if main_model_primary_stem in [c.OTHER_STEM, c.NO_OTHER_STEM]:
        secondary_model_name = v["other_secondary_model"]
        secondary_model_scale = v["other_secondary_model_scale"]
    if main_model_primary_stem in [c.DRUM_STEM, c.NO_DRUM_STEM]:
        secondary_model_name = v["drums_secondary_model"]
        secondary_model_scale = v["drums_secondary_model_scale"]
    if main_model_primary_stem in [c.BASS_STEM, c.NO_BASS_STEM]:
        secondary_model_name = v["bass_secondary_model"]
        secondary_model_scale = v["bass_secondary_model_scale"]

    if secondary_model_scale:
        secondary_model_scale = float(secondary_model_scale)

    if secondary_model_name != c.NO_MODEL:
        secondary_model = ModelData(secondary_model_name, settings, ctx,
                                    is_secondary_model=True,
                                    primary_model_primary_stem=main_model_primary_stem,
                                    is_primary_model_primary_stem_only=is_primary_stem_only,
                                    is_primary_model_secondary_stem_only=is_secondary_stem_only)
        if not secondary_model.model_status:
            ctx.note(_note(tr_noop("Secondary Model: {secondary_model_name} is selected but is not installed or has no settings. "
                                   "It is left out of this run, so nothing is blended with the primary model. "
                                   "Install it, or set the secondary model to No Model."),
                           secondary_model_name=secondary_model_name))
            secondary_model = None
    else:
        secondary_model = None

    return secondary_model, secondary_model_scale


def determine_demucs_pre_proc_model(settings: Settings, ctx: JobContext, primary_stem: str | None = None):
    from uvr6.inference.model_data import ModelData

    if settings.demucs_pre_proc_model != c.NO_MODEL and settings.is_demucs_pre_proc_model_activate:
        pre_proc_model = ModelData(settings.demucs_pre_proc_model, settings, ctx,
                                   primary_model_primary_stem=primary_stem, is_pre_proc_model=True)
        if pre_proc_model.model_status:
            return pre_proc_model
        ctx.note(_note(tr_noop("Pre-process Model: {demucs_pre_proc_model} is selected but is not installed or has no "
                               "settings. The model works on the whole song in this run. Install it, or turn the Pre-process Model off."),
                       demucs_pre_proc_model=settings.demucs_pre_proc_model))
    return None


def determine_vocal_split_model(settings: Settings, ctx: JobContext):
    from uvr6.inference.model_data import ModelData

    if settings.set_vocal_splitter != c.NO_MODEL and settings.is_set_vocal_splitter:
        vocal_splitter_model = ModelData(settings.set_vocal_splitter, settings, ctx, is_vocal_split_model=True)
        if vocal_splitter_model.model_status:
            return vocal_splitter_model
        ctx.note(_note(tr_noop("Vocal Splitter: {set_vocal_splitter} is selected but is not installed or has no settings. "
                               "No lead and backing vocal files are written in this run. Install it, or turn the Vocal Splitter off."),
                       set_vocal_splitter=settings.set_vocal_splitter))
    return None


def check_only_selection_stem(settings: Settings, ctx: JobContext, checktype: str) -> bool:
    """UVR5 check_only_selection_stem. The checkbox labels name the stems of
    the main model ("Vocals Only", "Instrumental Only")."""
    is_demucs = ctx.process_method == c.DEMUCS_ARCH_TYPE
    stem_primary_label = ctx.stem_labels.primary
    stem_secondary_label = ctx.stem_labels.secondary
    stem_primary_bool = settings.is_primary_stem_only_Demucs if is_demucs else settings.is_primary_stem_only
    stem_secondary_bool = settings.is_secondary_stem_only_Demucs if is_demucs else settings.is_secondary_stem_only
    has_splitter = settings.is_save_inst_set_vocal_splitter and settings.set_vocal_splitter != c.NO_MODEL

    if checktype == c.VOCAL_STEM_ONLY:
        return not (
            (c.VOCAL_STEM_ONLY != stem_primary_label and stem_primary_bool)
            or (c.VOCAL_STEM_ONLY not in stem_secondary_label and stem_secondary_bool)
        )
    if checktype == c.INST_STEM_ONLY:
        return (
            (c.INST_STEM_ONLY == stem_primary_label and stem_primary_bool and has_splitter)
            or (c.INST_STEM_ONLY == stem_secondary_label and stem_secondary_bool and has_splitter)
        )
    if checktype == c.IS_SAVE_VOC_ONLY:
        return (
            (c.VOCAL_STEM_ONLY == stem_primary_label and stem_primary_bool)
            or (c.VOCAL_STEM_ONLY == stem_secondary_label and stem_secondary_bool)
        )
    if checktype == c.IS_SAVE_INST_ONLY:
        return (
            (c.INST_STEM_ONLY == stem_primary_label and stem_primary_bool)
            or (c.INST_STEM_ONLY == stem_secondary_label and stem_secondary_bool)
        )
    return False


def determine_voc_split(settings: Settings, ctx: JobContext, models: list["ModelData"]) -> int:
    """1 when the vocal splitter will add an inference pass to this run."""
    is_vocal_active = check_only_selection_stem(settings, ctx, c.VOCAL_STEM_ONLY) or check_only_selection_stem(settings, ctx, c.INST_STEM_ONLY)
    if settings.set_vocal_splitter != c.NO_MODEL and settings.is_set_vocal_splitter and is_vocal_active:
        model_stems_list = model_list(settings, ctx, c.VOCAL_STEM, c.INST_STEM, is_dry_check=True, is_check_vocal_split=True)
        if any(model.model_basename in model_stems_list for model in models):
            return 1
    return 0


def all_model_data(settings: Settings, ctx: JobContext, is_dry_check: bool = True,
                   archs=(c.VR_ARCH_TYPE, c.MDX_ARCH_TYPE, c.DEMUCS_ARCH_TYPE)) -> list["ModelData"]:
    """A ModelData for every installed model (UVR5 assemble_model_data ENSEMBLE_STEM_CHECK)."""
    from uvr6.inference.model_data import ModelData

    return [ModelData(tag, settings, ctx, is_dry_check=is_dry_check) for tag in ctx.registry.ensemble_tags(archs)]


def model_list(settings: Settings, ctx: JobContext, primary_stem: str, secondary_stem: str,
               is_4_stem_check: bool = False, is_multi_stem: bool = False, is_dry_check: bool = True,
               is_no_demucs: bool = False, is_check_vocal_split: bool = False,
               stem_check: list["ModelData"] | None = None) -> list:
    """UVR5 model_list: the installed models that can produce a stem pair."""
    if stem_check is None:
        stem_check = all_model_data(settings, ctx, is_dry_check=is_dry_check)

    def matches_stem(model: "ModelData") -> bool:
        primary_match = model.primary_stem in {primary_stem, secondary_stem}
        mdx_stem_match = primary_stem in model.mdx_model_stems and model.mdx_stem_count <= 2
        return (primary_match or mdx_stem_match) if is_no_demucs else (primary_match or primary_stem in model.mdx_model_stems)

    result: list = []
    for model in stem_check:
        if is_multi_stem:
            result.append(model.model_and_process_tag)
        elif is_4_stem_check and (model.demucs_stem_count == 4 or model.mdx_stem_count == 4) and not model.is_custom_demucs:
            result.append(model.model_and_process_tag)
        elif matches_stem(model) or (not is_no_demucs and primary_stem.lower() in model.demucs_source_list):
            if is_check_vocal_split:
                model_name = None if model.is_karaoke or not model.vocal_split_model else model.model_basename
            else:
                model_name = model.model_and_process_tag
            result.append(model_name)
    return result


def karaoke_models(settings: Settings, ctx: JobContext) -> list[str]:
    """UVR5 assemble_model_data KARAOKEE_CHECK: tags of karaoke and BV models (vocal splitter candidates)."""
    out: list[str] = []
    for model in all_model_data(settings, ctx, archs=(c.VR_ARCH_TYPE, c.MDX_ARCH_TYPE)):
        if (model.model_status and model.is_karaoke) or model.is_bv_model:
            out.append(model.model_and_process_tag)
    return out


class Note(str):
    """A note in English (the Process Log, the job's result) that also carries the text the console
    shows (``shown``): the Process Log stays English, the console speaks the user's language."""

    shown: str


def _note(template: str, **values) -> Note:
    """The note ``template`` (a source string marked with ``tr_noop``) filled with ``values``."""
    note = Note(template.format(**values))
    note.shown = tr(template).format(**values)
    return note


def shown(text: str) -> str:
    """What the console shows for a note: its translation when it carries one."""
    return getattr(text, "shown", text)


def short_note(text: str) -> str:
    """The part of a note the console shows: up to and including the sentence that says what
    happens in this run. What to install or change is in the Process Log and the help."""
    parts = str(text).split(". ")
    return (". ".join(parts[:2]).rstrip(".") + ".") if len(parts) > 2 else str(text)


def missing_enhancement_notes(settings: Settings, ctx: JobContext, models: list) -> list:
    """One sentence for each enhancement the settings ask for that this job cannot give because
    its model is not installed. The run still goes ahead without the enhancement, and the user
    is told at its start, in the console and in the Process Log.

    The Denoise Model and the Deverb model are looked up here. The chain models (secondary,
    Pre-process, Vocal Splitter) are noted on the context when they are resolved."""
    notes = []
    uses_mdx = any(getattr(model, "process_method", None) == c.MDX_ARCH_TYPE for model in models)
    if uses_mdx and settings.denoise_option == c.DENOISE_M and not ctx.paths.denoiser_model_path.is_file():
        notes.append(_note(tr_noop("Denoise Model is selected, but {stem} is not installed. "
                                   "Using Standard denoise instead. The model is available in the Download Center "
                                   "under VR Architecture."), stem=ctx.paths.denoiser_model_path.stem))
    if (settings.is_deverb_vocals and ctx.process_method != c.ENSEMBLE_MODE
            and not ctx.paths.deverber_model_path.is_file()):
        notes.append(_note(tr_noop("De-reverb Vocals is on, but {stem} is not installed. "
                                   "No deverbed files will be saved. The model is available in the Download Center "
                                   "under VR Architecture."), stem=ctx.paths.deverber_model_path.stem))
    for text in ctx.notes:
        if text not in notes:
            notes.append(text)
    return notes
