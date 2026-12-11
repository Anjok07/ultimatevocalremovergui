"""Gray out the Rubber Band options that do nothing right now.

One helper for the Audio Tools drawers and the Settings Guide page, like ``profile_locks``: a control
whose option the installed Rubber Band lacks, that the Finer engine ignores, that Crispness already
sets, or that the resample path of Change Pitch never uses, is disabled with its label, and its Help
Hint carries the reason. ``uvr6.audio.pyrb.option_state`` decides, without Qt.
"""
from __future__ import annotations

from uvr6.audio import pyrb
from uvr6.ui.i18n import tr, tr_noop

RESAMPLE_TEXT = tr_noop("Resample doesn't use Rubber Band. Choose Faster or Finer in Quality to use this option.")
STEM_AWARE_TEXT = tr_noop("Stem-aware sets this for each stem itself. Choose Faster or Finer in Quality to use this option.")
SIGNALSMITH_TEXT = tr_noop("Signalsmith doesn't use this option. Choose Rubber Band in Engine to use it.")
# the field of RubberBandOptions a setting key sets: each tool's own keys end in the option's name
# ("time_stretch_crispness", "automashup_window"), its Preserve Formants in "_formant"
FIELD_ENDINGS = ("ignore_clipping", "centre_focus", "crispness", "window", "detector", "transients", "lamination",
                 "smoothing", "formant")


def field_of(key: str) -> str | None:
    for ending in FIELD_ENDINGS:
        if key.endswith("_" + ending):
            return ending
    return None


def reason_for(options: pyrb.RubberBandOptions, field: str, resample: bool = False, supported=None,
               stem_aware: bool = False) -> str:
    """The English reason the control of ``field`` is grayed out, or ""."""
    if resample:
        return RESAMPLE_TEXT
    if stem_aware:
        return STEM_AWARE_TEXT
    return pyrb.option_state(options, field, supported or pyrb.supports_option_cached)


def apply(ctx, controls: dict, options: pyrb.RubberBandOptions, resample: bool = False, supported=None,
          stem_aware: bool = False) -> dict:
    """``controls``: setting key -> (control, label or None). Returns key -> the English reason of
    each grayed control."""
    grayed: dict = {}
    from uvr6.audio import signalsmith

    for key, (control, label) in controls.items():
        field = field_of(key)
        if field is None:
            continue
        reason = reason_for(options, field, resample=resample, supported=supported, stem_aware=stem_aware)
        # the tool's Engine is Signalsmith: Rubber Band's own options do nothing then.
        # Preserve Formants is kept: Signalsmith has its own formant switch
        engine = next((name for prefix, name in signalsmith.ENGINE_KEYS.items() if key.startswith(prefix)), None)
        if engine and not resample and not stem_aware and field != "formant" and signalsmith.chosen(ctx.settings, engine):
            reason = SIGNALSMITH_TEXT
        live = not reason
        control.setEnabled(live)
        if label is not None:
            label.setEnabled(live)
        if reason:
            grayed[key] = reason
            ctx.hints.set_detail(control, lambda text=reason: tr(text))
        else:
            ctx.hints.set_detail(control, None)
    return grayed


def gray_finer(box, supported=None) -> bool:
    """Disable the Finer choice of a Quality box when the installed Rubber Band has no R3 engine (its
    hint says why), enable it otherwise. Returns whether Finer can be picked."""
    fine = (supported or pyrb.supports_option_cached)("--fine")
    index = box.findText(pyrb.ENGINE_FINER)
    model = box.model()
    item = model.item(index) if index >= 0 and hasattr(model, "item") else None
    if item is not None and item.isEnabled() != fine:
        item.setEnabled(fine)
        item.setToolTip("" if fine else tr(pyrb.MISSING_OPTION_TEXT))
    return fine


def gray_stem_aware(box, can: bool | None = None) -> bool:
    """Disable the Stem-aware choice of a Quality box while no installed model makes 4 or more stems
    (its tooltip says so), enable it otherwise. Returns whether it can be picked."""
    from uvr6.tools import stem_aware_tool

    can = stem_aware_tool.available() if can is None else bool(can)
    index = box.findText(stem_aware_tool.STEM_AWARE)
    model = box.model()
    item = model.item(index) if index >= 0 and hasattr(model, "item") else None
    if item is not None:
        if item.isEnabled() != can:
            item.setEnabled(can)
        item.setToolTip("" if can else tr(stem_aware_tool.NO_MODEL_HINT))
    return can


__all__ = ["apply", "reason_for", "gray_finer", "gray_stem_aware", "field_of", "RESAMPLE_TEXT", "STEM_AWARE_TEXT",
           "SIGNALSMITH_TEXT"]
