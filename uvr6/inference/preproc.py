"""Which models the Pre-process Model serves, and how.

The Pre-process Model (UVR5's Demucs Pre-process Model, settings ``demucs_pre_proc_model``,
``is_demucs_pre_proc_model_activate`` and ``is_demucs_pre_proc_model_inst_mix``) is a vocal model
that separates the song first. The model the user chose then works on that instrumental. UVR5 did
this for Demucs only. UVR6 does it for every model that has a vocal stem beside other instruments, and
for every model whose star is an instrument (guitar models and models that specifically work on
an instrumental).

The rule lives in ``pre_proc_kind``. It answers one of these kinds, or None:

``DEMUCS``           a Demucs model with three stems or more (UVR5's rule, unchanged). The Vocals
                     stem comes from the run on the song, every other stem from the instrumental.
``MULTI_VOCALS``     a yaml model (MDX23C family backend) with three stems or more, one of them
                     Vocals. The same split as Demucs.
``MULTI_NO_VOCALS``  a yaml model with three stems or more and no Vocals or Instrumental stem (a
                     drum splitter). Every stem comes from the run on the instrumental.
``INSTRUMENT``       a model whose primary or target stem is an instrument (``INSTRUMENT_STEMS``),
                     in the MDX23C family, MDX-Net (ONNX or ckpt) or VR backend. The instrument
                     comes from the run on the instrumental. Its complement ("No Guitar") is the
                     original song minus that instrument, so it still holds the vocals.

Never: a vocal model (a Vocals or Instrumental stem as the primary), a karaoke, lead or backing
vocal model, a de-reverb, de-echo, de-noise or crowd model, an upmixer, a Demucs model with two
stems, and a stem name this list does not know.
"""
from __future__ import annotations

from uvr6 import constants as c
from uvr6.translate import tr, tr_noop

DEMUCS = "demucs"
MULTI_VOCALS = "multi_vocals"
MULTI_NO_VOCALS = "multi_no_vocals"
INSTRUMENT = "instrument"

# the stems the Pre-process Model accepts as an instrument, compared case insensitively with
# spaces, hyphens and underscores ignored ("Hi-Hat", "hi_hat" and "HiHat" are one name)
INSTRUMENT_STEMS = (
    # UVR's own names
    c.DRUM_STEM, c.BASS_STEM, c.OTHER_STEM, c.GUITAR_STEM, c.PIANO_STEM, c.SYNTH_STEM, c.STRINGS_STEM,
    c.WOODWINDS_STEM, c.BRASS_STEM, c.WIND_INST_STEM,
    # what the community models name
    "Drum", "Synth", "Keys", "Keyboard", "Keyboards", "Organ", "Percussion", "Orchestra", "Winds",
    "Acoustic Guitar", "Electric Guitar", "Lead Guitar", "Rhythm Guitar", "Bass Guitar",
    "Kick", "Snare", "Toms", "Tom", "Hi-Hat", "Hihat", "HH", "Cymbals", "Ride", "Crash", "Overheads",
    "Mallets", "Harp", "Violin", "Viola", "Cello", "Double Bass", "Flute", "Clarinet", "Saxophone", "Sax",
    "Trumpet", "Trombone", "Horn", "Horns", "Accordion", "Harmonica", "Banjo", "Mandolin", "Ukulele",
    "Sitar", "Marimba", "Xylophone", "Vibraphone", "Glockenspiel", "Bells",
)


def _key(name) -> str:
    return "".join(ch for ch in str(name or "").lower() if ch.isalnum())


_INSTRUMENT_KEYS = frozenset(_key(s) for s in INSTRUMENT_STEMS)


def is_instrument_stem(name) -> bool:
    """Whether ``name`` is an instrument the Pre-process Model may serve (``INSTRUMENT_STEMS``)."""
    return _key(name) in _INSTRUMENT_KEYS


def is_vocal_model(model_data) -> bool:
    """A vocal model in the widest sense: a karaoke or backing vocal model, a model whose primary or
    target stem is Vocals, Instrumental or a lead or backing vocal, or an upmixer. The Pre-process
    Model never serves one, whatever the user chose (it would hand the model a song without vocals)."""
    if getattr(model_data, "is_karaoke", False) or getattr(model_data, "is_bv_model", False):
        return True
    spec = getattr(model_data, "stem_spec", None)
    if spec is not None and getattr(spec, "upmix", False):
        return True
    vocal = {c.VOCAL_STEM, c.INST_STEM, c.LEAD_VOCAL_STEM, c.BV_VOCAL_STEM, c.LEAD_VOCAL_STEM_LABEL,
             c.BV_VOCAL_STEM_LABEL}
    method = getattr(model_data, "process_method", None)
    if method == c.MDX_ARCH_TYPE and getattr(model_data, "is_mdx_c", False):
        stems = [str(s) for s in (getattr(model_data, "mdx_model_stems", None) or [])]
        if getattr(model_data, "is_target_instrument", False):
            return bool(stems) and stems[0] in vocal
        return c.INST_STEM in stems or (len(stems) <= 2 and c.VOCAL_STEM in stems)
    primary = getattr(model_data, "primary_stem_native", None) or getattr(model_data, "primary_stem", None)
    return str(primary) in vocal


# why the Pre-process Model does not serve a model (for the Process Log)
SKIP_NEVER = "never"
SKIP_VOCAL = "vocal"
SKIP_NOT_INSTRUMENT = "not_instrument"
SKIP_STEM = "stem"

USED_TEXT = tr_noop("Pre-process Model: {pre_proc} runs first, and {model} works on its instrumental.")
SKIP_TEXTS = {
    SKIP_NEVER: tr_noop("Pre-process Model: not used for {model}, because its Pre-process Model choice is Never."),
    SKIP_VOCAL: tr_noop("Pre-process Model: not used for {model}, because it is a vocal model."),
    SKIP_NOT_INSTRUMENT: tr_noop("Pre-process Model: not used for {model}, because it is not an instrument model or a "
                                 "multi-stem model. To use it anyway, set the model's Pre-process Model choice to Always "
                                 "on the Installed Models page."),
    SKIP_STEM: tr_noop("Pre-process Model: not used for {model}, because the chosen stem is Vocals or Instrumental."),
}


def run_note(model_data) -> str | None:
    """The line the Process Log gets for a main model while Activate Pre-process Model is on: used,
    or skipped and why. None when there is nothing to say (no Pre-process Model chosen, which the
    chain already reports)."""
    model = getattr(model_data, "model_basename", "") or ""
    pre_proc = getattr(model_data, "pre_proc_model", None)
    if pre_proc is not None:
        return tr(USED_TEXT).format(pre_proc=getattr(pre_proc, "model_basename", ""), model=model)
    reason = getattr(model_data, "pre_proc_skip", None)
    if reason is None and getattr(model_data, "pre_proc_kind", None) is not None:
        stems = (c.VOCAL_STEM, c.INST_STEM)
        if getattr(model_data, "mdxnet_stem_select", None) in stems and getattr(model_data, "pre_proc_kind", None) != INSTRUMENT:
            reason = SKIP_STEM
    return tr(SKIP_TEXTS[reason]).format(model=model) if reason in SKIP_TEXTS else None


def resolve_kind(model_data, choice: str) -> tuple[str | None, str | None]:
    """The kind with the user's per model choice (``uvr6.models.preproc_choice``) applied:
    ``(kind, None)`` when the Pre-process Model serves the model, ``(None, reason)`` when not.

    Automatic is ``pre_proc_kind``. Never is never. Always serves a model the rule does not know
    (an instrument with an unknown name, a utility model the user wants it for), but never a vocal
    model (``is_vocal_model``): a multi-stem model without Vocals then takes every stem from the
    instrumental, any other model is an instrument model."""
    from uvr6.models import preproc_choice

    if choice == preproc_choice.NEVER:
        return None, SKIP_NEVER
    kind = pre_proc_kind(model_data)
    if kind is not None:
        return kind, None
    if choice == preproc_choice.ALWAYS and getattr(model_data, "process_method", None) in (c.MDX_ARCH_TYPE, c.VR_ARCH_TYPE):
        if is_vocal_model(model_data):
            return None, SKIP_VOCAL
        stems = [str(s) for s in (getattr(model_data, "mdx_model_stems", None) or [])]
        if getattr(model_data, "is_mdx_c", False) and not getattr(model_data, "is_target_instrument", False) and len(stems) >= 3:
            return (MULTI_VOCALS if c.VOCAL_STEM in stems else MULTI_NO_VOCALS), None
        return INSTRUMENT, None
    return None, (SKIP_VOCAL if is_vocal_model(model_data) else SKIP_NOT_INSTRUMENT)


def pre_proc_kind(model_data) -> str | None:
    """How the Pre-process Model serves this model (see the module text), or None when it does not.

    ``model_data`` is a ``ModelData`` whose architecture fields are already filled in. Only the
    shape of the model is judged here, never the settings."""
    method = getattr(model_data, "process_method", None)
    if getattr(model_data, "is_karaoke", False) or getattr(model_data, "is_bv_model", False):
        return None

    if method == c.DEMUCS_ARCH_TYPE:
        return DEMUCS if getattr(model_data, "demucs_stem_count", 0) >= 3 else None

    if method == c.MDX_ARCH_TYPE and getattr(model_data, "is_mdx_c", False):
        spec = getattr(model_data, "stem_spec", None)
        if spec is not None and getattr(spec, "upmix", False):
            return None
        stems = [str(s) for s in (getattr(model_data, "mdx_model_stems", None) or [])]
        if getattr(model_data, "is_target_instrument", False):
            return INSTRUMENT if stems and is_instrument_stem(stems[0]) else None
        if c.INST_STEM in stems:
            return None
        if len(stems) >= 3:
            if c.VOCAL_STEM in stems:
                return MULTI_VOCALS
            return MULTI_NO_VOCALS if any(is_instrument_stem(s) for s in stems) else None
        if len(stems) == 2 and c.VOCAL_STEM not in stems and is_instrument_stem(stems[0]):
            return INSTRUMENT
        return None

    if method in (c.MDX_ARCH_TYPE, c.VR_ARCH_TYPE):
        primary = getattr(model_data, "primary_stem_native", None) or getattr(model_data, "primary_stem", None)
        return INSTRUMENT if is_instrument_stem(primary) else None

    return None
