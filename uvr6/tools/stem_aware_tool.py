"""Stem-aware as a Quality choice of Time Stretch and Change Pitch.

The song is separated into stems with an installed model that makes 4 or more, each stem goes through
Rubber Band with the settings that suit it, and the results are summed with whatever the stems left
over (``uvr6.audio.stem_aware``). The stems are only used here: none is saved, and the shared stem
cache (``uvr6.audio.stem_cache``) keeps them for the session, so a song is separated once.

The model is chosen on the Time Stretch & Pitch page of the Settings Guide, the way the Pre-process
Model is chosen on its page, never on the main window. Automatic takes the best installed one.
"""
from __future__ import annotations

import numpy as np

from uvr6 import constants as c
from uvr6.audio import stem_aware, stem_cache
from uvr6.translate import tr, tr_noop

STEM_AWARE = tr_noop("Stem-aware")
MODEL_AUTOMATIC = "Automatic"
MODEL_KEY = "stem_aware_model"
NO_MODEL_TEXT = tr_noop("Stem-aware needs a model that makes 4 or more stems, and none is installed. Download one in the "
                        "Download Center, or choose Faster or Finer in Quality.")
NO_MODEL_HINT = tr_noop("Stem-aware needs a model that makes 4 or more stems. Download one in the Download Center.")


def candidates(registry=None) -> list:
    """The installed models Stem-aware can separate with (``stem_cache.StemModel``), the best first.

    The same rule as the cache's own default (``stem_cache.find_model``): the Demucs v4 families and
    the 4 stem MDX models by name, never a drum splitter."""
    registry = registry if registry is not None else stem_cache._ENV.get("registry")
    if registry is None:
        return []
    found: list = []
    for arch in (c.DEMUCS_ARCH_TYPE, c.MDX_ARCH_TYPE):
        try:
            models = registry.models(arch)
        except Exception:  # noqa: BLE001 (a registry that cannot list counts as no model)
            continue
        for model in models:
            text = f"{getattr(model, 'model_name', '')} {getattr(model, 'basename', '')} {getattr(model, 'display_name', '')}".lower()
            if "drumsep" in text or not getattr(model, "exists", True):
                continue
            # the longest name that fits decides: "htdemucs_ft" is its own entry, not a plain "htdemucs"
            fits = [i for i, part in enumerate(stem_cache.PREFERRED) if part in text]
            rank = max(fits, key=lambda i: len(stem_cache.PREFERRED[i])) if fits else None
            if rank is None or (arch == c.MDX_ARCH_TYPE and "4stem" not in text and "4_stem" not in text):
                continue
            found.append((rank, stem_cache.model_of(arch, model)))
    found.sort(key=lambda item: item[0])
    return [model for _rank, model in found]


def available(registry=None) -> bool:
    return bool(candidates(registry))


def chosen(settings, registry=None):
    """The model of the Settings Guide's choice, or the best installed one for Automatic and for a
    chosen model that is no longer installed. None when no model makes 4 stems."""
    found = candidates(registry)
    name = str(settings.get(MODEL_KEY) or MODEL_AUTOMATIC)
    for model in found:
        if model.name == name:
            return model
    return found[0] if found else None


def plain_stems(stems: dict) -> dict:
    """The stems that add up to the song: a combined one ("instrumental", "no vocals") would count the
    others twice (the same rule as ``stem_cache.without``)."""
    return {name: stem for name, stem in stems.items() if name != "instrumental" and not str(name).startswith("no ")}


def render_file(settings, audio_file: str, *, time_ratio: float = 1.0, semitones: float = 0.0, cancel=None, progress=None,
                registry=None, signalsmith_on: bool = False) -> tuple[np.ndarray, int]:
    """``audio_file`` stretched and shifted stem by stem: (channels, frames) float32 and its rate.

    ``progress(0 to 1)`` covers both halves, the separation then the stretch, and ``cancel()`` raises
    to stop in either."""
    from uvr6.audio import spec_utils

    model = chosen(settings, registry)
    if model is None:
        # said in UVR's words on the error dialog, not as an unexpected error
        from uvr6.inference.recovery import plain_error

        raise plain_error(RuntimeError, NO_MODEL_TEXT)

    def half(start: float):
        return (lambda fraction: progress(start + 0.5 * min(max(float(fraction), 0.0), 1.0))) if progress is not None else None

    stems, rate = stem_cache.separate(audio_file, model, check=cancel, progress=half(0.0), gpu=bool(settings.get("is_gpu_conversion")))
    stems = plain_stems(stems)
    if cancel is not None:
        cancel()
    mix, sr = spec_utils._load_audio(audio_file, sr=44100, mono=False)
    if mix.ndim == 1:
        mix = np.asfortranarray([mix, mix])
    mix = np.ascontiguousarray(mix.T, dtype=np.float32)            # (frames, channels)
    if int(rate) != int(sr):
        import librosa

        stems = {name: librosa.resample(np.asarray(stem, dtype=np.float32).T, orig_sr=int(rate), target_sr=int(sr)).T
                 for name, stem in stems.items()}
    out = stem_aware.render(mix, stems, int(sr), time_ratio=time_ratio, semitones=semitones, progress=half(0.5), cancel=cancel,
                            signalsmith_on=signalsmith_on)
    return np.asfortranarray(out.T), int(sr)
