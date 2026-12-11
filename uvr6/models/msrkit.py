"""MSRKit configs (the xlance MSR models) read as MSST configs.

MSRKit (yongyizang/MSRKit, the base of XLANCE Lab's Music Source Restoration system) writes its
yaml as ``model: {name, params}`` with the network's arguments under ``params``, the sample rate
under ``data.sample_rate`` and the target stem under ``data.*_dataset.target_stem`` (RawStems
names such as ``Voc`` or ``Rhy_DK``). Its checkpoints are plain state dicts saved as ``.pth``.
UVR's yaml backend reads MSST's schema (``audio``, ``model``, ``training``, ``inference``), so an
MSRKit config is translated when it is read: the network arguments become ``model``, the sample
rate ``audio.sample_rate`` (with ``inference.resample: true`` when it is not 44.1 kHz, so the
model listens at its own rate), the target stem UVR's stem name, and the chunk the ten seconds
the Space's own runner uses. Nothing here looks at a file name: the schema is told from the keys.
"""
from __future__ import annotations

from uvr6 import constants as c

# RawStems / MSRBench stem codes (the Space's RAWSTEMS_TO_MSRBENCH table) in UVR's words
RAWSTEMS = {
    "voc": c.VOCAL_STEM, "vox": c.VOCAL_STEM,
    "gtr": c.GUITAR_STEM,
    "kbs": "Keys", "key": "Keys",
    "synth": c.SYNTH_STEM, "syn": c.SYNTH_STEM,
    "bass": c.BASS_STEM,
    "rhy_dk": c.DRUM_STEM, "drums": c.DRUM_STEM,
    "rhy_perc": "Percussion", "perc": "Percussion",
    "orch": "Orchestra",
}
# a restoration model's stems: MSRKit trains them on the vocals stem, but their output is the
# cleaned signal. The project name is config content (not a file name), MSRKit's own label.
PROCESSORS = {
    "denoise": ("No Noise", c.NOISE_STEM),
    "dereverb": ("No Reverb", c.REVERB_STEM),
}
CHUNK_SECONDS = 10.0        # the Space's inference_full.py: ten second chunks
MODEL_CLASSES = {"BSRoFormer": "BS-Roformer", "MelBandRoformer": "Mel-Band Roformer"}


def is_msrkit(data) -> bool:
    """A yaml with ``model.name`` and ``model.params`` and no MSST ``training`` section."""
    if not hasattr(data, "get"):
        return False
    model = data.get("model")
    return (hasattr(model, "get") and "params" in model and "name" in model and hasattr(model.get("params"), "get")
            and "training" not in data)


def stems_of(data) -> tuple:
    """(primary stem, secondary stem) of an MSRKit config."""
    project = str(data.get("project_name") or "").strip().lower()
    if project in PROCESSORS:
        return PROCESSORS[project]
    target = None
    for section in ("val_dataset", "train_dataset"):
        ds = (data.get("data") or {}).get(section) if hasattr(data.get("data"), "get") else None
        if hasattr(ds, "get") and ds.get("target_stem"):
            target = str(ds["target_stem"])
            break
    stem = RAWSTEMS.get((target or "").strip().lower(), (target or "").strip() or c.VOCAL_STEM)
    if stem == c.VOCAL_STEM:
        return c.VOCAL_STEM, c.INST_STEM
    return stem, c.secondary_stem(stem) if stem in c.STEM_PAIR_MAPPER else f"{c.NO_STEM}{stem}"


def translate(data) -> dict:
    """An MSRKit config as the MSST schema UVR reads. Pure: ``data`` is not changed."""
    model = dict(data["model"])
    params = dict(model["params"])
    name = str(model.get("name") or "")
    sample_rate = int(((data.get("data") or {}).get("sample_rate") if hasattr(data.get("data"), "get") else None) or 44100)
    primary, secondary = stems_of(data)
    chunk = int(CHUNK_SECONDS * sample_rate)
    translated = {
        "audio": {"chunk_size": chunk, "sample_rate": sample_rate, "num_channels": 2 if params.get("stereo", True) else 1,
                  "n_fft": int(params.get("stft_n_fft", 2048)), "hop_length": int(params.get("stft_hop_length", 512)),
                  "dim_f": int(params.get("dim_freqs_in", 1025)) - 1, "min_mean_abs": 0.0},
        "model": params,
        "training": {"instruments": [primary, secondary], "target_instrument": primary, "use_amp": False},
        "inference": {"num_overlap": 2, "batch_size": 1},
        "msrkit": {"name": name, "project_name": data.get("project_name"), "exp_name": data.get("exp_name"),
                   "family": MODEL_CLASSES.get(name, name)},
    }
    if sample_rate != 44100:
        translated["inference"]["resample"] = True
    return translated


def translate_if_msrkit(data):
    return translate(data) if is_msrkit(data) else data
