"""HTDemucs trained in Music-Source-Separation-Training (MSST): a bare state dict plus a yaml.

UVR's Demucs backend loads Demucs bags (a ``.th`` package with the pickled model class and a yaml
naming the signatures). MSST trains the same HTDemucs network (``models/demucs4ht.py`` is the
Demucs code with one addition, ``num_subbands``) but saves a plain state dict and describes the
network in the yaml: ``model: htdemucs`` and an ``htdemucs:`` section with the constructor
arguments, the stems in ``training.instruments``, the channels, rate and segment in ``training``.
Such a model (the Phantom Center / similarity extractors, mid side splitters) lives in the MDX-Net
folder with its yaml like every other MSST model and runs through the yaml backend in MSST's
demucs mode: segment sized chunks, plain overlap add, no fade windows.

The network is UVR's own ``uvr6.archs.demucs.htdemucs.HTDemucs`` (the state dicts are identical);
``use_train_segment`` is off as in MSST, and a ``num_subbands`` other than 1 is refused because
the vendored network has no subband reshaping.
"""
from __future__ import annotations

from uvr6.inference import variants as V

FAMILY = "Demucs v4"
LABEL = "HTDemucs trained in MSST"
KIND = "HTDemucs (MSST)"


def _model_name(config) -> str | None:
    model = V.config_section(config, "model")
    return model if isinstance(model, str) else None


HEADS = frozenset({"encoder", "decoder", "tencoder", "tdecoder", "crosstransformer"})


def claims_state_dict(keys) -> bool:
    return HEADS <= {k.split(".")[0] for k in keys}


def detect(signals: V.Signals) -> bool:
    name = _model_name(signals.config)
    if name != "htdemucs" or V.config_section(signals.config, "htdemucs") is None:
        return False
    heads = signals.heads
    return not heads or HEADS <= heads


def _training(config, key, default=None):
    return V.section_value(V.config_section(config, "training"), key, default)


def _number(value):
    """yaml reads ``1e-3`` as a string (no dot): the numbers Demucs expects come back as numbers."""
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            try:
                return float(value)
            except ValueError:
                return value
    return value


def build(config, device):
    from uvr6.archs.demucs.htdemucs import HTDemucs

    kwargs = {k: _number(v) for k, v in dict(V.config_section(config, "htdemucs") or {}).items()}
    subbands = int(kwargs.pop("num_subbands", 1) or 1)
    if subbands != 1:
        raise V.UnsupportedModelOptions("HTDemucs", [f"num_subbands={subbands}"])
    kwargs.pop("use_train_segment", None)
    for key in ("multi_freqs", "t_cape_glob_loc_scale"):
        if key in kwargs and kwargs[key] is not None:
            kwargs[key] = list(kwargs[key])
    if kwargs.get("multi_freqs") is None:
        kwargs["multi_freqs"] = []
    instruments = [str(s) for s in (_training(config, "instruments", ()) or ())]
    return HTDemucs(sources=instruments, audio_channels=int(_training(config, "channels", 2)),
                    samplerate=int(_training(config, "samplerate", 44100)), segment=_training(config, "segment", 4),
                    use_train_segment=False, **kwargs)


def channels(config) -> V.ChannelSpec:
    n = 1 if int(_training(config, "channels", 2)) == 1 else 2
    return V.ChannelSpec(input_channels=n, output_channels=n)


def inference(config) -> V.InferenceSpec:
    samplerate = int(_training(config, "samplerate", 44100))
    segment = _training(config, "segment", 4)
    num_overlap = V.section_value(V.config_section(config, "inference"), "num_overlap", None)
    return V.InferenceSpec(chunk_mode=V.CHUNK_PLAIN, chunk_size=int(samplerate * segment),
                           num_overlap=int(num_overlap) if num_overlap else None)


V.register(V.ModelVariant(
    name="htdemucs_msst",
    family=FAMILY,
    label=LABEL,
    model_type=None,
    kind=KIND,
    detect=detect,
    build=build,
    channels=channels,
    inference=inference,
    priority=10,
    claims_state_dict=claims_state_dict,
))
