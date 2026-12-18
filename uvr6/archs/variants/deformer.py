"""DeFormer (Meta), a latent separator for twelve stems, as a built in variant.

The network, its config check and its stem names are ``uvr6.archs.deformer``. Three forms of file install: a
release file (``{"format_version": 1, "config": {...}, "model": state_dict}``), a training file (the
fields under ``config["model"]``, the optimizer and the rest left alone) and bare weights (with a
yaml beside them, or read from their shapes with the published defaults). Install Model stores a
release file as it is and the other two in the release form, and writes the small yaml UVR's lists use
(the stem names, the segment and the whole resolved config) into UVR's config folder itself
(``write_config``). A file's own config always wins over that yaml.

The checkpoint tells the model apart by its tensor names (the slot bottleneck and the per stem
upsampler), never by its file name.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os

from uvr6.archs import deformer as D
from uvr6.inference import variants as V

VARIANT = "deformer"
KIND = "DeFormer"
FAMILY = "DeFormer"
LABEL = "DeFormer: Meta's latent separator for twelve stems"
CONFIG_PREFIX = "deformer_"

log = logging.getLogger(__name__)


def claims_state_dict(keys) -> bool:
    return D.is_deformer_state_dict(keys)


def detect(signals: V.Signals) -> bool:
    if signals.state_keys:
        return claims_state_dict(signals.state_keys)
    return signals.model_type == KIND


def checkpoint_config(checkpoint, config):
    """The checked config inside the file. The yaml beside it must name as many stems as the
    network makes, or the stems would be saved under the wrong names."""
    model = V.config_section(config, "model")
    fallback = {k: v for k, v in dict(model).items()} if model is not None and hasattr(model, "keys") else None
    cfg = D.config_of_checkpoint(checkpoint, fallback=fallback, log=log)
    training = V.config_section(config, "training")
    names = list(V.section_value(training, "instruments", ()) or ())
    if names and len(names) != cfg.num_sources:
        raise D.DeFormerConfigError(f"the config names {len(names)} stems, the model makes {cfg.num_sources}")
    return cfg


def build(config, device):
    if isinstance(config, D.DeFormerConfig):
        return D.build(config)
    section = V.config_section(config, "model")
    return D.build(dict(section) if section is not None else {})


def stems(config) -> V.StemSpec:
    training = V.config_section(config, "training")
    names = tuple(str(s) for s in (V.section_value(training, "instruments", ()) or ()))
    return V.StemSpec(instruments=names, target=None, outputs=names)


def channels(config) -> V.ChannelSpec:
    """A stereo network takes the song as it is (a mono song doubled), a mono one each channel alone."""
    audio = V.config_section(config, "audio")
    try:
        num = int(V.section_value(audio, "num_channels", 2))
    except (TypeError, ValueError):
        num = 2
    num = 1 if num == 1 else 2
    return V.ChannelSpec(input_channels=num, output_channels=num)


def inference(config) -> V.InferenceSpec:
    audio = V.config_section(config, "audio")
    chunk = V.section_value(audio, "chunk_size", None)
    rate = V.section_value(audio, "sample_rate", V.DEFAULT_SAMPLE_RATE)
    try:
        rate = int(rate)
    except (TypeError, ValueError):
        rate = V.DEFAULT_SAMPLE_RATE
    return V.InferenceSpec(chunk_mode=V.CHUNK_HANN, chunk_size=int(chunk) if chunk else None,
                           sample_rate=None if rate == V.DEFAULT_SAMPLE_RATE else rate)


# ------------------------------------------------------------------------------------------- the file forms
YAML_LIMIT = 1 << 20          # a config is a few hundred bytes: a bigger yaml beside a model is not read


def _arch_section(data):
    """The architecture fields of a yaml: its ``model`` section (MSST's way), else its top level."""
    if not isinstance(data, dict):
        return None
    fields = set(D.DEFAULTS)
    model = data.get("model")
    if isinstance(model, dict) and fields & set(model):
        return dict(model)
    if fields & set(data):
        return dict(data)
    return None


def beside_config(model_path: str) -> tuple[dict | None, str]:
    """The architecture fields of the yaml beside a bare weights file, and its path: one named like the
    model, else ``config.yaml``, else the only yaml in the folder. (None, "") when there is none."""
    import yaml

    from uvr6.models.metadata import _YAML_LOADER, config_problem

    folder = os.path.dirname(os.path.abspath(model_path))
    stem = os.path.splitext(os.path.basename(model_path))[0]
    try:
        yamls = sorted(f for f in os.listdir(folder) if f.lower().endswith((".yaml", ".yml"))
                       and os.path.isfile(os.path.join(folder, f)))
    except OSError:
        return None, ""
    order = [f for f in yamls if os.path.splitext(f)[0].lower() == stem.lower()]
    order += [f for f in yamls if os.path.splitext(f)[0].lower() == "config" and f not in order]
    if not order and len(yamls) == 1:
        order = yamls
    for name in order:
        path = os.path.join(folder, name)
        try:
            if os.path.getsize(path) > YAML_LIMIT:
                continue
            with open(path, encoding="utf-8") as f:
                data = yaml.load(f, Loader=_YAML_LOADER)
        except Exception:  # noqa: BLE001 (an unreadable yaml is no config)
            continue
        if config_problem(data):
            continue
        section = _arch_section(data)
        if section is not None:
            return section, path
    return None, ""


def is_release_form(obj) -> bool:
    """Whether a loaded file is already the release form UVR stores (nothing else in it)."""
    return (isinstance(obj, dict) and obj.get("format_version") == D.config.FORMAT_VERSION
            and set(obj) <= {"format_version", "config", "model"} and isinstance(obj.get("config"), dict)
            and not isinstance(obj["config"].get("model"), dict) and D.config._is_tensor_dict(obj.get("model"))
            and D.strip_prefixes(obj["model"]) is obj["model"])


def release_form(obj, cfg: "D.DeFormerConfig") -> dict:
    """The file as UVR stores it: the format version, the whole resolved config and the weights (in
    the precision they came in). An optimizer or anything else of a training file is not kept."""
    return {"format_version": D.config.FORMAT_VERSION, "config": cfg.as_dict(), "model": dict(D.state_dict_of(obj))}


# ------------------------------------------------------------------------------------------- the yaml
def yaml_data(cfg: "D.DeFormerConfig") -> dict:
    """What UVR's lists read about the model: the stems by UVR's names, the segment and the rate.
    The model section is the file's own config, for the reader only (the network ignores it)."""
    return {
        "audio": {"chunk_size": cfg.segment_samples, "sample_rate": cfg.sample_rate, "num_channels": cfg.audio_channels},
        "training": {"instruments": D.display_names(cfg.sources), "target_instrument": None},
        "model": cfg.as_dict(),
        "inference": {"num_overlap": 2},
    }


def config_name(cfg: "D.DeFormerConfig") -> str:
    """One yaml per distinct config, named by its fingerprint (the S, M and paper models differ)."""
    digest = hashlib.sha256(json.dumps(cfg.as_dict(), sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return f"{CONFIG_PREFIX}{digest}.yaml"


def write_config(cfg: "D.DeFormerConfig", folder) -> str:
    """Write the yaml into ``folder`` (kept when an identical one is there). Returns its name."""
    import yaml

    name = config_name(cfg)
    text = yaml.safe_dump(yaml_data(cfg), sort_keys=False, allow_unicode=False)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    try:
        with open(path, encoding="utf-8") as f:
            if f.read() == text:
                return name
    except OSError:
        pass
    tmp = path + ".uvr6-writing"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)
    return name


def params_for(cfg: "D.DeFormerConfig") -> dict:
    """The settings an installed DeFormer model is run with."""
    return {"config_yaml": config_name(cfg), "is_roformer": False, "model_type": KIND, "is_karaoke": False}


def ensure_config(model_path: str, config_path) -> bool:
    """Write the yaml again from the model file when it went missing (a folder cleaned by hand).
    True when the yaml is there afterwards."""
    if os.path.isfile(config_path):
        return True
    try:
        from uvr6.inference.checkpoint import load_checkpoint

        cfg = D.config_of_checkpoint(load_checkpoint(model_path, map_location="cpu", weights_only=True), log=log)
        if config_name(cfg) != os.path.basename(str(config_path)):
            return False
        write_config(cfg, os.path.dirname(str(config_path)))
        return True
    except Exception:  # noqa: BLE001 (the run then says the config is missing, as for any model)
        return False


V.register(V.ModelVariant(
    name=VARIANT,
    family=FAMILY,
    label=LABEL,
    model_type=None,
    kind=KIND,
    detect=detect,
    build=build,
    channels=channels,
    stems=stems,
    inference=inference,
    state_dict=D.state_dict_of,
    priority=20,
    claims_state_dict=claims_state_dict,
    checkpoint_config=checkpoint_config,
))
