"""UniverSR (Choi et al., ICASSP 2026, github.com/woongzip1/UniverSR at d8636623): vocoder free
audio super resolution by flow matching in the complex STFT domain. One network upsamples 8, 12,
16 or 24 kHz content to 48 kHz by generating the missing high band.

Vendored in plain torch from the repository (MIT): the ConvNeXt V2 conditional U-Net, the
amplitude compressed complex STFT and its inverse, the source noise, the two vector field
wrappers and a fixed grid integrator that reproduces torchdiffeq's euler, midpoint and rk4 steps.
No timm, torchdiffeq, python-box or huggingface_hub at runtime. The config is the repository's
yaml (``model``, ``transform`` and ``path`` sections, the same for every published checkpoint).
"""
from __future__ import annotations

from pathlib import Path

from uvr6.archs.universr.flow import (  # noqa: F401
    METHODS, CFGVectorFieldODE, VectorFieldODE, integrate, make_ode, sample_source, time_grid,
)
from uvr6.archs.universr.network import (  # noqa: F401
    HEADS, MODEL_KEYS, ConvNeXtUNetCond, build_network, is_universr_state_dict, unwrap_state_dict,
)
from uvr6.archs.universr.spectral import TRANSFORM_KEYS, AmplitudeCompressedComplexSTFT, build_transform  # noqa: F401

# the one probability path the repository defines: its source is standard normal noise
PATH_CLASS = "universr.flow.path.OriginalCFMPath"
DEFAULT_PATH_ARGS = {"sigma_min": 1e-4}
REQUIRED_MODEL_KEYS = ("dims", "depths", "total_freq_bins", "hr_freq_bins", "sr_to_lr_bins")
REQUIRED_TRANSFORM_KEYS = ("window_fn", "n_fft", "sampling_rate", "alpha", "beta", "comp_eps")


def check_config(config) -> str:
    """"" when ``config`` (a loaded yaml) describes a UniverSR UVR can build, else why not."""
    if not isinstance(config, dict):
        return "The config is not a yaml mapping."
    model = config.get("model")
    if not isinstance(model, dict) or any(key not in model for key in REQUIRED_MODEL_KEYS):
        return "The config has no UniverSR model section (dims, depths, total_freq_bins, hr_freq_bins, sr_to_lr_bins)."
    unknown = sorted(set(model) - set(MODEL_KEYS))
    if unknown:
        return f"The model section has keys UniverSR does not take ({', '.join(unknown)})."
    transform = config.get("transform")
    if not isinstance(transform, dict) or any(key not in transform for key in REQUIRED_TRANSFORM_KEYS):
        return "The config has no UniverSR transform section (window_fn, n_fft, sampling_rate, alpha, beta, comp_eps)."
    if (transform.get("hop_length") is None) == (transform.get("n_hops") is None):
        return "The transform section must give exactly one of hop_length and n_hops."
    path = config.get("path")
    if isinstance(path, dict) and path.get("class_path") not in (None, PATH_CLASS):
        return f"The config's probability path ({path.get('class_path')}) is not the one UVR runs ({PATH_CLASS})."
    return ""


def model_config_from_yaml(path) -> dict:
    """The ``model``, ``transform`` and ``path`` sections of the repository's yaml, checked."""
    import yaml

    with open(Path(path), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    problem = check_config(config)
    if problem:
        raise ValueError(problem)
    path_args = dict(DEFAULT_PATH_ARGS)
    if isinstance(config.get("path"), dict) and isinstance(config["path"].get("init_args"), dict):
        path_args.update(config["path"]["init_args"])
    return {"model": dict(config["model"]), "transform": dict(config["transform"]), "path": path_args}
