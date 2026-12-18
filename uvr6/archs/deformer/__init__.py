"""DeFormer (Meta, 2026), a latent separator for twelve stems, implemented for UVR6.

Everything that is DeFormer's own lives in this package: the checked config and the three file forms
(``config``), the network (``network``) and UVR's names for its stems (``stems``). The published
weights are CC BY-NC 4.0 and gated by their publisher, so UVR never downloads them: a user brings the
file in with Install Model. Models other people train on the network install the same way.
"""
from __future__ import annotations

import logging

from .config import (DEFAULTS, DeFormerConfig, DeFormerConfigError, config_of_checkpoint, resolve_config,
                     split_checkpoint, strip_prefixes)
from .network import DeFormer, build
from .stems import DISPLAY_NAMES, display_names

log = logging.getLogger(__name__)

# tensors every DeFormer checkpoint has, and no other network UVR runs
STATE_MARKERS = ("bottleneck.embed", "bottleneck.affine_scale", "bottleneck.affine_shift", "bottleneck.expand.weight",
                 "bottleneck.contract.weight", "encoder.0.band_convs.0.weight", "encoder.0.merge.weight",
                 "fusions.0.proj.weight")


def is_deformer_state_dict(keys) -> bool:
    """Whether the tensor names are a DeFormer network's (with or without a training wrapper's
    prefix): the slot bottleneck, the encoder, a fusion and the per stem upsampler, all of them."""
    keys = frozenset(strip_prefixes({str(k): None for k in keys}))
    return all(m in keys for m in STATE_MARKERS) and any(
        k.startswith("upsamplers.") and ".slots.0.band_convs.0." in k for k in keys)


def state_dict_of(obj) -> dict:
    """The weights of a DeFormer file of any form, by the network's own names."""
    return split_checkpoint(obj)[0]


def load_model(obj, device="cpu", cfg: DeFormerConfig | None = None, fallback: dict | None = None):
    """The network of a loaded file: the config is resolved and checked (``cfg`` when it is known
    already), the network built, and every tensor loaded by its exact name and shape in float32.
    Only the weights are used: an optimizer or anything else in a training file is left alone."""
    import torch

    state = state_dict_of(obj)
    if cfg is None:
        cfg = config_of_checkpoint(obj, fallback=fallback, log=log)
    if not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()):
        raise DeFormerConfigError("the checkpoint's weights hold something that is not a tensor")
    if not all(v.is_floating_point() for v in state.values()):
        raise DeFormerConfigError("the checkpoint's weights are not all floating point")
    model = build(cfg)
    model.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
    return model.to(device).eval()


__all__ = ["DEFAULTS", "DeFormer", "DeFormerConfig", "DeFormerConfigError", "DISPLAY_NAMES", "STATE_MARKERS", "build",
           "config_of_checkpoint", "display_names", "is_deformer_state_dict", "load_model", "resolve_config",
           "split_checkpoint", "state_dict_of", "strip_prefixes"]
