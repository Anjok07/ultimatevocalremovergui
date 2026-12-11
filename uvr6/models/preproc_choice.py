"""The user's Pre-process Model choice per model.

No stem rule can know every instrument, so each VR and MDX-Net model (the MDX23C family included)
carries a choice the user sets where its alias is set (Installed Models, Install Model):

``AUTOMATIC``  the default: ``uvr6.inference.preproc.pre_proc_kind`` decides.
``ALWAYS``     the Pre-process Model serves this model even when the rule does not know its stem.
               A vocal, karaoke or backing vocal model and an upmixer are still never served
               (``preproc.resolve_kind``).
``NEVER``      the Pre-process Model never serves this model.

The global switch (Activate Pre-process Model) still turns the feature on and off. This choice only
decides which models it serves.

Stored like the alias: in the models folder, beside the arch's alias folder, keyed by the model's
file name (the registry's ``model_name``), so it follows the models folder, survives restarts,
updates and a changed alias, and does not depend on the model's hash. One JSON file per arch
(``<arch>/model_data/model_preproc_choices.json``), holding only the models not on Automatic.
Demucs models keep UVR5's rule: they have no alias and no choice.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from uvr6 import constants as c

log = logging.getLogger(__name__)

AUTOMATIC = "Automatic"
ALWAYS = "Always"
NEVER = "Never"
CHOICES = (AUTOMATIC, ALWAYS, NEVER)
FILE_NAME = "model_preproc_choices.json"


def has_choice(arch: str) -> bool:
    """Whether models of ``arch`` carry a choice (VR and MDX-Net, the MDX23C family included)."""
    return arch in (c.VR_ARCH_TYPE, c.MDX_ARCH_TYPE)


def choice_file(paths, arch: str) -> Path:
    if arch == c.VR_ARCH_TYPE:
        return Path(paths.vr_hash_dir) / FILE_NAME
    if arch == c.MDX_ARCH_TYPE:
        return Path(paths.mdx_hash_dir) / FILE_NAME
    raise ValueError(f"{arch} models have no Pre-process Model choice")


def model_key(model_path: str) -> str:
    """The registry's ``model_name`` of a model file: a .ckpt keeps its extension, the others not
    (the same name the alias file is named after)."""
    base = os.path.basename(str(model_path))
    return base if base.lower().endswith(c.CKPT) else os.path.splitext(base)[0]


def load(paths, arch: str) -> dict[str, str]:
    """Every stored choice of ``arch`` (model_name -> Always or Never). A missing or damaged file
    reads as empty: every model is then on Automatic, and a run is never stopped by it."""
    if not has_choice(arch):
        return {}
    path = choice_file(paths, arch)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        log.warning("the Pre-process Model choices in %s could not be read: %s", path, e)
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): v for k, v in data.items() if v in (ALWAYS, NEVER)}


def get(paths, arch: str, model_name: str) -> str:
    """The choice for one model (Automatic when none is stored)."""
    if not has_choice(arch) or not model_name:
        return AUTOMATIC
    return load(paths, arch).get(str(model_name), AUTOMATIC)


def set_choice(paths, arch: str, model_name: str, choice: str) -> None:
    """Store a model's choice. Automatic removes the entry. Written to a temporary file and moved
    into place, so a failure never leaves a half written file."""
    if not has_choice(arch):
        raise ValueError(f"{arch} models have no Pre-process Model choice")
    if choice not in CHOICES:
        raise ValueError(f"unknown Pre-process Model choice {choice!r}")
    data = load(paths, arch)
    if choice == AUTOMATIC:
        data.pop(str(model_name), None)
    else:
        data[str(model_name)] = choice
    path = choice_file(paths, arch)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(dict(sorted(data.items())), f, indent=4)
    os.replace(temp, path)
