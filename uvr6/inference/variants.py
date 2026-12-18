"""Model variants: what a yaml configured model needs that its family's stock network does not.

UVR5 ran every yaml model (MDX23C, the Roformers, SCNet, Bandit) through one rule: build the
class named by the model type from ``config.model``, load the checkpoint as a bare state dict,
feed a stereo mixture, and take the stems from ``training.instruments`` with the UVR5 pairing.
Community models trained with modified scripts break that rule in small, model specific ways: a
network with extra modules (HyperACE, FNO, the PoPE Polarformers), a mono model, a model that
predicts two real stems rather than one stem and its remainder, a Demucs trained in MSST with a
yaml instead of a bag, a checkpoint wrapped in a ``state_dict`` key.

A ``ModelVariant`` describes one such way of building and running a model:

* ``detect``      whether this variant is the one for a model, from trustworthy signals only
                  (the metadata's model type, keys of the yaml, the names and shapes of the
                  checkpoint's tensors, an explicit ``variant`` in the metadata), never the file name;
* ``build``       the network from the config (the legacy variants call the stock builder, so an
                  established model runs the exact code it always ran);
* ``state_dict``  how the checkpoint's tensors are found inside what torch.load returned;
* ``channels``    the channels the network takes and how a stereo file reaches a mono model;
* ``stems``       the outputs, by name, and whether the second stem of a two output model is a
                  real prediction;
* ``inference``   the chunking mode and whether MSST's input normalization is part of the model;
* ``requires``    optional dependencies, checked with a clear message instead of an ImportError.

Resolution (``resolve``): an explicit variant name wins, then the variants that claim a checkpoint
or config, then the legacy variant of the metadata's model type. The legacy variants accept only
what the stock classes accept, so a config with options the stock network does not have fails
with the list of those options rather than a TypeError from the constructor.

Adding a community variant means registering one ``ModelVariant`` here (or in the module that
holds its network); the separator, the installer and the family badge follow from it.
"""
from __future__ import annotations

import importlib
import inspect
import logging
from collections.abc import Callable, Iterable, Mapping
import dataclasses
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)

from uvr6 import constants as c

# ----------------------------------------------------------------------------------------------- specs


@dataclass(frozen=True)
class StemSpec:
    """The outputs of a model.

    ``outputs`` are the stems the network predicts, in the order of its output axis:
    ``[target_instrument]`` for a single target model, else ``training.instruments``.
    ``instruments`` is the full list from the config. A model is ``dual_output`` when it predicts
    exactly two stems and has no target: both are real predictions, nothing is the remainder."""

    instruments: tuple[str, ...]
    target: str | None
    outputs: tuple[str, ...]
    upmix: bool = False                 # the outputs are the channels of one stereo result (left, right)

    @property
    def count(self) -> int:
        return len(self.outputs)

    @property
    def dual_output(self) -> bool:
        return self.target is None and len(self.outputs) == 2 and not self.upmix

    def secondary_of(self, primary: str) -> str | None:
        """The stem UVR writes beside ``primary``.

        For a two output model it is the model's own second output when that is not UVR's
        complement of the first (Drums / Other, not "No Drums"). For a single target model with
        two instruments it is the other instrument when UVR knows no pair for the target
        (noreverb / reverb, not "No noreverb"). None means UVR5's rule applies unchanged."""
        partner = self.partner(primary)
        if partner is not None:
            return None if partner == c.secondary_stem(primary) else partner
        if self.target and primary == self.target and len(self.instruments) == 2 and not known_pair(primary):
            other = [s for s in self.instruments if s != self.target]
            return other[0] if other else None
        return None

    def partner(self, stem: str) -> str | None:
        """The other predicted stem of a dual output model, None otherwise."""
        if not self.dual_output or stem not in self.outputs:
            return None
        return self.outputs[1] if self.outputs[0] == stem else self.outputs[0]


# MSST and the community write stem names in lower case ("vocals", "other", "instrument"); UVR's
# stem logic (the vocal splitter chain, the Instrumental complement, the ensemble pairs) compares
# against its own names. UVR5 capitalised the yaml at install time; UVR6 maps the names when the
# config is read, so the user's yaml stays as it is. Only exact (case insensitive) matches of UVR's
# own names and the MSST synonyms change; a name UVR does not know is kept, except that an all lower
# case one ("soprano", "backing_vocal", as MSST configs write them) takes UVR's title case with
# spaces for underscores (the SATB model's "soprano" beside "Bass" reads Soprano). Audio is
# untouched, only the stem's name.
HI_HAT_STEM = "Hi-Hat"
_STEM_SYNONYMS = {
    "vocals": c.VOCAL_STEM, "vocal": c.VOCAL_STEM, "vox": c.VOCAL_STEM,
    "instrumental": c.INST_STEM, "instrument": c.INST_STEM, "instrum": c.INST_STEM, "inst": c.INST_STEM,
    "other": c.OTHER_STEM, "bass": c.BASS_STEM, "drums": c.DRUM_STEM, "drum": c.DRUM_STEM,
    "guitar": c.GUITAR_STEM, "piano": c.PIANO_STEM, "strings": c.STRINGS_STEM, "brass": c.BRASS_STEM,
    "woodwinds": c.WOODWINDS_STEM, "synth": c.SYNTH_STEM, "synthesizer": c.SYNTH_STEM,
    "noise": c.NOISE_STEM, "reverb": c.REVERB_STEM, "similarity": c.SIMILARITY_STEM, "difference": c.NO_SIMILARITY_STEM,
    "no reverb": "No Reverb", "noreverb": "No Reverb", "dry": "No Reverb",
    # the drum splitters' short names (DrumSep 6stem writes "Hh")
    "hh": HI_HAT_STEM, "hihat": HI_HAT_STEM, "hi-hat": HI_HAT_STEM, "hi hat": HI_HAT_STEM, "hi_hat": HI_HAT_STEM,
}


def canonical_stem(name: str, instruments=()) -> str:
    """UVR's name for a yaml stem. "other" beside "vocals" in a two stem model is the Instrumental
    (MSST's convention for vocal models); in a three or more stem model it stays Other."""
    text = str(name)
    low = text.strip().lower()
    if low == "other":
        others = [str(s).strip().lower() for s in instruments if str(s).strip().lower() != "other"]
        if len(instruments) == 2 and others and others[0] in ("vocals", "vocal", "vox"):
            return c.INST_STEM
    if low in _STEM_SYNONYMS:
        return _STEM_SYNONYMS[low]
    stripped = text.strip()
    if stripped and stripped == stripped.lower():
        return " ".join(part.capitalize() for part in stripped.replace("_", " ").split())
    return text


def canonical_training(config) -> bool:
    """Rename the config's training.instruments and target_instrument in place to UVR's stem names.
    Returns True when anything changed. A config that already uses UVR's names is left untouched."""
    training = config_section(config, "training")
    if training is None:
        return False
    instruments = list(section_value(training, "instruments", ()) or ())
    if not instruments:
        return False
    renamed = [canonical_stem(s, instruments) for s in instruments]
    target = section_value(training, "target_instrument", None)
    new_target = canonical_stem(target, instruments) if target else target
    if renamed == [str(s) for s in instruments] and new_target == target:
        return False
    try:
        training["instruments"] = renamed
        if target:
            training["target_instrument"] = new_target
    except Exception:
        return False
    return True


def known_pair(stem: str) -> bool:
    """Whether UVR's stem pair table names a complement for ``stem`` (else "No <stem>" is made up)."""
    return stem in c.STEM_PAIR_MAPPER or stem in c.STEM_PAIR_MAPPER.values() or stem.startswith(c.NO_STEM)


# how a stereo file reaches a mono network
MONO_PER_CHANNEL = "per_channel"     # each channel on its own through the network (the same as running the model twice)
MONO_DOWNMIX = "downmix"             # the average of the channels (an upmixer: one mono signal in, two channels out)


@dataclass(frozen=True)
class ChannelSpec:
    input_channels: int = 2
    output_channels: int = 2            # per predicted stem
    mono_policy: str = MONO_PER_CHANNEL

    @property
    def mono(self) -> bool:
        return self.input_channels == 1


CHUNK_FADES = "fades"       # UVR5 / MSST generic: reflect padded borders, fade in and out windows
CHUNK_PLAIN = "plain"       # MSST demucs mode: segment sized chunks, plain overlap add, no fades, no border
CHUNK_HANN = "hann"         # fixed windows of the segment, the last one ending with the song, a periodic Hann weight (DeFormer)


@dataclass(frozen=True)
class InferenceSpec:
    chunk_mode: str = CHUNK_FADES
    normalize: bool = False             # MSST inference.normalize (mean and std of the mono mix), variants only
    chunk_size: int | None = None       # when the chunk is not config.audio.chunk_size
    num_overlap: int | None = None      # when the config's default overlap is part of the model's behaviour
    sample_rate: int | None = None      # the rate the model listens at when it is not UVR's 44100 (resampled in and out)


DEFAULT_SAMPLE_RATE = 44100


def yaml_inference_spec(config) -> InferenceSpec:
    """The inference capabilities a yaml itself declares, for any yaml model (legacy or not).

    ``inference.resample: true`` with ``audio.sample_rate`` other than 44100 makes the model listen
    at its own rate: the mixture is resampled to it before the network and the stems back after
    (the xlance 48 kHz models, MSRKit configs). Without the key nothing changes: UVR5 fed every
    yaml model 44.1 kHz audio whatever its config said, and the established models keep that."""
    inference = config_section(config, "inference")
    audio = config_section(config, "audio")
    rate = None
    if inference is not None and bool(section_value(inference, "resample", False)):
        try:
            declared = int(section_value(audio, "sample_rate", DEFAULT_SAMPLE_RATE) or DEFAULT_SAMPLE_RATE)
        except (TypeError, ValueError):
            declared = DEFAULT_SAMPLE_RATE
        if declared != DEFAULT_SAMPLE_RATE:
            rate = declared
    return InferenceSpec(sample_rate=rate)


def model_inference_spec(spec: InferenceSpec, model_sample_rate) -> InferenceSpec:
    """``spec`` with the sample rate a model's own table entry states (``"sample_rate"`` in
    mdx_model_data.json), when the yaml did not already ask for one.

    The rate is a property of the trained model, so it belongs to the model's entry (found by the
    hash of the file) and not to a yaml a user may have downloaded without the ``resample`` key, and
    never to a file name. Bandit v2 was trained on 48 kHz audio: fed 44.1 kHz samples, it hears
    everything 8.8 percent too high. At its own rate it matches the reference implementation.
    A model without the entry is untouched."""
    if spec.sample_rate is not None or not model_sample_rate:
        return spec
    try:
        rate = int(model_sample_rate)
    except (TypeError, ValueError):
        return spec
    if rate <= 0 or rate == DEFAULT_SAMPLE_RATE:
        return spec
    return dataclasses.replace(spec, sample_rate=rate)


@dataclass(frozen=True)
class Signals:
    """What is known about a model before building it."""

    params: Mapping[str, Any]                         # the metadata entry (hash tables or override)
    config: Any = None                                # the ConfigDict of the yaml, if any
    state_keys: frozenset[str] | None = None          # the checkpoint's tensor names, if read
    path: str = ""

    @property
    def model_type(self) -> str | None:
        return self.params.get("model_type") if self.params else None

    @property
    def declared(self) -> str | None:
        """An explicit variant: metadata ``variant`` or the yaml's top level ``uvr_variant``."""
        if self.params and self.params.get("variant"):
            return str(self.params["variant"])
        cfg = self.config
        if cfg is not None:
            try:
                value = cfg.get("uvr_variant") if hasattr(cfg, "get") else None
            except Exception:
                value = None
            if value:
                return str(value)
        return None

    @property
    def model_keys(self) -> set[str]:
        section = config_section(self.config, "model")
        return set(section.keys()) if hasattr(section, "keys") else set()

    @property
    def heads(self) -> set[str]:
        return {k.split(".")[0] for k in self.state_keys} if self.state_keys else set()

    def has_key(self, fragment: str) -> bool:
        """Whether any tensor name contains ``fragment``."""
        return bool(self.state_keys) and any(fragment in k for k in self.state_keys)


@dataclass(frozen=True)
class ModelVariant:
    name: str                                         # "bs_roformer", "bs_roformer_pope", "vr6" ...
    family: str                                       # user facing family (uvr6.models.families name)
    label: str                                        # one line for the console and the audit
    model_type: str | None                            # the metadata model_type it answers to (legacy types) or None
    detect: Callable[[Signals], bool]
    build: Callable[[Any, Any], Any]                  # (config, device) -> nn.Module
    state_dict: Callable[[Any], Any] = lambda obj: unwrap_state_dict(obj)
    channels: Callable[[Any], ChannelSpec] = lambda config: channel_spec(config)
    stems: Callable[[Any], StemSpec] = lambda config: stem_spec(config)
    inference: Callable[[Any], InferenceSpec] = lambda config: yaml_inference_spec(config)
    requires: tuple[str, ...] = ()
    legacy: bool = False                              # exactly the UVR5 path for this model type
    priority: int = 0                                 # higher wins when several variants claim a model
    kind: str | None = None                           # installer kind (defaults to the model_type or name)
    claims_state_dict: Callable[[frozenset], bool] | None = None   # the installer's probe: these tensor names are mine
    # a network whose config is inside its checkpoint (DeFormer): (checkpoint, yaml config) -> what ``build``
    # gets. None for every yaml network, which is built from the yaml as before
    checkpoint_config: Callable[[Any, Any], Any] | None = None

    @property
    def install_kind(self) -> str:
        return self.kind or self.model_type or self.name

    def missing_requirements(self) -> list[str]:
        missing = []
        for module in self.requires:
            try:
                importlib.import_module(module)
            except Exception:
                missing.append(module)
        return missing


# ----------------------------------------------------------------------------------------------- helpers


def config_section(config, name: str):
    """A section of a ConfigDict or dict config, None when absent."""
    if config is None:
        return None
    try:
        if hasattr(config, "get"):
            return config.get(name)
        return getattr(config, name, None)
    except Exception:
        return None


def section_value(section, key: str, default=None):
    if section is None:
        return default
    try:
        if hasattr(section, "get"):
            value = section.get(key, default)
        else:
            value = getattr(section, key, default)
    except Exception:
        return default
    return default if value is None else value


UPMIX_PAIRS = ({"left", "right"}, {"l", "r"})
UPMIX_STEM = "Stereo"


def stem_spec(config) -> StemSpec:
    """UVR5's reading of training.instruments and training.target_instrument. A mono model whose
    two outputs are named left and right is an upmixer: its result is one stereo stem."""
    training = config_section(config, "training")
    instruments = tuple(str(s) for s in (section_value(training, "instruments", ()) or ()))
    target = section_value(training, "target_instrument", None)
    target = str(target) if target else None
    outputs = (target,) if target else instruments
    upmix = (target is None and len(outputs) == 2 and {o.lower() for o in outputs} in UPMIX_PAIRS
             and channel_spec(config).input_channels == 1)
    return StemSpec(instruments=instruments, target=target, outputs=outputs, upmix=upmix)


def channel_spec(config) -> ChannelSpec:
    """The channels a yaml model takes: ``audio.num_channels`` first, else the Roformers' ``model.stereo``."""
    audio = config_section(config, "audio")
    model = config_section(config, "model")
    num = section_value(audio, "num_channels", None)
    if num is None:
        stereo = section_value(model, "stereo", None)
        num = 2 if stereo is None else (2 if stereo else 1)
    num = 1 if int(num) == 1 else 2
    training = config_section(config, "training")
    outputs = tuple(str(s).lower() for s in (section_value(training, "instruments", ()) or ()))
    if num == 1 and not section_value(training, "target_instrument", None) and set(outputs) in UPMIX_PAIRS:
        return ChannelSpec(input_channels=1, output_channels=2, mono_policy=MONO_DOWNMIX)
    return ChannelSpec(input_channels=num, output_channels=num)


def unwrap_state_dict(obj):
    """The tensors of a checkpoint: a bare state dict as it is, else the ``state_dict`` or
    ``state`` entry MSST and Lightning write around it. Anything else is returned unchanged so the
    network's own load_state_dict reports what is wrong."""
    if isinstance(obj, dict) and obj and not _looks_like_state_dict(obj):
        for key in STATE_DICT_KEYS:
            inner = obj.get(key)
            if isinstance(inner, dict) and _looks_like_state_dict(inner):
                return strip_parallel_prefix(inner)
    return strip_parallel_prefix(obj)


# the entries a training script wraps the tensors in (MSST, Lightning, plain torch scripts). The
# installer's inspection reads the same list, so a file is never refused there and loadable here
STATE_DICT_KEYS = ("state_dict", "state", "model_state_dict", "model")


def strip_parallel_prefix(sd):
    """A state dict saved from ``torch.nn.DataParallel`` names every tensor ``module.<name>``. The
    prefix is not part of the network, so it is dropped (only when every key has it)."""
    if isinstance(sd, dict) and sd and all(isinstance(k, str) and k.startswith("module.") for k in sd):
        return {k[len("module."):]: v for k, v in sd.items()}
    return sd


def _looks_like_state_dict(d: dict) -> bool:
    try:
        import torch
    except Exception:          # pragma: no cover
        return True
    values = list(d.values())
    if not values:
        return False
    sample = values[:8]
    return all(isinstance(v, torch.Tensor) for v in sample)


def state_dict_keys(obj) -> frozenset[str] | None:
    sd = unwrap_state_dict(obj)
    if isinstance(sd, dict) and _looks_like_state_dict(sd):
        return frozenset(str(k) for k in sd.keys())
    return None


def accepted_kwargs(cls) -> set[str] | None:
    """The keyword names a class's __init__ accepts, None when it takes **kwargs."""
    try:
        sig = inspect.signature(cls.__init__)
    except (TypeError, ValueError):
        return None
    names = set()
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            return None
        if p.name != "self":
            names.add(p.name)
    return names


# Config options that only pick how a training script runs, never what the network is: no weights,
# no change to the arithmetic a network does. A class that does not name one of them is built
# without it, as if the yaml did not have it.
#   sage_attention: MSST's switch for the SageAttention kernel in place of
#   the plain attention. It adds no tensors and computes the same attention, and MSST itself falls
#   back to the plain path when the sageattention package is missing. Some published configs carry
#   it (config_musdb18_bs_roformer_384_8_2_485100_sage.yaml, a synth lead model).
# Options that change the forward pass (skip_connection, zero_dc, use_pope, mlp_expansion_factor)
# are architecture and are never in this list: a network without them still refuses the config.
RUNTIME_ONLY_OPTIONS = frozenset({"sage_attention"})


def network_kwargs(cls, section) -> dict:
    """``dict(section)`` without the runtime only options ``cls`` does not name itself. A class
    taking ``**kwargs`` (a subclass handing them to the stock class) does not name them either."""
    kwargs = dict(section) if section is not None and hasattr(section, "keys") else {}
    accepted = accepted_kwargs(cls) or set()
    for key in RUNTIME_ONLY_OPTIONS:
        if key in kwargs and key not in accepted:
            del kwargs[key]
    return kwargs


def unsupported_options(cls, model_keys: Iterable[str]) -> list[str]:
    accepted = accepted_kwargs(cls)
    if accepted is None:
        return []
    return sorted(k for k in model_keys if k not in accepted and k not in RUNTIME_ONLY_OPTIONS)


class UnsupportedModelOptions(ValueError):
    """The config carries options the network UVR builds for it does not have."""

    # the marker key of the other Roformer: a config carrying it is that Roformer's config, not a
    # modified script's (17 December 2026, a Mel-Band checkpoint paired with a BS-Roformer yaml)
    OTHER_FAMILY = {"Mel-Band Roformer": ("freqs_per_bands", "BS-Roformer"),
                    "BS-Roformer": ("num_bands", "Mel-Band Roformer")}

    def __init__(self, family: str, options: list[str], config_name: str = ""):
        self.family = family
        self.options = list(options)
        self.config_name = config_name
        named = f'The config "{config_name}"' if config_name else "The config"
        marker, other = self.OTHER_FAMILY.get(family, ("", ""))
        if marker and marker in self.options:
            text = (f"{named} is a {other} config ({marker}), so it does not fit this {family} model. "
                    "Choose the yaml that came with the model in its Model Settings.")
        else:
            text = (f"{named} uses options UVR's {family} network does not have: {', '.join(self.options)}. "
                    "The model was trained with a modified script that UVR does not know yet.")
        super().__init__(text)


class MissingDependency(RuntimeError):
    def __init__(self, variant: "ModelVariant", modules: list[str]):
        self.variant = variant
        self.modules = list(modules)
        super().__init__(f"{variant.label} needs the optional package(s) {', '.join(self.modules)}, which are not installed.")


# ----------------------------------------------------------------------------------------------- registry

VARIANTS: list[ModelVariant] = []


def register(variant: ModelVariant) -> ModelVariant:
    """Add a variant. A later registration under the same name replaces the earlier one."""
    global VARIANTS
    VARIANTS = [v for v in VARIANTS if v.name != variant.name] + [variant]
    return variant


def by_name(name: str) -> ModelVariant | None:
    return next((v for v in VARIANTS if v.name == name), None)


# The variants signed network packs registered (uvr6.packs.loader), by name. A pack variant sits in
# VARIANTS like any other so by_name finds it, but everything that chooses a network asks the built
# in variants first and a pack only for what no built in one has: a pack never overrides UVR.
_PACK_VARIANTS: dict = {}


def is_pack_variant(variant) -> bool:
    """Whether ``variant`` is one a network pack registered."""
    return _PACK_VARIANTS.get(getattr(variant, "name", None)) is variant


def _register_pack(variant: ModelVariant) -> ModelVariant:
    """Register a network pack's variant (the loader's job, after every check). It never replaces
    a built in variant: a name a built in one has raises ValueError."""
    global VARIANTS
    if type(variant) is not ModelVariant or type(variant.name) is not str:
        raise TypeError("a network pack variant must be a plain ModelVariant with a plain name")
    for v in VARIANTS:
        if v.name == variant.name and not is_pack_variant(v):
            raise ValueError(f"{variant.name!r} is a built in variant")
    VARIANTS = [v for v in VARIANTS if v.name != variant.name] + [variant]
    _PACK_VARIANTS[variant.name] = variant
    return variant


def _unregister_pack(variant: ModelVariant) -> None:
    global VARIANTS
    VARIANTS = [v for v in VARIANTS if v is not variant]
    if _PACK_VARIANTS.get(variant.name) is variant:
        del _PACK_VARIANTS[variant.name]


def _pack_variants() -> list:
    return [v for v in VARIANTS if is_pack_variant(v)]


def _pack_by_kind(kind: str) -> ModelVariant | None:
    return next((v for v in _pack_variants() if v.install_kind == kind), None)


def by_kind(kind: str) -> ModelVariant | None:
    """The variant whose installer kind (metadata model_type) is ``kind``, from a signed network
    pack when no built in network has it."""
    found = by_kind_builtin(kind)
    if found is None:
        found = _pack_by_kind(kind)
        if found is None and kind and _pack_provides(kind):
            found = _pack_by_kind(kind)
    return found


def _pack_provides(name: str) -> bool:
    """Ask the network packs for ``name`` (a variant or an installer kind). A pack that fails any
    check is refused and logged, never loaded, and the answer is then False."""
    try:
        from uvr6.archs.variants import load_pack

        return load_pack(str(name))
    except Exception:  # noqa: BLE001 (a pack problem never breaks a built in model)
        log.warning("network pack lookup for %r failed", name, exc_info=True)
        return False


def _stock_network_fits(signals: Signals) -> bool:
    """Whether the stock (UVR5) network of the model's type takes its config as it is."""
    legacy = legacy_for(signals.model_type, signals)
    if legacy is None:
        return bool(signals.model_type) and by_kind_builtin(signals.model_type) is not None
    try:
        check_legacy_options(legacy.model_type, signals.config)
    except UnsupportedModelOptions:
        return False
    except Exception:  # noqa: BLE001 (the stock path reports its own problem later, as before)
        return True
    return True


def by_kind_builtin(kind: str) -> ModelVariant | None:
    """``by_kind`` without asking the network packs, and without the pack variants already loaded."""
    load_catalog()
    return next((v for v in VARIANTS if not v.legacy and not is_pack_variant(v) and v.install_kind == kind), None)


def _packs_claim(signals: Signals) -> list:
    """The pack variants that claim a model no built in network claims (every installed pack is
    checked and registered first, see ``uvr6.packs.loader.provide_all``). Only pack variants are
    asked here, and ``resolve`` asks only when no built in variant claims the model."""
    try:
        from uvr6.archs.variants import load_catalog as _load
        from uvr6.packs import loader

        _load()
        if loader.installed_pack_files():
            loader.provide_all()
    except Exception:  # noqa: BLE001
        log.warning("network packs could not be checked", exc_info=True)
    return [v for v in _pack_variants() if _safe_detect(v, signals)]


def catalog() -> list[ModelVariant]:
    """Every registered variant, the community ones first."""
    load_catalog()
    return [v for v in VARIANTS if not v.legacy] + [v for v in VARIANTS if v.legacy]


def family_of_kind(kind: str | None) -> str | None:
    """The family name of a community kind (None for a legacy model type or an unknown kind)."""
    if not kind:
        return None
    variant = by_kind(kind)
    return variant.family if variant is not None else None


def community_kinds() -> tuple[str, ...]:
    """The installer kinds (metadata model types) of the community variants, in catalog order.
    The kinds of network packs come after the built in ones, never in their place."""
    builtin = [v.install_kind for v in catalog() if not v.legacy and not is_pack_variant(v)]
    packs = [v.install_kind for v in _pack_variants() if v.install_kind not in builtin]
    return tuple(builtin + packs)


def load_installed_packs() -> None:
    """Check and register every installed network pack, for Install Model: a pack's
    kind is then offered and its checkpoints recognized from the first file chosen. Without this a
    pack's checkpoint reads as a plain BS-Roformer until something else loads the pack.
    With no pack installed this only lists an empty folder, and a pack problem never breaks the
    installer (it is refused and logged)."""
    try:
        from uvr6.archs.variants import load_catalog as _load
        from uvr6.packs import loader

        _load()
        if loader.installed_pack_files():
            loader.provide_all()
    except Exception:  # noqa: BLE001
        log.warning("network packs could not be checked", exc_info=True)


def kind_of_state_dict(keys) -> str | None:
    """The community kind that claims a bare state dict by its tensor names, if any. A network
    pack is asked only when no built in variant claims the tensors."""
    keys = frozenset(keys)
    for v in catalog():
        if v.legacy or v.claims_state_dict is None or is_pack_variant(v):
            continue
        try:
            if v.claims_state_dict(keys):
                return v.install_kind
        except Exception:
            continue
    for v in _pack_variants():
        if v.claims_state_dict is None:
            continue
        try:
            if bool(v.claims_state_dict(keys)):
                return v.install_kind
        except KeyboardInterrupt:
            raise
        except BaseException:  # noqa: BLE001 (a pack's code, SystemExit included, never breaks the installer)
            log.warning("network pack variant %s failed while it read a checkpoint", v.name)
            continue
    return None


def legacy_for(model_type: str | None, signals: Signals | None = None) -> ModelVariant | None:
    """The UVR5 variant of a metadata model type (the generic MDX23C variant for None)."""
    for v in VARIANTS:
        if v.legacy and v.model_type == model_type:
            return v
    if model_type is None and signals is not None:
        # UVR5's fallback for is_roformer metadata without a model type
        if signals.params.get("is_roformer"):
            keys = signals.model_keys
            if "num_bands" in keys:
                return legacy_for(c.MELRO_MODEL_TYPE)
            if "freqs_per_bands" in keys:
                return legacy_for(c.BSRO_MODEL_TYPE)
        return legacy_for(c.MDX23C_MODEL_TYPE)
    return None


def load_catalog() -> None:
    """Import the variant catalog (uvr6.archs.variants) once, so its registrations exist."""
    from uvr6.archs.variants import load_catalog as _load

    _load()


def resolve(signals: Signals) -> ModelVariant:
    """The variant for a model: declared, else the best claim, else the legacy one of its type."""
    load_catalog()
    declared = signals.declared
    if declared:
        found = by_name(declared)
        if found is None and _pack_provides(declared):
            found = by_name(declared)
        if found is None:
            raise ValueError(f"The model declares the variant {declared!r}, which this UVR does not have.")
        return found
    claims = [v for v in VARIANTS if not v.legacy and not is_pack_variant(v) and _safe_detect(v, signals)]
    if not claims and not _stock_network_fits(signals):
        # only a model the stock network cannot take (options it does not know, a type UVR does not
        # have) is offered to the network packs: a pack never takes over a model UVR already runs,
        # and a start with ordinary models never opens a pack
        claims = _packs_claim(signals)
    if claims:
        claims.sort(key=lambda v: v.priority, reverse=True)
        return claims[0]
    legacy = legacy_for(signals.model_type, signals)
    if legacy is None:
        by_type = by_kind(signals.model_type) if signals.model_type else None
        if by_type is not None:
            return by_type
        raise ValueError(f"Unknown model type {signals.model_type!r} in the model's settings.")
    return legacy


def _safe_detect(variant: ModelVariant, signals: Signals) -> bool:
    if is_pack_variant(variant):
        try:
            return bool(variant.detect(signals))
        except KeyboardInterrupt:
            raise
        except BaseException:  # noqa: BLE001 (a pack's code, SystemExit included, never breaks resolve)
            log.warning("network pack variant %s failed in its detect", variant.name)
            return False
    try:
        return bool(variant.detect(signals))
    except Exception:
        return False


def check_requirements(variant: ModelVariant) -> None:
    missing = variant.missing_requirements()
    if missing:
        raise MissingDependency(variant, missing)


# ----------------------------------------------------------------------------------------------- legacy variants
# The UVR5 networks, one variant per metadata model type. ``build`` is the stock builder of the
# MDXC backend, so these run exactly what UVR5 and UVR6 always ran. Their detect is never called
# (legacy variants resolve by model type), but they check the config's options against the stock
# class so a modified script's config fails with the option names.

_LEGACY_CLASSES: dict[str | None, tuple[str, str, str]] = {
    # model_type: (module, class, family)
    c.BSRO_MODEL_TYPE: ("uvr6.archs.roformer.bs_roformer", "BSRoformer", "BS-Roformer"),
    c.BSRO_NEW_MODEL_TYPE: ("uvr6.archs.roformer.bs_roformer_new", "BSRoformer", "BS-Roformer"),
    c.BSRO_NEW_MODEL_TYPE_: ("uvr6.archs.roformer.bs_roformer_new", "BSRoformer", "BS-Roformer"),
    c.MELRO_MODEL_TYPE: ("uvr6.archs.roformer.mel_band_roformer", "MelBandRoformer", "Mel-Band Roformer"),
    c.MELRO_NEW_MODEL_TYPE: ("uvr6.archs.roformer.mel_band_roformer_new", "MelBandRoformer", "Mel-Band Roformer"),
    c.MELRO_NEW_MODEL_TYPE_: ("uvr6.archs.roformer.mel_band_roformer_new", "MelBandRoformer", "Mel-Band Roformer"),
    c.SCNET_MODEL_TYPE: ("uvr6.archs.scnet.scnet", "SCNet", "SCNet"),
    c.BANDIT_MODEL_TYPE: ("uvr6.archs.bandit", "MultiMaskMultiSourceBandSplitRNNSimple", "Bandit"),
    c.BANDIT_2_MODEL_TYPE: ("uvr6.archs.bandit_v2.bandit", "Bandit", "Bandit v2"),
    c.BANDIT_2_MODEL_TYPE_: ("uvr6.archs.bandit_v2.bandit", "Bandit", "Bandit v2"),
    c.MDX23C_MODEL_TYPE: ("uvr6.archs.mdx_net.tfc_tdf_v3", "TFC_TDF_net", "MDX23C"),
}


def legacy_class(model_type: str | None):
    """The stock network class of a metadata model type (imported on demand)."""
    entry = _LEGACY_CLASSES.get(model_type)
    if entry is None:
        return None
    module, cls, _ = entry
    return getattr(importlib.import_module(module), cls)


def check_legacy_options(model_type: str | None, config) -> None:
    """Raise UnsupportedModelOptions when config.model has keys the stock class does not take.
    Bandit v2 builds from config.kwargs and MDX23C reads the config itself, so only the classes
    built from ``**config.model`` are checked."""
    if model_type in (c.BANDIT_2_MODEL_TYPE, c.BANDIT_2_MODEL_TYPE_, c.MDX23C_MODEL_TYPE, None):
        return
    cls = legacy_class(model_type)
    section = config_section(config, "model")
    if cls is None or section is None or not hasattr(section, "keys"):
        return
    bad = unsupported_options(cls, section.keys())
    if bad:
        raise UnsupportedModelOptions(_LEGACY_CLASSES[model_type][2], bad)


def _legacy_build(model_type: str | None):
    def build(config, device):
        from uvr6.inference.backends.mdxc import build_mdxc_model

        check_legacy_options(model_type, config)
        is_roformer = model_type in (c.BSRO_MODEL_TYPE, c.BSRO_NEW_MODEL_TYPE, c.BSRO_NEW_MODEL_TYPE_,
                                     c.MELRO_MODEL_TYPE, c.MELRO_NEW_MODEL_TYPE, c.MELRO_NEW_MODEL_TYPE_)
        return build_mdxc_model(model_type, is_roformer, config, device)

    return build


def _legacy_state_dict(obj):
    """UVR5 handed torch.load's result straight to load_state_dict. A wrapped checkpoint is
    unwrapped (a bare state dict is returned as it is, so nothing changes for existing models)."""
    return unwrap_state_dict(obj)


for _type, (_module, _cls, _family) in _LEGACY_CLASSES.items():
    register(ModelVariant(
        name=f"legacy:{_type}",
        family=_family,
        label=f"{_family} (UVR)",
        model_type=_type,
        detect=lambda s: False,
        build=_legacy_build(_type),
        state_dict=_legacy_state_dict,
        legacy=True,
    ))


def describe(variant: ModelVariant, config) -> dict:
    """One line's worth of facts for the console and the audit."""
    stems = variant.stems(config)
    channels = variant.channels(config)
    inference = variant.inference(config)
    return {
        "variant": variant.name,
        "family": variant.family,
        "stems": list(stems.outputs),
        "target": stems.target,
        "dual_output": stems.dual_output,
        "upmix": stems.upmix,
        "input_channels": channels.input_channels,
        "mono_policy": channels.mono_policy if channels.mono else None,
        "chunk_mode": inference.chunk_mode,
        "normalize": inference.normalize,
        "sample_rate": inference.sample_rate,
    }


__all__ = ["StemSpec", "ChannelSpec", "InferenceSpec", "Signals", "ModelVariant", "VARIANTS", "register", "by_name", "yaml_inference_spec",
           "legacy_for", "resolve", "check_requirements", "by_kind", "catalog", "load_catalog", "community_kinds",
           "kind_of_state_dict", "canonical_stem", "canonical_training", "known_pair", "family_of_kind", "stem_spec", "channel_spec", "unwrap_state_dict",
           "state_dict_keys", "accepted_kwargs", "unsupported_options", "UnsupportedModelOptions", "MissingDependency",
           "legacy_class", "check_legacy_options", "describe", "MONO_PER_CHANNEL", "MONO_DOWNMIX", "CHUNK_FADES",
           "CHUNK_PLAIN", "CHUNK_HANN", "config_section", "section_value", "UPMIX_STEM", "UPMIX_PAIRS"]
