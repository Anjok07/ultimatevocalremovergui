"""Model families: which architecture a model file really is.

UVR5 sorted models by the folder they live in (VR, MDX-Net, Demucs), and
"MDX-Net" grew into a catch-all for MDX23C, the Roformers, SCNet and
Bandit. The separation workflow of UVR6 lists every model in one picker,
so each one needs a precise, user facing family name, resolved the same
way the inference backend picks its network class:

    VR            a .pth in the VR folder
    MDX-Net       an .onnx or .ckpt without a yaml config (the classic TFC-TDF nets)
    MDX23C        a yaml model whose metadata says MDX23C, or says nothing
    BS-Roformer   model_type BS-Roformer / BS-Roformer v2, or is_roformer with freqs_per_bands
    Mel-Band Roformer
                  model_type MelBand-Roformer / v2, or is_roformer with num_bands
    SCNet, Bandit, Bandit v2
    Demucs v1 .. v4
    Apollo

The resolution reads the model's metadata (the hash tables UVR ships and
the user's own overrides) and, for the Roformers whose metadata does not
name the variant, the yaml config. Nothing is guessed from the file name
except the Demucs version tag, which is how Demucs models are named in
UVR. ``FamilyResolver`` caches the answer per file and is safe to use
from a worker thread.

The names here are the only architecture names shown to the user: the
separation badge, the family filter, the ensemble list, the Download
Center and the logs all take them from this module.
"""
from __future__ import annotations

import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from uvr6 import constants as c

# User facing family names
VR = "VR"
VR6 = "VR6"                      # a vocal-remover v6 model, run by the VR backend
MDX_NET = "MDX-Net"
MDX23C = "MDX23C"
BS_ROFORMER = "BS-Roformer"
MEL_ROFORMER = "Mel-Band Roformer"
ROFORMER = "Roformer"            # a Roformer whose variant the config does not reveal
SUBROFORMER = "SubRoformer"          # a community variant's family (uvr6.archs.variants.sub_roformer)
SPATIALFORMER = "SpatialFormer"      # gilliaan's Band-Split SpatialFormer (uvr6.archs.variants.phantomsplit)
DBS_BSRNN = "DBS-BSRNN"              # Dynamic Band Splitting on a BSRNN separator
DEFORMER = "DeFormer"                # Meta's twelve stem latent separator (uvr6.archs.variants.deformer)
SCNET = "SCNet"
BANDIT = "Bandit"
BANDIT_V2 = "Bandit v2"
DEMUCS = "Demucs"
APOLLO = "Apollo"
MEDLEYVOX = "MedleyVox"          # a Conv-TasNet voice separator, run by the Separate Voices tool
UNIVERSR = "UniverSR"            # a flow matching audio upscaler, run by the Upscale Audio tool
AUDIOSR = "AudioSR"              # the latent diffusion upscaler, run by the Upscale Audio (AudioSR) tool
HISTORICAL_DENOISER = "Historical Denoiser"   # the two stage U-Net for old recordings, run by the Denoise Recording tool
MUSCRIPTOR = "MuScriptor"        # the music transcription network, run by the Audio to MIDI tool
# The MIDI folder can hold more than one network: the record an install writes names
# the network under this key, and a new network adds its name to the table below.
MIDI_NETWORK_KEY = "midi_network"
MIDI_NETWORK_FAMILIES = {MUSCRIPTOR: MUSCRIPTOR}
UNKNOWN = "Unknown"


def shown_name(name: str) -> str:
    """A model's name as a list shows it beside its network tag: a leading Demucs version tag
    ("v4 | htdemucs_ft") dropped, since the tag already says "Demucs v4".
    Display only: the stored name, the data files UVR5 reads, saved ensembles and settings and the
    command line keep the full name, and the row's tooltip shows it."""
    for tag in (c.DEMUCS_V1_TAG, c.DEMUCS_V2_TAG, c.DEMUCS_V3_TAG, c.DEMUCS_V4_TAG):
        if name.startswith(tag) and len(name) > len(tag):
            return name[len(tag):]
    return name


_NATURAL_KEY = None


def name_sort_key(name: str):
    """The order of a model in every list: its shown name (``shown_name``, so htdemucs_ft sits under
    H and not under V), case blind and natural ("2" before "10"), so a long list
    stays tidy. Only the order: names are still matched in full."""
    global _NATURAL_KEY
    if _NATURAL_KEY is None:
        import natsort

        _NATURAL_KEY = natsort.natsort_keygen(alg=natsort.ns.IGNORECASE)
    return _NATURAL_KEY(shown_name(name).casefold())

# Filter groups of the Separation panel: All / VR / MDX / Demucs / SCNet / Bandit / Roformer
GROUP_ALL = "All"
GROUP_VR = "VR"
GROUP_MDX = "MDX"
GROUP_DEMUCS = "Demucs"
GROUP_SCNET = "SCNet"
GROUP_BANDIT = "Bandit"
GROUP_ROFORMER = "Roformer"
FILTER_GROUPS = (GROUP_ALL, GROUP_VR, GROUP_MDX, GROUP_DEMUCS, GROUP_SCNET, GROUP_BANDIT, GROUP_ROFORMER)

SEPARATION_ARCHS = (c.VR_ARCH_TYPE, c.MDX_ARCH_TYPE, c.DEMUCS_ARCH_TYPE)

# UVR5 "model_type" values -> family name
_MODEL_TYPE_FAMILIES = {
    c.MDX23C_MODEL_TYPE: MDX23C,
    c.BSRO_MODEL_TYPE: BS_ROFORMER,
    c.BSRO_NEW_MODEL_TYPE: BS_ROFORMER,
    c.BSRO_NEW_MODEL_TYPE_: BS_ROFORMER,
    c.MELRO_MODEL_TYPE: MEL_ROFORMER,
    c.MELRO_NEW_MODEL_TYPE: MEL_ROFORMER,
    c.MELRO_NEW_MODEL_TYPE_: MEL_ROFORMER,
    c.SCNET_MODEL_TYPE: SCNET,
    c.BANDIT_MODEL_TYPE: BANDIT,
    c.BANDIT_2_MODEL_TYPE: BANDIT_V2,
    c.BANDIT_2_MODEL_TYPE_: BANDIT_V2,
}

_GROUP_OF = {
    VR: GROUP_VR,
    VR6: GROUP_VR,
    MDX_NET: GROUP_MDX,
    MDX23C: GROUP_MDX,
    BS_ROFORMER: GROUP_ROFORMER,
    MEL_ROFORMER: GROUP_ROFORMER,
    ROFORMER: GROUP_ROFORMER,
    SUBROFORMER: GROUP_ROFORMER,
    SPATIALFORMER: GROUP_ROFORMER,
    SCNET: GROUP_SCNET,
    BANDIT: GROUP_BANDIT,
    BANDIT_V2: GROUP_BANDIT,
    DEMUCS: GROUP_DEMUCS,
}


@dataclass(frozen=True)
class ModelFamily:
    """One model's architecture: the badge text, the filter group and the process arch."""

    name: str                      # user facing: "SCNet", "Demucs v4", "Mel-Band Roformer" ...
    arch: str                      # the folder arch the pipeline runs it as: VR Arc, MDX-Net, Demucs, Apollo
    group: str = GROUP_ALL         # the filter group of the Separation panel
    detail: str = ""               # "v4" for Demucs, "" otherwise

    @property
    def badge(self) -> str:
        return self.name

    @property
    def process_method(self) -> str:
        """The chosen_process_method value that runs this family."""
        return c.VR_ARCH_PM if self.arch == c.VR_ARCH_TYPE else self.arch

    def in_group(self, group: str) -> bool:
        return group == GROUP_ALL or self.group == group


def family(name: str, arch: str, detail: str = "") -> ModelFamily:
    base = name.split(" ")[0] if name.startswith(DEMUCS) else name
    return ModelFamily(name, arch, _GROUP_OF.get(base, _GROUP_OF.get(name, GROUP_ALL)), detail)


# The family of every built in community kind (uvr6/archs/variants), so the model list never imports
# those modules. Importing them loads torch and every network, which takes several seconds. This
# table must stay in step with the variants. A kind missing here (a network pack) is still asked
# of the variant registry.
BUILTIN_KIND_FAMILIES = {
    "BS-Roformer (FNO)": "BS-Roformer",
    "BS-Roformer (HyperACE)": "BS-Roformer",
    "BS-Roformer (HyperACE v2)": "BS-Roformer",
    "BS-Roformer (Large)": "BS-Roformer",
    "BS-Roformer (Official)": "BS-Roformer",
    "BS-Roformer (PoPE)": "BS-Roformer",
    "DBS BS-Roformer": "BS-Roformer",
    "DBS-BSRNN": "DBS-BSRNN",
    "DeFormer": DEFORMER,
    "DBS Mel-Band Roformer": "Mel-Band Roformer",
    "HTDemucs (MSST)": "Demucs v4",
    "Mel-Band Roformer (Official)": "Mel-Band Roformer",
    "BS-Roformer PhantomSplit": SPATIALFORMER,
    "SCNet (masked)": "SCNet",
    "SCNet Roformer": "SCNet",
    "SubRoformer": "SubRoformer",
    "VitMel RoFormer": "Mel-Band Roformer",
}


def demucs_family(version: str | None) -> ModelFamily:
    version = version or c.DEMUCS_V4
    return ModelFamily(f"{DEMUCS} {version}", c.DEMUCS_ARCH_TYPE, GROUP_DEMUCS, version)


def roformer_variant(config_model: Mapping | None) -> str:
    """BS or Mel-Band from the yaml ``model`` section, the way the backend decides."""
    if config_model is None:
        return ROFORMER
    keys = set(config_model.keys()) if hasattr(config_model, "keys") else set()
    if "num_bands" in keys:
        return MEL_ROFORMER
    if "freqs_per_bands" in keys:
        return BS_ROFORMER
    return ROFORMER


def mdx_family(model_data: Mapping | None, config_model: Mapping | None = None, path: str | os.PathLike | None = None) -> ModelFamily:
    """The family of a model in the MDX-Net folder from its metadata (and yaml for Roformers)."""
    if not model_data:
        # unknown to the hash tables: an .onnx can only be a classic MDX-Net, a .ckpt needs setting up
        suffix = Path(path).suffix.lower() if path else ""
        return family(MDX_NET if suffix == c.ONNX else UNKNOWN, c.MDX_ARCH_TYPE)
    if "config_yaml" not in model_data:
        return family(MDX_NET, c.MDX_ARCH_TYPE)
    model_type = model_data.get("model_type")
    if model_type in _MODEL_TYPE_FAMILIES:
        return family(_MODEL_TYPE_FAMILIES[model_type], c.MDX_ARCH_TYPE)
    if model_type in BUILTIN_KIND_FAMILIES:
        return family(BUILTIN_KIND_FAMILIES[model_type], c.MDX_ARCH_TYPE)
    if model_type:
        # a community variant (uvr6.inference.variants) names its own family
        from uvr6.inference import variants as V

        variant = V.by_kind(model_type)
        if variant is not None:
            return family(variant.family, c.MDX_ARCH_TYPE)
    if model_data.get("is_roformer"):
        return family(roformer_variant(config_model), c.MDX_ARCH_TYPE)
    return family(MDX23C, c.MDX_ARCH_TYPE)


def resolve_family(arch: str, model_data: Mapping | None = None, config_model: Mapping | None = None,
                   name: str = "", path: str | os.PathLike | None = None) -> ModelFamily:
    """The family for a model of ``arch`` given what is known about it."""
    if arch == c.VR_ARCH_TYPE:
        if model_data and str(model_data.get("vr_version", "")) == "6":
            return family(VR6, c.VR_ARCH_TYPE, "v6")
        return family(VR, c.VR_ARCH_TYPE)
    if arch == c.MDX_ARCH_TYPE:
        return mdx_family(model_data, config_model, path)
    if arch == c.DEMUCS_ARCH_TYPE:
        version = c.DEMUCS_V4
        for key, tag in c.DEMUCS_VERSION_MAPPER.items():
            if tag in (name or ""):
                version = key
        return demucs_family(version)
    if arch == c.APOLLO_TYPE:
        return family(APOLLO, c.APOLLO_TYPE)
    if arch == c.MEDLEYVOX_TYPE:
        return family(MEDLEYVOX, c.MEDLEYVOX_TYPE)
    if arch == c.UNIVERSR_TYPE:
        return family(UNIVERSR, c.UNIVERSR_TYPE)
    if arch == c.AUDIOSR_TYPE:
        return family(AUDIOSR, c.AUDIOSR_TYPE)
    if arch == c.HISTORICAL_DENOISER_TYPE:
        return family(HISTORICAL_DENOISER, c.HISTORICAL_DENOISER_TYPE)
    if arch == c.MIDI_TYPE:
        # told by the record the install saved, MuScriptor when there is none
        network = str((model_data or {}).get(MIDI_NETWORK_KEY, ""))
        return family(MIDI_NETWORK_FAMILIES.get(network, MUSCRIPTOR), c.MIDI_TYPE)
    return family(UNKNOWN, arch)


def family_from_label(label: str, arch: str = "") -> ModelFamily:
    """Normalize a loose label (the Download Center catalog's section names, UVR5's
    "VR Arch", "Roformer") to the family names used everywhere else."""
    text = (label or "").strip()
    low = text.lower()
    if low.startswith("demucs"):
        parts = low.split()
        version = parts[1] if len(parts) > 1 and parts[1].startswith("v") else c.DEMUCS_V4
        return demucs_family(version)
    if low in ("vr", "vr arch", "vr architecture", c.VR_ARCH_TYPE.lower(), c.VR_ARCH_PM.lower()):
        return family(VR, c.VR_ARCH_TYPE)
    if low == SUBROFORMER.lower():
        return family(SUBROFORMER, c.MDX_ARCH_TYPE)
    if "spatialformer" in low or "phantomsplit" in low:
        return family(SPATIALFORMER, c.MDX_ARCH_TYPE)
    if low.startswith(DBS_BSRNN.lower()):
        return family(DBS_BSRNN, c.MDX_ARCH_TYPE)
    if low.startswith(DEFORMER.lower()):
        return family(DEFORMER, c.MDX_ARCH_TYPE)
    if "mel" in low and "roformer" in low:
        return family(MEL_ROFORMER, c.MDX_ARCH_TYPE)
    if "bs" in low and "roformer" in low:
        return family(BS_ROFORMER, c.MDX_ARCH_TYPE)
    if "roformer" in low:
        return family(ROFORMER, c.MDX_ARCH_TYPE)
    if low.startswith("scnet"):
        return family(SCNET, c.MDX_ARCH_TYPE)
    if low.startswith("bandit"):
        return family(BANDIT_V2 if ("v2" in low or " 2" in low) else BANDIT, c.MDX_ARCH_TYPE)
    if low.startswith("mdx23"):
        return family(MDX23C, c.MDX_ARCH_TYPE)
    if low.startswith("mdx"):
        return family(MDX_NET, c.MDX_ARCH_TYPE)
    if low.startswith("apollo"):
        return family(APOLLO, c.APOLLO_TYPE)
    if low.startswith("medleyvox"):
        return family(MEDLEYVOX, c.MEDLEYVOX_TYPE)
    if low.startswith("universr"):
        return family(UNIVERSR, c.UNIVERSR_TYPE)
    if low.startswith("audiosr"):
        return family(AUDIOSR, c.AUDIOSR_TYPE)
    if low.startswith("historical denoiser"):
        return family(HISTORICAL_DENOISER, c.HISTORICAL_DENOISER_TYPE)
    if low.startswith("muscriptor"):
        return family(MUSCRIPTOR, c.MIDI_TYPE)
    if arch:
        return resolve_family(arch, name=text)
    return family(text or UNKNOWN, arch)


# The order the families are listed in when they stand side by side (the Download Center filter).
FAMILY_ORDER = (VR, MDX_NET, MDX23C, BS_ROFORMER, MEL_ROFORMER, ROFORMER, SUBROFORMER, SPATIALFORMER, SCNET, BANDIT, BANDIT_V2,
                DBS_BSRNN, DEFORMER, DEMUCS, APOLLO, MEDLEYVOX, UNIVERSR, HISTORICAL_DENOISER, AUDIOSR, MUSCRIPTOR)


# the networks the older models are built on: Recommended in the Download Center lists them last
CLASSIC_FAMILIES = (VR, MDX_NET, DEMUCS)


def family_group_name(fam: ModelFamily) -> str:
    """The name a family is filed under when the versions of one family stand together:
    every Demucs version is "Demucs", everything else is its own name."""
    return DEMUCS if fam.name.startswith(DEMUCS) else fam.name


def catalog_family(entry, metadata=None) -> ModelFamily:
    """The family of a model that is not downloaded yet, from what the catalog says about it.

    The catalog's section label gives the family for everything but the Roformers, whose
    variant (BS or Mel-Band) is in the yaml config: the bundled or downloaded config is read
    when it is at hand, the model's and the config's names decide otherwise. The same names
    the Separation picker and the Ensemble list use come out, so a model reads the same
    before and after it is installed."""
    stated = getattr(entry, "network_name", "") or ""
    if stated:
        # the model catalog names the network outright (a new network has no rule here yet)
        return family_from_label(stated, getattr(entry, "arch", "") or "")
    fam = family_from_label(getattr(entry, "family", "") or "", getattr(entry, "arch", "") or "")
    if fam.name != ROFORMER:
        return fam
    names = [getattr(entry, "display_name", "") or getattr(entry, "name", "")]
    config_name = ""
    for f in getattr(entry, "files", ()) or ():
        name = getattr(f, "name", "") or ""
        names.append(name)
        if name.lower().endswith((".yaml", ".yml")) and not config_name:
            config_name = name
    if config_name and metadata is not None:
        try:
            path = metadata.mdx_c_config_path(config_name)
            if path.is_file():
                from uvr6.models.metadata import load_yaml_config

                config = load_yaml_config(path, is_get_dict=True)
                section = config.get("model") if isinstance(config, Mapping) else None
                variant = roformer_variant(section if isinstance(section, Mapping) else None)
                if variant != ROFORMER:
                    return family(variant, c.MDX_ARCH_TYPE)
        except Exception:
            pass
    text = " ".join(names).lower().replace("_", " ").replace("-", " ")
    if "spatialformer" in text:
        return family(SPATIALFORMER, c.MDX_ARCH_TYPE)
    if "mel" in text:
        return family(MEL_ROFORMER, c.MDX_ARCH_TYPE)
    if "bs roformer" in text or "bs_roformer" in text or " bs " in f" {text} " or "bsroformer" in text or text.startswith("bs"):
        return family(BS_ROFORMER, c.MDX_ARCH_TYPE)
    return fam


def catalog_use_cases(entry) -> tuple[str, ...]:
    """The use cases of a catalog entry (installed or not): the curated table by its file names
    and its display name, else the Apollo rule, else nothing. The catalog has no hash to ask the
    tables with, so this and ``FamilyResolver.use_cases`` agree whenever the table knows the model,
    which is what the Download Center and the Separation picker both show."""
    from uvr6.models import use_cases as U

    names = [getattr(f, "name", "") for f in (getattr(entry, "files", ()) or ())]
    names += [getattr(entry, "display_name", "") or "", getattr(entry, "name", "") or ""]
    found = U.table().lookup(*names)
    if found is not None:
        return found
    return U.derive_use_cases(getattr(entry, "arch", "") or "")


class FamilyResolver:
    """Resolves and caches the family of every model the registry knows.

    Reading a model's metadata means hashing the file once (the registry's
    hash cache keeps that cheap after the first run), so ``family`` is meant
    for a worker thread when it runs over the whole list. Entries are keyed
    by path, size and modification time, so a replaced file is re-read."""

    def __init__(self, registry, metadata):
        self.registry = registry
        self.metadata = metadata
        self._cache: dict[tuple, ModelFamily] = {}
        self._configs: dict[str, Mapping | None] = {}
        self._lock = threading.Lock()

    def invalidate(self) -> None:
        """Forget everything (a model's metadata changed under the same file)."""
        with self._lock:
            self._cache.clear()
            self._configs.clear()

    def prune(self) -> int:
        """Drop the entries of models that are no longer installed. A rescan after a download or a
        deletion keeps every other entry: the key carries the file's size and modification time,
        so a replaced file is re-read without forgetting the rest of the library."""
        present = {str(Path(m.path)) for arch in SEPARATION_ARCHS for m in self.registry.models(arch)}
        with self._lock:
            # a family key is (arch, path, size, mtime), a use case key ("use", arch, path, size, mtime)
            gone = [key for key in self._cache if key[-3] not in present]
            for key in gone:
                del self._cache[key]
        return len(gone)

    def _config(self, config_yaml: str) -> Mapping | None:
        """The whole yaml config of a model, read once."""
        with self._lock:
            if config_yaml in self._configs:
                return self._configs[config_yaml]
        from uvr6.models.metadata import load_yaml_config

        config = None
        try:
            path = self.metadata.mdx_c_config_path(config_yaml)
            loaded = load_yaml_config(path, is_get_dict=True) if path.is_file() else None
            config = loaded if isinstance(loaded, Mapping) else None
        except Exception:
            config = None
        with self._lock:
            self._configs[config_yaml] = config
        return config

    def _config_section(self, config_yaml: str, name: str) -> Mapping | None:
        config = self._config(config_yaml)
        section = config.get(name) if isinstance(config, Mapping) else None
        return section if isinstance(section, Mapping) else None

    def _config_model(self, config_yaml: str) -> Mapping | None:
        return self._config_section(config_yaml, "model")

    def family(self, model) -> ModelFamily:
        """The family of a registry ModelFile."""
        path = Path(model.path)
        try:
            st = path.stat()
            key = (model.arch, str(path), st.st_size, st.st_mtime_ns)
        except OSError:
            key = (model.arch, str(path), -1, -1)
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            return cached
        result = self._resolve(model, path)
        with self._lock:
            self._cache[key] = result
        return result

    def _resolve(self, model, path: Path) -> ModelFamily:
        arch = model.arch
        if arch == c.MDX_ARCH_TYPE:
            digest = self.registry.hash_of(path) if path.is_file() else None
            data = self.metadata.lookup(arch, digest) if digest else None
            config_model = None
            if data and "config_yaml" in data and data.get("is_roformer") and data.get("model_type") not in _MODEL_TYPE_FAMILIES:
                config_model = self._config_model(str(data["config_yaml"]))
            return mdx_family(data, config_model, path)
        if arch == c.VR_ARCH_TYPE:
            # a vocal-remover v6 model says so in its metadata ("vr_version": 6), so the metadata is
            # read here too
            digest = self.registry.hash_of(path) if path.is_file() else None
            data = self.metadata.lookup(arch, digest) if digest else None
            return resolve_family(arch, model_data=data, name=model.display_name, path=path)
        if arch == c.MIDI_TYPE:
            # the record the install saved names the network (the folder is meant to hold more than one)
            digest = self.registry.hash_of(path) if path.is_file() else None
            data = self.metadata.lookup(arch, digest) if digest else None
            return resolve_family(arch, model_data=data, name=model.display_name, path=path)
        return resolve_family(arch, name=model.display_name, path=path)

    def use_cases(self, model) -> tuple[str, ...]:
        """The use cases of a registry ModelFile (``uvr6.models.use_cases``): the curated table by
        the model's names, else what its metadata says, else nothing. Cached like the family."""
        from uvr6.models import use_cases as U

        path = Path(model.path)
        try:
            st = path.stat()
            key = ("use", model.arch, str(path), st.st_size, st.st_mtime_ns)
        except OSError:
            key = ("use", model.arch, str(path), -1, -1)
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            return cached
        names = (path.name, model.display_name, getattr(model, "model_name", ""))
        record = config_model = training = None
        if model.arch in (c.VR_ARCH_TYPE, c.MDX_ARCH_TYPE) and U.table().lookup(*names) is None:
            digest = self.registry.hash_of(path) if path.is_file() else None
            record = self.metadata.lookup(model.arch, digest) if digest else None
            if record and "config_yaml" in record:
                config_model = self._config_model(str(record["config_yaml"]))
                training = self._config_section(str(record["config_yaml"]), "training")
        result = U.table().for_model(model.arch, names, record, config_model, training)
        with self._lock:
            self._cache[key] = result
        return result

    def families(self, archs=SEPARATION_ARCHS) -> dict[tuple[str, str], ModelFamily]:
        """(arch, display name) -> family for every installed model of ``archs``."""
        out: dict[tuple[str, str], ModelFamily] = {}
        for arch in archs:
            for model in self.registry.models(arch):
                out[(arch, model.display_name)] = self.family(model)
        return out


__all__ = [
    "ModelFamily", "FamilyResolver", "resolve_family", "mdx_family", "family_from_label", "demucs_family",
    "roformer_variant", "shown_name", "name_sort_key", "catalog_family", "catalog_use_cases", "family_group_name", "FAMILY_ORDER", "FILTER_GROUPS", "SEPARATION_ARCHS",
    "VR", "MDX_NET", "MDX23C", "BS_ROFORMER", "MEL_ROFORMER", "ROFORMER", "SCNET", "BANDIT", "BANDIT_V2", "DEFORMER", "DEMUCS",
    "APOLLO", "MEDLEYVOX", "UNIVERSR", "AUDIOSR", "HISTORICAL_DENOISER", "MUSCRIPTOR", "MIDI_NETWORK_KEY", "MIDI_NETWORK_FAMILIES", "UNKNOWN", "GROUP_ALL", "GROUP_VR", "GROUP_MDX", "GROUP_DEMUCS", "GROUP_SCNET", "GROUP_BANDIT",
    "GROUP_ROFORMER",
]
