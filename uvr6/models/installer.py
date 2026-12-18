"""Install Model: the model management layer (UVR5's installer, rebuilt for UVR6).

UVR5's Install Model popup chose a file, copied or moved it into the folder
of the dropdown's process method, built a ModelData for it (the hash
tables, or the "define this model" popup) and called the model installed
when that gave a model_status, rolling the copy back when it did not. It
then showed the installed file name and the model UID (the hash) with copy
actions, and took an alias.

This module keeps that flow, with no Qt in it. The core owns what every
install shares:

* reading a file safely (``read_structure``: a load of plain data by the restricted unpickler,
  and when that is refused a scan of the pickle's opcodes that never runs
  any of it, so a third party file is inspected without being executed);
* ``inspect``: the hash tables first, then the extension, then the
  architectures that accept the extension are each asked what they make of
  the file's structure. One answer is the kind; several are candidates the
  user chooses from. Nothing is classified by a guess;
* ``check_existing``: by hash (UVR5 compared file names): the same model
  under any name is "already installed" (with its alias), the same name over
  different content is a collision, anything else installs;
* ``install``: staging, Copy or Move, companion and config placement by
  identity, validation with the architecture's own loader, rollback of
  everything the install placed (never of what was already there), the
  Move deletion of a source only after its copy was placed or an identical
  file was confirmed at the destination, the registry refresh;
* aliases: UVR5's .uvralias files, validated the way UVR5 did (letters,
  digits, spaces and hyphens, 25 characters, 20 for Apollo, words
  capitalized, unique within the architecture). ``AliasManager`` sets,
  changes and removes them, keeps a history of former aliases so an old
  reference still resolves, and rewrites the references that hold a display
  name (the settings keys, the presets, the saved ensembles). A file is
  never renamed for an alias, and favorites (architecture plus file name)
  never change.

What differs between architectures is an ``ArchSpec`` (``SPECS``): the
extensions it accepts, how it reads a structure (``probe``), where a kind
lives (``destination``), the companion files a model brings
(``companions``), the config a kind needs (``KindSpec.config``), how it is
loaded (``load``), and what to record once it is in place
(``after_install``). A new network registers a spec, or a kind on an
existing one; the install logic does not change.

Safety: nothing a file names is ever run, in inspection or in validation.
The gate is the restricted unpickler of ``uvr6.inference.checkpoint``: every
loader resolves an exact list of plain data globals (and a Demucs package's
own classes) and replaces every other name by an inert placeholder. The
opcode scan here is the explanation shown to the user: it says which names a
file carries, refuses outright a file that names something no training tool
writes into a checkpoint (``scan_refusal``, also before the hash tables are
believed), and keeps the loaders that need a file's own parameters (a Demucs
package, an MDX-Net Lightning checkpoint, an Apollo checkpoint) from
claiming a file that carries unknown classes.
"""
from __future__ import annotations

import gzip
import json
import logging
import os
import pickletools
import re
import shutil
import traceback
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from uvr6 import constants as c
from uvr6.models.registry import ModelFile, ModelRegistry, uvr_model_hash
from uvr6.translate import tr, tr_noop

log =logging.getLogger(__name__)

STAGING_SUFFIX = ".uvr6-installing"

# --- the kinds a file can be ----------------------------------------------------------------------
KIND_VR = "VR Architecture"
KIND_VR6 = "VR Architecture v6"          # a vocal-remover v6 network (told apart at install)
KIND_MDX_NET = "MDX-Net"
KIND_MDX_NET_CKPT = "MDX-Net (checkpoint)"
KIND_MDX23C = c.MDX23C_MODEL_TYPE
KIND_BS_ROFORMER = c.BSRO_MODEL_TYPE
KIND_MEL_ROFORMER = c.MELRO_MODEL_TYPE
KIND_SCNET = c.SCNET_MODEL_TYPE
KIND_BANDIT = c.BANDIT_MODEL_TYPE
KIND_BANDIT_2 = c.BANDIT_2_MODEL_TYPE
KIND_DEMUCS = "Demucs"
KIND_APOLLO = "Apollo"
KIND_MEDLEYVOX = "MedleyVox"
KIND_UNIVERSR = "UniverSR"
KIND_HISTORICAL_DENOISER = "Historical Denoiser"
KIND_AUDIOSR = "AudioSR"
KIND_MUSCRIPTOR = "MuScriptor"            # the music transcription network of the MIDI folder
KIND_DEFORMER = "DeFormer"                # a yaml-less separator in the MDX-Net folder: its config is inside the file

CONFIG_MDX_C = "mdx_c"          # models/MDX_Net_Models/model_data/mdx_c_configs
CONFIG_APOLLO = "apollo"        # models/Apollo_Models/model_configs
CONFIG_MEDLEYVOX = "medleyvox"  # models/MedleyVox_Models/model_configs (the repository's json)
CONFIG_UNIVERSR = "universr"    # models/UniverSR_Models/model_configs (the repository's config.yaml)

ARCH_LABELS = {c.VR_ARCH_TYPE: "VR Architecture", c.MDX_ARCH_TYPE: "MDX-Net", c.DEMUCS_ARCH_TYPE: "Demucs",
               c.APOLLO_TYPE: "Apollo", c.MEDLEYVOX_TYPE: "MedleyVox", c.UNIVERSR_TYPE: "UniverSR",
               c.HISTORICAL_DENOISER_TYPE: "Historical Denoiser",
               c.AUDIOSR_TYPE: "AudioSR", c.MIDI_TYPE: "MIDI"}

# the globals a model file may name and still be loaded by an architecture's own loader (the
# opcode scan refuses anything else before any code runs). One list, shared with the loader.
from uvr6.inference.checkpoint import SAFE_GLOBAL_MODULES, is_harmless_global, is_safe_global, load_tensors_only, holds_tensors  # noqa: E402
from uvr6.inference.checkpoint import SAFETENSORS_EXT, is_safetensors_file, load_safetensors  # noqa: E402
from uvr6.inference.checkpoint import _UNSAFE_BUILTINS, _UNSAFE_NAMES  # noqa: E402
from uvr6.inference.checkpoint import (  # noqa: E402
    CODE_ARCHIVE_TEXT, AbsurdModelFile, archive_size_problem, code_archive_reason, gzip_limit, load_plain_data,
)


# ======================================================================================================
# what a file holds, read without running it
# ======================================================================================================
@dataclass
class Structure:
    """What a torch file holds: the object when it names nothing but plain data, otherwise the
    names the pickle would import (``globals``) and the strings it carries (``strings``), read
    from the opcodes without executing any of them."""
    obj: object = None
    safe: bool = False                              # obj came from a load that resolved plain data only
    globals: frozenset = frozenset()                # (module, name) pairs the pickle imports
    strings: frozenset = frozenset()                # string constants (dict keys, names)
    error: str = ""                                 # the file could not be read at all
    tolerant: bool = False                          # obj came from the tensors only load (training objects left out)

    @property
    def state_dict(self) -> dict | None:
        """The bare state dict, or the one wrapped under "state_dict" (Lightning) or "state" (an
        MSST training checkpoint), when the load gave one."""
        from uvr6.inference.variants import STATE_DICT_KEYS, strip_parallel_prefix

        obj = self.obj
        if isinstance(obj, dict):
            if obj and all(hasattr(v, "shape") for v in obj.values()):
                return strip_parallel_prefix(obj)
            for key in STATE_DICT_KEYS:
                inner = obj.get(key)
                if isinstance(inner, dict) and inner and all(hasattr(v, "shape") for v in inner.values()):
                    return strip_parallel_prefix(inner)
        return None

    @property
    def hostile_globals(self) -> list[str]:
        """The names no training tool writes into a checkpoint: a dotted path (Python would walk it
        from the module into whatever that module imported), a name of a known library that runs
        code or reads files, a name the pickle builds while it loads. An unknown class of an
        unknown package (an optimizer) is not one of these: it is left out and the tensors are read."""
        found = []
        for module, name in self.globals:
            if is_harmless_global(module, name):
                continue
            if module == "__builtin__":
                module = "builtins"
            runs_code = name in _UNSAFE_BUILTINS if module == "builtins" else (is_safe_global(module) and name in _UNSAFE_NAMES)
            if ((module, name) == COMPUTED_GLOBAL or "." in name or name.startswith("__") or runs_code
                    or module.split(".")[0] in _NO_PLACE_IN_A_MODEL):
                found.append(f"{module}.{name}")
        return sorted(found)

    @property
    def unsafe_globals(self) -> list[str]:
        """The names the file carries that are neither resolved by a loader nor an ordinary
        leftover of training from a library model files name. This is the explanation shown to the
        user, not the gate: the loaders resolve an exact list and leave everything else out."""
        return sorted(f"{m}.{n}" for m, n in self.globals if not is_harmless_global(m, n))


# modules of Python itself that reach the system: a model file has no reason to name them
_NO_PLACE_IN_A_MODEL = frozenset({
    "os", "nt", "posix", "sys", "subprocess", "shutil", "importlib", "runpy", "socket", "ctypes", "pickle", "_pickle",
    "marshal", "webbrowser", "code", "codeop", "pty", "platform", "tempfile", "pathlib", "io", "_io", "glob", "urllib",
    "http", "ftplib", "smtplib", "multiprocessing", "threading", "_thread", "signal",
    "operator", "functools", "types", "inspect", "pydoc", "timeit", "trace", "pdb", "bdb", "zipimport", "pkgutil",
    "site", "atexit", "gc", "weakref", "asyncio", "concurrent", "winreg", "_winapi", "msvcrt", "pip", "setuptools",
})

# a global whose module or name the pickle builds while it runs (the scan cannot read it)
COMPUTED_GLOBAL = ("(computed)", "a name built while loading")
_STRING_OPS = ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "STRING", "SHORT_BINSTRING", "BINSTRING")
_MEMO_PUT_OPS = ("PUT", "BINPUT", "LONG_BINPUT")
_MEMO_GET_OPS = ("GET", "BINGET", "LONG_BINGET")


def _scan_pickle(stream) -> tuple[set, set]:
    """The globals and strings of one pickle in ``stream`` (positioned at its start), by opcodes.

    STACK_GLOBAL takes its module and name from the stack, so the scan follows the stack and the
    memo the way ``pickletools.dis`` does, keeping the strings and forgetting every other value. A
    pickle can fetch the two strings from the memo long after it wrote them, so the last two
    strings before the opcode are not a reliable reading. Operands that are not strings the
    scan saw are reported as ``COMPUTED_GLOBAL``, which nothing treats as known."""
    globs: set = set()
    strings: set = set()
    stack: list = []
    memo: dict = {}
    mark = pickletools.markobject
    for op, arg, _pos in pickletools.genops(stream):
        if op.name == "GLOBAL":
            module, _, name = str(arg).partition(" ")
            globs.add((module, name))
        elif op.name == "STACK_GLOBAL":
            pair = stack[-2:] if len(stack) >= 2 else []
            if len(pair) == 2 and all(isinstance(part, str) for part in pair):
                globs.add((pair[0], pair[1]))
            else:
                globs.add(COMPUTED_GLOBAL)
        if op.name in _MEMO_PUT_OPS and stack:
            memo[arg] = stack[-1]
        elif op.name == "MEMOIZE" and stack:
            memo[len(memo)] = stack[-1]
        # the stack: what the instruction takes off, then what it puts on
        before, after = op.stack_before, op.stack_after
        take = len(before)
        if mark in before or (op.name == "POP" and stack and stack[-1] is mark):
            while stack and stack[-1] is not mark:
                stack.pop()
            if stack:
                stack.pop()
            take = before.index(mark) if mark in before else 0
        top = stack[-1] if stack else None
        if take:
            del stack[-take:]
        if op.name in _STRING_OPS:
            text = arg if isinstance(arg, str) else str(arg)
            stack.append(text)
            if len(text) <= 64:
                strings.add(text)
        elif op.name in _MEMO_GET_OPS:
            stack.append(memo.get(arg))
        elif op.name == "DUP":
            stack.extend([top, top])
        elif op.name in _MEMO_PUT_OPS or op.name == "MEMOIZE":
            stack.append(top)                       # the value stays where it was
        else:
            stack.extend(mark if item is mark else None for item in after)
    return globs, strings


def scan_torch_file(path: str) -> tuple[set, set]:
    """The globals and strings of a torch file (a zip archive or the legacy stream, either one
    gzipped), read from the pickle opcodes only."""
    if path.lower().endswith(".gz"):
        import tempfile

        # the archive inside needs a seekable file: decompress once to a temporary file, and never
        # more than a model file expands to (a gzip stream can expand a thousandfold)
        limit, written = gzip_limit(os.path.getsize(path)), 0
        with tempfile.NamedTemporaryFile(suffix=".th", delete=False) as tmp:
            inner = tmp.name
            try:
                with gzip.open(path, "rb") as src:
                    while True:
                        piece = src.read(4 * 1024 * 1024)
                        if not piece:
                            break
                        written += len(piece)
                        if written > limit:
                            raise AbsurdModelFile(tr_noop("The file expands to far more than a model file does, so UVR did not open it."))
                        tmp.write(piece)
            except BaseException:
                tmp.close()
                try:
                    os.remove(inner)
                except OSError:
                    pass
                raise
        try:
            return scan_torch_file(inner)
        finally:
            try:
                os.remove(inner)
            except OSError:
                pass
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.endswith("data.pkl")]
            if not names:
                raise ValueError("the archive holds no data.pkl")
            globs: set = set()
            strings: set = set()
            # every data.pkl, however many: torch reads the one of the archive's own folder, and a
            # scan that stopped after a few could be handed others to read first
            for name in names:
                with archive.open(name) as f:
                    g, s = _scan_pickle(f)
                globs |= g
                strings |= s
            return globs, strings
    with open(path, "rb") as f:
        # the legacy format: the magic number, the protocol, the sys info, the object, then the
        # list of storage keys (the storages follow it and are never read)
        globs, strings = set(), set()
        for _ in range(4):
            g, s = _scan_pickle(f)
            globs |= g
            strings |= s
        try:
            g, s = _scan_pickle(f)
        except Exception:  # noqa: BLE001 (a file that ends after its object: nothing more to read)
            g = set()
        return globs | g, strings


def read_structure(path: str) -> Structure:
    """``Structure`` of a torch file: the load of plain data first (the restricted unpickler, which
    names nothing but data or refuses), the opcode scan when the file names more than that."""
    lower = path.lower()
    if lower.endswith(SAFETENSORS_EXT) or is_safetensors_file(path):
        # nothing in a safetensors file can run code: a header and raw tensors. Told by its content
        # too: the models folder holds a published safetensors file under a .ckpt name
        try:
            return Structure(obj=load_safetensors(path), safe=True)
        except Exception as e:  # noqa: BLE001
            return Structure(error=str(e) if isinstance(e, ValueError) else tr(
                "The file could not be read as a safetensors file ({error}).").format(error=type(e).__name__))
    # a file torch would run instead of read (a TorchScript archive, the old tar format), or one
    # that declares far more data than it holds, is not opened at all
    reason = code_archive_reason(path)
    if reason:
        return Structure(error=CODE_ARCHIVE_TEXT[reason])
    absurd = archive_size_problem(path)
    if absurd:
        return Structure(error=absurd)
    if not lower.endswith(".gz"):
        try:
            obj = load_plain_data(path, mmap=zipfile.is_zipfile(path) or None)
            return Structure(obj=obj, safe=True)
        except AbsurdModelFile as e:
            return Structure(error=str(e))
        except Exception as e:  # noqa: BLE001 (refused: the pickle names a class, or it is not a torch file)
            log.debug("%s is not a file of plain data (%s)", os.path.basename(path), type(e).__name__)
    try:
        globs, strings = scan_torch_file(path)
    except AbsurdModelFile as e:
        return Structure(error=str(e))
    except Exception as e:  # noqa: BLE001
        return Structure(error=tr("The file could not be read as a checkpoint ({error}).").format(error=type(e).__name__))
    structure = Structure(globals=frozenset(globs), strings=frozenset(strings))
    names_a_class = (any(n in DEMUCS_CLASSES for _m, n in structure.globals)
                     or bool({"hyper_parameters", "model_name"} & set(structure.strings)))
    if structure.hostile_globals:
        # the file names something that has no place in a model (a dotted path into another
        # module, a name that runs code or reads files, a name built while loading): it is not
        # opened any further. The loaders would leave these out, the user is told what was found.
        return structure
    if not lower.endswith(".gz") and (structure.unsafe_globals or not names_a_class):
        # a training checkpoint: the tensors under "state" or "state_dict" next to pickled optimizer
        # and scheduler objects. The tensors only load leaves those out, so the model can still be
        # read without running anything from the file.
        try:
            obj = load_tensors_only(path)
        except Exception as e:  # noqa: BLE001
            log.debug("%s tensors only load failed (%s)", os.path.basename(path), type(e).__name__)
        else:
            if holds_tensors(obj):
                structure.obj, structure.safe, structure.tolerant = obj, True, True
    return structure


# ======================================================================================================
# the results
# ======================================================================================================
@dataclass
class Inspection:
    """What ``inspect`` found out about a file."""
    path: str
    size: int = 0
    hash: str | None = None
    kind: str | None = None                 # the one kind, when UVR could tell
    candidates: tuple[str, ...] = ()        # the plausible kinds when it could not (the user chooses)
    reason: str = ""                        # how the kind was decided, or why it could not be
    known: bool = False                     # the hash tables know this model (its settings are on file)
    error: str = ""                         # the file cannot be a model at all (unreadable, wrong type)
    params: dict | None = None              # the metadata found by hash, when known
    probe: dict = field(default_factory=dict)

    @property
    def arch(self) -> str | None:
        return KIND_ARCH.get(self.kind) if self.kind else None

    @property
    def ambiguous(self) -> bool:
        return self.kind is None and len(self.candidates) > 1

    @property
    def name(self) -> str:
        return os.path.basename(self.path)


@dataclass
class Existing:
    """What the installed models already hold for a source file."""
    status: str                              # "new", "installed" (same model), "collision" (same name, other content)
    model: ModelFile | None = None           # the installed model it matched
    alias: str = ""                          # that model's alias, when it has one

    @property
    def message(self) -> str:
        if self.status == "installed":
            if self.model is None:
                return tr("This model is already installed.")
            where = self.model.path.name
            if self.alias:
                return tr('This model is already installed as "{where}" with the alias "{alias}".').format(where=where, alias=self.alias)
            return tr('This model is already installed as "{where}".').format(where=where)
        if self.status == "collision":
            return tr('A different model named "{name}" is already installed. '
                      "Install this one under another name, or remove the other first.").format(name=self.model.path.name)
        return ""


@dataclass
class ValidationResult:
    ok: bool
    reason: str = ""                          # one line for the user
    detail: str = ""                          # the traceback or the loader's words, for the Error Log
    params: dict | None = None                # the model settings the run will use
    family: str = ""                          # the family the loader confirmed
    override_written: bool = False            # a settings override was written during validation


@dataclass
class InstallResult:
    ok: bool
    path: str = ""                            # the installed file (final name)
    hash: str | None = None
    kind: str = ""
    arch: str = ""
    model_name: str = ""                      # the registry's model_name of the installed file
    reason: str = ""
    detail: str = ""
    moved: bool = False
    params: dict | None = None
    family: str = ""
    notes: list[str] = field(default_factory=list)   # what else the install did (a companion reused, a config imported)
    config_path: str = ""                     # the config in UVR's folder the model uses, when it has one

    @property
    def name(self) -> str:
        return os.path.basename(self.path)


@dataclass
class ConfigCandidate:
    path: str
    reason: str                               # why it was offered ("named like the model", "the one yaml beside it")
    sure: bool = False                        # identified safely: may be used without asking


@dataclass
class ConfigPlan:
    """What the install will do about a model's yaml config."""
    name: str = ""                            # the file name in UVR's config folder the model will refer to
    source: str = ""                          # the yaml to import ("" when nothing is imported)
    action: str = "none"                      # "none" (resolved already), "reuse" (identical copy there), "import", "import_numbered"
    folder: Path | None = None
    error: str = ""


@dataclass
class CompanionPlan:
    """One file a model brings along (a Demucs bag's .th), and what the install does with it."""
    source: str
    signature: str                            # the name the model refers to it by
    dest: Path
    action: str                               # "copy" (new), "reuse" (identical file there), "copy_renamed" (other content under that name)
    new_signature: str = ""                   # the signature the installed model refers to after a rename


@dataclass
class InstallPlan:
    arch: str
    kind: str
    folder: Path
    final: Path
    companions: list[CompanionPlan] = field(default_factory=list)
    rewrite: dict = field(default_factory=dict)       # old signature -> new, applied to the staged yaml
    config: ConfigPlan | None = None
    error: str = ""
    notes: list[str] = field(default_factory=list)


# ======================================================================================================
# the architecture specs
# ======================================================================================================
@dataclass(frozen=True)
class KindSpec:
    kind: str
    arch: str
    config: str | None = None                 # CONFIG_MDX_C, CONFIG_APOLLO or None
    config_marker: str = ""                   # a key the config's model section must carry (the Roformers)
    config_rejects: tuple[str, ...] = ()      # keys it must not carry


class ArchSpec:
    """What one architecture knows about installing its models. Subclasses override the hooks."""

    arch: str = ""
    label: str = ""
    extensions: tuple[str, ...] = ()
    kinds: tuple[KindSpec, ...] = ()
    needs_settings: bool = False              # the model's settings are keyed by hash (the tables, an override)
    has_alias: bool = True
    alias_limit: int = 25
    alias_pattern: str = c.REG_SAVE_INPUT

    # --- reading -------------------------------------------------------------------------------------
    def probe(self, path: str, suffix: str, structure: Structure | None, hint: str | None) -> "Probe":
        """What this architecture makes of the file. ``structure`` is None for a file that is not
        a torch file (an .onnx, a yaml)."""
        return Probe()

    def kind_from_params(self, params: dict, path: str) -> str:
        return self.kinds[0].kind

    def known_probe(self, params: dict) -> dict:
        """What a known model's saved settings say about the file, for a model the tables answered
        for before the file was read (nothing for most)."""
        return {}

    # --- placing ---------------------------------------------------------------------------------------
    def destination(self, paths, kind: str, probe: dict) -> Path:
        raise NotImplementedError

    def install_name(self, name: str, probe: dict) -> str:
        """The file name the model is installed under (UVR5 renamed .chpt to .ckpt)."""
        return name

    def companions(self, source: str, probe: dict) -> list[tuple[str, str]]:
        """(signature, path) of every file the model brings along (none for most)."""
        return []

    def companion_dest(self, folder: Path, signature: str, source: str) -> Path:
        return folder / os.path.basename(source)

    def existing_companion(self, folder: Path, signature: str) -> Path | None:
        """A file already in the folder that the model would refer to by ``signature``."""
        candidate = folder / f"{signature}.th"
        return candidate if candidate.is_file() else None

    def renamed_signature(self, folder: Path, signature: str) -> str:
        """A free signature near ``signature`` (no hyphen: the loader reads "-" as a checksum)."""
        base = signature.split("-")[0]
        n = 2
        while self.existing_companion(folder, f"{base}_{n}") is not None or (folder / f"{base}_{n}.th").exists():
            n += 1
        return f"{base}_{n}"

    def check_name(self, name: str, probe: dict) -> str:
        """"" when the model may be installed under ``name``, else why not."""
        return ""

    def rewrite_source(self, source: str, staged: Path, rewrite: dict) -> None:
        """Write the staged model with its companion references renamed (a yaml bag)."""

    def convert_source(self, source: str, staged: Path, probe: dict | None = None) -> bool:
        """Write ``source`` to ``staged`` in the form UVR stores and return True, or return False when
        the file is stored as it is (every model but a DeFormer training file or bare weights)."""
        return False

    def validate_in_place(self, source: str) -> bool:
        """Whether the loader must see the file under its final name (a bag reads its own name)."""
        return False

    # --- validating ------------------------------------------------------------------------------------
    def default_params(self, kind: str, config_name: str) -> dict | None:
        """The settings an install can build itself once the config is known (None: ask the user)."""
        return None

    def probe_params(self, kind: str, probe: dict) -> dict | None:
        """The settings the reading of the file alone decides (None for most: the tables, a config or
        the Model Settings window give them). A model with such settings is installed without asking."""
        return None

    def load(self, path: str, kind: str, params: dict | None, metadata, paths, probe: dict) -> str:
        """Build the network on the CPU with the backend's own loader. Returns the family name."""
        raise NotImplementedError

    def friendly_error(self, kind: str, e: Exception) -> str:
        text = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
        # what friendly_error says also goes to the Error Log with the traceback: English here, the
        # Install Model window translates the fixed sentences where it shows them
        if "size mismatch" in text or "Missing key" in text or "Unexpected key" in text or "state_dict" in text:
            return tr_noop("The weights do not match the network UVR built for them.")
        whole = f"{type(e).__name__} {e}"
        if any(mark in whole for mark in ("PytorchStreamReader", "INVALID_PROTOBUF", "InvalidProtobuf", "Invalid checksum",
                                          "invalid header or archive is corrupted", "UnpicklingError", "Ran out of input")):
            return tr_noop("The file is incomplete or damaged. Download or copy it again.")
        if isinstance(e, (OSError, EOFError)) or "No such file" in text:
            return tr_noop("A file the model needs could not be read.")
        return f"UVR could not load the model ({type(e).__name__}: {text[:600]})."

    # --- after --------------------------------------------------------------------------------------------
    def after_install(self, registry: ModelRegistry, paths, final: Path, kind: str, probe: dict) -> list[str]:
        """Record what the registry needs to list the model (a name mapper entry). Returns notes."""
        return []

    def kind_spec(self, kind: str) -> KindSpec | None:
        return next((k for k in self.kinds if k.kind == kind), None)


@dataclass
class Probe:
    """An architecture's reading of a file."""
    kind: str | None = None
    candidates: tuple[str, ...] = ()
    reason: str = ""
    error: str = ""
    probe: dict = field(default_factory=dict)
    generic: bool = False                      # a fallback reading, dropped when another spec read the file for certain

    @property
    def claims(self) -> bool:
        return bool(self.kind or self.candidates)


def _heads(keys: Iterable[str]) -> set[str]:
    return {k.split(".")[0] for k in keys}


def _bundled_config_is_mel_band(name) -> bool:
    """Whether the bundled yaml ``name`` describes a Mel-Band Roformer (``num_bands`` in its model
    section, where a BS-Roformer has ``freqs_per_bands``)."""
    import re

    if not name:
        return False
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "mdx_c_configs", os.path.basename(str(name)))
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return False
    return re.search(r"^\s+num_bands\s*:", text, re.MULTILINE) is not None and "freqs_per_bands" not in text


def _refused_globals(structure: Structure) -> str:
    bad = structure.unsafe_globals
    if bad:
        return tr("The checkpoint would run code UVR does not know ({names}), so it is not installed.").format(names=", ".join(bad[:3]))
    return ""


_SCANNED_SUFFIXES = (c.CKPT, ".chpt", c.PTH, c.PT_EXT, c.TH_EXT, ".gz", c.BIN_EXT)


def _model_suffix(path) -> str:
    """A file's suffix as the installer reads it: a file without an extension is read as a .pt, for
    the Historical Denoiser only (its author's release asset has none)."""
    return Path(path).suffix.lower() or c.PT_EXT


def scan_refusal(path: str) -> str:
    """Why a torch file is refused outright, "" when the scan finds nothing of the kind: it names
    something no training tool writes into a checkpoint (``Structure.hostile_globals``). Read from
    the opcodes alone, so it is cheap and never loads the file. It runs before the hash tables
    are believed (the hash covers the end of a file only, so a file can carry a known model's hash
    in front of anything) and before every install. The loaders would leave such names out
    anyway: this is so the user is told, and so the file never reaches the models folder."""
    if _model_suffix(path) not in _SCANNED_SUFFIXES or is_safetensors_file(path):
        return ""
    # a program in a model's clothes: torch.load runs a TorchScript archive whatever unpickler it is
    # given, so the file is refused here, before any loader and before the hash tables are believed
    try:
        reason = code_archive_reason(str(path))
    except OSError:
        reason = ""
    if reason:
        return tr("{text} It is not installed.").format(text=tr(CODE_ARCHIVE_TEXT[reason]))
    absurd = archive_size_problem(str(path))
    if absurd:
        return absurd
    try:
        globs, strings = scan_torch_file(str(path))
    except AbsurdModelFile as e:
        return str(e)
    except Exception:  # noqa: BLE001 (not a torch pickle: an ONNX under another name, a damaged file. The loaders say so.)
        return ""
    bad = Structure(globals=frozenset(globs), strings=frozenset(strings)).hostile_globals
    if bad:
        return tr("The file names code that has no place in a model ({names}), so it is not installed.").format(names=", ".join(bad[:3]))
    return ""


# --- VR -----------------------------------------------------------------------------------------------
class VRSpec(ArchSpec):
    arch = c.VR_ARCH_TYPE
    label = "VR Architecture"
    extensions = (c.PTH,)
    kinds = (KindSpec(KIND_VR, c.VR_ARCH_TYPE), KindSpec(KIND_VR6, c.VR_ARCH_TYPE))
    needs_settings = True

    def probe(self, path, suffix, structure, hint):
        if structure is not None and structure.error:
            return Probe(error=structure.error)
        if structure is not None and not structure.safe:
            refused = _refused_globals(structure)
            if refused:
                return Probe(error=refused)
        if structure is not None and structure.safe and structure.state_dict is None:
            return Probe(error=tr("The .pth file holds no network weights."))
        if structure is not None and structure.safe:
            from uvr6.archs.vr_network.nets_v6 import describe_state_dict
            from uvr6.inference import variants as V

            keys = structure.state_dict.keys()
            if _state_dict_kind(keys) or V.kind_of_state_dict(keys):
                return Probe()      # a Roformer, SCNet, Bandit or MDX23C state dict saved as .pth: the MDX spec's
            from uvr6.archs.medleyvox import is_medleyvox_state_dict

            if is_medleyvox_state_dict(keys):
                return Probe()      # a MedleyVox voice separator: its own spec claims it
            from uvr6.archs.universr import is_universr_state_dict

            if is_universr_state_dict(keys):
                return Probe()      # a UniverSR upscaler: its own spec claims it
            from uvr6.archs.historical_denoiser import is_denoiser_state_dict

            if is_denoiser_state_dict(keys):
                return Probe()      # the historical recording denoiser: its own spec claims it
            v6 = describe_state_dict(structure.state_dict)
            if v6 is not None:
                # the weights say everything but the hop length and the sample rate (Model Settings asks)
                kind_text = tr("complex") if v6["is_complex"] else tr("magnitude")
                return Probe(kind=KIND_VR6, reason=tr("A vocal-remover v6 model ({kind_text}, n_fft {n_fft}, "
                                                      "capacity {nout}/{nout_lstm}).").format(
                                 kind_text=kind_text, n_fft=v6["n_fft"], nout=v6["nout"], nout_lstm=v6["nout_lstm"]),
                             probe={"vr_version": 6, **v6})
        return Probe(kind=KIND_VR, reason=tr("A .pth file is a VR Architecture model."))

    def kind_from_params(self, params, path):
        return KIND_VR6 if str(params.get("vr_version", "")) == "6" else KIND_VR

    def destination(self, paths, kind, probe):
        return paths.vr_models_dir

    def load(self, path, kind, params, metadata, paths, probe):
        from uvr6.archs.vr_network.model_param_init import ModelParameters
        from uvr6.inference.backends.vr import build_vr_model
        from uvr6.models import families as F

        # the name is data (a hash table refreshed from the network, a settings file): never a path
        from uvr6.models.metadata import config_file_name

        param_file = paths.vr_modelparams_dir / f"{config_file_name(params['vr_model_param'])}.json"
        mp = ModelParameters(str(param_file))
        capacity = (params.get("nout", 32), params.get("nout_lstm", 128))
        is_51 = "nout" in params and "nout_lstm" in params
        model, _ = build_vr_model(path, mp, capacity, is_51, params=params)
        del model
        return F.VR6 if str(params.get("vr_version", "")) == "6" else F.VR

    def friendly_error(self, kind, e):
        text = str(e)
        if "size mismatch" in text or "Missing key" in text or "Unexpected key" in text:
            return tr_noop("The weights do not fit the chosen VR model parameters, so UVR could not build the network.")
        return super().friendly_error(kind, e)


# --- MDX-Net and the config driven networks ------------------------------------------------------------
def _state_dict_kind(keys: Iterable[str]) -> str | None:
    """The kind of a bare state dict from the names of its top level modules."""
    heads = _heads(keys)
    if "separation_net" in heads and "encoder" in heads:
        return KIND_SCNET
    if "mask_estim" in heads and "band_split" in heads:
        return KIND_BANDIT_2 if "tf_model" in heads else KIND_BANDIT
    if "mask_estimators" in heads and "layers" in heads:
        # both Roformers share these; the family is decided by the yaml the user pairs with it
        return "roformer"
    if "first_conv" in heads and "encoder_blocks" in heads:
        return KIND_MDX23C
    return None


# the community kinds whose config is inside the model file: no yaml is asked for, UVR writes its own
CONFIG_INSIDE_KINDS = (KIND_DEFORMER,)


def _community_kind_specs() -> tuple[KindSpec, ...]:
    """One KindSpec per community variant (uvr6.inference.variants): yaml models in the MDX-Net folder."""
    from uvr6.inference import variants as V

    return tuple(KindSpec(kind, c.MDX_ARCH_TYPE, None if kind in CONFIG_INSIDE_KINDS else CONFIG_MDX_C)
                 for kind in V.community_kinds())


class MDXSpec(ArchSpec):
    arch = c.MDX_ARCH_TYPE
    label = "MDX-Net"
    # a .pth only when its weights are a yaml network. A .safetensors of a yaml
    # network is stored under a .ckpt name, byte for byte (the folder, the names and the aliases
    # know .ckpt files, and the loader tells a safetensors file by its content). Its hash therefore
    # stays the hash of the published file, whatever name it is installed under.
    extensions = (c.ONNX, c.CKPT, ".chpt", c.PTH, SAFETENSORS_EXT, c.PT_EXT)
    kinds = (
        KindSpec(KIND_MDX_NET, c.MDX_ARCH_TYPE),
        KindSpec(KIND_MDX_NET_CKPT, c.MDX_ARCH_TYPE),
        KindSpec(KIND_MDX23C, c.MDX_ARCH_TYPE, CONFIG_MDX_C),
        KindSpec(KIND_BS_ROFORMER, c.MDX_ARCH_TYPE, CONFIG_MDX_C, config_marker="freqs_per_bands", config_rejects=("num_bands",)),
        KindSpec(KIND_MEL_ROFORMER, c.MDX_ARCH_TYPE, CONFIG_MDX_C, config_marker="num_bands", config_rejects=("freqs_per_bands",)),
        KindSpec(KIND_SCNET, c.MDX_ARCH_TYPE, CONFIG_MDX_C),
        KindSpec(KIND_BANDIT, c.MDX_ARCH_TYPE, CONFIG_MDX_C),
        KindSpec(KIND_BANDIT_2, c.MDX_ARCH_TYPE, CONFIG_MDX_C),
    ) + _community_kind_specs()
    needs_settings = True
    yaml_kinds = (KIND_MDX23C, KIND_BS_ROFORMER, KIND_MEL_ROFORMER, KIND_SCNET, KIND_BANDIT, KIND_BANDIT_2) + tuple(
        k.kind for k in _community_kind_specs() if k.config == CONFIG_MDX_C)

    def probe(self, path, suffix, structure, hint):
        if suffix == c.ONNX:
            return Probe(kind=KIND_MDX_NET, reason=tr("An .onnx file is an MDX-Net model."))
        if structure is None or structure.error:
            return Probe(error=structure.error if structure else "")
        if structure.safe:
            obj = structure.obj
            if isinstance(obj, dict) and isinstance(obj.get("hyper_parameters"), dict) and "dim_f" in obj["hyper_parameters"]:
                if structure.tolerant:
                    # the MDX-Net checkpoint loader unpickles the whole file: the classes it names must be known
                    return Probe(error=_refused_globals(structure) or tr("The checkpoint names code UVR does not know."))
                hp = obj["hyper_parameters"]
                return Probe(kind=KIND_MDX_NET_CKPT, reason=tr("The checkpoint carries MDX-Net's own parameters."),
                             probe={"dim_f": hp.get("dim_f"), "dim_t": hp.get("dim_t"), "n_fft": hp.get("n_fft"),
                                    "target_name": hp.get("target_name")})
            sd = structure.state_dict
            if sd is None:
                return Probe()
            if _demucs_v2_heads(_heads(sd.keys())):
                return Probe()                      # a Demucs v2 state dict, the Demucs spec claims it
            if is_muscriptor_state_dict(sd.keys()):
                return Probe()                      # a MuScriptor transcription model: its own spec claims it
            from uvr6.archs.deformer import is_deformer_state_dict

            if is_deformer_state_dict(sd.keys()):
                return _deformer_probe(structure, path)
            if suffix == c.PT_EXT:
                return Probe()                      # a .pt of another network: the denoiser spec's (or nobody's)
            from uvr6.inference import variants as V

            if suffix == c.PTH and not (_state_dict_kind(sd.keys()) or V.kind_of_state_dict(sd.keys())):
                return Probe()                      # a .pth of some other network: the VR spec's (or nobody's)
            if suffix == SAFETENSORS_EXT and not (_state_dict_kind(sd.keys()) or V.kind_of_state_dict(sd.keys())):
                return Probe(error=tr("The safetensors file holds a network UVR does not know."))

            # a training checkpoint read tensors only: say so beside the reading
            note = tr(" The file is a training checkpoint: its optimizer objects are left out.") if structure.tolerant else ""
            probe = {"modules": sorted(_heads(sd.keys()))[:12], "tensors": len(sd)}
            # the community variants first: their state dicts carry the stock heads plus their own tensors
            kind = V.kind_of_state_dict(sd.keys())
            if kind:
                return Probe(kind=kind, reason=tr("Told by the names of the network's modules.{note}").format(note=note),
                             probe={**probe, "variant": kind})
            kind = _state_dict_kind(sd.keys())
            if kind == "roformer":
                return Probe(candidates=(KIND_BS_ROFORMER, KIND_MEL_ROFORMER), probe=probe,
                             reason=tr("A Roformer checkpoint: BS-Roformer and Mel-Band Roformer share one shape, "
                                       "the config tells them apart.{note}").format(note=note))
            if kind:
                return Probe(kind=kind, reason=tr("Told by the names of the network's modules.{note}").format(note=note), probe=probe)
            return Probe(candidates=self.yaml_kinds, probe=probe, generic=True,
                         reason=tr("A bare checkpoint UVR does not recognize: choose its type and its config.{note}").format(note=note))
        # refused by the safe load: a Lightning checkpoint that pickles more than tensors
        if "hyper_parameters" in structure.strings and "dim_f" in structure.strings:
            refused = _refused_globals(structure)
            if refused:
                return Probe(error=refused)
            return Probe(kind=KIND_MDX_NET_CKPT, reason=tr("The checkpoint carries MDX-Net's own parameters."),
                         probe={"legacy_pickle": True})
        return Probe()

    def kind_from_params(self, params, path):
        if "config_yaml" in params:
            model_type = params.get("model_type")
            if model_type == KIND_DEFORMER:
                return KIND_DEFORMER
            if model_type in (c.BSRO_MODEL_TYPE, c.BSRO_NEW_MODEL_TYPE, c.BSRO_NEW_MODEL_TYPE_):
                return KIND_BS_ROFORMER
            if model_type in (c.MELRO_MODEL_TYPE, c.MELRO_NEW_MODEL_TYPE, c.MELRO_NEW_MODEL_TYPE_):
                return KIND_MEL_ROFORMER
            if model_type == c.SCNET_MODEL_TYPE:
                return KIND_SCNET
            if model_type in (c.BANDIT_2_MODEL_TYPE, c.BANDIT_2_MODEL_TYPE_):
                return KIND_BANDIT_2
            if model_type == c.BANDIT_MODEL_TYPE:
                return KIND_BANDIT
            if model_type in self.yaml_kinds:
                return model_type                   # a community variant's kind (its params may say is_roformer too)
            if params.get("is_roformer"):
                # UVR5's entries carry no model_type: the bundled config says which Roformer it is
                return KIND_MEL_ROFORMER if _bundled_config_is_mel_band(params.get("config_yaml")) else KIND_BS_ROFORMER
            return KIND_MDX23C
        return KIND_MDX_NET_CKPT if path.lower().endswith(c.CKPT) else KIND_MDX_NET

    def destination(self, paths, kind, probe):
        return paths.mdx_models_dir

    def install_name(self, name, probe):
        low = name.lower()
        if low.endswith(".chpt"):
            return name[:-5] + c.CKPT
        if low.endswith(c.PTH):
            return name[:-len(c.PTH)] + c.CKPT      # the MDX folder lists .ckpt files (the xlance .pth state dicts)
        if low.endswith(SAFETENSORS_EXT):
            return name[:-len(SAFETENSORS_EXT)] + c.CKPT
        if low.endswith(c.PT_EXT):
            return name[:-len(c.PT_EXT)] + c.CKPT      # DeFormer's published .pt files
        return name

    def probe_params(self, kind, probe):
        if kind == KIND_DEFORMER and probe.get("deformer_config"):
            from uvr6.archs.deformer import DeFormerConfig
            from uvr6.archs.variants.deformer import params_for

            return params_for(DeFormerConfig.from_mapping(probe["deformer_config"]))
        return None

    def default_params(self, kind, config_name):
        if kind in self.yaml_kinds:
            return {"config_yaml": config_name, "is_roformer": "Roformer" in kind, "model_type": kind, c.IS_KARAOKEE: False}
        return None

    def load(self, path, kind, params, metadata, paths, probe):
        from uvr6.models import families as F

        if kind == KIND_DEFORMER or (params or {}).get("model_type") == KIND_DEFORMER:
            # built from the config inside the file (the yaml is written after the install)
            from uvr6.archs.deformer import load_model
            from uvr6.inference.checkpoint import load_checkpoint

            from uvr6.archs.deformer import DeFormerConfig

            cfg = DeFormerConfig.from_mapping(probe["deformer_config"]) if probe.get("deformer_config") else None
            model = load_model(load_checkpoint(path, map_location="cpu", weights_only=True), "cpu", cfg=cfg)
            del model
            return F.DEFORMER
        if params and "config_yaml" in params:
            from uvr6.inference.backends.mdxc import load_mdxc_model
            from uvr6.models.metadata import load_yaml_config

            config = load_yaml_config(metadata.mdx_c_config_path(params["config_yaml"]))
            if not config:
                raise ValueError(f"the config {params['config_yaml']} could not be read")
            model = load_mdxc_model(path, params.get("model_type"), bool(params.get("is_roformer")), config, "cpu")
            del model
            return F.mdx_family(params, getattr(config, "model", None), path).name
        if path.lower().endswith(c.CKPT):
            from uvr6.inference.backends.mdx import load_mdx_ckpt

            model, _ = load_mdx_ckpt(path)
            del model
            return F.MDX_NET
        import onnxruntime as ort

        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        if not session.get_inputs():
            raise ValueError("the ONNX model has no input")
        del session
        return F.MDX_NET

    def friendly_error(self, kind, e):
        text = str(e)
        if kind == KIND_DEFORMER:
            if "size mismatch" in text or "Missing key" in text or "Unexpected key" in text or type(e).__name__ == "DeFormerConfigError":
                return tr_noop("The weights in this file don't match the DeFormer network it describes, so UVR couldn't load it.")
            return super().friendly_error(kind, e)
        if "size mismatch" in text or "Missing key" in text or "Unexpected key" in text or "state_dict" in text:
            return tr_noop("The checkpoint does not match the chosen config, so UVR could not build the network from it.")
        return super().friendly_error(kind, e)

    def convert_source(self, source, staged, probe=None):
        probe = probe or {}
        if probe.get("deformer_form") not in ("training", "bare") or not probe.get("deformer_config"):
            return False
        # a training file (3 to 4 times the weights) or bare weights: stored as a release file, the
        # weights in the precision they came in and the resolved settings beside them
        import torch

        from uvr6.archs.deformer import DeFormerConfig
        from uvr6.archs.variants.deformer import release_form
        from uvr6.inference.checkpoint import load_checkpoint

        cfg = DeFormerConfig.from_mapping(probe["deformer_config"])
        obj = load_checkpoint(source, map_location="cpu", weights_only=True)
        release = release_form(obj, cfg)
        del obj                                     # the optimizer and the rest, freed before the copy is written
        torch.save(release, str(staged))
        return True

    def after_install(self, registry, paths, final, kind, probe):
        if kind != KIND_DEFORMER:
            return []
        # the yaml UVR's lists read (the stem names and the segment), written from the file's own config
        from uvr6.archs.deformer import DeFormerConfig, config_of_checkpoint
        from uvr6.archs.variants.deformer import write_config

        if probe.get("deformer_config"):
            cfg = DeFormerConfig.from_mapping(probe["deformer_config"])
        else:
            from uvr6.inference.checkpoint import load_checkpoint

            cfg = config_of_checkpoint(load_checkpoint(str(final), map_location="cpu", weights_only=True))
        write_config(cfg, paths.mdx_c_config_dir)
        return []


def _deformer_probe(structure: Structure, path: str) -> Probe:
    """A DeFormer file of any form: a release file and a training file carry the network's settings,
    bare weights take them from a yaml beside them, else from their shapes and the published
    defaults. Everything is checked here, before anything is built."""
    from uvr6.archs.deformer import DeFormerConfigError, config_of_checkpoint, display_names, split_checkpoint
    from uvr6.archs.variants.deformer import beside_config, is_release_form

    try:
        _state, raw = split_checkpoint(structure.obj)
    except DeFormerConfigError as e:
        log.warning("DeFormer file refused: %s", e)
        return Probe(error=tr("UVR can't build the network this DeFormer file describes, so it wasn't installed."))
    yaml_path = ""
    fallback = None
    if raw is None:
        fallback, yaml_path = beside_config(path)
    try:
        cfg = config_of_checkpoint(structure.obj, fallback=fallback, log=log)
    except DeFormerConfigError as e:
        log.warning("DeFormer config refused: %s", e)
        if raw is None and fallback is None:
            return Probe(error=tr("This DeFormer model came without its settings, and UVR couldn't work them out. "
                                  "Put the model's yaml file next to it and try again."))
        return Probe(error=tr("UVR can't build the network this DeFormer file describes, so it wasn't installed."))
    if raw is not None:
        form = "release" if is_release_form(structure.obj) else "training"
    else:
        form = "bare"
    text = tr("A DeFormer model ({stems} stems).").format(stems=cfg.num_sources)
    return Probe(kind=KIND_DEFORMER, reason=text,
                 probe={"deformer_config": cfg.as_dict(), "deformer_form": form, "deformer_yaml": yaml_path,
                        "stems": display_names(cfg.sources), "tensors": len(structure.state_dict or {})})


# --- Demucs ---------------------------------------------------------------------------------------------
DEMUCS_CLASSES = {"HTDemucs": c.DEMUCS_V4, "HDemucs": c.DEMUCS_V3, "Demucs": c.DEMUCS_V3, "ConvTasNet": c.DEMUCS_V3}
DEMUCS_MODULES = ("uvr6.archs.demucs", "demucs")


def _demucs_v2_heads(heads: set[str]) -> bool:
    """A Demucs v2 or Tasnet v2 bare state dict, by its top level modules."""
    return bool(heads) and (heads <= {"encoder", "decoder", "lstm"} or heads == {"encoder", "separator", "decoder"})


class DemucsSpec(ArchSpec):
    arch = c.DEMUCS_ARCH_TYPE
    label = "Demucs"
    extensions = (c.YAML, c.TH_EXT, ".gz", c.CKPT)
    kinds = (KindSpec(KIND_DEMUCS, c.DEMUCS_ARCH_TYPE),)
    has_alias = False

    def probe(self, path, suffix, structure, hint):
        if suffix == c.YAML:
            bag = _read_bag(path)
            if bag is None:
                return Probe(error=tr("The yaml is not a Demucs bag of models (it names no models)."))
            return Probe(kind=KIND_DEMUCS, reason=tr("A Demucs v3/v4 bag: the yaml and the .th files it names."),
                         probe={"form": "bag", "version": c.DEMUCS_V4, "models": bag})
        if structure is None or structure.error:
            return Probe(error=structure.error if structure else "")
        if structure is not None and structure.tolerant:
            return Probe(error=_refused_globals(structure) or tr("The checkpoint names code UVR does not know."))
        if structure.safe:
            sd = structure.state_dict
            if sd is not None and _demucs_v2_heads(_heads(sd.keys())):
                return Probe(kind=KIND_DEMUCS, reason=tr("A Demucs v2 network, told by the names of its modules."),
                             probe={"form": "v2", "version": c.DEMUCS_V2})
            return Probe()
        klass = next((n for m, n in structure.globals if n in DEMUCS_CLASSES and any(m == x or m.startswith(x + ".") for x in DEMUCS_MODULES)), None)
        if klass is None:
            return Probe()
        refused = _refused_globals(structure)
        if refused:
            return Probe(error=refused)
        if "klass" in structure.strings and "state" in structure.strings:
            version = DEMUCS_CLASSES[klass]
            return Probe(kind=KIND_DEMUCS, reason=tr("A Demucs {version} package ({klass}).").format(version=version, klass=klass),
                         probe={"form": "package", "version": version, "klass": klass})
        return Probe(kind=KIND_DEMUCS, reason=tr("A Demucs v1 bundle ({klass}).").format(klass=klass), probe={"form": "v1", "version": c.DEMUCS_V1, "klass": klass})

    def destination(self, paths, kind, probe):
        return paths.demucs_newer_repo_dir if probe.get("form") == "bag" else paths.demucs_models_dir

    def install_name(self, name, probe):
        # the single file loaders find a model by its .th name (v3/v4 through the repo, v1 as .th or
        # .th.gz): a package that arrived as .ckpt is installed as .th
        if probe.get("form") in ("package", "v2", "v1") and name.lower().endswith(c.CKPT):
            return name[:-len(c.CKPT)] + c.TH_EXT
        return name

    def companions(self, source, probe):
        if probe.get("form") != "bag":
            return []
        folder = os.path.dirname(source)
        found = []
        for sig in probe.get("models") or []:
            found.append((sig, _find_signature(folder, sig)))
        return found

    def existing_companion(self, folder, signature):
        return _find_signature_path(folder, signature)

    def rewrite_source(self, source, staged, rewrite):
        if not rewrite:
            return
        import yaml

        with open(source, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        data["models"] = [rewrite.get(sig, sig) for sig in data.get("models") or []]
        with open(staged, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, sort_keys=False)

    def validate_in_place(self, source):
        return True

    def check_name(self, name, probe):
        stem = name[:-len(c.TH_EXT)] if name.endswith(c.TH_EXT) else os.path.splitext(name)[0]
        if probe.get("form") in ("package", "bag") and stem.count("-") > 1:
            return tr('Demucs reads one "-" in a name as its checksum: rename the file to use at most one.')
        return ""

    def load(self, path, kind, params, metadata, paths, probe):
        from uvr6.inference.backends.demucs import load_demucs_model
        from uvr6.models import families as F

        version = probe.get("version") or c.DEMUCS_V4
        sources = list(c.DEMUCS_4_SOURCE)
        if version == c.DEMUCS_V2 and c.DEMUCS_UVR_MODEL in Path(path).stem:
            sources = list(c.DEMUCS_2_SOURCE)
        model = load_demucs_model(path, version, sources, 2, "cpu")
        del model
        return F.demucs_family(version).name

    def friendly_error(self, kind, e):
        text = str(e)
        if "Duplicate pre-trained model" in text:
            return tr_noop("The Demucs folder already holds two models with that signature, so the bag could not be read. Remove one first.")
        if "Could not find" in text:
            return tr_noop("A model the bag names is missing from the Demucs folder.")
        if "size mismatch" in text or "Missing key" in text or "Unexpected key" in text:
            return tr_noop("The weights do not fit the Demucs network UVR built for them (the v2 name decides its shape).")
        return super().friendly_error(kind, e)

    def after_install(self, registry, paths, final, kind, probe):
        """A single file model needs its version in front of its name, the way UVR5's Demucs name
        mapper carries it ("v2 | Tasnet"), for the loader to pick the right form: the user's mapper
        gets the entry (an existing entry is kept)."""
        form = probe.get("form")
        if form == "bag":
            return []
        version = probe.get("version") or c.DEMUCS_V4
        tag = c.DEMUCS_VERSION_MAPPER[version]
        mapper_file = paths.demucs_name_mapper_json
        mapper = {}
        if mapper_file.is_file():
            try:
                with open(mapper_file, "r", encoding="utf-8") as f:
                    mapper = json.load(f) or {}
            except (OSError, ValueError):
                mapper = {}
        if final.name in mapper or final.name in registry.demucs_name_mapper:
            return []
        stem = final.name[:-len(c.TH_EXT)] if final.name.endswith(c.TH_EXT) else os.path.splitext(final.name)[0]
        mapper[final.name] = f"{tag}{stem}"
        mapper_file.parent.mkdir(parents=True, exist_ok=True)
        with open(mapper_file, "w", encoding="utf-8") as f:
            json.dump(mapper, f, indent=4)
        return [tr('Listed as "{tag}{stem}" (the version UVR loads it as).').format(tag=tag, stem=stem)]


def _read_bag(path: str) -> list[str] | None:
    import yaml

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    except (OSError, ValueError, yaml.YAMLError):
        return None
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list) or not models or not all(isinstance(m, str) for m in models):
        return None
    # a signature is looked for beside the yaml as "<signature>.th". One with a folder in it
    # ("../../x", "//host/share/x") would make UVR look for, and copy, a file from anywhere
    from uvr6.models.metadata import config_file_name

    if any(not m or m in (".", "..") or config_file_name(m) != m for m in models):
        return None
    return models


def _find_signature(folder: str, sig: str) -> str:
    """The .th a bag names, beside it: "<sig>.th" or "<sig>-<checksum>.th" (Demucs' own naming)."""
    found = _find_signature_path(Path(folder), sig)
    return str(found) if found else os.path.join(folder, f"{sig}.th")


def _find_signature_path(folder: Path, sig: str) -> Path | None:
    if not folder.is_dir():
        return None
    base = sig.split("-")[0]
    for file in sorted(folder.iterdir()):
        if file.suffix == c.TH_EXT and file.is_file() and file.stem.split("-")[0] == base:
            return file
    return None


# --- Apollo -------------------------------------------------------------------------------------------
class ApolloSpec(ArchSpec):
    arch = c.APOLLO_TYPE
    label = "Apollo"
    extensions = (c.CKPT, c.BIN_EXT)
    kinds = (KindSpec(KIND_APOLLO, c.APOLLO_TYPE, CONFIG_APOLLO),)
    needs_settings = True
    alias_limit = 20
    alias_pattern = c.REG_APOLLO_SAVE_INPUT

    def probe(self, path, suffix, structure, hint):
        if suffix == c.BIN_EXT:
            if structure is not None and structure.safe and structure.state_dict is not None:
                from uvr6.archs.universr import is_universr_state_dict

                if is_universr_state_dict(structure.state_dict.keys()):
                    return Probe()      # a UniverSR state dict saved as pytorch_model.bin: its own spec claims it
                from uvr6.archs.audiosr import is_audiosr_state_dict

                if is_audiosr_state_dict(structure.state_dict.keys()):
                    return Probe()      # an AudioSR checkpoint saved as pytorch_model.bin: its own spec claims it
            return Probe(kind=KIND_APOLLO, reason=tr("A .bin file is an Apollo model."))
        if structure is None or structure.error:
            return Probe(error=structure.error if structure else "")
        if structure.tolerant:
            return Probe(error=_refused_globals(structure) or tr("The checkpoint names code UVR does not know."))
        if structure.safe:
            obj = structure.obj
            if isinstance(obj, dict) and "model_name" in obj and "state_dict" in obj:
                return Probe(kind=KIND_APOLLO, reason=tr("The checkpoint names its model ({model_name}).").format(model_name=obj.get("model_name")),
                             probe={"model_name": obj.get("model_name")})
            if structure.state_dict is not None and hint == c.APOLLO_TYPE:
                return Probe(candidates=(KIND_APOLLO,), reason="", generic=True)
            return Probe()
        if "model_name" in structure.strings and "state_dict" in structure.strings:
            refused = _refused_globals(structure)
            if refused:
                return Probe(error=refused)
            return Probe(kind=KIND_APOLLO, reason=tr("The checkpoint names its model."), probe={"legacy_pickle": True})
        return Probe()

    def destination(self, paths, kind, probe):
        return paths.apollo_models_dir

    def default_params(self, kind, config_name):
        return {"config_yaml": config_name}

    def load(self, path, kind, params, metadata, paths, probe):
        from uvr6.inference.apollo_model_data import ApolloModelData
        from uvr6.inference.backends.apollo import load_apollo_model
        from uvr6.models import families as F

        extracted, _config = ApolloModelData.extract_model_params(metadata.apollo_config_path(params["config_yaml"]))
        if not extracted:
            raise ValueError(f"the Apollo config {params['config_yaml']} has no usable model section")
        model = load_apollo_model(path, extracted, "cpu")
        del model
        return F.APOLLO


class MedleyVoxSpec(ArchSpec):
    """MedleyVox: a Conv-TasNet voice separator saved as a .pth (an ema_pytorch
    wrapper or a bare state dict) with the repository's ``{target}.json`` as its config."""

    arch = c.MEDLEYVOX_TYPE
    label = "MedleyVox"
    extensions = (c.PTH,)
    kinds = (KindSpec(KIND_MEDLEYVOX, c.MEDLEYVOX_TYPE, CONFIG_MEDLEYVOX),)
    needs_settings = True

    def probe(self, path, suffix, structure, hint):
        if structure is None or structure.error:
            return Probe(error=structure.error if structure else "")
        if not structure.safe or structure.state_dict is None:
            return Probe()
        from uvr6.archs.medleyvox import EMA_PREFIX, ONLINE_PREFIX, is_medleyvox_state_dict

        keys = list(structure.state_dict.keys())
        if not is_medleyvox_state_dict(keys):
            return Probe()
        wrapped = any(k.startswith(EMA_PREFIX) for k in keys)
        online = any(k.startswith(ONLINE_PREFIX) for k in keys)
        text = (tr("A MedleyVox voice separator (Conv-TasNet on an STFT filterbank, an EMA training wrapper: the averaged "
                   "weights are used).") if wrapped
                else tr("A MedleyVox voice separator (Conv-TasNet on an STFT filterbank)."))
        return Probe(kind=KIND_MEDLEYVOX, reason=text, probe={"ema_wrapper": wrapped, "online_weights": online, "tensors": len(keys)})

    def destination(self, paths, kind, probe):
        return paths.medleyvox_models_dir

    def default_params(self, kind, config_name):
        return {"config_yaml": config_name}       # UVR5's key for a model's config file: a json here

    def load(self, path, kind, params, metadata, paths, probe):
        from uvr6.inference.backends.medleyvox import load_medleyvox_model
        from uvr6.inference.medleyvox_model_data import MedleyVoxModelData
        from uvr6.models import families as F

        args = MedleyVoxModelData.extract_model_args(metadata.medleyvox_config_path(params["config_yaml"]))
        if not args:
            raise ValueError(f"the MedleyVox config {params['config_yaml']} has no usable args section")
        model = load_medleyvox_model(path, args, "cpu")
        del model
        return F.MEDLEYVOX

    def friendly_error(self, kind, e):
        text = str(e)
        if "not supported" in text:
            return text
        if "size mismatch" in text or "Missing key" in text or "Unexpected key" in text:
            return tr_noop("The weights do not fit the network the json describes, so UVR could not build it.")
        return super().friendly_error(kind, e)


class UniverSRSpec(ArchSpec):
    """UniverSR: a flow matching audio upscaler saved as a training checkpoint
    (.pth, the weights under ``model_state_dict`` or bare) or a clean state dict (.bin, the Hugging
    Face ``pytorch_model.bin``), with the repository's ``config.yaml`` as its config."""

    arch = c.UNIVERSR_TYPE
    label = "UniverSR"
    extensions = (c.PTH, c.BIN_EXT)
    kinds = (KindSpec(KIND_UNIVERSR, c.UNIVERSR_TYPE, CONFIG_UNIVERSR),)
    needs_settings = True

    def probe(self, path, suffix, structure, hint):
        if structure is None or structure.error:
            return Probe(error=structure.error if structure else "")
        if not structure.safe or structure.state_dict is None:
            return Probe()
        from uvr6.archs.universr import is_universr_state_dict

        sd = structure.state_dict
        keys = list(sd.keys())
        if not is_universr_state_dict(keys):
            return Probe()
        training = sd is not structure.obj
        bins = int(sd["freq_pos_enc.pe"].shape[0])
        rates = int(sd["sr_embedder.weight"].shape[0])
        text = (tr("A UniverSR audio upscaler (a ConvNeXt flow matching U-Net, {bins} frequency bins, {rates} input rates, "
                   "a training checkpoint: the model weights are used).") if training
                else tr("A UniverSR audio upscaler (a ConvNeXt flow matching U-Net, {bins} frequency bins, {rates} input rates)."))
        text = text.format(bins=bins, rates=rates)
        return Probe(kind=KIND_UNIVERSR, reason=text,
                     probe={"training_checkpoint": training, "tensors": len(keys), "total_freq_bins": bins, "input_rates": rates})

    def destination(self, paths, kind, probe):
        return paths.universr_models_dir

    def default_params(self, kind, config_name):
        return {"config_yaml": config_name}

    def load(self, path, kind, params, metadata, paths, probe):
        from uvr6.inference.backends.universr import load_universr_model
        from uvr6.inference.universr_model_data import UniverSRModelData
        from uvr6.models import families as F

        config = UniverSRModelData.extract_model_config(metadata.universr_config_path(params["config_yaml"]))
        if not config:
            raise ValueError(f"the UniverSR config {params['config_yaml']} has no usable model and transform sections")
        model = load_universr_model(path, config, "cpu")
        del model
        return F.UNIVERSR

    def friendly_error(self, kind, e):
        text = str(e)
        if "does not take" in text or "no usable" in text:
            return text
        if "size mismatch" in text or "Missing key" in text or "Unexpected key" in text:
            return tr_noop("The weights do not fit the network the yaml describes, so UVR could not build it.")
        return super().friendly_error(kind, e)


class HistoricalDenoiserSpec(ArchSpec):
    """The historical recording denoiser: the two stage U-Net of Moliner and Valimaki
    as the author's PyTorch port saves it, a bare state dict (the release asset has no extension, UVR
    installs it as .pt). The weights say everything but the sample rate, which Model Settings asks
    (22.05 kHz for the published port) and the hash record keeps."""

    arch = c.HISTORICAL_DENOISER_TYPE
    label = "Historical Denoiser"
    extensions = (c.PT_EXT, c.PTH)
    kinds = (KindSpec(KIND_HISTORICAL_DENOISER, c.HISTORICAL_DENOISER_TYPE),)
    needs_settings = True

    def probe(self, path, suffix, structure, hint):
        if structure is None or structure.error:
            return Probe(error=structure.error if structure else "")
        if not structure.safe or structure.state_dict is None:
            return Probe()
        from uvr6.archs.historical_denoiser import describe_state_dict, is_denoiser_state_dict

        sd = structure.state_dict
        if not is_denoiser_state_dict(sd.keys()):
            return Probe()
        try:
            shape = describe_state_dict(sd)
        except ValueError as e:
            return Probe(error=str(e))
        text = tr("A two stage historical recording denoiser (depth {depth}, {num_stages} stages, "
                  "STFT {n_fft} / {hop_length}).").format(depth=shape.depth, num_stages=shape.num_stages,
                                                          n_fft=shape.n_fft, hop_length=shape.hop_length)
        return Probe(kind=KIND_HISTORICAL_DENOISER, reason=text,
                     probe={"depth": shape.depth, "num_tfc": shape.num_tfc, "num_stages": shape.num_stages,
                            "f_dim": shape.f_dim, "n_fft": shape.n_fft, "hop_length": shape.hop_length, "tensors": len(sd)})

    def destination(self, paths, kind, probe):
        return paths.historical_denoiser_models_dir

    def install_name(self, name, probe):
        # the author's release asset has no extension: UVR keeps it as .pt
        return name if name.lower().endswith((c.PT_EXT, c.PTH)) else name + c.PT_EXT

    def default_params(self, kind, config_name):
        from uvr6.inference.historical_denoiser_model_data import SAMPLE_RATE_KEY

        return {SAMPLE_RATE_KEY: 22050}

    def load(self, path, kind, params, metadata, paths, probe):
        from uvr6.inference.backends.historical_denoiser import load_denoiser_model
        from uvr6.models import families as F

        model = load_denoiser_model(path, "cpu")
        del model
        return F.HISTORICAL_DENOISER

    def friendly_error(self, kind, e):
        text = str(e)
        if "size mismatch" in text or "Missing key" in text or "Unexpected key" in text:
            return tr_noop("The weights do not fit the denoiser network they describe, so UVR could not build it.")
        return super().friendly_error(kind, e)


class AudioSRSpec(ArchSpec):
    """AudioSR: the latent diffusion upscaler's Lightning state dict as published
    (``pytorch_model.bin``, 6 GB, the inference tensors picked out by prefix at load time). The
    weights say everything: no config file, the record only names the published variant."""

    arch = c.AUDIOSR_TYPE
    label = "AudioSR"
    extensions = (c.BIN_EXT, c.CKPT)
    kinds = (KindSpec(KIND_AUDIOSR, c.AUDIOSR_TYPE),)
    needs_settings = True

    def probe(self, path, suffix, structure, hint):
        if structure is None or structure.error:
            return Probe(error=structure.error if structure else "")
        if not structure.safe or structure.state_dict is None:
            return Probe()
        from uvr6.archs.audiosr import inference_tensor_count, is_audiosr_state_dict

        sd = structure.state_dict
        if not is_audiosr_state_dict(sd.keys()):
            return Probe()
        tensors, params = inference_tensor_count(sd)
        text = tr("An AudioSR latent diffusion upscaler (a mel VAE, a UNet and a HiFi-GAN vocoder, {millions:.0f} M "
                  "inference parameters in {tensors} tensors of the {saved} saved).").format(
                      millions=params / 1e6, tensors=tensors, saved=len(sd))
        return Probe(kind=KIND_AUDIOSR, reason=text, probe={"inference_tensors": tensors, "inference_parameters": params,
                                                           "tensors": len(sd)})

    def destination(self, paths, kind, probe):
        return paths.audiosr_models_dir

    def default_params(self, kind, config_name):
        return {"audiosr_variant": "unknown"}

    def load(self, path, kind, params, metadata, paths, probe):
        from uvr6.inference.backends.audiosr import load_audiosr_model
        from uvr6.models import families as F

        model = load_audiosr_model(path, "cpu")
        del model
        return F.AUDIOSR

    def friendly_error(self, kind, e):
        text = str(e)
        if "not an AudioSR checkpoint" in text or "not supported" in text:
            return text
        if "size mismatch" in text or "Missing key" in text or "Unexpected key" in text:
            return tr_noop("The weights do not fit the AudioSR network they describe, so UVR could not build it.")
        return super().friendly_error(kind, e)


# --- the transcription models (the MIDI folder) ---------------------------------------------------------
# MuScriptor (Kyutai and Mirelo AI): a transformer over a mel spectrogram conditioner that writes note
# events. The published file is a safetensors state dict whose embedding and output layers are the
# first entries of a list ("emb.0", "linears.0"). The reference code's own module names them "emb"
# and "linear", so both spellings are read.
# the width of the three published models, and the word each is installed and shown under
MUSCRIPTOR_SIZES = {768: tr_noop("Small"), 1024: tr_noop("Medium"), 1536: tr_noop("Large")}
_MUSCRIPTOR_SIZE_WORDS = {768: tr_noop("small"), 1024: tr_noop("medium"), 1536: tr_noop("large")}
_MUSCRIPTOR_EMBEDDING = ("emb.0.weight", "emb.weight")
_MUSCRIPTOR_OUTPUT = ("linears.0.weight", "linear.weight")
_MUSCRIPTOR_NORM = "out_norm.weight"
_MUSCRIPTOR_ATTENTION = "transformer.layers.0.self_attn.in_proj_weight"
_MUSCRIPTOR_CONDITIONER = "condition_provider.conditioners.self_wav."
_MUSCRIPTOR_LAYER = re.compile(r"^transformer\.layers\.(\d+)\.")
# the names a download site gives every model file: one of these says nothing in a model list
GENERIC_MODEL_STEMS = ("model", "pytorch_model", "checkpoint", "weights")


def is_muscriptor_state_dict(keys: Iterable[str]) -> bool:
    """Whether the tensor names are a MuScriptor transcription model's: its embedding, its output
    layer, its last norm, a transformer layer and the audio conditioner, all of them. No separation
    network carries this set, so a Roformer or any other safetensors file is never read as one."""
    keys = set(keys)
    return (any(key in keys for key in _MUSCRIPTOR_EMBEDDING) and any(key in keys for key in _MUSCRIPTOR_OUTPUT)
            and _MUSCRIPTOR_NORM in keys and _MUSCRIPTOR_ATTENTION in keys
            and any(key.startswith(_MUSCRIPTOR_CONDITIONER) for key in keys))


def describe_muscriptor(shapes: dict) -> dict:
    """The sizes of a MuScriptor network from the shapes of its tensors (name to shape): the width,
    the number of transformer layers and the size of the event vocabulary. ValueError when a tensor
    that says one of them is missing or has another form."""
    try:
        dim = int(tuple(shapes[_MUSCRIPTOR_NORM])[0])
        output = tuple(shapes[next(key for key in _MUSCRIPTOR_OUTPUT if key in shapes)])
        card = int(output[0])
        if len(output) != 2 or int(output[1]) != dim:
            raise ValueError("the output layer does not have the network's width")
    except (KeyError, StopIteration, IndexError, TypeError) as e:
        raise ValueError("a tensor that sizes the network is missing") from e
    layers = {int(match.group(1)) for match in (_MUSCRIPTOR_LAYER.match(key) for key in shapes) if match}
    if not layers or layers != set(range(len(layers))):
        raise ValueError("the transformer layers are not all there")
    return {"dim": dim, "num_layers": len(layers), "card": card}


def read_muscriptor_file(path: str) -> dict | None:
    """``describe_muscriptor`` of a safetensors file, read from its header alone (no tensor is
    loaded). None when the file is not a MuScriptor model or cannot be read."""
    from uvr6.inference.checkpoint import read_safetensors_header

    try:
        header, _start = read_safetensors_header(path)
        shapes = {name: tuple(entry.get("shape") or ()) for name, entry in header.items()
                  if name != "__metadata__" and isinstance(entry, dict)}
        if not is_muscriptor_state_dict(shapes):
            return None
        return describe_muscriptor(shapes)
    except (OSError, ValueError):
        return None


def _muscriptor_record(sizes: dict) -> dict:
    """The record kept for an installed MuScriptor model: the network's name and its sizes."""
    from uvr6.models import families as F

    record = {F.MIDI_NETWORK_KEY: KIND_MUSCRIPTOR}
    for key in ("dim", "num_layers", "card"):
        if sizes.get(key):
            record[key] = int(sizes[key])
    return record


class MuScriptorSpec(ArchSpec):
    """MuScriptor: the music transcription network of the Audio to MIDI tool, a
    safetensors state dict as published (``model.safetensors``). The weights say everything: no
    config file, and the record only names the network and the sizes read from the tensor shapes.
    The file is never offered by the Download Center: the user brings it in with Install New Model."""

    arch = c.MIDI_TYPE
    label = "MIDI"
    extensions = (SAFETENSORS_EXT,)
    kinds = (KindSpec(KIND_MUSCRIPTOR, c.MIDI_TYPE),)
    needs_settings = True

    def probe(self, path, suffix, structure, hint):
        if structure is None or structure.error:
            return Probe(error=structure.error if structure else "")
        if not structure.safe or structure.state_dict is None:
            return Probe()
        sd = structure.state_dict
        if not is_muscriptor_state_dict(sd.keys()):
            return Probe()          # a Roformer or another network saved as safetensors: the MDX spec answers
        try:
            sizes = describe_muscriptor({key: tuple(value.shape) for key, value in sd.items()})
        except ValueError:
            return Probe(error=tr("The MuScriptor file does not hold the whole network, so it is not installed."))
        size = MUSCRIPTOR_SIZES.get(sizes["dim"])
        if size:
            text = tr("A MuScriptor music transcription model ({size}, {layers} layers).").format(
                size=tr(_MUSCRIPTOR_SIZE_WORDS[sizes["dim"]]), layers=sizes["num_layers"])
        else:
            text = tr("A MuScriptor music transcription model ({layers} layers).").format(layers=sizes["num_layers"])
        return Probe(kind=KIND_MUSCRIPTOR, reason=text, probe={**sizes, "size": size or "", "tensors": len(sd)})

    def known_probe(self, params):
        return {key: params[key] for key in ("dim", "num_layers", "card") if params.get(key)}

    def destination(self, paths, kind, probe):
        return paths.midi_models_dir

    def install_name(self, name, probe):
        # the folder lists .safetensors files, so the extension is kept in that spelling. A file under
        # the name every download site gives ("model.safetensors") is installed under the network's
        # name and size, which is what the model list shows
        low = name.lower()
        stem = name[:-len(SAFETENSORS_EXT)] if low.endswith(SAFETENSORS_EXT) else os.path.splitext(name)[0]
        if stem.lower() in GENERIC_MODEL_STEMS:
            try:
                size = MUSCRIPTOR_SIZES.get(int(probe.get("dim") or 0))
            except (TypeError, ValueError):
                size = None
            stem = f"{KIND_MUSCRIPTOR}_{size}" if size else KIND_MUSCRIPTOR
        return stem + SAFETENSORS_EXT

    def default_params(self, kind, config_name):
        return _muscriptor_record({})

    def probe_params(self, kind, probe):
        return _muscriptor_record(probe) if probe.get("dim") else None

    def load(self, path, kind, params, metadata, paths, probe):
        from uvr6.inference.backends.muscriptor import load_muscriptor_model
        from uvr6.models import families as F

        model = load_muscriptor_model(path, "cpu")
        del model
        return F.MUSCRIPTOR

    def friendly_error(self, kind, e):
        text = str(e)
        # "not a MuScriptor model" is the loader's own word for tensors whose shapes are not a network's
        if ("size mismatch" in text or "Missing key" in text or "Unexpected key" in text
                or "not a MuScriptor model" in text):
            return tr_noop("The weights do not fit the MuScriptor network they describe, so UVR could not build it.")
        return super().friendly_error(kind, e)


SPECS: dict[str, ArchSpec] = {}
KINDS: dict[str, KindSpec] = {}
KIND_ARCH: dict[str, str] = {}


def register_spec(spec: ArchSpec) -> ArchSpec:
    """Add an architecture (or replace its spec). Every table below follows."""
    SPECS[spec.arch] = spec
    for kind in spec.kinds:
        KINDS[kind.kind] = kind
        KIND_ARCH[kind.kind] = spec.arch
    _rebuild_tables()
    return spec


def _rebuild_tables() -> None:
    global ALL_EXTENSIONS, FILE_FILTER, ARCH_EXTENSIONS, YAML_KINDS
    ARCH_EXTENSIONS = {arch: spec.extensions for arch, spec in SPECS.items()}
    ALL_EXTENSIONS = tuple(sorted({ext for exts in ARCH_EXTENSIONS.values() for ext in exts}))
    FILE_FILTER = "Model files (" + " ".join(f"*{ext}" for ext in ALL_EXTENSIONS) + ");;All files (*)"
    YAML_KINDS = tuple(k.kind for k in KINDS.values() if k.config == CONFIG_MDX_C)


ARCH_EXTENSIONS: dict[str, tuple[str, ...]] = {}
ALL_EXTENSIONS: tuple[str, ...] = ()
FILE_FILTER = ""
YAML_KINDS: tuple[str, ...] = ()
for _spec in (VRSpec(), MDXSpec(), DemucsSpec(), ApolloSpec(), MedleyVoxSpec(), UniverSRSpec(), HistoricalDenoiserSpec(), AudioSRSpec(),
              MuScriptorSpec()):
    register_spec(_spec)
CKPT_STATE_DICT_KINDS = YAML_KINDS


def spec_of(arch: str) -> ArchSpec:
    try:
        return SPECS[arch]
    except KeyError:
        raise ValueError(f"unknown architecture {arch}") from None


def _complete_community_kinds() -> None:
    """Add the community kinds this module did not see when it was imported.

    The kinds are read once, in the body of ``MDXSpec``. The window imports this module on a
    worker thread (its warm up) while the variant catalog may be loading on another, and the
    catalog marks itself loaded before its modules are imported: a reader on the second thread
    gets the variants registered so far. A kind missed that way would have no config row in the
    Install Model window and would install without its yaml."""
    from uvr6.inference import variants as V

    missing = [kind for kind in V.community_kinds() if kind not in KINDS]
    if not missing:
        return
    MDXSpec.kinds = MDXSpec.kinds + tuple(KindSpec(kind, c.MDX_ARCH_TYPE, None if kind in CONFIG_INSIDE_KINDS else CONFIG_MDX_C)
                                          for kind in missing)
    MDXSpec.yaml_kinds = MDXSpec.yaml_kinds + tuple(kind for kind in missing if kind not in CONFIG_INSIDE_KINDS)
    register_spec(SPECS[c.MDX_ARCH_TYPE])


# the name the windows show for a kind whose stored name people would not look for. The stored name stays
# in every settings file, so a model installed by an earlier version keeps working.
KIND_SHOWN = {"BS-Roformer PhantomSplit": "SpatialFormer"}


def shown_kind(kind: str) -> str:
    """The name of a kind on screen."""
    return KIND_SHOWN.get(kind, kind)


def kind_of_shown(text: str) -> str:
    """The kind behind a name on screen (``shown_kind`` the other way)."""
    return next((kind for kind, shown in KIND_SHOWN.items() if shown == text), text)


def kind_needs_config(kind: str) -> str | None:
    """The config folder a kind's models refer to (None when the kind has no yaml config)."""
    spec = KINDS.get(kind)
    if spec is None and kind:
        _complete_community_kinds()          # a kind registered after this module was imported
        spec = KINDS.get(kind)
    return spec.config if spec else None


def config_folder(paths, which: str) -> Path:
    if which == CONFIG_MDX_C:
        return paths.mdx_c_config_dir
    if which == CONFIG_MEDLEYVOX:
        return paths.medleyvox_config_dir
    if which == CONFIG_UNIVERSR:
        return paths.universr_config_dir
    return paths.apollo_config_dir


# ======================================================================================================
# inspection
# ======================================================================================================
def inspect(path: str, metadata=None, arch_hint: str | None = None) -> Inspection:
    """What ``path`` is. ``metadata`` (MetadataTables) lets the hash tables answer first; ``arch_hint``
    is the workflow the user installed from (the MDX folder for Separation, Apollo for Audio Tools),
    a tie breaker only for a file whose contents allow more than one kind."""
    info = Inspection(path=str(path))
    if not os.path.isfile(path):
        info.error = tr("The file was not found.")
        return info
    from uvr6.inference import variants as V

    V.load_installed_packs()                 # a network pack's kind is offered from the first file
    _complete_community_kinds()
    info.size = os.path.getsize(path)
    bare = not Path(path).suffix
    suffix = _model_suffix(path)
    if suffix not in ALL_EXTENSIONS:
        info.error = tr("{suffix} is not a model file UVR can install.").format(suffix=suffix or tr("a file without an extension"))
        return info
    if not info.size:
        # an empty file (a copy cut short) is refused here, before the Model Settings are asked
        info.error = tr("The file could not be read.")
        return info
    info.hash = uvr_model_hash(path)
    archs = [spec for spec in SPECS.values() if suffix in spec.extensions]
    if bare:
        archs = [spec for spec in archs if spec.arch == c.HISTORICAL_DENOISER_TYPE]
    refused = scan_refusal(info.path)
    if refused:
        info.error = refused
        return info
    # the hash tables first: a known model is what the tables say, whatever its name
    if metadata is not None and info.hash:
        for spec in archs:
            if not spec.needs_settings:
                continue
            params = metadata.lookup(spec.arch, info.hash)
            if params:
                info.kind = spec.kind_from_params(params, info.path)
                info.known = True
                info.params = params
                info.probe = dict(spec.known_probe(params))
                info.reason = tr("UVR's model tables know this model.")
                return info
    structure = (read_structure(info.path)
                 if suffix in (c.CKPT, ".chpt", c.PTH, c.PT_EXT, c.TH_EXT, ".gz", c.BIN_EXT, SAFETENSORS_EXT) else None)
    if suffix == c.BIN_EXT and structure is not None and structure.error:
        structure = None
    if structure is not None and structure.error:
        info.error = (tr("{suffix} is not a model file UVR can install.").format(suffix=tr("a file without an extension"))
                      if bare else structure.error)
        return info
    answers = [(spec, spec.probe(info.path, suffix, structure, arch_hint)) for spec in archs]
    claims = [(spec, p) for spec, p in answers if p.claims]
    if any(p.kind for _spec, p in claims):
        claims = [(spec, p) for spec, p in claims if not p.generic]
    errors = [p.error for _spec, p in answers if p.error]
    if not claims:
        if bare and not errors:
            info.error = tr("{suffix} is not a model file UVR can install.").format(suffix=tr("a file without an extension"))
            return info
        info.error = errors[0] if errors else tr("The checkpoint holds nothing UVR recognizes as a model.")
        return info
    sure = [(spec, p) for spec, p in claims if p.kind]
    if len(sure) == 1 and len(claims) == 1:
        spec, p = sure[0]
        info.kind, info.reason, info.probe = p.kind, p.reason, dict(p.probe)
        return info
    # more than one reading: the user chooses between every kind offered
    candidates: list[str] = []
    for _spec, p in claims:
        for k in ((p.kind,) if p.kind else p.candidates):
            if k not in candidates:
                candidates.append(k)
    reasons = [p.reason for _spec, p in claims if p.reason]
    info.candidates = tuple(candidates)
    info.reason = reasons[0] if reasons else tr("UVR could not tell what this checkpoint is.")
    for _spec, p in claims:
        info.probe.update(p.probe)
    if len(candidates) == 1:
        info.kind, info.candidates = candidates[0], ()
    return info


# ======================================================================================================
# the installed models
# ======================================================================================================
def _copy_writable(source, dest) -> None:
    """``shutil.copy2`` without the source's read-only flag: with the flag kept, a failed install
    could not remove the copy on Windows."""
    import stat

    shutil.copy2(source, dest)
    try:
        os.chmod(dest, os.stat(dest).st_mode | stat.S_IWRITE)
    except OSError as e:
        log.debug("could not make %s writable: %s", dest, e)


def check_existing(registry: ModelRegistry, arch: str, source_path: str, source_hash: str | None,
                   target_name: str) -> Existing:
    """By hash first, by name second (UVR5 knew only the name). The name is compared without case,
    as Windows and macOS do: "Model.ckpt" beside an installed "model.ckpt" is a collision with a
    choice, not a plan that stops with "already exists". The hash goes first, so a
    file named like model A that is byte for byte model B is "installed" as B, not offered a
    numbered duplicate of B."""
    if source_hash:
        for model in registry.models(arch):
            if registry.hash_of(model.path) == source_hash:
                return Existing("installed", model, alias_of(registry, model))
    wanted = target_name.casefold()
    for model in registry.models(arch):
        if model.path.name.casefold() == wanted:
            return Existing("collision", model, alias_of(registry, model))
    return Existing("new")


def alias_of(registry: ModelRegistry, model: ModelFile) -> str:
    """The user's alias of an installed model ("" when its name is its own)."""
    return model.display_name if model.display_name != model.model_name and registry.is_user_alias(model.arch, model.model_name) else ""


def numbered_name(folder: Path, name: str) -> str:
    """"name (2).ckpt" and on: a free file name beside a collision."""
    stem, ext = os.path.splitext(name)
    if ext == ".gz" and stem.endswith(".th"):
        stem, ext = stem[:-3], ".th.gz"
    n = 2
    while (folder / f"{stem} ({n}){ext}").exists():
        n += 1
    return f"{stem} ({n}){ext}"


def target_folder(paths, arch: str, kind: str = "", probe: dict | None = None) -> Path:
    return spec_of(arch).destination(paths, kind or spec_of(arch).kinds[0].kind, probe or {})


def demucs_companions(path: str) -> list[str]:
    """The .th files a Demucs v3/v4 yaml names, beside it (installed with it)."""
    bag = _read_bag(path) if path.lower().endswith(c.YAML) else None
    if not bag:
        return []
    return [_find_signature(os.path.dirname(path), sig) for sig in bag]


def demucs_target_folder(paths, path: str) -> Path:
    """A v3/v4 yaml (and its .th files) goes to the repo folder, a single file model to Demucs_Models."""
    return paths.demucs_newer_repo_dir if path.lower().endswith(c.YAML) else paths.demucs_models_dir


def probe_file(arch: str, source: str, hint: str | None = None) -> dict:
    """The architecture's probe of a file (what ``inspect`` would carry), for a caller without one."""
    return dict(_probe_of(arch, source, hint).probe)


def _probe_of(arch: str, source: str, hint: str | None = None) -> "Probe":
    """The architecture's whole answer about a file: its probe and, when it refuses the file, why."""
    spec = spec_of(arch)
    suffix = _model_suffix(source)
    structure = read_structure(source) if suffix in (c.CKPT, ".chpt", c.PTH, c.PT_EXT, c.TH_EXT, ".gz", c.BIN_EXT, SAFETENSORS_EXT) else None
    if suffix == c.BIN_EXT and structure is not None and structure.error:
        structure = None
    return spec.probe(source, suffix, structure, hint)


def install_name(arch: str, name: str, probe: dict | None = None) -> str:
    """The file name a model is installed under (a .chpt as .ckpt, a Demucs package .ckpt as .th)."""
    return spec_of(arch).install_name(name, probe or {})


# ======================================================================================================
# configs
# ======================================================================================================
def check_config(kind: str, config_path: str) -> str:
    """"" when ``config_path`` can be the config of a ``kind`` model, else why not (one line)."""
    which = kind_needs_config(kind)
    if which is None:
        return tr("This kind of model has no config.")
    if not os.path.isfile(config_path):
        return tr("The config file was not found.")
    import yaml
    from uvr6.models.metadata import _YAML_LOADER

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.load(f, Loader=_YAML_LOADER)      # the loader the configs are read with (tuples)
    except (OSError, ValueError, yaml.YAMLError) as e:
        return tr("The config could not be read ({error}).").format(error=type(e).__name__)
    if not isinstance(data, dict):
        return tr("The config is not a yaml mapping.")
    from uvr6.models.metadata import config_problem

    absurd = config_problem(data)        # numbers no model has: refused before a network is built from them
    if absurd:
        return absurd
    if which == CONFIG_MEDLEYVOX:
        # the repository's {target}.json: an argparse namespace under "args"
        args = data.get("args") if isinstance(data.get("args"), dict) else None
        if not args or "architecture" not in args:
            return tr("The config is not a MedleyVox json (no args.architecture).")
        if str(args.get("architecture")) != "conv_tasnet_stft" or str(args.get("mixture_consistency") or "") != "mixture_consistency":
            return tr("The MedleyVox config describes a network UVR does not run (only conv_tasnet_stft with mixture consistency).")
        return ""
    if which == CONFIG_UNIVERSR:
        from uvr6.archs.universr import check_config as universr_check_config

        return universr_check_config(data)
    from uvr6.models import msrkit

    data = msrkit.translate_if_msrkit(data)       # an MSRKit yaml is read as MSST's schema everywhere
    model = data.get("model")
    if isinstance(model, str):
        model = data.get(model)                   # MSST's HTDemucs: "model: htdemucs" and an htdemucs section
    if not hasattr(model, "keys") or not model:
        model = data.get("kwargs") if hasattr(data.get("kwargs"), "keys") else model      # Bandit v2
    if not hasattr(model, "keys") or not model:
        return tr("The config has no model section.")
    if which == CONFIG_APOLLO:
        from uvr6.inference.apollo_model_data import PARAM_KEYS

        if any(model.get(key) is None for key in PARAM_KEYS):
            return tr("The config's model section is not an Apollo one.")
        return ""
    if not hasattr(data.get("audio"), "keys"):
        return tr("The config has no audio section.")
    training = data.get("training")
    if not hasattr(training, "keys") or not (training.get("instruments") or training.get("target_instrument")):
        return tr("The config names no stems (it has no training.instruments).")
    spec = KINDS[kind]
    if any(key in model for key in spec.config_rejects):
        return tr("The config is for another Roformer, not {kind}.").format(kind=kind)
    if kind in (KIND_MDX23C, KIND_SCNET) and ("freqs_per_bands" in model or "num_bands" in model):
        # MDX23C and SCNet have no marker of their own, so a Roformer's config is refused by the
        # Roformer keys it carries, before a loader fails on it
        return tr("The config is for a Roformer model, not {kind}.").format(kind=kind)
    if spec.config_marker and spec.config_marker not in model:
        return tr("The config is not a {kind} config (no {config_marker}).").format(kind=kind, config_marker=spec.config_marker)
    return ""


def _config_model_section(config_path) -> dict | None:
    """The model section of a yaml as the loaders read it (MSRKit translated), None when unreadable."""
    import yaml
    from uvr6.models import msrkit
    from uvr6.models.metadata import _YAML_LOADER

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.load(f, Loader=_YAML_LOADER)
    except (OSError, ValueError, yaml.YAMLError):
        return None
    if not isinstance(data, dict):
        return None
    model = msrkit.translate_if_msrkit(data).get("model")
    return model if hasattr(model, "keys") else None


def config_mismatch(kind: str, config_path) -> str:
    """"" unless the yaml at ``config_path`` is plainly another kind's config: a BS-Roformer yaml
    (``freqs_per_bands``) for a Mel-Band Roformer, a Mel-Band yaml (``num_bands``) for a BS-Roformer,
    a Roformer yaml for an MDX23C or SCNet. The message names the file, so a model paired with the
    wrong yaml (a Model Settings choice, a same-named config in UVR's folder) is told as that, never as
    a network UVR does not know (17 December 2026, becruily's Mel-Band instrumental). Only these
    markers are read: a config that is merely unusual is left to the loader."""
    spec = KINDS.get(kind)
    if spec is None or spec.config != CONFIG_MDX_C or not config_path:
        return ""
    model = _config_model_section(config_path)
    if model is None:
        return ""
    name = os.path.basename(str(config_path))
    if kind == KIND_MEL_ROFORMER and "freqs_per_bands" in model:
        other = KIND_BS_ROFORMER
    elif kind == KIND_BS_ROFORMER and "num_bands" in model and "freqs_per_bands" not in model:
        other = KIND_MEL_ROFORMER
    elif kind in (KIND_MDX23C, KIND_SCNET) and ("freqs_per_bands" in model or "num_bands" in model):
        other = "Roformer"
    else:
        return ""
    return tr('The config "{name}" is a {other} config, so it does not fit this {kind} model. '
              'Choose the yaml that came with the model, or the right Model Type.').format(name=name, other=other, kind=kind)


def _identical_to_one_before(file: Path, kept: list[Path]) -> bool:
    return any(_same_file(file, other) for other in kept)


def config_candidates(source: str, kind: str) -> list[ConfigCandidate]:
    """The yaml files beside the model that could be its config, the surest first. One is ``sure``
    when it is named after the model or it is the only compatible yaml there."""
    which = kind_needs_config(kind)
    if which is None:
        return []
    folder = Path(source).parent
    stem = Path(source).stem.lower()
    found: list[ConfigCandidate] = []
    if not folder.is_dir():
        return found
    suffixes = (c.JSON,) if which == CONFIG_MEDLEYVOX else (c.YAML, ".yml")
    # the longer names first: among byte identical copies (becruily ships config.yaml and
    # config_instrumental_becruily.yaml, the same file) the more specific name is the one kept,
    # so it is imported under a name no other model's config.yaml takes
    files = sorted((f for f in folder.iterdir() if f.suffix.lower() in suffixes and f.is_file()),
                   key=lambda f: (-len(f.stem), f.name))
    kept: list[Path] = []
    for file in files:
        if check_config(kind, str(file)):
            continue
        if _identical_to_one_before(file, kept):
            continue                # the same yaml under another name is one choice, not two
        kept.append(file)
        name = file.stem.lower()
        named = name == stem or name in (f"{stem}_config", f"config_{stem}", f"{stem}.config") or (
            len(stem) >= 6 and (name.startswith(stem) or stem.startswith(name)))
        # the reason is compared below and translated where it is shown (the Install Model window)
        found.append(ConfigCandidate(str(file), tr_noop("named like the model") if named else tr_noop("a compatible yaml beside it"), named))
    found.sort(key=lambda cand: (not cand.sure, cand.path))
    if len(found) == 1:
        found[0].sure = True
        found[0].reason = found[0].reason if "named" in found[0].reason else tr_noop("the one compatible yaml beside it")
    elif sum(1 for cand in found if cand.sure) > 1:
        for cand in found:
            cand.sure = False
    return found


def resolved_config(kind: str, params: dict | None, metadata) -> str:
    """The config file in UVR's folders the model's settings name, "" when none resolves."""
    which = kind_needs_config(kind)
    if which is None or not params or not params.get("config_yaml"):
        return ""
    if which == CONFIG_MDX_C:
        path = metadata.mdx_c_config_path(params["config_yaml"])
    elif which == CONFIG_MEDLEYVOX:
        path = metadata.medleyvox_config_path(params["config_yaml"])
    elif which == CONFIG_UNIVERSR:
        path = metadata.universr_config_path(params["config_yaml"])
    else:
        path = metadata.apollo_config_path(params["config_yaml"])
    return str(path) if Path(path).is_file() else ""


def plan_config(kind: str, config_source: str | None, params: dict | None, metadata, paths) -> ConfigPlan:
    """What to do about the config: nothing when the settings name one UVR has, else import the
    given yaml (reusing an identical copy, numbering a different file under the same name)."""
    which = kind_needs_config(kind)
    if which is None:
        return ConfigPlan()
    folder = config_folder(paths, which)
    if not config_source:
        have = resolved_config(kind, params, metadata)
        if have:
            return ConfigPlan(name=os.path.basename(have), folder=folder)
        if params is None:
            # the settings are not known yet (the resolver answers during validation, which checks
            # that the config it names is there)
            return ConfigPlan(folder=folder, action="deferred")
        wanted = params.get("config_yaml") or ""
        return ConfigPlan(folder=folder, error=(tr('The model needs its config "{wanted}", which UVR does not have.').format(wanted=wanted)
                                                if wanted
                                                else tr("The model needs its yaml config. Choose it beside the model, or use the Choose Config button.")))
    problem = check_config(kind, config_source)
    if problem:
        return ConfigPlan(folder=folder, error=problem)
    name = os.path.basename(config_source)
    if name.lower().endswith(".yml"):
        name = name[:-4] + c.YAML
    existing = folder / name
    if existing.is_file():
        if _same_file(existing, config_source):
            return ConfigPlan(name=name, source=config_source, action="reuse", folder=folder)
        return ConfigPlan(name=numbered_name(folder, name), source=config_source, action="import_numbered", folder=folder)
    if which == CONFIG_MDX_C and (paths.bundled_mdx_c_config_dir / name).is_file():
        if _same_file(paths.bundled_mdx_c_config_dir / name, config_source):
            return ConfigPlan(name=name, source=config_source, action="reuse", folder=folder)
        return ConfigPlan(name=numbered_name(folder, name), source=config_source, action="import_numbered", folder=folder)
    return ConfigPlan(name=name, source=config_source, action="import", folder=folder)


def _same_file(a, b) -> bool:
    """Byte identical (the whole file, these are small; the model hash covers the big ones)."""
    try:
        if os.path.getsize(a) != os.path.getsize(b):
            return False
        with open(a, "rb") as fa, open(b, "rb") as fb:
            while True:
                x, y = fa.read(1 << 20), fb.read(1 << 20)
                if x != y:
                    return False
                if not x:
                    return True
    except OSError:
        return False


# ======================================================================================================
# validation (the real loaders, on the CPU)
# ======================================================================================================
def _brought_config_stands(kind: str, params: dict, known: dict, metadata) -> bool:
    """A model the tables know, installed from its file with the yaml it came with, while UVR has no copy of
    the config the tables name (that one comes with the Download Center's download). Nothing but the config's
    file name differs from the tables, and without the yaml that was brought there is no config at all: it
    stands. Otherwise the name would be dropped by the known model rule in ``validate``, and the install
    of a good model would end in "The model needs its config ..., which UVR does not have"."""
    if kind_needs_config(kind) is None:
        return False
    if {k: v for k, v in params.items() if k != "config_yaml"} != {k: v for k, v in known.items() if k != "config_yaml"}:
        return False
    return bool(resolved_config(kind, params, metadata)) and not resolved_config(kind, known, metadata)


def validate(arch: str, kind: str, path: str, model_hash: str | None, metadata, paths,
             params_resolver: Callable[[str, str, str], dict | None] | None = None,
             load: bool = True, probe: dict | None = None, params: dict | None = None) -> ValidationResult:
    """Resolve the model's settings as a run would and load the network once on the CPU.

    ``params_resolver(arch, hash, path)`` is asked for the settings of a model the tables do not
    know (the Model Settings dialog in the window); it may write an override
    the way the dialog does, which is reported so a failed install can remove it again. ``params``
    given outright are used (and written as the override) without asking."""
    spec = spec_of(arch)
    override_written = False
    if spec.needs_settings:
        if not model_hash:
            return ValidationResult(False, tr("The file could not be read."))
        had_override = metadata.has_override(arch, model_hash)
        known = metadata._table_entry(arch, model_hash) if hasattr(metadata, "_table_entry") else None
        if params is not None and known is not None and params != known and not _brought_config_stands(kind, params, known, metadata):
            # a model UVR's tables know keeps the tables' settings: an install that brings its own
            # (a model card, a script) could otherwise rewrite a known model's settings, and the hash
            # covers only the end of the file. Changing them stays the Change Model
            # Defaults window's job.
            log.warning("install of a known model (%s %s): the settings it brought were not used", arch, model_hash)
            params = None
        if params is None:
            params = metadata.lookup(arch, model_hash)
        if params is None:
            if params_resolver is None:
                return ValidationResult(False, tr("UVR does not know this model's settings and nothing supplied them."))
            params = params_resolver(arch, model_hash, path)
            if not params:
                return ValidationResult(False, tr("The model's settings were not set, so it was not installed."))
        stored = metadata.lookup(arch, model_hash)
        if stored != params:
            metadata.save_override(arch, model_hash, params)
            override_written = not had_override
        elif metadata.has_override(arch, model_hash) and not had_override:
            override_written = True
        if kind_needs_config(kind) and not resolved_config(kind, params, metadata):
            wanted = params.get("config_yaml") or ""
            return ValidationResult(False, (tr('The model needs its config "{wanted}", which UVR does not have.').format(wanted=wanted)
                                            if wanted else tr("The model needs its yaml config.")),
                                    params=params, override_written=override_written)
    if spec.needs_settings and kind_needs_config(kind):
        # the config's numbers size the network: checked before anything is built from them
        from uvr6.models.metadata import config_file_problem

        config_path = resolved_config(kind, params, metadata)
        absurd = config_file_problem(config_path) if config_path else ""
        if absurd:
            return ValidationResult(False, absurd, params=params, override_written=override_written)
        # the network the settings name (their model type) must fit the yaml: a Mel-Band checkpoint
        # paired with a BS-Roformer yaml is refused here, naming the yaml, before the loader reports
        # options its network "does not have". Settings without a model type (UVR5's is_roformer
        # entries) let the yaml decide the network, so they cannot mismatch it
        if arch == c.MDX_ARCH_TYPE and params and params.get("model_type") and config_path:
            mismatch = config_mismatch(spec.kind_from_params(params, path), config_path)
            if mismatch:
                log.warning("model validation refused %s: %s", path, mismatch)
                return ValidationResult(False, mismatch, params=params, override_written=override_written)
    if not load:
        return ValidationResult(True, params=params, override_written=override_written, family=_family_of(arch, kind, params))
    try:
        family = spec.load(path, kind, params, metadata, paths, probe or {})
    except Exception as e:  # noqa: BLE001 (any loader failure means the model is not installable)
        detail = "".join(traceback.format_exception(e)).rstrip("\n")
        log.error("model validation failed for %s\n%s", path, detail)
        return ValidationResult(False, spec.friendly_error(kind, e), detail, params, override_written=override_written)
    return ValidationResult(True, params=params, family=family, override_written=override_written)


def _family_of(arch: str, kind: str, params: dict | None) -> str:
    from uvr6.models import families as F

    if arch == c.MDX_ARCH_TYPE:
        return F.mdx_family(params, None, None).name if params else kind
    return F.resolve_family(arch, params, name="").name


# ======================================================================================================
# the transaction
# ======================================================================================================
def plan_install(source: str, arch: str, kind: str, registry: ModelRegistry, metadata, paths, *,
                 target_name: str | None = None, probe: dict | None = None, config_source: str | None = None,
                 params: dict | None = None) -> InstallPlan:
    """Where everything goes and what is already there, decided before anything is written."""
    spec = spec_of(arch)
    probe = probe or {}
    name = spec.install_name(target_name or os.path.basename(source), probe)
    folder = spec.destination(paths, kind, probe)
    plan = InstallPlan(arch, kind, folder, folder / name)
    if plan.final.exists():
        plan.error = tr('"{name}" already exists in the model folder.').format(name=name)
        return plan
    plan.error = spec.check_name(name, probe)
    if plan.error:
        return plan
    for sig, extra in spec.companions(source, probe):
        if not os.path.isfile(extra):
            plan.error = tr('The model names "{sig}" ({file}), which is not beside it.').format(sig=sig, file=os.path.basename(extra))
            return plan
        existing = spec.existing_companion(folder, sig)
        if existing is None:
            plan.companions.append(CompanionPlan(extra, sig, spec.companion_dest(folder, sig, extra), "copy"))
        elif uvr_model_hash(existing) == uvr_model_hash(extra) and os.path.getsize(existing) == os.path.getsize(extra):
            plan.companions.append(CompanionPlan(extra, sig, existing, "reuse"))
            plan.notes.append(tr('"{name}" is already there and identical, it is used as it is.').format(name=existing.name))
        else:
            new_sig = spec.renamed_signature(folder, sig)
            plan.companions.append(CompanionPlan(extra, sig, folder / f"{new_sig}{c.TH_EXT}", "copy_renamed", new_sig))
            plan.rewrite[sig] = new_sig
            plan.notes.append(tr('A different "{name}" is already there: this one is installed as "{new_sig}.th" and the model '
                                 'refers to it by that name.').format(name=existing.name, new_sig=new_sig))
    if spec.needs_settings and kind_needs_config(kind):
        if params is None and metadata is not None:
            digest = uvr_model_hash(source)
            params = metadata.lookup(arch, digest) if digest else None
        plan.config = plan_config(kind, config_source, params, metadata, paths)
        if plan.config.error:
            plan.error = plan.config.error
            return plan
        if plan.config.action == "reuse":
            plan.notes.append(tr('The config "{name}" is already in UVR\'s folder and identical.').format(name=plan.config.name))
        elif plan.config.action == "import_numbered":
            plan.notes.append(tr('A different config named "{source}" is already in UVR\'s folder: this one is imported as '
                                 '"{name}".').format(source=os.path.basename(plan.config.source), name=plan.config.name))
        elif plan.config.action == "import":
            plan.notes.append(tr('The config "{name}" is imported into UVR\'s folder.').format(name=plan.config.name))
    return plan


def install(source: str, arch: str, kind: str, registry: ModelRegistry, metadata, paths, *, move: bool = False,
            target_name: str | None = None,
            params_resolver: Callable[[str, str, str], dict | None] | None = None,
            load: bool = True, progress: Callable[[str], None] | None = None,
            probe: dict | None = None, config_source: str | None = None, params: dict | None = None) -> InstallResult:
    """Stage, validate, place. The source is only ever read until the install succeeded; Move
    deletes it then. A failure leaves the model folders as they were and the source where it was.

    ``probe`` is the inspection's probe of the file (what form a Demucs file is), ``config_source``
    the yaml to import for a config driven kind, ``params`` settings decided already."""
    say = progress or (lambda _text: None)
    source = str(source)
    if not os.path.isfile(source):
        return InstallResult(False, reason=tr("The file was not found."))
    spec = spec_of(arch)
    refused = scan_refusal(source)
    if refused:
        return InstallResult(False, reason=refused, kind=kind, arch=arch, hash=uvr_model_hash(source))
    if probe:
        probe = dict(probe)
    else:
        # the architecture's own reading of the file: a refusal it states is a refusal here too
        answer = _probe_of(arch, source)
        if answer.error and not answer.claims:
            return InstallResult(False, reason=answer.error, kind=kind, arch=arch, hash=uvr_model_hash(source))
        probe = dict(answer.probe)
    plan = plan_install(source, arch, kind, registry, metadata, paths, target_name=target_name, probe=probe,
                        config_source=config_source, params=params)
    if plan.error:
        return InstallResult(False, reason=plan.error, kind=kind, arch=arch, hash=uvr_model_hash(source))
    folder, final = plan.folder, plan.final
    folder.mkdir(parents=True, exist_ok=True)
    staged = folder / f".{final.name}{STAGING_SUFFIX}"
    digest = uvr_model_hash(source)
    if params is None and spec.needs_settings and digest:
        # settings the file itself decides (a MuScriptor model): used when nothing is on file for it
        read = spec.probe_params(kind, probe)
        if read and metadata.lookup(arch, digest) is None:
            params = read
    placed: list[Path] = []           # files this install put under their final names (taken back on failure)
    staged_files: list[Path] = []     # temporary files (taken back on failure)
    override_written = False
    mapper_before: tuple[Path, bytes | None] | None = None     # the name mapper as it was
    config_placed: Path | None = None
    previous_override: bytes | None = None
    if spec.needs_settings and digest and metadata.has_override(arch, digest):
        try:
            previous_override = metadata.override_path(arch, digest).read_bytes()
        except OSError:
            previous_override = None
    try:
        say(tr("Copying..."))
        if plan.rewrite:
            spec.rewrite_source(source, staged, plan.rewrite)
        elif spec.convert_source(source, staged, probe):
            # the stored file is not the source byte for byte, so it has a hash of its own. What the
            # tables know about the published file goes with it as its settings
            source_digest, digest = digest, uvr_model_hash(staged)
            if params is None and spec.needs_settings and source_digest:
                params = metadata.lookup(arch, source_digest)
            if spec.needs_settings and digest and metadata.has_override(arch, digest):
                try:
                    previous_override = metadata.override_path(arch, digest).read_bytes()
                except OSError:
                    previous_override = None
        else:
            _copy_writable(source, staged)
        staged_files.append(staged)
        pending: list[tuple[Path, Path]] = []
        for comp in plan.companions:
            if comp.action == "reuse":
                continue
            tmp = folder / f".{comp.dest.name}{STAGING_SUFFIX}"
            _copy_writable(comp.source, tmp)
            staged_files.append(tmp)
            pending.append((tmp, comp.dest))
        # the config, under its final name (the loader reads it by name)
        if plan.config is not None and plan.config.action in ("import", "import_numbered"):
            plan.config.folder.mkdir(parents=True, exist_ok=True)
            config_tmp = plan.config.folder / f".{plan.config.name}{STAGING_SUFFIX}"
            _copy_writable(plan.config.source, config_tmp)
            staged_files.append(config_tmp)
            config_placed = plan.config.folder / plan.config.name
            os.replace(config_tmp, config_placed)
            staged_files.remove(config_tmp)
            placed.append(config_placed)
        if plan.config is not None and plan.config.name:
            if params is None and spec.needs_settings and digest:
                params = metadata.lookup(arch, digest)
            if params is None:
                params = spec.default_params(kind, plan.config.name)
            elif params.get("config_yaml") != plan.config.name:
                params = dict(params, config_yaml=plan.config.name)
            if (config_source and arch == c.MDX_ARCH_TYPE and params.get("model_type") and kind in MDXSpec.yaml_kinds
                    and spec.kind_from_params(params, source) != kind
                    and (not digest or getattr(metadata, "_table_entry", lambda *_: None)(arch, digest) is None)):
                # settings saved earlier for a model the tables do not know (a Model Settings window),
                # installed now with the yaml and the type chosen here: the choice made now is the network
                params = {k: v for k, v in params.items() if k != "variant"}
                params.update(model_type=kind, is_roformer="Roformer" in kind)
        say(tr("Checking the model..."))
        if spec.validate_in_place(source):
            # the loader reads the model by its final name next to its companions: place them now,
            # under the final names, and take them back on a failure
            for tmp, dest in pending:
                os.replace(tmp, dest)
                staged_files.remove(tmp)
                placed.append(dest)
            pending = []
            os.replace(staged, final)
            staged_files.remove(staged)
            placed.append(final)
            check_path = str(final)
        else:
            check_path = str(staged)
        result = validate(arch, kind, check_path, digest, metadata, paths, params_resolver, load=load, probe=probe, params=params)
        override_written = result.override_written
        if not result.ok:
            raise _Rejected(result)
        if check_path != str(final):
            os.replace(staged, final)
            staged_files.remove(staged)
            placed.append(final)
            for tmp, dest in pending:
                os.replace(tmp, dest)
                staged_files.remove(tmp)
                placed.append(dest)
        registry.hash_cache.forget(final)
        notes = list(plan.notes)
        mapper_file = getattr(paths, "demucs_name_mapper_json", None) if arch == c.DEMUCS_ARCH_TYPE else None
        if mapper_file is not None:
            mapper_file = Path(mapper_file)
            mapper_before = (mapper_file, mapper_file.read_bytes() if mapper_file.is_file() else None)
        notes += spec.after_install(registry, paths, final, kind, probe)
        registry.reload_name_mappers()
        registry.refresh()
        model = next((m for m in registry.models(arch) if m.path == final), None)
        if model is None:
            # placed, loaded, and still not listed: that is not an install
            raise _Rejected(ValidationResult(False, tr("The model loaded but UVR does not list it from that folder, so it was not installed.")))
        config_path = str(plan.config.folder / plan.config.name) if plan.config and plan.config.name else ""
        installed = InstallResult(True, str(final), digest, kind, arch, model.model_name, params=result.params,
                                  family=result.family, notes=notes, config_path=config_path)
    except _Rejected as rejected:
        _rollback(staged_files, placed, arch, digest, metadata, override_written, previous_override)
        _restore_mapper(mapper_before, registry)
        return InstallResult(False, reason=rejected.result.reason, detail=rejected.result.detail, kind=kind, arch=arch,
                             hash=digest)
    except Exception as e:  # noqa: BLE001 (any failure leaves the folder as it was)
        detail = "".join(traceback.format_exception(e)).rstrip("\n")
        log.error("install failed for %s\n%s", source, detail)
        _rollback(staged_files, placed, arch, digest, metadata, override_written, previous_override)
        _restore_mapper(mapper_before, registry)
        return InstallResult(False, reason=f"The install failed ({type(e).__name__}). Nothing was changed.", detail=detail,
                             kind=kind, arch=arch, hash=digest)
    # The install is complete: the model is in place, checked and listed. Only here does Move delete
    # the source, as the very last step and outside the rollback above: deleted any earlier, a later
    # failure would roll the installed file back and leave no copy at all. Nothing after this point
    # can undo the install, so a failure here only leaves the source where it was.
    if move:
        try:
            # the source and every companion whose copy is in place or whose identical twin was
            # confirmed at the destination: nothing else is ever deleted
            installed.moved = _remove_source(source)
            for comp in plan.companions:
                if comp.action == "reuse" or comp.dest in placed:
                    _remove_source(comp.source)
        except Exception as e:  # noqa: BLE001 (the model is installed either way)
            log.warning("installed, but the source could not be removed: %s", e)
    try:
        say(tr("Installed."))
    except Exception as e:  # noqa: BLE001 (a progress line never undoes an install)
        log.debug("the progress callback failed after the install: %s", e)
    return installed


def _remove_source(path: str) -> bool:
    try:
        os.remove(path)
        return True
    except OSError as e:
        log.warning("installed, but the source could not be removed: %s", e)
        return False


class _Rejected(Exception):
    def __init__(self, result: ValidationResult):
        super().__init__(result.reason)
        self.result = result


def _restore_mapper(before, registry) -> None:
    """Put the Demucs name mapper back as it was before a failed install, so a model that was
    placed, listed in the mapper, then refused does not keep its entry."""
    if before is None:
        return
    path, data = before
    try:
        if data is None:
            if path.is_file():
                path.unlink()
        elif not path.is_file() or path.read_bytes() != data:
            path.write_bytes(data)
    except OSError as e:
        log.warning("could not restore %s after a failed install: %s", path, e)
        return
    try:
        registry.reload_name_mappers()
    except Exception:  # noqa: BLE001 (the files are back, the list follows on the next refresh)
        pass


def _rollback(staged_files: list[Path], placed: list[Path], arch: str, digest: str | None, metadata,
              override_written: bool, previous_override: bytes | None = None) -> None:
    """Take back what this install wrote: its temporary files, the files it placed under final
    names, and the settings override it wrote (an override that was there before is put back as
    it was). Nothing else that was there before is touched."""
    for path in list(staged_files) + list(placed):
        if path.exists():
            try:
                if not os.access(path, os.W_OK):     # a read-only copy
                    import stat

                    os.chmod(path, os.stat(path).st_mode | stat.S_IWRITE)
                path.unlink()
            except OSError as e:
                log.warning("could not remove %s after a failed install: %s", path, e)
    if not digest or not spec_of(arch).needs_settings:
        return
    try:
        override = metadata.override_path(arch, digest)
        if previous_override is not None:
            override.write_bytes(previous_override)
        elif override_written and override.is_file():
            override.unlink()
    except OSError:
        pass


# ======================================================================================================
# aliases
# ======================================================================================================
# the placeholders and the action rows at the bottom of every model list: a model shown as "Install
# Model" or "Manage Models" would run that action when picked, never the model
RESERVED_NAMES = (c.CHOOSE_MODEL, c.NO_MODEL, c.INSTALL_NEW_MODEL, c.CHANGE_A_MODEL_DEFAULT, c.MANAGE_MODELS,
                  c.OPEN_MODELS_FOLDER, c.DOWNLOAD_MORE)


def capitalize_words(text: str) -> str:
    """UVR5 capitalize_words: each word's first letter up, a word in capitals left alone."""
    def fix(word: str) -> str:
        if word.isupper() and any(ch.isalpha() for ch in word):
            return word
        return word[:1].upper() + word[1:]
    return " ".join(fix(w) for w in text.strip().split(" "))


def normalize_alias(text: str) -> str:
    return capitalize_words(re.sub(r"\s+", " ", text.strip()))


def alias_limit(arch: str) -> int:
    return spec_of(arch).alias_limit if arch in SPECS else 25


def has_alias(arch: str) -> bool:
    return spec_of(arch).has_alias if arch in SPECS else False


def validate_alias(registry: ModelRegistry, arch: str, model_name: str, alias: str) -> str:
    """"" when ``alias`` may be set on that model, else the reason it may not (one line)."""
    alias = normalize_alias(alias)
    if not alias:
        return tr("Type an alias first.")
    spec = spec_of(arch)
    if not spec.has_alias:
        return tr("{label} models keep their own names.").format(label=spec.label)
    if not re.fullmatch(spec.alias_pattern, alias):
        return tr("An alias uses letters, digits, spaces and hyphens, up to {alias_limit} characters.").format(alias_limit=spec.alias_limit)
    if alias in RESERVED_NAMES:
        return tr("That name is reserved.")
    for model in registry.models(arch):
        if model.model_name == model_name:
            continue
        if alias in (model.display_name, model.model_name, model.basename):
            return tr('"{alias}" is already the name of another model.').format(alias=alias)
    # the name UVR's name mapper gives another file, installed or not: the saved settings would name
    # that file, which is not this model (and usually not on disk)
    if arch == c.MDX_ARCH_TYPE:
        for file_name, display in (getattr(registry, "mdx_name_mapper", None) or {}).items():
            if display == alias and file_name != model_name:
                return tr('"{alias}" is already the name of another model.').format(alias=alias)
    return ""


class AliasManager:
    """Set, change and remove aliases, keeping every reference to the model valid."""

    def __init__(self, registry: ModelRegistry, settings=None, presets=None):
        self.registry = registry
        self.settings = settings
        self.presets = presets

    def current(self, arch: str, model_name: str) -> str:
        return self.registry.user_alias(arch, model_name)

    def set(self, arch: str, model_name: str, alias: str) -> tuple[bool, str]:
        """Give the model ``alias``. Returns (ok, message)."""
        alias = normalize_alias(alias)
        problem = validate_alias(self.registry, arch, model_name, alias)
        if problem:
            return False, problem
        model = self.registry.find(arch, model_name)
        if model is None or not model.exists:
            return False, tr("The model is missing or unavailable.")
        old_display = model.display_name
        if old_display == alias:
            return True, tr("That is already the model's alias.")
        try:
            self.registry.set_alias(arch, model_name, alias)
        except OSError as e:
            # its .uvralias file marked read only, or the models folder not writable: reported
            # to the caller, which says so
            log.warning("could not write the alias of %s: %s", model_name, e)
            return False, tr("The alias could not be saved: {error}").format(error=e.strerror or e)
        self._references_renamed(arch, old_display, alias)
        return True, tr('"{model_name}" is now shown as "{alias}".').format(model_name=model_name, alias=alias)

    def remove(self, arch: str, model_name: str) -> tuple[bool, str]:
        """Back to the model's own name (or the bundled mapper's name for it)."""
        model = self.registry.find(arch, model_name)
        if model is None:
            return False, tr("The model is missing or unavailable.")
        if not self.registry.is_user_alias(arch, model_name):
            return False, tr("This model has no alias.")
        old_display = model.display_name
        try:
            self.registry.remove_alias(arch, model_name)
        except OSError as e:
            log.warning("could not remove the alias of %s: %s", model_name, e)
            return False, tr("The alias could not be saved: {error}").format(error=e.strerror or e)
        after = self.registry.find(arch, model_name)
        new_display = after.display_name if after else model_name
        self._references_renamed(arch, old_display, new_display)
        return True, tr('The alias was removed. The model is shown as "{new_display}" again.').format(new_display=new_display)

    def _references_renamed(self, arch: str, old: str, new: str) -> dict[str, int]:
        """Every place that holds the display name follows it: the live settings, the presets on
        disk, the saved ensembles. Favorites hold the file name and never change."""
        counts = {"settings": 0, "presets": 0, "ensembles": 0}
        if old == new:
            return counts
        if self.settings is not None:
            counts["settings"] = rename_in_settings(self.settings, arch, old, new)
        if self.presets is not None:
            counts["presets"] = self.presets.rename_model_in_presets(arch, old, new)
            tag_old = f"{arch}{c.ENSEMBLE_PARTITION}{old}"
            tag_new = f"{arch}{c.ENSEMBLE_PARTITION}{new}"
            counts["ensembles"] = self.presets.rename_model_in_ensembles(tag_old, tag_new)
        return counts


# the settings keys that hold a model's bare display name, per architecture (the main pickers)
MODEL_KEYS_BY_ARCH = {
    c.VR_ARCH_TYPE: ("vr_model",),
    c.MDX_ARCH_TYPE: ("mdx_net_model",),
    c.DEMUCS_ARCH_TYPE: ("demucs_model",),
    c.APOLLO_TYPE: ("apollo_model",),
    c.MEDLEYVOX_TYPE: ("medleyvox_model",),
    c.UNIVERSR_TYPE: ("universr_model",),
    c.AUDIOSR_TYPE: ("audiosr_model",),
    c.HISTORICAL_DENOISER_TYPE: ("historical_denoiser_model",),
    c.MIDI_TYPE: ("midi_model",),
}
# the keys that hold an "<arch>: <display>" tag of a model of any architecture (the secondary
# models, the Demucs pre process model, the vocal splitter)
TAG_KEYS = tuple(f"{prefix}_{slot}_secondary_model" for prefix in ("vr", "mdx", "demucs")
                 for slot in ("voc_inst", "other", "bass", "drums")) + ("demucs_pre_proc_model", "set_vocal_splitter")


def rename_in_settings(settings, arch: str, old: str, new: str) -> int:
    """The live settings (a Settings or any mapping with get/set): every key of the architecture
    that holds ``old`` now holds ``new``; the tag keys likewise. Returns how many changed."""
    changed = 0
    tag_old = f"{arch}{c.ENSEMBLE_PARTITION}{old}"
    tag_new = f"{arch}{c.ENSEMBLE_PARTITION}{new}"
    for key in MODEL_KEYS_BY_ARCH.get(arch, ()):
        if _get(settings, key) == old:
            _set(settings, key, new)
            changed += 1
    for key in TAG_KEYS:
        value = _get(settings, key)
        if value == tag_old:
            _set(settings, key, tag_new)
            changed += 1
    return changed


def _get(settings, key: str):
    getter = getattr(settings, "get", None)
    if callable(getter):
        try:
            return getter(key)
        except TypeError:
            return getter(key, None)
    return getattr(settings, key, None)


def _set(settings, key: str, value) -> None:
    setter = getattr(settings, "set", None)
    if callable(setter):
        setter(key, value)
    elif isinstance(settings, dict):
        settings[key] = value
    else:
        setattr(settings, key, value)


__all__ = ["Inspection", "Existing", "ValidationResult", "InstallResult", "InstallPlan", "ConfigPlan", "ConfigCandidate",
           "CompanionPlan", "Structure", "ArchSpec", "KindSpec", "Probe", "SPECS", "KINDS", "register_spec", "spec_of",
           "AliasManager", "inspect", "read_structure", "scan_torch_file", "check_existing", "install", "plan_install",
           "validate", "validate_alias", "normalize_alias", "numbered_name", "target_folder", "install_name",
           "check_config", "config_mismatch", "config_candidates", "probe_file", "plan_config", "resolved_config", "kind_needs_config", "config_folder",
           "alias_limit", "has_alias", "FILE_FILTER", "ARCH_EXTENSIONS", "ARCH_LABELS", "KIND_ARCH", "YAML_KINDS",
           "MODEL_KEYS_BY_ARCH", "rename_in_settings", "KIND_VR", "KIND_VR6", "KIND_MDX_NET", "KIND_MDX_NET_CKPT", "KIND_MDX23C",
           "KIND_BS_ROFORMER", "KIND_MEL_ROFORMER", "KIND_SCNET", "KIND_BANDIT", "KIND_BANDIT_2", "KIND_DEMUCS",
           "KIND_APOLLO", "KIND_MEDLEYVOX", "KIND_UNIVERSR", "KIND_HISTORICAL_DENOISER", "KIND_AUDIOSR", "KIND_MUSCRIPTOR", "CONFIG_MDX_C", "CONFIG_APOLLO", "CONFIG_MEDLEYVOX",
           "CONFIG_UNIVERSR", "SAFE_GLOBAL_MODULES",
           "MUSCRIPTOR_SIZES", "is_muscriptor_state_dict", "describe_muscriptor", "read_muscriptor_file",
           "is_safe_global"]
