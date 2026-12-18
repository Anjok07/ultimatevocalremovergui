"""torch.load for model files.

torch 2.6 made weights_only=True the default, which breaks every UVR model
file that is not a bare state dict (Demucs packages, Lightning checkpoints,
Apollo model confs). UVR5 answered that with a full unpickle of every file,
and a pickle can name any callable of the running program and call it, so a
model file made by a stranger could run code on the user's machine.

A file is therefore read in this order, and nothing in it ever runs:

1. the checks that need no unpickling (``refuse_before_loading``): a file torch
   would run instead of read (a TorchScript archive, which ``torch.load`` hands
   to ``torch.jit.load`` whatever unpickler it was given, and the tar format of
   torch before 0.1.10, which it unpacks into a temporary folder) is refused,
   and so is an archive that declares far more data than the file holds.
2. the restricted load (``load_tensors_only``): the pickle is read with an
   unpickler that resolves an exact list of plain data globals (the ones the
   safe mode of torch allows, the tensor and storage rebuilders, containers)
   and replaces every other global by an inert placeholder. Training
   checkpoints (MSST saves the model under ``state`` next to the optimizer and
   the scheduler, Lightning under ``state_dict``) pickle classes inference has
   no use for: the tensors come out, the classes are left out. What a pickle may
   CALL is checked too (``_call_problem``): a resolved name called with
   arguments of the file's choosing could ask for any amount of memory.
3. a Demucs package goes through ``load_demucs_package``, the same restricted
   load with the Demucs classes resolved to the Demucs code in UVR6.

The safe mode of torch (``weights_only=True``) is not used. It
refuses unknown names, but it calls every name it knows with whatever arguments
the file gives (``bytearray(10**11)``, ``torch.FloatTensor(10**10)``), and the
restricted load reads the same files to the same tensors.

The full unpickle is never a fall back. It is taken only when a caller
passes ``allow_full_unpickle=True`` (nothing in UVR does), and every time it is
taken it is recorded in ``FULL_UNPICKLE_LOG``. A file that cannot be read
without it raises ``UnsafeModelFile``.

The restricted unpickler is the gate. The installer's scan of a file's opcodes
(``uvr6.models.installer``) only explains to the user what a file names.
"""
from __future__ import annotations

import collections
import functools
import gzip
import importlib
import io
import logging
import os
import pickle
import tarfile
import threading
import types
import warnings
import zipfile

import torch

from uvr6.translate import tr_noop

log = logging.getLogger(__name__)

# --- what a model file may name ---------------------------------------------------------------------
# The libraries whose names a model file commonly carries (an activation function, an omegaconf
# node, an argparse namespace). A name from them that is not on the exact lists below is left out
# by the loaders like any other. This list only words the installer's explanation: such a name is
# an ordinary leftover of training, a name from anywhere else is reported as unknown code.
SAFE_GLOBAL_MODULES = ("torch", "collections", "numpy", "argparse", "omegaconf", "_codecs", "builtins",
                       "uvr6.archs.demucs", "demucs")

# single globals outside torch's own list that are plain data. Official HTDemucs packages store
# their segment length as a Fraction.
SAFE_GLOBALS = {("fractions", "Fraction")}

# names inside the libraries above that run code or read files when a pickle calls them. A file
# that names one of them is reported by the installer's scan like a file that names an unknown module.
_UNSAFE_BUILTINS = {"eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "delattr", "input",
                    "breakpoint", "globals", "locals", "vars", "exit", "quit", "help", "execfile", "apply"}
_UNSAFE_MODULES = ("torch.hub", "torch.utils.cpp_extension", "torch.utils.model_zoo", "torch.utils.bottleneck",
                   "torch.utils.collect_env", "torch.utils.benchmark", "torch.jit", "torch.package", "torch.distributed",
                   "torch.multiprocessing", "torch.onnx", "torch._dynamo", "torch._inductor", "torch.testing",
                   "torch.serialization", "torch._ops", "torch.classes",
                   "numpy.testing", "numpy.f2py", "numpy.distutils", "numpy.ctypeslib", "numpy.lib.npyio",
                   "numpy.lib._npyio_impl", "numpy.lib._datasource")
_UNSAFE_NAMES = {"load", "save", "loads", "fromfile", "loadtxt", "genfromtxt", "memmap", "DataSource", "system",
                 "popen", "run", "call", "check_output", "Popen", "load_library", "compile"}

# the globals the restricted load resolves for real, beside the ones torch's weights_only mode
# allows: plain containers and scalars, the tensor and storage rebuilders. Exact names, data only.
# ``builtins.range`` is not among them: no model file needs it, and ``list(range(10**10))`` in a
# checkpoint of a few hundred bytes would ask for all the memory of the machine.
_CORE_ALLOWED = {
    "collections.OrderedDict", "collections.Counter", "collections.defaultdict", "builtins.dict", "builtins.list",
    "builtins.tuple", "builtins.set", "builtins.frozenset", "builtins.bytearray", "builtins.bytes", "builtins.complex",
    "builtins.slice", "builtins.int", "builtins.float", "builtins.str", "builtins.bool", "_codecs.encode",
    "torch._utils._rebuild_tensor", "torch._utils._rebuild_tensor_v2", "torch._utils._rebuild_parameter",
    "torch._utils._rebuild_parameter_with_state", "torch._utils._rebuild_sparse_tensor", "torch._utils._rebuild_qtensor",
    "torch._utils._rebuild_meta_tensor_no_storage", "torch._utils._rebuild_device_tensor_from_numpy",
    "torch._utils._rebuild_device_tensor_from_cpu_tensor", "torch.Size", "torch.device", "torch.storage.TypedStorage",
    "torch.storage.UntypedStorage", "torch.serialization._get_layout",
}
_TORCH_DTYPES = {"float32", "float16", "float64", "bfloat16", "int64", "int32", "int16", "int8", "uint8", "bool",
                 "complex64", "complex128"}


@functools.lru_cache(maxsize=1)
def _allowed_globals() -> dict:
    """The globals torch's weights_only mode allows (tensor classes, storages, dtypes, rebuilders),
    read from torch once. An older or newer torch without the helper gives the core list alone."""
    try:
        from torch import _weights_only_unpickler as wou

        allowed = dict(wou._get_allowed_globals())
        try:
            allowed.update(wou._get_user_allowed_globals())
        except Exception:
            pass
        return allowed
    except Exception:  # pragma: no cover (an older or newer torch without the helper)
        return {}


def _plain_name(name: str) -> bool:
    """A global's name that is one attribute of its module. Protocol 4 lets a pickle write a dotted
    path, and Python then walks it from the module: ``os.getcwd`` under ``torch.serialization`` is
    the ``os`` module's function. No file UVR loads needs that, so a dotted name is never resolved."""
    return bool(name) and "." not in name


def _is_data_global(module: str, name: str) -> bool:
    """Whether the restricted load resolves this global for real (exact names, plain data)."""
    if not _plain_name(name):
        return False
    full = f"{module}.{name}"
    if full in _allowed_globals() or full in _CORE_ALLOWED or (module, name) in SAFE_GLOBALS:
        return True
    return module == "torch" and (name.endswith("Storage") or name in _TORCH_DTYPES)


def _in_modules(module: str, bases) -> bool:
    return any(module == base or module.startswith(base + ".") for base in bases)


def is_safe_global(module: str, name: str | None = None) -> bool:
    """Whether one of UVR's loaders resolves this global for real: an exact (module, name) pair of
    the lists above or of the Demucs loader's. Without ``name`` the answer is only whether the
    module belongs to a library a model file commonly names (``SAFE_GLOBAL_MODULES``)."""
    if module == "__builtin__":            # Python 2 pickles name the builtins this way
        module = "builtins"
    if name is None:
        return _in_modules(module, SAFE_GLOBAL_MODULES)
    if _is_data_global(module, name):
        return True
    if not _plain_name(name):
        return False
    return f"{module}.{name}" in _DEMUCS_DATA or (demucs_original_module(module), name) in DEMUCS_PACKAGE_CLASSES


def is_harmless_global(module: str, name: str) -> bool:
    """For the installer's explanation only (the loaders never ask): a global that is resolved
    (``is_safe_global``), or an ordinary name of a library model files carry, which the loaders
    leave out without the file being suspect. A dotted path, a private double underscore name, a
    name that runs code or reads files, and anything from another module are not."""
    if module == "__builtin__":
        module = "builtins"
    if is_safe_global(module, name):
        return True
    if not _plain_name(name) or name.startswith("__") or not _in_modules(module, SAFE_GLOBAL_MODULES):
        return False
    if _in_modules(module, _UNSAFE_MODULES):
        return False
    if module == "builtins":
        return name not in _UNSAFE_BUILTINS
    return name not in _UNSAFE_NAMES


# --- the record of full unpickles and the refusal ------------------------------------------------------
# Every load that took the full unpickle route, as (path, reason). Nothing in UVR asks for that
# route, so the list stays empty: it is here so a test, a log or a support session can prove it.
FULL_UNPICKLE_LOG: list[tuple[str, str]] = []
_FULL_UNPICKLE_LOG_LIMIT = 500

UNSAFE_MODEL_MESSAGE = ("This model file needs to run code to load, which UVR does not allow for files it cannot "
                        "verify. Models from the Download Center and files that hold only weights load normally.")


def record_full_unpickle(path, reason: str) -> None:
    if len(FULL_UNPICKLE_LOG) < _FULL_UNPICKLE_LOG_LIMIT:
        FULL_UNPICKLE_LOG.append((str(path), reason))
    log.warning("%s was loaded with a full unpickle (%s)", os.path.basename(str(path)), reason)


class UnsafeModelFile(RuntimeError):
    """A model file that cannot be read without running what it names. ``file_name`` is the file,
    ``wanted`` the globals it names that UVR does not resolve (``module.name`` strings)."""

    def __init__(self, path, wanted=(), detail: str = "", kind: str = ""):
        self.path = str(path)
        self.file_name = os.path.basename(self.path)
        self.wanted = tuple(dict.fromkeys(str(w) for w in wanted))
        self.detail = detail
        self.kind = kind                    # TORCHSCRIPT or OLD_TAR for a file refused before loading
        text = f"{UNSAFE_MODEL_MESSAGE} File: {self.file_name}."
        if kind and detail:
            text += f" {detail}"
        if self.wanted:
            shown = ", ".join(self.wanted[:6]) + (" ..." if len(self.wanted) > 6 else "")
            text += f" It names: {shown}."
        super().__init__(text)


class AbsurdModelFile(ValueError):
    """A model file that declares far more data than it holds (an archive or a gzip stream that
    expands a thousand times, tensors laid over one another). It is not opened."""


# --- what is refused before anything is unpickled ------------------------------------------------------
TORCHSCRIPT = "torchscript"
OLD_TAR = "tar"
CODE_ARCHIVE_TEXT = {
    TORCHSCRIPT: tr_noop("The file is a TorchScript program (code that runs when it is loaded), not a model's weights."),
    OLD_TAR: tr_noop("The file is in the tar format of torch before 2017, which is unpacked on the disk to be read. UVR does not read it."),
}


def code_archive_reason(path_or_file) -> str:
    """``TORCHSCRIPT`` or ``OLD_TAR`` for a file ``torch.load`` would not read through the
    unpickler it is given, "" for any other file. Nothing of the file is executed to tell.

    ``torch.load`` looks at a zip archive's records first, and one with a ``constants.pkl`` goes
    straight to ``torch.jit.load``: the unpickler UVR hands over is never asked, and a scripted
    module's ``__setstate__`` runs while it loads (it can write a file anywhere the user can).
    The records are read with torch's own archive reader, so this sees the archive exactly as
    ``torch.load`` would. A file that opens as a tar archive takes torch's route for files saved
    before 0.1.10, which extracts members into a temporary folder: no model UVR runs is one."""
    own = isinstance(path_or_file, (str, os.PathLike))
    f = open(path_or_file, "rb") if own else path_or_file
    try:
        start = f.tell()
        try:
            head = f.read(4)
            f.seek(start)
            if head == b"PK\x03\x04":
                try:
                    records = list(torch._C.PyTorchFileReader(f).get_all_records())
                except Exception:  # noqa: BLE001 (not an archive torch can open: torch.load says so itself)
                    records = []
                try:
                    f.seek(start)
                    with zipfile.ZipFile(f) as archive:      # Python's reading of the same directory, as a second opinion
                        records += archive.namelist()
                except Exception:  # noqa: BLE001
                    pass
                if any(name == "constants.pkl" or name.endswith("/constants.pkl") for name in records):
                    return TORCHSCRIPT
                return ""
            try:
                tarfile.open(fileobj=f, mode="r:", format=tarfile.PAX_FORMAT).close()
                return OLD_TAR
            except (tarfile.TarError, OSError, ValueError, EOFError):
                return ""
        finally:
            f.seek(start)
    finally:
        if own:
            f.close()


# A torch archive stores its records uncompressed, so what it declares is what the file weighs.
# An archive may declare four times its own size, or 64 MB for a small file, and never more than
# 64 GB (the largest model UVR runs, an AudioSR checkpoint, is about 6 GB).
ARCHIVE_MAX_RATIO = 4
ARCHIVE_SMALL_FILE_BYTES = 64 * 1024 * 1024
ARCHIVE_MAX_BYTES = 64 * 1024 ** 3
# A gzip stream (a Demucs v1 file) of float weights shrinks by about a tenth. It may expand twenty
# times, or to 64 MB for a small file, and never past 16 GB.
GZIP_MAX_RATIO = 20
GZIP_SMALL_FILE_BYTES = 64 * 1024 * 1024
GZIP_MAX_BYTES = 16 * 1024 ** 3


def _megabytes(count: int) -> str:
    return f"{count / (1024 * 1024):,.0f} MB"


def archive_limit(size: int) -> int:
    """The most data a torch file of ``size`` bytes may declare."""
    return min(max(ARCHIVE_MAX_RATIO * int(size), ARCHIVE_SMALL_FILE_BYTES), ARCHIVE_MAX_BYTES)


def archive_size_problem(path) -> str:
    """Why a zip archive is not opened ("" when it may be): the data its directory declares is far
    more than the file holds. A record deflated a thousand times makes a tensor of 300 MB out of a
    file of 300 KB, and the size is the file's choice."""
    try:
        if not zipfile.is_zipfile(path):
            return ""
        with zipfile.ZipFile(path) as archive:
            declared = sum(info.file_size for info in archive.infolist())
        size = os.path.getsize(path)
    except Exception:  # noqa: BLE001 (not a readable archive: the loader reports it)
        return ""
    allowed = archive_limit(size)
    if declared > allowed:
        return (f"The file declares {_megabytes(declared)} of data in {_megabytes(size)}. "
                "A model file is never packed that way, so UVR did not open it.")
    return ""


def gzip_limit(compressed_size: int) -> int:
    """The most a gzip model file of ``compressed_size`` bytes may expand to."""
    return min(max(GZIP_MAX_RATIO * int(compressed_size), GZIP_SMALL_FILE_BYTES), GZIP_MAX_BYTES)


class _CappedStream:
    """A gzip stream that stops once it has given more than ``limit`` bytes. Reads go through in
    pieces, so one read of a size the file itself named cannot expand the whole stream first."""

    PIECE = 8 * 1024 * 1024

    def __init__(self, stream, limit: int):
        self._stream = stream
        self._limit = int(limit)

    def _check(self) -> None:
        if self._stream.tell() > self._limit:
            raise AbsurdModelFile(f"The file expands to more than {_megabytes(self._limit)}. "
                                  "A model file is never packed that way, so UVR did not open it.")

    def read(self, size=-1):
        if size is None or size < 0:
            size = self._limit + 1
        parts = []
        while size > 0:
            piece = self._stream.read(min(size, self.PIECE))
            if not piece:
                break
            parts.append(piece)
            size -= len(piece)
            self._check()
        return b"".join(parts)

    def readinto(self, buffer):
        view = memoryview(buffer).cast("B")
        data = self.read(len(view))
        view[:len(data)] = data
        return len(data)

    def readline(self, *args):
        line = self._stream.readline(*args)
        self._check()
        return line

    def fileno(self):
        # torch reads a file that has a descriptor straight from the descriptor. The descriptor of a
        # gzip stream is the packed file: the tensors must come through read(), as torch does for a
        # GzipFile itself (which it knows by its module, and this wrapper is not of that module)
        raise io.UnsupportedOperation("read through read(), never by the descriptor")

    def __getattr__(self, name):          # seek, tell, seekable, close and the rest are the stream's
        return getattr(self._stream, name)


def refuse_before_loading(path_or_file) -> None:
    """Raise for a file that is not unpickled at all: one torch would run instead of read
    (``UnsafeModelFile``), an archive that declares far more than it holds (``AbsurdModelFile``)."""
    reason = code_archive_reason(path_or_file)
    if reason:
        name = path_or_file if isinstance(path_or_file, (str, os.PathLike)) else getattr(path_or_file, "name", "the file")
        raise UnsafeModelFile(name, detail=CODE_ARCHIVE_TEXT[reason], kind=reason)
    if isinstance(path_or_file, (str, os.PathLike)):
        problem = archive_size_problem(path_or_file)
        if problem:
            raise AbsurdModelFile(problem)


# --- what a pickle may call ----------------------------------------------------------------------------
# Resolving a name is half of the gate. REDUCE (and NEWOBJ, OBJ, INST) call what was resolved with
# arguments the file chooses, and plain data types are allocators when asked the right way:
# ``bytearray(10**11)``, ``list(range(10**10))``, ``torch.FloatTensor(10**10)``, a tensor laid over
# a storage it does not fit (torch grows the storage). A model file never does any of that: it
# builds empty containers, copies of containers that are already in the pickle, scalars, and
# tensors over the storages it brought. Everything else is refused before the call.
_COPIED = (list, tuple, set, frozenset, dict, bytes, bytearray, str, collections.OrderedDict, collections.Counter,
           collections.defaultdict, torch.Size)
_SCALAR_ARGUMENTS = (int, float, bool, complex, str, bytes, type(None))
_CONTAINER_TYPES = (list, tuple, set, frozenset, dict, collections.OrderedDict, collections.Counter, torch.Size)
_SCALAR_TYPES = (int, float, bool, complex, str, slice, torch.device)
_TENSOR_REBUILDERS = ("_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_tensor_v3", "_rebuild_qtensor")


def _whole_numbers(values) -> bool:
    return type(values) in (tuple, list, torch.Size) and all(type(v) is int and v >= 0 for v in values)


def _fits_storage(storage, offset, size, stride, dtype=None) -> bool:
    """Whether a tensor of this size and stride lies inside ``storage``. ``Tensor.set_`` grows a
    storage that is too small, by as much as the size asks for."""
    if isinstance(storage, torch.storage.TypedStorage):
        held = storage._size()
    elif isinstance(storage, torch.UntypedStorage):
        held = storage.nbytes() // max(1, torch._utils._element_size(dtype) if isinstance(dtype, torch.dtype) else 1)
    else:
        return False
    if type(offset) is not int or offset < 0 or not _whole_numbers(size) or not _whole_numbers(stride) or len(size) != len(stride):
        return False
    if any(n == 0 for n in size):
        return True
    return offset + sum((n - 1) * step for n, step in zip(size, stride)) + 1 <= held


def _one_of(func, types) -> bool:
    return any(func is t for t in types)          # identity: == on a tensor or an array compares elements


def _call_problem(func, args, kwargs=None) -> str:
    """Why the unpickler does not make this call, "" when it may."""
    if isinstance(func, type) and issubclass(func, InertObject):
        return ""                                   # a placeholder takes anything and does nothing
    if isinstance(func, InertObject):
        return ""
    if type(args) is not tuple:
        return "with arguments that are not a plain tuple"
    if kwargs:
        return "with named arguments"
    if _one_of(func, _CONTAINER_TYPES):
        if len(args) == 0 or (len(args) == 1 and type(args[0]) in _COPIED):
            return ""
        return "with something other than a container the file holds"
    if func is collections.defaultdict:
        if len(args) <= 2 and (not args or args[0] is None or callable(args[0])) and (len(args) < 2 or type(args[1]) in _COPIED):
            return ""
        return "with something other than a container the file holds"
    if _one_of(func, (bytes, bytearray)):
        if len(args) == 0 or (len(args) == 1 and type(args[0]) in (bytes, bytearray, list, tuple)):
            return ""
        if len(args) in (2, 3) and all(type(a) is str for a in args):
            return ""
        return "with a size instead of the bytes"
    module, name = getattr(func, "__module__", "") or "", getattr(func, "__name__", "") or ""
    if _one_of(func, _SCALAR_TYPES) or (module, name) in (("fractions", "Fraction"), ("numpy", "dtype")):
        if len(args) <= 3 and all(type(a) in _SCALAR_ARGUMENTS for a in args):
            return ""
        return "with arguments that are not plain values"
    if module == "torch._utils" and name in _TENSOR_REBUILDERS:
        if len(args) >= 4 and _fits_storage(args[0], args[1], args[2], args[3], args[6] if name == "_rebuild_tensor_v3" and len(args) > 6 else None):
            return ""
        return "for a tensor that does not lie inside its storage"
    if module == "torch._tensor" and name == "_rebuild_from_type_v2":
        if len(args) != 4:
            return "with the wrong number of arguments"
        return _call_problem(args[0], args[2])      # it calls its first argument with its third
    if module.startswith("numpy") and name == "_reconstruct":
        if len(args) == 3 and type(args[1]) is tuple and args[1] == (0,):
            return ""
        return "for an array of a size the file names"
    if isinstance(func, type):
        # a storage, a tensor class, a Demucs network: a file refers to these, it never builds them
        return "which is a class a model file refers to and never builds"
    return ""


def _check_call(func, args, kwargs=None) -> None:
    why = _call_problem(func, args, kwargs)
    if why:
        name = f"{getattr(func, '__module__', '?')}.{getattr(func, '__name__', type(func).__name__)}"
        raise pickle.UnpicklingError(f"the file calls {name} {why}")


# --- the restricted unpickler --------------------------------------------------------------------------
class InertObject:
    """Stands in for a pickled object of a class UVR does not load (an optimizer, a scheduler, a
    training callback). It takes any constructor arguments and any state, accepts the items and
    appends a pickle may send to a container it stood in for, and does nothing."""

    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.items = {}
        self.list = []

    def __setstate__(self, state):
        self.state = state

    def __setitem__(self, key, value):
        self.items[key] = value

    def append(self, value):
        self.list.append(value)

    def extend(self, values):
        self.list.extend(values)

    def __call__(self, *args, **kwargs):
        return self

    def __repr__(self) -> str:
        return f"<{type(self).__module__}.{type(self).__name__} placeholder>"


_LOCAL = threading.local()      # the globals the load running on this thread left out


def _left_out() -> list:
    names = getattr(_LOCAL, "left_out", None)
    if names is None:
        names = _LOCAL.left_out = []
    return names


def _placeholder(module: str, name: str):
    full = f"{module}.{name}"
    names = _left_out()
    if full not in names:
        names.append(full)
    return type(name, (InertObject,), {"__module__": module})


class _RestrictedUnpickler(pickle._Unpickler):
    """The gate. A pickle reaches the program only through the globals it names, so this class
    resolves an exact list of plain data globals and gives an inert placeholder for every other
    name: nothing a file names is imported or called.

    It is Python's own unpickler in its Python form (the one torch's weights_only mode is built on
    too), because the C form offers no way to guard the BUILD instruction, which sets attributes
    on the object under it: aimed at a resolved class or function, it would let a file overwrite a
    method of ``torch.Tensor`` for the rest of the session. A pickle is the small index of a model
    file (the tensors lie beside it), so the cost of the Python form is negligible."""

    def resolve(self, module: str, name: str):
        """The real object for an allowed global, None for anything else."""
        if not _is_data_global(module, name):
            return None
        allowed = _allowed_globals()
        full = f"{module}.{name}"
        if full in allowed:
            return allowed[full]
        return getattr(importlib.import_module(module), name)

    def find_class(self, module, name):
        if module == "__builtin__":            # Python 2 pickles name the builtins this way
            module = "builtins"
        found = self.resolve(str(module), str(name))
        return found if found is not None else _placeholder(str(module), str(name))

    def _guarded_build(self):
        target = self.stack[-2] if len(self.stack) >= 2 else None
        if isinstance(target, (type, types.FunctionType, types.BuiltinFunctionType, types.MethodType, types.ModuleType)):
            raise pickle.UnpicklingError("the file tries to change a class or a function of the program")
        state = self.stack[-1] if self.stack else None
        if isinstance(target, torch.Tensor) and type(state) is tuple and len(state) == 4 and not _fits_storage(*state):
            # Tensor.__setstate__ lays the tensor over the storage of its state, growing it to fit
            raise pickle.UnpicklingError("the file lays a tensor over a storage it does not fit")
        pickle._Unpickler.load_build(self)

    # every instruction that calls what the file named asks ``_check_call`` first
    def _guarded_reduce(self):
        if len(self.stack) >= 2:
            _check_call(self.stack[-2], self.stack[-1])
        pickle._Unpickler.load_reduce(self)

    def _guarded_newobj(self):
        if len(self.stack) >= 2:
            _check_call(self.stack[-2], self.stack[-1])
        pickle._Unpickler.load_newobj(self)

    def _guarded_newobj_ex(self):
        if len(self.stack) >= 3:
            _check_call(self.stack[-3], self.stack[-2], self.stack[-1])
        pickle._Unpickler.load_newobj_ex(self)

    def _guarded_persid(self):
        # torch makes a storage of the size a persistent id names before it reads a byte of it. In
        # a file of the old format the storages follow the pickle, in an archive they are its
        # records: no storage is larger than what the file may hold (``_LOCAL.data_limit``)
        pid = self.stack[-1] if self.stack else None
        limit = getattr(_LOCAL, "data_limit", None)
        if limit is not None and type(pid) is tuple and len(pid) >= 5 and pid[0] in ("storage", b"storage"):
            if type(pid[4]) is not int or not 0 <= pid[4] <= limit:
                raise pickle.UnpicklingError("the file declares a tensor larger than the file itself")
        pickle._Unpickler.load_binpersid(self)

    def _instantiate(self, klass, args):            # INST and OBJ
        _check_call(klass, tuple(args) if type(args) is list else args)
        pickle._Unpickler._instantiate(self, klass, args)

    dispatch = dict(pickle._Unpickler.dispatch)
    dispatch[pickle.BUILD[0]] = _guarded_build
    dispatch[pickle.REDUCE[0]] = _guarded_reduce
    dispatch[pickle.NEWOBJ[0]] = _guarded_newobj
    dispatch[pickle.NEWOBJ_EX[0]] = _guarded_newobj_ex
    dispatch[pickle.BINPERSID[0]] = _guarded_persid


def _pickle_shim(name: str, unpickler) -> types.ModuleType:
    """What torch.load needs from a pickle module (a module object: torch reads its __name__).

    torch reads the first pickles of an old format file (the magic number, the protocol, the
    system info) with the module's ``load``, not with its ``Unpickler``. ``load`` and ``loads``
    therefore go through the restricted class too: the stock ``pickle.load`` would let a
    callable named in those first pickles run."""
    module = types.ModuleType(name)

    def load(file, **kwargs):
        return unpickler(file, **kwargs).load()

    def loads(data, **kwargs):
        return unpickler(io.BytesIO(data), **kwargs).load()

    module.Unpickler = unpickler
    module.load = load
    module.loads = loads
    for kept in ("Pickler", "dump", "dumps", "HIGHEST_PROTOCOL", "DEFAULT_PROTOCOL", "UnpicklingError"):
        setattr(module, kept, getattr(pickle, kept))
    return module


_TOLERANT_PICKLE = _pickle_shim("uvr6_tolerant_pickle", _RestrictedUnpickler)


def _restricted_load(path_or_file, map_location, pickle_module, mmap: bool | None = None) -> tuple[object, list[str]]:
    """torch.load through a restricted pickle module: the object and the globals that were left out.
    A file torch would run instead of read never reaches torch (``refuse_before_loading``)."""
    _LOCAL.left_out = []
    _LOCAL.data_limit = None
    try:
        refuse_before_loading(path_or_file)
        if isinstance(path_or_file, (str, os.PathLike)):
            try:
                _LOCAL.data_limit = archive_limit(os.path.getsize(path_or_file))
            except OSError:
                pass
        elif isinstance(path_or_file, gzip.GzipFile):
            try:
                packed = os.fstat(path_or_file.fileobj.fileno()).st_size
            except (AttributeError, OSError, ValueError):
                packed = 0
            _LOCAL.data_limit = gzip_limit(packed)
            path_or_file = _CappedStream(path_or_file, _LOCAL.data_limit)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            obj = torch.load(path_or_file, map_location=map_location, weights_only=False, pickle_module=pickle_module,
                             mmap=mmap)
        return obj, list(_LOCAL.left_out)
    finally:
        _LOCAL.last_left_out = list(_LOCAL.left_out)
        _LOCAL.left_out = []
        _LOCAL.data_limit = None


def last_left_out() -> list[str]:
    """The globals the last restricted load on this thread left out (also after it raised)."""
    return list(getattr(_LOCAL, "last_left_out", []))


def load_tensors_only(path: str | os.PathLike, map_location="cpu"):
    """Unpickle a torch file resolving only the plain data globals. Every other global, from any
    package, becomes an ``InertObject`` placeholder. The tensors and the plain containers come
    out, nothing from the file is imported or executed."""
    return _restricted_load(str(path), map_location, _TOLERANT_PICKLE)[0]


def load_plain_data(path: str | os.PathLike, map_location="cpu", mmap: bool | None = None):
    """What torch's ``weights_only`` mode is used for, by the restricted load: the object of a file
    that names nothing but plain data, ``UnsafeModelFile`` for one that names anything else (its
    ``wanted`` says what). ``mmap`` maps a zip archive's tensors instead of reading them."""
    path = str(path)
    obj, left_out = _restricted_load(path, map_location, _TOLERANT_PICKLE, mmap=mmap)
    if left_out:
        raise UnsafeModelFile(path, left_out)
    return obj


def holds_tensors(obj, depth: int = 2) -> bool:
    """Whether ``obj`` is a state dict or a container with one at most ``depth`` levels down."""
    if isinstance(obj, dict) and obj:
        values = list(obj.values())
        if all(isinstance(v, torch.Tensor) for v in values[:8]):
            return True
        if depth > 0:
            return any(holds_tensors(v, depth - 1) for v in values if isinstance(v, dict))
    return False


def load_checkpoint(path: str | os.PathLike, map_location="cpu", weights_only: bool | None = None,
                    allow_full_unpickle: bool = False):
    """What a model file holds, read without running anything it names.

    Every file is read by the restricted load. ``weights_only=True`` asks for plain data alone:
    a file that names anything else is refused instead of read with those names left out.
    ``weights_only=False`` and ``None`` are the same (the argument is kept for the callers that
    pass it): torch's own safe mode calls what it knows with any
    arguments a file gives, so it is not used.

    ``allow_full_unpickle`` is the one way to the full unpickle, for a caller that has decided to
    trust the file. Nothing in UVR passes it. Without it a file whose content needs real classes
    raises ``UnsafeModelFile``."""
    path = str(path)
    if is_safetensors_file(path):
        # by content, not by name: a published safetensors file is stored in the models folder as
        # it is, under the .ckpt name the folder lists (so its hash is the published file's)
        return load_safetensors(path, map_location=map_location)
    failure: Exception | None = None
    try:
        obj, left_out = _restricted_load(path, map_location, _TOLERANT_PICKLE)
    except (UnsafeModelFile, AbsurdModelFile):
        raise                               # refused before loading: no other route is tried, the full unpickle included
    except Exception as e:  # noqa: BLE001 (decided below: a damaged file, or one that needs real classes)
        failure, obj, left_out = e, None, last_left_out()
        log.debug("%s restricted load failed (%s)", os.path.basename(path), type(e).__name__)
    else:
        if left_out:
            log.debug("%s loaded with %s left out", os.path.basename(path), ", ".join(left_out[:6]))
        if weights_only is True and left_out:
            raise UnsafeModelFile(path, left_out)
        if holds_tensors(obj) or not left_out:
            # the tensors are there, or the file is plain data all through: what it holds is what
            # the caller gets (a file without a network in it is the caller's to report)
            return obj
    if allow_full_unpickle:
        record_full_unpickle(path, "asked for by the caller" + (f", names {', '.join(left_out[:6])}" if left_out else ""))
        return torch.load(path, map_location=map_location, weights_only=False)
    if failure is not None and not left_out and not isinstance(failure, pickle.UnpicklingError):
        raise failure                       # not a readable torch file at all: the error says so
    raise UnsafeModelFile(path, left_out, detail=str(failure) if failure is not None else "") from failure


# --- Demucs packages -------------------------------------------------------------------------------
# A Demucs release file pickles its model class under the module path of the original package
# (``demucs.htdemucs.HTDemucs``). UVR6 carries that code as ``uvr6.archs.demucs``, so a plain
# unpickle fails with "No module named demucs" unless the pip package happens to be installed
# (UVR5 has a top level ``demucs`` package). The loader below resolves
# exactly the classes of this table to the copies in UVR6, the plain data a package holds, and what
# the weights_only mode of torch allows. Any other global becomes an inert placeholder, so nothing a
# file names is imported or run.
DEMUCS_PACKAGE_CLASSES = {
    ("demucs.htdemucs", "HTDemucs"),        # v4
    ("demucs.hdemucs", "HDemucs"),          # v3 and v4
    ("demucs.demucs", "Demucs"),            # v3, time domain
    ("demucs.model", "Demucs"),             # v1
    ("demucs.tasnet", "ConvTasNet"),        # v1
    ("demucs.model_v2", "Demucs"),          # v2 (normally a bare state dict)
    ("demucs.tasnet_v2", "ConvTasNet"),     # v2
}
_DEMUCS_DATA = {
    "fractions.Fraction", "numpy.dtype", "numpy.ndarray", "numpy.core.multiarray.scalar", "numpy._core.multiarray.scalar",
    "numpy.core.multiarray._reconstruct", "numpy._core.multiarray._reconstruct",
}
_VENDORED_DEMUCS = "uvr6.archs.demucs"


def demucs_original_module(module: str) -> str:
    """``uvr6.archs.demucs.htdemucs`` as the original package names it (``demucs.htdemucs``)."""
    if module == _VENDORED_DEMUCS or module.startswith(_VENDORED_DEMUCS + "."):
        return "demucs" + module[len(_VENDORED_DEMUCS):]
    return module


class _DemucsUnpickler(_RestrictedUnpickler):
    """The restricted unpickler plus the Demucs classes (as the class objects a package names,
    never built by the pickle) and the numpy data a package carries."""

    def resolve(self, module: str, name: str):
        if not _plain_name(name):
            return None
        original = demucs_original_module(module)
        if (original, name) in DEMUCS_PACKAGE_CLASSES:
            return getattr(importlib.import_module("uvr6.archs." + original), name)
        if f"{module}.{name}" in _DEMUCS_DATA:
            return getattr(importlib.import_module(module), name)
        return super().resolve(module, name)


_DEMUCS_PICKLE = _pickle_shim("uvr6_demucs_pickle", _DemucsUnpickler)


def load_demucs_package(path_or_file, map_location="cpu"):
    """Unpickle a Demucs file that carries its model class (a v3/v4 package, a v1 bundle), with the
    class resolved to the Demucs code in UVR6. ``path_or_file`` is a path or an open binary file."""
    if isinstance(path_or_file, os.PathLike):
        path_or_file = str(path_or_file)
    return _restricted_load(path_or_file, map_location, _DEMUCS_PICKLE)[0]


# characters a stem name may not hold: it becomes part of a file name ("<song>_(<stem>).wav")
_BAD_STEM_CHARACTERS = set('\\/:*?"<>|')


def _usable_stem_name(name) -> bool:
    return (isinstance(name, str) and 0 < len(name.strip()) <= 40 and name.strip() not in (".", "..")
            and not any(ch in _BAD_STEM_CHARACTERS or ord(ch) < 32 for ch in name))


def read_demucs_sources(path) -> tuple | None:
    """The stem names a Demucs v3/v4 package lists (its model's ``sources``), read without loading
    the weights: the file is mapped, not read, and every class it names stays an inert
    placeholder. None when the file is not such a package, cannot be read that way, or names its
    stems in a way UVR cannot use as part of a file name."""
    try:
        stat = os.stat(path)
    except (OSError, TypeError, ValueError):
        return None
    return _demucs_sources(str(path), stat.st_size, stat.st_mtime_ns)


@functools.lru_cache(maxsize=64)
def _demucs_sources(path: str, size: int, mtime: int) -> tuple | None:
    try:
        package = _restricted_load(path, "cpu", _TOLERANT_PICKLE, mmap=True)[0]
    except Exception as exc:            # an older file format, a damaged file, not a package
        log.debug("stems of %s not read: %s", path, exc)
        return None
    if not isinstance(package, dict):
        return None
    kwargs, args = package.get("kwargs"), package.get("args")
    sources = kwargs.get("sources") if isinstance(kwargs, dict) else None
    if sources is None and isinstance(args, (list, tuple)) and args:
        sources = args[0]
    if not isinstance(sources, (list, tuple)) or not 1 <= len(sources) <= 64:
        return None
    if not all(_usable_stem_name(name) for name in sources):
        return None
    names = tuple(name.strip() for name in sources)
    if len({name.capitalize() for name in names}) != len(names):
        return None
    return names


def demucs_model_class(klass):
    """``klass`` of a Demucs package when it is one of the Demucs classes of UVR6, else a clear error."""
    if not isinstance(klass, type) or issubclass(klass, InertObject) or not klass.__module__.startswith(_VENDORED_DEMUCS + "."):
        name = f"{getattr(klass, '__module__', '?')}.{getattr(klass, '__name__', type(klass).__name__)}"
        raise RuntimeError(f"This file is not a Demucs model UVR can load: its model class is {name}.")
    return klass


# --- safetensors -------------------------------------------------------------------------------------
# A .safetensors file is eight bytes (the length of a JSON header, little endian), the header
# (per tensor: dtype, shape and its byte range) and the raw tensor bytes. Nothing in it can run
# code, which is why authors publish it. UVR reads it here without the safetensors package.
_SAFETENSORS_DTYPES = {
    "F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16",
    "I64": "int64", "I32": "int32", "I16": "int16", "I8": "int8", "U8": "uint8", "BOOL": "bool",
}
SAFETENSORS_EXT = ".safetensors"
_SAFETENSORS_MAX_HEADER = 100 * 1024 * 1024      # the format's own limit


def read_safetensors_header(path: str | os.PathLike) -> tuple[dict, int]:
    """The header of a safetensors file as a dict and the offset its tensor bytes start at."""
    import json

    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(tr_noop("The file is too short to be a safetensors file."))
        size = int.from_bytes(raw, "little")
        if size <= 0 or size > _SAFETENSORS_MAX_HEADER:
            raise ValueError(tr_noop("The file does not start with a safetensors header."))
        text = f.read(size)
        if len(text) != size:
            raise ValueError(tr_noop("The safetensors header is cut short: the file is incomplete or damaged."))
    try:
        header = json.loads(text.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as e:
        raise ValueError(tr_noop("The safetensors header is not readable.")) from e
    if not isinstance(header, dict):
        raise ValueError(tr_noop("The safetensors header is not readable."))
    return header, 8 + size


def is_safetensors_file(path: str | os.PathLike) -> bool:
    """Whether the file is a safetensors file, told by its first bytes (never by its name): a
    plausible header length followed by the opening brace of the JSON header. A torch file starts
    with a zip or a pickle signature and never reads as one."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            head = f.read(9)
    except OSError:
        return False
    if len(head) < 9:
        return False
    length = int.from_bytes(head[:8], "little")
    return 2 <= length <= min(_SAFETENSORS_MAX_HEADER, size - 8) and head[8:9] == b"{"


def load_safetensors(path: str | os.PathLike, map_location="cpu") -> dict:
    """The tensors of a safetensors file as a state dict (name to tensor, in the file's order of
    names), each tensor a copy that owns its memory. The dtype of every tensor is the file's."""
    import numpy as np

    header, start = read_safetensors_header(path)
    total = os.path.getsize(path) - start
    # The format lays the tensors end to end. A header whose entries all name the same bytes makes
    # many copies of a file's data, and the count is the file's choice: no byte may belong to
    # two tensors, so what is read is never more than the file holds.
    ranges = []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        try:
            ranges.append(tuple(int(n) for n in entry["data_offsets"]))
        except (KeyError, TypeError, ValueError, OverflowError) as e:
            raise ValueError(f"The safetensors entry of {name} is not readable.") from e
    last_end = 0
    for begin, end in sorted(r for r in ranges if len(r) == 2 and r[0] != r[1]):
        if begin < last_end:
            raise AbsurdModelFile(tr_noop("Two tensors of the file lie over the same bytes: it is damaged or was made to mislead."))
        last_end = end
    state = {}
    with open(path, "rb") as f:
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            try:
                dtype = _SAFETENSORS_DTYPES[entry["dtype"]]
                shape = [int(n) for n in entry["shape"]]
                begin, end = (int(n) for n in entry["data_offsets"])
                if any(n < 0 for n in shape):
                    raise ValueError("a negative size")
            except (KeyError, TypeError, ValueError, OverflowError) as e:
                raise ValueError(f"The safetensors entry of {name} is not readable.") from e
            if not 0 <= begin <= end <= total:
                raise ValueError(tr_noop("A tensor lies outside the file: it is incomplete or damaged."))
            f.seek(start + begin)
            data = f.read(end - begin)
            if len(data) != end - begin:
                raise ValueError(tr_noop("The file ends inside a tensor: it is incomplete or damaged."))
            if dtype == "bfloat16":
                tensor = torch.frombuffer(bytearray(data), dtype=torch.bfloat16)
            else:
                tensor = torch.from_numpy(np.frombuffer(data, dtype=np.dtype(dtype).newbyteorder("<")).astype(dtype, copy=True))
            count = 1
            for n in shape:
                count *= n
            if tensor.numel() != count:
                raise ValueError(f"The size of {name} does not match its shape.")
            state[name] = tensor.reshape(shape).to(map_location)
    return state


def load_state_file(path: str | os.PathLike, map_location="cpu"):
    """``load_checkpoint`` for any model file UVR reads: a safetensors file by its own reader."""
    if str(path).lower().endswith(SAFETENSORS_EXT):
        return load_safetensors(path, map_location=map_location)      # by name: a damaged one says why
    return load_checkpoint(path, map_location=map_location)
