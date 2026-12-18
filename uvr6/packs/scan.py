"""The code check of a network pack: what its modules may import and what they may touch.

A network is arithmetic on tensors. It has no need to read or write files, start programs, reach
the internet, change how torch behaves for other models, or build code out of text. This module
reads a pack's source as a syntax tree, before any of it runs, and refuses the pack when it finds
any of that. It is strict on purpose: a pack that is refused here can be rewritten in plainer
Python, and a refusal costs nothing.

Two layers:

* ``scan_source`` walks the syntax tree of a module (imports, names, attributes, the few calls
  that take an attribute name as text) and raises ``PackRefused``. Attributes are written only on
  ``self``. What UVR's own modules and the standard ones hand out is judged by what it is (an
  explicit list for ``uvr6.inference.variants``, the bundled networks' own classes, functions and
  plain values for ``uvr6.archs``, never a module reached through another one), and such a module
  may only be used as ``module.name``. torch, numpy and einops are judged by name only: they cannot
  be fully fenced, and the signature is the boundary.
* ``guarded_builtins`` is what the pack's modules get in place of Python's builtins when they run:
  no ``open``, ``eval``, ``exec`` or ``compile``, and an ``__import__`` that applies the same
  import rules again at run time (an import written inside a function is checked when it happens).

The limit, stated plainly: this is a tripwire and not a cage. Python cannot truly confine code
that runs inside the same process, and a determined author who also holds the signing key can find
a way around a text check. The signature is the gate. This check is there so that an honest
mistake, a careless port or a lazy attack is caught before it runs.
"""
from __future__ import annotations

import ast
import builtins
import types

from uvr6.packs.manifest import ALLOWED_LIBRARIES, PackRefused

# Standard library modules a network may import. Each is pure computation. enum holds the real
# builtins module as ``enum.bltns`` (3.11 and later): that name is forbidden, and no module may be
# reached through another one, so enum stays for the networks that declare their options with it.
ALLOWED_STDLIB = frozenset({"__future__", "math", "functools", "dataclasses", "collections", "collections.abc",
                            "typing", "itertools", "abc", "enum"})

# Parts of UVR6 a pack may import: the variant declarations and the bundled networks to build on.
ALLOWED_UVR6_EXACT = frozenset({"uvr6.inference.variants"})
ALLOWED_UVR6_PREFIX = "uvr6.archs."
REFUSED_UVR6_EXACT = frozenset({"uvr6.archs.variants"})          # the catalog itself (it holds the pack hook)
# "from <parent> import <module>" is judged by the module it names
NAMESPACE_PARENTS = frozenset({"uvr6.inference", "uvr6.archs", "uvr6.archs.variants"})

# Builtins a pack may not name at all.
FORBIDDEN_BUILTINS = frozenset({
    "eval", "exec", "compile", "open", "input", "breakpoint", "help", "exit", "quit", "globals", "locals", "vars",
    "dir", "delattr", "copyright", "credits", "license",
})
# Taken out of the builtins a pack runs with, beside the ones above.
REMOVED_BUILTINS = FORBIDDEN_BUILTINS | {"__loader__", "__spec__"}

# Names a pack may not use anywhere: as a name, as an attribute, or as part of an import. They are
# modules that reach the system, ways to load or save files, ways to turn text into code or into
# an attribute, and switches that change how torch runs for every other model.
FORBIDDEN_ANYWHERE = frozenset({
    # the system, files, processes, the network
    "os", "sys", "subprocess", "socket", "ctypes", "ctypeslib", "shutil", "pathlib", "io", "tempfile", "glob",
    "zipfile", "tarfile", "gzip", "bz2", "lzma", "urllib", "http", "ftplib", "smtplib", "ssl",
    "webbrowser", "threading", "multiprocessing", "concurrent", "asyncio", "environ", "system", "popen", "spawn",
    # pickles and other ways to load or save
    "pickle", "cPickle", "marshal", "shelve", "dill", "serialization", "load", "save", "dump", "loads",
    "load_library", "load_url", "load_state_dict_from_url", "download_url_to_file", "model_zoo", "hub", "package",
    "DataSource", "memmap", "fromfile", "from_file", "tofile", "loadtxt", "savetxt", "genfromtxt", "fromregex",
    "savez", "savez_compressed",
    # imports and text turned into code
    "importlib", "imp", "pkgutil", "runpy", "builtins", "inspect", "ast", "codeop", "gc", "types", "attrgetter",
    "methodcaller", "get_type_hints", "ForwardRef", "make_dataclass", "beartype", "jit", "fx", "cpp_extension",
    "f2py", "distutils", "testing", "lib", "core", "onnx", "distributed", "collect_env", "bottleneck",
    "show_pickle", "model_dump", "tensorboard", "bundled_inputs", "mobile_optimizer", "throughput_benchmark",
    "benchmark", "timeit", "Timer", "meta_path", "path_hooks",
    # frames and code objects
    "f_globals", "f_locals", "f_builtins", "f_back", "f_code", "gi_frame", "gi_code", "cr_frame", "ag_frame",
    "tb_frame", "tb_next", "co_code", "func_globals", "mro",
    # UVR's own registry: the loader registers a pack's variants, the pack does not
    "register", "VARIANTS", "load_catalog", "load_pack",
    # switches that would change other models' results
    "backends", "set_default_dtype", "set_default_tensor_type", "set_default_device", "set_num_threads",
    "set_num_interop_threads", "set_float32_matmul_precision", "set_flush_denormal",
    "use_deterministic_algorithms", "manual_seed", "manual_seed_all",
    "register_module_forward_hook", "register_module_forward_pre_hook", "register_module_backward_hook",
    "register_module_full_backward_hook", "register_module_full_backward_pre_hook",
    "register_module_buffer_registration_hook", "register_module_module_registration_hook",
    "register_module_parameter_registration_hook",
    # torch's global state, files and worker processes
    "seed", "set_rng_state", "set_grad_enabled", "set_detect_anomaly", "set_anomaly_enabled", "set_printoptions",
    "set_warn_always", "set_device", "set_per_process_memory_fraction", "profiler", "file_baton", "FileBaton",
    "DataLoader", "library", "export", "seterr", "seterrcall", "setbufsize",
    # the real builtins module under the name enum (3.11 and later) gives it
    "bltns", "__builtins__",
    # UVR's pack registry
    "is_pack_variant",
})

# Attributes (and imported names) that start with this change something for the whole process in
# torch and numpy (set_default_dtype, set_flush_denormal, set_autocast_enabled ...). A pack may only
# use such a name on its own object.
GLOBAL_SETTER_PREFIX = "set_"

# What a pack may take from uvr6.inference.variants, by import or as an attribute. Nothing that
# reaches the registry, the modules it imported (logging, importlib, dataclasses) or a shared
# mutable value.
VARIANTS_MODULE = "uvr6.inference.variants"
VARIANTS_API = frozenset({
    "ModelVariant", "Signals", "StemSpec", "ChannelSpec", "InferenceSpec", "stem_spec", "channel_spec",
    "yaml_inference_spec", "unwrap_state_dict", "strip_parallel_prefix", "state_dict_keys", "config_section",
    "section_value", "canonical_stem", "known_pair", "MONO_PER_CHANNEL", "MONO_DOWNMIX", "CHUNK_FADES", "CHUNK_PLAIN", "CHUNK_HANN",
    "UPMIX_STEM", "DEFAULT_SAMPLE_RATE", "STATE_DICT_KEYS", "UnsupportedModelOptions", "MissingDependency",
})
# the plain values a pack may take from a bundled network module (nothing it could change in place)
PLAIN_VALUE_TYPES = (int, float, complex, str, bytes, bool, type(None))

ALLOWED_DUNDER_NAMES = frozenset({"__name__", "__doc__", "__all__"})
ALLOWED_DUNDER_ATTRIBUTES = frozenset({"__init__", "__name__", "__doc__"})
ATTRIBUTE_BY_TEXT = frozenset({"getattr", "hasattr", "setattr"})     # allowed only with a plain literal name
OWN_OBJECT = frozenset({"self", "cls"})
# builtin names that are refused as an attribute too (enum.bltns.open is the real open), unless
# the attribute is read on the pack's own object (self.eval() of an nn.Module)
BUILTINS_AS_ATTRIBUTES = FORBIDDEN_BUILTINS | ATTRIBUTE_BY_TEXT | frozenset({"__import__", "builtins", "bltns"})
# names that must keep their meaning inside a pack's module, so nothing may be defined under them
NEVER_BOUND = frozenset({"__builtins__", "__import__", "__loader__", "__spec__", "__build_class__", "__package__",
                         "getattr", "hasattr", "setattr"})


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def _component_problem(part: str) -> str | None:
    if part in FORBIDDEN_ANYWHERE or part in FORBIDDEN_BUILTINS or part in BUILTINS_AS_ATTRIBUTES:
        return f"{part!r} is not for a network pack"
    if part.startswith(GLOBAL_SETTER_PREFIX):
        return f"{part!r} changes a setting for every other model"
    if part.startswith("_") and part != "__future__":
        return f"{part!r} is a private name"
    return None


def _absolute_problem(dotted: str, requires) -> tuple[str, str] | None:
    """Why an absolute import of ``dotted`` is refused, as (code, detail), None when it is fine."""
    parts = dotted.split(".")
    if not dotted or not all(parts):
        return "forbidden_code", f"the import {dotted!r} is not a module name"
    for part in parts:
        problem = _component_problem(part)
        if problem:
            return "forbidden_code", f"import {dotted}: {problem}"
    root = parts[0]
    if root == "uvr6":
        if dotted in REFUSED_UVR6_EXACT:
            return "forbidden_code", f"import {dotted}: that part of UVR is not for a network pack"
        if dotted in ALLOWED_UVR6_EXACT or dotted.startswith(ALLOWED_UVR6_PREFIX):
            return None
        return "forbidden_code", f"import {dotted}: that part of UVR is not for a network pack"
    if root in ALLOWED_LIBRARIES:
        if root not in requires:
            return "library", f"import {dotted}: the manifest does not list {root} as required"
        return None
    if dotted in ALLOWED_STDLIB:
        return None
    return "library", f"import {dotted}: not one of the libraries a network pack may use"


def import_problem(name: str, fromlist, level: int, requires, pack_modules) -> tuple[str, str] | None:
    """Why an import is refused, as (code, detail), None when it is allowed. The same rule serves
    the syntax check and the import function a pack runs with.

    ``pack_modules`` are the pack's own module names (the file names without ``.py``)."""
    fromlist = tuple(fromlist or ())
    if level == 1:
        if name:
            if name not in pack_modules:
                return "forbidden_code", f"from .{name} import ...: the pack has no module of that name"
            return None
        if not fromlist:
            return "forbidden_code", "a relative import that names nothing"
        for item in fromlist:
            if item not in pack_modules:
                return "forbidden_code", f"from . import {item}: the pack has no module of that name"
        return None
    if level != 0:
        return "forbidden_code", "an import that climbs above the pack"
    if "*" in fromlist:
        return "forbidden_code", f"from {name} import *: every imported name must be written out"
    if not fromlist:
        return _absolute_problem(name, requires)
    if name in NAMESPACE_PARENTS:
        for item in fromlist:
            problem = _absolute_problem(f"{name}.{item}", requires)
            if problem:
                return problem
        return None
    problem = _absolute_problem(name, requires)
    if problem:
        return problem
    for item in fromlist:
        text = _component_problem(item)
        if text:
            return "forbidden_code", f"from {name} import {item}: {text}"
    return None


def _root_name(node) -> str | None:
    """The name an attribute or subscript chain starts from (``torch`` in ``torch.nn.Module.forward``)."""
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else None


def _attribute_problem(attr: str, own: bool) -> str | None:
    if attr in FORBIDDEN_ANYWHERE:
        return f"the attribute {attr!r} is not for a network pack"
    if attr in ("builtins", "bltns", "__builtins__", "__import__"):
        return f"the attribute {attr!r} reaches Python's own builtins"
    if not own and attr in BUILTINS_AS_ATTRIBUTES:
        return f"the attribute {attr!r} has the name of a builtin a network pack may not use"
    if not own and attr.startswith(GLOBAL_SETTER_PREFIX):
        return f"the attribute {attr!r} changes a setting for every other model"
    if _is_dunder(attr):
        return None if attr in ALLOWED_DUNDER_ATTRIBUTES else f"the attribute {attr!r} reaches into Python itself"
    if attr.startswith("_") and not own:
        return f"the private attribute {attr!r} of something that is not self"
    return None


def scan_source(file_name: str, source: bytes, requires, pack_modules):
    """Check one module of a pack. Returns its syntax tree, which is what the loader then compiles,
    so the code that runs is exactly the code that was checked. Raises PackRefused."""
    def refuse(node, detail: str, code: str = "forbidden_code"):
        line = getattr(node, "lineno", 0)
        raise PackRefused(code, f"{file_name} line {line}: {detail}")

    def check_bound(node, name):
        """The name an import is given with 'as' follows the same rule as any other name."""
        if not name:
            return
        if name in FORBIDDEN_BUILTINS or name in FORBIDDEN_ANYWHERE or name in ATTRIBUTE_BY_TEXT or _is_dunder(name):
            refuse(node, f"an import may not be given the name {name!r}")

    try:
        text = source.decode("utf-8")
        tree = ast.parse(text, filename=file_name)
    except (UnicodeDecodeError, SyntaxError, ValueError, RecursionError, MemoryError) as e:
        raise PackRefused("load_failed", f"{file_name} is not valid Python ({type(e).__name__})") from None

    allowed_text_calls: set[int] = set()      # the getattr/hasattr/setattr names that are called properly
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ATTRIBUTE_BY_TEXT:
            name = node.func.id
            if node.keywords or len(node.args) < 2 or any(isinstance(a, ast.Starred) for a in node.args):
                refuse(node, f"{name} must be called with the attribute's name written out")
            target = node.args[1]
            if not (isinstance(target, ast.Constant) and isinstance(target.value, str) and target.value.isidentifier()):
                refuse(node, f"{name} must be given the attribute's name as plain text")
            first = node.args[0]
            own = isinstance(first, ast.Name) and first.id in OWN_OBJECT
            problem = _attribute_problem(target.value, own)
            if problem:
                refuse(node, f"{name}: {problem}")
            # the same object can hide under any name (W = V, a parameter), so setattr may only
            # write on the pack's own object
            if name == "setattr" and not (isinstance(first, ast.Name) and first.id == "self"):
                refuse(node, "setattr may only write an attribute of self")
            allowed_text_calls.add(id(node.func))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if "." in alias.name and not alias.asname:
                    refuse(node, f"import {alias.name} must be written with 'as' or as a from import")
                check_bound(node, alias.asname)
                problem = import_problem(alias.name, (), 0, requires, pack_modules)
                if problem:
                    refuse(node, problem[1], problem[0])
        elif isinstance(node, ast.ImportFrom):
            problem = import_problem(node.module or "", [a.name for a in node.names], node.level or 0,
                                     requires, pack_modules)
            if problem:
                refuse(node, problem[1], problem[0])
            for alias in node.names:
                check_bound(node, alias.asname)
        elif isinstance(node, ast.Name):
            name = node.id
            if name in FORBIDDEN_BUILTINS or name in FORBIDDEN_ANYWHERE:
                refuse(node, f"the name {name!r} is not for a network pack")
            if _is_dunder(name) and name not in ALLOWED_DUNDER_NAMES:
                refuse(node, f"the name {name!r} reaches into Python itself")
            if name in ATTRIBUTE_BY_TEXT and id(node) not in allowed_text_calls:
                refuse(node, f"{name} may only be called directly, with the attribute's name written out")
        elif isinstance(node, ast.Attribute):
            own = isinstance(node.value, ast.Name) and node.value.id in OWN_OBJECT
            problem = _attribute_problem(node.attr, own)
            if problem:
                refuse(node, problem)
            # an imported object can be reached under a second name (W = V, T = torch, a function
            # parameter), so an attribute may only be written on the pack's own object
            if isinstance(node.ctx, (ast.Store, ast.Del)) and not _rooted_at_self(node):
                refuse(node, f"assigning to {node.attr!r} is only allowed on self, anything else could be shared "
                             "with every other model")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in NEVER_BOUND:
                refuse(node, f"nothing in a network pack may be called {node.name!r}")
        elif isinstance(node, ast.arg):
            if node.arg in NEVER_BOUND:
                refuse(node, f"nothing in a network pack may be called {node.arg!r}")
        elif isinstance(node, ast.ExceptHandler):
            if node.name and node.name in NEVER_BOUND:
                refuse(node, f"nothing in a network pack may be called {node.name!r}")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                if name in FORBIDDEN_BUILTINS or name in FORBIDDEN_ANYWHERE or _is_dunder(name):
                    refuse(node, f"the name {name!r} is not for a network pack")
        elif isinstance(node, ast.Match):
            refuse(node, "match statements are not accepted in a network pack (they can read attributes by name)")
    _check_module_use(tree, refuse)
    return tree


def _rooted_at_self(node) -> bool:
    """Whether an attribute target is ``self.x``, ``self.a.b`` or ``self.a[i].b`` (no call between)."""
    node = node.value
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return isinstance(node, ast.Name) and node.id == "self"


def _guarded_module(dotted: str) -> bool:
    """Whether what a module hands out is judged by what it is (UVR's own modules and the standard
    library ones). torch, numpy and the other libraries are judged by name only: they are too large
    to judge by content, and they cannot be fully fenced (the signature is the gate)."""
    return dotted.split(".")[0] == "uvr6" or dotted in ALLOWED_STDLIB


def _forbidden_builtin(value) -> bool:
    for name in BUILTINS_AS_ATTRIBUTES:
        real = getattr(builtins, name, None)
        if real is not None and value is real:
            return True
    return value is builtins


def _judge_member(dotted: str, attr: str) -> tuple:
    """What ``attr`` of the module ``dotted`` is: (problem or None, the module's name when the
    member is itself a module a pack may use)."""
    if attr.startswith("_"):
        return f"{attr!r} of {dotted} is a private name", None
    if dotted == VARIANTS_MODULE:
        if attr in VARIANTS_API:
            return None, None
        return f"{attr!r} of {dotted} is not for a network pack", None
    import importlib

    try:
        module = importlib.import_module(dotted)
    except Exception as e:  # noqa: BLE001 (a module that cannot be imported cannot be checked)
        return f"{dotted} could not be checked ({type(e).__name__})", None
    space = vars(module)
    if attr in space:
        value = space[attr]
    else:
        try:
            value = importlib.import_module(f"{dotted}.{attr}")
        except Exception:  # noqa: BLE001
            return f"{dotted} has nothing called {attr!r}", None
    if _forbidden_builtin(value):
        return f"{dotted}.{attr} is one of Python's own builtins", None
    is_uvr6 = dotted.split(".")[0] == "uvr6"
    if isinstance(value, types.ModuleType):
        name = getattr(value, "__name__", "")
        if is_uvr6 and isinstance(name, str) and (name == VARIANTS_MODULE or (
                name.startswith(ALLOWED_UVR6_PREFIX) and name not in REFUSED_UVR6_EXACT)):
            return None, name
        return f"{dotted}.{attr} is a module, and a network pack imports a module by its own name only", None
    if not is_uvr6:
        return None, None
    # a bundled network module: its own classes and functions, and plain values. Anything it
    # imported (pathlib.Path, a logger, torch itself) or a shared object it holds is refused.
    if isinstance(value, PLAIN_VALUE_TYPES):
        return None, None
    if isinstance(value, (type, types.FunctionType)):
        origin = getattr(value, "__module__", None)
        if isinstance(origin, str) and origin.startswith(ALLOWED_UVR6_PREFIX) and origin not in REFUSED_UVR6_EXACT:
            return None, None
        return f"{dotted}.{attr} comes from {origin}, import it from there if a network pack may have it", None
    return f"{dotted}.{attr} is an object UVR shares with its own models", None


def _check_module_use(tree, refuse) -> None:
    """The second look, after every name passed: what the modules of UVR and of the standard
    library hand out. ``from uvr6.archs.demucs.states import Path`` names nothing forbidden and
    still gives pathlib, ``V.logging.FileHandler`` gives a way to write files. So every name taken
    from such a module, by import or as an attribute, is judged by what it is, and the module itself
    may only be used as ``module.name`` (``W = V`` or ``poke(V)`` would hide it under another name)."""
    modules: dict = {}                        # local name -> dotted name of a guarded module
    judged: dict = {}

    def judge(dotted, attr, node):
        key = (dotted, attr)
        if key not in judged:
            judged[key] = _judge_member(dotted, attr)
        problem, submodule = judged[key]
        if problem:
            refuse(node, problem)
        return submodule

    libraries: set = set()                    # local names bound to a module of torch, numpy ...
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _guarded_module(alias.name):
                    modules[alias.asname or alias.name] = alias.name
                else:
                    libraries.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            if not _guarded_module(node.module):
                for alias in node.names:
                    if _is_submodule(node.module, alias.name):
                        libraries.add(alias.asname or alias.name)
                continue
            for alias in node.names:
                submodule = judge(node.module, alias.name, node)
                if submodule:
                    modules[alias.asname or alias.name] = submodule

    def module_of(node):
        if isinstance(node, ast.Name):
            return modules.get(node.id)
        if isinstance(node, ast.Attribute):
            base = module_of(node.value)
            if base:
                return judge(base, node.attr, node)
        return None

    bases = set()                             # Name nodes that are read as module.name
    readers = set()                           # Name nodes that are getattr(module, "name") or hasattr(...)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name):
                bases.add(id(node.value))
            base = module_of(node.value)
            if base:
                judge(base, node.attr, node)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("getattr", "hasattr")
              and node.args and isinstance(node.args[0], ast.Name)):
            readers.add(id(node.args[0]))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Name) or not isinstance(node.ctx, ast.Load) or id(node) in bases:
            continue
        if node.id in modules:
            refuse(node, f"the module {node.id!r} may only be used as {node.id}.name, not handed on under another name")
        if node.id in libraries and id(node) not in readers:
            refuse(node, f"the module {node.id!r} may only be used as {node.id}.name, not handed on under another name "
                         "(a second name for it could change it for every other model)")


def _is_submodule(package: str, name: str) -> bool:
    """Whether ``from package import name`` binds a module (``from torch import nn``)."""
    import importlib.util

    try:
        return importlib.util.find_spec(f"{package}.{name}") is not None
    except Exception:  # noqa: BLE001 (not a package, or a name that is no module)
        return False


def guarded_builtins(requires, package: str, pack_modules) -> dict:
    """The builtins a pack's modules run with: Python's own without the ones in REMOVED_BUILTINS,
    and an ``__import__`` that allows only what ``import_problem`` allows."""
    real_import = builtins.__import__
    requires = frozenset(requires)
    pack_modules = frozenset(pack_modules)

    def pack_import(name, globals=None, locals=None, fromlist=(), level=0):
        problem = import_problem(name, fromlist, level, requires, pack_modules)
        if problem:
            raise ImportError(f"a network pack may not do this: {problem[1]}")
        if level:
            # always against the pack's own package, whatever globals the caller handed in
            return real_import(name, {"__package__": package, "__name__": package}, None, fromlist, level)
        return real_import(name, None, None, fromlist, 0)

    table = {key: value for key, value in vars(builtins).items() if key not in REMOVED_BUILTINS}
    table["__import__"] = pack_import
    return table


__all__ = ["scan_source", "guarded_builtins", "import_problem", "ALLOWED_STDLIB", "FORBIDDEN_ANYWHERE",
           "FORBIDDEN_BUILTINS"]
