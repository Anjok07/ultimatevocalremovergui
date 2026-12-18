"""Device aware performance profiles and the out of memory fallback (backend aware).

A performance profile decides the few settings that trade memory for throughput and nothing
else: the VR batch size (patches per forward pass), the MDX23C, Roformer, SCNet and Bandit
batch size (chunks per forward pass, a setting UVR5 stored but never used), the segment sizes
when memory is scarce, the Demucs split mode, the Apollo chunk size. A profile never touches
what decides the sound: the model, the ensemble algorithm, TTA, the Demucs shifts, the
overlaps, the VR window size and aggression, the Normalize and Limiter settings. A larger VRAM
buys speed here, not quality, and the help says so.

    Auto (Recommended)    on a CUDA or ROCm card, one chunk at a time, which is what UVR5 did
                          by default. On Apple Silicon, DirectML and any backend not
                          measured, the user's own values. On the CPU, the user's own values (a
                          CPU gains nothing from batching that is worth a change)
    Conservative Memory   the smallest batches and segments: the settings for a device that
                          runs out of memory, or one shared with other work
    Maximum Throughput    the largest batches the memory affords on a CUDA or ROCm card, modest
                          values elsewhere, for the fastest run
    Custom                the user's Advanced Controls as they are (UVR5's behaviour)

The batch tables are per backend. The memory tier alone suits a CUDA card, whose throughput
grows with the batch. Apple Silicon has unified memory, so a 16 to 64 GB machine lands in the
high or max tier, but the MPS throughput does not scale with the batch the way a CUDA card's
does. So the tables take the backend into account, and a backend that is not measured makes no
claim:

    backend             Auto (Recommended)             Maximum Throughput          measured?
    cuda (ROCm too,     VR 1 and MDXC 1 on every       VR 2 / 4 / 8 / 16 and       Throughput: assumed
    torch calls it      tier (UVR5's default)          MDXC 1 / 2 / 4 / 8 by tier
    cuda)                                              (low / mid / high / max)
    mps                 the user's own batch sizes     VR 2, MDXC 1, every tier    not measured: a large batch
                                                                                   can be slower than batch 1
    directml           the user's own batch sizes     VR 2, MDXC 1                not measured, and its memory is
                                                                                   not probed (tier mid)
    default (a backend  the user's own batch sizes     VR 2, MDXC 1                not measured
    the tables do not
    name)
    cpu                 nothing decided                nothing decided             a CPU gains nothing from batching

``tools/perf/smoke_hardware.py`` is the script that measures a backend on real hardware (the
VR batch sizes 1, 2, 4, 8, the chunked family's batching, the device's outputs against the
CPU's). A measured row replaces an assumed one in these tables and nowhere else.

The profile is applied to the job's copy of the settings when a run starts (``apply``), the
console says what it chose, and the user's stored values stay what they were. The Advanced
Controls boxes a profile decides are shown disabled, with the profile's value in their tooltip.

``oom_fallback`` is the recovery when a device runs out of memory in the middle of a model:
the memory settings of that model step down one notch at a time (the batch size halves to 1,
then the segment shrinks, then Demucs splits), the device cache is cleared and the model runs
again, with a console line each time. Quality settings are never touched by the recovery
either. When the smallest settings still do not fit, the run fails with the usual message.
"""
from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass, field

from uvr6 import constants as c
from uvr6.translate import tr, tr_noop

log = logging.getLogger(__name__)

# the values saved in the settings, so English: the Settings Guide shows them through tr()
PROFILE_AUTO = tr_noop("Auto (Recommended)")
PROFILE_CONSERVATIVE = tr_noop("Conservative Memory")
PROFILE_THROUGHPUT = tr_noop("Maximum Throughput")
PROFILE_CUSTOM = tr_noop("Custom")
PROFILES = (PROFILE_AUTO, PROFILE_CONSERVATIVE, PROFILE_THROUGHPUT, PROFILE_CUSTOM)

# the settings a profile may decide, by architecture (and only these)
MEMORY_KEYS = {
    c.VR_ARCH_TYPE: ("batch_size",),
    c.MDX_ARCH_TYPE: ("mdx_batch_size", "mdx_segment_size", "is_mdx_c_seg_def"),
    c.DEMUCS_ARCH_TYPE: ("is_split_mode", "segment"),
    c.APOLLO_TYPE: ("apollo_chunk_size",),
}
ALL_MEMORY_KEYS = tuple(dict.fromkeys(k for keys in MEMORY_KEYS.values() for k in keys))

GIB = 1024 ** 3
# memory tiers: the device memory a profile reads (VRAM on CUDA and ROCm, the unified memory on MPS)
TIER_LOW, TIER_MID, TIER_HIGH, TIER_MAX = "low", "mid", "high", "max"
TIERS = (TIER_LOW, TIER_MID, TIER_HIGH, TIER_MAX)

# the backends the batch tables name (DeviceInfo.backend). A backend not named takes the default
# row, so a future backend runs with the cautious policy until someone measures it.
BACKEND_CUDA = "cuda"              # NVIDIA CUDA, and AMD ROCm (torch reports a ROCm build as cuda)
BACKEND_MPS = "mps"                # Apple Silicon, unified memory
BACKEND_DIRECTML = "directml"      # torch-directml on Windows, memory not probed
BACKEND_DEFAULT = "default"        # any backend the tables do not name
# the table value that means "not decided": the user's own Advanced Controls value runs
KEEP = None


def _every_tier(batch):
    """The same batch in every memory tier (a backend whose memory says nothing about its speed)."""
    return {tier: batch for tier in TIERS}


def _unmeasured(throughput_batch: int) -> dict:
    """The rows of a backend that is not measured: Auto keeps the user's batch sizes and Maximum
    Throughput takes one modest value."""
    return {PROFILE_AUTO: _every_tier(KEEP), PROFILE_THROUGHPUT: _every_tier(throughput_batch)}


# batch sizes per backend, profile and tier: VR (patches of a spectrogram) and the chunked MDX
# family (chunks of a song). See the table in the module docstring for the why of every row.
VR_BATCH = {
    # UVR5 ran VR models with the user's batch size, which is one unless they changed it. Auto
    # does what UVR5 did by default on every card, so a run on Auto never works a card harder
    # than UVR5. The speed is Maximum Throughput's.
    BACKEND_CUDA: {PROFILE_AUTO: {TIER_LOW: 1, TIER_MID: 1, TIER_HIGH: 1, TIER_MAX: 1},
                   PROFILE_THROUGHPUT: {TIER_LOW: 2, TIER_MID: 4, TIER_HIGH: 8, TIER_MAX: 16}},
    BACKEND_MPS: _unmeasured(2),
    BACKEND_DIRECTML: _unmeasured(2),
    BACKEND_DEFAULT: _unmeasured(2),
}
MDXC_BATCH = {
    # UVR5 always ran these models one chunk at a time, and larger batches are not measured on
    # CUDA. So Auto runs one chunk at a time on every card, as UVR5 did.
    BACKEND_CUDA: {PROFILE_AUTO: {TIER_LOW: 1, TIER_MID: 1, TIER_HIGH: 1, TIER_MAX: 1},
                   PROFILE_THROUGHPUT: {TIER_LOW: 1, TIER_MID: 2, TIER_HIGH: 4, TIER_MAX: 8}},
    BACKEND_MPS: _unmeasured(1),
    BACKEND_DIRECTML: _unmeasured(1),
    BACKEND_DEFAULT: _unmeasured(1),
}
AUTO_HEADROOM = 0.5         # Auto raises a batch above one only while at least this share of the card is free

# what the plan says about a backend whose rows are not measured (the console and the Settings
# Guide show it, so a user on Apple Silicon knows why Auto leaves the batch sizes alone). English
# here (the Process Log), the Settings Guide shows tr(policy).
POLICY_NOTES = {
    BACKEND_MPS: tr_noop("batching on Apple Silicon is not measured yet"),
    BACKEND_DIRECTML: tr_noop("batching on DirectML is not measured"),
    BACKEND_DEFAULT: tr_noop("batching on this backend is not measured"),
}
CONSERVATIVE_MDX_SEGMENT = 256         # the usual dim_t: a chunk of a few seconds instead of the model's eight
OOM_MAX_RETRIES = 12        # main memory for the sums, the halvings of a batch of 64, the guard, three asked steps


def table_backend(backend: str) -> str:
    """The row of the batch tables a backend reads: its own when the tables name it, else default."""
    return backend if backend in VR_BATCH and backend in MDXC_BATCH else BACKEND_DEFAULT


def batch_for(table: dict, backend: str, profile: str, tier: str):
    """The batch a table gives a backend, profile and tier (KEEP: the user's own value)."""
    return table[table_backend(backend)][profile][tier]


@dataclass
class DeviceInfo:
    backend: str = "cpu"          # cuda, mps, directml, cpu
    name: str = "CPU"
    memory_bytes: int = 0         # the device memory the profiles read (0: unknown)
    ram_bytes: int = 0            # system RAM
    free_bytes: int = -1          # the device memory that is free right now (-1: unknown)

    @property
    def is_gpu(self) -> bool:
        return self.backend != "cpu"

    @property
    def tier(self) -> str:
        """How much memory the device has to work with (unknown counts as mid)."""
        memory = self.memory_bytes
        if memory <= 0:
            return TIER_MID
        # the edges sit half a GiB above the nominal sizes: a card sold as 8 or 16 GB reports a
        # little less or exactly that, and must not change tier by a few megabytes
        if memory < 4.5 * GIB:
            return TIER_LOW
        if memory < 8.5 * GIB:
            return TIER_MID
        if memory < 16.5 * GIB:
            return TIER_HIGH
        return TIER_MAX

    @property
    def is_short_of_memory(self) -> bool:
        """True when less than AUTO_HEADROOM of the device's memory is free (other programs, or a
        model UVR still holds from the last run). Unknown counts as not short."""
        return self.memory_bytes > 0 and 0 <= self.free_bytes < self.memory_bytes * AUTO_HEADROOM

    def describe(self) -> str:
        parts = [self.name]
        if self.memory_bytes > 0:
            parts.append(f"{self.memory_bytes / GIB:.0f} GB {'unified memory' if self.backend == 'mps' else 'VRAM'}")
        if self.ram_bytes > 0:
            parts.append(f"{self.ram_bytes / GIB:.0f} GB RAM")
        return ", ".join(parts)


def system_ram_bytes() -> int:
    try:
        import psutil

        return int(psutil.virtual_memory().total)
    except Exception:
        pass
    try:
        if hasattr(os, "sysconf") and os.sysconf_names.get("SC_PHYS_PAGES") and os.sysconf_names.get("SC_PAGE_SIZE"):
            return int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        pass
    if sys.platform == "win32":
        # Windows has neither psutil (not shipped) nor os.sysconf: ask the system directly
        try:
            import ctypes

            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            status = MemoryStatusEx()
            status.dwLength = ctypes.sizeof(MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys)
        except (OSError, AttributeError, ValueError):
            pass
    return 0


def detect_device(settings=None) -> DeviceInfo:
    """What the run will compute on: the backend the settings choose, its name and memory."""
    ram = system_ram_bytes()
    try:
        from uvr6.inference import device as D

        is_gpu = bool(getattr(settings, "is_gpu_conversion", False)) if settings is not None else D.is_gpu_available()
        choice = D.select_device(is_gpu, getattr(settings, "device_set", c.DEFAULT) if settings is not None else c.DEFAULT,
                                 bool(getattr(settings, "is_use_directml", False)) if settings is not None else False)
    except Exception as e:  # torch missing a backend, a probe that fails: the CPU is always there
        log.debug("device detection failed: %s", e)
        return DeviceInfo("cpu", "CPU", 0, ram)
    if choice.backend == "cuda":
        try:
            import torch

            index = 0
            text = str(choice.device)
            if ":" in text:
                index = int(text.split(":")[-1])
            properties = torch.cuda.get_device_properties(index)
            free = -1
            try:
                free = int(torch.cuda.mem_get_info(index)[0])
                # what UVR's own allocator holds but does not use is as good as free for the next run
                free += max(0, int(torch.cuda.memory_reserved(index)) - int(torch.cuda.memory_allocated(index)))
            except Exception as e:
                log.debug("free CUDA memory unavailable: %s", e)
            return DeviceInfo("cuda", str(properties.name), int(properties.total_memory), ram, free)
        except Exception as e:
            log.debug("CUDA properties unavailable: %s", e)
            return DeviceInfo("cuda", "CUDA device", 0, ram)
    if choice.backend == "mps":
        memory = 0
        try:
            import torch

            memory = int(torch.mps.recommended_max_memory())
        except Exception:
            memory = ram
        return DeviceInfo("mps", "Apple Silicon (MPS)", memory, ram)
    if choice.backend == "directml":
        name = "DirectML device"
        try:
            from uvr6.inference.device import _directml_module, tidy_card_name

            mod = _directml_module()
            name = tidy_card_name(mod.device_name(0)) or name       # it can end in a NUL (an RX 580 does)
        except Exception:
            pass
        return DeviceInfo("directml", name, 0, ram)
    return DeviceInfo("cpu", "CPU", 0, ram)


@dataclass
class ProfilePlan:
    """What a profile decides for a run: setting key -> value, with the words for the console."""
    profile: str
    device: DeviceInfo
    values: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    policy: str = ""        # why the backend's row is what it is, when it is not a measured one
    caution: str = ""       # why Auto held a batch at one on this run (little free memory, a segment set by hand)

    def describe(self) -> str:
        """One line for the console and the Settings Guide: the profile, the device, what was
        decided (or that the user's values run) and, on a backend nobody has measured, why."""
        if self.profile == PROFILE_CUSTOM:
            return "Performance profile: Custom (your Advanced Controls as they are)."
        if self.notes:
            chosen = ", ".join(self.notes)
        elif self.values:
            chosen = "your Advanced Controls as they are (they already match)"
        elif self.device.is_gpu:
            chosen = "your batch sizes as they are"
        else:
            chosen = "your Advanced Controls as they are"
        why = f" ({self.policy})" if self.policy else ""
        return f"Performance profile: {self.profile} on {self.device.describe()}: {chosen}{why}."


def console_line(plan: "ProfilePlan") -> str:
    """The profile in one short line for the main console in Verbose Mode:
    the profile and the device, then what it set, if anything. The reasoning behind a backend's
    row stays in the Process Log (``describe``)."""
    if plan.profile == PROFILE_CUSTOM:
        return "Profile: Custom (your Advanced Controls)"
    line = f"Profile: {plan.profile}, {plan.device.describe()}"
    if plan.notes:
        line += f". Set: {', '.join(plan.notes)}"
    if getattr(plan, "caution", ""):
        line += f". Note: {plan.caution}"
    return line


def _value_text(key: str, value) -> str:
    return {"batch_size": "VR batch size", "mdx_batch_size": "MDX23C and Roformer batch size",
            "mdx_segment_size": "MDX segment size", "is_mdx_c_seg_def": "MDX23C model default segment",
            "is_split_mode": "Demucs split mode", "segment": "Demucs segment", "apollo_chunk_size": "Apollo chunk size"}[key] \
        + f" {'on' if value is True else 'off' if value is False else value}"


def plan(profile: str, device: DeviceInfo, settings=None, keys=None) -> ProfilePlan:
    """The values a profile decides on this device (nothing for Custom, nothing on the CPU for
    Auto and Maximum Throughput, and nothing for Auto on a backend whose batching is not
    measured: the user's own batch sizes run there). ``settings`` lets the plan say what changes.
    ``keys`` limits the plan to some of the memory keys (a tool that uses one architecture)."""
    profile = profile if profile in PROFILES else PROFILE_AUTO
    result = ProfilePlan(profile, device)
    values: dict = {}
    if profile == PROFILE_CUSTOM:
        return result
    tier = device.tier
    if profile == PROFILE_CONSERVATIVE:
        values = {"batch_size": c.DEF_OPT, "mdx_batch_size": c.DEF_OPT, "mdx_segment_size": c.DEF_OPT,
                  "is_mdx_c_seg_def": False, "is_split_mode": True, "apollo_chunk_size": "5"}
        # MDX23C and Roformer: a few seconds per chunk instead of the model's default (eight or more)
        values["mdx_segment_size"] = CONSERVATIVE_MDX_SEGMENT
    elif device.is_gpu:
        # the backend's row of the tables: a KEEP leaves that key to the user's Advanced Controls
        vr = batch_for(VR_BATCH, device.backend, profile, tier)
        mdxc = batch_for(MDXC_BATCH, device.backend, profile, tier)
        if profile == PROFILE_AUTO and device.backend == BACKEND_CUDA:
            # Auto looks before it raises a batch: with the card short of free memory, or with a
            # segment the user made larger than the model's own, every model runs one chunk at a
            # time, which is how UVR5 always ran them (the same arithmetic, the same result)
            raised_segment = settings is not None and hasattr(settings, "get") \
                and str(settings.get("mdx_segment_size")) not in (str(c.DEF_OPT), str(c.DEFAULT), "None")
            raised = (vr is not KEEP and vr > 1) or (mdxc is not KEEP and mdxc > 1)
            if device.is_short_of_memory and raised:
                vr = 1 if vr is not KEEP else vr
                mdxc = 1 if mdxc is not KEEP else mdxc
                result.caution = "less than half of the GPU's memory is free, so every model runs one chunk at a time"
            elif raised_segment and mdxc is not KEEP and mdxc > 1:
                mdxc = 1
                result.caution = "the Segment Size is set by hand, so MDX23C and Roformer models run one chunk at a time"
        if vr is not KEEP:
            values["batch_size"] = c.DEF_OPT if vr <= 1 else vr
        if mdxc is not KEEP:
            values["mdx_batch_size"] = c.DEF_OPT if mdxc <= 1 else mdxc
        note = POLICY_NOTES.get(table_backend(device.backend), "")
        if note:
            result.policy = note if profile == PROFILE_AUTO else f"modest values, {note}"
    if keys is not None:
        values = {key: value for key, value in values.items() if key in keys}
    result.values = values
    for key, value in values.items():
        current = settings.get(key) if settings is not None and hasattr(settings, "get") else None
        if current is None or str(current) != str(value):
            result.notes.append(_value_text(key, value))
    return result


def apply(settings, device: DeviceInfo | None = None, keys=None) -> ProfilePlan:
    """Write the profile's values into ``settings`` (the job's own copy, never the user's) and
    return the plan for the console. ``keys`` limits it to some memory keys (the Apollo tool)."""
    profile = str(getattr(settings, "performance_profile", PROFILE_AUTO) or PROFILE_AUTO)
    device = device if device is not None else detect_device(settings)
    chosen = plan(profile, device, settings, keys=keys)
    for key, value in chosen.values.items():
        try:
            settings[key] = value
        except Exception as e:
            log.debug("profile could not set %s: %s", key, e)
    return chosen


def decided_keys(profile: str, device: DeviceInfo | None = None) -> tuple[str, ...]:
    """The settings keys the profile takes over (to show their boxes disabled)."""
    device = device if device is not None else DeviceInfo()
    return tuple(plan(profile, device).values.keys())


# --- out of memory --------------------------------------------------------------------------------
class Change(str):
    """A memory step in English (the Process Log, the log) that also carries the words the
    question to the user shows (``shown``)."""

    shown: str


def _change(template: str, **values) -> Change:
    """The step ``template`` (a source string marked with ``tr_noop``) filled with ``values``."""
    change = Change(template.format(**values))
    change.shown = tr(template).format(**values)
    return change


def _shown(change) -> str:
    return getattr(change, "shown", change)


OOM_MARKERS = ("out of memory", "cuda error: out of memory", "cudaErrorMemoryAllocation", "hipErrorOutOfMemory",
               "mps backend out of memory", "resource exhausted", "dml_allocator", "not enough memory",
               # a full card in the words of DirectML, ONNX Runtime, cuBLAS and cuDNN
               "not enough gpu video memory", "could not allocate tensor", "bad allocation",
               "failed to allocate memory", "cublas_status_alloc_failed", "cudnn_status_alloc_failed",
               "cudnn_status_not_initialized", "unable to find a valid cudnn algorithm",
               # ONNX Runtime at the limit the memory guard gives it (gpu_mem_limit):
               # "BFCArena::AllocateRawInternal Available memory of 8042240 is smaller than requested bytes of 10485760"
               "is smaller than requested bytes")


def is_oom_error(error: BaseException) -> bool:
    """A device (or the machine) running out of memory, in any of the ways the backends report it."""
    try:
        import torch

        if isinstance(error, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass
    if isinstance(error, MemoryError):
        return True
    text = f"{type(error).__name__}: {error}".lower()
    return any(marker.lower() in text for marker in OOM_MARKERS)


def reduce_memory(model_data, allow_result_change: bool = True) -> str | None:
    """Step the memory settings of one model down a notch, in place. Returns what changed, or
    None when nothing is left to reduce (the caller then lets the error through).

    The batch sizes give the same audio at any value (the same arithmetic on each chunk, in fewer
    or more passes). A segment size or Demucs' split mode changes where the chunks fall and so the
    result: those steps are taken only with ``allow_result_change`` (never silently,
    the user is asked first)."""
    method = getattr(model_data, "process_method", "")
    if method == c.VR_ARCH_TYPE:
        batch = int(getattr(model_data, "batch_size", 1) or 1)
        if batch > 1:
            model_data.batch_size = max(1, batch // 2)
            return _change(tr_noop("VR batch size {batch_size}"), batch_size=model_data.batch_size)
        return None
    if method == c.MDX_ARCH_TYPE:
        if getattr(model_data, "blend_on_device", False) and not getattr(model_data, "is_blend_on_host", False):
            # the song and its stems were being summed on the card (short enough to sit there, see
            # MDXCSeparator.blend_device and MDXSeparator.blend_on_host): they go to main memory first. The
            # same samples, and nothing else of the run changes
            model_data.is_blend_on_host = True
            model_data.blend_on_device = False
            return Change("the song and its stems kept in main memory")
        batch = int(getattr(model_data, "mdx_batch_size", 1) or 1)
        if batch > 1:
            model_data.mdx_batch_size = max(1, batch // 2)
            return _change(tr_noop("batch size {mdx_batch_size}"), mdx_batch_size=model_data.mdx_batch_size)
        if not allow_result_change:
            return None
        segment = getattr(model_data, "mdx_segment_size", c.DEF_OPT)
        if getattr(model_data, "is_force_mdx_c_seg_def", False) or segment == c.DEF_OPT:
            # the model's own (often eight seconds or more) to a few seconds
            model_data.is_force_mdx_c_seg_def = False
            model_data.mdx_segment_size = CONSERVATIVE_MDX_SEGMENT
            return _change(tr_noop("segment size {mdx_segment_size}"), mdx_segment_size=CONSERVATIVE_MDX_SEGMENT)
        try:
            segment = int(segment)
        except (TypeError, ValueError):
            return None
        if segment > 64:
            model_data.mdx_segment_size = max(64, segment // 2)
            return _change(tr_noop("segment size {mdx_segment_size}"), mdx_segment_size=model_data.mdx_segment_size)
        return None
    if method == c.DEMUCS_ARCH_TYPE:
        if not allow_result_change:
            return None
        if not getattr(model_data, "is_split_mode", True):
            model_data.is_split_mode = True
            return _change(tr_noop("split mode on"))
        segment = getattr(model_data, "segment", c.DEF_OPT)
        if segment == c.DEF_OPT:
            model_data.segment = "5"
            return _change(tr_noop("segment {segment} seconds"), segment=model_data.segment)
        try:
            seconds = float(segment)
        except (TypeError, ValueError):
            return None
        if seconds > 2:
            model_data.segment = str(int(max(2, seconds // 2)))
            return _change(tr_noop("segment {segment} seconds"), segment=model_data.segment)
        return None
    return None


OOM_PERMISSION_QUESTION = tr_noop("The device ran out of memory. The run can go on with {change}, which changes where "
                           "the song is cut into pieces and so the result, a little. Continue with {change}? "
                           "(No stops the run. The Conservative Memory profile in Settings > General sets "
                           "smaller pieces for every run.)")


def performance_one_line(error: BaseException) -> str:
    """The error's class and first line, for the Process Log (uvr6.inference.recovery has the same)."""
    first = str(error).strip().splitlines()
    text = f"{type(error).__name__}: {first[0]}" if first else type(error).__name__
    return text if len(text) <= 160 else text[:157] + "..."


def someone_to_ask(reporter) -> bool:
    """Whether a reporter's ``confirm`` reaches a person. The plain reporter's own answers no for nobody (the
    command line tool, the stem cache behind AutoMashup and Practice), and so does the window's without its
    prompt: that no is nobody's decision, and a run it ends on may still go to the CPU."""
    if reporter is None or getattr(reporter, "confirm", None) is None:
        return False
    try:
        flag = getattr(reporter, "can_confirm", None)
        if flag is not None:
            return bool(flag() if callable(flag) else flag)
        from uvr6.inference.progress import ProgressReporter

        return getattr(type(reporter), "confirm", None) is not ProgressReporter.confirm
    except Exception:  # noqa: BLE001
        return True


def oom_fallback(run, model_data, reporter=None, clear_cache=None, retries: int = OOM_MAX_RETRIES):
    """``_oom_steps`` for one model's run, with the memory guard looked after around it: a model that needed
    the guard off on an earlier file starts without it (no failed run first), and a guard lifted for this
    model is put back when its run is over, so the next model or file of the job is guarded again."""
    try:
        from uvr6.inference import gpu_guard

        if getattr(model_data, "needs_lent_memory", False):
            gpu_guard.lift_memory()
    except Exception:  # noqa: BLE001
        pass
    try:
        return _oom_steps(run, model_data, reporter=reporter, clear_cache=clear_cache, retries=retries)
    finally:
        try:
            from uvr6.inference import gpu_guard

            gpu_guard.restore_memory()
        except Exception:  # noqa: BLE001
            pass


def _oom_steps(run, model_data, reporter=None, clear_cache=None, retries: int = OOM_MAX_RETRIES):
    """Run ``run()``; on an out of memory error purge the allocator, reduce the model's memory
    settings and run again, up to ``retries`` times, telling the console each time. The batch
    sizes step down on their own (the same audio either way). A step that would change the result
    (a segment size, Demucs' split mode) is taken only when the reporter's ``confirm`` says the
    user agreed; without a user to ask the error passes through. Other errors pass straight
    through, and so does the last out of memory error when nothing is left to reduce."""
    attempt = 0
    while True:
        try:
            return run()
        except Exception as error:
            if not is_oom_error(error) or attempt >= retries:
                raise
            # the frames of the failed run still hold its tensors through the error's traceback, so the
            # purge below would free nothing of them: their variables are let go first (the lines of the
            # traceback stay for the log)
            try:
                import traceback

                traceback.clear_frames(error.__traceback__)
            except Exception:
                pass
            if clear_cache is not None:
                try:
                    clear_cache()
                except Exception:
                    pass
            # the model that ran out of memory: the one the error names (a secondary model, the vocal
            # splitter, the pre-process model of this run), else the model run here
            target = getattr(error, "uvr_model_data", None) or model_data
            change = reduce_memory(target, allow_result_change=False)
            if change is None:
                # the batch is one and the card is still full inside the memory guard Auto put on: the guard
                # comes off, so Windows may lend the card system memory. Slower, the same result, and no
                # question to the user (never an out of memory error where system
                # memory would have done)
                try:
                    from uvr6.inference import gpu_guard

                    if gpu_guard.lift_memory():
                        change = Change("system memory lent to the graphics card (slower, the same result)")
                        for needs in (target, model_data):
                            try:
                                needs.needs_lent_memory = True      # its next file starts without the guard
                            except Exception:  # noqa: BLE001
                                pass
                        if clear_cache is not None:
                            clear_cache()       # a session made inside the guard is made again without it
                except Exception:
                    pass
            if change is None:
                # only a result changing step is left: the user decides (never silently)
                import copy

                trial = copy.copy(target)
                proposed = reduce_memory(trial, allow_result_change=True)
                if proposed is None:
                    raise
                if target is not model_data and getattr(target, "model_basename", None):
                    proposed = _for_model(proposed, target.model_basename)
                ask = getattr(reporter, "confirm", None)
                if ask is None or not ask(tr(OOM_PERMISSION_QUESTION).format(change=_shown(proposed))):
                    from uvr6.inference import process_log

                    process_log.LOG.line(f"fallback: out of memory, {proposed} would change the result and was not taken")
                    if ask is not None and someone_to_ask(reporter):
                        # the user was asked and said no, and the question told them no stops the run: the
                        # run is not taken to the CPU behind their back (recovery.run_model_with_recovery)
                        try:
                            error.uvr_oom_declined = True
                        except Exception:
                            pass
                    if reporter is not None:
                        from uvr6.inference import messages as M
                        from uvr6.inference import progress

                        reporter.write_to_console(f"\n{tr(M.OUT_OF_MEMORY_STOP)}\n", "")
                        progress.detail(reporter, f"Out of memory: {proposed} would change the result and was not taken.")
                    raise
                change = reduce_memory(target, allow_result_change=True)
            if target is not model_data and getattr(target, "model_basename", None):
                change = f"{change} for {target.model_basename}"
            attempt += 1
            text = f"Out of memory: retrying with {change}.\n"
            log.warning("out of memory, retry %d with %s", attempt, change)
            from uvr6.inference import process_log

            process_log.LOG.line(f"fallback: out of memory ({performance_one_line(error)}), retrying with {change}")
            if reporter is not None:
                from uvr6.inference import recovery

                from uvr6.inference import messages as M
                from uvr6.inference import progress

                progress.detail(reporter, text.strip())
                recovery.restart_lines(reporter, tr(M.OUT_OF_MEMORY_RETRY), str(getattr(model_data, "model_basename", "") or ""))
                progress.point_to_log(reporter)


def _for_model(change, model_basename: str) -> Change:
    """The step of a chained model (a secondary model, the vocal splitter): "... for <model>"."""
    said = Change(f"{change} for {model_basename}")
    said.shown = tr("{change} for {model_basename}").format(change=_shown(change), model_basename=model_basename)
    return said


__all__ = ["PROFILES", "PROFILE_AUTO", "PROFILE_CONSERVATIVE", "PROFILE_THROUGHPUT", "PROFILE_CUSTOM", "MEMORY_KEYS",
           "ALL_MEMORY_KEYS", "DeviceInfo", "ProfilePlan", "detect_device", "system_ram_bytes", "plan", "apply",
           "decided_keys", "is_oom_error", "reduce_memory", "oom_fallback", "OOM_PERMISSION_QUESTION", "TIERS", "GIB",
           "VR_BATCH", "MDXC_BATCH", "KEEP", "BACKEND_CUDA", "BACKEND_MPS", "BACKEND_DIRECTML", "BACKEND_DEFAULT",
           "POLICY_NOTES", "table_backend", "batch_for"]
