"""Inference augmentation: test time augmentation and shift averaging, shared by every backend.

A backend's core inference maps a mixture (channels, samples) to stems
(..., channels, samples) of the same length. The engine runs that core
several times on transformed copies of the mixture, undoes each transform
on the stems exactly, and averages. Everything is deterministic: the same
input and settings give the same output, pass for pass.

Transforms, each with its exact inverse:

    polarity      x -> -x            stems -> -stems
    channel swap  x[::-1 channels]   stems swapped back (stereo equivariant models only)
    rotation      roll by k samples  stems rolled by -k (BigShifts: the whole input turns by
                                     i * step seconds on pass i, circular on purpose, so a
                                     file shorter than the step is still turned, never cut)

Capabilities are declared by the backend (AugmentCapability): what it can
average over, whether it has test time augmentation of its own (the VR
architecture's half window spectrogram pass, left unchanged) or shift
averaging of its own (Demucs' native shifts, which Standard maps to and
BigShifts replaces, never multiplies).

Policies come from the settings (TTAPolicy, ShiftPolicy) and the plan is
the list of passes: the identity first, then the test time transforms,
each at every rotation. Passes whose effective rotation repeats (a step
that is a multiple of the length, a zero step) are dropped, so a short file
never runs the same pass twice.

None of this changes a model, its chunking, its overlap or its quality
settings: the core runs exactly as it does without augmentation, once per
pass, and the only added arithmetic is the inverse transforms and the mean.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from uvr6 import constants as c
from uvr6.translate import tr

# the Shift Averaging choices, stored by name
SHIFT_OFF = "Off"
SHIFT_STANDARD = "Standard"
SHIFT_BIGSHIFTS = "BigShifts"
SHIFT_MODES = (SHIFT_OFF, SHIFT_STANDARD, SHIFT_BIGSHIFTS)
DEFAULT_BIGSHIFTS_PASSES = 3
DEFAULT_SHIFT_STEP_SECONDS = 1.0
MAX_BIGSHIFTS_PASSES = 20


@dataclass(frozen=True)
class AugmentCapability:
    """What a backend can be augmented with."""

    name: str
    polarity: bool = False          # the sign flip pass makes sense (the core is close to sign equivariant)
    channel_swap: bool = False      # the model treats the two channels alike (swap in, swap out)
    rotation: bool = False          # the core takes any length and keeps it: whole input rotations work
    native_tta: bool = False        # the backend has test time augmentation of its own (VR)
    native_shifts: bool = False     # the backend has shift averaging of its own (Demucs)
    denoise_flip: bool = False      # the backend offers the -model(-x) denoise option itself (MDX-Net)


# The backends, by architecture. The VR architecture keeps UVR5's spectrogram TTA. MDX-Net's
# denoise option is already a polarity average, so its TTA swaps channels and adds the polarity
# pass only when that option is off. The MDX23C style models (MDX23C, the Roformers, SCNet,
# Bandit) and Demucs are time domain in and out and treat the channels alike.
CAPABILITIES: dict[str, AugmentCapability] = {
    # VR works band by band on spectrograms it builds from the file itself: its own TTA stays, and
    # whole input rotations are not offered (the bands are resampled copies of the file)
    c.VR_ARCH_TYPE: AugmentCapability(c.VR_ARCH_TYPE, polarity=False, channel_swap=False, rotation=False, native_tta=True),
    c.MDX_ARCH_TYPE: AugmentCapability(c.MDX_ARCH_TYPE, polarity=True, channel_swap=True, rotation=True, denoise_flip=True),
    "MDX23C": AugmentCapability("MDX23C", polarity=True, channel_swap=True, rotation=True),
    c.DEMUCS_ARCH_TYPE: AugmentCapability(c.DEMUCS_ARCH_TYPE, polarity=True, channel_swap=True, rotation=True, native_shifts=True),
    "Apollo": AugmentCapability("Apollo", polarity=False, channel_swap=True, rotation=False),
}


def capability_for(arch: str, is_mdx_c: bool = False, family: str | None = None) -> AugmentCapability:
    """The capability of a backend: a family's own entry when it declared one (``family`` is the
    family's name: a new family registers ``CAPABILITIES[name]`` and the drawer follows), else the
    architecture's (MDX23C style models under MDX-Net have their own)."""
    if family and family in CAPABILITIES:
        return CAPABILITIES[family]
    if arch == c.MDX_ARCH_TYPE and is_mdx_c:
        return CAPABILITIES["MDX23C"]
    return CAPABILITIES.get(arch, AugmentCapability(arch))


@dataclass(frozen=True)
class Transform:
    """One reversible transform of the mixture: a sign, a channel swap and a rotation in samples."""

    polarity: bool = False
    swap: bool = False
    rotation: int = 0

    def describe(self) -> str:
        bits = []
        if self.polarity:
            bits.append("polarity")
        if self.swap:
            bits.append("swap")
        if self.rotation:
            bits.append(f"rotate {self.rotation}")
        return "+".join(bits) or "identity"

    def apply(self, mix: np.ndarray) -> np.ndarray:
        """The transformed mixture (channels, samples). The identity returns the array itself."""
        out = mix
        if self.rotation:
            out = np.roll(out, self.rotation, axis=-1)
        if self.swap and out.shape[0] == 2:
            out = out[::-1]
        if self.polarity:
            out = -out
        return np.ascontiguousarray(out) if out is not mix else mix

    def invert(self, stems: np.ndarray) -> np.ndarray:
        """The stems (..., channels, samples) of a transformed mixture, put back."""
        out = stems
        if self.polarity:
            out = -out
        if self.swap and out.shape[-2] == 2:
            out = np.flip(out, axis=-2)
        if self.rotation:
            out = np.roll(out, -self.rotation, axis=-1)
        return out

    def accumulate_inverted(self, total: np.ndarray, stems: np.ndarray) -> None:
        """``total += self.invert(stems)`` without the copies ``invert`` makes (a stems sized array
        for the sign flip and another for the rotation, both alive next to the stems and the sum).

        The sign flip becomes a subtraction (a - b and a + (-b) are the same IEEE operation), the
        channel swap a flipped view, and the rotation by k two slice adds, because
        np.roll(x, -k)[..., i] is x[..., (i + k) % n]. Every element of ``total`` receives
        exactly one addition from the same source element as with ``invert``, so the sum is bit
        identical. ``total`` is the running sum of the engine: single precision, the stems' shape."""
        n = total.shape[-1]
        src = np.flip(stems, axis=-2) if (self.swap and stems.shape[-2] == 2) else stems
        op = np.subtract if self.polarity else np.add
        k = self.rotation % n if (self.rotation and n) else 0
        if k == 0:
            op(total, src, out=total)
        else:
            op(total[..., :n - k], src[..., k:], out=total[..., :n - k])
            op(total[..., n - k:], src[..., :k], out=total[..., n - k:])


@dataclass
class TTAPolicy:
    enabled: bool = False
    polarity: bool = True       # include the sign flip pass where the backend allows it
    channel_swap: bool = True   # include the swap pass where the backend allows it

    @classmethod
    def from_settings(cls, settings) -> "TTAPolicy":
        return cls(enabled=bool(getattr(settings, "is_tta", False)))


@dataclass
class ShiftPolicy:
    mode: str = SHIFT_STANDARD
    passes: int = DEFAULT_BIGSHIFTS_PASSES
    step_seconds: float = DEFAULT_SHIFT_STEP_SECONDS
    sample_rate: int = 44100

    @classmethod
    def from_settings(cls, settings, sample_rate: int = 44100) -> "ShiftPolicy":
        mode = str(getattr(settings, "shift_averaging", SHIFT_STANDARD) or SHIFT_STANDARD)
        if mode not in SHIFT_MODES:
            mode = SHIFT_STANDARD
        try:
            passes = int(float(getattr(settings, "bigshifts_passes", DEFAULT_BIGSHIFTS_PASSES)))
        except (TypeError, ValueError):
            passes = DEFAULT_BIGSHIFTS_PASSES
        try:
            step = float(getattr(settings, "bigshifts_step", DEFAULT_SHIFT_STEP_SECONDS))
        except (TypeError, ValueError):
            step = DEFAULT_SHIFT_STEP_SECONDS
        return cls(mode=mode, passes=max(1, min(MAX_BIGSHIFTS_PASSES, passes)), step_seconds=max(0.0, step),
                   sample_rate=int(sample_rate))

    @property
    def is_bigshifts(self) -> bool:
        return self.mode == SHIFT_BIGSHIFTS and self.passes > 1 and self.step_seconds > 0

    def rotations(self, n_samples: int) -> list[int]:
        """The rotation of every BigShifts pass in samples, duplicates dropped: pass i turns the
        input by i * step, taken modulo the length (a step longer than the file still turns it)."""
        if not self.is_bigshifts or n_samples <= 0:
            return [0]
        step = int(round(self.step_seconds * self.sample_rate))
        seen: list[int] = []
        for i in range(self.passes):
            k = (i * step) % n_samples
            if k not in seen:
                seen.append(k)
        return seen


@dataclass
class AugmentPlan:
    transforms: list[Transform] = field(default_factory=lambda: [Transform()])

    @property
    def passes(self) -> int:
        return len(self.transforms)

    def describe(self) -> str:
        return ", ".join(t.describe() for t in self.transforms)


def build_plan(capability: AugmentCapability, tta: TTAPolicy, shift: ShiftPolicy, n_samples: int,
               denoise_on: bool = False) -> AugmentPlan:
    """The passes to run: every test time transform at every rotation, the identity first."""
    flips: list[tuple[bool, bool]] = [(False, False)]
    if tta.enabled and not capability.native_tta:
        if tta.channel_swap and capability.channel_swap:
            flips.append((False, True))
        if tta.polarity and capability.polarity and not (capability.denoise_flip and denoise_on):
            flips.append((True, False))
    rotations = shift.rotations(n_samples) if capability.rotation else [0]
    transforms = [Transform(polarity=p, swap=s, rotation=k) for k in rotations for (p, s) in flips]
    return AugmentPlan(transforms)


class InferenceAugmentationEngine:
    """Runs a backend's core once per pass of the plan and averages the inverted results."""

    def __init__(self, capability: AugmentCapability, tta: TTAPolicy | None = None, shift: ShiftPolicy | None = None,
                 denoise_on: bool = False, on_pass: Callable[[int, int, Transform], None] | None = None):
        self.capability = capability
        self.tta = tta or TTAPolicy()
        self.shift = shift or ShiftPolicy()
        self.denoise_on = denoise_on
        self.on_pass = on_pass
        self.last_plan: AugmentPlan | None = None

    def plan(self, n_samples: int) -> AugmentPlan:
        self.last_plan = build_plan(self.capability, self.tta, self.shift, n_samples, self.denoise_on)
        return self.last_plan

    @property
    def native_shifts_allowed(self) -> bool:
        """Demucs style native shift averaging runs only in the Standard mode: BigShifts replaces it,
        Off turns it off, and the two are never multiplied."""
        return self.shift.mode == SHIFT_STANDARD

    def run(self, mix: np.ndarray, core: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """``core`` maps (channels, samples) to stems (..., channels, samples) of the same length.
        One pass runs the core directly: no copy, no arithmetic, the same result as without
        the engine."""
        mix = np.asarray(mix)
        plan = self.plan(mix.shape[-1])
        if plan.passes == 1:
            if self.on_pass:
                self.on_pass(0, 1, plan.transforms[0])
            return core(mix)
        total = None
        for index, transform in enumerate(plan.transforms):
            if self.on_pass:
                self.on_pass(index, plan.passes, transform)
            stems = np.asarray(core(transform.apply(mix)))
            if stems.shape[-1] != mix.shape[-1]:
                raise ValueError(f"the core changed the length ({stems.shape[-1]} for {mix.shape[-1]} samples)")
            if total is None:
                # the first pass (the identity) starts the sum. The running sum is single
                # precision: one extra array of the stems' size, which for a long track is the
                # same as the stems themselves (a double sum would be twice that)
                total = np.array(transform.invert(stems), dtype=np.float32)
            else:
                # the inverse transform is folded into the addition: no copy of the stems per pass
                transform.accumulate_inverted(total, stems)
            del stems
        total /= np.float32(plan.passes)
        return total


def estimate_passes(capability: AugmentCapability, tta: TTAPolicy, shift: ShiftPolicy, native_shifts: int = 0,
                    denoise_on: bool = False) -> int:
    """How many times the network runs per file with these settings: the engine's
    passes (the test time transforms at every rotation, for a long file: no rotation repeats) times
    what the backend does on its own with the same switches (VR's own half window TTA pass, Demucs'
    native shifts in the Standard mode, MDX-Net's Denoise Output running the model on the inverted
    song as well). An estimate for the user, never a plan: the engine still decides pass by pass."""
    plan = build_plan(capability, tta, shift, 10 ** 9, denoise_on)
    passes = plan.passes
    if capability.native_tta and tta.enabled:
        passes *= 2
    if capability.native_shifts and shift.mode == SHIFT_STANDARD:
        passes *= max(1, int(native_shifts))
    if capability.denoise_flip and denoise_on:
        passes *= 2
    return max(1, passes)


def describe_policy(capability: AugmentCapability, tta: TTAPolicy, shift: ShiftPolicy, n_samples: int,
                    denoise_on: bool = False) -> str:
    """One console line: what the augmentation will do for this file."""
    plan = build_plan(capability, tta, shift, n_samples, denoise_on)
    parts = []
    if tta.enabled:
        parts.append(tr("TTA (the model's own)") if capability.native_tta else tr("TTA"))
    if shift.is_bigshifts and capability.rotation:
        parts.append(tr("BigShifts {count} x {step:g} s").format(count=len(shift.rotations(n_samples)), step=shift.step_seconds))
    elif shift.mode == SHIFT_OFF and capability.native_shifts:
        parts.append(tr("shifts off"))
    if not parts:
        return ""
    if plan.passes != 1:
        return tr("{parts}: {passes} passes").format(parts=", ".join(parts), passes=plan.passes)
    return tr("{parts}: {passes} pass").format(parts=", ".join(parts), passes=plan.passes)


__all__ = [
    "AugmentCapability", "CAPABILITIES", "capability_for", "Transform", "TTAPolicy", "ShiftPolicy", "AugmentPlan",
    "build_plan", "InferenceAugmentationEngine", "describe_policy", "estimate_passes", "SHIFT_OFF", "SHIFT_STANDARD", "SHIFT_BIGSHIFTS",
    "SHIFT_MODES", "DEFAULT_BIGSHIFTS_PASSES", "DEFAULT_SHIFT_STEP_SECONDS", "MAX_BIGSHIFTS_PASSES",
]
