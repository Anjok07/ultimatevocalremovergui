"""The performance profile's locks on the boxes it decides (one helper for every window).

A performance profile (uvr6.inference.performance) takes over a few memory settings: the VR batch
size, the MDX23C and Roformer batch size, the MDX segment size and the Demucs segment under
Conservative Memory, the Apollo chunk size. The box of a setting the profile decides is shown
disabled wherever it is, with the profile's value in its Help Hint, and Custom frees it. The batch
sizes are on the Settings Guide pages, so the
same lock applies there: the drawer, the VR, MDX-Net and Demucs pages and the Apollo drawer all
call ``apply_profile_locks`` with their own boxes.

The lock line rides on the Help Hint as a detail (``HoverHint.set_detail``), so the hint itself comes
back when the profile frees the box.
"""
from __future__ import annotations

from PySide6.QtWidgets import QWidget

from uvr6 import constants as c
from uvr6.ui.i18n import tr


def profile_plan(ctx):
    """The profile name and what it decides on the device a run would use now: the probed GPU when
    GPU Conversion is on, else the CPU (where Auto and Maximum Throughput decide nothing)."""
    from uvr6.inference import performance as P

    profile = str(getattr(ctx.settings, "performance_profile", P.PROFILE_AUTO) or P.PROFILE_AUTO)
    gpu = getattr(ctx, "gpu_device_info", None)
    device = gpu if (gpu is not None and bool(ctx.settings.is_gpu_conversion)) else P.DeviceInfo()
    return profile, P.plan(profile, device)


def lock_line(profile: str, value) -> str:
    """The line a locked box shows: which profile decided it and what it chose."""
    shown = tr("Default") if value == c.DEF_OPT else str(value)
    return tr("Set by the {0} performance profile: {1}. Choose Custom in Settings > General to set it yourself.").format(
        tr(profile), shown)


def apply_profile_locks(ctx, boxes: dict) -> dict:
    """Lock or free every box in ``boxes`` (setting key -> (control, label or None)).

    A decided key's control and label are disabled and the control's hint carries the lock line.
    A free key's control is enabled and its hint is the plain one. Returns the decided values."""
    profile, chosen = profile_plan(ctx)
    for key, (control, label) in boxes.items():
        decided = key in chosen.values
        for widget in (control, label):
            if isinstance(widget, QWidget):
                widget.setEnabled(not decided)
        if decided:
            line = lock_line(profile, chosen.values[key])
            ctx.hints.set_detail(control, lambda text=line: text)
        else:
            ctx.hints.set_detail(control, None)
    return dict(chosen.values)


__all__ = ["apply_profile_locks", "profile_plan", "lock_line"]
