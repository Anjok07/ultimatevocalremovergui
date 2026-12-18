"""DirectML works through a network in steps, so the graphics card never has too much waiting for it.

torch-directml takes a network's operations much faster than a card runs them, and keeps the memory of every
one that has not run yet. On an RX 580 the card's memory went from 2 GB to 8 GB that way, Windows ended the
display driver in the middle of a run (Inst HQ 3 every time, VR now and then), and some VR runs came back with
a few wrong seconds and no error. UVR5 took each chunk with an older torch-directml and had neither. With the
card finished after each layer the same runs passed and their samples were the processor's (17 December 2026).

So UVR counts what the layers give, and once that is STEP_BYTES or STEP_LAYERS it reads one number back, which
waits until the card has done everything asked so far. VR models need smaller steps (``vr_steps``): with 1 GB
they still came back wrong on that card, with 256 MB 14 of 14 runs were right. No sample is touched. The hook is installed only once
torch-directml was loaded: no other copy of UVR ever has it, and a tensor on another device is passed by.
``UVR_DIRECTML_STEP_MB`` sets another size for a test, 0 turns it off.
"""
from __future__ import annotations

import os
from contextlib import contextmanager

import torch

DIRECTML = "privateuseone"
STEP_BYTES = 1024 * 1024 * 1024
VR_STEP_BYTES = 256 * 1024 * 1024
STEP_LAYERS = 32

_waiting = [0, 0]           # the bytes and the layers asked of the card since it last finished
_step = [STEP_BYTES]         # the step in force now, VR_STEP_BYTES while a VR model runs
_installed = None


def _first_tensor(output):
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (list, tuple)):
        for item in output:
            found = _first_tensor(item)
            if found is not None:
                return found
    return None


def step_bytes() -> int:
    try:
        return max(0, int(float(os.environ["UVR_DIRECTML_STEP_MB"]) * 1024 * 1024))
    except (KeyError, ValueError, OverflowError):
        return _step[0]


@contextmanager
def vr_steps():
    """The smaller steps, for as long as a VR model runs. Nothing on a copy of UVR without the hook."""
    before, _step[0] = _step[0], VR_STEP_BYTES
    try:
        yield
    finally:
        _step[0] = before


def finish(tensor: torch.Tensor) -> None:
    """Wait until the card has done everything it was asked so far."""
    _waiting[:] = [0, 0]
    tensor.detach().reshape(-1)[:1].cpu()


def _hook(device_type: str):
    def after_layer(module, _inputs, output):
        if module._modules:                 # only the layers themselves, not what holds them
            return
        tensor = _first_tensor(output)
        if tensor is None or tensor.device.type != device_type or not tensor.numel():
            return
        _waiting[0] += tensor.numel() * tensor.element_size()
        _waiting[1] += 1
        if _waiting[0] >= step_bytes() or _waiting[1] >= STEP_LAYERS:
            finish(tensor)
    return after_layer


def install(device_type: str = DIRECTML):
    """Put the hook on every network of this process, once. Returns its handle, None when it is turned off."""
    global _installed
    if _installed is None and step_bytes():
        _waiting[:] = [0, 0]
        _installed = torch.nn.modules.module.register_module_forward_hook(_hook(device_type))
    return _installed


def remove() -> None:
    global _installed
    if _installed is not None:
        _installed.remove()
        _installed = None
