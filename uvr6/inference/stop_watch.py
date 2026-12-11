"""Stop between a network's layers.

The backends look for Stop once per chunk or batch. On a fast card that is a fraction of a second,
on the CPU, on a slow device or with a large batch one chunk can take many seconds, and Stop would
wait for it. For the length of a run, a hook that torch calls before every module's
forward looks at the run's cancel token and unwinds the run with the same ``CancelledError`` the
chunk loops raise. A network is made of hundreds of modules, so Stop is seen within one layer.

Nothing about a run that is not stopped changes: the hook reads a flag and returns. It is torch's
own ``register_module_forward_pre_hook``, installed at a run's start and removed at its end. A
network that does not run through torch modules (ONNX Runtime) is not reached, and keeps stopping
between chunks.
"""
from __future__ import annotations

import logging
import sys

from uvr6.inference.progress import CancelledError

log = logging.getLogger(__name__)


class Watch:
    """The installed hook of one run. ``stop()`` removes it (safe to call more than once)."""

    def __init__(self, handle=None):
        self._handle = handle

    @property
    def active(self) -> bool:
        return self._handle is not None

    def stop(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            try:
                handle.remove()
            except Exception as e:  # noqa: BLE001
                log.debug("the stop hook could not be removed: %s", e)


def start(token, load_torch: bool = True) -> Watch:
    """Watch ``token`` (a ``CancelToken``) from inside every torch module's forward until the
    returned Watch is stopped. With ``load_torch`` False the hook is only installed when torch is
    already loaded (a tool that needs no network never loads it for this). Never raises."""
    try:
        if not load_torch and "torch" not in sys.modules:
            return Watch()
        from torch.nn.modules.module import register_module_forward_pre_hook

        event = getattr(token, "_event", None)
        is_set = event.is_set if event is not None else (lambda: bool(token.is_cancelled))

        def look_for_stop(_module, _args):
            if is_set():
                raise CancelledError()

        return Watch(register_module_forward_pre_hook(look_for_stop))
    except Exception as e:  # noqa: BLE001 (a torch without the hook: Stop works between chunks)
        log.debug("no stop hook for this run: %s", e)
        return Watch()
