"""The flow matching sampler of ``universr/flow``: the source noise, the two vector field wrappers
(plain and classifier free guided) and a fixed grid integrator written to do what torchdiffeq
0.2.5's ``odeint(method="euler" | "midpoint" | "rk4")`` does over a given time grid, operation for
operation, so the samples match the original's solver to the bit.

torchdiffeq's fixed grid solvers (``fixed_grid.py``, ``rk_common.py``, ``solvers.py``) step from each
grid time to the next with ``dt = t1 - t0``: Euler adds ``dt * f(t0, y0)``, Midpoint evaluates at
``y0 + f0 * (0.5 * dt)`` and adds ``dt * f(t0 + 0.5 * dt, y_mid)``, and ``rk4`` is the 3/8 rule
(``rk4_alt_step_func``) whose last stage is evaluated at the grid time ``t1`` itself. The function
sees the time as a scalar tensor of the state's dtype (its ``_PerturbFunc`` wrapper casts it so),
and the solution at a grid time is the step's result. torchdiffeq is not needed at runtime.
"""
from __future__ import annotations

from typing import Callable

import torch

METHODS = ("euler", "midpoint", "rk4")
_ONE_THIRD = 1 / 3
_TWO_THIRDS = 2 / 3


def sample_source(shape_ref: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """``OriginalCFMPath.sample_source``: standard normal noise shaped, typed and placed like the
    reference tensor, drawn from ``generator`` when one is given."""
    return torch.randn(shape_ref.shape, dtype=shape_ref.dtype, device=shape_ref.device, generator=generator)


class VectorFieldODE:
    """``drift(xt, t) = net(xt, t, y, sr_values)``."""

    def __init__(self, net, y, sr_values):
        self.net = net
        self.y = y
        self.sr_values = sr_values

    def drift(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(xt, t, self.y, self.sr_values)


class CFGVectorFieldODE(VectorFieldODE):
    """Classifier free guidance: the conditioned field first, the unconditioned one (``y`` None)
    second, combined as ``(1 - g) * unguided + g * guided``."""

    def __init__(self, net, y, sr_values, guidance_scale: float = 1.0):
        super().__init__(net, y, sr_values)
        self.guidance_scale = guidance_scale

    def drift(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        guided = self.net(xt, t, self.y, self.sr_values)
        unguided = self.net(xt, t, None, self.sr_values)
        return (1 - self.guidance_scale) * unguided + self.guidance_scale * guided


def make_ode(net, y, sr_values, guidance_scale: float | None):
    """The reference's choice: guidance above zero means the CFG field, else the plain one."""
    if guidance_scale is not None and guidance_scale > 0:
        return CFGVectorFieldODE(net, y, sr_values, guidance_scale)
    return VectorFieldODE(net, y, sr_values)


def _euler(f, t0, dt, t1, y0):
    return dt * f(t0, y0)


def _midpoint(f, t0, dt, t1, y0):
    half_dt = 0.5 * dt
    f0 = f(t0, y0)
    y_mid = y0 + f0 * half_dt
    return dt * f(t0 + half_dt, y_mid)


def _rk4_alt(f, t0, dt, t1, y0):
    k1 = f(t0, y0)
    k2 = f(t0 + dt * _ONE_THIRD, y0 + dt * k1 * _ONE_THIRD)
    k3 = f(t0 + dt * _TWO_THIRDS, y0 + dt * (k2 - k1 * _ONE_THIRD))
    k4 = f(t1, y0 + dt * (k1 - k2 + k3))
    return (k1 + 3 * (k2 + k3) + k4) * dt * 0.125


_STEPS = {"euler": _euler, "midpoint": _midpoint, "rk4": _rk4_alt}


def integrate(drift: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], x0: torch.Tensor, ts: torch.Tensor,
              method: str = "midpoint", on_step: Callable[[int, int], None] | None = None) -> torch.Tensor:
    """The state at ``ts[-1]`` from ``x0`` at ``ts[0]`` along the grid ``ts`` (increasing, on the
    state's device): ``TorchDiffeqSolver.simulate`` for the three fixed grid methods.

    ``drift(xt, t)`` is called with ``t`` a scalar tensor of the state's dtype. ``on_step(i, n)`` is
    called after each of the ``n`` steps (the progress bar, a cancel check)."""
    if method not in _STEPS:
        raise ValueError(f"the ODE method must be one of {', '.join(METHODS)}, not {method}")
    step = _STEPS[method]
    ts = ts.to(x0.device)
    if ts.ndim != 1 or ts.numel() < 2:
        raise ValueError("the time grid needs at least two points")
    dtype = x0.abs().dtype

    def f(t, y):
        return drift(y, t.to(dtype))

    y0 = x0
    n = ts.numel() - 1
    for i in range(n):
        t0, t1 = ts[i], ts[i + 1]
        dt = t1 - t0
        dy = step(f, t0, dt, t1, y0)
        y0 = y0 + dy
        if on_step is not None:
            on_step(i + 1, n)
    return y0.clone()


def time_grid(steps: int, device=None) -> torch.Tensor:
    """``torch.linspace(0, 1, steps + 1)``: the reference's discretisation."""
    if int(steps) < 1:
        raise ValueError("the ODE needs at least one step")
    return torch.linspace(0, 1, int(steps) + 1, device=device)
