"""AudioSR's diffusion schedule and DDIM sampler (AudioLDM's ``DDPM.register_schedule`` and
``DDIMSampler``), reduced to what inference runs, with the reference's arithmetic.

The reference computes its cosine beta schedule in float64 and registers float32 buffers; the DDIM
sampler then mixes float32 tensors with float64 numpy arrays and reads each step's scalars through
``torch.full``, which rounds them to float32. This module does the same computations in the same
precisions, so the per step scalars are bit identical to the reference's, and the step itself
(v prediction, classifier free guidance, the DDIM update with eta 1) is the reference's formula
operation for operation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


def cosine_betas(n_timestep: int = 1000, cosine_s: float = 8e-3) -> np.ndarray:
    """``make_beta_schedule("cosine")``: float64 betas, the reference's order of operations."""
    timesteps = torch.arange(n_timestep + 1, dtype=torch.float64) / n_timestep + cosine_s
    alphas = timesteps / (1 + cosine_s) * np.pi / 2
    alphas = torch.cos(alphas).pow(2)
    alphas = alphas / alphas[0]
    betas = 1 - alphas[1:] / alphas[:-1]
    return betas.numpy()


@dataclass
class Schedule:
    """The DDPM buffers inference reads (float32, from the float64 schedule)."""
    betas: torch.Tensor
    alphas_cumprod: torch.Tensor
    alphas_cumprod_prev: torch.Tensor
    sqrt_alphas_cumprod: torch.Tensor
    sqrt_one_minus_alphas_cumprod: torch.Tensor

    @classmethod
    def cosine(cls, n_timestep: int = 1000) -> "Schedule":
        betas = cosine_betas(n_timestep)
        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1.0, alphas_cumprod[:-1])
        f32 = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
        return cls(betas=f32(betas), alphas_cumprod=f32(alphas_cumprod), alphas_cumprod_prev=f32(alphas_cumprod_prev),
                   sqrt_alphas_cumprod=f32(np.sqrt(alphas_cumprod)),
                   sqrt_one_minus_alphas_cumprod=f32(np.sqrt(1.0 - alphas_cumprod)))

    @property
    def num_timesteps(self) -> int:
        return int(self.betas.shape[0])

    def to(self, device) -> "Schedule":
        return Schedule(*(t.to(device) for t in (self.betas, self.alphas_cumprod, self.alphas_cumprod_prev,
                                                  self.sqrt_alphas_cumprod, self.sqrt_one_minus_alphas_cumprod)))


def extract_into_tensor(a: torch.Tensor, t: torch.Tensor, x_shape) -> torch.Tensor:
    b = t.shape[0]
    out = a.gather(-1, t).contiguous()
    return out.reshape(b, *((1,) * (len(x_shape) - 1))).contiguous()


def predict_start_from_z_and_v(schedule: Schedule, x_t, t, v):
    return (extract_into_tensor(schedule.sqrt_alphas_cumprod, t, x_t.shape) * x_t
            - extract_into_tensor(schedule.sqrt_one_minus_alphas_cumprod, t, x_t.shape) * v)


def predict_eps_from_z_and_v(schedule: Schedule, x_t, t, v):
    return (extract_into_tensor(schedule.sqrt_alphas_cumprod, t, x_t.shape) * v
            + extract_into_tensor(schedule.sqrt_one_minus_alphas_cumprod, t, x_t.shape) * x_t)


def ddim_timesteps(num_ddim_steps: int, num_ddpm_timesteps: int) -> np.ndarray:
    """``make_ddim_timesteps("uniform")``: every ``num_ddpm // num_ddim``th step, plus one.

    The reference's plus one reaches ``num_ddpm_timesteps`` itself for some step counts (3, 9, 27,
    36, 37, 101 to 111, 251 and up...), one past the end of the schedule, and its sampler then fails
    with an index error. That last step is dropped here, so every count runs. A count the reference
    could run never has such a step, so its timesteps are the reference's exactly."""
    c = max(1, num_ddpm_timesteps // num_ddim_steps)
    steps = np.asarray(list(range(0, num_ddpm_timesteps, c))) + 1
    return steps[steps < num_ddpm_timesteps]


@dataclass
class DDIMParameters:
    """``make_ddim_sampling_parameters``: the per step alphas (float32), the previous alphas (float64
    numpy, as the reference builds them) and the sigmas (float64, from the mixed arithmetic)."""
    timesteps: np.ndarray
    alphas: torch.Tensor
    alphas_prev: np.ndarray
    sigmas: np.ndarray
    sqrt_one_minus_alphas: torch.Tensor

    @classmethod
    def make(cls, schedule: Schedule, num_steps: int, eta: float = 1.0) -> "DDIMParameters":
        steps = ddim_timesteps(num_steps, schedule.num_timesteps)
        alphacums = schedule.alphas_cumprod.cpu()
        alphas = alphacums[steps]                                                      # float32
        alphas_prev = np.asarray([float(alphacums[0])] + alphacums[steps[:-1]].tolist())  # float64
        # The reference evaluates ``(1 - alphas_prev) / (1 - alphas) * (1 - alphas / alphas_prev)`` with
        # ``alphas_prev`` a float64 numpy array and ``alphas`` a float32 tensor. numpy hands the first
        # division to ``Tensor.__rtruediv__``, which torch computes as ``(1 - alphas).reciprocal() *
        # other``: a float32 reciprocal, then promoted to float64. The second division is float64. The
        # square root is numpy's (torch's vectorised float64 sqrt differs by an ulp at some indices).
        # Done the same way here, the float32 sigma a step reads is the reference's at every index: a
        # float64 division instead moves ten of the fifty sigmas by one float32 ulp.
        a_prev = torch.from_numpy(alphas_prev)
        inner = ((1 - alphas).reciprocal() * torch.from_numpy(1 - alphas_prev)) * (1 - alphas / a_prev)  # float64
        sigmas = eta * np.sqrt(inner.numpy())                                                # float64
        sqrt_one_minus_alphas = torch.from_numpy(np.sqrt((1.0 - alphas).numpy()))            # float32, numpy's sqrt as the reference
        return cls(timesteps=steps, alphas=alphas, alphas_prev=alphas_prev, sigmas=sigmas,
                   sqrt_one_minus_alphas=sqrt_one_minus_alphas)


def ddim_step(apply_model, schedule: Schedule, params: DDIMParameters, x: torch.Tensor, cond: torch.Tensor,
              uncond: torch.Tensor, step: int, index: int, guidance_scale: float, noise: torch.Tensor) -> torch.Tensor:
    """One ``p_sample_ddim`` for a v parameterized model with classifier free guidance and eta 1:
    ``apply_model(x, t, condition)`` runs the network, ``noise`` is this step's standard normal draw."""
    b = x.shape[0]
    device = x.device
    t = torch.full((b,), int(step), device=device, dtype=torch.long)
    if guidance_scale == 1.0:
        model_output = apply_model(x, t, cond)
    else:
        model_t = apply_model(x, t, cond)
        model_uncond = apply_model(x, t, uncond)
        model_output = model_uncond + guidance_scale * (model_t - model_uncond)
    e_t = predict_eps_from_z_and_v(schedule, x, t, model_output)
    a_prev = torch.full((b, 1, 1, 1), float(params.alphas_prev[index]), device=device)
    sigma_t = torch.full((b, 1, 1, 1), float(params.sigmas[index]), device=device)
    pred_x0 = predict_start_from_z_and_v(schedule, x, t, model_output)
    dir_xt = (1.0 - a_prev - sigma_t ** 2).sqrt() * e_t
    noise = sigma_t * noise * 1.0
    return a_prev.sqrt() * pred_x0 + dir_xt + noise
