"""Polar positional embeddings (PoPE) for the Polarformer flavour of BS-Roformer.

Ported from PoPE-pytorch by Phil Wang (lucidrains), https://github.com/lucidrains/PoPE-pytorch,
MIT licence (Copyright (c) 2026 Phil Wang). Only the plain (non fused) path is here: the
``PoPE`` module (``pope.py``) and the arithmetic of ``apply_pope_to_qk`` plus the SDPA call of
``flash_attn_with_pope`` (``attention.py``). The Triton kernels, the mixed position handling,
the masks, the causal and decode cases and the partial rotation are not needed by the
Polarformer checkpoints and are left out.

The math, as the reference does it for queries and keys of shape (batch, heads, n, d):

* ``freqs[i, j] = i * inv_freqs[j]`` for the positions ``i`` of the sequence, ``bias`` is the
  learned per head key bias clamped to [-2 pi, 0];
* ``q`` and ``k`` become magnitudes through softplus;
* the query is written in Cartesian form with the angle ``freqs``, the key with the angle
  ``freqs + bias``, the cos and sin parts interleaved, so each has 2 d features;
* scaled dot product attention over those features with the caller's scale (the Roformer's
  ``dim_head ** -0.5``, not the doubled width).

``inv_freqs`` is a persistent buffer, as in the reference: the checkpoints carry it and its
values (rounded through float16 in the published Polarformer weights) are the ones the model
was trained with, so they are loaded, never recomputed.
"""
from __future__ import annotations

from math import pi

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from uvr6.archs.device_ops import mps_to_cpu


class PoPE(nn.Module):
    """One set of polar embeddings, shared by every attention layer of one axis (time or frequency)."""

    def __init__(self, dim: int, *, heads: int, theta: float = 10000.0):
        super().__init__()
        inv_freqs = theta ** -(torch.arange(dim).float() / dim)
        self.register_buffer("inv_freqs", inv_freqs)
        self.bias = nn.Parameter(torch.zeros(heads, dim))

    def forward(self, seq_len: int) -> tuple[Tensor, Tensor]:
        """``(freqs, bias)``: the angles of every position (seq_len, dim) and the clamped key bias (heads, dim)."""
        pos = torch.arange(seq_len, device=self.inv_freqs.device, dtype=self.inv_freqs.dtype)
        freqs = torch.einsum("i,j->ij", pos, self.inv_freqs)
        bias = self.bias.clamp(-2.0 * pi, 0.0)
        return freqs, bias


def _interleave(real: Tensor, imag: Tensor) -> Tensor:
    """(..., d) pairs to (..., 2 d) with real and imaginary parts alternating, the reference's
    ``rearrange([a, b], 'two ... d -> ... (d two)')``."""
    return torch.stack((real, imag), dim=-1).flatten(-2)


def apply_pope_to_qk(freqs: Tensor, bias: Tensor, q: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
    """The polar form of ``q`` and ``k`` (batch, heads, n, d) -> (batch, heads, n, 2 d).

    The reference's ``apply_pope_to_qk`` without partial rotation (the Polarformers rotate the
    whole head) and without the complex output option."""
    assert freqs.shape[-1] == q.shape[-1], "PoPE rotates the whole head: inv_freqs must have dim_head entries"
    freqs_with_bias = freqs + bias[:, None, :]
    q = F.softplus(q)
    k = F.softplus(k)
    q = _interleave(q * freqs.cos(), q * freqs.sin())
    k = _interleave(k * freqs_with_bias.cos(), k * freqs_with_bias.sin())
    return q, k


def pope_attention(q: Tensor, k: Tensor, v: Tensor, pos_emb: tuple[Tensor, Tensor], scale: float) -> Tensor:
    """Attention over the polar queries and keys: the reference's ``flash_attn_with_pope`` on its
    plain path (no Triton, no mask, not causal, no dropout), ``F.scaled_dot_product_attention``
    with the caller's softmax scale."""
    freqs, bias = pos_emb
    if q.device.type == "mps":
        # UVR6 on a Mac: two things of this step are wrong on Apple's MPS. softplus of a rearranged
        # view, which q and k are here, gives other numbers (torch 2.11 and torch 2.2.2 alike), and
        # torch 2.11's attention cannot have keys wider than its values. So the whole step runs on
        # the CPU, by the very lines below, and the result goes back to the device.
        q_cpu, k_cpu, v_cpu, freqs_cpu, bias_cpu = mps_to_cpu(q, k, v, freqs, bias)
        return pope_attention(q_cpu, k_cpu, v_cpu, (freqs_cpu, bias_cpu), scale).to(q.device)
    q_pope, k_pope = apply_pope_to_qk(freqs, bias, q, k)
    v_dtype = v.dtype
    v_dim = v.shape[-1]
    if q_pope.dtype != v.dtype:
        v = v.to(q_pope.dtype)
    out = F.scaled_dot_product_attention(q_pope, k_pope, v, scale=scale)
    # the reference's guard for the MPS SDPA bug (torch 2.9.1, no_grad only): the output takes the
    # query width (2 d) instead of the value width (d), its first d features are the right ones.
    # A no-op everywhere the shapes agree.
    if out.shape[-1] != v_dim:
        out = out[..., :v_dim]
    return out.to(v_dtype)


__all__ = ["PoPE", "apply_pope_to_qk", "pope_attention"]
