"""Causal streaming transformer for MuScriptor inference (MIT License, see LICENSE in this folder)."""
from __future__ import annotations

import torch
import torch.nn as nn
from einops import rearrange
from torch.nn import functional as F

from uvr6.archs.device_ops import attention_math, sdp_kernel
from uvr6.archs.muscriptor.streaming import ModelState, State, StatefulModule

_math_only_answer: bool | None = None


def _math_only() -> bool:
    """Whether this is torch's ROCm build on Windows, whose fast attention kernels do not run
    float32 (``uvr6.inference.amd_setup``). Asked once per process."""
    global _math_only_answer
    if _math_only_answer is None:
        try:
            from uvr6.inference import amd_setup

            _math_only_answer = bool(amd_setup.math_attention_only())
        except Exception:  # noqa: BLE001 (no answer means torch's own choice)
            _math_only_answer = False
    return _math_only_answer


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool = False) -> torch.Tensor:
    """Scaled dot product attention by the route the device needs (UVR's addition, the route the
    Roformers in this tree take).

    The CPU and CUDA call torch's function exactly as the package does. A DirectML tensor takes
    the written out formula of torch's math kernel (torch-directml cannot run the function, and
    this model's attention weights are a few megabytes, far below DirectML's 4 GB per tensor).
    A CUDA tensor of the ROCm build on Windows asks for the plain math kernel by name.
    """
    if q.device.type == "privateuseone":
        return attention_math(q, k, v, is_causal=is_causal)
    if q.is_cuda and _math_only():
        with sdp_kernel():
            return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, dropout_p=0.0)
    if is_causal:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
    return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)


def create_sin_embedding(
    positions: torch.Tensor,
    dim: int,
    max_period: float = 10000,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    assert dim % 2 == 0
    half_dim = dim // 2
    positions = positions.to(dtype)
    adim = torch.arange(half_dim, device=positions.device, dtype=dtype).view(1, 1, -1)
    max_period_tensor = torch.full([], max_period, device=positions.device, dtype=dtype)
    phase = positions / (max_period_tensor ** (adim / (half_dim - 1)))
    return torch.cat([torch.cos(phase), torch.sin(phase)], dim=-1)


class StreamingMultiheadAttention(StatefulModule):
    """Causal multi head self attention with a preallocated key and value cache."""

    def __init__(self, embed_dim: int, num_heads: int, device=None, dtype=None):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dim_per_head = embed_dim // num_heads

        in_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=False, **factory_kwargs)
        self.in_proj_weight = in_proj.weight
        self.in_proj_bias = in_proj.bias
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False, **factory_kwargs)

    def init_state(self, batch_size: int, sequence_length: int) -> State:
        weight = self.in_proj_weight
        return {
            "cache": torch.full(
                (2, batch_size, sequence_length, self.num_heads, self.dim_per_head),
                float("nan"),
                device=weight.device,
                dtype=weight.dtype,
            ),
            # Kept as a plain host int: it is advanced deterministically by the host side
            # generate loop, and reading it from a device tensor would force a GPU sync per
            # layer per decode step.
            "offset": 0,
        }

    def increment_step(self, state: State, increment: int = 1) -> None:
        state["offset"] = state["offset"] + increment

    def _complete_kv(self, k, v, state: State | None):
        if state is None:
            return k, v
        cache = state["cache"]
        end = state["offset"]
        T = k.shape[1]
        cache[0, :, end:end + T] = k
        cache[1, :, end:end + T] = v
        return cache[0, :, :end + T], cache[1, :, :end + T]

    def forward(self, query: torch.Tensor, model_state: ModelState | None = None):
        state = self.get_state(model_state)
        projected = nn.functional.linear(query, self.in_proj_weight)
        packed = rearrange(projected, "b t (p h d) -> b t p h d", p=3, h=self.num_heads)
        q, k, v = packed.unbind(dim=2)

        k, v = self._complete_kv(k, v, state)
        dtype = q.dtype

        q_t = q.transpose(1, 2)
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)

        # Causality must be bottom right aligned so streaming decode steps (T_q=1,
        # T_k=cache_len) attend to all past tokens. PyTorch's is_causal=True is top left aligned
        # and would mask out all cached tokens except position 0 when T_q < T_k. An explicit
        # attn_mask forces the unfused math fallback, so none is built: the two shapes this model
        # hits (single token decode and square prefill) stay mask free.
        T_q, T_k = q_t.shape[2], k_t.shape[2]
        if T_q == 1:
            # One query row, bottom right aligned: nothing is masked.
            x = attention(q_t, k_t, v_t)
        elif T_q == T_k:
            # Square: bottom right and top left alignment coincide.
            x = attention(q_t, k_t, v_t, is_causal=True)
        else:
            raise NotImplementedError(
                f"Streaming attention with T_q={T_q} and T_k={T_k} is not supported, "
                "use T_q=1 or T_q=T_k."
            )
        x = x.transpose(1, 2).to(dtype)

        x = rearrange(x, "b t h d -> b t (h d)")
        x = self.out_proj(x)
        return x


class StreamingTransformerLayer(nn.Module):
    """Pre norm transformer block: self attention and a GELU feed forward network."""

    def __init__(self, d_model: int, num_heads: int, dim_feedforward: int = 2048, device=None, dtype=None):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.self_attn = StreamingMultiheadAttention(embed_dim=d_model, num_heads=num_heads, **factory_kwargs)
        self.norm1 = nn.LayerNorm(d_model, eps=1e-5, **factory_kwargs)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-5, **factory_kwargs)
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=False, **factory_kwargs)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=False, **factory_kwargs)

    def forward(self, x: torch.Tensor, model_state: ModelState | None = None):
        x = x + self.self_attn(self.norm1(x), model_state=model_state)
        x = x + self.linear2(F.gelu(self.linear1(self.norm2(x))))
        return x


class StreamingTransformer(StatefulModule):
    """Stack of causal streaming transformer layers with sinusoidal positions."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_layers: int,
        dim_feedforward: int = 2048,
        max_period: float = 10_000,
        device=None,
        dtype=None,
    ):
        super().__init__()
        assert d_model % num_heads == 0
        self.max_period = max_period
        self.layers = nn.ModuleList(
            [
                StreamingTransformerLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    dim_feedforward=dim_feedforward,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(num_layers)
            ]
        )

    def init_state(self, batch_size: int, sequence_length: int) -> State:
        device = self.layers[0].norm2.weight.device
        return {
            "offsets": torch.zeros(batch_size, dtype=torch.long, device=device),
        }

    def increment_step(self, state: State, increment: int = 1) -> None:
        state["offsets"] = state["offsets"] + increment

    def forward(
        self,
        x: torch.Tensor,
        prepend_length: int = 0,
        model_state: ModelState | None = None,
        check=None,
    ):
        """``check`` (UVR's addition) is called before every layer when given: it raises to stop a
        run, so Stop is answered inside the long first step of a chunk as well."""
        del prepend_length  # unused: positions come from state['offsets']
        B, T, C = x.shape
        state = self.get_state(model_state)
        offsets = (
            state["offsets"]
            if state is not None
            else torch.zeros(B, dtype=torch.long, device=x.device)
        )

        positions = torch.arange(T, device=x.device).view(1, -1, 1)
        positions = positions + offsets.view(-1, 1, 1)
        # Always compute the sinusoidal embedding in float32: float16 cannot even represent odd
        # integers above 2048, so half precision positions would collapse neighbouring timesteps
        # to the same embedding.
        pos_emb = create_sin_embedding(positions, C, max_period=self.max_period, dtype=torch.float32)
        x = x + (pos_emb * (positions >= 0).float()).to(x.dtype)

        for layer in self.layers:
            if check is not None:
                check()
            x = layer(x, model_state=model_state)
        return x
