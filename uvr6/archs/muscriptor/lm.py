"""Language model for MIDI token generation (MuScriptor, MIT License, see LICENSE in this folder).

Adapted by MuScriptor from audiocraft/models/lm.py. Carried into UVR with the greedy path only:
beam search and sampling are left out (greedy decoding is the published default), the timing
prints are removed, and ``generate`` takes an optional ``check`` callable that raises to stop.
"""
from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import nn

from uvr6.archs.muscriptor.conditioners import (
    ConditioningProvider,
    ConditionType,
    nullify_all_conditions,
)
from uvr6.archs.muscriptor.streaming import ModelState, increment_steps, init_states
from uvr6.archs.muscriptor.transformer import StreamingTransformer

ConditionTensors = dict[str, ConditionType]

# Token ids from here on are reserved or out of vocabulary: never generated.
FIRST_RESERVED_TOKEN = 1393


def grad_free(device):
    """The context that turns gradients off for work on ``device``: torch's inference mode, which
    the package uses, except on DirectML. torch-directml cannot work on inference tensors ("Cannot
    set version_counter for inference tensor"), so that device gets
    ``no_grad``. The numbers are the same either way."""
    if torch.device(device).type == "privateuseone":
        return torch.no_grad()
    return torch.inference_mode()


class ScaledEmbedding(nn.Embedding):
    """Embedding that maps zero_idx (a negative index) to a zero vector."""

    def __init__(self, *args, zero_idx: int = -1, **kwargs):
        super().__init__(*args, **kwargs)
        assert zero_idx < 0
        self.zero_idx = zero_idx

    def forward(self, input, *args, **kwargs):
        is_zero = input == self.zero_idx
        input = input.clamp(min=0)
        y = super().forward(input, *args, **kwargs)
        return torch.where(is_zero[..., None], torch.zeros_like(y), y)


class TorchAutocast:
    """Minimal autocast context manager (matches the audiocraft interface)."""

    def __init__(self, enabled: bool = False, device_type: str = "cuda", dtype: torch.dtype | None = None):
        self.enabled = enabled
        self.device_type = device_type
        self.dtype = dtype
        self._ctx = None

    def __enter__(self):
        if self.enabled:
            self._ctx = torch.autocast(device_type=self.device_type, dtype=self.dtype)
            self._ctx.__enter__()
        return self

    def __exit__(self, *args):
        if self.enabled and self._ctx is not None:
            self._ctx.__exit__(*args)


class LMModel(nn.Module):
    """Causal transformer language model for MIDI token generation.

    Single stream. Supports classifier free guidance at inference time.
    """

    def __init__(
        self,
        condition_provider: ConditioningProvider,
        card: int = 1024,
        dim: int = 128,
        num_heads: int = 8,
        hidden_scale: int = 4,
        cfg_coef: float = 1.0,
        autocast: TorchAutocast | None = None,
        device=None,
        dtype=None,
        **kwargs,
    ):
        super().__init__()
        self.condition_provider = condition_provider
        self.card = card
        self.dim = dim
        self.cfg_coef = cfg_coef
        self.autocast = autocast if autocast is not None else TorchAutocast(enabled=False)

        self.emb = ScaledEmbedding(
            self.card + 1,
            dim,
            device=device,
            dtype=dtype,
            zero_idx=self.zero_token_id,
        )

        self.transformer = StreamingTransformer(
            d_model=dim,
            num_heads=num_heads,
            dim_feedforward=int(hidden_scale * dim),
            device=device,
            dtype=dtype,
            **kwargs,
        )
        self.out_norm = nn.LayerNorm(dim, eps=1e-5)
        self.linear = nn.Linear(dim, card, bias=False)

    # Token id properties

    @property
    def initial_token_id(self) -> int:
        return self.card

    @property
    def zero_token_id(self) -> int:
        return -1

    @property
    def ungenerated_token_id(self) -> int:
        return -2

    def forward(
        self,
        sequence: torch.Tensor,  # [B, S]
        condition_tensors: ConditionTensors,
        first_step: bool = False,
        model_state: ModelState | None = None,
        check=None,
    ) -> torch.Tensor:  # [B, S, card]
        B, S = sequence.shape

        input_ = self.emb(sequence)  # [B, S, D]

        prepend_length = 0
        if first_step:
            for cond, _ in condition_tensors.values():
                # Conditioners run in float32 even when the transformer runs in half precision
                # (mel numerics degrade in float16): cast at the seam.
                input_ = torch.cat([cond.to(input_.dtype), input_], dim=1)
            prepend_length = input_.shape[1] - S

        transformer_out = self.transformer(
            input_,
            prepend_length=prepend_length,
            model_state=model_state,
            check=check,
        )
        if self.out_norm:
            transformer_out = self.out_norm(transformer_out)

        # Remove prepended conditioning tokens
        if prepend_length > 0:
            transformer_out = transformer_out[:, -S:]

        logits = self.linear(transformer_out)
        return logits  # [B, S, card]

    def _compute_logits(
        self,
        sequence: torch.Tensor,
        cfg_conditions: ConditionTensors,
        model_state: ModelState,
        first_step: bool,
        cfg_coef: float | None = None,
        forbidden_tokens: torch.Tensor | None = None,
        check=None,
    ) -> torch.Tensor:  # [B, card]
        """Run the forward pass and return masked logits at the last timestep."""
        B = sequence.shape[0]
        cfg_coef = self.cfg_coef if cfg_coef is None else cfg_coef

        if cfg_coef == 1.0:
            logits = self(
                sequence,
                cfg_conditions,
                first_step=first_step,
                model_state=model_state,
                check=check,
            )
        else:
            doubled = torch.cat([sequence, sequence], dim=0)
            all_logits = self(
                doubled,
                cfg_conditions,
                first_step=first_step,
                model_state=model_state,
                check=check,
            )
            cond_logits, uncond_logits = all_logits.split(B, dim=0)
            logits = uncond_logits + (cond_logits - uncond_logits) * cfg_coef

        logits = logits[:, -1, :].float()  # [B, card], the last timestep
        logits[:, FIRST_RESERVED_TOKEN:] = -torch.inf  # mask reserved and out of vocabulary tokens
        if forbidden_tokens is not None:
            logits[:, forbidden_tokens] = -torch.inf
        return logits

    def _next_token(
        self,
        sequence: torch.Tensor,
        cfg_conditions: ConditionTensors,
        model_state: ModelState,
        first_step: bool,
        cfg_coef: float | None = None,
        forbidden_tokens: torch.Tensor | None = None,
        check=None,
    ) -> torch.Tensor:  # [B]
        logits = self._compute_logits(
            sequence, cfg_conditions, model_state, first_step, cfg_coef,
            forbidden_tokens=forbidden_tokens, check=check,
        )
        return torch.argmax(logits, dim=-1)  # [B]

    def generate(self, *args, **kwargs) -> Iterator[torch.Tensor]:
        """``_generate`` without gradients: in inference mode, as the package runs it, and under
        ``no_grad`` on a device that cannot hold inference tensors (``grad_free``)."""
        return grad_free(self.emb.weight.device)(self._generate)(*args, **kwargs)

    def _generate(
        self,
        prompt: torch.Tensor | None = None,
        conditions: list | None = None,
        num_samples: int | None = None,
        max_gen_len: int = 256,
        cfg_coef: float | None = None,
        early_stop_on_token: int | None = None,
        forbidden_tokens: torch.Tensor | list | None = None,
        check=None,
    ) -> Iterator[torch.Tensor]:
        """Autoregressively generate tokens (greedy), yielding one timestep at a time.

        Each yield is a ``[num_samples]`` tensor, as soon as it is generated. The tokens of a
        ``prompt`` are yielded first, unchanged.

        ``forbidden_tokens`` are token ids whose logits are forced to -inf at every step, so they
        can never be chosen.
        """
        assert not self.training
        conditions = conditions or []
        device = self.emb.weight.device

        if forbidden_tokens is not None and not isinstance(forbidden_tokens, torch.Tensor):
            forbidden_tokens = torch.tensor(forbidden_tokens, device=device, dtype=torch.long)

        if num_samples is None:
            num_samples = (
                len(conditions)
                if conditions
                else (prompt.shape[0] if prompt is not None else 1)
            )

        cfg_coef = self.cfg_coef if cfg_coef is None else cfg_coef

        # Build condition tensors (with null conditions appended for classifier free guidance)
        if conditions:
            if cfg_coef == 1.0:
                prepared = self.condition_provider.tokenize(conditions)
                cfg_conditions: ConditionTensors = self.condition_provider(prepared)
            else:
                null_conditions = nullify_all_conditions(conditions)
                all_conditions = conditions + null_conditions
                prepared = self.condition_provider.tokenize(all_conditions)
                cfg_conditions = self.condition_provider(prepared)
        else:
            cfg_conditions = {}

        # Initialise the generation buffer
        ungenerated = self.ungenerated_token_id
        gen_sequence = torch.full(
            (num_samples, max_gen_len + 1),
            ungenerated,
            device=device,
            dtype=torch.long,
        )
        gen_sequence[:, 0] = self.initial_token_id

        start_offset = 0
        if prompt is not None:
            PT = prompt.shape[-1]
            gen_sequence[:, 1:1 + PT] = prompt
            ungenerated_steps = (gen_sequence == ungenerated).nonzero()[:, 1]
            start_offset = max(0, int(ungenerated_steps.amin()) - 1)

        prepend_length = sum(cond.shape[1] for cond, _ in cfg_conditions.values())
        cache_batch_size = num_samples * (1 if cfg_coef == 1.0 else 2)
        cache_seq_len = prepend_length + max_gen_len
        model_state = init_states(self, batch_size=cache_batch_size, sequence_length=cache_seq_len)

        # Emit the prompt steps now.
        for t in range(start_offset):
            yield gen_sequence[:, t + 1]

        with self.autocast:
            for offset in range(start_offset, max_gen_len):
                first_iter = offset == start_offset
                input_ = (
                    gen_sequence[:, :offset + 1]
                    if first_iter
                    else gen_sequence[:, offset:offset + 1]
                )

                if early_stop_on_token is not None:
                    done = (gen_sequence == early_stop_on_token).any(dim=1).all()
                    if done:
                        break

                next_token = self._next_token(
                    input_,
                    cfg_conditions,
                    model_state,
                    first_step=first_iter,
                    cfg_coef=cfg_coef,
                    forbidden_tokens=forbidden_tokens,
                    check=check,
                )  # [B]

                input_T = input_.shape[-1]
                increment_steps(
                    self.transformer,
                    model_state,
                    increment=input_T + (prepend_length if first_iter else 0),
                )

                this_gen_step = gen_sequence[:, offset + 1]
                next_token = torch.where(this_gen_step == ungenerated, next_token, this_gen_step)
                gen_sequence[:, offset + 1] = next_token

                yield gen_sequence[:, offset + 1]  # [num_samples]
