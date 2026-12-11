"""BS-Roformer with polar positional embeddings: the Polarformer models trained in MSST.

Music-Source-Separation-Training (ZFTurbo, https://github.com/ZFTurbo/Music-Source-Separation-Training,
MIT licence, Copyright (c) 2024 Roman Solovyev) gave its ``models/bs_roformer/bs_roformer.py`` two
options the stock BS-Roformer does not have:

* ``use_pope``: the rotary embeddings of the time and frequency transformers are replaced by
  polar positional embeddings (PoPE-pytorch by Phil Wang, MIT, see ``_pope.py``). One ``PoPE``
  module per axis is shared by every attention layer of that axis and every layer saves it, so
  the checkpoint holds ``layers.i.j.layers.k.0.pope_embed.{bias, inv_freqs}`` in place of the
  rotary frequencies;
* ``zero_dc``: the DC bin of the masked spectrogram is zeroed before the inverse STFT. The
  reference class defaults it to True, and the inverse STFT is asked for the input's length.

Both ZFTurbo's ``model_bs_polarformer`` (float16 weights, a yaml without a ``zero_dc`` key, so the
reference default True applies) and the Lambda001 BS-PF models (``zero_dc: true``) are such
models. This module builds the same network from UVR's vendored BS-Roformer parts: ``BandSplit``,
``MaskEstimator``, ``FeedForward`` and ``RMSNorm`` are reused, the attention and the transformer
are written here because the vendored ``Attention`` is rotary only. Every parameter and buffer
name is the reference's, so the checkpoints load strictly, and the shared embeddings load the
way the reference loads them (one module, every layer's copy written into it in order).

The float16 checkpoint loads into float32 parameters (``load_state_dict`` copies values, the
dtype of the parameter stays), so the model runs in float32 like every other model in UVR.
The forward keeps UVR's device handling: the STFT, the complex mask multiply and the inverse
STFT move to the CPU only for a device that cannot run them (``uvr6.archs.device_ops.cpu_for``).
"""
from __future__ import annotations

from functools import partial

import torch
from einops import pack, rearrange, unpack
from torch import nn
from torch.nn import Module, ModuleList
from torch.utils.checkpoint import checkpoint

from uvr6.archs.device_ops import cpu_for
from uvr6.archs.roformer.bs_roformer import (DEFAULT_FREQS_PER_BANDS, BandSplit, FeedForward, MaskEstimator,
                                              RMSNorm, Transformer)
from uvr6.archs.variants._pope import PoPE, pope_attention
from uvr6.inference import variants as V

FAMILY = "BS-Roformer"
LABEL = "BS-Roformer with polar positional embeddings (Polarformer, MSST use_pope)"
KIND = "BS-Roformer (PoPE)"
NAME = "bs_roformer_pope"

POPE_MARKER = ".pope_embed."
ROFORMER_HEADS = frozenset({"band_split", "layers", "mask_estimators"})


# ----------------------------------------------------------------------------------------------- network


class PoPEAttention(Module):
    """The reference ``Attention`` on its PoPE branch: RMSNorm, fused qkv, polar attention, the
    per head sigmoid gates, the output projection. Same parameter names as the rotary attention."""

    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0, pope_embed: PoPE = None):
        super().__init__()
        self.heads = heads
        self.scale = dim_head ** -0.5
        dim_inner = heads * dim_head
        self.pope_embed = pope_embed
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, dim_inner * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(dim_inner, dim, bias=False), nn.Dropout(dropout))

    def forward(self, x):
        x = self.norm(x)
        q, k, v = rearrange(self.to_qkv(x), "b n (qkv h d) -> qkv b h n d", qkv=3, h=self.heads)
        out = pope_attention(q, k, v, self.pope_embed(q.shape[-2]), self.scale)
        gates = self.to_gates(x)
        out = out * rearrange(gates, "b n h -> b h n 1").sigmoid()
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class PoPETransformer(Module):
    """The reference ``Transformer`` with PoPE attention layers (``layers.k.0``) and feed forwards (``layers.k.1``)."""

    def __init__(self, *, dim, depth, dim_head=64, heads=8, attn_dropout=0.0, ff_dropout=0.0, ff_mult=4,
                 norm_output=True, pope_embed: PoPE = None):
        super().__init__()
        self.layers = ModuleList([])
        for _ in range(depth):
            self.layers.append(ModuleList([
                PoPEAttention(dim=dim, dim_head=dim_head, heads=heads, dropout=attn_dropout, pope_embed=pope_embed),
                FeedForward(dim=dim, mult=ff_mult, dropout=ff_dropout),
            ]))
        self.norm = RMSNorm(dim) if norm_output else nn.Identity()

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class BSRoformerPoPE(Module):
    """MSST's ``BSRoformer`` with ``use_pope=True``. The constructor takes the reference's keyword
    arguments (the yaml's ``model`` section); ``use_pope`` is accepted and must not be False."""

    def __init__(
            self,
            dim,
            *,
            depth,
            stereo=False,
            num_stems=1,
            time_transformer_depth=2,
            freq_transformer_depth=2,
            linear_transformer_depth=0,
            freqs_per_bands=DEFAULT_FREQS_PER_BANDS,
            dim_head=64,
            heads=8,
            attn_dropout=0.0,
            ff_dropout=0.0,
            flash_attn=True,
            dim_freqs_in=1025,
            stft_n_fft=2048,
            stft_hop_length=512,
            stft_win_length=2048,
            stft_normalized=False,
            stft_window_fn=None,
            zero_dc=True,
            mask_estimator_depth=2,
            multi_stft_resolution_loss_weight=1.0,
            multi_stft_resolutions_window_sizes=(4096, 2048, 1024, 512, 256),
            multi_stft_hop_size=147,
            multi_stft_normalized=False,
            multi_stft_window_fn=torch.hann_window,
            mlp_expansion_factor=4,
            use_torch_checkpoint=False,
            skip_connection=False,
            use_pope=True,
    ):
        super().__init__()
        if not use_pope:
            raise ValueError("BSRoformerPoPE builds the PoPE flavour of BS-Roformer: use_pope must be true.")

        self.stereo = stereo
        self.audio_channels = 2 if stereo else 1
        self.num_stems = num_stems
        self.use_torch_checkpoint = use_torch_checkpoint
        self.skip_connection = skip_connection
        self.zero_dc = bool(zero_dc)

        freqs_per_bands = tuple(int(f) for f in freqs_per_bands)

        self.layers = ModuleList([])

        transformer_kwargs = dict(dim=dim, heads=heads, dim_head=dim_head, attn_dropout=attn_dropout,
                                  ff_dropout=ff_dropout, norm_output=False)

        # one embedding per axis, shared by every layer, as the reference builds them
        time_pope_embed = PoPE(dim=dim_head, heads=heads)
        freq_pope_embed = PoPE(dim=dim_head, heads=heads)

        for _ in range(depth):
            tran_modules = []
            if linear_transformer_depth > 0:
                tran_modules.append(Transformer(depth=linear_transformer_depth, linear_attn=True, flash_attn=flash_attn,
                                                **transformer_kwargs))
            tran_modules.append(PoPETransformer(depth=time_transformer_depth, pope_embed=time_pope_embed, **transformer_kwargs))
            tran_modules.append(PoPETransformer(depth=freq_transformer_depth, pope_embed=freq_pope_embed, **transformer_kwargs))
            self.layers.append(nn.ModuleList(tran_modules))

        self.final_norm = RMSNorm(dim)

        self.stft_kwargs = dict(n_fft=stft_n_fft, hop_length=stft_hop_length, win_length=stft_win_length,
                                normalized=stft_normalized)
        self.stft_window_fn = partial(stft_window_fn if stft_window_fn is not None else torch.hann_window, stft_win_length)

        freqs = torch.stft(torch.randn(1, 4096), **self.stft_kwargs, window=torch.ones(stft_win_length),
                           return_complex=True).shape[1]
        assert len(freqs_per_bands) > 1
        assert sum(freqs_per_bands) == freqs, (f"the number of freqs in the bands must equal {freqs} based on the STFT "
                                               f"settings, but got {sum(freqs_per_bands)}")

        freqs_per_bands_with_complex = tuple(2 * f * self.audio_channels for f in freqs_per_bands)

        self.band_split = BandSplit(dim=dim, dim_inputs=freqs_per_bands_with_complex)

        self.mask_estimators = nn.ModuleList([])
        for _ in range(num_stems):
            self.mask_estimators.append(MaskEstimator(dim=dim, dim_inputs=freqs_per_bands_with_complex,
                                                      depth=mask_estimator_depth,
                                                      mlp_expansion_factor=mlp_expansion_factor))

        # the multi resolution loss settings are kept for completeness (inference never uses them)
        self.multi_stft_resolution_loss_weight = multi_stft_resolution_loss_weight
        self.multi_stft_resolutions_window_sizes = tuple(multi_stft_resolutions_window_sizes)
        self.multi_stft_n_fft = stft_n_fft
        self.multi_stft_window_fn = multi_stft_window_fn
        self.multi_stft_kwargs = dict(hop_length=multi_stft_hop_size, normalized=multi_stft_normalized)

    def forward(self, raw_audio):
        """(batch, channels, samples) -> (batch, channels, samples) for one stem, else (batch, stems, channels, samples).

        The reference forward without its training branch: the stems come back squeezed for a
        single stem model, as UVR's vendored BS-Roformer returns them."""
        original_device = raw_audio.device
        x_is_mps = cpu_for(original_device, "stft", "complex", "istft")
        if x_is_mps:
            raw_audio = raw_audio.cpu()
        device = raw_audio.device

        if raw_audio.ndim == 2:
            raw_audio = rearrange(raw_audio, "b t -> b 1 t")

        channels = raw_audio.shape[1]
        assert (not self.stereo and channels == 1) or (self.stereo and channels == 2), (
            "stereo needs to be set to True if passing in audio signal that is stereo (channel dimension of 2). "
            "also need to be False if mono (channel dimension of 1)")

        # as the vendored BS-Roformer: activation checkpointing is a training device, and
        # under no_grad torch.utils.checkpoint runs the function directly anyway, but its wrapper imports
        # torch._dynamo on the first call (slow, absent from frozen builds). The result is the same.
        use_checkpoint = self.use_torch_checkpoint and torch.is_grad_enabled()

        raw_audio, batch_audio_channel_packed_shape = pack([raw_audio], "* t")

        stft_window = self.stft_window_fn(device=device)

        stft_repr = torch.stft(raw_audio, **self.stft_kwargs, window=stft_window, return_complex=True)
        stft_repr = torch.view_as_real(stft_repr)
        stft_repr = unpack(stft_repr, batch_audio_channel_packed_shape, "* f t c")[0]
        stft_repr = rearrange(stft_repr, "b s f t c -> b (f s) t c")

        x = rearrange(stft_repr, "b f t c -> b t (f c)")
        if x_is_mps:
            x = x.to(original_device)

        if use_checkpoint:
            x = checkpoint(self.band_split, x, use_reentrant=False)
        else:
            x = self.band_split(x)

        store = [None] * len(self.layers)
        for i, transformer_block in enumerate(self.layers):
            if len(transformer_block) == 3:
                linear_transformer, time_transformer, freq_transformer = transformer_block
                x, ft_ps = pack([x], "b * d")
                if use_checkpoint:
                    x = checkpoint(linear_transformer, x, use_reentrant=False)
                else:
                    x = linear_transformer(x)
                x, = unpack(x, ft_ps, "b * d")
            else:
                time_transformer, freq_transformer = transformer_block

            if self.skip_connection:
                for j in range(i):
                    x = x + store[j]

            x = rearrange(x, "b t f d -> b f t d")
            x, ps = pack([x], "* t d")
            if use_checkpoint:
                x = checkpoint(time_transformer, x, use_reentrant=False)
            else:
                x = time_transformer(x)
            x, = unpack(x, ps, "* t d")

            x = rearrange(x, "b f t d -> b t f d")
            x, ps = pack([x], "* f d")
            if use_checkpoint:
                x = checkpoint(freq_transformer, x, use_reentrant=False)
            else:
                x = freq_transformer(x)
            x, = unpack(x, ps, "* f d")

            if self.skip_connection:
                store[i] = x

        x = self.final_norm(x)

        num_stems = len(self.mask_estimators)
        if use_checkpoint:
            mask = torch.stack([checkpoint(fn, x, use_reentrant=False) for fn in self.mask_estimators], dim=1)
        else:
            mask = torch.stack([fn(x) for fn in self.mask_estimators], dim=1)
        mask = rearrange(mask, "b n t (f c) -> b n f t c", c=2)
        if x_is_mps:
            mask = mask.to("cpu")

        stft_repr = rearrange(stft_repr, "b f t c -> b 1 f t c")
        stft_repr = torch.view_as_complex(stft_repr)
        mask = torch.view_as_complex(mask)
        stft_repr = stft_repr * mask

        stft_repr = rearrange(stft_repr, "b n (f s) t -> (b n s) f t", s=self.audio_channels)

        if self.zero_dc:
            # MSST zero_dc: the DC bin of every masked spectrogram is dropped before the inverse STFT
            stft_repr[:, 0] = 0.0

        recon_audio = torch.istft(stft_repr, **self.stft_kwargs, window=stft_window, return_complex=False,
                                  length=raw_audio.shape[-1])
        recon_audio = rearrange(recon_audio, "(b n s) t -> b n s t", s=self.audio_channels, n=num_stems)

        if num_stems == 1:
            recon_audio = rearrange(recon_audio, "b 1 s t -> b s t")

        return recon_audio.to(original_device) if x_is_mps else recon_audio


# ----------------------------------------------------------------------------------------------- the variant


def _is_bs_config(signals: V.Signals) -> bool:
    """A BS-Roformer yaml (or none): a Mel-Band yaml (``num_bands``) is never this variant."""
    keys = signals.model_keys
    if not keys:
        return True
    return "num_bands" not in keys


def _use_pope(signals: V.Signals) -> bool:
    return bool(V.section_value(V.config_section(signals.config, "model"), "use_pope", False))


def claims_state_dict(keys) -> bool:
    """The installer's probe: a Roformer state dict whose attention layers carry PoPE embeddings."""
    keys = frozenset(keys)
    heads = {k.split(".")[0] for k in keys}
    return ROFORMER_HEADS <= heads and any(POPE_MARKER in k for k in keys)


def detect(signals: V.Signals) -> bool:
    """The checkpoint's ``pope_embed`` tensors are the proof; without a readable checkpoint the
    yaml's ``use_pope: true`` is. A plain BS-Roformer (rotary frequencies, no ``use_pope``) and any
    Mel-Band model are left to their own variants."""
    if not _is_bs_config(signals):
        return False
    if signals.state_keys:
        return claims_state_dict(signals.state_keys)
    return _use_pope(signals) and "freqs_per_bands" in signals.model_keys


def build(config, device):
    section = V.config_section(config, "model")
    kwargs = V.network_kwargs(BSRoformerPoPE, section)
    bad = V.unsupported_options(BSRoformerPoPE, kwargs.keys())
    if bad:
        raise V.UnsupportedModelOptions(FAMILY, bad)
    # the reference class default: a Polarformer yaml without the key zeroes the DC bin
    kwargs.setdefault("zero_dc", True)
    kwargs["use_pope"] = True
    return BSRoformerPoPE(**kwargs)


V.register(V.ModelVariant(
    name=NAME,
    family=FAMILY,
    label=LABEL,
    model_type=None,
    kind=KIND,
    detect=detect,
    build=build,
    priority=10,
    claims_state_dict=claims_state_dict,
))

__all__ = ["PoPEAttention", "PoPETransformer", "BSRoformerPoPE", "detect", "build", "claims_state_dict", "KIND",
           "FAMILY", "NAME"]
