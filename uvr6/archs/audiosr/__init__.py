"""AudioSR (Liu et al., 2023, ``haoheliu/versatile_audio_super_resolution``) vendored in plain torch.

AudioSR is an AudioLDM style latent diffusion upscaler: a 258 M parameter 2-D UNet with spatial
transformers, sampled with DDIM in the 16 channel latent of a mel VAE, conditioned on the latent
of the input's low passed mel (concatenated), decoded to a 256 band log mel at 48 kHz and turned
into audio by a HiFi-GAN vocoder, with the input's own low band spliced back in. The two
published checkpoints (basic, speech) share one configuration (the package's
``get_basic_config``), so there is no config file to carry: the network sizes are read from the
weights (``configs_from_state``) and everything else is in this module.

The checkpoint is the training module's Lightning state dict (3743 tensors). Inference needs the
UNet, the first stage decoder with its post quant convolution and vocoder, the conditioning VAE's
encoder with its quant convolution and the latent scale factor: 2.7 GB of the 6.2 GB. The CLAP
branch, the EMA copy, the first stage encoder (its posterior is drawn for its shape only), the
conditioning VAE's decoder and vocoder and the schedule buffers (recomputed here) stay in the
file. ``inference_state_dicts`` picks the needed tensors out by prefix, so the file stays as
published and UVR's hash is the file's.
"""
from __future__ import annotations

import re
from typing import Iterable

import torch

from uvr6.archs.audiosr.diffusion import DDIMParameters, Schedule, ddim_step, ddim_timesteps
from uvr6.archs.audiosr.hifigan import VOCODER_48K, Generator
from uvr6.archs.audiosr.unet import UNetModel
from uvr6.archs.audiosr.vae import VAEDecoder, VAEEncoder, posterior_sample

SAMPLING_RATE = 48000
LATENT_CHANNELS = 16
UNCONDITIONAL_VALUE = -11.4981          # the conditioning VAE's "empty" latent, the reference's constant
DEFAULT_SCALE_FACTOR = 1.0
DIFFUSION_TIMESTEPS = 1000

# the published configuration (``get_basic_config``)
UNET_CONFIG = {
    "in_channels": 32, "out_channels": 16, "model_channels": 128, "attention_resolutions": [8, 4, 2],
    "num_res_blocks": 2, "channel_mult": [1, 2, 3, 5], "num_head_channels": 32, "extra_sa_layer": True,
    "transformer_depth": 1,
}
VAE_CONFIG = {
    "ddconfig": {"double_z": True, "mel_bins": 256, "z_channels": 16, "resolution": 256, "in_channels": 1, "out_ch": 1,
                 "ch": 128, "ch_mult": [1, 2, 4, 8], "num_res_blocks": 2, "attn_resolutions": [], "dropout": 0.1},
    "embed_dim": 16,
}
VOCODER_CONFIG = dict(VOCODER_48K)

# the checkpoint prefixes of the tensors inference needs
PREFIX_UNET = "model.diffusion_model."
PREFIX_DECODER = "first_stage_model.decoder."
PREFIX_POST_QUANT = "first_stage_model.post_quant_conv."
PREFIX_VOCODER = "first_stage_model.vocoder."
PREFIX_COND_ENCODER = "cond_stage_models.0.vae.encoder."
PREFIX_COND_QUANT = "cond_stage_models.0.vae.quant_conv."
KEY_SCALE_FACTOR = "scale_factor"
MARKER_KEYS = ("model.diffusion_model.input_blocks.0.0.weight", "first_stage_model.vocoder.conv_pre.weight",
               "cond_stage_models.0.vae.encoder.conv_in.weight", "first_stage_model.decoder.conv_in.weight")


def is_audiosr_state_dict(keys: Iterable[str]) -> bool:
    """True when the keys carry AudioSR's UNet, vocoder, conditioning encoder and decoder."""
    keys = set(keys)
    return all(k in keys for k in MARKER_KEYS)


def _subset(state: dict, prefix: str, keep_last: bool = False) -> dict:
    """The tensors under ``prefix`` with it removed (``keep_last`` keeps the prefix's last component,
    for a module that is an attribute of the target, such as ``post_quant_conv.weight``)."""
    cut = len(prefix) if not keep_last else len(prefix) - len(prefix.rstrip(".").split(".")[-1]) - 1
    return {k[cut:]: v for k, v in state.items() if k.startswith(prefix)}


def inference_state_dicts(state: dict) -> dict:
    """The four state dicts the inference modules load strictly, and the scale factor."""
    decoder = dict(_subset(state, PREFIX_DECODER, keep_last=True))
    decoder.update(_subset(state, PREFIX_POST_QUANT, keep_last=True))
    cond = dict(_subset(state, PREFIX_COND_ENCODER, keep_last=True))
    cond.update(_subset(state, PREFIX_COND_QUANT, keep_last=True))
    scale = state.get(KEY_SCALE_FACTOR)
    return {
        "unet": _subset(state, PREFIX_UNET),
        "decoder": decoder,
        "vocoder": _subset(state, PREFIX_VOCODER),
        "cond_encoder": cond,
        "scale_factor": float(scale) if scale is not None else DEFAULT_SCALE_FACTOR,
    }


def inference_tensor_count(state: dict) -> tuple:
    """(tensors, parameters) of the inference subset, from the shapes alone."""
    parts = inference_state_dicts(state)
    tensors = [v for name in ("unet", "decoder", "vocoder", "cond_encoder") for v in parts[name].values()]
    return len(tensors), int(sum(int(v.numel()) for v in tensors))


# ----------------------------------------------------------------------------------- the sizes from the weights
def _shape(state: dict, key: str):
    return tuple(state[key].shape)


def unet_config_from_state(unet: dict, num_head_channels: int = 32) -> dict:
    """The UNet's sizes from its state dict: base channels, multipliers, blocks per level, the
    levels with transformers, the extra self attention layer, the transformer depth. The heads
    are not in the weights: ``num_head_channels`` stays the published 32 (or the base width when
    that is smaller, for a small test network)."""
    model_channels = _shape(unet, "input_blocks.0.0.weight")[0]
    in_channels = _shape(unet, "input_blocks.0.0.weight")[1]
    out_channels = _shape(unet, "out.2.weight")[0]
    indices = sorted({int(m.group(1)) for k in unet for m in [re.match(r"input_blocks\.(\d+)\.", k)] if m})
    levels, level, ds, attention, extra_sa, depth = [], [], 1, [], False, 1
    for i in indices[1:]:
        if f"input_blocks.{i}.0.op.weight" in unet:
            levels.append(level)
            level = []
            ds *= 2
            continue
        ch = _shape(unet, f"input_blocks.{i}.0.in_layers.2.weight")[0]
        level.append(ch)
        if f"input_blocks.{i}.1.norm.weight" in unet and ds not in attention:
            attention.append(ds)
            extra_sa = f"input_blocks.{i}.2.norm.weight" in unet
            depth = len({int(m.group(1)) for k in unet
                         for m in [re.match(rf"input_blocks\.{i}\.1\.transformer_blocks\.(\d+)\.", k)] if m}) or 1
    levels.append(level)
    channel_mult = [lv[0] // model_channels for lv in levels]
    num_res_blocks = len(levels[0])
    return {"in_channels": in_channels, "out_channels": out_channels, "model_channels": model_channels,
            "attention_resolutions": sorted(attention, reverse=True), "num_res_blocks": num_res_blocks,
            "channel_mult": channel_mult, "num_head_channels": min(num_head_channels, model_channels),
            "extra_sa_layer": extra_sa, "transformer_depth": depth}


def vae_config_from_state(decoder: dict, cond_encoder: dict) -> dict:
    """The VAE's sizes from the decoder's and the encoder's state dicts (the published model has no
    attention outside the middle, which these dicts must agree with)."""
    enc_in = _shape(cond_encoder, "encoder.conv_in.weight")
    ch = enc_in[0]
    levels = sorted({int(m.group(1)) for k in cond_encoder for m in [re.match(r"encoder\.down\.(\d+)\.", k)] if m})
    ch_mult = [_shape(cond_encoder, f"encoder.down.{lv}.block.0.conv1.weight")[0] // ch for lv in levels]
    num_res_blocks = len({int(m.group(1)) for k in cond_encoder for m in [re.match(r"encoder\.down\.0\.block\.(\d+)\.", k)] if m})
    if any(".attn." in k for k in list(cond_encoder) + list(decoder)):
        raise ValueError("an AudioSR VAE with attention outside the middle block is not supported")
    z_channels = _shape(cond_encoder, "encoder.conv_out.weight")[0] // 2
    embed_dim = _shape(cond_encoder, "quant_conv.weight")[0] // 2
    out_ch = _shape(decoder, "decoder.conv_out.weight")[0]
    ddconfig = {"double_z": True, "mel_bins": 256, "z_channels": z_channels, "resolution": 256, "in_channels": enc_in[1],
                "out_ch": out_ch, "ch": ch, "ch_mult": ch_mult, "num_res_blocks": num_res_blocks, "attn_resolutions": [],
                "dropout": 0.0}
    return {"ddconfig": ddconfig, "embed_dim": embed_dim}


def vocoder_config_from_state(vocoder: dict) -> dict:
    """The vocoder's sizes from its state dict: mel bands and first width from ``conv_pre``, the
    transposed kernels from ``ups``, the residual kernels from the first group of ``resblocks``.
    The upsampling rates (480 samples per frame) and the dilations are the published ones."""
    pre = _shape(vocoder, "conv_pre.weight")
    ups = sorted({int(m.group(1)) for k in vocoder for m in [re.match(r"ups\.(\d+)\.", k)] if m})
    kernels = [_shape(vocoder, f"ups.{i}.weight")[2] for i in ups]
    blocks = sorted({int(m.group(1)) for k in vocoder for m in [re.match(r"resblocks\.(\d+)\.", k)] if m})
    num_kernels = len(blocks) // max(1, len(ups))
    res_kernels = [_shape(vocoder, f"resblocks.{j}.convs1.0.weight")[2] for j in range(num_kernels)]
    rates = list(VOCODER_48K["upsample_rates"])
    if len(rates) != len(ups):
        raise ValueError("an AudioSR vocoder with a different number of upsampling stages is not supported")
    return {"upsample_rates": rates, "upsample_kernel_sizes": kernels, "upsample_initial_channel": pre[0],
            "resblock_kernel_sizes": res_kernels, "resblock_dilation_sizes": [[1, 3, 5] for _ in res_kernels],
            "num_mels": pre[1]}


def configs_from_state(state: dict) -> dict:
    """The three configurations the inference modules are built from, read off the checkpoint."""
    parts = inference_state_dicts(state)
    return {"unet": unet_config_from_state(parts["unet"]), "vae": vae_config_from_state(parts["decoder"], parts["cond_encoder"]),
            "vocoder": vocoder_config_from_state(parts["vocoder"])}


# ----------------------------------------------------------------------------------- building
def build_unet(config: dict | None = None) -> UNetModel:
    return UNetModel(**(config or UNET_CONFIG))


def build_decoder(config: dict | None = None) -> VAEDecoder:
    config = config or VAE_CONFIG
    return VAEDecoder(config["ddconfig"], config["embed_dim"])


def build_cond_encoder(config: dict | None = None) -> VAEEncoder:
    config = config or VAE_CONFIG
    return VAEEncoder(config["ddconfig"], config["embed_dim"])


def build_vocoder(config: dict | None = None) -> Generator:
    return Generator(config or VOCODER_CONFIG)


def latent_downsampling(vae_config: dict | None = None) -> int:
    """How many times the VAE halves the mel: one per level after the first."""
    config = vae_config or VAE_CONFIG
    return 2 ** (len(config["ddconfig"]["ch_mult"]) - 1)


def latent_shape(frames: int, mel_bins: int = 256, latent_channels: int = LATENT_CHANNELS, vae_config: dict | None = None) -> tuple:
    """The latent of a mel with ``frames`` frames and ``mel_bins`` bands."""
    down = latent_downsampling(vae_config)
    return (1, latent_channels, frames // down, mel_bins // down)


__all__ = [
    "SAMPLING_RATE", "LATENT_CHANNELS", "UNCONDITIONAL_VALUE", "UNET_CONFIG", "VAE_CONFIG", "VOCODER_CONFIG",
    "DIFFUSION_TIMESTEPS", "MARKER_KEYS", "is_audiosr_state_dict", "inference_state_dicts", "inference_tensor_count",
    "configs_from_state", "unet_config_from_state", "vae_config_from_state", "vocoder_config_from_state",
    "build_unet", "build_decoder", "build_cond_encoder", "build_vocoder", "latent_shape", "latent_downsampling",
    "posterior_sample", "Schedule", "DDIMParameters", "ddim_step", "ddim_timesteps", "UNetModel", "VAEDecoder",
    "VAEEncoder", "Generator",
]
