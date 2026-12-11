"""The MedleyVox network: asteroid's TDConvNet masker between the STFT filterbank encoder and
decoder, with the mixture consistency step of the MedleyVox repository.

``build_from_args`` takes the ``args`` dict of the repository's ``{target}.json`` (the arguments
``load_model_with_args`` reads). Only ``conv_tasnet_stft`` with ``mixture_consistency`` is built,
the published vocals models; anything else raises so nothing is guessed.
"""
from __future__ import annotations

import json
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from uvr6.archs.medleyvox.filterbank import make_enc_dec

EPS = 1e-8
SUPPORTED_ARCHITECTURES = ("conv_tasnet_stft",)
SUPPORTED_CONSISTENCY = ("mixture_consistency",)
EMA_PREFIX = "ema_model.module."
ONLINE_PREFIX = "online_model.module."


# --- normalisation (asteroid.masknn.norms) ------------------------------------------------------------
def z_norm(x, dims, eps: float = EPS):
    mean = x.mean(dim=dims, keepdim=True)
    var2 = torch.var(x, dim=dims, keepdim=True, unbiased=False)
    return (x - mean) / torch.sqrt(var2 + eps)


class GlobLN(nn.Module):
    """Global layer normalisation over every dimension but the batch."""

    def __init__(self, channel_size: int):
        super().__init__()
        self.channel_size = channel_size
        self.gamma = nn.Parameter(torch.ones(channel_size), requires_grad=True)
        self.beta = nn.Parameter(torch.zeros(channel_size), requires_grad=True)

    def forward(self, x, eps: float = EPS):
        dims = list(range(1, x.ndim))
        value = z_norm(x, dims, eps)
        return (self.gamma * value.transpose(1, -1) + self.beta).transpose(1, -1)


# --- the masker (asteroid.masknn.convolutional) ------------------------------------------------------
class Conv1DBlock(nn.Module):
    def __init__(self, in_chan, hid_chan, skip_out_chan, kernel_size, padding, dilation):
        super().__init__()
        self.skip_out_chan = skip_out_chan
        in_conv1d = nn.Conv1d(in_chan, hid_chan, 1)
        depth_conv1d = nn.Conv1d(hid_chan, hid_chan, kernel_size, padding=padding, dilation=dilation, groups=hid_chan)
        self.shared_block = nn.Sequential(in_conv1d, nn.PReLU(), GlobLN(hid_chan), depth_conv1d, nn.PReLU(), GlobLN(hid_chan))
        self.res_conv = nn.Conv1d(hid_chan, in_chan, 1)
        if skip_out_chan:
            self.skip_conv = nn.Conv1d(hid_chan, skip_out_chan, 1)

    def forward(self, x):
        shared_out = self.shared_block(x)
        res_out = self.res_conv(shared_out)
        if not self.skip_out_chan:
            return res_out
        skip_out = self.skip_conv(shared_out)
        return res_out, skip_out


class TDConvNet(nn.Module):
    """Conv-TasNet's temporal convolutional network (global layer norm, not causal)."""

    def __init__(self, in_chan, n_src, out_chan=None, n_blocks=8, n_repeats=3, bn_chan=128, hid_chan=512,
                 skip_chan=128, conv_kernel_size=3, mask_act="relu"):
        super().__init__()
        self.in_chan = in_chan
        self.n_src = n_src
        out_chan = out_chan if out_chan else in_chan
        self.out_chan = out_chan
        self.n_blocks = n_blocks
        self.n_repeats = n_repeats
        self.bn_chan = bn_chan
        self.hid_chan = hid_chan
        self.skip_chan = skip_chan
        self.conv_kernel_size = conv_kernel_size
        self.mask_act = mask_act
        self.bottleneck = nn.Sequential(GlobLN(in_chan), nn.Conv1d(in_chan, bn_chan, 1))
        self.TCN = nn.ModuleList()
        for _r in range(n_repeats):
            for x in range(n_blocks):
                padding = (conv_kernel_size - 1) * 2 ** x // 2
                self.TCN.append(Conv1DBlock(bn_chan, hid_chan, skip_chan, conv_kernel_size, padding=padding, dilation=2 ** x))
        mask_conv_inp = skip_chan if skip_chan else bn_chan
        self.mask_net = nn.Sequential(nn.PReLU(), nn.Conv1d(mask_conv_inp, n_src * out_chan, 1))
        self.output_act = mask_activation(mask_act)

    def forward(self, mixture_w):
        batch, _, n_frames = mixture_w.size()
        output = self.bottleneck(mixture_w)
        skip_connection = torch.tensor([0.0], device=output.device)
        for layer in self.TCN:
            tcn_out = layer(output)
            if self.skip_chan:
                residual, skip = tcn_out
                skip_connection = skip_connection + skip
            else:
                residual = tcn_out
            output = output + residual
        mask_inp = skip_connection if self.skip_chan else output
        score = self.mask_net(mask_inp)
        score = score.view(batch, self.n_src, self.out_chan, n_frames)
        return self.output_act(score)


def mask_activation(name: str) -> nn.Module:
    """asteroid.masknn.activations.get for the names MedleyVox configs use."""
    name = (name or "linear").lower()
    if name == "linear":
        return nn.Identity()
    if name == "relu":
        return nn.ReLU()
    if name == "sigmoid":
        return nn.Sigmoid()
    if name == "softmax":
        return nn.Softmax(dim=1)
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"MedleyVox: unsupported mask activation {name!r}")


# --- the model ------------------------------------------------------------------------------------------
def pad_x_to_y(x, y):
    inp_len = y.shape[-1]
    output_len = x.shape[-1]
    return F.pad(x, [0, inp_len - output_len])


class MedleyVoxNet(nn.Module):
    """``BaseEncoderMaskerDecoder_mixture_consistency``: encode, mask, decode, then share the
    residual of the mixture equally between the sources so they sum to it."""

    def __init__(self, encoder, masker, decoder, sample_rate: int = 24000):
        super().__init__()
        self.encoder = encoder
        self.masker = masker
        self.decoder = decoder
        self.sample_rate = sample_rate
        self.n_src = masker.n_src

    def forward(self, wav):
        shape = wav.shape
        if wav.ndim == 1:
            wav = wav.reshape(1, 1, -1)
        elif wav.ndim == 2:
            wav = wav.unsqueeze(1)
        tf_rep = self.encoder(wav)                      # the encoder activation is linear
        est_masks = self.masker(tf_rep)
        masked_tf_rep = est_masks * tf_rep.unsqueeze(1)
        decoded = self.decoder(masked_tf_rep)
        reconstructed = pad_x_to_y(decoded, wav)
        if len(shape) == 1:
            reconstructed = reconstructed.squeeze(0)
            wav = wav.squeeze(0)
        reconstructed = reconstructed + 1 / reconstructed.shape[-2] * (wav - reconstructed.sum(dim=-2, keepdim=True))
        return reconstructed


# --- construction from the repository's json ------------------------------------------------------------
def model_args_from_json(path) -> dict:
    """The ``args`` dict of a MedleyVox ``{target}.json`` (an argparse namespace saved as JSON)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    args = data.get("args", data) if isinstance(data, dict) else None
    if not isinstance(args, dict) or "architecture" not in args:
        raise ValueError("not a MedleyVox config: no args.architecture")
    return args


def build_from_args(args: dict) -> MedleyVoxNet:
    architecture = str(args.get("architecture", ""))
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError(f"MedleyVox: architecture {architecture!r} is not supported (only {SUPPORTED_ARCHITECTURES})")
    consistency = str(args.get("mixture_consistency") or "")
    if consistency not in SUPPORTED_CONSISTENCY:
        raise ValueError(f"MedleyVox: mixture_consistency {consistency!r} is not supported (only {SUPPORTED_CONSISTENCY})")
    sample_rate = int(args.get("sample_rate", 24000))
    nfft, nhop = int(args["nfft"]), int(args["nhop"])
    encoder, decoder = make_enc_dec(nfft, nfft, nhop, sample_rate)
    masker = TDConvNet(in_chan=encoder.n_feats_out, n_src=int(args.get("n_src", 2)), out_chan=None,
                       n_blocks=int(args["n_blocks"]), n_repeats=int(args["n_repeats"]), bn_chan=int(args["bn_chan"]),
                       hid_chan=int(args["hid_chan"]), skip_chan=int(args.get("skip_chan", 0) or 0),
                       mask_act=str(args.get("mask_act", "relu")))
    return MedleyVoxNet(encoder, masker, decoder, sample_rate)


def is_medleyvox_state_dict(keys: Iterable[str]) -> bool:
    """A MedleyVox checkpoint: the EMA wrapper's prefixes or the bare encoder / masker / decoder."""
    keys = set(keys)
    bare = {k[len(EMA_PREFIX):] for k in keys if k.startswith(EMA_PREFIX)} or keys
    return any(k.startswith("masker.TCN.") for k in bare) and any(k.startswith("encoder.filterbank.") for k in bare)


def ema_state_dict(state_dict: dict, use_ema: bool = True) -> dict:
    """The network's own state dict out of an ``ema_pytorch`` wrapper (the EMA weights, as the
    reference inference uses them, or the online ones), or the dict itself when it is bare."""
    prefix = EMA_PREFIX if use_ema else ONLINE_PREFIX
    if any(k.startswith(prefix) for k in state_dict):
        return {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
    return {k: v for k, v in state_dict.items() if k not in ("initted", "step")}
