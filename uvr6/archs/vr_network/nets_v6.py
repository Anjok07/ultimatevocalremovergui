"""The vocal-remover v6 network (tsurumeso/vocal-remover v6.0.0b4, MIT licence, (c) 2019 tsurumeso).

UVR's VR models are tsurumeso's v5 networks (``nets.py`` and ``nets_new.py``). The v6 generation keeps
the cascaded band nets but changes three things that matter for inference, so it is a separate
class rather than a flag on ``nets_new.CascadedNet``:

* the output convolution predicts a mask for BOTH stems (``nin * 2`` channels: the first half for
  the primary output, the second half for the other), where v5 predicted one mask and took
  ``1 - mask`` for the other stem;
* a ``complex`` variant takes the complex spectrogram (real and imaginary parts, four input
  channels) and predicts a complex, tanh bounded mask (eight output channels);
* there is no ``aux_out`` head and the capacity (``nout``, ``nout_lstm``) is not tied to the file size.

The layers are identical to v5.1's, so ``layers_new`` is reused. The state dict of a v6 model is
told apart from a v5.1 one by the shape of ``out.weight`` and the absence of ``aux_out``
(:func:`describe_state_dict`).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from . import layers_new as layers
from .nets_new import BaseNet


class CascadedNet(nn.Module):
    """tsurumeso v6 ``CascadedNet(n_fft, hop_length, nout, nout_lstm, is_complex)``."""

    def __init__(self, n_fft: int, hop_length: int, nout: int = 32, nout_lstm: int = 128, is_complex: bool = False):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.is_complex = is_complex

        self.max_bin = n_fft // 2
        self.output_bin = n_fft // 2 + 1
        self.nin_lstm = self.max_bin // 2
        self.offset = 64

        self.nin = 4 if is_complex else 2

        self.stg1_low_band_net = nn.Sequential(
            BaseNet(self.nin, nout // 2, self.nin_lstm // 2, nout_lstm),
            layers.Conv2DBNActiv(nout // 2, nout // 4, 1, 1, 0),
        )
        self.stg1_high_band_net = BaseNet(self.nin, nout // 4, self.nin_lstm // 2, nout_lstm // 2)

        self.stg2_low_band_net = nn.Sequential(
            BaseNet(nout // 4 + self.nin, nout, self.nin_lstm // 2, nout_lstm),
            layers.Conv2DBNActiv(nout, nout // 2, 1, 1, 0),
        )
        self.stg2_high_band_net = BaseNet(nout // 4 + self.nin, nout // 2, self.nin_lstm // 2, nout_lstm // 2)

        self.stg3_full_band_net = BaseNet(3 * nout // 4 + self.nin, nout, self.nin_lstm, nout_lstm)

        self.out = nn.Conv2d(nout, self.nin * 2, 1, bias=False)

    def forward(self, x):
        if self.is_complex:
            x = torch.cat([x.real, x.imag], dim=1)

        x = x[:, :, :self.max_bin]

        bandw = x.size()[2] // 2
        l1_in = x[:, :, :bandw]
        h1_in = x[:, :, bandw:]
        l1 = self.stg1_low_band_net(l1_in)
        h1 = self.stg1_high_band_net(h1_in)
        aux1 = torch.cat([l1, h1], dim=2)

        l2_in = torch.cat([l1_in, l1], dim=1)
        h2_in = torch.cat([h1_in, h1], dim=1)
        l2 = self.stg2_low_band_net(l2_in)
        h2 = self.stg2_high_band_net(h2_in)
        aux2 = torch.cat([l2, h2], dim=2)

        f3_in = torch.cat([x, aux1, aux2], dim=1)
        f3 = self.stg3_full_band_net(f3_in)

        if self.is_complex:
            mask = self.out(f3)
            mask = torch.complex(mask[:, :self.nin], mask[:, self.nin:])
            mask = self.bounded_mask(mask)
        else:
            mask = torch.sigmoid(self.out(f3))

        mask = F.pad(input=mask, pad=(0, 0, 0, self.output_bin - mask.size()[2]), mode="replicate")

        return mask

    @staticmethod
    def bounded_mask(mask, eps=1e-8):
        mask_mag = torch.abs(mask)
        return torch.tanh(mask_mag) * mask / (mask_mag + eps)

    def predict_mask(self, x):
        mask = self.forward(x)

        if self.offset > 0:
            mask = mask[:, :, :, self.offset:-self.offset]
            assert mask.size()[3] > 0

        return mask

    def predict(self, x):
        mask = self.forward(x)
        pred = torch.cat([x, x], dim=1) * mask

        if self.offset > 0:
            pred = pred[:, :, :, self.offset:-self.offset]
            assert pred.size()[3] > 0

        return pred


def describe_state_dict(state_dict) -> dict | None:
    """What a VR state dict says about a v6 network: ``{"is_complex", "nout", "nout_lstm", "n_fft"}``,
    or None when the weights are a v5 network (an ``aux_out`` head, or a one stem ``out``)."""
    out = state_dict.get("out.weight")
    if out is None or "aux_out.weight" in state_dict:
        return None
    first = state_dict.get("stg1_low_band_net.0.enc1.conv.0.weight")
    if first is None or out.ndim != 4:
        return None
    nin = int(first.shape[1])
    if nin not in (2, 4) or int(out.shape[0]) != nin * 2:
        return None
    # the LSTM is bidirectional with hidden_size = nout_lstm // 2, so weight_hh_l0 is (2 * nout_lstm, nout_lstm // 2)
    lstm = state_dict.get("stg1_low_band_net.0.lstm_dec2.lstm.weight_hh_l0")
    nout_lstm = 2 * int(lstm.shape[1]) if lstm is not None else 128
    # the full band LSTM takes nin_lstm = (n_fft // 2) // 2 inputs, so weight_ih_l0 is (2 * nout_lstm, n_fft // 4)
    full = state_dict.get("stg3_full_band_net.lstm_dec2.lstm.weight_ih_l0")
    n_fft = 4 * int(full.shape[1]) if full is not None else 2048
    return {"is_complex": nin == 4, "nout": int(out.shape[1]), "nout_lstm": nout_lstm, "n_fft": n_fft}
