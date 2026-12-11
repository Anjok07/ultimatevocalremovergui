"""The subband filter bank (MSST sub_roformer dsp/subband_fast_triangle.py).

The arithmetic is the reference's. One thing is added for UVR: ``_on`` hands a filter buffer on
the device of the signal, so the bank can run on the CPU while the module sits on a device that
has no FFT or complex tensors (``uvr6.archs.device_ops.cpu_for`` decides that in the network).
When the signal is on the module's own device, ``_on`` returns the buffer itself.
"""
import math

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange
from torch import Tensor

from .analytic import analytic_to_real, real_to_analytic
from .convolve import polyphase_fftconvolve
from .upsample import polyphase_fftupsample
from .utils import shift_frequency


# scipy.signal's two filter designers, imported when a filter bank is first built and not when this
# module is loaded. The reference has ``from scipy.signal import firwin, firwin2``
# at the top. UVR's model installer loads every network's module to list the kinds it knows, and that
# one line brought all of scipy.signal in with it: about a second on a slower machine at the first
# visit to the Installed Models page, for a network nobody was running. The same two functions are
# called with the same arguments below, so every sample is what it was.
def firwin(*args, **kwargs):
    from scipy.signal import firwin as scipy_firwin

    return scipy_firwin(*args, **kwargs)


def firwin2(*args, **kwargs):
    from scipy.signal import firwin2 as scipy_firwin2

    return scipy_firwin2(*args, **kwargs)


class SubbandFilter(nn.Module):
    r"""Save memory version. Split signal into subbands."""

    def __init__(
        self, 
        sr: int, 
        banks: list[tuple[int, int]],
        factor: int,
        chunk_size = 4,
        bandpass_filter_len = 48000,
        upsample_filter_len = 12000
    ):
        r"""
        k: n_bands
        m: filter_len
        """

        super().__init__()

        self.sr = sr
        self.banks = banks
        self.window_type = "hamming"
        self.factor = factor
        self.chunk_size = chunk_size
        self.bandpass_filter_len = bandpass_filter_len
        self.upsample_filter_len = upsample_filter_len

        # Bandpass filter
        n_banks = len(banks)
        N = self.bandpass_filter_len - 1
        w = torch.zeros((n_banks, self.bandpass_filter_len))  # (k, n)
        for i in range(n_banks):
            if i == 0:
                w[i, 1 : ] = self.lowpass(banks[i], N)
            elif i == n_banks - 1:
                w[i, 1 :] = self.highpass(banks[i], N)
            else:
                w[i, 1 :] = self.bandpass(banks[i], N)
        self.register_buffer("w", w)  # (k, n)

        # Check Nyquist sampling rate
        bandwidths = [bank[-1] - bank[0] for bank in banks]  # (k,)
        assert max(bandwidths) <= sr / self.factor

        # Center frequency
        self.register_buffer("f_center", Tensor([np.mean(bank) for bank in banks]))  # (k,)

        # Upsample filter
        up = torch.zeros(self.upsample_filter_len)
        up[1 :] = torch.from_numpy(firwin(
            numtaps=self.upsample_filter_len - 1, 
            cutoff=1. / self.factor, 
            pass_zero="lowpass",
            window="hamming"
        ))
        self.register_buffer("up", up)

    def _on(self, name: str, like: Tensor) -> Tensor:
        """The buffer ``name`` on the device of ``like``: the buffer itself when it is already
        there, else a copy kept until the buffer changes or the module moves."""
        value = getattr(self, name)
        if value.device == like.device:
            return value
        moved = self.__dict__.setdefault("_moved", {})
        key = (id(value), value._version, like.device)
        entry = moved.get(name)
        if entry is None or entry[0] != key:
            entry = (key, value.to(like.device))
            moved[name] = entry
        return entry[1]

    def _apply(self, function, recurse=True):
        self.__dict__.setdefault("_moved", {}).clear()
        return super()._apply(function, recurse=recurse)

    def analysis(self, x: Tensor) -> Tensor:
        r"""Split signal into subbands.

        b: batch_size
        c: audio_channels
        l: audio_samples
        k: n_bands

        Args:
            x: (b, c, l)

        Returns:
            out: (b, c, k, l)
        """ 

        # self.factor = 10
        B, C, L = x.shape
        x = real_to_analytic(x)  # (b, c, l_up)

        x = bandpass_demodulate_downsample(
            x=rearrange(x, 'b c l -> (b c) l'),
            h=self._on("w", x), 
            sr=self.sr, 
            freq=-self._on("f_center", x), 
            factor=self.factor, 
            chunk_size=self.chunk_size
        )  # (b*c, k, l_down)
        out = rearrange(x, '(b c) k l -> b c k l', b=B)

        return out
    

    def synthesis(self, x: Tensor) -> Tensor:
        r"""Sum subband signals into original signal.

        b: batch_size
        c: audio_channels
        l: audio_samples
        k: n_bands

        Args:
            x: (b, c, k, l)

        Returns:
            out: (b, c, l)
        """
        B = x.shape[0]
        
        x = upsample_modulate_sum(
            x=rearrange(x, 'b c k l -> (b c) k l'), 
            up=self._on("up", x), 
            sr=self.sr, 
            freq=self._on("f_center", x), 
            factor=self.factor, 
            chunk_size=self.chunk_size
        )
        x = rearrange(x, '(b c) l -> b c l', b=B)
        out = analytic_to_real(x)  # (b, c, l)

        return out

    def lowpass(self, banks: list[float], n: int) -> Tensor:
        h = firwin2(
            numtaps=n,
            freq=banks + [self.sr / 2],
            gain=[1., 0., 0.],
            fs=self.sr,
            window=self.window_type
        )
        return torch.from_numpy(h)  # (n,)

    def bandpass(self, banks: list[float], n: int) -> Tensor:
        if banks[0] == 0:
            h = firwin2(
                numtaps=n,
                freq=banks + [self.sr / 2],
                gain=[0., 1., 0., 0.],
                fs=self.sr,
                window=self.window_type
            )
        elif banks[-1] == self.sr / 2:
            h = firwin2(
                numtaps=n,
                freq=[0.] + banks,
                gain=[0., 0., 1., 0.],
                fs=self.sr,
                window=self.window_type
            )
        else:
            h = firwin2(
                numtaps=n,
                freq=[0.] + banks + [self.sr / 2],
                gain=[0., 0., 1., 0., 0.],
                fs=self.sr,
                window=self.window_type
            )
        return torch.from_numpy(h)  # (n,)

    def highpass(self, banks: list[float], n: int) -> Tensor:
        h = firwin2(
            numtaps=n,
            freq=[0.] + banks,
            gain=[0., 0., 1.],
            fs=self.sr,
            window=self.window_type
        )
        return torch.from_numpy(h)  # (n,)


def bandpass_demodulate_downsample(
    x: Tensor, 
    h: Tensor, 
    sr: int, 
    freq: Tensor, 
    factor: int,
    chunk_size: int
) -> Tensor:
    r"""
    1. Bandpass: Split signal into subbands
    2. Demodulate: Shift the spectrum to baseband w=0
    3. Downsample.

    b: batch_size
    l: audio_samples
    k: n_bands
    n: filter_len

    Args:
        x: (b, l)
        h: (k, n)
        sr: int
        freq: (k,)
        factor: int

    Returns:
        out: (b, k, l_down)
    """
    B = x.shape[0]
    K = h.shape[0]
    L = math.ceil(x.shape[1] / factor)

    out = torch.empty(B, K, L, dtype=x.dtype, device=x.device)  # (b, k, l_out)
    k = 0

    while k < K:

        # Split into bands
        e = polyphase_fftconvolve(x, h[k : k + chunk_size, :], factor)  # (b, s, l_up)

        # Demodulate
        e = shift_frequency(e, freq[k : k + chunk_size], sr, factor)  # (b, s, l_up)
        
        # Downsample
        out[:, k : k + chunk_size, :] = e  # (b, s, l_down)

        k += chunk_size

    return out


def upsample_modulate_sum(
    x: Tensor, 
    up: Tensor, 
    sr: int, 
    freq: Tensor, 
    factor: int,
    chunk_size: int
):
    r"""
    1. Upsample: Use sinc function to upsample a signal
    2. Modulate: Shift the baseband signal to w0
    3. Sum: Sum subband signals

    b: batch_size
    l: audio_samples
    k: n_bands
    n: filter_len

    Args:
        x: (b, k, l_down)
        up: (n,)

    Returns:
        out: (b, l)
    """

    B, K = x.shape[0 : 2]
    L = x.shape[2] * factor
    
    out = torch.zeros(B, L, dtype=x.dtype, device=x.device)  # (b, l)
    k = 0

    while k < K:
        
        # Upsample
        e = x[:, k : k + chunk_size, :]
        e = rearrange(e, 'b s l -> (b s) l')  # (b*s, 1, l)
        e = polyphase_fftupsample(e * factor, up, factor)  # (b*s, l)
        e = rearrange(e, '(b s) l -> b s l', b=B) 
        
        # # Modulate
        e = shift_frequency(e, freq[k : k + chunk_size], sr)  # (b, s, l)

        # # Sum
        out.add_(e.sum(dim=1))  # (b, l)
        
        k += chunk_size

    return out
