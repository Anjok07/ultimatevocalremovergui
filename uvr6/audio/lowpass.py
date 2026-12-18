"""A clean low pass: zero phase, the same length, the level below the cutoff untouched.

Apollo's Cutoff option uses it on the input before the model hears it. A linear phase FIR with its
delay taken back out, so nothing moves in time: flat up to the cutoff (within 0.0001 dB), 100 dB down
400 Hz above it, steep like the low pass of an MP3 encoder, which is what Apollo was trained on.
"""
from __future__ import annotations

import numpy as np

TRANSITION_HZ = 400.0
STOPBAND_DB = 100.0
BLOCK = 1 << 20         # samples filtered at a time, so an hour of audio needs no more memory than a minute


def lowpass(audio: np.ndarray, sample_rate: int, cutoff_hz: float) -> np.ndarray:
    """``audio`` (samples) or (channels, samples) without what is above ``cutoff_hz``, as float32 of the
    same shape. A cutoff with no room for the filter under half the sample rate returns the audio itself:
    there is nothing above it to remove."""
    from scipy import signal as sps

    nyquist = sample_rate / 2.0
    width = min(TRANSITION_HZ, nyquist - float(cutoff_hz))
    if width < 1.0 or audio.shape[-1] == 0:
        return audio
    taps, beta = sps.kaiserord(STOPBAND_DB, width / nyquist)
    half = int(taps) // 2
    window = sps.firwin(2 * half + 1, float(cutoff_hz) + width / 2.0, window=("kaiser", beta), fs=sample_rate)
    samples = audio.shape[-1]
    out = np.empty(audio.shape, dtype=np.float32)
    for row, filtered in zip(audio.reshape(-1, samples), out.reshape(-1, samples)):
        # the ends carry on as a mirror of the track, so the first and last samples keep their level
        padded = np.pad(row, half, mode="reflect" if samples > half else "edge")
        for start in range(0, samples, BLOCK):
            stop = min(samples, start + BLOCK)
            filtered[start:stop] = sps.oaconvolve(padded[start:stop + 2 * half].astype(np.float64), window, mode="valid")
    return out


__all__ = ["lowpass", "TRANSITION_HZ", "STOPBAND_DB"]
