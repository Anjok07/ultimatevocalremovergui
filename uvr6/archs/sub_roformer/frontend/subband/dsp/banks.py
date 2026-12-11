"""The band layout of the subband filter bank (MSST sub_roformer dsp/banks.py).

Only ``mel_linear_banks_triangle`` is vendored: it is the one layout ``SBRoformer`` accepts
(``bank_type`` mel_linear_triangle). The reference file's other layouts (linear, ERB, exponential)
are not reachable from the network.
"""
import numpy as np


def mel_linear_banks_triangle(
    sr: int,
    n_bands: int,
    max_bandwidth: float
) -> list[tuple[float, float]]:
    r"""Mel bank in low frequency and linear band in high frequency.

    Returns:
        (n_banks, 2)
    """
    freqs = np.linspace(0, hz_to_mel(sr / 2), n_bands + 1)
    freqs = mel_to_hz(freqs)

    if max(np.diff(freqs)) >= max_bandwidth:
        idx = np.argmax(np.diff(freqs) >= max_bandwidth)  # (k1,)
        mel_part = freqs[: idx + 1]  # (k1,)
        linear_part = np.arange(mel_part[-1] + max_bandwidth, sr//2 + max_bandwidth, max_bandwidth)  # (k2,)
        freqs = np.concatenate([mel_part, linear_part])  # (k1+k2,)
        freqs[-1] = sr // 2

    banks = [[freqs[0].item(), freqs[1].item()]]
    banks += [[freqs[i].item(), freqs[i + 1].item(), freqs[i + 2].item()] for i in range(len(freqs) - 2)]
    banks += [[freqs[-2].item(), freqs[-1].item()]]
    return banks


def hz_to_mel(f):
    return 2595 * np.log10(1 + f / 700)


def mel_to_hz(mel):
    return 700 * (10 ** (mel / 2595) - 1)
