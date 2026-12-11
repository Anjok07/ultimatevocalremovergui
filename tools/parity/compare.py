"""Sample level comparison of two decoded stems.

Everything here is numpy only, so it runs without a model. The metrics are the
maximum and mean absolute error, the signal to noise ratio of the UVR6
output against the reference (an SDR with the reference as the target), the correlation, the
sample count and channel count of each side, and whether the two are bit identical.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

PCM16_HALF_STEP = 0.5 / 32768.0      # the most a value moves when a float is rounded to 16 bit PCM


@dataclass
class Metrics:
    ref_samples: int
    out_samples: int
    ref_channels: int
    out_channels: int
    compared_samples: int
    max_abs: float
    mean_abs: float
    rms_ref: float
    rms_out: float
    snr_db: float
    correlation: float
    identical: bool

    @property
    def sample_diff(self) -> int:
        return self.out_samples - self.ref_samples

    def as_dict(self) -> dict:
        d = asdict(self)
        d["sample_diff"] = self.sample_diff
        return d


def _as_2d(x) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim == 1:
        a = a[:, None]
    return a


def compare_arrays(reference, output, ref_channel=None, out_channel=None) -> Metrics:
    """Compare ``output`` (UVR6) with ``reference``, both ``(samples, channels)`` or ``(samples,)``.

    ``ref_channel`` / ``out_channel`` pick one channel of either side (a mono reference against the
    left channel of a UVR6 stem, say). Otherwise the channel counts must agree, except that a mono
    reference is compared against every channel of the output (UVR writes a mono model's result as
    two equal channels). Lengths may differ: the overlap is compared and the difference recorded."""
    ref = _as_2d(reference)
    out = _as_2d(output)
    ref_samples, out_samples = int(ref.shape[0]), int(out.shape[0])
    ref_channels, out_channels = int(ref.shape[1]), int(out.shape[1])
    if ref_channel is not None:
        ref = ref[:, ref_channel:ref_channel + 1]
    if out_channel is not None:
        out = out[:, out_channel:out_channel + 1]
    if ref.shape[1] == 1 and out.shape[1] > 1:
        ref = np.repeat(ref, out.shape[1], axis=1)
    if ref.shape[1] != out.shape[1]:
        raise ValueError(f"channel counts differ: reference {ref.shape[1]}, output {out.shape[1]}")
    n = min(ref.shape[0], out.shape[0])
    a, b = ref[:n].astype(np.float64), out[:n].astype(np.float64)
    diff = np.abs(a - b)
    err = float(np.sum((a - b) ** 2))
    sig = float(np.sum(a ** 2))
    if err == 0.0:
        snr = float("inf")
    elif sig == 0.0:
        snr = float("-inf")
    else:
        snr = 10.0 * np.log10(sig / err)
    if n > 1 and a.std() > 0 and b.std() > 0:
        corr = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    else:
        corr = float("nan")
    return Metrics(
        ref_samples=ref_samples, out_samples=out_samples,
        ref_channels=ref_channels, out_channels=out_channels, compared_samples=int(n),
        max_abs=float(diff.max()) if n else float("nan"),
        mean_abs=float(diff.mean()) if n else float("nan"),
        rms_ref=float(np.sqrt(np.mean(a ** 2))) if n else 0.0,
        rms_out=float(np.sqrt(np.mean(b ** 2))) if n else 0.0,
        snr_db=float(snr), correlation=corr,
        identical=bool(n == ref_samples == out_samples and err == 0.0),
    )


SILENT_RMS = 1e-4       # a reference stem quieter than this (-80 dBFS) carries no signal to measure an SNR against


def near_silent(metrics: Metrics, silent_rms: float = SILENT_RMS) -> bool:
    """True when the reference stem is practically silence: its RMS is below ``silent_rms``."""
    return bool(np.isfinite(metrics.rms_ref) and metrics.rms_ref < silent_rms)


def passes(metrics: Metrics, max_abs: float, min_snr_db: float = float("-inf"),
           max_sample_diff: int = 0, silent_rms: float = SILENT_RMS) -> bool:
    """The pass rule of a case: the largest difference within ``max_abs`` (0 means bit identical),
    the SNR at least ``min_snr_db``, and the lengths within ``max_sample_diff`` samples. The SNR
    floor is not applied to a near silent reference stem (RMS below ``silent_rms``): a ratio to
    nothing measures rounding, not the model, and the absolute bound carries the check there."""
    if abs(metrics.sample_diff) > max_sample_diff:
        return False
    if max_abs <= 0:
        return metrics.identical
    if not np.isfinite(metrics.max_abs) or metrics.max_abs > max_abs:
        return False
    if near_silent(metrics, silent_rms):
        return True
    return metrics.snr_db >= min_snr_db


def finite_json(value):
    """JSON has no infinities: write them as strings so a record always loads."""
    if isinstance(value, float):
        if value != value:
            return "nan"
        if value in (float("inf"), float("-inf")):
            return "inf" if value > 0 else "-inf"
        return value
    if isinstance(value, dict):
        return {k: finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]
    return value
