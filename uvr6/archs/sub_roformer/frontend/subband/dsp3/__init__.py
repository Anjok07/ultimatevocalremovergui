"""The dsp3 subband filter bank of SubRoformer: the original FIR bank with fixed point modulation
(MSST models/sub_roformer/frontend/subband/dsp3). Only the torch implementation is vendored, the
one the reference uses when its compiled kernels are unavailable."""

from ..dsp.banks import mel_linear_banks_triangle

from .subband_fast_triangle import SubbandFilter
from .utils import shift_frequency

__all__ = ["SubbandFilter", "mel_linear_banks_triangle", "shift_frequency"]
