"""The two stage U-Net denoiser for historical recordings (Moliner and Valimaki, ICASSP 2022),
the author's PyTorch port from ``eloimoliner/bwe_historical_recordings`` (MIT), in pure torch.

The published PyTorch checkpoint (``checkpoint_denoiser``, 290 MB, 293 tensors) works on a
22.05 kHz mono signal through a 1024 point Hamming STFT with a 256 hop; the TensorFlow original
of the paper works at 44.1 kHz with 2048 / 512. The network's shape (depth, dense block length,
stages, frequency bins) is read from the weights, the sample rate is a model setting.
"""
from uvr6.archs.historical_denoiser.network import (  # noqa: F401
    DenoiserShape, MultiStageDenoiser, build_from_state, describe_state_dict, is_denoiser_state_dict,
)
