"""MedleyVox (Jeon et al., ICASSP 2023, the CBeast25 fork and its Cyru5/MedleyVox weights): a
Conv-TasNet with an STFT filterbank that separates two singing voices from a mono 24 kHz mix.

Vendored from asteroid 0.7.0 and asteroid-filterbanks 0.4.0 (MIT), only what the published
``conv_tasnet_stft`` models use: the torch STFT filterbank encoder and decoder, global layer
norm, the temporal convolutional masker (``TDConvNet``), the mixture consistent
encoder-masker-decoder of the MedleyVox repository, and the loudness meter of pyloudnorm's
BS.1770 K weighting the reference normalises its input with. Pure torch and numpy, no training
code. The arithmetic follows the originals line for line so a checkpoint produces the same
samples.
"""
from uvr6.archs.medleyvox.loudness import TARGET_LUFS, db2linear, integrated_loudness, loudnorm  # noqa: F401
from uvr6.archs.medleyvox.network import (  # noqa: F401
    EMA_PREFIX, ONLINE_PREFIX, MedleyVoxNet, build_from_args, ema_state_dict, is_medleyvox_state_dict, model_args_from_json,
)
from uvr6.archs.medleyvox.overlap_add import overlap_add_separate  # noqa: F401
