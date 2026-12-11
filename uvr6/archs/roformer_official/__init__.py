"""The official BS-RoFormer and Mel-RoFormer by asriverwang, as MSST carries them.

Vendored from ``models/BSRoFormer_official`` of Music-Source-Separation-Training by Roman Solovyev
(ZFTurbo), https://github.com/ZFTurbo/Music-Source-Separation-Training, commit 10b47380 (9
November 2026), MSST model types ``bs_roformer_official`` and ``mel_roformer_official``. MSST's
README names https://github.com/asriverwang/BS-RoFormer as the repository of the code (the two
papers are arXiv 2309.02612 and 2310.01809).

Licence: the three source files carry no licence header and no copyright line, and their folder
holds no LICENSE and no README. The MSST repository around them is MIT (Copyright (c) 2024 Roman
Solovyev (ZFTurbo)). The upstream repository states no licence.

What is the same as the reference: every module, parameter and buffer name (``stft.window``,
``istft.window``, ``multi_band_transform``, ``rotary_emb_t``, ``rotary_emb_k``,
``transformer_stack``, ``mask_estimation``), so a state dict trained with MSST or with the
upstream code loads strictly, and every operation of the forward in its order.

What differs, none of it in the math:

* the ``torch.autocast(device_type="cuda", enabled=False)`` blocks around the STFT and the iSTFT
  are gone. UVR never runs a network under autocast, so they had nothing to switch off. The
  ``.float()`` calls they protected stay.
* the STFT, the complex tensor and the iSTFT take the CPU detour
  (``uvr6.archs.device_ops.cpu_for``) on a device that cannot run them (DirectML, older MPS). The
  detour calls the same torchaudio functions the transforms call, with the transform's own window.
* the self tests at the bottom of the reference files are not carried over.
"""

from .bsroformer import BSRoFormer
from .melroformer import MelRoFormer

__all__ = ["BSRoFormer", "MelRoFormer"]
