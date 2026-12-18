"""DeFormer (Meta AI): latent based music source separation into twelve stems.

Vendored from ``deformer/model`` of https://github.com/facebookresearch/DeFormer at commit
5adac7a7b51dab825457565a207fcfaae3d838cd (Tal and Adi, "DeFormer: Latent-Based Music Source
Separation Beyond Four Stems", arXiv 2612.27220). Code and weights are licensed CC-BY-NC 4.0
(the LICENSE file beside this one): non-commercial use only.

What changed, at inference only (training keeps the upstream path):

* ``DeFormer._body_autocast`` turns its bf16 autocast on only for cards with native bf16, so older
  cards run in float32.
* ``ResidualAttention`` and ``ResidualMLP`` run their rows in slices (``layers.INFERENCE_SLICE_ELEMENTS``)
  and ``DeFormer._decode_per_slot`` decodes one stem at a time. Every row and every stem is
  independent, so the arithmetic is the same (float32: within 3e-7 of the upstream path); one 4 s
  window of DeFormer-S peaks at about 4.3 GB instead of more than 7.5 GB.

The rest of the upstream package
(training, data, the Separator and audio I/O) is not carried over: UVR6's yaml backend does the
whole song overlap add (``uvr6.archs.variants.deformer``).
"""
from uvr6.archs.deformer.deformer import SLOT_NAMES, DeFormer, DeFormerConfig

__all__ = ["SLOT_NAMES", "DeFormer", "DeFormerConfig"]
