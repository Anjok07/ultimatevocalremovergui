"""SubRoformer (class ``SBRoformer``): a RoFormer separator over a waveform subband filter bank.

Vendored from ``models/sub_roformer`` of Music-Source-Separation-Training by Roman Solovyev
(ZFTurbo), https://github.com/ZFTurbo/Music-Source-Separation-Training (MIT License), commit
10b47380c0941226a7f1d5ba0cda63957429b7c2, model type ``sub_roformer``. MSST took the package from
the author's repository, https://github.com/ArchiMickey/SubRoformer, and ships its licence beside
the code: MIT License, Copyright (c) 2026 ArchiMickey.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions: The above copyright notice and this
permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

What UVR ships is the pure torch path of the reference, with the same parameter and buffer names
(a published state dict loads strictly) and the same arithmetic:

* ``dsp`` (the default backend, what the author's configs use) and ``dsp3`` (fixed point
  modulation, what MSST's release configs select) are both here. ``dsp3``'s compiled kernels
  (a C++ extension on the CPU, Triton on CUDA, a Metal shader on MPS) are not: the reference
  falls back to its torch implementation when a kernel is unavailable, and that fallback is the
  only ``dsp3`` modulation in this package. ``dsp2`` is named by the reference class but its
  module is not part of MSST, so it is refused here with a clear message.
* The flash_attn attention backend is not shipped. It needs half precision tensors, which UVR
  never computes in. ``torch.nn.functional.scaled_dot_product_attention`` is the reference's own
  default backend.
* On a device without FFT, STFT or complex tensors (torch-directml) the filter bank, the STFT,
  the complex mask arithmetic and the synthesis run on the CPU through
  ``uvr6.archs.device_ops.cpu_for``, and the transformer runs on the device. On the CPU, CUDA and
  a capable MPS nothing moves and the code is the reference's line for line.
"""
from uvr6.archs.sub_roformer.sub_roformer import SBRoformer

__all__ = ["SBRoformer"]
