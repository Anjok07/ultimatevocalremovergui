"""Drive AudioSR's pipeline to a 32 bit float output.

usage: audiosr_float.py <repo> <checkpoint.bin> <hf cache dir> <input wav> <out dir> <device cpu|cuda>
       <ddim steps> <guidance scale> <seed> [chunk]

Everything is the repository's own code called the way ``audiosr/__main__.py`` calls it:
``build_model`` and ``super_resolution`` (or ``super_resolution_long_audio`` with ``chunk``, the
entry point's ``--chunking`` with its default 15 s chunks and 2 s overlap). Two things differ from
the entry point. The output is written by soundfile as FLOAT and cut to the input's duration in
samples, where the entry point writes 16 bit PCM and cuts with ffmpeg stream copy. And
``torch.set_float32_matmul_precision("high")`` is not called: the entry point allows TF32 matrix
products on CUDA, which UVR never does, so the CUDA comparison runs both sides in full precision.
"""
import os
import sys

repo, checkpoint, hf_cache, input_path, out_dir, device = sys.argv[1:7]
steps, guidance, seed = int(sys.argv[7]), float(sys.argv[8]), int(sys.argv[9])
chunk = len(sys.argv) > 10 and sys.argv[10] == "chunk"
os.environ.setdefault("HF_HOME", hf_cache)
sys.path.insert(0, repo)
os.chdir(repo)


def _soundfile_load(path, *args, **kwargs):
    """torchaudio.load through soundfile: torchaudio 2.11's own reader needs torchcodec, which is not
    installed here. A PCM or float wav decodes to the same float32 samples either way."""
    import soundfile as sf
    import torch

    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), sr


import torchaudio  # noqa: E402

torchaudio.load = _soundfile_load

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

import audiosr.pipeline  # noqa: E402
from audiosr import build_model, super_resolution, super_resolution_long_audio  # noqa: E402

audiosr.pipeline.download_checkpoint = lambda name="basic": checkpoint
model = build_model(model_name="basic", device=device)
if chunk:
    waveform = super_resolution_long_audio(model, input_path, seed=seed, guidance_scale=guidance, ddim_steps=steps,
                                           chunk_duration_s=15, overlap_duration_s=2)
    waveform = waveform.cpu().numpy()[None] if isinstance(waveform, torch.Tensor) else waveform[None]
else:
    waveform = super_resolution(model, input_path, seed=seed, guidance_scale=guidance, ddim_steps=steps, latent_t_per_second=12.8)
info = sf.info(input_path)
length = int(round(info.frames / info.samplerate * 48000))
data = np.asarray(waveform[0]).T[:length]
if data.ndim == 1:
    data = data[:, None]
os.makedirs(out_dir, exist_ok=True)
base = os.path.splitext(os.path.basename(input_path))[0]
sf.write(os.path.join(out_dir, base + "_AudioSR_Processed_48K.wav"), data, 48000, subtype="FLOAT")
print("wrote", out_dir, data.shape)
