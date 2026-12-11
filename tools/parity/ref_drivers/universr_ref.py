"""UniverSR reference run through the repository's own API with a fixed seed.

usage: universr_ref.py <repo dir> <ckpt> <config> <input wav> <output wav> <input_sr> <seed> [cpu|cuda] [steps] [method] [guidance]

scripts/inference.py has no seed option (each call samples fresh noise), so this driver calls the
same UniverSR.from_local and UniverSR.enhance with the seed argument the library offers. Nothing
else differs from the entry point: torchaudio.save at 48 kHz.
"""
import sys

repo, ckpt, config, src, dst, input_sr, seed = sys.argv[1:8]
device = sys.argv[8] if len(sys.argv) > 8 else "cpu"
steps = int(sys.argv[9]) if len(sys.argv) > 9 else 4
method = sys.argv[10] if len(sys.argv) > 10 else "midpoint"
guidance = float(sys.argv[11]) if len(sys.argv) > 11 else 1.5
sys.path.insert(0, repo)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from universr import UniverSR  # noqa: E402

# torchaudio 2.11 needs torchcodec for file I/O, so the file is read with soundfile
# and handed to enhance as an array (the library's own array path: input_sr says its rate); the
# array is mono float32 as UniverSR._load_audio would make it (channel mean)
data, sr = sf.read(src, dtype="float32", always_2d=True)
assert sr == int(input_sr), (sr, input_sr)
mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
model = UniverSR.from_local(ckpt, config, device=device)
out = model.enhance(np.ascontiguousarray(mono), input_sr=int(input_sr), ode_method=method, ode_steps=steps, guidance_scale=guidance, seed=int(seed))
out = out.cpu().numpy().reshape(-1)
sf.write(dst, out, 48000, subtype="FLOAT")
print("wrote", dst, out.shape)
