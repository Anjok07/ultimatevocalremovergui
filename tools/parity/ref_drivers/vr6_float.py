"""Drive tsurumeso's vocal-remover inference code to a 32 bit float output.

usage: vr6_float.py <repo dir> <model.pth> <input> <output dir> <gpu> [the entry point's arguments]

Everything is the repository's own code (``inference.Separator``, ``lib.spec_utils``, ``lib.nets``),
called the way ``inference.main`` calls it with the same arguments. The one difference is the
final ``sf.write``: FLOAT instead of the default 16 bit PCM, so the comparison with UVR6 can be bit
exact instead of bounded by rounding. The entry point itself is run too, unchanged, beside this.
"""
import argparse
import os
import sys

repo, model_path, input_path, output_dir, gpu = sys.argv[1:6]
rest = sys.argv[6:]
sys.path.insert(0, repo)
os.chdir(repo)

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

import inference  # noqa: E402  (the repository's entry point module)
from lib import nets, spec_utils  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--sr", "-r", type=int, default=44100)
p.add_argument("--n_fft", "-f", type=int, default=2048)
p.add_argument("--hop_length", "-H", type=int, default=1024)
p.add_argument("--batchsize", "-B", type=int, default=4)
p.add_argument("--cropsize", "-c", type=int, default=256)
p.add_argument("--complex", "-X", action="store_true")
args = p.parse_args(rest)

device = torch.device("cpu")
if int(gpu) >= 0 and torch.cuda.is_available():
    device = torch.device("cuda:{}".format(int(gpu)))
model = nets.CascadedNet(args.n_fft, args.hop_length, 32, 128, args.complex)
model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.to(device)

X, sr = librosa.load(input_path, sr=args.sr, mono=False, dtype=np.float32, res_type="kaiser_fast")
basename = os.path.splitext(os.path.basename(input_path))[0]
if X.ndim == 1:
    X = np.asarray([X, X])
X_spec = spec_utils.wave_to_spectrogram(X, args.hop_length, args.n_fft)
sp = inference.Separator(model=model, device=device, batchsize=args.batchsize, cropsize=args.cropsize)
y_spec, v_spec = sp.separate(X_spec)
os.makedirs(output_dir, exist_ok=True)
wave = spec_utils.spectrogram_to_wave(y_spec, hop_length=args.hop_length)
sf.write(os.path.join(output_dir, "{}_Instruments.wav".format(basename)), wave.T, sr, subtype="FLOAT")
wave = spec_utils.spectrogram_to_wave(v_spec, hop_length=args.hop_length)
sf.write(os.path.join(output_dir, "{}_Vocals.wav".format(basename)), wave.T, sr, subtype="FLOAT")
print("wrote float stems to", output_dir)
