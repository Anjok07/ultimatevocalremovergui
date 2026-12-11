"""Drive MedleyVox's svs/inference.py steps to a 32 bit float output.

usage: medleyvox_float.py <repo> <model_dir> <exp_name> <input wav> <out dir> <whole|ola> <True|False gpu>

Everything is the repository's own code (``svs.models.load_model_with_args``,
``svs.functions.load_ola_func_with_args``, ``svs.utils.loudnorm`` and ``db2linear``), called the way
``svs.inference.main`` calls it with the same arguments. The one difference is the final
``sf.write``: FLOAT instead of soundfile's default 16 bit PCM, so the comparison with UVR6 can be
bit exact instead of bounded by rounding. The entry point itself is run too, unchanged, beside this.
"""
import argparse
import json
import os
import sys

repo, model_dir, exp_name, input_path, out_dir, mode = sys.argv[1:7]
use_gpu = len(sys.argv) > 7 and sys.argv[7] == "True"
sys.path.insert(0, repo)
os.chdir(repo)

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import pyloudnorm as pyln  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from svs.models import load_model_with_args  # noqa: E402
from svs.functions import load_ola_func_with_args  # noqa: E402
from svs.utils import loudnorm, db2linear  # noqa: E402

args = argparse.Namespace(target="vocals", exp_name=exp_name, model_dir=model_dir, use_gpu=use_gpu,
                          use_overlapadd="ola" if mode == "ola" else None, ola_window_len=None, ola_hop_len=None,
                          use_ema_model=True, stereo=None, start_sec=0.0, read_length=None, mix_consistent_out=True,
                          reorder_chunks=True, vad_method="spec", spectral_features="mfcc", w2v_ckpt_dir="",
                          w2v_nth_layer_output=[0])
args.exp_result_dir = f"{args.model_dir}/checkpoint/{args.exp_name}"
with open(f"{args.exp_result_dir}/{args.target}.json", "r") as f:
    args_dict = json.load(f)
for key, value in args_dict["args"].items():
    setattr(args, key, value)
model = load_model_with_args(args)
device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
model = model.to(device)
checkpoint = torch.load(f"{args.exp_result_dir}/{args.target}.pth", map_location=device)
model_dict = model.state_dict()
checkpoint = {k.replace("ema_model.module.", ""): v for k, v in checkpoint.items()
              if k.replace("ema_model.module.", "") in model_dict}
model_dict.update(checkpoint)
model.load_state_dict(model_dict)
model.eval()
meter = pyln.Meter(args.sample_rate)
if args.use_overlapadd:
    continuous_nnet = load_ola_func_with_args(args, model, device, meter)
mixture, sr = librosa.load(input_path, sr=args.sample_rate, mono=True, offset=0.0, duration=None, dtype=np.float32)
mixture, adjusted_gain = loudnorm(mixture, -24.0, meter)
mixture = np.expand_dims(mixture, axis=0)
mixture = mixture.reshape(1, mixture.shape[0], mixture.shape[1])
mixture = torch.as_tensor(mixture, dtype=torch.float32).to(device)
with torch.no_grad():
    if args.use_overlapadd:
        out_wavs = continuous_nnet.forward(mixture)
    else:
        out_wavs = model.separate(mixture)
out_wav_1 = out_wavs[0, 0, :].cpu().detach().numpy()
out_wav_2 = out_wavs[0, 1, :].cpu().detach().numpy()
out_wav_1 = out_wav_1 * db2linear(-adjusted_gain)
out_wav_2 = out_wav_2 * db2linear(-adjusted_gain)
os.makedirs(out_dir, exist_ok=True)
base = os.path.splitext(os.path.basename(input_path))[0]
sf.write(os.path.join(out_dir, f"{base}_output_1.wav"), out_wav_1, args.sample_rate, subtype="FLOAT")
sf.write(os.path.join(out_dir, f"{base}_output_2.wav"), out_wav_2, args.sample_rate, subtype="FLOAT")
print("gain", adjusted_gain, "wrote", out_dir)
