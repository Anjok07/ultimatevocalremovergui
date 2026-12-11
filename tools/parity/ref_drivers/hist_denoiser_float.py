"""Drive the historical denoiser's ``inference_pipeline.py`` denoiser path to a 32 bit float output.

usage: hist_denoiser_float.py <repo> <checkpoint_denoiser> <input wav> <out dir> <cpu|cuda>

Everything is the repository's own code (``models.denoiser.MultiStage_denoise``, ``utils.utils``
``do_stft`` and ``do_istft``) called the way ``inference_pipeline.run`` calls it with the config's
denoiser arguments, the same five second segments, the same Hann crossfade and the same float64
accumulation. The differences: the bandwidth extension generator the pipeline also loads is not
loaded (it is not used when ``inference.use_bwe`` is False), hydra is not involved, and the final
``sf.write`` is FLOAT instead of soundfile's default 16 bit PCM, so the comparison with UVR6 can be
bit exact.
"""
import os
import sys

repo, ckpt_path, input_path, out_dir, device_name = sys.argv[1:6]
sys.path.insert(0, repo)
os.chdir(repo)

import numpy as np  # noqa: E402
import scipy.signal  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import utils.utils as utils  # noqa: E402
import models.denoiser as denoiser  # noqa: E402

device = torch.device("cuda" if device_name == "cuda" and torch.cuda.is_available() else "cpu")
conf = OmegaConf.load(os.path.join(repo, "conf", "conf.yaml"))
args = conf
unet_model = denoiser.MultiStage_denoise(unet_args=args.denoiser)
unet_model.load_state_dict(torch.load(ckpt_path, map_location=device))
unet_model.to(device)


def apply_denoiser_model(segment):
    segment_TF = utils.do_stft(segment, win_size=args.stft.win_size, hop_size=args.stft.hop_size, device=device)
    with torch.no_grad():
        pred = unet_model(segment_TF)
    if args.denoiser.num_stages > 1:
        pred = pred[0]
    return utils.do_istft(pred, args.stft.win_size, args.stft.hop_size, device)


data, samplerate = sf.read(input_path)
if len(data.shape) > 1:
    data = np.mean(data, axis=1)
if samplerate != 22050:
    data = scipy.signal.resample(data, int((22050 / samplerate) * len(data)) + 1)
segment_size = 22050 * 5
length_data = len(data)
overlapsize = 1024
window = np.hanning(2 * overlapsize)
window_right = window[overlapsize::]
window_left = window[0:overlapsize]
pointer = 0
denoised_data = np.zeros(shape=(len(data),))
numchunks = int(np.ceil(length_data / segment_size))
for i in range(numchunks):
    if pointer + segment_size < length_data:
        segment = data[pointer:pointer + segment_size]
        segment = torch.from_numpy(segment).type(torch.FloatTensor).to(device)
        segment = torch.unsqueeze(segment, 0)
        denoised_time = apply_denoiser_model(segment)
        denoised_time = denoised_time[0].detach().cpu().numpy()
        if pointer == 0:
            denoised_time = np.concatenate((denoised_time[0:int(segment_size - overlapsize)],
                                            np.multiply(denoised_time[int(segment_size - overlapsize):segment_size], window_right)), axis=0)
        else:
            denoised_time = np.concatenate((np.multiply(denoised_time[0:int(overlapsize)], window_left),
                                            denoised_time[int(overlapsize):int(segment_size - overlapsize)],
                                            np.multiply(denoised_time[int(segment_size - overlapsize):int(segment_size)], window_right)), axis=0)
        denoised_data[pointer:pointer + segment_size] = denoised_data[pointer:pointer + segment_size] + denoised_time
        pointer = pointer + segment_size - overlapsize
    else:
        segment = data[pointer::]
        lensegment = len(segment)
        segment = np.concatenate((segment, np.zeros(shape=(int(segment_size - len(segment)),))), axis=0)
        segment = torch.from_numpy(segment).type(torch.FloatTensor).to(device)
        segment = torch.unsqueeze(segment, 0)
        denoised_time = apply_denoiser_model(segment)
        denoised_time = denoised_time[0].detach().cpu().numpy()
        if pointer != 0:
            denoised_time = np.concatenate((np.multiply(denoised_time[0:int(overlapsize)], window_left),
                                            denoised_time[int(overlapsize):int(segment_size)]), axis=0)
        denoised_data[pointer::] = denoised_data[pointer::] + denoised_time[0:lensegment]

os.makedirs(out_dir, exist_ok=True)
base = os.path.splitext(os.path.basename(input_path))[0]
sf.write(os.path.join(out_dir, f"{base}_denoised.wav"), denoised_data, 22050, subtype="FLOAT")
print("wrote", out_dir)
