"""Drive the xlance-msr Space's inference code to a 32 bit float output.

usage: xlance_float.py <space dir> <checkpoint .pth> <input wav> <output wav> [cpu|cuda] [res_type]

Everything is the Space's own code (``inference.load_config_and_state_dict``, ``load_generator``,
``process_audio``), called the way its ``main`` calls them: the config is read from
``./configs/<checkpoint stem>.yaml`` relative to the Space directory, the audio loaded with
soundfile, transposed to (channels, samples), resampled to the config's rate when the file's rate
differs (librosa.resample) and back after. Two differences: the final ``sf.write`` is FLOAT instead
of soundfile's default 16 bit PCM, so the comparison with UVR6 can be bit exact beside the entry
point's own output, and the resample call takes keyword arguments with an explicit ``res_type``
(the Space pins librosa 0.9.2, whose positional call and kaiser_best default do not exist in the
librosa 1.0 of the reference interpreter; soxr_hq is what UVR6 and librosa 1.0 use).
"""
import os
import sys

space, ckpt, src, dst = sys.argv[1:5]
device = sys.argv[5] if len(sys.argv) > 5 else "cpu"
res_type = sys.argv[6] if len(sys.argv) > 6 else "soxr_hq"
sys.path.insert(0, space)
os.chdir(space)

import librosa  # noqa: E402
import soundfile as sf  # noqa: E402

import inference  # noqa: E402  (the Space's entry point module)

config, state_dict = inference.load_config_and_state_dict(ckpt, device)
generator = inference.load_generator(config, state_dict, device=device)
audio, sr = sf.read(src)
model_sr = config["data"]["sample_rate"]
if audio.ndim == 2:
    audio = audio.T
if sr != model_sr:
    audio = librosa.resample(audio, orig_sr=sr, target_sr=model_sr, res_type=res_type)
output_audio = inference.process_audio(config, audio, generator, device=device)
if sr != model_sr:
    output_audio = librosa.resample(output_audio, orig_sr=model_sr, target_sr=sr, res_type=res_type)
if output_audio.ndim == 2:
    output_audio = output_audio.T
sf.write(dst, output_audio, sr, subtype="FLOAT")
print("wrote", dst)
