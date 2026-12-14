"""Direct MP3 stream -> overlapping Demucs windows -> six stereo PCM channels."""
import ssl
import struct
import sys
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, build_opener, Request

import certifi
import miniaudio
import numpy as np

RATE = 44100
STEMS = ("vocals", "drums", "bass", "guitar", "piano", "other")


def validate_url(url):
    parts = urlsplit(url)
    local = parts.scheme == "http" and parts.hostname in ("localhost", "127.0.0.1", "::1")
    if (not local and parts.scheme != "https") or not parts.hostname or parts.username is not None:
        raise ValueError("Expected a direct HTTPS audio link")
    return url


class AudioRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, validate_url(newurl))


class MP3Source(miniaudio.StreamableSource):
    def __init__(self, response):
        self.response = response

    def read(self, num_bytes):
        return self.response.read(num_bytes)


def decode(url):
    context = ssl.create_default_context(cafile=certifi.where())
    opener = build_opener(AudioRedirect(), HTTPSHandler(context=context))
    request = Request(validate_url(url), headers={"Accept": "audio/mpeg", "Icy-MetaData": "0"})
    with opener.open(request, timeout=15) as response:
        if response.headers.get_content_type() not in ("audio/mpeg", "audio/mp3", "audio/x-mp3", "application/octet-stream"):
            raise ValueError("Expected MP3 audio")
        source = MP3Source(response)
        for samples in miniaudio.stream_any(source, miniaudio.FileFormat.MP3,
                                             miniaudio.SampleFormat.FLOAT32, frames_to_read=RATE // 2):
            yield np.frombuffer(samples, dtype=np.float32).reshape(-1, 2).T
        if source.error_in_readcallback:
            raise source.error_in_readcallback


def decode_pcm(source):
    """FFmpeg supplies interleaved little-endian stereo float32 at 44.1 kHz."""
    while data := source.read(RATE // 2 * 8):
        if len(data) % 8:
            raise ValueError("Incomplete stereo frame")
        yield np.frombuffer(data, dtype="<f4").reshape(-1, 2).T


def separate_blocks(chunks, predict, window=6 * RATE, fade=RATE // 2):
    """Hold back the overlap for a linear crossfade. Emit each frame once."""
    audio = np.empty((2, window), dtype=np.float32)
    ramp = np.linspace(0, 1, fade, dtype=np.float32)
    tail = None
    used = 0
    for chunk in chunks:
        while chunk.shape[1]:
            n = min(window - used, chunk.shape[1])
            audio[:, used:used+n] = chunk[:, :n]
            used += n
            chunk = chunk[:, n:]
            if used == window:
                stems = predict(audio)
                if tail is not None:
                    stems[..., :fade] = tail * (1 - ramp) + stems[..., :fade] * ramp
                yield stems[..., :-fade]
                tail = stems[..., -fade:].copy()
                audio[:, :fade] = audio[:, -fade:]
                used = fade
    if tail is not None and used == fade:
        yield tail
    elif used:
        audio[:, used:] = 0
        stems = predict(audio)
        if tail is not None:
            stems[..., :fade] = tail * (1 - ramp) + stems[..., :fade] * ramp
        yield stems[..., :used]


def predictor(repo):
    import torch
    from uvr6.archs.demucs.apply import apply_model
    from uvr6.archs.demucs.pretrained import get_model

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = get_model("htdemucs_6s", repo=repo).eval().to(device)
    indices = [model.sources.index(name) for name in STEMS]

    @torch.inference_mode()
    def predict(audio):
        mix = torch.from_numpy(audio)
        ref = mix.mean(0)
        scale = ref.std().clamp_min(1e-6)
        center = ref.mean()
        result = apply_model(model, ((mix - center) / scale)[None], shifts=0, split=False, device=device)
        return (result[0, indices].cpu() * scale + center).numpy()

    return predict


def run(repo, *, pcm=False):
    # Keep signed URLs out of argv and diagnostics. stdout carries binary PCM.
    output = sys.stdout.buffer
    sys.stdout = sys.stderr
    chunks = decode_pcm(sys.stdin.buffer) if pcm else decode(sys.stdin.readline().strip())
    try:
        predict = predictor(repo)
    except Exception:
        return 3
    try:
        for stems in separate_blocks(chunks, predict):
            output.write(struct.pack("<I", stems.shape[-1]))
            output.write(stems.astype("<f4", copy=False).tobytes())
            output.flush()
        return 0
    except Exception:
        return 4
