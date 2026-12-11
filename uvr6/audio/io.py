"""Audio input and output.

UVR5 loaded everything with librosa.load, which meant audioread and FFmpeg
for anything libsndfile could not read, and converted outputs with pydub.
UVR6 reads through soundfile (libsndfile 1.2 decodes wav, flac, ogg,
aiff, mp3 and more) and falls back to an FFmpeg subprocess for the rest.
Outputs are written with soundfile and converted to MP3 with FFmpeg.

Array conventions follow librosa: (channels, samples) float32, or a 1-D
array for mono. 44.1 kHz is the working rate everywhere, as in UVR5.
"""
from __future__ import annotations

import logging
import os
import subprocess
import threading
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import soundfile as sf

from uvr6 import constants as c
from uvr6.inference import timing
from uvr6.platform import find_binary, find_ffmpeg, subprocess_no_window_flags

log = logging.getLogger(__name__)

DEFAULT_SR = 44100

# --- the per file decode cache ------------------------------------------------------------------
# A file that runs more than one model is asked for by every model: the primary, then the
# secondary (a VR model reads the file again at each of its band rates), a pre process model,
# a vocal splitter, every model of a file by file ensemble. Inside ``decode_cache()`` load_audio
# keeps what it decoded and serves a repeated identical request (the same file and the same
# decode arguments) from memory, as a copy, since callers may modify what they get. A request
# that differs in anything that selects the decode (the rate, mono, the offset, the duration,
# the resampler) decodes on its own: a VR model at another band rate still resamples from the
# file's own rate. The cache is thread local, like the timing (uvr6.inference.timing): the
# worker thread that runs the file opens it, nothing else sees it, and the entries go when the
# block ends. A single model file never opens one, so it pays neither the copy nor the held mix.
_local = threading.local()


@contextmanager
def decode_cache():
    """Serve repeated identical decodes from memory inside the block (see above)."""
    previous = getattr(_local, "decode_cache", None)
    cache: dict = {}
    _local.decode_cache = cache
    try:
        yield cache
    finally:
        cache.clear()
        _local.decode_cache = previous


def active_decode_cache() -> dict | None:
    return getattr(_local, "decode_cache", None)


def _decode_key(path: str, sr, mono, offset, duration, dtype, res_type) -> tuple:
    """Everything that selects a decode, with the file's size and modification time so a file
    rewritten between two models is read again.

    The resampler is part of the key only when the file will be resampled: a request at the
    file's own rate never resamples, whatever resampler it names, so the primary's decode at
    44.1 kHz serves a VR model's high band request at 44.1 kHz (which names the band's resampler
    it does not use on such a file). A file soundfile cannot read keeps the resampler in the key."""
    try:
        stat = os.stat(path)
        identity = (stat.st_size, stat.st_mtime_ns)
    except OSError:
        identity = None
    if res_type is not None and sr is not None:
        try:
            if sf.info(path).samplerate == sr:
                res_type = None
        except Exception:
            pass    # a file soundfile cannot open: the decode itself reports what is wrong
    return (path, identity, sr, bool(mono), float(offset), duration, np.dtype(dtype).str, res_type)


class AudioLoadError(Exception):
    pass


def _resample(y: np.ndarray, orig_sr: int, target_sr: int, res_type: str | None = None) -> np.ndarray:
    if orig_sr == target_sr:
        return y
    import librosa

    # Default is librosa 0.10+'s soxr_hq. UVR5 on librosa 0.9.2 got resampy's kaiser_best
    # here, both high quality band limited resamplers. Callers
    # that passed an explicit res_type in UVR5 (the VR band loader) still do.
    return librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr, res_type=res_type or "soxr_hq")


def _to_channels_first(data: np.ndarray) -> np.ndarray:
    """soundfile gives (samples, channels)."""
    if data.ndim == 1:
        return data
    return np.ascontiguousarray(data.T)


def _downmix_extra_channels(y: np.ndarray, path: str) -> np.ndarray:
    """Keep the first two channels of a file with more (UVR5 issues #1964, #2174)."""
    if y.ndim == 2 and y.shape[0] > 2:
        log.warning("%s has %d channels, using the first two", os.path.basename(path), y.shape[0])
        y = np.ascontiguousarray(y[:2])
    return y


def _load_with_soundfile(path, sr: int | None, mono: bool, offset: float, duration: float | None,
                         dtype, res_type: str | None = None) -> tuple[np.ndarray, int]:
    with sf.SoundFile(path) as f:
        native_sr = f.samplerate
        start = int(offset * native_sr)
        frames = -1 if duration is None else int(duration * native_sr)
        if start:
            f.seek(start)
        data = f.read(frames=frames, dtype="float32", always_2d=True)
    y = _to_channels_first(data)
    y = _downmix_extra_channels(y, str(path))
    if mono and y.ndim == 2:
        y = np.mean(y, axis=0)
    elif y.ndim == 2 and y.shape[0] == 1:
        y = y[0]
    if sr is not None:
        y = _resample(y, native_sr, sr, res_type)
        native_sr = sr
    return y.astype(dtype, copy=False), native_sr


def _ffprobe_channels_and_rate(path: str) -> tuple[int, int] | None:
    ffprobe = find_binary("ffprobe")
    if not ffprobe:
        return None
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels,sample_rate",
             "-of", "csv=p=0", path],
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
            creationflags=subprocess_no_window_flags(),      # ffprobe writes UTF-8, not the system's code page
        ).stdout.strip()
        rate_s, ch_s = out.split(",")[:2]
        return int(ch_s), int(rate_s)
    except Exception:
        return None


def _load_with_ffmpeg(path: str, sr: int | None, mono: bool, offset: float, duration: float | None,
                      dtype) -> tuple[np.ndarray, int]:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise AudioLoadError(
            f"{os.path.basename(path)} is not a format soundfile can read and FFmpeg was not found. "
            "Install FFmpeg or convert the file to WAV, FLAC or MP3."
        )
    probe = _ffprobe_channels_and_rate(path)
    channels = 1 if mono else (min(probe[0], 2) if probe else 2)
    out_sr = sr or (probe[1] if probe else DEFAULT_SR)
    cmd = [ffmpeg, "-v", "error", "-nostdin"]
    if offset:
        cmd += ["-ss", f"{offset:.6f}"]
    cmd += ["-i", path]
    if duration is not None:
        cmd += ["-t", f"{duration:.6f}"]
    cmd += ["-vn", "-f", "f32le", "-acodec", "pcm_f32le", "-ac", str(channels), "-ar", str(out_sr), "pipe:1"]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=True, creationflags=subprocess_no_window_flags())
    except subprocess.CalledProcessError as e:
        raise AudioLoadError(f"FFmpeg could not decode {os.path.basename(path)}: {e.stderr.decode(errors='ignore').strip()}") from e
    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    if raw.size == 0:
        raise AudioLoadError(f"FFmpeg produced no audio for {os.path.basename(path)}")
    if channels == 1:
        y = raw.copy()
    else:
        y = np.ascontiguousarray(raw.reshape(-1, channels).T)
    return y.astype(dtype, copy=False), out_sr


def load_audio(path, sr: int | None = DEFAULT_SR, mono: bool = False, offset: float = 0.0,
               duration: float | None = None, dtype=np.float32, res_type: str | None = None) -> tuple[np.ndarray, int]:
    """Drop in for librosa.load(path, sr=, mono=, offset=, duration=, res_type=).
    path may also be a file like object holding WAV data (UVR5 write_array_to_mem).

    Inside ``decode_cache()`` a repeated identical request for a file is served from memory as a
    copy of what the first one decoded (the same values, dtype, shape and layout)."""
    cache = active_decode_cache()
    if cache is None or hasattr(path, "read"):
        return _load_audio(path, sr, mono, offset, duration, dtype, res_type)
    key = _decode_key(str(path), sr, mono, offset, duration, dtype, res_type)
    found = cache.get(key)
    if found is None:
        found = cache[key] = _load_audio(path, sr, mono, offset, duration, dtype, res_type)
    y, rate = found
    return y.copy(order="K"), rate


def _load_audio(path, sr, mono, offset, duration, dtype, res_type) -> tuple[np.ndarray, int]:
    """The decode itself (soundfile, else FFmpeg), timed as the decode stage."""
    with timing.stage(timing.DECODE):
        if hasattr(path, "read"):
            return _load_with_soundfile(path, sr, mono, offset, duration, dtype, res_type)
        path = str(path)
        if not os.path.isfile(path):
            raise AudioLoadError(f"File not found: {path}")
        try:
            return _load_with_soundfile(path, sr, mono, offset, duration, dtype, res_type)
        except (sf.LibsndfileError, RuntimeError, ValueError) as e:
            log.debug("soundfile could not read %s (%s), trying FFmpeg", path, e)
        y, native = _load_with_ffmpeg(path, None, mono, offset, duration, dtype)
        if sr is not None and native != sr:
            y = _resample(y, native, sr, res_type)
            native = sr
        return y, native


def get_duration(path: str | os.PathLike) -> float:
    path = str(path)
    try:
        info = sf.info(path)
        return float(info.frames) / float(info.samplerate)
    except (sf.LibsndfileError, RuntimeError):
        pass
    ffprobe = find_binary("ffprobe")
    if ffprobe:
        try:
            out = subprocess.run(
                [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
                creationflags=subprocess_no_window_flags(),
            ).stdout.strip()
            return float(out)
        except Exception:
            pass
    y, sr = load_audio(path, sr=None, mono=True)
    return y.shape[-1] / sr


def prepare_mix(mix) -> np.ndarray:
    """UVR5 separate.prepare_mix: a path or array becomes a (2, samples) float32 mix at 44.1 kHz."""
    if not isinstance(mix, np.ndarray):
        path = str(mix)
        mix, _ = load_audio(path, sr=DEFAULT_SR, mono=False)     # timed as the decode by load_audio
        # UVR5 retried silent mp3 decodes (rerun_mp3). Keep that safety net through FFmpeg.
        if not np.any(mix) and path.lower().endswith(".mp3") and find_ffmpeg():
            with timing.stage(timing.DECODE):
                mix, _ = _load_with_ffmpeg(path, DEFAULT_SR, False, 0.0, None, np.float32)
    else:
        mix = mix.T
    if mix.ndim == 1:
        mix = np.asfortranarray([mix, mix])
    return mix


def verify_audio(path: str | os.PathLike) -> tuple[bool, str]:
    """UVR5 verify_audio: decode the first three seconds. Returns (ok, error text)."""
    try:
        load_audio(path, sr=DEFAULT_SR, mono=False, duration=3)
        return True, ""
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def write_audio(path: str | os.PathLike, data: np.ndarray, samplerate: int, subtype: str = "PCM_16") -> None:
    """data is (samples, channels) as UVR5 passed to sf.write."""
    with timing.stage(timing.ENCODE):
        sf.write(str(path), data, samplerate, subtype=subtype)


def resolve_wav_subtype(wav_type_set: str, save_format: str) -> str:
    """UVR5 process_check_wav_type: the UI labels map onto libsndfile subtypes."""
    if wav_type_set == "32-bit Float":
        return "FLOAT"
    if wav_type_set == "64-bit Float":
        return "DOUBLE" if save_format == c.WAV else "FLOAT"
    return wav_type_set


def convert_format(wav_path: str | os.PathLike, save_format: str, mp3_bit_set: str = "320k") -> str:
    """UVR5 separate.save_format: convert the written WAV to FLAC or MP3 and remove the WAV.
    Returns the final path."""
    wav_path = str(wav_path)
    if save_format == c.WAV or not wav_path.lower().endswith(".wav"):
        return wav_path
    with timing.stage(timing.ENCODE):
        return _convert_format(wav_path, save_format, mp3_bit_set)


def _convert_format(wav_path: str, save_format: str, mp3_bit_set: str) -> str:
    if save_format == c.FLAC:
        out_path = wav_path[:-4] + ".flac"
        data, sr = sf.read(wav_path, dtype="float32", always_2d=True)
        info = sf.info(wav_path)
        # FLAC holds integer PCM only. Float sources become 24 bit, integers keep their depth.
        subtype = "PCM_24" if info.subtype in ("FLOAT", "DOUBLE") or info.subtype not in ("PCM_16", "PCM_24") else info.subtype
        sf.write(out_path, data, sr, subtype=subtype, format="FLAC")
    elif save_format == c.MP3:
        out_path = wav_path[:-4] + ".mp3"
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            raise RuntimeError("FFmpeg is required for MP3 export and was not found. Output was saved as WAV.")
        cmd = [ffmpeg, "-v", "error", "-nostdin", "-y", "-i", wav_path, "-vn",
               "-codec:a", "libmp3lame", "-b:a", mp3_bit_set, out_path]
        try:
            subprocess.run(cmd, capture_output=True, check=True, creationflags=subprocess_no_window_flags())
        except subprocess.CalledProcessError as e:
            # Some FFmpeg builds lack libmp3lame, let FFmpeg pick an encoder (UVR5 did the same with pydub).
            cmd = [ffmpeg, "-v", "error", "-nostdin", "-y", "-i", wav_path, "-vn", "-b:a", mp3_bit_set, out_path]
            try:
                subprocess.run(cmd, capture_output=True, check=True, creationflags=subprocess_no_window_flags())
            except subprocess.CalledProcessError as e2:
                raise RuntimeError(f"MP3 export failed: {e2.stderr.decode(errors='ignore').strip() or e}") from e2
    else:
        return wav_path

    try:
        os.remove(wav_path)
    except OSError as e:
        log.warning("could not remove %s: %s", wav_path, e)
    return out_path


def clock_tag(seconds: float) -> str:
    """00m42.300s, 01m17.800s, 1h02m03.000s: a time that can live in a file name."""
    seconds = max(0.0, float(seconds))
    whole = int(seconds)
    ms = int(round((seconds - whole) * 1000))
    if ms == 1000:
        whole, ms = whole + 1, 0
    hours, rest = divmod(whole, 3600)
    minutes, secs = divmod(rest, 60)
    head = f"{hours}h" if hours else ""
    return f"{head}{minutes:02d}m{secs:02d}.{ms:03d}s"


def create_range_clip(audio_file: str | os.PathLike, out_dir: str | os.PathLike, start: float, end: float) -> str:
    """The part of a track between ``start`` and ``end`` seconds, as a WAV in ``out_dir``: the
    processing range the Input Manager set. The original file is only read. The clip is named
    after the track and the range (song_00m42.300s-01m17.800s.wav) so the outputs say where they
    came from, and a range that covers the whole track still comes out as a clip of the whole."""
    audio_file = str(audio_file)
    start = max(0.0, float(start))
    end = float(end)
    if end <= start:
        raise ValueError(f"a processing range must end after it starts ({clock_tag(start)} to {clock_tag(end)})")
    clip, _ = load_audio(audio_file, sr=DEFAULT_SR, mono=False, offset=start, duration=end - start)
    clip = clip.T
    end = min(end, start + clip.shape[0] / DEFAULT_SR)    # a range past the end of the track is what the track has
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = free_clip_path(out_dir, f"{Path(audio_file).stem}_{clock_tag(start)}-{clock_tag(end)}.wav")
    sf.write(str(out_path), clip, DEFAULT_SR)
    return str(out_path)


def free_clip_path(out_dir: str | os.PathLike, name: str) -> Path:
    """Where a clip named ``name`` goes in ``out_dir``: there, or in a numbered folder of its own
    (same_name_2, same_name_3 and so on) when a clip of that name is already there.

    A clip is named after its track, and the outputs are named after the clip. Two tracks with the
    same file name from two folders (album1/track01.wav and album2/track01.wav) give one clip name,
    and a run that prepares every file before it processes any (an ensemble over several files, the
    two files of a pair) must not write the second clip over the first. The file name itself is
    kept, so the outputs keep their names, and a clip that meets no other goes straight into
    ``out_dir``."""
    out_dir = Path(out_dir)
    candidate = out_dir / name
    number = 2
    while candidate.exists():
        candidate = out_dir / f"{SAME_NAME_FOLDER}{number}" / name
        number += 1
    candidate.parent.mkdir(parents=True, exist_ok=True)
    return candidate


SAME_NAME_FOLDER = "same_name_"      # the folder a clip gets to itself: same_name_2, same_name_3


def remove_clip(clip_path: str | os.PathLike) -> None:
    """Remove a clip ``free_clip_path`` placed, and the numbered folder it had to itself."""
    clip_path = Path(clip_path)
    os.remove(clip_path)
    if clip_path.parent.name.startswith(SAME_NAME_FOLDER):
        try:
            clip_path.parent.rmdir()     # only ever an empty folder: rmdir refuses anything else
        except OSError:
            pass


def sample_window(audio_file: str | os.PathLike, clip_duration: int) -> tuple[int, int]:
    """Where Sample Mode's clip starts in the track and how long it is, in seconds (create_sample's own
    numbers, which the results player uses to play the same part of the original)."""
    track_length = int(get_duration(str(audio_file)))
    if track_length >= clip_duration:
        offset_cut = track_length // 3
        if not offset_cut + track_length >= clip_duration:
            offset_cut = 0
        return offset_cut, int(clip_duration)
    return 0, track_length


def create_sample(audio_file: str | os.PathLike, out_dir: str | os.PathLike, clip_duration: int) -> str:
    """UVR5 create_sample: a clip from one third into the track, for Sample Mode."""
    audio_file = str(audio_file)
    whole = int(get_duration(audio_file)) < clip_duration
    offset_cut, clip_duration = sample_window(audio_file, clip_duration)
    name_apped = "" if whole else f"{clip_duration}_second_"
    sample, _ = load_audio(audio_file, sr=DEFAULT_SR, mono=False, offset=offset_cut, duration=clip_duration)
    sample = sample.T
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = free_clip_path(out_dir, f"{Path(audio_file).stem}_{name_apped}sample.wav")
    sf.write(str(out_path), sample, DEFAULT_SR)
    return str(out_path)
