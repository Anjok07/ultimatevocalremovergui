"""Shared DSP for every architecture (UVR5 lib_v5/spec_utils.py).

Band split spectrograms for VR, ensembling (Max Spec, Min Spec, Average),
alignment, phase tools, the De-mudder, compensation calculation, pitch
shifting. Ported with the numerics untouched: the only edits are keyword
arguments for librosa 0.10+, audio loading through uvr6.audio.io, and the
rubberband wrapper import.
"""
import numpy as np
import soundfile as sf
import math
import platform
import traceback
import io
import logging
import os
import threading

from uvr6.audio import pyrb
from uvr6.audio.io import get_duration as _get_duration
from uvr6.audio.io import load_audio as _load_audio
from uvr6.lazy import LazyModule
from uvr6.translate import tr

# librosa and scipy are imported on first use: the window imports this module (through the Audio
# Tools) for names, and must not pay for them before it shows
librosa = LazyModule("librosa")
sps = LazyModule("scipy.signal")

log = logging.getLogger(__name__)

OPERATING_SYSTEM = platform.system()
SYSTEM_ARCH = platform.platform()
SYSTEM_PROC = platform.processor()
ARM = 'arm'

AUTO_PHASE = "Automatic"
POSITIVE_PHASE = "Positive Phase"
NEGATIVE_PHASE = "Negative Phase"
NONE_P = "None",
LOW_P = "Shifts: Low",
MED_P = "Shifts: Medium",
HIGH_P = "Shifts: High",
VHIGH_P = "Shifts: Very High"
MAXIMUM_P = "Shifts: Maximum"

DEMUD_ADJUST_CLIP = 'Adjust Clips'
DEMUD_PHASE_ROTATE = 'Phase Rotate'
DEMUD_PHASE_INVERT = 'Phase Remix'
DEMUD_PHASE_SWAP = 'Swap Phase'

progress_value = 0
last_update_time = 0
is_macos = False

if OPERATING_SYSTEM == 'Darwin':
    wav_resolution = "polyphase" if SYSTEM_PROC == ARM or ARM in SYSTEM_ARCH else "sinc_fastest" 
    wav_resolution_float_resampling = "kaiser_best" if SYSTEM_PROC == ARM or ARM in SYSTEM_ARCH else wav_resolution 
    is_macos = True
else:
    wav_resolution = "sinc_fastest"
    wav_resolution_float_resampling = wav_resolution 

MAX_SPEC = 'Max Spec'
MIN_SPEC = 'Min Spec'
LIN_ENSE = 'Linear Ensemble'

MAX_WAV = MAX_SPEC
MIN_WAV = MIN_SPEC

AVERAGE = 'Average'

def crop_center(h1, h2):
    h1_shape = h1.size()
    h2_shape = h2.size()

    if h1_shape[3] == h2_shape[3]:
        return h1
    elif h1_shape[3] < h2_shape[3]:
        raise ValueError('h1_shape[3] must be greater than h2_shape[3]')

    s_time = (h1_shape[3] - h2_shape[3]) // 2
    e_time = s_time + h2_shape[3]
    h1 = h1[:, :, :, s_time:e_time]

    return h1

def preprocess(X_spec):
    X_mag = np.abs(X_spec)
    X_phase = np.angle(X_spec)

    return X_mag, X_phase

def make_padding(width, cropsize, offset):
    left = offset
    roi_size = cropsize - offset * 2
    if roi_size == 0:
        roi_size = cropsize
    right = roi_size - (width % roi_size) + left

    return left, right, roi_size

def normalize(wave, is_normalize=False):
    """Normalize audio"""

    maxv = np.abs(wave).max()
    if maxv > 1.0:
        if is_normalize:
            log.debug("Above clipping threshold.")
            wave /= maxv
    
    return wave
    
def auto_transpose(audio_array:np.ndarray):
    """
    Ensure that the audio array is in the (channels, samples) format.

    Parameters:
        audio_array (ndarray): Input audio array.

    Returns:
        ndarray: Transposed audio array if necessary.
    """
    
    # If the second dimension is 2 (indicating stereo channels), transpose the array
    if audio_array.shape[1] == 2:
        return audio_array.T
    return audio_array

def write_array_to_mem(audio_data, subtype):
    if isinstance(audio_data, np.ndarray):
        audio_buffer = io.BytesIO()
        sf.write(audio_buffer, audio_data, 44100, subtype=subtype, format='WAV')
        audio_buffer.seek(0)
        return audio_buffer
    else:
        return audio_data

def spectrogram_to_image(spec, mode='magnitude'):
    if mode == 'magnitude':
        if np.iscomplexobj(spec):
            y = np.abs(spec)
        else:
            y = spec
        y = np.log10(y ** 2 + 1e-8)
    elif mode == 'phase':
        if np.iscomplexobj(spec):
            y = np.angle(spec)
        else:
            y = spec

    y -= y.min()
    y *= 255 / y.max()
    img = np.uint8(y)

    if y.ndim == 3:
        img = img.transpose(1, 2, 0)
        img = np.concatenate([
            np.max(img, axis=2, keepdims=True), img
        ], axis=2)

    return img

def reduce_vocal_aggressively(X, y, softmask):
    v = X - y
    y_mag_tmp = np.abs(y)
    v_mag_tmp = np.abs(v)

    v_mask = v_mag_tmp > y_mag_tmp
    y_mag = np.clip(y_mag_tmp - v_mag_tmp * v_mask * softmask, 0, np.inf)

    return y_mag * np.exp(1.j * np.angle(y))

def merge_artifacts(y_mask, thres=0.01, min_range=64, fade_size=32):
    mask = y_mask
    
    try:
        if min_range < fade_size * 2:
            raise ValueError('min_range must be >= fade_size * 2')

        idx = np.where(y_mask.min(axis=(0, 1)) > thres)[0]
        start_idx = np.insert(idx[np.where(np.diff(idx) != 1)[0] + 1], 0, idx[0])
        end_idx = np.append(idx[np.where(np.diff(idx) != 1)[0]], idx[-1])
        artifact_idx = np.where(end_idx - start_idx > min_range)[0]
        weight = np.zeros_like(y_mask)
        if len(artifact_idx) > 0:
            start_idx = start_idx[artifact_idx]
            end_idx = end_idx[artifact_idx]
            old_e = None
            for s, e in zip(start_idx, end_idx):
                if old_e is not None and s - old_e < fade_size:
                    s = old_e - fade_size * 2

                if s != 0:
                    weight[:, :, s:s + fade_size] = np.linspace(0, 1, fade_size)
                else:
                    s -= fade_size

                if e != y_mask.shape[2]:
                    weight[:, :, e - fade_size:e] = np.linspace(1, 0, fade_size)
                else:
                    e += fade_size

                weight[:, :, s + fade_size:e - fade_size] = 1
                old_e = e

        v_mask = 1 - y_mask
        y_mask += weight * v_mask
        
        mask = y_mask
    except Exception as e:
        error_name = f'{type(e).__name__}'
        traceback_text = ''.join(traceback.format_tb(e.__traceback__))
        message = f'{error_name}: "{e}"\n{traceback_text}"'
        log.warning('Post Process Failed: %s', message)
        
    return mask

def align_wave_head_and_tail(a, b):
    l = min([a[0].size, b[0].size])  
    
    return a[:l,:l], b[:l,:l]
    
def convert_channels(spec, mp, band):
    cc = mp.param['band'][band].get('convert_channels')

    if 'mid_side_c' == cc:
        spec_left = np.add(spec[0], spec[1] * .25)
        spec_right = np.subtract(spec[1], spec[0] * .25)
    elif 'mid_side' == cc:
        spec_left = np.add(spec[0], spec[1]) / 2
        spec_right = np.subtract(spec[0], spec[1])
    elif 'stereo_n' == cc:
        spec_left = np.add(spec[0], spec[1] * .25) / 0.9375
        spec_right = np.add(spec[1], spec[0] * .25) / 0.9375
    else:
        return spec
        
    return np.asfortranarray([spec_left, spec_right])
    
def combine_spectrograms(specs, mp, is_v51_model=False):
    l = min([specs[i].shape[2] for i in specs])    
    spec_c = np.zeros(shape=(2, mp.param['bins'] + 1, l), dtype=np.complex64)
    offset = 0
    bands_n = len(mp.param['band'])
    
    for d in range(1, bands_n + 1):
        h = mp.param['band'][d]['crop_stop'] - mp.param['band'][d]['crop_start']
        spec_c[:, offset:offset+h, :l] = specs[d][:, mp.param['band'][d]['crop_start']:mp.param['band'][d]['crop_stop'], :l]
        offset += h
        
    if offset > mp.param['bins']:
        raise ValueError('Too much bins')
        
    # lowpass fiter

    if mp.param['pre_filter_start'] > 0:
        if is_v51_model:
            apply_lp_filter_mask(spec_c, mp.param['pre_filter_start'], mp.param['pre_filter_stop'])
        else:
            if bands_n == 1:
                spec_c = fft_lp_filter(spec_c, mp.param['pre_filter_start'], mp.param['pre_filter_stop'])
            else:
                gp = 1
                for b in range(mp.param['pre_filter_start'] + 1, mp.param['pre_filter_stop']):
                    g = math.pow(10, -(b - mp.param['pre_filter_start']) * (3.5 - gp) / 20.0)
                    gp = g
                    spec_c[:, b, :] *= g

    # Returned as built, without a Fortran ordered copy of the whole spectrogram: nothing
    # downstream depends on the layout (np.abs, np.angle, np.pad and the patch slicing read the
    # same values from either).
    return spec_c
    
def wave_to_spectrogram(wave, hop_length, n_fft, mp, band, is_v51_model=False):

    if wave.ndim == 1:
        wave = np.asfortranarray([wave,wave])

    if not is_v51_model:
        if mp.param['reverse']:
            wave_left = np.flip(np.asfortranarray(wave[0]))
            wave_right = np.flip(np.asfortranarray(wave[1]))
        elif mp.param['mid_side']:
            wave_left = np.asfortranarray(np.add(wave[0], wave[1]) / 2)
            wave_right = np.asfortranarray(np.subtract(wave[0], wave[1]))
        elif mp.param['mid_side_b2']:
            wave_left = np.asfortranarray(np.add(wave[1], wave[0] * .5))
            wave_right = np.asfortranarray(np.subtract(wave[0], wave[1] * .5))
        else:
            wave_left = np.asfortranarray(wave[0])
            wave_right = np.asfortranarray(wave[1])
    else:
        wave_left = np.asfortranarray(wave[0])
        wave_right = np.asfortranarray(wave[1])

    spec_left = librosa.stft(wave_left, n_fft=n_fft, hop_length=hop_length)
    spec_right = librosa.stft(wave_right, n_fft=n_fft, hop_length=hop_length)
    
    spec = np.asfortranarray([spec_left, spec_right])

    if is_v51_model:
        spec = convert_channels(spec, mp, band)

    return spec

def spectrogram_to_wave(spec, hop_length=1024, mp={}, band=0, is_v51_model=True):
    # librosa.istft runs the inverse FFT frame by frame and reads the same values from either
    # memory layout, so the channel views go in as they are, without a Fortran ordered copy.
    spec_left = spec[0]
    spec_right = spec[1]

    wave_left = librosa.istft(spec_left, hop_length=hop_length)
    wave_right = librosa.istft(spec_right, hop_length=hop_length)
    
    if is_v51_model:
        cc = mp.param['band'][band].get('convert_channels')
        if 'mid_side_c' == cc:
            return np.asfortranarray([np.subtract(wave_left / 1.0625, wave_right / 4.25), np.add(wave_right / 1.0625, wave_left / 4.25)])    
        elif 'mid_side' == cc:
            return np.asfortranarray([np.add(wave_left, wave_right / 2), np.subtract(wave_left, wave_right / 2)])
        elif 'stereo_n' == cc:
            return np.asfortranarray([np.subtract(wave_left, wave_right * .25), np.subtract(wave_right, wave_left * .25)])
    else:
        if mp.param['reverse']:
            return np.asfortranarray([np.flip(wave_left), np.flip(wave_right)])
        elif mp.param['mid_side']:
            return np.asfortranarray([np.add(wave_left, wave_right / 2), np.subtract(wave_left, wave_right / 2)])
        elif mp.param['mid_side_b2']:
            return np.asfortranarray([np.add(wave_right / 1.25, .4 * wave_left), np.subtract(wave_left / 1.25, .4 * wave_right)])
    
    return np.asfortranarray([wave_left, wave_right])
    
def cmb_spectrogram_to_wave(spec_m, mp, extra_bins_h=None, extra_bins=None, is_v51_model=False):
    bands_n = len(mp.param['band'])    
    offset = 0

    for d in range(1, bands_n + 1):
        bp = mp.param['band'][d]
        # Zeros, not an uninitialized np.ndarray: the bins outside the crop range must be
        # defined, or the output varies between runs and librosa stops with
        # "Audio buffer is not finite everywhere" when the garbage holds NaN.
        spec_s = np.zeros(shape=(2, bp['n_fft'] // 2 + 1, spec_m.shape[2]), dtype=complex)
        h = bp['crop_stop'] - bp['crop_start']
        spec_s[:, bp['crop_start']:bp['crop_stop'], :] = spec_m[:, offset:offset+h, :]
                
        offset += h
        if d == bands_n: # higher
            if extra_bins_h: # if --high_end_process bypass
                max_bin = bp['n_fft'] // 2
                spec_s[:, max_bin-extra_bins_h:max_bin, :] = extra_bins[:, :extra_bins_h, :]
            if bp['hpf_start'] > 0:
                if is_v51_model:
                    apply_hp_filter_mask(spec_s, bp['hpf_start'], bp['hpf_stop'] - 1)
                else:
                    spec_s = fft_hp_filter(spec_s, bp['hpf_start'], bp['hpf_stop'] - 1)
            if bands_n == 1:
                wave = spectrogram_to_wave(spec_s, bp['hl'], mp, d, is_v51_model)
            else:
                wave = np.add(wave, spectrogram_to_wave(spec_s, bp['hl'], mp, d, is_v51_model))
        else:
            sr = mp.param['band'][d+1]['sr']
            if d == 1: # lower
                if is_v51_model:
                    apply_lp_filter_mask(spec_s, bp['lpf_start'], bp['lpf_stop'])
                else:
                    spec_s = fft_lp_filter(spec_s, bp['lpf_start'], bp['lpf_stop'])
                wave = librosa.resample(spectrogram_to_wave(spec_s, bp['hl'], mp, d, is_v51_model), orig_sr=bp['sr'], target_sr=sr, res_type=wav_resolution)
            else: # mid
                if is_v51_model:
                    apply_hp_filter_mask(spec_s, bp['hpf_start'], bp['hpf_stop'] - 1)
                    apply_lp_filter_mask(spec_s, bp['lpf_start'], bp['lpf_stop'])
                else:
                    spec_s = fft_hp_filter(spec_s, bp['hpf_start'], bp['hpf_stop'] - 1)
                    spec_s = fft_lp_filter(spec_s, bp['lpf_start'], bp['lpf_stop'])
                    
                wave2 = np.add(wave, spectrogram_to_wave(spec_s, bp['hl'], mp, d, is_v51_model))
                wave = librosa.resample(wave2, orig_sr=bp['sr'], target_sr=sr, res_type=wav_resolution)
        
    return wave

def get_lp_filter_mask(n_bins, bin_start, bin_stop):
    mask = np.concatenate([
        np.ones((bin_start - 1, 1)),
        np.linspace(1, 0, bin_stop - bin_start + 1)[:, None],
        np.zeros((n_bins - bin_stop, 1))
    ], axis=0)

    return mask
    
def get_hp_filter_mask(n_bins, bin_start, bin_stop):
    mask = np.concatenate([
        np.zeros((bin_stop + 1, 1)),
        np.linspace(0, 1, 1 + bin_start - bin_stop)[:, None],
        np.ones((n_bins - bin_start - 2, 1))
    ], axis=0)

    return mask

def first_bin_not_one(mask):
    """The first bin of a (n_bins, 1) filter mask whose value is not exactly 1.0, or n_bins
    when the mask is all ones. The bins before it are untouched by a multiply: x * 1.0 == x."""
    not_one = np.nonzero(mask[:, 0] != 1.0)[0]
    return int(not_one[0]) if not_one.size else mask.shape[0]

def last_bin_not_one(mask):
    """One past the last bin of a (n_bins, 1) filter mask whose value is not exactly 1.0, or 0
    when the mask is all ones. The bins from it on are untouched by a multiply."""
    not_one = np.nonzero(mask[:, 0] != 1.0)[0]
    return int(not_one[-1]) + 1 if not_one.size else 0

def apply_lp_filter_mask(spec, bin_start, bin_stop):
    """spec *= get_lp_filter_mask(...) of the v5.1 models, multiplied into the bins the mask
    changes only. The mask is exact ones up to the ramp, then the ramp, then zeros: the bins
    before the ramp come out of the multiply as they went in (x * 1.0 == x), so the multiply
    starts at the ramp."""
    mask = get_lp_filter_mask(spec.shape[1], bin_start, bin_stop)
    first = first_bin_not_one(mask)
    spec[:, first:, :] *= mask[first:]

def apply_hp_filter_mask(spec, bin_start, bin_stop):
    """spec *= get_hp_filter_mask(...) of the v5.1 models, multiplied into the bins the mask
    changes only. The mask is zeros, then the ramp, then exact ones: the multiply stops after
    the ramp (see apply_lp_filter_mask)."""
    mask = get_hp_filter_mask(spec.shape[1], bin_start, bin_stop)
    last = last_bin_not_one(mask)
    spec[:, :last, :] *= mask[:last]

def fft_lp_filter(spec, bin_start, bin_stop):
    g = 1.0
    for b in range(bin_start, bin_stop):
        g -= 1 / (bin_stop - bin_start)
        spec[:, b, :] = g * spec[:, b, :]
        
    spec[:, bin_stop:, :] *= 0

    return spec

def fft_hp_filter(spec, bin_start, bin_stop):
    g = 1.0
    for b in range(bin_start, bin_stop, -1):
        g -= 1 / (bin_start - bin_stop)
        spec[:, b, :] = g * spec[:, b, :]
    
    spec[:, 0:bin_stop+1, :] *= 0

    return spec

def spectrogram_to_wave_old(spec, hop_length=1024):
    if spec.ndim == 2:
        wave = librosa.istft(spec, hop_length=hop_length)
    elif spec.ndim == 3:
        # the channel views go into the inverse as they are (see spectrogram_to_wave)
        spec_left = spec[0]
        spec_right = spec[1]

        wave_left = librosa.istft(spec_left, hop_length=hop_length)
        wave_right = librosa.istft(spec_right, hop_length=hop_length)
        wave = np.asfortranarray([wave_left, wave_right])

    return wave
    
def wave_to_spectrogram_old(wave, hop_length, n_fft):
    wave_left = np.asfortranarray(wave[0])
    wave_right = np.asfortranarray(wave[1])

    spec_left = librosa.stft(wave_left, n_fft=n_fft, hop_length=hop_length)
    spec_right = librosa.stft(wave_right, n_fft=n_fft, hop_length=hop_length)
    
    spec = np.asfortranarray([spec_left, spec_right])

    return spec

def mirroring(a, spec_m, input_high_end, mp):
    if 'mirroring' == a:
        mirror = np.flip(np.abs(spec_m[:, mp.param['pre_filter_start']-10-input_high_end.shape[1]:mp.param['pre_filter_start']-10, :]), 1)
        mirror = mirror * np.exp(1.j * np.angle(input_high_end))
        
        return np.where(np.abs(input_high_end) <= np.abs(mirror), input_high_end, mirror)
        
    if 'mirroring2' == a:
        mirror = np.flip(np.abs(spec_m[:, mp.param['pre_filter_start']-10-input_high_end.shape[1]:mp.param['pre_filter_start']-10, :]), 1)
        mi = np.multiply(mirror, input_high_end * 1.7)
        
        return np.where(np.abs(input_high_end) <= np.abs(mi), input_high_end, mi)

def adjust_aggr(mask, is_non_accom_stem, aggressiveness):
    aggr = aggressiveness['value'] * 2

    if aggr != 0:
        if is_non_accom_stem:
            aggr = 1 - aggr
    
        aggr = [aggr, aggr]
    
        if aggressiveness['aggr_correction'] is not None:
            aggr[0] += aggressiveness['aggr_correction']['left']
            aggr[1] += aggressiveness['aggr_correction']['right']

        for ch in range(2):
            mask[ch, :aggressiveness['split_bin']] = np.power(mask[ch, :aggressiveness['split_bin']], 1 + aggr[ch] / 3)
            mask[ch, aggressiveness['split_bin']:] = np.power(mask[ch, aggressiveness['split_bin']:], 1 + aggr[ch])

    return mask

def stft(wave, nfft, hl):
    wave_left = np.asfortranarray(wave[0])
    wave_right = np.asfortranarray(wave[1])
    spec_left = librosa.stft(wave_left, n_fft=nfft, hop_length=hl)
    spec_right = librosa.stft(wave_right, n_fft=nfft, hop_length=hl)
    spec = np.asfortranarray([spec_left, spec_right])

    return spec

def istft(spec, hl):
    # the channel views go into the inverse as they are (see spectrogram_to_wave)
    spec_left = spec[0]
    spec_right = spec[1]
    wave_left = librosa.istft(spec_left, hop_length=hl)
    wave_right = librosa.istft(spec_right, hop_length=hl)
    wave = np.asfortranarray([wave_left, wave_right])

    return wave

_dsp_warm = False
_dsp_warm_lock = threading.Lock()

def warm_dsp():
    """Pay the one time costs of the STFT path before the first file needs them.

    librosa loads its spectrum module on the first use of librosa.stft, and the overlap add of
    librosa.istft is a numba kernel whose first call initializes numba and loads the compiled
    code from its cache, once per dtype. Together that is about a second inside the "spectral"
    stage of the first VR file (or the first MDX denoise, Max/Min Spec ensemble or align) of a
    process. One tiny forward transform and one tiny inverse per dtype take that hit here
    instead: complex128 is what the VR band buffers are, complex64 what the denoise and the
    ensemble spectrograms are. Nothing computed is kept, so the audio of the files that follow
    is exactly what it would have been. Safe to call from a background thread, and a second
    call returns at once.
    """
    global _dsp_warm
    if _dsp_warm:
        return
    with _dsp_warm_lock:
        if _dsp_warm:
            return
        import librosa.core.spectrum  # noqa: F401  (the module librosa loads behind librosa.stft)

        spec = librosa.stft(np.zeros(4096, dtype=np.float32), n_fft=2048, hop_length=1024)
        librosa.istft(np.ascontiguousarray(spec.astype(np.complex128)), hop_length=1024)
        librosa.istft(np.ascontiguousarray(spec), hop_length=1024)
        _dsp_warm = True

def spec_effects(wave, algorithm='Default', value=None):
    spec = [stft(wave[0],2048,1024), stft(wave[1],2048,1024)]
    if algorithm == 'Min_Mag':
        v_spec_m = np.where(np.abs(spec[1]) <= np.abs(spec[0]), spec[1], spec[0])
        wave = istft(v_spec_m,1024)
    elif algorithm == 'Max_Mag':
        v_spec_m = np.where(np.abs(spec[1]) >= np.abs(spec[0]), spec[1], spec[0])
        wave = istft(v_spec_m,1024)
    elif algorithm == 'Default':
        wave = (wave[1] * value) + (wave[0] * (1-value))
    elif algorithm == 'Invert_p':
        X_mag = np.abs(spec[0])
        y_mag = np.abs(spec[1])            
        max_mag = np.where(X_mag >= y_mag, X_mag, y_mag)  
        v_spec = spec[1] - max_mag * np.exp(1.j * np.angle(spec[0]))
        wave = istft(v_spec,1024)
            
    return wave      

def spectrogram_to_wave_no_mp(spec, n_fft=2048, hop_length=1024):
    wave = librosa.istft(spec, n_fft=n_fft, hop_length=hop_length)
    
    if wave.ndim == 1:
        wave = np.asfortranarray([wave,wave])

    return wave

def wave_to_spectrogram_no_mp(wave):
    
    spec = librosa.stft(wave, n_fft=2048, hop_length=1024)
    
    if spec.ndim == 1:
        spec = np.asfortranarray([spec,spec])

    return spec

def invert_audio(specs, invert_p=True):
    
    ln = min([specs[0].shape[2], specs[1].shape[2]])
    specs[0] = specs[0][:,:,:ln]
    specs[1] = specs[1][:,:,:ln]
        
    if invert_p:
        X_mag = np.abs(specs[0])
        y_mag = np.abs(specs[1])            
        max_mag = np.where(X_mag >= y_mag, X_mag, y_mag)  
        v_spec = specs[1] - max_mag * np.exp(1.j * np.angle(specs[0]))
    else:
        specs[1] = reduce_vocal_aggressively(specs[0], specs[1], 0.2)
        v_spec = specs[0] - specs[1]

    return v_spec

def invert_stem(mixture, stem):
    mixture = wave_to_spectrogram_no_mp(mixture)
    stem = wave_to_spectrogram_no_mp(stem)
    output = spectrogram_to_wave_no_mp(invert_audio([mixture, stem]))

    return -output.T

def ensembling(a, inputs, is_wavs=False): 

    for i in range(1, len(inputs)):
        if i == 1:
            input = inputs[0]

        if is_wavs:
            ln = min([input.shape[1], inputs[i].shape[1]])
            input = input[:,:ln]
            inputs[i] = inputs[i][:,:ln]
        else:
            ln = min([input.shape[2], inputs[i].shape[2]])
            input = input[:,:,:ln]
            inputs[i] = inputs[i][:,:,:ln]
        
        if MIN_SPEC == a:
            input = np.where(np.abs(inputs[i]) <= np.abs(input), inputs[i], input)
        if MAX_SPEC == a:
            #input = np.array(np.where(np.greater_equal(np.abs(inputs[i]), np.abs(input)), inputs[i], input), dtype=object)
            input = np.where(np.abs(inputs[i]) >= np.abs(input), inputs[i], input)
            #max_spec = np.array([np.where(np.greater_equal(np.abs(inputs[i]), np.abs(input)), s, specs[0]) for s in specs[1:]], dtype=object)[-1]

    #linear_ensemble
    #input = ensemble_wav(inputs, split_size=1)

    return input

def ensemble_for_align(waves):
    
    specs = []
    
    for wav in waves:
        spec = wave_to_spectrogram_no_mp(wav.T)
        specs.append(spec)
        
    wav_aligned = spectrogram_to_wave_no_mp(ensembling(MIN_SPEC, specs)).T
    wav_aligned = match_array_shapes(wav_aligned, waves[1], is_swap=True)    
   
    return wav_aligned
    
def ensemble_merge(audio_input, algorithm, is_wave=False, fft_size=2048, hop_divisor=2, trim_shortest=False, weights=None):
    """Merge the files in ``audio_input`` with ``algorithm``: the (channels, frames) result and its rate,
    with nothing written and no level touched (the output levels are applied by the caller).

    UVR5's three algorithms at UVR5's spectrogram settings run through UVR5's own code below.
    Everything else (the newer algorithms, another FFT size or hop, Trim to Shortest Input)
    runs through uvr6.audio.ensemble_algorithms.

    Two things differ from UVR5, both at the end of the result only.
    UVR5 trims every input to the shortest before Max Spec and Min Spec and pads the result back
    with silence, so with inputs of different lengths the end of the longest input is lost. And its
    inverse transform is given no length, so up to 1023 samples at the end of every spectral result
    are silence. Here the inputs are padded to the longest first (what Pad to Longest says) and the
    inverse transform returns the full length. Everything before those ends is sample for sample
    what UVR5 writes.

    ``weights`` (Ensemble Mode: how many times each input counts, whole numbers) counts in the averages
    only. With none, or with every input counting the same, the result is the unweighted one."""
    from uvr6.audio import ensemble_algorithms as EA

    weights = EA.active_weights(weights, len(audio_input), algorithm)
    legacy = (algorithm in (MAX_SPEC, MIN_SPEC, AVERAGE) and int(fft_size) == EA.DEFAULT_FFT_SIZE
              and int(hop_divisor) == EA.DEFAULT_HOP_DIVISOR and not trim_shortest)
    if algorithm == AVERAGE and not trim_shortest:
        # Average is a waveform algorithm: the FFT Size and the Hop Size are not part of it, so they
        # must not move it off UVR5's own sum (the other route rounds once differently)
        legacy = True
    if not legacy:
        waves = [_load_audio(path, mono=False, sr=44100)[0] for path in audio_input]
        if any(w.ndim == 1 for w in waves) and any(w.ndim == 2 for w in waves):
            # mono beside stereo: the mono file is two identical channels (the separation pipeline's
            # rule). Only mono files together stay mono.
            waves = [np.asfortranarray([w, w]) if w.ndim == 1 else w for w in waves]
        output = EA.ensemble_arrays(waves, algorithm, is_wave=is_wave, fft_size=fft_size, hop_divisor=hop_divisor,
                                    trim_shortest=trim_shortest, weights=weights)
        return output, 44100

    if algorithm == AVERAGE:
        if weights is not None:
            # an input that counts n times is summed n times, by UVR5's own sum: sample for sample what
            # Manual Ensemble's Average gives for n copies of the file
            audio_input = [path for path, times in zip(audio_input, weights) for _ in range(times)]
        return average_audio(audio_input), 44100

    # Each input is folded into the running result as soon as its spectrogram exists, so only
    # one input is held at a time. The fold is UVR5's ``ensembling`` in the same order, with the
    # magnitude of the running result carried along: the magnitude of a picked element is the
    # magnitude that picked it, so nothing is recomputed and the samples are the same.
    running = None          # UVR5's ``input``: the fold so far
    running_mag = None      # np.abs(running), carried
    longest = None          # the shape of the first longest input (UVR5: wavs_[wave_shapes.index(max(...))])
    samplerate = 44100
    target = _longest_frames(audio_input)      # None when the headers cannot say (then two passes)
    loaded = None
    if target is None:
        loaded = [_load_audio(path, mono=False, sr=44100)[0] for path in audio_input]
        target = max(w.shape[-1] for w in loaded)
    for index, path in enumerate(audio_input):
        if loaded is not None:
            wave, loaded[index] = loaded[index], None
        else:
            wave, samplerate = _load_audio(path, mono=False, sr=44100)
        if wave.ndim == 1:
            # a mono file is two identical channels, as spec_utils.load_audio and the separation
            # pipeline make it
            wave = np.asfortranarray([wave, wave])
        if wave.shape[1] < target:
            # Pad to Longest: a shorter input is silence after its end, so the longer ones are kept
            wave = np.pad(wave, ((0, 0), (0, target - wave.shape[1])), mode="constant")
        if longest is None or wave.shape[1] > longest[1]:
            longest = wave.shape
        if not is_wave:
            # silence up to the next whole hop, so the last samples are rebuilt from two windows and
            # not from the vanishing edge of one (EA.tail_padding)
            extra = EA.tail_padding(wave.shape[1], 1024)
            if extra:
                wave = np.pad(wave, ((0, 0), (0, extra)), mode="constant")
        spec = wave if is_wave else wave_to_spectrogram_no_mp(wave)
        del wave
        if running is None:
            running = spec
            continue
        ln = min(running.shape[-1], spec.shape[-1])      # ensembling(): both trimmed to the shorter
        running = running[..., :ln]
        spec = spec[..., :ln]
        running_mag = np.abs(running) if running_mag is None else running_mag[..., :ln]
        mag = np.abs(spec)
        pick = (mag <= running_mag) if algorithm == MIN_SPEC else (mag >= running_mag)
        running = np.where(pick, spec, running)
        running_mag = np.where(pick, mag, running_mag)
        del spec, mag, pick
    if is_wave:
        output = running
    else:
        # the full length: without it the last part frame (up to 1023 samples) comes back as silence
        output = librosa.istft(running, n_fft=2048, hop_length=1024,
                               length=longest[1] + EA.tail_padding(longest[1], 1024))[..., :longest[1]]
        if output.ndim == 1:
            output = np.asfortranarray([output, output])
    output = to_shape(output, longest)
    return output, samplerate


def _longest_frames(paths):
    """The frame count of the longest input when every file is 44.1 kHz and its header can be read
    (then the loaded length is the frame count), else None."""
    lengths = []
    try:
        for path in paths:
            info = sf.info(path)
            if int(info.samplerate) != 44100:
                return None
            lengths.append(int(info.frames))
    except Exception:
        return None
    return max(lengths) if lengths else None


# UVR5's ensemble_inputs (merge and write) is not here: a UVR6 output is written by the finisher
# (uvr6.inference.finishing), which applies the output levels and the file policy. ensemble_merge
# above returns the merged audio for it.

def reshape_if_needed(array:np.ndarray):
    """
    Check the shape of the array and reshape it if necessary.
    
    Parameters:
    array (np.ndarray): The input array to check and reshape.
    
    Returns:
    np.ndarray: The reshaped array if needed, otherwise the original array.
    """
    
    array = array.T

    if array.ndim == 3 and array.shape[2] == 1:
        return np.squeeze(array, axis=2).T
    
    return array.T

def to_shape(x, target_shape):
    padding_list = []
    for x_dim, target_dim in zip(x.shape, target_shape):
        pad_value = (target_dim - x_dim)
        pad_tuple = ((0, pad_value))
        padding_list.append(pad_tuple)
    
    return np.pad(x, tuple(padding_list), mode='constant')

# def to_shape(x, target_shape):
#     padding_list = []
#     slices = []
#     for x_dim, target_dim in zip(x.shape, target_shape):
#         if target_dim > x_dim:
#             pad_value = (target_dim - x_dim)
#             pad_tuple = (0, pad_value)
#             padding_list.append(pad_tuple)
#             slices.append(slice(None))
#         else:
#             padding_list.append((0, 0))
#             slices.append(slice(0, target_dim))
    
#     x = np.pad(x, tuple(padding_list), mode='constant')
#     return x[tuple(slices)]

def to_shape_minimize(x: np.ndarray, target_shape):
    
    padding_list = []
    for x_dim, target_dim in zip(x.shape, target_shape):
        pad_value = (target_dim - x_dim)
        pad_tuple = ((0, pad_value))
        padding_list.append(pad_tuple)
    
    return np.pad(x, tuple(padding_list), mode='constant')

def detect_leading_silence(audio, sr, silence_threshold=0.007, frame_length=1024):
    """
    Detect silence at the beginning of an audio signal.

    :param audio: np.array, audio signal
    :param sr: int, sample rate
    :param silence_threshold: float, magnitude threshold below which is considered silence
    :param frame_length: int, the number of samples to consider for each check

    :return: float, duration of the leading silence in milliseconds
    """
    
    if len(audio.shape) == 2:
        # If stereo, pick the channel with more energy to determine the silence
        channel = np.argmax(np.sum(np.abs(audio), axis=1))
        audio = audio[channel]
    
    for i in range(0, len(audio), frame_length):
        if np.max(np.abs(audio[i:i+frame_length])) > silence_threshold:
            return (i / sr) * 1000

    return (len(audio) / sr) * 1000

def adjust_leading_silence(target_audio, reference_audio, silence_threshold=0.01, frame_length=1024):
    """
    Adjust the leading silence of the target_audio to match the leading silence of the reference_audio.

    :param target_audio: np.array, audio signal that will have its silence adjusted
    :param reference_audio: np.array, audio signal used as a reference
    :param sr: int, sample rate
    :param silence_threshold: float, magnitude threshold below which is considered silence
    :param frame_length: int, the number of samples to consider for each check

    :return: np.array, target_audio adjusted to have the same leading silence as reference_audio
    """
    
    def find_silence_end(audio):
        if len(audio.shape) == 2:
            # If stereo, pick the channel with more energy to determine the silence
            channel = np.argmax(np.sum(np.abs(audio), axis=1))
            audio_mono = audio[channel]
        else:
            audio_mono = audio

        for i in range(0, len(audio_mono), frame_length):
            if np.max(np.abs(audio_mono[i:i+frame_length])) > silence_threshold:
                return i
        return len(audio_mono)

    ref_silence_end = find_silence_end(reference_audio)
    target_silence_end = find_silence_end(target_audio)
    silence_difference = ref_silence_end - target_silence_end

    try:
        ref_silence_end_p = (ref_silence_end / 44100) * 1000
        target_silence_end_p = (target_silence_end / 44100) * 1000
        silence_difference_p = ref_silence_end_p - target_silence_end_p
        log.debug("silence_difference: %s", silence_difference_p)
    except Exception as e:
        pass

    if silence_difference > 0:  # Add silence to target_audio
        if len(target_audio.shape) == 2:  # stereo
            silence_to_add = np.zeros((target_audio.shape[0], silence_difference))
        else:  # mono
            silence_to_add = np.zeros(silence_difference)
        return np.hstack((silence_to_add, target_audio))
    elif silence_difference < 0:  # Remove silence from target_audio
        if len(target_audio.shape) == 2:  # stereo
            return target_audio[:, -silence_difference:]
        else:  # mono
            return target_audio[-silence_difference:]
    else:  # No adjustment needed
        return target_audio

def match_array_shapes(array_1:np.ndarray, array_2:np.ndarray, is_swap=False):
    
    if is_swap:
        array_1, array_2 = array_1.T, array_2.T
    
    #print("before", array_1.shape, array_2.shape)
    if array_1.shape[1] > array_2.shape[1]:
        array_1 = array_1[:,:array_2.shape[1]] 
    elif array_1.shape[1] < array_2.shape[1]:
        padding = array_2.shape[1] - array_1.shape[1]
        array_1 = np.pad(array_1, ((0,0), (0,padding)), 'constant', constant_values=0)
    
    #print("after", array_1.shape, array_2.shape)
    
    if is_swap:
        array_1, array_2 = array_1.T, array_2.T
        
    return array_1

def match_mono_array_shapes(array_1: np.ndarray, array_2: np.ndarray):
    
    if len(array_1) > len(array_2):
        array_1 = array_1[:len(array_2)]
    elif len(array_1) < len(array_2):
        padding = len(array_2) - len(array_1)
        array_1 = np.pad(array_1, (0, padding), 'constant', constant_values=0)
        
    return array_1

def change_pitch_semitones(y, sr, semitone_shift, cancel=None):
    factor = 2 ** (semitone_shift / 12)  # Convert semitone shift to factor for resampling
    y_pitch_tuned = []
    for y_channel in y:
        if cancel is not None:
            cancel()        # the run's Stop, between channels (the samples are the same)
        y_pitch_tuned.append(librosa.resample(y_channel, orig_sr=sr, target_sr=sr*factor, res_type=wav_resolution_float_resampling))
    y_pitch_tuned = np.array(y_pitch_tuned)
    new_sr = sr * factor
    return y_pitch_tuned, new_sr

def augment_array(audio_file, rate, is_pitch=False, is_time_correction=True, cancel=None, options=None):
    """UVR5 augment_audio without the write: the stretched or shifted (channels, frames) array and its rate.
    ``cancel``: the run's Stop, called between steps of the resample path. ``options``: the Rubber Band
    choices (pyrb.RubberBandOptions) for both channels, None for the defaults."""
    wav, sr = _load_audio(audio_file, sr=44100, mono=False)
    if cancel is not None:
        cancel()

    if wav.ndim == 1:
        wav = np.asfortranarray([wav,wav])

    if not is_time_correction:
        wav_mix = change_pitch_semitones(wav, 44100, semitone_shift=-rate, cancel=cancel)[0]
    else:
        # UVR5's two mono renders (a 16 bit temporary file per channel through the rubberband
        # command): the same files and command lines, run at the same time (two
        # independent processes, so a machine with a free core finishes in half the wall time. A
        # single stereo run does not give the same result: Rubber Band couples the channels)
        from concurrent.futures import ThreadPoolExecutor

        render = pyrb.pitch_shift if is_pitch else pyrb.time_stretch
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(render, wav[ch], sr, rate, None, options) for ch in range(2)]
            wav_1, wav_2 = [future.result() for future in futures]

        if wav_1.shape > wav_2.shape:
            wav_2 = to_shape(wav_2, wav_1.shape)
        if wav_1.shape < wav_2.shape:
            wav_1 = to_shape(wav_1, wav_2.shape)
            
        wav_mix = np.asfortranarray([wav_1, wav_2])
    
    return wav_mix, sr


# UVR5's augment_audio (stretch or shift and write) is not here either: augment_array returns the
# audio and the tool writes it through the finisher.

def average_audio(audio, is_demud=False):
    """UVR5's Average: the first longest input leads, the others are padded to it, the sum (the
    leader first, then the others in their order) is divided by the count. This accumulates
    the sum one input at a time (``acc = 0 + w0; acc += w1; ...`` is what ``sum`` computed, in
    float32, in the same order) instead of holding every input and every padded copy."""
    if is_demud:
        return sum(audio) / len(audio)
    # the loaded length of a 44.1 kHz file is its frame count (load_audio resamples nothing), so the
    # headers say which input leads. Any other rate, or a file soundfile cannot open, takes the
    # load everything path, which chooses the same leader.
    # Mono beside stereo: each mono file is two identical channels (the separation pipeline's
    # rule). Mono files alone stay mono.
    lengths = []
    channels = []
    try:
        for path in audio:
            info = sf.info(path)
            if int(info.samplerate) != 44100:
                raise ValueError("not 44100")
            lengths.append(int(info.frames))
            channels.append(int(info.channels))
    except Exception:
        waves = [_load_audio(path, sr=44100, mono=False)[0] for path in audio]
        if any(w.ndim == 1 for w in waves) and any(w.ndim == 2 for w in waves):
            waves = [np.asfortranarray([w, w]) if w.ndim == 1 else w for w in waves]
        lengths = [w.shape[-1] for w in waves]
        leader = lengths.index(max(lengths))
        target_shape = waves[leader].shape
        acc = np.zeros_like(waves[leader])
        for i in [leader] + [i for i in range(len(audio)) if i != leader]:
            acc += to_shape(waves[i], target_shape) if waves[i].shape != target_shape else waves[i]
        acc /= len(audio)
        return acc
    leader = lengths.index(max(lengths))
    mixed = 1 in channels and any(n > 1 for n in channels)
    acc = None
    target_shape = None
    for i in [leader] + [i for i in range(len(audio)) if i != leader]:
        wave = _load_audio(audio[i], sr=44100, mono=False)[0]
        if mixed and wave.ndim == 1:
            wave = np.asfortranarray([wave, wave])
        if acc is None:
            target_shape = wave.shape
            acc = np.zeros_like(wave)
            acc += wave                                       # (0 + w0): the same first addition
        else:
            acc += to_shape(wave, target_shape) if wave.shape != target_shape else wave
        del wave
    acc /= len(audio)
    return acc
    

def average_dual_sources(wav_1, wav_2, value):
    
    if wav_1.shape > wav_2.shape:
        wav_2 = to_shape(wav_2, wav_1.shape)
    if wav_1.shape < wav_2.shape:
        wav_1 = to_shape(wav_1, wav_2.shape)

    wave = (wav_1 * value) + (wav_2 * (1-value))

    return wave
       
def reshape_sources(wav_1: np.ndarray, wav_2: np.ndarray):
    
    if wav_1.shape > wav_2.shape:
        wav_2 = to_shape(wav_2, wav_1.shape)
    if wav_1.shape < wav_2.shape:
        ln = min([wav_1.shape[1], wav_2.shape[1]])
        wav_2 = wav_2[:,:ln]

    ln = min([wav_1.shape[1], wav_2.shape[1]])
    wav_1 = wav_1[:,:ln]
    wav_2 = wav_2[:,:ln]

    return wav_2
    
def reshape_sources_ref(wav_1_shape, wav_2: np.ndarray):
    
    if wav_1_shape > wav_2.shape:
        wav_2 = to_shape(wav_2, wav_1_shape)

    return wav_2
    
def combine_arrarys(audio_sources, is_swap=False):
    source = np.zeros_like(max(audio_sources, key=np.size))
    
    for v in audio_sources:
        v = match_array_shapes(v, source, is_swap=is_swap)
        source += v
        
    return source
    
# UVR5's combine_audio (sum and write) lives in uvr6.tools.manual_ensemble.combine_audio, through the finisher.

def reduce_mix_bv(inst_source, voc_source, reduction_rate=0.9):
    # Reduce the volume
    inst_source = inst_source * (1 - reduction_rate)

    mix_reduced = combine_arrarys([inst_source, voc_source], is_swap=True)

    return mix_reduced
    
def organize_inputs(inputs):
    input_list = {
        "target":None,
        "reference":None,
        "reverb":None,
        "inst":None
    }
    
    for i in inputs:
        if i.endswith("_(Vocals).wav"):
            input_list["reference"] = i
        elif "_RVC_" in i:
            input_list["target"] = i
        elif i.endswith("reverbed_stem.wav"):
            input_list["reverb"] = i
        elif i.endswith("_(Instrumental).wav"):
            input_list["inst"] = i
            
    return input_list
      
def check_if_phase_inverted(wav1, wav2, is_mono=False):
    # Load the audio files
    if not is_mono:
        wav1 = np.mean(wav1, axis=0)
        wav2 = np.mean(wav2, axis=0)
    
    # Compute the correlation
    correlation = np.corrcoef(wav1[:1000], wav2[:1000])
    
    return correlation[0,1] < 0
         
def align_audio(file1, 
                file2, 
                file2_aligned, 
                file_subtracted, 
                wav_type_set, 
                is_save_aligned, 
                command_Text, 
                save_format, 
                align_window:list, 
                align_intro_val:list,
                db_analysis:tuple,
                set_progress_bar,
                phase_option,
                phase_shifts,
                is_match_silence,
                is_spec_match):
    
    global progress_value
    progress_value = 0
    is_mono = False
    
    def get_diff(a, b):
        corr = np.correlate(a, b, "full")
        diff = corr.argmax() - (b.shape[0] - 1)

        return diff

    def progress_bar(length):
        global progress_value
        progress_value += 1

        if (0.90/length*progress_value) >= 0.9:
            length = progress_value + 1

        set_progress_bar(0.1, (0.9/length*progress_value))
    
    # read tracks
    
    if file1.endswith(".mp3") and is_macos:
        length1 = rerun_mp3(file1)
        wav1, sr1 = _load_audio(file1, duration=length1, sr=44100, mono=False)
    else:
        wav1, sr1 = _load_audio(file1, sr=44100, mono=False)

    if file2.endswith(".mp3") and is_macos:
        length2 = rerun_mp3(file2)
        wav2, sr2 = _load_audio(file2, duration=length2, sr=44100, mono=False)
    else:
        wav2, sr2 = _load_audio(file2, sr=44100, mono=False)

    if wav1.ndim == 1 and wav2.ndim == 1:
         is_mono = True
    elif wav1.ndim == 1:
        wav1 = np.asfortranarray([wav1,wav1])
    elif wav2.ndim == 1:
        wav2 = np.asfortranarray([wav2,wav2])
    
    # Check if phase is inverted
    if phase_option == AUTO_PHASE:
        if check_if_phase_inverted(wav1, wav2, is_mono=is_mono):
            wav2 = -wav2
    elif phase_option == POSITIVE_PHASE:
        wav2 = +wav2
    elif phase_option == NEGATIVE_PHASE:
        wav2 = -wav2
    
    if is_match_silence:
        wav2 = adjust_leading_silence(wav2, wav1)
    
    wav1_length = int(librosa.get_duration(y=wav1, sr=44100))
    wav2_length = int(librosa.get_duration(y=wav2, sr=44100))
    
    if not is_mono:
        wav1 = wav1.transpose()
        wav2 = wav2.transpose()

    wav2_org = wav2.copy()
    
    command_Text(tr("Processing files... \n"))
    seconds_length = min(wav1_length, wav2_length)
    
    wav2_aligned_sources = []
    
    for sec_len in align_intro_val:
        # pick a position at 1 second in and get diff
        sec_seg = 1 if sec_len == 1 else int(seconds_length // sec_len)
        index = sr1*sec_seg  # 1 second in, assuming sr1 = sr2 = 44100

        if is_mono:
            samp1, samp2 = wav1[index : index + sr1], wav2[index : index + sr1]
            diff = get_diff(samp1, samp2)
            #print(f"Estimated difference: {diff}\n")
        else:
            index = sr1*sec_seg  # 1 second in, assuming sr1 = sr2 = 44100
            samp1, samp2 = wav1[index : index + sr1, 0], wav2[index : index + sr1, 0]
            samp1_r, samp2_r = wav1[index : index + sr1, 1], wav2[index : index + sr1, 1]
            diff, diff_r = get_diff(samp1, samp2), get_diff(samp1_r, samp2_r)
            #print(f"Estimated difference Left Channel: {diff}\nEstimated difference Right Channel: {diff_r}\n")
        
        # make aligned track 2
        if diff > 0:
            zeros_to_append = np.zeros(diff) if is_mono else np.zeros((diff, 2))
            wav2_aligned = np.append(zeros_to_append, wav2_org, axis=0)
        elif diff < 0:
            wav2_aligned = wav2_org[-diff:]
        else:
            wav2_aligned = wav2_org
            #command_Text(f"Audio files already aligned.\n")
            
        if not any(np.array_equal(wav2_aligned, source) for source in wav2_aligned_sources):
            wav2_aligned_sources.append(wav2_aligned)

    #print("Unique Sources: ", len(wav2_aligned_sources))
    
    unique_sources = len(wav2_aligned_sources)
    
    sub_mapper_big_mapper = {}

    for s in wav2_aligned_sources:
        wav2_aligned = match_mono_array_shapes(s, wav1) if is_mono else match_array_shapes(s, wav1, is_swap=True)
        
        if align_window:
            wav_sub = time_correction(wav1, wav2_aligned, seconds_length, align_window=align_window, db_analysis=db_analysis, progress_bar=progress_bar, unique_sources=unique_sources, phase_shifts=phase_shifts)
            wav_sub_size = np.abs(wav_sub).mean()  
            sub_mapper_big_mapper = {**sub_mapper_big_mapper, **{wav_sub_size:wav_sub}}
        else:
            wav2_aligned = wav2_aligned * np.power(10, db_analysis[0] / 20)
            db_range = db_analysis[1]
            
            for db_adjustment in db_range:
                # Adjust the dB of track2
                s_adjusted = wav2_aligned * (10 ** (db_adjustment / 20))
                wav_sub = wav1 - s_adjusted
                wav_sub_size = np.abs(wav_sub).mean() 
                sub_mapper_big_mapper = {**sub_mapper_big_mapper, **{wav_sub_size:wav_sub}}
            
        #print(sub_mapper_big_mapper.keys(), min(sub_mapper_big_mapper.keys()))
    
    sub_mapper_value_list = list(sub_mapper_big_mapper.values())
    
    if is_spec_match and len(sub_mapper_value_list) >= 2:
        #print("using spec ensemble with align")
        wav_sub = ensemble_for_align(list(sub_mapper_big_mapper.values()))
    else:
        #print("using linear ensemble with align")
        wav_sub = ensemble_wav(list(sub_mapper_big_mapper.values()))
         
    #print(f"Mix Mean: {np.abs(wav1).mean()}\nInst Mean: {np.abs(wav2).mean()}")
    #print('Final: ', np.abs(wav_sub).mean())
    wav_sub = np.clip(wav_sub, -1, +1)
    
    command_Text(tr("Saving inverted track... "))

    if is_save_aligned or is_spec_match:
        wav1 = match_mono_array_shapes(wav1, wav_sub) if is_mono else match_array_shapes(wav1, wav_sub, is_swap=True)
        wav2_aligned = wav1 - wav_sub

        if is_spec_match:
            if wav1.ndim == 1 and wav2.ndim == 1:
                wav2_aligned = np.asfortranarray([wav2_aligned, wav2_aligned]).T
                wav1 = np.asfortranarray([wav1, wav1]).T
            
            wav2_aligned = ensemble_for_align([wav2_aligned, wav1])
            wav_sub = wav1 - wav2_aligned
        
        if is_save_aligned:
            sf.write(file2_aligned, wav2_aligned, sr1, subtype=wav_type_set)
            save_format(file2_aligned)

    sf.write(file_subtracted, wav_sub, sr1, subtype=wav_type_set)
    save_format(file_subtracted)

def phase_shift_hilbert(signal, degree):
    analytic_signal = sps.hilbert(signal)
    return np.cos(np.radians(degree)) * analytic_signal.real - np.sin(np.radians(degree)) * analytic_signal.imag

def get_phase_shifted_tracks(track, phase_shift):
    if phase_shift == 180:
        return [track, -track]

    step = phase_shift
    end = 180 - (180 % step) if 180 % step == 0 else 181
    phase_range = range(step, end, step)
    
    flipped_list = [track, -track]
    for i in phase_range:
        flipped_list.extend([phase_shift_hilbert(track, i), phase_shift_hilbert(track, -i)])

    return flipped_list

def time_correction(mix:np.ndarray, instrumental:np.ndarray, seconds_length, align_window, db_analysis, sr=44100, progress_bar=None, unique_sources=None, phase_shifts=NONE_P):
    # Function to align two tracks using cross-correlation

    def align_tracks(track1, track2):
        # A dictionary to store each version of track2_shifted and its mean absolute value
        shifted_tracks = {}

        # Loop to adjust dB of track2
        track2 = track2 * np.power(10, db_analysis[0] / 20)
        db_range = db_analysis[1]
        
        if phase_shifts == 190:
            track2_flipped = [track2]
        else:
            track2_flipped = get_phase_shifted_tracks(track2, phase_shifts)
            
        for db_adjustment in db_range:
            for t in track2_flipped:
                # Adjust the dB of track2
                track2_adjusted = t * (10 ** (db_adjustment / 20))
                corr = sps.correlate(track1, track2_adjusted)
                delay = np.argmax(np.abs(corr)) - (len(track1) - 1)
                track2_shifted = np.roll(track2_adjusted, shift=delay)

                # Compute the mean absolute value of track2_shifted
                track2_shifted_sub = track1 - track2_shifted
                mean_abs_value = np.abs(track2_shifted_sub).mean()

                # Store track2_shifted and its mean absolute value in the dictionary
                shifted_tracks[mean_abs_value] = track2_shifted

        # Return the version of track2_shifted with the smallest mean absolute value
                
        return shifted_tracks[min(shifted_tracks.keys())]

    # Make sure the audio files have the same shape
    
    assert mix.shape == instrumental.shape, f"Audio files must have the same shape - Mix: {mix.shape}, Inst: {instrumental.shape}"
    
    seconds_length = seconds_length // 2

    sub_mapper = {}
    
    progress_update_interval = 120
    total_iterations = 0
    
    if len(align_window) > 2:
        progress_update_interval = 320
    
    for secs in align_window:
        step = secs / 2
        window_size = int(sr * secs)
        step_size = int(sr * step)
        
        if len(mix.shape) == 1:
            total_mono = (len(range(0, len(mix) - window_size, step_size))//progress_update_interval)*unique_sources
            total_iterations += total_mono
        else:
            total_stereo_ = len(range(0, len(mix[:, 0]) - window_size, step_size))*2
            total_stereo = (total_stereo_//progress_update_interval) * unique_sources
            total_iterations += total_stereo
    
    #print(total_iterations)
    
    for secs in align_window:
        sub = np.zeros_like(mix)
        divider = np.zeros_like(mix)
        step = secs / 2
        window_size = int(sr * secs)
        step_size = int(sr * step)
        window = np.hanning(window_size)

        # For the mono case:
        if len(mix.shape) == 1:
            # The files are mono
            counter = 0
            for i in range(0, len(mix) - window_size, step_size):
                counter += 1
                if counter % progress_update_interval == 0:
                    progress_bar(total_iterations)
                window_mix = mix[i:i+window_size] * window
                window_instrumental = instrumental[i:i+window_size] * window
                window_instrumental_aligned = align_tracks(window_mix, window_instrumental)
                sub[i:i+window_size] += window_mix - window_instrumental_aligned
                divider[i:i+window_size] += window
        else:
            # The files are stereo
            counter = 0
            for ch in range(mix.shape[1]):
                for i in range(0, len(mix[:, ch]) - window_size, step_size):
                    counter += 1
                    if counter % progress_update_interval == 0:
                        progress_bar(total_iterations)
                    window_mix = mix[i:i+window_size, ch] * window
                    window_instrumental = instrumental[i:i+window_size, ch] * window
                    window_instrumental_aligned = align_tracks(window_mix, window_instrumental)
                    sub[i:i+window_size, ch] += window_mix - window_instrumental_aligned
                    divider[i:i+window_size, ch] += window

        # Normalize the result by the overlap count
        sub = np.where(divider > 1e-6, sub / divider, sub)
        sub_size = np.abs(sub).mean()
        sub_mapper = {**sub_mapper, **{sub_size: sub}}

    #print("SUB_LEN", len(list(sub_mapper.values())))

    sub = ensemble_wav(list(sub_mapper.values()), split_size=12)
          
    return sub

def ensemble_wav(waveforms, split_size=240):
    # Create a dictionary to hold the thirds of each waveform and their mean absolute values
    waveform_thirds = {i: np.array_split(waveform, split_size) for i, waveform in enumerate(waveforms)}

    # Initialize the final waveform
    final_waveform = []

    # For chunk
    for third_idx in range(split_size):
        # Compute the mean absolute value of each third from each waveform
        means = [np.abs(waveform_thirds[i][third_idx]).mean() for i in range(len(waveforms))]

        # Find the index of the waveform with the lowest mean absolute value for this third
        min_index = np.argmin(means)

        # Add the least noisy third to the final waveform
        final_waveform.append(waveform_thirds[min_index][third_idx])

    # Concatenate all the thirds to create the final waveform
    final_waveform = np.concatenate(final_waveform)

    return final_waveform

def ensemble_wav_min(waveforms):
    for i in range(1, len(waveforms)):
        if i == 1:
            wave = waveforms[0]

        ln = min(len(wave), len(waveforms[i]))
        wave = wave[:ln]
        waveforms[i] = waveforms[i][:ln]

        wave = np.where(np.abs(waveforms[i]) <= np.abs(wave), waveforms[i], wave)
        
    return wave

def align_audio_test(wav1, wav2, sr1=44100):
    def get_diff(a, b):
        corr = np.correlate(a, b, "full")
        diff = corr.argmax() - (b.shape[0] - 1)
        return diff
  
    # read tracks
    wav1 = wav1.transpose()
    wav2 = wav2.transpose()

    #print(f"Audio file shapes: {wav1.shape} / {wav2.shape}\n")
    
    wav2_org = wav2.copy()
    
    # pick a position at 1 second in and get diff
    index = sr1#*seconds_length  # 1 second in, assuming sr1 = sr2 = 44100
    samp1 = wav1[index : index + sr1, 0] # currently use left channel
    samp2 = wav2[index : index + sr1, 0]
    diff = get_diff(samp1, samp2)
    
  # make aligned track 2
    if diff > 0:
        wav2_aligned = np.append(np.zeros((diff, 1)), wav2_org, axis=0)
    elif diff < 0:
        wav2_aligned = wav2_org[-diff:]
    else:
        wav2_aligned = wav2_org
        
    return wav2_aligned

def load_audio(audio_file):
    wav, sr = _load_audio(audio_file, sr=44100, mono=False)

    if wav.ndim == 1:
        wav = np.asfortranarray([wav,wav])
        
    return wav

def rerun_mp3(audio_file):
    return int(_get_duration(audio_file))

def frequency_blend_phases(phase1, phase2, freq_bins, low_cutoff=500, high_cutoff=5000):
    """Blend two phase arrays with different weights depending on frequency."""
    blended_phase = np.zeros_like(phase1)
    for i, freq in enumerate(freq_bins):
        if freq < low_cutoff:
            blend_factor = 0.1  # Mostly keep original phase for low frequencies
        elif freq > high_cutoff:
            blend_factor = 0.9  # Strongly blend with new phase for high frequencies
        else:
            blend_factor = 0.1 + 0.8 * ((freq - low_cutoff) / (high_cutoff - low_cutoff))
        blended_phase[i, :] = (1 - blend_factor) * phase1[i, :] + blend_factor * phase2[i, :]
    return blended_phase

def transfer_magnitude_phase(source_file, target_file, transfer_magnitude=False, transfer_phase=True, low_cutoff=500, high_cutoff=5000,
                             cancel=None):
    """UVR5's Phase Swapper: the target's magnitudes with the source's phase blended in (or the
    source's magnitudes with the target's phase). One channel at a time, with nothing
    built that the chosen transfer never reads, to bound the memory. The operations
    on each channel are UVR5's own, in UVR5's order, so the samples are the same.

    The source is loaded at the target's rate (UVR's resampler,
    as Align Inputs and Matchering do), a mono file is
    two identical channels (the separation pipeline's rule, so a mono target gives a stereo result),
    and the inverse transform returns the target's full length (UVR5's is up to a frame short).
    A stereo pair at one rate gives UVR5's samples, followed by the target's last few.

    ``cancel`` (the run's Stop) is called between the steps, never inside one: the samples are the
    same, and Stop does not wait for both channels."""
    check = cancel or (lambda: None)
    # Load source and target audio in stereo
    target_audio, target_sr = _load_audio(target_file, sr=None, mono=False)
    check()
    # at the target's own rate nothing is resampled, so a pair at one rate loads unchanged
    source_audio, source_sr = _load_audio(source_file, sr=target_sr, mono=False)
    check()
    if target_audio.shape[-1] == 0 or source_audio.shape[-1] == 0:
        # an empty file would give an empty result, or a full one with no phase at all
        from uvr6.inference.recovery import plain_error
        from uvr6.translate import tr_noop

        raise plain_error(ValueError, tr_noop("Phase Swapper needs two files with audio in them. One of the two files is empty."))
    if target_audio.ndim == 1:
        target_audio = np.asfortranarray([target_audio, target_audio])
    if source_audio.ndim == 1:
        source_audio = np.asfortranarray([source_audio, source_audio])

    source_audio = match_array_shapes(source_audio, target_audio, is_swap=False)

    # Ensure sample rates match
    if source_sr != target_sr:
        raise ValueError("Sample rates of source and target audio files must match.")

    channels = []
    freqs = None
    for ch in range(2):
        check()
        source_stft = librosa.stft(source_audio[ch, :])
        check()
        target_stft = librosa.stft(target_audio[ch, :])
        check()
        if freqs is None:
            freqs = librosa.fft_frequencies(sr=source_sr, n_fft=source_stft.shape[0] * 2 - 1)   # UVR5's n_fft, kept
        modified = target_stft
        if transfer_magnitude:
            modified = np.abs(source_stft) * np.exp(1j * np.angle(modified))
        if transfer_phase:
            # the per bin blend of UVR5 (its mixed precision is part of the result: see frequency_blend_phases)
            blended = frequency_blend_phases(np.angle(target_stft), np.angle(source_stft), freqs, low_cutoff, high_cutoff)
            del source_stft
            modified = np.abs(modified) * np.exp(1j * blended)
            del blended
        del target_stft
        check()
        channels.append(librosa.istft(modified, length=target_audio.shape[1]))
        del modified

    # Combine left and right channels
    modified_audio = np.vstack(channels)
    return modified_audio, target_sr

## Demud Processor ##
    
def rotate_phase(signal, degree):
    analytic_signal = sps.hilbert(signal)
    radians = np.deg2rad(degree)
    
    rotated_signal = np.abs(analytic_signal) * np.exp(1j * (np.angle(analytic_signal) + radians))
    
    return rotated_signal
    
def apply_phase_change(mix: np.ndarray, inst: np.ndarray, left_degree, right_degree, is_swap=False):
    
    if is_swap:
        mix, inst = mix.T, inst.T
    
    left_channel, right_channel = inst[0], inst[1]
    left_rotated = rotate_phase(left_channel, left_degree)
    right_rotated = rotate_phase(right_channel, right_degree)
    rotated_stereo = np.array([right_rotated, left_rotated])

    phased_mix = mix + rotated_stereo
    
    if is_swap:
        phased_mix = phased_mix.T
    
    #sf.write('test.wav', phased_mix.real.T, 44100)
    
    return phased_mix.real
    
def stems_invert(mix: np.ndarray, inst: np.ndarray, is_swap):
    if is_swap:
        mix, inst = mix.T, inst.T
    
    voc_stem = mix - inst
    phased_mix = inst - voc_stem
    phased_mix = -phased_mix
    
    if is_swap:
        phased_mix = phased_mix.T
    
    return phased_mix
    
def demud_processor(mix: np.ndarray, 
                    inst: np.ndarray, 
                    demudder_method=DEMUD_PHASE_ROTATE, 
                    left_degree=-120, 
                    right_degree=120, 
                    is_swap=True):

    if is_swap:
        mix, inst = mix.T, inst.T
    
    if demudder_method == DEMUD_PHASE_ROTATE:
        log.debug("applying phase change")
        phased_result = apply_phase_change(mix, inst, left_degree, right_degree, is_swap)
    if demudder_method == DEMUD_PHASE_INVERT:
        log.debug("applying vocal invert")
        phased_result = stems_invert(mix, inst, is_swap)
        
    return phased_result.T if is_swap else phased_result


def swap_phase_stereo(org_voc: np.ndarray, demud_voc: np.ndarray, n_fft=2048, hop_length=512, win_length=None):
    def get_mag_and_phase(channel_data):
        # Using center=True can help with alignment
        stft = librosa.stft(channel_data, n_fft=n_fft, hop_length=hop_length, win_length=win_length, center=True)
        magnitude = np.abs(stft)
        phase = np.angle(stft)
        return magnitude, phase


    # Extract magnitude and phase for each channel
    mag_org_voc_l, phase_org_voc_l = get_mag_and_phase(org_voc[:, 0])
    mag_org_voc_r, phase_org_voc_r = get_mag_and_phase(org_voc[:, 1])
    mag_demud_voc_l, phase_demud_voc_l = get_mag_and_phase(demud_voc[:, 0])
    mag_demud_voc_r, phase_demud_voc_r = get_mag_and_phase(demud_voc[:, 1])

    # Swap phase and recombine
    swapped_phase_l = mag_org_voc_l * np.exp(1j * phase_demud_voc_l)
    swapped_phase_r = mag_org_voc_r * np.exp(1j * phase_demud_voc_r)

    # Inverse STFT with centering
    org_voc_swapped_phase_l = librosa.istft(swapped_phase_l, n_fft=n_fft, hop_length=hop_length, win_length=win_length, center=True)
    org_voc_swapped_phase_r = librosa.istft(swapped_phase_r, n_fft=n_fft, hop_length=hop_length, win_length=win_length, center=True)

    # Fix the length to match the original
    org_voc_swapped_phase_l = librosa.util.fix_length(org_voc_swapped_phase_l, len(org_voc[:, 0]))
    org_voc_swapped_phase_r = librosa.util.fix_length(org_voc_swapped_phase_r, len(org_voc[:, 1]))

    # Combine the channels
    swapped_stereo = np.stack([org_voc_swapped_phase_l, org_voc_swapped_phase_r], axis=1)

    return swapped_stereo


def transfer_phase_only(source_audio, target_audio):
    """
    Transfer the phase of target_audio to source_audio while preserving source_audio's magnitude.

    Parameters:
        source_audio (ndarray): Stereo source audio signal (shape: 2 x samples).
        target_audio (ndarray): Stereo target audio signal (shape: 2 x samples).
    
    Returns:
        modified_audio (ndarray): Stereo audio signal with source magnitude and target phase.
    """
    # Ensure both signals are stereo and have the same shape
    if source_audio.shape != target_audio.shape or source_audio.shape[0] != 2:
        raise ValueError("Source and target audio must be stereo with the same shape.")

    # Process each channel separately
    modified_audio = []
    for channel in range(2):  # 0 for left, 1 for right
        # Compute STFT for both source and target
        source_stft = librosa.stft(source_audio[channel, :])
        target_stft = librosa.stft(target_audio[channel, :])

        # Extract magnitude and phase
        source_magnitude = np.abs(source_stft)
        target_phase = np.angle(target_stft)

        # Combine source magnitude with target phase
        modified_stft = source_magnitude * np.exp(1j * target_phase)

        # Convert back to time domain
        modified_audio_channel = librosa.istft(modified_stft)
        modified_audio.append(modified_audio_channel)

    # Combine channels back into stereo format
    modified_audio = np.vstack(modified_audio)
    return modified_audio


def apply_phase_from_audio(audio1, audio2):
    """
    Apply the phase of one stereo audio signal to another.
    
    Parameters:
        audio1 (ndarray): Stereo audio signal 1 (shape: 2 x samples).
        audio2 (ndarray): Stereo audio signal 2 (shape: 2 x samples).
    
    Returns:
        result_audio (ndarray): Stereo audio signal with audio1's magnitude and audio2's phase (shape: 2 x samples).
    """
    
    #print(audio1.shape, audio2.shape)
    
    if audio1.shape[0] != 2 or audio2.shape[0] != 2:
        raise ValueError("Both audio signals must be stereo (2 channels).")
    
    if audio1.shape[1] != audio2.shape[1]:
        raise ValueError("Both audio signals must have the same number of samples.")
    
    # Convert both audio signals to the frequency domain
    audio1_fft = np.fft.fft(audio1, axis=1)
    audio2_fft = np.fft.fft(audio2, axis=1)
    
    # Extract magnitude and phase
    magnitude1 = np.abs(audio1_fft)
    phase2 = np.angle(audio2_fft)
    
    # Combine magnitude of audio1 with phase of audio2
    combined_fft = magnitude1 * np.exp(1j * phase2)
    
    # Convert back to the time domain
    result_audio = np.fft.ifft(combined_fft, axis=1).real
    
    return result_audio

## Calculate Comp Level ##

COMP = [round(1.004 + 0.001 * i, 3) for i in range(37)]

def lowpass_filter(data, highcut, fs, order=4):
    nyquist = 0.5 * fs
    high = highcut / nyquist
    b, a = sps.butter(order, high, btype='low')
    y = sps.lfilter(b, a, data, axis=0)
    return y

def clip_audio_middle(audio, fs, duration=30):
    """
    Clip a segment of the specified duration (in seconds) from the middle of the audio.
    """
    
    audio = audio.T
    total_samples = audio.shape[0]
    max_samples = int(fs * duration)

    if total_samples <= max_samples:
        return audio.T  # Return the whole audio if shorter than the desired duration
    
    # Calculate the start and end indices for the middle clip
    middle_index = total_samples // 2
    start_index = max(0, middle_index - (max_samples // 2))
    end_index = start_index + max_samples
    audio = audio[start_index:end_index]
    
    return audio.T

def calculate_comp_level(source, raw_mix, set_comp, fs=44100):
    # Clip both source and raw_mix to 30 seconds
    try:
        source = clip_audio_middle(source, fs, duration=30)
        raw_mix = clip_audio_middle(raw_mix, fs, duration=30)

        comp_val_list = []
        comp_dict = {}
        highcut = 150  # 150 Hz

        for c in COMP:
            source_test = source * c
            sec_source = (-source_test.T + raw_mix.T)
            
            # Apply low-pass filter to sec_source
            sec_source_filtered = lowpass_filter(sec_source, highcut, fs)
            sec_source_size = np.abs(sec_source_filtered).mean()

            comp_val_list.append(sec_source_size)
            comp_dict = {**comp_dict, **{sec_source_size: c}}
            #print(f"Comp {c}: {sec_source_size}")

        minimum_val = min(comp_val_list)
        #max_val = max(comp_val_list)

        # print(f"Minimum {comp_dict[minimum_val]}: {minimum_val}")
        # print(f"Maximum {comp_dict[max_val]}: {max_val}")

        return comp_dict[minimum_val]
    except Exception as e:
        log.warning("compensation calculation failed: %s", e)
        return set_comp