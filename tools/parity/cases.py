"""The parity cases: every model verified against its reference implementation, pinned to its file.

A case is declarative. ``model`` and ``config`` are paths relative to the parity cache, each with
the SHA-256 of the file the record is about (a different file fails before anything runs).
``reference`` says which original implementation produces the reference stems and how it is run.
``uvr6`` carries the model's registration parameters and the settings that make UVR6's run
equivalent to the reference's (overlap, batch, no normalization, float output). ``outputs``
pairs every reference stem with the UVR6 stem it must match, with an optional channel of the
UVR6 stem when the reference writes a mono file per channel (an upmixer).

New model support plugs in by adding a case here: nothing in the harness is per model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

MSST_REPO = "https://github.com/ZFTurbo/Music-Source-Separation-Training"
MSST_REVISION = "9cc76c03ccd4da5ddf3477e93d386a1648a77732"      # main on 30 October 2026
MSST_DIR = "refs/msst_9cc76c03/Music-Source-Separation-Training-9cc76c03ccd4da5ddf3477e93d386a1648a77732"
# MSST before 24 September 2025 (commit 24e7dd51 gave the Roformers zero_dc, on by default): the code
# the models published before then were trained and run with
MSST_OLD_REVISION = "31b87695b4ce40c4e1d18c0069ea81b38c00da6a"  # main on 15 September 2025
MSST_OLD_DIR = "refs/msst_31b87695/Music-Source-Separation-Training-31b87695b4ce40c4e1d18c0069ea81b38c00da6a"
# MSST on 9 November 2026: the first revision with SubRoformer, Dynamic Band Splitting, the official
# Roformers, VitMel RoFormer and SCNet Roformer (and with the fade window built per chunk, PR 265)
MSST_NEW_REVISION = "10b47380c0941226a7f1d5ba0cda63957429b7c2"
MSST_NEW_DIR = "refs/msst_10b47380/Music-Source-Separation-Training-10b47380c0941226a7f1d5ba0cda63957429b7c2"
OLD_TREE_PYTHONPATH = ("refs/stubs",)      # an empty wandb: the old trees import it at module level, inference never uses it
GIANT_TREE = "refs/yingmusic_svc/YingMusic-SVC-main/accom_separation"
# MSST's chunk loop builds one fade window per batch, not per chunk: with batch_size > 1 the first
# chunk of a batch keeps its fade in (the first output sample becomes 0 / 0) and the last loses its
# fade out. UVR's loop windows each chunk. Batch 1 makes MSST's loop per chunk as well, and the
# batch size does not change a correct model's arithmetic, so every generic run takes it.
BATCH_ONE = {"inference": {"batch_size": 1}}
XLANCE_REPO = "https://huggingface.co/spaces/chenxie95/xlance-msr"
XLANCE_REVISION = "50544288368274a39d14d4eee2b10d0e874dff52"       # the Space on 12 February 2026
XLANCE_DIR = "refs/xlance_space_50544288"
XLANCE_CKPT_REPO = "https://huggingface.co/chenxie95/xlance-msr-ckpt"
XLANCE_CKPT_REVISION = "c275b1fda995b98fc061ce571327f91b2ca666a2"
VR6_REPO = "https://github.com/tsurumeso/vocal-remover"
VR6_REVISION = "v6.0.0b4 (4974a80c6044c4557059548409379f6365129f88)"
VR6_DIR = "refs/vr6_v6.0.0b4/vocal-remover-6.0.0b4"
UVR5_REPO = "https://github.com/Anjok07/ultimatevocalremovergui"
UVR5_REVISION = "reference/uvr5 (the UVR 5.6 tree bundled with UVR6, separate.py)"

PCM16 = 1.0 / 32768.0 + 1e-7     # a reference written as 16 bit PCM: libsndfile truncates, so one step


@dataclass(frozen=True)
class Reference:
    kind: str                       # msst | vr6 | uvr5 | published
    repo: str
    revision: str
    model_type: str = ""            # MSST --model_type
    author_file: str = ""           # cache path of a model file the author published for the MSST tree
    author_dest: str = "models/bs_roformer/bs_roformer.py"
    author_repo: str = ""
    author_revision: str = ""
    args: tuple = ()                # extra command line arguments
    published: tuple = ()           # ((cache path of the published stem, uvr6 stem), ...)
    config_patch: dict = field(default_factory=dict)   # yaml keys added when missing, for BOTH runs, recorded
    config_override: dict = field(default_factory=dict)   # yaml keys forced, for BOTH runs, recorded
    uvr6_override: dict = field(default_factory=dict)     # yaml keys forced for the UVR6 run only (a UVR6 capability under test)
    split_channels: bool = False    # a mono network: the reference runs each channel of the fixture
    tree: str = ""                  # the checkout to run (cache path); the MSST head by default
    pythonpath: tuple = ()          # cache paths put on PYTHONPATH for the reference (stand in modules)
    float_max_abs: float = 0.0      # the bound for the "(float)" driver output (0 = bit identical)
    tail_exclude: int = 0           # samples left out at the end of both outputs (resampler edges), recorded
    max_sample_diff: int = 0        # how far the two lengths may differ (a resampler's rounding)
    note: str = ""


@dataclass(frozen=True)
class ParityCase:
    key: str
    row: int
    model_name: str
    kind: str                       # the UVR6 model kind (installer / variant name)
    arch: str                       # mdxc | vr | mdx
    model: str
    model_sha256: str
    reference: Reference
    outputs: tuple                  # ((reference stem, uvr6 stem[, uvr6 channel]), ...)
    config: str = ""
    config_sha256: str = ""
    uvr6_config: str = ""           # UVR6's own bundled yaml (tree path) when it differs from the author's
    fixture: str = "real_10s.wav"
    uvr6: dict = field(default_factory=dict)
    prepare: str = ""               # "perturb": run a copy with one weight nudged, a file no table knows
    install: str = ""               # "installer": register through uvr6.models.installer, as the window does
    max_abs: float = 0.0            # 0 = bit identical
    min_snr_db: float = float("-inf")
    tolerance_note: str = "deterministic pipeline on the CPU: bit identical"
    # on CUDA neither side is bit reproducible (cuDNN picks convolution algorithms, fused attention
    # kernels sum in another order), so a GPU record passes on a bound instead: the two outputs
    # within 2e-3 absolute and 45 dB SNR of each other, which every float32 run of the same
    # network on the same card satisfies and no wrong network, stem or setting does
    cuda_max_abs: float = 2e-3
    cuda_min_snr_db: float = 45.0
    devices: tuple = ("cpu",)
    note: str = ""


def _msst(model_type: str, **kw) -> Reference:
    kw.setdefault("config_override", BATCH_ONE if model_type != "htdemucs" else {})
    return Reference(kind="msst", repo=MSST_REPO, revision=MSST_REVISION, model_type=model_type, tree=MSST_DIR, **kw)


def _msst_new(model_type: str, **kw) -> Reference:
    """MSST at the revision that added the November 2026 networks."""
    kw.setdefault("config_override", {"inference": {"batch_size": 1}, "training": {"use_amp": False}})
    return Reference(kind="msst", repo=MSST_REPO, revision=MSST_NEW_REVISION, model_type=model_type, tree=MSST_NEW_DIR, **kw)


def _msst_old(model_type: str, **kw) -> Reference:
    """MSST as it was before zero_dc: for models published before 24 September 2025."""
    kw.setdefault("config_override", BATCH_ONE)
    return Reference(kind="msst", repo=MSST_REPO, revision=MSST_OLD_REVISION, model_type=model_type, tree=MSST_OLD_DIR,
                     pythonpath=OLD_TREE_PYTHONPATH, **kw)


BUNDLED = "uvr6/data/mdx_c_configs/"


def _xlance(name: str, row: int, model_name: str, kind: str, sha: str, outputs: tuple, fixture: str = "real_vocal_10s.wav", note: str = "",
            rate: int = 44100) -> ParityCase:
    """One xlance MSR model: the Space's own inference.py (the whole clip in one pass, as the Space
    does) against UVR6 with the bundled translated yaml. The Space's config is read by the model's
    file stem from its configs folder.

    The float comparison allows one float32 rounding step (1e-7): UVR's chunk loop multiplies the
    fade region by its window and divides by the window sum, MSST does the same, the Space has no
    window. A 48 kHz model goes through the resampler on both sides, the Space's from a float64 read
    (soundfile) and UVR6's from float32, so its bound is 2e-3 with 35 dB SNR, the last 2048 samples
    (the resampler's edge over the Space's dropped partial hop) left out and a one sample length
    difference allowed; its reference pins a librosa whose default resampler (kaiser_best) is also
    run and recorded as information."""
    if rate == 44100:
        tol = dict(float_max_abs=1e-7)
        bound, snr = PCM16, float("-inf")
    else:
        tol = dict(float_max_abs=2e-3, tail_exclude=2048, max_sample_diff=1)
        bound, snr = 2e-3, 35.0
    return ParityCase(
        key=f"xlance_{name}", row=row, model_name=model_name, kind=kind, arch="mdxc",
        model=f"xlance/{name}.pth", model_sha256=sha,
        config=f"{XLANCE_DIR}/configs/{name}.yaml", uvr6_config=BUNDLED + f"xlance_{name}.yaml",
        fixture=fixture, uvr6={}, max_abs=bound, min_snr_db=snr,
        tolerance_note=("the entry point writes 16 bit PCM: one step of truncation; the float driver within one float32 rounding "
                        "step of UVR's fade window arithmetic" if rate == 44100 else
                        "a 48 kHz model: both sides resample in and out (the Space from a float64 read, UVR6 in float32), the last "
                        "2048 samples left out (the resampler's edge over the Space's dropped partial hop), 2e-3 absolute and 35 dB SNR"),
        reference=Reference(kind="xlance", repo=XLANCE_REPO, revision=XLANCE_REVISION, tree=XLANCE_DIR,
                            pythonpath=OLD_TREE_PYTHONPATH, author_repo=XLANCE_CKPT_REPO, author_revision=XLANCE_CKPT_REVISION,
                            uvr6_override={"inference": {"num_overlap": 1}}, **tol,
                            note="the Space's inference.py: the file in one pass (ten seconds, one chunk), float32 on the CPU, so "
                                 "UVR6 runs with overlap 1 (one chunk of the same ten seconds; its overlapped chunks for longer "
                                 "files are UVR's own windows, not the Space's one second crossfade); "
                                 "librosa soxr_hq resampling to the model's rate and back where the config says 48 kHz. The entry "
                                 "point writes soundfile's default 16 bit PCM, so the same code is also driven to a float file" + note),
        outputs=outputs)


def _vr6(n_fft: int, hop: int, is_complex: bool) -> Reference:
    args = ("--n_fft", str(n_fft), "--hop_length", str(hop), "--batchsize", "4", "--cropsize", "256", "--sr", "44100")
    if is_complex:
        args = args + ("--complex",)
    return Reference(kind="vr6", repo=VR6_REPO, revision=VR6_REVISION, args=args)


HYPERACE_REPO = "https://huggingface.co/pcunwa/BS-Roformer-HyperACE"
HYPERACE_REV = "5b1f8283125d5e4a3614d0e3635a636e09c84059"
LARGE_REPO = "https://huggingface.co/pcunwa/BS-Roformer-Large-Inst"
LARGE_REV = "94ea5d723ef7aceeeb211472a7bb42ad6ce4ee0d"
GIANT_REPO = "https://github.com/GiantAILab/YingMusic-SVC"
GIANT_REV = "main (accom_separation/models/bs_roformer/bs_roformer.py)"

MEDLEYVOX_REPO = "https://github.com/jeonchangbin49/MedleyVox"
MEDLEYVOX_REVISION = "b2a63d426cd2bff6d13288ecbfa4a4c29de395e5"
MEDLEYVOX_DIR = "refs/medleyvox_b2a63d42/MedleyVox-b2a63d426cd2bff6d13288ecbfa4a4c29de395e5"
MEDLEYVOX_CKPT_REPO = "https://huggingface.co/Cyru5/MedleyVox"
MEDLEYVOX_CKPT_REVISION = "main (vocals 238/vocals.pth, vocals.json)"


AUDIOSR_REPO = "https://github.com/haoheliu/versatile_audio_super_resolution"
AUDIOSR_REVISION = "d312fbab9f0e94087d9f2802d03cf184353cc805"
AUDIOSR_DIR = "refs/audiosr_d312fbab/versatile_audio_super_resolution-d312fbab9f0e94087d9f2802d03cf184353cc805"
AUDIOSR_CKPTS = {
    "basic": ("https://huggingface.co/haoheliu/audiosr_basic", "74a47f49061a1e788e968cc43ad45c0b6243f37d",
              "8a3506b9619ed32435ce2c115604750c7bddb5ad8502be7b1a3131bde878aa01"),
    "speech": ("https://huggingface.co/haoheliu/audiosr_speech", "413f1d734411663e95310c17d381279a0c049960",
               "59fd60a9b93346c698788bac9b6077977a21733e7a78db9d3c3af3f1bdebc640"),
}
AUDIOSR_SETTINGS = {"audiosr_steps": 50, "audiosr_guidance": 3.5, "audiosr_seed": 42, "audiosr_cutoff": "Auto",
                    "audiosr_channels": "Each channel"}


def _audiosr(variant: str, chunked: bool = False) -> ParityCase:
    """One AudioSR checkpoint through the repository's ``python -m audiosr`` (16 bit PCM, cut with ffmpeg)
    and the same code driven to a float file, against the Upscale Audio (AudioSR) tool on the 16 kHz
    mono fixture with the same steps, guidance and seed. ``chunked`` is the entry point's
    ``--chunking`` (15 s chunks, 2 s overlap), the tool's Chunked mode, on a 20 s fixture (the 10 s
    clip twice) so that there are two chunks and the second chunk's extra random draw is exercised."""
    repo, revision, sha = AUDIOSR_CKPTS[variant]
    key = f"audiosr_{variant}" + ("_chunked" if chunked else "")
    return ParityCase(
        key=key, row=3, model_name=f"AudioSR {variant.title()}" + (" (chunked)" if chunked else ""), kind="AudioSR",
        arch="audiosr", model=f"audiosr/audiosr_{variant}.bin", model_sha256=sha,
        fixture="real_20s_mono_16k.wav" if chunked else "real_10s_mono_16k.wav", install="installer",
        uvr6=dict(AUDIOSR_SETTINGS, audiosr_mode="Chunked" if chunked else "Whole file"),
        max_abs=PCM16,
        tolerance_note="the entry point writes 16 bit PCM: one step of truncation; the float driver bit identical",
        devices=("cpu", "cuda"),
        reference=Reference(kind="audiosr", repo=AUDIOSR_REPO, revision=AUDIOSR_REVISION, tree=AUDIOSR_DIR,
                            author_repo=repo, author_revision=revision, pythonpath=OLD_TREE_PYTHONPATH,
                            args=("--chunking",) if chunked else (), max_sample_diff=4096,
                            note="the entry point reads the file with torchaudio.load (routed through soundfile: torchaudio 2.11's "
                                 "reader needs torchcodec, not installed here, the decoded float32 samples are the same), imports "
                                 "phonemizer for text cleaners inference never calls (an empty stand in satisfies it), and cuts its "
                                 "16 bit output to the input duration with ffmpeg stream copy, which lands on a packet boundary: the "
                                 "length difference is allowed and recorded. The entry point also allows TF32 matrix products on "
                                 "CUDA (set_float32_matmul_precision high): the float driver does not, as UVR never does. On CUDA "
                                 "the reference is not reproducible run to run (two seeded runs of its float driver differ by 6.8e-3 "
                                 "on the basic checkpoint, cuDNN choosing its algorithms per run over fifty UNet evaluations), so GPU "
                                 "parity cannot be established for this sampler: the CUDA records are BLOCKED for that reason, the "
                                 "CPU records are the evidence"),
        outputs=(("AudioSR_Processed_48K", "Upscaled"),))


def _medleyvox(mode: str, ola: bool) -> ParityCase:
    """The vocals_238 model through the repository's ``python -m svs.inference`` (16 bit PCM output)
    and the same code driven to a float output, against the Separate Voices tool in one mode: the
    whole file in one pass, or the repository's overlap add chunking (``--use_overlapadd ola``)."""
    return ParityCase(
        key="medleyvox_vocals_238_" + ("chunked" if ola else "whole"), row=14,
        model_name="MedleyVox Vocals 238 (%s)" % mode, kind="MedleyVox", arch="medleyvox",
        model="medleyvox/vocals_238.pth", model_sha256="793a3cbdadfdee2f833301d925938cd184f08b79d53a7e65c7ff01d5f2c6b4d5",
        config="medleyvox/vocals_238.json", config_sha256="4abba1d50f79c6ddf9e86e2f32f356a13520f0db0c1c9c9e0271773467d5f5af",
        fixture="real_10s.wav", uvr6={"medleyvox_mode": mode}, install="installer",
        max_abs=2 * PCM16,
        tolerance_note="the entry point writes 16 bit PCM at 24 kHz: its truncation noise goes through the comparison's resampling "
                       "to 44.1 kHz, where it peaks at up to two steps; the float driver bit identical",
        devices=("cpu", "cuda"),
        reference=Reference(kind="medleyvox", repo=MEDLEYVOX_REPO, revision=MEDLEYVOX_REVISION, tree=MEDLEYVOX_DIR,
                            author_repo=MEDLEYVOX_CKPT_REPO, author_revision=MEDLEYVOX_CKPT_REVISION,
                            args=("--use_overlapadd", "ola") if ola else (), pythonpath=OLD_TREE_PYTHONPATH,
                            note="the entry point imports fairseq for its wav2vec chunk reordering, which this model's "
                                 "settings never call: an empty stand in module satisfies the import. The repository loads the input mono at 24 kHz, normalizes it to -24 LUFS (pyloudnorm), "
                                 "separates, undoes the gain and writes 24 kHz; UVR6 does the same with its own BS.1770 meter "
                                 "and resamples the two voices back to 44.1 kHz for the file"),
        outputs=(("output_1", "Voice 1"), ("output_2", "Voice 2")))


HIST_DENOISER_REPO = "https://github.com/eloimoliner/bwe_historical_recordings"
HIST_DENOISER_REVISION = "478d82d28ff055330774bff9a968d08a4b516d05"
HIST_DENOISER_DIR = "refs/bwe_historical_478d82d2/bwe_historical_recordings-478d82d28ff055330774bff9a968d08a4b516d05"
HIST_DENOISER_RELEASE = "https://github.com/eloimoliner/bwe_historical_recordings/releases/tag/v0.0-alpha"
# the pipeline loads a bandwidth extension generator whether or not it runs it: the author's piano one
HIST_BWE_CKPT = "historical_denoiser/checkpoint_piano"
HIST_BWE_SHA = "c9699342f3579fc4cda769566d4ad75a6bd05aa7f2aec296ffd0066c3cdaa6e7"


def _hist_denoiser(suffix: str, fixture: str, note: str) -> ParityCase:
    """The author's PyTorch denoiser through the repository's ``inference_pipeline.py`` (hydra, the
    denoiser alone, 16 bit PCM output) and the same code driven to a float output, against the
    Denoise Recording tool. The fixtures are 22.05 kHz (the model's rate: no resampling on either
    side) and 219476 samples long: the pipeline's chunk count ignores its overlap, so a longer file
    leaves its last samples unprocessed (a reference limitation)."""
    return ParityCase(
        key="hist_denoiser_" + suffix, row=15, model_name="Two Stage U-Net Denoiser 22 kHz (%s)" % suffix,
        kind="Historical Denoiser", arch="hist_denoiser",
        model="historical_denoiser/checkpoint_denoiser.pt",
        model_sha256="f3e76d4abb73a75c9248b1d4f355372508837776cd7675b165c1319e4390c351",
        fixture=fixture, uvr6={}, install="installer", max_abs=PCM16, devices=("cpu", "cuda"),
        tolerance_note="the entry point writes 16 bit PCM: one step of truncation; the float driver bit identical",
        reference=Reference(kind="hist_denoiser", repo=HIST_DENOISER_REPO, revision=HIST_DENOISER_REVISION, tree=HIST_DENOISER_DIR,
                            author_repo=HIST_DENOISER_RELEASE, author_revision="v0.0-alpha (checkpoint_denoiser, checkpoint_piano)",
                            note="the pipeline averages a stereo file to mono (float64), cuts five second segments overlapping by "
                                 "1024 samples, denoises each through a 1024 / 256 Hamming STFT and crossfades them with the halves "
                                 "of a 2048 point Hann window; its chunk count ignores the overlap, so the fixtures are cut to the "
                                 "length it covers. " + note),
        outputs=(("denoised", "Denoised", 0),))


UNIVERSR_REPO = "https://github.com/woongzip1/UniverSR"
UNIVERSR_REVISION = "d8636623fe0c0704296239c1d3d3c5b911ecb2e0"
UNIVERSR_DIR = "refs/universr_d8636623/UniverSR-d8636623fe0c0704296239c1d3d3c5b911ecb2e0"
UNIVERSR_CONFIG_SHA = "2e035dacc833368319f9d5ba1a34e5efd343faf749008d433e309f3c65f4dac9"      # one text for all three
UNIVERSR_WEIGHTS = {
    "pitbull": ("universr/pitbull_UniverSR_EDM_206.pth", "f28f48b727c1be86fdd9084ce6745cabb1811082a4e6f8d8a0d5bbfdadce8c37",
                "universr/pitbull_config.yaml", "pitbull UniverSR EDM 206", "https://huggingface.co/pitbulldale305/pitbull_UniverSR_EDM_epoch206 at aaf33b9822adac6e8e2fa8bfad92258b52a509b7"),
    "audio": ("universr/universr-audio/pytorch_model.bin", "eb99f98943cc32fa82226c2da14b32b5d890416070af4946acbce442b30dc20b",
              "universr/universr-audio/config.yaml", "UniverSR Audio", "https://huggingface.co/woongzip1/universr-audio at 1c3294844285af851b6ffa56cbde4e43cd41fc2b"),
    "speech": ("universr/universr-speech/pytorch_model.bin", "d29130a1c1558dbacaa89c0555bb34dd353c2e2c3a76e91eff876aa13166bc9b",
               "universr/universr-speech/config.yaml", "UniverSR Speech", "https://huggingface.co/woongzip1/universr-speech at 225fa7cfea2c802d047c598826226befc21376dc"),
}


DEFORMER_REPO = "https://github.com/facebookresearch/DeFormer"
DEFORMER_REVISION = "5adac7a7b51dab825457565a207fcfaae3d838cd"      # main on 17 December 2026
DEFORMER_DIR = "refs/deformer_5adac7a7/DeFormer"
DEFORMER_STEMS = (("drums", "Drums"), ("bass", "Bass"), ("vocals", "Vocals"), ("piano", "Piano"), ("ac_guitar", "Acoustic Guitar"),
                  ("e_guitar", "Electric Guitar"), ("wind", "Wind Inst"), ("pitched_perc", "Pitched Percussion"), ("keys", "Keys"),
                  ("sitar", "Sitar"), ("sfx", "SFX"), ("strings", "Strings"))
# (checkpoint, its sha256 at facebook/DeFormer 83902a63, the repository's model yaml, its sha256, UVR6's yaml, label)
DEFORMER_WEIGHTS = {
    "s": ("deformer/deformer_s.pt", "b29e871046261030f0d8a589d7d5f6db57b5779897cd9c0c4ede0c9f18dd2718",
          "deformer_s.yaml", "32739e527847d6dd131118dd03766c2b7e9201359fc241f40dfb3116cba6273f", "DeFormer-S"),
    "m": ("deformer/deformer_m.pt", "71e7349625f591af13ecfb2a6dee3411f80609be7066bb278826ef0952d6f7ae",
          "deformer_m.yaml", "e5b716101b9494db93b36a50a89be248149fd67141bb2ef42eb455be42b6e439", "DeFormer-M"),
    "paper": ("deformer/deformer_paper.pt", "817259d48fdd71925e966dde29cfc5a0f018b7733fe054d60080de37d0ad8b81",
              "deformer_paper.yaml", "b5bfc0881ebc6a284b63ea7ae8e2726390034b7e71f828f857004c5806b52757", "DeFormer (Paper)"),
    "paper_adv": ("deformer/deformer_paper_adv.pt", "5e7c18ff9bf9c1b5e515fb752f804f79cd1b717744fa0323ab06a58f7609ae98",
                  "deformer_paper.yaml", "b5bfc0881ebc6a284b63ea7ae8e2726390034b7e71f828f857004c5806b52757", "DeFormer (Paper, Adversarial)"),
}


def _deformer(key: str) -> ParityCase:
    """One DeFormer checkpoint against the repository's own ``Separator`` (its defaults: half a
    window of overlap, one window per pass). The checkpoint carries its architecture, so the
    reference reads nothing else; the repository's model yaml is pinned as the config UVR6's own
    yaml was written from. CPU only: on a GPU both sides compute in bf16, which no two runs reproduce,
    and the reference's unsliced attention needs far more memory than UVR6's."""
    model, sha, yaml_name, yaml_sha, label = DEFORMER_WEIGHTS[key]
    return ParityCase(
        key="deformer_" + key, row=35, model_name=f"{label} 12 Stem (Meta AI)", kind="DeFormer", arch="mdxc",
        model=model, model_sha256=sha, config=f"{DEFORMER_DIR}/configs/model/{yaml_name}", config_sha256=yaml_sha,
        uvr6_config=f"uvr6/data/mdx_c_configs/{yaml_name}",
        reference=Reference(kind="deformer", repo=DEFORMER_REPO, revision=DEFORMER_REVISION, tree=DEFORMER_DIR,
                            note="the repository's Separator through ref_drivers/deformer_float.py"),
        outputs=DEFORMER_STEMS, max_abs=1e-4, min_snr_db=80.0,
        tolerance_note="float32 on the CPU: UVR6 runs the attention and MLP rows in slices and decodes one stem at a "
                       "time (the same arithmetic in another summation order), so not bit identical",
        devices=("cpu",))


def _universr(key: str, weights: str, fixture: str, seed: int, steps: int, method: str, guidance: float) -> ParityCase:
    """One UniverSR run: the repository's ``UniverSR.enhance`` (its own API, seeded, through a driver
    because ``scripts/inference.py`` has no seed option) against the Upscale Audio tool with the same
    bandwidth (the file's rate), solver, steps, guidance and seed. The reference writes 48 kHz float, so
    the comparison is bit identical over the reference's length; the tool pads the reference's dropped
    partial hop with silence, which the harness leaves out and counts."""
    model, sha, config, label, origin = UNIVERSR_WEIGHTS[weights]
    return ParityCase(
        key="universr_" + key, row=29, model_name=f"{label} ({method} {steps} steps, guidance {guidance:g}, seed {seed})",
        kind="UniverSR", arch="universr", model=model, model_sha256=sha, config=config, config_sha256=UNIVERSR_CONFIG_SHA,
        fixture=fixture, install="installer", max_abs=0.0, devices=("cpu", "cuda"),
        uvr6={"universr_ode_method": method, "universr_ode_steps": steps, "universr_guidance": guidance, "universr_seed": seed},
        tolerance_note="the reference writes 32 bit float: bit identical",
        reference=Reference(kind="universr", repo=UNIVERSR_REPO, revision=UNIVERSR_REVISION, tree=UNIVERSR_DIR,
                            author_repo=origin, author_revision="see author_repo",
                            args=(str(seed), str(steps), method, str(guidance)),
                            note="the reference's inverse STFT has no length argument, so its output ends on a whole hop; "
                                 "UVR6 reproduces that and pads the file to the input's duration with silence (left out of the comparison)"),
        outputs=(("upscaled", "Upscaled", 0),))


# the registration parameters: the kind itself is the case's ``kind``, these are the extras
ROFORMER = {}
MDX23C_LIKE = {}


CASES = (
    # ---------------------------------------------------------------- BS-Roformer, stock MSST class
    ParityCase(
        key="bs_karaoke_anvuew", row=8, model_name="BS-Roformer Karaoke (anvuew)", kind="BS-Roformer", arch="mdxc",
        model="anvuew_karaoke/karaoke_bs_roformer_anvuew.ckpt",
        model_sha256="206d04757cb5f75ca3b55f8a0a48f5c26aa2351d4ff3c7adbfc9affa30ea3ae4",
        config="anvuew_karaoke/karaoke_bs_roformer_anvuew.yaml", uvr6_config=BUNDLED + "karaoke_bs_roformer_anvuew.yaml",
        uvr6=dict(ROFORMER), reference=_msst("bs_roformer"),
        outputs=(("Vocals", "Vocals"),), devices=("cpu", "cuda"),
        note="published 17 October 2025, after MSST turned zero_dc on: UVR6's bundled yaml says zero_dc: true"),
    ParityCase(
        key="bs_resurrection_unwa", row=22, model_name="Unwa Resurrection Vocals", kind="BS-Roformer", arch="mdxc",
        model="mv_bs_roformer/bs_resurrection_unwa.ckpt",
        model_sha256="9dbfe5cb572e4ed32a15ec727d7bd06c8d7aba97509e6fda5bc008bb1e0b2dd5",
        config="mv_bs_roformer/bs_resurrection_unwa_config.yaml", uvr6=dict(ROFORMER),
        reference=_msst_old("bs_roformer", note="the author's repository is private: the mvsepless mirror copy; the model "
                            "predates zero_dc (UVR5 ran it in early 2025), so MSST before 24 September 2025 is the reference"),
        outputs=(("vocals", "Vocals"),), devices=("cpu", "cuda")),
    ParityCase(
        key="bs_karaoke_3stem_giantailab", row=28, model_name="bs_karaoke_3stem_giantailab", kind="BS-Roformer", arch="mdxc",
        model="mv_bs_roformer/bs_karaoke_3stem_giantailab.ckpt",
        model_sha256="364964794b0c82c843c53099d80b6ecfee852cf2bf42f098515276c779623bb6",
        config="mv_bs_roformer/bs_karaoke_3stem_giantailab_config.yaml", uvr6=dict(ROFORMER),
        fixture="real_4s.wav",
        reference=Reference(kind="msst", repo=GIANT_REPO, revision=GIANT_REV, model_type="bs_roformer", tree=GIANT_TREE,
                            pythonpath=OLD_TREE_PYTHONPATH, config_override=BATCH_ONE,
                            note="GiantAILab's own accom_separation tree (their MSST fork with the custom bs_roformer.py "
                                 "the spreadsheet names) is the reference"),
        outputs=(("vocals", "Vocals"), ("backing_vocal", "Backing Vocal"), ("instrumental", "Instrumental"))),
    ParityCase(
        key="bs_drums_other_duality", row=25, model_name="BS-Roformer Drums/Other Duality (gilliaan)", kind="BS-Roformer", arch="mdxc",
        model="mv_bs_roformer/bs_drums_gilliaaan.ckpt",
        model_sha256="f60c4370257257301922dec9c6528cfab1b82b02d772ae0a0090cb566d4c4ca7",
        config="mv_bs_roformer/bs_drums_gilliaaan_config.yaml", uvr6=dict(ROFORMER),
        uvr6_config=BUNDLED + "bs_roformer_drums_other_duality_gilliaan.yaml",
        reference=_msst("bs_roformer", note="the author's repository is private: the mvsepless mirror copy (April 2026)"),
        outputs=(("drums", "Drums"), ("other", "Other")),
        note="published April 2026, after MSST turned zero_dc on: UVR6's bundled yaml says zero_dc: true"),
    ParityCase(
        key="bs_bowed_strings_duality", row=25, model_name="BS-Roformer Bowed Strings Duality (gilliaan)", kind="BS-Roformer", arch="mdxc",
        model="mv_bs_roformer/bs_bowed_str_gilliaaan.ckpt",
        model_sha256="282fabc28fb106edcc5e5e8383ea36559602fe53d0c406c736e08f58d66710fc",
        config="mv_bs_roformer/bs_bowed_str_gilliaaan_config.yaml", uvr6=dict(ROFORMER),
        uvr6_config=BUNDLED + "bs_roformer_bowed_strings_duality_gilliaan.yaml",
        reference=_msst("bs_roformer", note="the author's repository is private: the mvsepless mirror copy (April 2026)"),
        outputs=(("strings", "Strings"), ("other", "Other")),
        note="published April 2026, after MSST turned zero_dc on: UVR6's bundled yaml says zero_dc: true"),
    # ---------------------------------------------------------------- BS-Roformer, mono (dereverb)
    ParityCase(
        key="bs_dereverb_room_anvuew_mono", row=13, model_name="BS-Roformer Mono Room Dereverb (anvuew)", kind="BS-Roformer", arch="mdxc",
        model="anvuew_dereverb_room/dereverb_room_anvuew_sdr_13.7432.ckpt",
        model_sha256="2edec521f09e26341c1923dc82c8c52dbc86478b42b9999f679535743c970cb3",
        config="anvuew_dereverb_room/dereverb_room_anvuew.yaml", uvr6=dict(ROFORMER),
        fixture="real_10s_mono.wav", reference=_msst_old("bs_roformer"),
        outputs=(("noreverb", "No Reverb"),), devices=("cpu", "cuda"),
        note="a mono fixture: MSST feeds the mono network one channel, UVR writes it as two equal channels. Published "
             "17 September 2025, a week before zero_dc: MSST before the change is the reference"),
    ParityCase(
        key="bs_dereverb_room_anvuew_stereo", row=13, model_name="BS-Roformer Mono Room Dereverb (anvuew), stereo input", kind="BS-Roformer", arch="mdxc",
        model="anvuew_dereverb_room/dereverb_room_anvuew_sdr_13.7432.ckpt",
        model_sha256="2edec521f09e26341c1923dc82c8c52dbc86478b42b9999f679535743c970cb3",
        config="anvuew_dereverb_room/dereverb_room_anvuew.yaml", uvr6=dict(ROFORMER),
        fixture="real_10s.wav", reference=_msst_old("bs_roformer", split_channels=True),
        outputs=(("noreverb", "No Reverb"),),
        note="a stereo fixture: MSST cannot take it (the network asserts one channel), so the reference runs "
             "each channel as its own mono file and UVR's per channel policy must match both"),
    ParityCase(
        key="bs_dereverb_room_anvuew_published", row=13, model_name="BS-Roformer Mono Room Dereverb (anvuew), published output", kind="BS-Roformer", arch="mdxc",
        model="anvuew_dereverb_room/dereverb_room_anvuew_sdr_13.7432.ckpt",
        model_sha256="2edec521f09e26341c1923dc82c8c52dbc86478b42b9999f679535743c970cb3",
        config="anvuew_dereverb_room/dereverb_room_anvuew.yaml", uvr6=dict(ROFORMER),
        fixture="anvuew_input.flac",
        reference=Reference(kind="published", repo="https://huggingface.co/anvuew/dereverb_room",
                            revision="0b85f5b80b7f779b2dfe80f33a1b35b38af9376d",
                            published=(("fixtures/anvuew_noreverb_reference.flac", "No Reverb"),),
                            note="the author's own noreverb.flac for the repository's input.flac (16 bit FLAC, "
                                 "produced in the author's environment)"),
        outputs=(("noreverb", "No Reverb"),), max_abs=5e-3, min_snr_db=45.0,
        tolerance_note="a 16 bit file from the author's own run (GPU, MSST's default autocast): quantisation "
                       "plus half precision kernels, so a bound of 5e-3 and 45 dB SNR"),
    # ---------------------------------------------------------------- BS-Roformer community variants
    ParityCase(
        key="bs_hyperace_v1", row=7, model_name="BS Roformer HyperACE (v1)", kind="BS-Roformer (HyperACE)", arch="mdxc",
        model="pcunwa_hyperace/bs_hyperace.ckpt",
        model_sha256="907ac3c899a1ecdfcfa7491bb31936d26a4d472bdb5efb258237fdca666c0d6a",
        config="pcunwa_hyperace/config_v1.yaml", uvr6=dict(ROFORMER),
        reference=_msst("bs_roformer", author_file="refs/authors/pcunwa_hyperace/bs_roformer.py",
                        author_repo=HYPERACE_REPO, author_revision=HYPERACE_REV),
        outputs=(("instrument", "Instrumental"),), devices=("cpu", "cuda")),
    ParityCase(
        key="bs_hyperace_v2_voc", row=11, model_name="BS-Roformer Vocals HyperACE (v2)", kind="BS-Roformer (HyperACE v2)", arch="mdxc",
        model="pcunwa_hyperace/bs_roformer_voc_hyperacev2.ckpt",
        model_sha256="54cf516f621f2f460bf660ed137e244b8931bf7a2ce85ddceecff816dbc4d668",
        config="pcunwa_hyperace/config_v2_voc.yaml", uvr6=dict(ROFORMER),
        reference=_msst("bs_roformer", author_file="refs/authors/pcunwa_hyperace/v2_voc_bs_roformer.py",
                        author_repo=HYPERACE_REPO, author_revision=HYPERACE_REV),
        outputs=(("vocals", "Vocals"),)),
    ParityCase(
        key="bs_hyperace_v2_inst", row=12, model_name="BS Roformer HyperACE v2 (inst)", kind="BS-Roformer (HyperACE v2)", arch="mdxc",
        model="pcunwa_hyperace/bs_roformer_inst_hyperacev2.ckpt",
        model_sha256="4d61178ef966d2b4e9ad456ffbbc6fd5b2828df07a7af32931142c1a5ff1fe6f",
        config="pcunwa_hyperace/config_v2_inst.yaml", uvr6=dict(ROFORMER),
        reference=_msst("bs_roformer", author_file="refs/authors/pcunwa_hyperace/v2_inst_bs_roformer.py",
                        author_repo=HYPERACE_REPO, author_revision=HYPERACE_REV),
        outputs=(("instrument", "Instrumental"),)),
    ParityCase(
        key="bs_large_inst", row=21, model_name="BS-Roformer-Large-Inst (pcunwa)", kind="BS-Roformer (Large)", arch="mdxc",
        model="pcunwa_large/bs_large_v2_inst.ckpt",
        model_sha256="09251ab8b5bb892414a6ab8aa80a1be30c17852d5e7f4e76943610de049e4bc4",
        config="pcunwa_large/config.yaml", uvr6=dict(ROFORMER),
        reference=_msst("bs_roformer", author_file="refs/authors/pcunwa_large/bs_roformer.py",
                        author_repo=LARGE_REPO, author_revision=LARGE_REV),
        outputs=(("instrument", "Instrumental"),)),
    ParityCase(
        key="bs_polarformer_zfturbo", row=26, model_name="BS-Polarformer (ZFTurbo, pre-train)", kind="BS-Roformer (PoPE)", arch="mdxc",
        model="zfturbo_polarformer/model_bs_polarformer_float16.ckpt",
        model_sha256="fc8b72c3beb92caad4e14f180979c02ddf18a330182176cf6c7bb0eb6c685e87",
        config="zfturbo_polarformer/model_bs_polarformer_float16.yaml", uvr6=dict(ROFORMER),
        reference=_msst("bs_roformer", note="MSST's own class with PoPE-pytorch 0.2.1 installed"),
        outputs=(("vocals", "Vocals"),), max_abs=1e-5, cuda_min_snr_db=float("-inf"),
        tolerance_note="a pre-train model whose vocals output on the fixture peaks at 1e-5: the two implementations "
                       "differ by float32 rounding of a near silent result (2.4e-6 at most), both ways of summing the "
                       "same arithmetic; a bound of 1e-5 absolute, and no SNR floor (the SNR of a near silent stem "
                       "says nothing)"),
    ParityCase(
        key="bs_polarformer_lambda_v2", row=32, model_name="Solo Voice Bandsplit Polarformer V2 (Lambda001)", kind="BS-Roformer (PoPE)", arch="mdxc",
        model="lambda001/BS-PF-SV_V2.ckpt",
        model_sha256="fd015966719d45134728a8a5e2dd2230ebe9f2f0f903e146940d36ab019dc810",
        config="lambda001/BS-PF-SV_V2.yaml", uvr6=dict(ROFORMER),
        reference=_msst("bs_roformer"), outputs=(("lead", "Lead"),)),
    ParityCase(
        key="bs_polarformer_lambda_sdr974", row=32, model_name="Solo Voice Bandsplit Polarformer sdrL9.74 (Lambda001)", kind="BS-Roformer (PoPE)", arch="mdxc",
        model="lambda001/BS-PF-SV_sdrL9.74_sdrB15.13.ckpt",
        model_sha256="a015c157940696816bdca41f506bd92429803abac296e0e7d95c126b13537385",
        config="lambda001/BS-PF-SV_sdrL9.74_sdrB15.13.yaml", uvr6=dict(ROFORMER),
        reference=_msst("bs_roformer"), outputs=(("lead", "Lead"),)),
    ParityCase(
        key="bs_fno_inst", row=6, model_name="BS Roformer Instrumental FNO (pcunwa)", kind="BS-Roformer (FNO)", arch="mdxc",
        model="pcunwa_fno/bs_roformer_fno.ckpt",
        model_sha256="f35bf6d87b2863372388e85c2d9679e5b7651e5c2ddd23aab1480f7af10b90ca",
        config="pcunwa_fno/bsrofo_fno.yaml", uvr6_config=BUNDLED + "bs_roformer_fno_unwa.yaml", uvr6=dict(ROFORMER),
        reference=Reference(kind="msst", repo=MSST_REPO, revision=MSST_REVISION, model_type="bs_roformer",
                            tree="refs/work/msst_fno_unwa", config_override=BATCH_ONE,
                            author_repo="https://huggingface.co/pcunwa/BS-Roformer-Inst-FNO", author_revision="d23c266984fecf4fcc87866f5fb9caeec2398af4",
                            note="MSST head with the author's README recipe applied: MaskEstimator replaced by FNO1d "
                                 "(neuraloperator 1.0.2) plus GLU, torch.load under safe_globals(gelu), load_state_dict "
                                 "strict=False (the checkpoint's _metadata entry); the tree's REVISION.txt says so"),
        outputs=(("other", "Instrumental"),), devices=("cpu", "cuda"),
        note="the recipe is the author's published text, the only form of the reference (no script was released)"),
    # ---------------------------------------------------------------- Mel-Band Roformer
    ParityCase(
        key="mel_voc_fv7_gabox", row=23, model_name="voc_fv7 (GaboxR67)", kind="Mel-Band Roformer", arch="mdxc",
        model="gabox/voc_fv7.ckpt",
        model_sha256="77b9e4b54802d670c02daceb30c61ec825dc54ca6c29c34b03cdd5e9f78382b6",
        config="gabox/v7.yaml", uvr6_config=BUNDLED + "melband_roformer_voc_fv7_gabox.yaml", uvr6=dict(ROFORMER),
        reference=_msst("mel_band_roformer"),
        outputs=(("Vocals", "Vocals"),), devices=("cpu", "cuda"),
        note="published 27 January 2026, after MSST turned zero_dc on: UVR6's bundled yaml says zero_dc: true"),
    ParityCase(
        key="mel_inst_flowers_v10_gabox", row=18, model_name="Mel-Roformer inst_gaboxFlowersV10", kind="Mel-Band Roformer", arch="mdxc",
        model="mv_mel/mbr_instflowersv10_gabox.ckpt",
        model_sha256="fe3aa51927beb60ff345b8b672c11760fb8bdaa6039d8c61631416a5b4f7a047",
        config="gabox/v10.yaml", uvr6_config=BUNDLED + "melband_roformer_inst_flowers_v10_gabox.yaml", uvr6=dict(ROFORMER),
        reference=_msst("mel_band_roformer"), outputs=(("other", "Instrumental"),),
        note="published 4 January 2026, after MSST turned zero_dc on: UVR6's bundled yaml says zero_dc: true"),
    ParityCase(
        key="mel_small_karaoke_gabox", row=24, model_name="small_karaoke_gaboxaufr", kind="Mel-Band Roformer", arch="mdxc",
        model="gabox/small_karaoke_gaboxaufr.ckpt",
        model_sha256="6182fc508c0791d5a2ee4121b51f5ae9115a1bdbd209a8688b0620f4fd17fdca",
        config="gabox/config_karaoke_small.yaml", uvr6_config=BUNDLED + "melband_roformer_small_karaoke_gabox_aufr33.yaml",
        uvr6=dict(ROFORMER),
        reference=_msst("mel_band_roformer", config_patch={"inference": {"num_overlap": 2, "batch_size": 1}},
                        note="the published yaml has no top level inference section (its inference keys sit inside "
                             "training): MSST's demix fails on it as UVR5 did, so both runs take the same added section "
                             "(overlap 2, batch 1)"),
        outputs=(("Vocals", "Vocals"),),
        note="published 28 February 2026, after MSST turned zero_dc on: UVR6's bundled yaml says zero_dc: true"),
    ParityCase(
        key="mel_stereoize_gilliaan", row=31, model_name="Stereoize Mel-Roformer (gilliaan)", kind="Mel-Band Roformer", arch="mdxc",
        model="gilliaan_stereoize/gilliaan_melroformer_stereoizer_alpha1.ckpt",
        model_sha256="689bf7f02c8a45b697ca970d206a10738e58772859cc1cbb81418e59be26c62a",
        config="gilliaan_stereoize/gilliaan_melroformer_stereoizer_alpha1.yaml", uvr6=dict(ROFORMER),
        uvr6_config=BUNDLED + "gilliaan_melroformer_stereoizer_alpha1.yaml",
        fixture="real_10s_mono.wav", reference=_msst("mel_band_roformer"),
        outputs=(("left", "Stereo", 0), ("right", "Stereo", 1)),
        note="a mono fixture: the two mono outputs of the reference are the channels of UVR's one Stereo stem"),
    # ---------------------------------------------------------------- SCNet
    ParityCase(
        key="scnet_huge_4stem_aname", row=27, model_name="scnet_huge_4stem1.2_aname", kind="SCNet", arch="mdxc",
        model="mv_scnet/scnet_huge_4stem1.2_aname.ckpt",
        model_sha256="807f470b13fe073414832f47184a4a59c944ced0713aec7d5f078bf3193e5e1d",
        config="mv_scnet/scnet_huge_4stem1.2_aname_config.yaml", uvr6=dict(MDX23C_LIKE),
        fixture="real_4s.wav", reference=_msst("scnet", note="a training checkpoint (model_state_dict, pickled optimizer state)"),
        outputs=(("drums", "Drums"), ("bass", "Bass"), ("other", "Other"), ("vocals", "Vocals"))),
    ParityCase(
        key="scnet_masked_satb_ep14", row=9, model_name="SCNet masked Choir SATB (ep 14)", kind="SCNet (masked)", arch="mdxc",
        model="satb_scnet_masked/1G3H-M9PW0RL1SPe9uON1XAftIoyhUiO-.ckpt",
        model_sha256="c297a0419d0422d0417643e6da978b9b5fabb7d421f36efdb334b36de62d45ef",
        config="satb_scnet_masked/config_choirsep_scnet_small.yaml", uvr6=dict(MDX23C_LIKE),
        reference=_msst("scnet_masked"), outputs=(("soprano", "Soprano"), ("alto", "Alto"), ("tenor", "Tenor"), ("bass", "Bass")),
        devices=("cpu", "cuda")),
    ParityCase(
        key="scnet_masked_satb_mirror", row=9, model_name="SCNet masked Choir SATB (mirror, ep 11)", kind="SCNet (masked)", arch="mdxc",
        model="mv_scnet_masked/scnet_masked_choirsep_exp.ckpt",
        model_sha256="1f4982b7e6facf41a81fbf00244cd20597fbbe2939b24731fcfe417651b62a5c",
        config="mv_scnet_masked/scnet_masked_choirsep_exp_config.yaml", uvr6=dict(MDX23C_LIKE),
        reference=_msst("scnet_masked"), outputs=(("soprano", "Soprano"), ("alto", "Alto"), ("tenor", "Tenor"), ("bass", "Bass"))),
    # ---------------------------------------------------------------- Bandit v2 (48 kHz config)
    ParityCase(
        key="bandit_v2_cinematic", row=20, model_name="Bandit v2 / Cinematic-Bandit-Multi", kind="Bandit v2", arch="mdxc",
        model="mv_bandit_v2/bandit_v2_multi.ckpt",
        model_sha256="f06fa94dd820a7090d683c367483f4eccf190b4936a2278f72947df28489f2f6",
        config="mv_bandit_v2/bandit_v2_multi_config.yaml", uvr6=dict(MDX23C_LIKE),
        fixture="real_4s.wav",
        reference=_msst("bandit_v2", note="the config says 48 kHz: MSST resamples the input to it. Since the stabilization "
                                          "pass the model's table entry states the rate (found by the hash of the file), "
                                          "so UVR6 as shipped feeds it 48 kHz too"),
        outputs=(("speech", "Speech"), ("music", "Music"), ("sfx", "Sfx"))),
    ParityCase(
        key="bandit_v2_cinematic_resampled", row=20, model_name="Bandit v2 / Cinematic-Bandit-Multi at its own 48 kHz", kind="Bandit v2", arch="mdxc",
        model="mv_bandit_v2/bandit_v2_multi.ckpt",
        model_sha256="f06fa94dd820a7090d683c367483f4eccf190b4936a2278f72947df28489f2f6",
        config="mv_bandit_v2/bandit_v2_multi_config.yaml", uvr6=dict(MDX23C_LIKE),
        fixture="real_4s.wav",
        reference=_msst("bandit_v2", uvr6_override={"inference": {"resample": True}},
                        note="the same MSST run; UVR6's config carries inference.resample: true (the Milestone 16 sample "
                             "rate capability), so UVR6 feeds the model 48 kHz as MSST does. The reference writes 48 kHz "
                             "and is resampled to 44.1 kHz with the same librosa soxr_hq call for the comparison"),
        outputs=(("speech", "Speech"), ("music", "Music"), ("sfx", "Sfx")),
        note="the opt in form of the 48 kHz capability on an established UVR5 model: not what UVR ships for it"),
    # ---------------------------------------------------------------- xlance MSR (MSRKit): Roformer .pth files
    _xlance("vox_mss", 19, "xlance MSR Vocals (vox_mss)", "BS-Roformer", "16ffd0f3ba42bc44e6d4a2d597a433b0c8ea4416b9bb77db6bbd89c3836534f6", (("vox", "Vocals"),)),
    _xlance("bass_mss", 19, "xlance MSR Bass (bass_mss)", "BS-Roformer", "c409465e3dccfd83fa34e6a807dbdae2f4f1db24f2f85a0fdc146b6fa828afff", (("bass", "Bass"),)),
    _xlance("drums_mss", 19, "xlance MSR Drums (drums_mss)", "BS-Roformer", "70c01700b7b8ea82555d170d6c3e3e3a1c370b3dedd449e987f5ad5041731171", (("drums", "Drums"),)),
    _xlance("drums_mss1", 19, "xlance MSR Drums 48 kHz (drums_mss1)", "BS-Roformer", "7d53b4d663212d748b1450ca9c9d97a13f8b95eeee1ac39cf986bc916f227314", (("drums", "Drums"),),
            note=". A 48 kHz model: the sample rate capability on both sides", rate=48000),
    _xlance("gtr_mss", 19, "xlance MSR Guitar (gtr_mss)", "BS-Roformer", "813a92bd210e1fc7412d658c777e3676b4991e33499437ea2f830d7b58af2684", (("gtr", "Guitar"),)),
    _xlance("denoise", 19, "xlance MSR Denoise (denoise)", "Mel-Band Roformer", "7d3865e30e37408644f489f9c3beb53d8b2300b29cba1c5d10c0a13fd412a922", (("denoise", "No Noise"),)),
    _xlance("dereverb", 19, "xlance MSR Dereverb (dereverb)", "Mel-Band Roformer", "fee9eed7723ee3c6ebd6285f1f4a701633fded3e462b2e0e8560f2167dd14fa1", (("dereverb", "No Reverb"),)),
    # ---------------------------------------------------------------- HTDemucs trained in MSST
    ParityCase(
        key="htdemucs_similarity_wesleyr36", row=4, model_name="HTDemucs Similarity Extractor (phantom center)", kind="HTDemucs (MSST)", arch="mdxc",
        model="mv_htdemucs/demucs_mid_side_wesleyr36.ckpt",
        model_sha256="b9970dca36a15c0d0cf3338d24592aa35469697dc3be4b07e9056f5d54b82185",
        config="mv_htdemucs/demucs_mid_side_wesleyr36_config.yaml", uvr6=dict(MDX23C_LIKE),
        reference=_msst("htdemucs", note="the original jarredou repository is gone (HTTP 401): the mvsepless mirror copy"),
        outputs=(("similarity", "Similarity"), ("difference", "Difference")), devices=("cpu", "cuda")),
    # ---------------------------------------------------------------- VR6
    ParityCase(
        key="vr6_phantom_center_41_l1", row=16, model_name="Phantom Center 41_l1 (VR6)", kind="VR6", arch="vr",
        model="mv_vr/vr6_phantom_center_41_l1.ckpt",
        model_sha256="3500378b1ce3805791c1e4aa6f555d0c984ea8c601fc8fa136f8c57f1665af05",
        uvr6={"vr_model_param": "1band_sr44100_hl1024", "primary_stem": "No Phantom Center", "vr_version": 6},
        reference=_vr6(2048, 1024, True), outputs=(("Instruments", "No Phantom Center"), ("Vocals", "Phantom Center")),
        max_abs=PCM16, tolerance_note="the entry point writes 16 bit PCM: one step of truncation", devices=("cpu", "cuda")),
    ParityCase(
        key="vr6_phantom_center_4096_iter113", row=17, model_name="Phantom Center 4096 iter 113 (VR6)", kind="VR6", arch="vr",
        model="mv_vr/vr6_phantom_center_4096_iter113.ckpt",
        model_sha256="a19ae68020cad7a5c0e0df0339646e013a84fb3d7338ca567e20cc25c37e0475",
        uvr6={"vr_model_param": "1band_sr44100_hl2048_nf4096", "primary_stem": "No Phantom Center", "vr_version": 6},
        reference=_vr6(4096, 2048, True), outputs=(("Instruments", "No Phantom Center"), ("Vocals", "Phantom Center")),
        max_abs=PCM16, tolerance_note="the entry point writes 16 bit PCM: one step of truncation"),
    ParityCase(
        key="vr6_phantom_center_4096_iter96", row=17, model_name="Phantom Center 4096 iter 96 (VR6)", kind="VR6", arch="vr",
        model="mv_vr/vr6_phantom_center_4096_iter96.ckpt",
        model_sha256="f1e06f455ba0656f7351edbe5eb49efb0d75405f0753901af283b4c99e318c9f",
        uvr6={"vr_model_param": "1band_sr44100_hl2048_nf4096", "primary_stem": "No Phantom Center", "vr_version": 6},
        reference=_vr6(4096, 2048, True), outputs=(("Instruments", "No Phantom Center"), ("Vocals", "Phantom Center")),
        max_abs=PCM16, tolerance_note="the entry point writes 16 bit PCM: one step of truncation"),
    ParityCase(
        key="vr6_baseline_tsurumeso", row=16, model_name="vocal-remover v6 baseline (tsurumeso)", kind="VR6", arch="vr",
        model="mv_vr/vr6_last_baseline_tsurumeso.ckpt",
        model_sha256="b5d129068077e3a5415d3f833ecca598a383bc406201df990d3f9fd23412710b",
        uvr6={"vr_model_param": "1band_sr44100_hl1024", "primary_stem": "Instrumental", "vr_version": 6},
        reference=_vr6(2048, 1024, False), outputs=(("Instruments", "Instrumental"), ("Vocals", "Vocals")),
        max_abs=PCM16, tolerance_note="the entry point writes 16 bit PCM: one step of truncation", devices=("cpu", "cuda"),
        note="a magnitude model (not complex), the author's own release weights"),
    ParityCase(
        key="vr6_bass_drypaint", row=16, model_name="VR6 Bass (drypaint)", kind="VR6", arch="vr",
        model="mv_vr/vr6_bass_drypaint.ckpt",
        model_sha256="570ee22ec51058ed8ec8a873a775041bcd603bc99a2736c43c32fc04b7c81125",
        uvr6={"vr_model_param": "1band_sr44100_hl1024", "primary_stem": "Bass", "vr_version": 6},
        reference=_vr6(2048, 1024, True), outputs=(("Instruments", "Bass"), ("Vocals", "No Bass")),
        max_abs=PCM16, tolerance_note="the entry point writes 16 bit PCM: one step of truncation"),
    ParityCase(
        key="vr6_soprano_drypaint", row=16, model_name="VR6 Soprano (drypaint)", kind="VR6", arch="vr",
        model="mv_vr/vr6_soprano_drypaint.ckpt",
        model_sha256="cec2358c3d61cd4fc4551a52826670d7e53647b36633bf4b9614db0d36a741b8",
        uvr6={"vr_model_param": "1band_sr44100_hl1024", "primary_stem": "Soprano", "vr_version": 6},
        reference=_vr6(2048, 1024, True), outputs=(("Instruments", "Soprano"), ("Vocals", "No Soprano")),
        max_abs=PCM16, tolerance_note="the entry point writes 16 bit PCM: one step of truncation"),
    # ---------------------------------------------------------------- VR6 never seen before: through the installer
    ParityCase(
        key="vr6_unseen_phantom_41_l1", row=16, model_name="Phantom Center 41_l1 (VR6), nudged copy via Install Model", kind="VR6", arch="vr",
        model="mv_vr/vr6_phantom_center_41_l1.ckpt",
        model_sha256="3500378b1ce3805791c1e4aa6f555d0c984ea8c601fc8fa136f8c57f1665af05",
        uvr6={"primary_stem": "No Phantom Center", "vr_version": 6}, prepare="perturb", install="installer",
        reference=_vr6(2048, 1024, True), outputs=(("Instruments", "No Phantom Center"), ("Vocals", "Phantom Center")),
        max_abs=PCM16, tolerance_note="the entry point writes 16 bit PCM: one step of truncation",
        note="a copy with one weight nudged: no hash entry, so the installer's own reading of the file decides everything"),
    ParityCase(
        key="vr6_unseen_phantom_4096", row=17, model_name="Phantom Center 4096 iter 113 (VR6), nudged copy via Install Model", kind="VR6", arch="vr",
        model="mv_vr/vr6_phantom_center_4096_iter113.ckpt",
        model_sha256="a19ae68020cad7a5c0e0df0339646e013a84fb3d7338ca567e20cc25c37e0475",
        uvr6={"primary_stem": "No Phantom Center", "vr_version": 6}, prepare="perturb", install="installer",
        reference=_vr6(4096, 2048, True), outputs=(("Instruments", "No Phantom Center"), ("Vocals", "Phantom Center")),
        max_abs=PCM16, tolerance_note="the entry point writes 16 bit PCM: one step of truncation",
        note="a 4096 window: the installer reads it from the weights, the hop defaults to half of it"),
    ParityCase(
        key="vr6_unseen_baseline", row=16, model_name="vocal-remover v6 baseline, nudged copy via Install Model", kind="VR6", arch="vr",
        model="mv_vr/vr6_last_baseline_tsurumeso.ckpt",
        model_sha256="b5d129068077e3a5415d3f833ecca598a383bc406201df990d3f9fd23412710b",
        uvr6={"primary_stem": "Instrumental", "vr_version": 6}, prepare="perturb", install="installer",
        reference=_vr6(2048, 1024, False), outputs=(("Instruments", "Instrumental"), ("Vocals", "Vocals")),
        max_abs=PCM16, tolerance_note="the entry point writes 16 bit PCM: one step of truncation",
        note="a magnitude model through the installer"),
    ParityCase(
        key="vr6_unseen_bass_drypaint", row=16, model_name="VR6 Bass (drypaint), nudged copy via Install Model", kind="VR6", arch="vr",
        model="mv_vr/vr6_bass_drypaint.ckpt",
        model_sha256="570ee22ec51058ed8ec8a873a775041bcd603bc99a2736c43c32fc04b7c81125",
        uvr6={"primary_stem": "Bass", "vr_version": 6}, prepare="perturb", install="installer",
        reference=_vr6(2048, 1024, True), outputs=(("Instruments", "Bass"), ("Vocals", "No Bass")),
        max_abs=PCM16, tolerance_note="the entry point writes 16 bit PCM: one step of truncation"),
    # ---------------------------------------------------------------- classic MDX-Net (UVR5 is the reference)
    # ---------------------------------------------------------------- UniverSR
    _universr("pitbull_16k", "pitbull", "real_10s_mono_16k.wav", seed=0, steps=4, method="midpoint", guidance=1.5),
    _universr("pitbull_24k_rk4", "pitbull", "real_10s_mono_24k.wav", seed=0, steps=6, method="rk4", guidance=1.5),
    _universr("pitbull_24k_euler", "pitbull", "real_10s_mono_24k.wav", seed=3, steps=8, method="euler", guidance=0.0),
    _universr("audio_16k", "audio", "real_10s_mono_16k.wav", seed=0, steps=4, method="midpoint", guidance=1.5),
    _universr("speech_16k", "speech", "real_10s_mono_16k.wav", seed=1, steps=2, method="midpoint", guidance=1.5),
    # ---------------------------------------------------------------- historical denoiser
    _hist_denoiser("mono", "real_9953ms_mono_22k.wav", "A mono file at the model's rate."),
    _hist_denoiser("stereo", "real_9953ms_22k.wav", "A stereo file: both sides average the channels to mono first, UVR6 writes "
                   "the result on both channels (channel 0 compared)."),
    # ---------------------------------------------------------------- MedleyVox
    _medleyvox("Whole file", ola=False),
    _medleyvox("Chunked", ola=True),
    # ---------------------------------------------------------------- AudioSR
    _audiosr("basic"),
    _audiosr("speech"),
    _audiosr("basic", chunked=True),
    ParityCase(
        key="mdx_reverb_hq_foxjoy", row=10, model_name="MDX Reverb HQ by FoxJoy", kind="MDX-Net", arch="mdx",
        model="foxjoy_reverb_hq/Reverb_HQ_By_FoxJoy.onnx",
        model_sha256="233bb5c6aaa365e568659a0a81211746fa881f8f47f82d9e864fce1f7692db80",
        uvr6={"primary_stem": "Reverb", "compensate": 1.035, "mdx_dim_f_set": 3072, "mdx_dim_t_set": 9, "mdx_n_fft_scale_set": 6144},
        reference=Reference(kind="uvr5", repo=UVR5_REPO, revision=UVR5_REVISION,
                            note="UVR5's SeperateMDX run through tests/uvr5_reference/harness.py at 32 bit float"),
        outputs=(("Reverb", "Reverb"), ("No Reverb", "No Reverb")), devices=("cpu", "cuda")),
    # ---------------------------------------------------------------- SubRoformer (48 kHz, 4 stems)
    # The author publishes safetensors files. MSST reads torch files only, so both sides run a
    # .ckpt holding the same tensors (written with the safetensors package in the reference
    # environment). UVR6 reads the published safetensors files themselves to the same tensors.
    ParityCase(
        key="sub_roformer_base_4stem", row=33, model_name="SubRoformer Base 4 Stem (ArchiMickey)", kind="SubRoformer", arch="mdxc",
        model="sub_roformer/subroformer_base_4stem_1400000_ema.ckpt",
        model_sha256="eba59d2b0ef7987db37670339e02cb86763874d54af11f84ac455c541d8f33e2",
        config="sub_roformer/sbroformer_base_4stem.yaml",
        config_sha256="f0523d18524f97d71071a33097d186b25becb5ddf87ebc11c1fa27135db6bc57",
        uvr6_config="uvr6/data/mdx_c_configs/sub_roformer_base_4stem.yaml",
        reference=_msst_new("sub_roformer", note="48 kHz: the reference's stems are brought to 44.1 kHz with the same resampler"),
        outputs=(("vocals", "Vocals"), ("bass", "Bass"), ("drums", "Drums"), ("other", "Other")), devices=("cpu", "cuda")),
    ParityCase(
        key="sub_roformer_base_4stem_finetuned", row=33, model_name="SubRoformer Base 4 Stem Finetuned (ArchiMickey)", kind="SubRoformer",
        arch="mdxc", model="sub_roformer/subroformer_base_4stem_1400000_ema_perceptual_finetuned_200000.ckpt",
        model_sha256="90fd8448248799496387432cd3147044ddd5143ccb51c4cf583852eb8a49a0f3",
        config="sub_roformer/sbroformer_base_4stem_silu.yaml",
        config_sha256="e8bb0c9b0327e3f30452bc5038b7b5392a6ff7336deb737be91092cc5463505d",
        uvr6_config="uvr6/data/mdx_c_configs/sub_roformer_base_4stem_silu.yaml",
        reference=_msst_new("sub_roformer", note="48 kHz: the reference's stems are brought to 44.1 kHz with the same resampler"),
        outputs=(("vocals", "Vocals"), ("bass", "Bass"), ("drums", "Drums"), ("other", "Other")), devices=("cpu", "cuda")),
    # ---------------------------------------------------------------- DeFormer (12 stems)
    _deformer("s"),
    _deformer("m"),
    _deformer("paper"),
    _deformer("paper_adv"),
    # ---------------------------------------------------------------- Dynamic Band Splitting (the DnR model, mono)
    # No MSST yaml exists for the published model: the yaml UVR6 bundles (written from the author's
    # config.json, key for key) is the config of both sides. One chunk per pass on both sides: with
    # several per pass the GPU sums in another order, and the near silent Speech stem of a music
    # fixture then reads 44 dB where one per pass reads 75 dB.
    ParityCase(
        key="dbs_bsrnn_dnr_mono", row=34, model_name="DBS-BSRNN DnR (JusperLee)", kind="DBS-BSRNN", arch="mdxc",
        model="dbs_bsrnn_dnr/dbs_bsrnn_dnr.ckpt",
        model_sha256="7642f4c7903c77b491f67267837e583c4657392a96502b0f9248cac9954f1f89",
        config="../UVR6_CLAUDE/UVR6/uvr6/data/mdx_c_configs/dbs_bsrnn_dnr.yaml",
        uvr6_config="uvr6/data/mdx_c_configs/dbs_bsrnn_dnr.yaml", uvr6={"performance_profile": "Custom"},
        fixture="real_10s_mono.wav", reference=_msst_new("dbs_bsrnn", config_override={}),
        outputs=(("Music", "Music"), ("Effects", "Effects"), ("Speech", "Speech")), devices=("cpu", "cuda"),
        note="the author's order of outputs is music, sfx, speech (the model card)"),
    ParityCase(
        key="dbs_bsrnn_dnr_stereo", row=34, model_name="DBS-BSRNN DnR (JusperLee), each channel of a stereo file", kind="DBS-BSRNN",
        arch="mdxc", model="dbs_bsrnn_dnr/dbs_bsrnn_dnr.ckpt",
        model_sha256="7642f4c7903c77b491f67267837e583c4657392a96502b0f9248cac9954f1f89",
        config="../UVR6_CLAUDE/UVR6/uvr6/data/mdx_c_configs/dbs_bsrnn_dnr.yaml",
        uvr6_config="uvr6/data/mdx_c_configs/dbs_bsrnn_dnr.yaml", uvr6={"performance_profile": "Custom"},
        fixture="real_10s.wav", reference=_msst_new("dbs_bsrnn", config_override={}, split_channels=True),
        outputs=(("Music", "Music"), ("Effects", "Effects"), ("Speech", "Speech")), devices=("cpu", "cuda")),
)

CASES_BY_KEY = {case.key: case for case in CASES}


def cases_for(keys=None):
    if not keys:
        return list(CASES)
    missing = [k for k in keys if k not in CASES_BY_KEY]
    if missing:
        raise KeyError(f"unknown parity cases: {missing}")
    return [CASES_BY_KEY[k] for k in keys]
