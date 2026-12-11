"""MuScriptor music to MIDI transcription: the published package's ``TranscriptionModel`` around
UVR's audio (network and decoding in ``uvr6.archs.muscriptor``, MIT License, Kyutai x Mirelo).

The package mixes the audio to mono, resamples it to 16 kHz with its own sinc resampler, cuts it
into 5 second chunks (the last one padded with silence), and lets the language model write each
chunk's MT3 tokens greedily, conditioned on the chunk's log mel spectrogram. With prelude forcing
(the package's default, batch size 1) every chunk after the first starts with a forced tie
section: the notes the previous chunk left sounding, so the model cannot restate them with other
instruments. The tokens decode into note starts and ends, and the notes go through the package's
clean up (``validate_notes``, ``trim_overlapping_notes``). ``transcribe`` does exactly that and
returns the cleaned notes.

What differs from the package, none of which changes a token:
* each chunk's condition is built when its turn comes, not all of them up front, so memory does
  not grow with the length of the song
* float32 everywhere (the package turns half precision autocast on for CUDA), with an
  ``autocast`` switch on the loader
* Stop is answered inside a decode step (a check before every transformer layer) and progress
  is reported once per chunk
* the model file's architecture is read from its tensors (``detect_config``), no config.json
* no tempo detection: ``notes_to_midi_bytes`` writes at the tempo it is given

Nothing here catches an out of memory error: it reaches the caller as torch raised it.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from uvr6.archs import muscriptor as M
from uvr6.archs.muscriptor import midi_writer
from uvr6.archs.muscriptor.resample import resample_frac
from uvr6.inference.checkpoint import is_safetensors_file, load_checkpoint, load_safetensors

SAMPLE_RATE = M.SAMPLE_RATE
SEGMENT_DURATION = M.SEGMENT_DURATION
# The most tokens one chunk may take (the package's value). Read when a run starts.
MAX_GEN_LEN = 2000
DEFAULT_BPM = midi_writer.DEFAULT_BPM

# The published sizes. Every one of them has 64 dimensions per head, which is the rule used for
# a dim that is not in the table.
HEADS_BY_DIM = {768: 12, 1024: 16, 1536: 24}
DIM_PER_HEAD = 64

NOT_A_MODEL = "This file is not a MuScriptor model."

_EMB = "emb.weight"
_HEAD = "linear.weight"
_MEL = "condition_provider.conditioners.self_wav.output_proj.weight"
_LAYER = "transformer.layers.{}.self_attn.in_proj_weight"

Note = M.Note


# --- the model file -------------------------------------------------------------------------------------

def detect_config(state_dict) -> dict:
    """The architecture of a MuScriptor model file, read from the shapes of its tensors:
    ``{"dim", "num_heads", "num_layers", "card"}``. Raises ValueError with a plain message when
    the tensors are not a MuScriptor model's."""
    if not isinstance(state_dict, dict):
        raise ValueError(NOT_A_MODEL)
    try:
        state_dict = M.remap_single_codebook_keys(state_dict)
    except (ValueError, AttributeError, TypeError) as e:
        raise ValueError(NOT_A_MODEL) from e

    def shape(name):
        tensor = state_dict.get(name)
        return tuple(tensor.shape) if isinstance(tensor, torch.Tensor) else None

    emb, head, mel = shape(_EMB), shape(_HEAD), shape(_MEL)
    if emb is None or head is None or mel is None or len(emb) != 2 or len(head) != 2 or len(mel) != 2:
        raise ValueError(NOT_A_MODEL)
    dim = emb[1]
    card = emb[0] - 1
    num_layers = 0
    while shape(_LAYER.format(num_layers)) == (3 * dim, dim):
        num_layers += 1
    if (num_layers < 1 or shape(_LAYER.format(num_layers)) is not None or head != (card, dim) or mel[0] != dim
            or card < M.VOCAB_SIZE or dim < 2 or dim % 2):
        raise ValueError(NOT_A_MODEL)
    num_heads = HEADS_BY_DIM.get(dim)
    if num_heads is None:
        num_heads = max(1, dim // DIM_PER_HEAD)
        if dim % num_heads:
            raise ValueError(NOT_A_MODEL)
    return {"dim": int(dim), "num_heads": int(num_heads), "num_layers": int(num_layers), "card": int(card)}


class MuScriptorModel:
    """A loaded model: the network (``net``, in eval mode on ``device``), its tokenizer and the
    tables that name the instruments."""

    def __init__(self, net: M.LMModel, tokenizer: M.MT3Tokenizer, device: torch.device, config: dict):
        self.net = net
        self.tokenizer = tokenizer
        self.device = device
        self.config = dict(config)
        # "" while the model runs on the device it was asked for. Otherwise why it runs on the CPU
        # (set by load_muscriptor_model_checked).
        self.fallback_reason = ""
        # What the last device_check measured.
        self.check_info: dict = {}
        group_map = tokenizer.group_program_map
        # The decoded program is always the first program of its group.
        self._program_for_name = {
            name: group_map[gid][0]
            for name, gid in M.MT3_FULL_PLUS_GROUP_NAMES.items()
            if gid in group_map and group_map[gid]
        }
        # "drums" is left out: its group number in the table is the first leftover program (a pitched
        # one), and a note on that program would be written as a drum hit. Real drum hits never come
        # through this table (the decoder names them itself, and DRUM_PROGRAM is answered below).
        self._name_for_program = {program: name for name, program in self._program_for_name.items() if name != "drums"}

    # --- the application's model cache -----------------------------------------------------------
    # The network cannot be parked in host memory: the conditioners keep the device they were built
    # on in plain attributes, so a move would leave them sending inputs to the old device. The
    # cache is therefore told a size no budget holds, which makes it let the model go at eviction
    # (never "parked" while it still sits on the card), and ``unload`` gives the weights back.
    NEVER_PARKED_BYTES = 1 << 62

    def resident_bytes(self) -> int:
        return self.NEVER_PARKED_BYTES

    def unload(self) -> None:
        self.net = None

    def instrument_for_program(self, program: int) -> str:
        if program == M.DRUM_PROGRAM:
            return "drums"
        return self._name_for_program.get(program, f"program_{program}")

    def program_for_instrument(self, instrument: str) -> int:
        if instrument in self._program_for_name:
            return self._program_for_name[instrument]
        if instrument.startswith("program_"):
            return int(instrument[len("program_"):])
        raise ValueError(f"Unknown instrument name: {instrument!r}")


def _read_state(path) -> dict:
    if is_safetensors_file(path):
        state = load_safetensors(path, map_location="cpu")
    else:
        state = load_checkpoint(path, map_location="cpu")
        if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
            state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(NOT_A_MODEL)
    return state


def load_muscriptor_model(path, device, *, autocast: bool = False) -> MuScriptorModel:
    """Load a MuScriptor model file (the published model.safetensors of any size) onto ``device``,
    in float32 and in eval mode. ``autocast`` turns on the package's half precision autocast on
    CUDA. It is off by default: UVR computes in float32."""
    device = torch.device(device)
    state = _read_state(path)
    config = detect_config(state)
    state = M.remap_single_codebook_keys(state)
    # float32 whatever the file holds
    state = {k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v) for k, v in state.items()}
    net = M.build_model(config["dim"], config["num_heads"], config["num_layers"], config["card"], device,
                        autocast=autocast)
    net.eval()
    try:
        net.load_state_dict(state, strict=True)
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            raise
        raise ValueError(NOT_A_MODEL) from e
    del state
    net.to(device)
    return MuScriptorModel(net, M.build_tokenizer(), device, config)


# --- instruments ----------------------------------------------------------------------------------------

_PIANO = ("acoustic_piano", "electric_piano")
_GUITAR = ("acoustic_guitar", "clean_electric_guitar", "distorted_electric_guitar")
_BASS = ("acoustic_bass", "electric_bass")
_VOICE = ("voice",)
_DRUMS = ("drums",)


def instrument_names() -> list[str]:
    """The MuScriptor instrument group names, in the model's order. These are the names
    ``transcribe(instruments=...)`` takes and the names notes carry."""
    return list(M.MT3_FULL_PLUS_GROUP_NAMES)


def instrument_label(name: str) -> str:
    """A group name as shown to a person: "electric_bass" reads "electric bass"."""
    return str(name).replace("_", " ")


def stem_instruments(stem_name: str) -> list[str] | None:
    """The instrument groups a separated stem may contain: "vocals", "drums", "bass", "guitar",
    "piano", and "other" (everything except drums, bass and voice). Case does not matter. None for
    an unknown stem name, which means no constraint."""
    key = str(stem_name or "").strip().lower()
    table = {"vocals": _VOICE, "drums": _DRUMS, "bass": _BASS, "guitar": _GUITAR, "piano": _PIANO}
    if key in table:
        return list(table[key])
    if key == "other":
        left_out = set(_DRUMS + _BASS + _VOICE)
        return [name for name in instrument_names() if name not in left_out]
    return None


def choice_instruments(choice: str) -> list[str] | None:
    """The instrument groups of the tool's Instruments choice: "Piano", "Guitar", "Bass", "Drums"
    or "Vocals". "All Instruments" and any unknown value give None, which means no constraint."""
    table = {"Piano": _PIANO, "Guitar": _GUITAR, "Bass": _BASS, "Drums": _DRUMS, "Vocals": _VOICE}
    names = table.get(str(choice or "").strip())
    return list(names) if names is not None else None


# --- transcription --------------------------------------------------------------------------------------

def prepare_audio(audio, rate) -> torch.Tensor:
    """Audio as the package's ``_load_wav`` prepares it: mono float32 at 16 kHz, shape [1, T], on
    the CPU. ``audio`` is a numpy array shaped (frames, channels) or (frames,), or a torch tensor
    shaped (channels, frames) or (frames,)."""
    if isinstance(audio, torch.Tensor):
        wav = audio.detach().to("cpu").float()
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
    else:
        array = np.asarray(audio)
        if array.ndim == 1:
            array = array[:, None]
        if array.ndim != 2:
            raise ValueError("The audio must be shaped (frames,) or (frames, channels).")
        wav = torch.from_numpy(np.ascontiguousarray(array.T)).float()
    if wav.dim() != 2:
        raise ValueError("The audio must be shaped (frames,) or (frames, channels).")
    if wav.shape[0] == 0 or wav.shape[-1] == 0:
        return torch.zeros(1, 0)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    rate = int(round(float(rate)))
    if rate <= 0:
        raise ValueError("The sample rate of the audio must be above zero.")
    if rate != SAMPLE_RATE:
        wav = resample_frac(wav, rate, SAMPLE_RATE)
    if not bool(torch.isfinite(wav).all()):
        wav = torch.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0)
    return wav


def _build_conditions(model: MuScriptorModel, chunk: torch.Tensor, instrument_group: str | None) -> list:
    """A single element list of ConditioningAttributes for one 5 second chunk ([1, T] on the device)."""
    T = chunk.shape[-1]
    wav_cond = M.WavCondition(
        wav=chunk.unsqueeze(0),  # [1, 1, T]
        length=torch.tensor([T], device=model.device),
        sample_rate=[SAMPLE_RATE],
        path=[None],
        seek_time=[0.0],
    )
    return [
        M.ConditioningAttributes(
            wav={"self_wav": wav_cond},
            text={
                "instrument_group": instrument_group,
                # Always unconditional on the dataset: the null class.
                "dataset_name": None,
            },
        )
    ]


def token_stream(model: MuScriptorModel, wav: torch.Tensor, *, instruments=None, cancel=None, max_gen_len: int | None = None):
    """The package's ``_generate_token_stream`` for batch size 1 with prelude forcing: for every
    chunk of ``wav`` ([1, T] at 16 kHz) a ``ChunkBoundary``, the chunk's tokens (forced tie
    section included, EOS left out) and a ``ProgressEvent``. Each chunk's condition is built when
    the chunk's turn comes."""
    tokenizer = model.tokenizer
    net = model.net
    check = cancel.check if cancel is not None else None
    max_gen_len = MAX_GEN_LEN if max_gen_len is None else int(max_gen_len)

    instrument_group = M.instrument_group_from_names(instruments) if instruments else None
    forbidden_tokens = None
    if instruments:
        forbidden_tokens = torch.tensor(tokenizer.forbidden_token_ids(instruments), device=model.device,
                                        dtype=torch.long)

    total_samples = wav.shape[-1]
    segment_samples = int(SEGMENT_DURATION * SAMPLE_RATE)
    num_chunks = math.ceil(total_samples / segment_samples)
    eos_id = tokenizer.eos_id
    tracker = M.OpenNoteTracker(tokenizer._vocab, tokenizer.frame_rate)

    for index in range(num_chunks):
        if check is not None:
            check()
        seek_time = index * SEGMENT_DURATION
        next_seek_time = (index + 1) * SEGMENT_DURATION if index + 1 < num_chunks else None
        boundary = M.ChunkBoundary(seek_time, next_seek_time)
        # Feed the boundary first: it settles the tracker (a previous chunk that never emitted
        # its tie token drops all open notes) so open_keys() is exactly the decoder's view.
        tracker.feed(boundary)
        prompt = None
        if index > 0:
            prompt = torch.tensor([tokenizer.tie_section_token_ids(tracker.open_keys())], device=model.device,
                                  dtype=torch.long)
        yield boundary

        start = index * segment_samples
        chunk = wav[:, start:start + segment_samples]
        if chunk.shape[-1] < segment_samples:
            chunk = F.pad(chunk, (0, segment_samples - chunk.shape[-1]))
        conditions = _build_conditions(model, chunk.to(model.device), instrument_group)
        del chunk

        done = False
        steps = net.generate(
            prompt=prompt,
            conditions=conditions,
            max_gen_len=max_gen_len,
            cfg_coef=1.0,
            early_stop_on_token=eos_id,
            forbidden_tokens=forbidden_tokens,
            check=check,
        )
        try:
            for step in steps:
                if check is not None:
                    check()
                if done:
                    continue
                token = step.tolist()[0]
                if token == eos_id:
                    done = True
                else:
                    tracker.feed(token)
                    yield token
        finally:
            steps.close()
            del steps, conditions
        # A chunk that never emitted EOS within max_gen_len is kept as it is, as the package
        # does by default.
        yield M.ProgressEvent(completed=index + 1, total=num_chunks)


def transcribe(model: MuScriptorModel, audio, rate, *, instruments=None, cancel=None, progress=None) -> list:
    """Transcribe audio into notes.

    ``audio``: a numpy float32 array shaped (frames, channels) or (frames,), at any ``rate``.
    ``instruments``: MuScriptor group names (``instrument_names()``). When given, it is a hard
    constraint: no other instrument can appear in the result. None lets the model write whatever
    it hears.
    ``cancel``: an object whose ``check()`` raises to stop (``CancelToken``). It is called before
    every chunk, at every decode step and before every transformer layer.
    ``progress``: called with a number from 0.0 to 1.0, once per 5 second chunk.

    Returns the cleaned notes (``Note``: ``is_drum``, ``program``, ``onset`` and ``offset`` in
    seconds, ``pitch``, ``instrument``), sorted by onset. Empty or silent audio gives an empty or
    short list, never an error.
    """
    if instruments is not None:
        instruments = list(instruments)
    if cancel is not None:
        cancel.check()
    wav = prepare_audio(audio, rate)
    if cancel is not None:
        cancel.check()
    reported = None

    notes: list = []
    open_notes: dict = {}
    tokenizer = model.tokenizer
    stream = token_stream(model, wav, instruments=instruments, cancel=cancel)
    events = M.decode_model_tokens(stream, tokenizer._vocab, model.instrument_for_program,
                                   frame_rate=tokenizer.frame_rate)
    try:
        for event in events:
            if isinstance(event, M.ProgressEvent):
                if progress is not None and event.total:
                    reported = min(1.0, event.completed / event.total)
                    progress(reported)
            elif isinstance(event, M.NoteStartEvent):
                is_drum = event.instrument == "drums"
                program = M.DRUM_PROGRAM if is_drum else model.program_for_instrument(event.instrument)
                open_notes[event.index] = M.Note(
                    is_drum=is_drum,
                    program=program,
                    onset=event.start_time,
                    offset=event.start_time,  # set when the note ends
                    pitch=event.pitch,
                    instrument=event.instrument,
                )
            else:  # NoteEndEvent
                note = open_notes.pop(event.start_event_index)
                note.offset = event.end_time
                notes.append(note)
    finally:
        events.close()
        stream.close()

    # The package's clean up pass.
    notes = M.validate_notes(notes, fix=True)
    notes = M.trim_overlapping_notes(notes, sort=True)
    if progress is not None and reported != 1.0:
        progress(1.0)  # audio without a single chunk
    return notes


# --- the device self test -------------------------------------------------------------------------------

# How many greedy decode steps the self test compares, after the chunk's first step (which runs
# the mel condition and the whole 5 second prefix through every layer).
CHECK_STEPS = 24
# The largest difference a logit may show between the device and the CPU. Float32 on another
# device rounds differently, and through 24 to 48 layers that reaches about 0.001 on logits that
# span tens. A device that computes something else is
# off by whole units. 0.05 sits well clear of both.
CHECK_TOLERANCE = 0.05

DIFFERENT_RESULTS = "the graphics card gave different results than the CPU"
NOT_NUMBERS = "the graphics card gave results that are not numbers"
COULD_NOT_RUN = "the graphics card could not run the model"


def check_signal() -> np.ndarray:
    """The fixed 5 second signal of the self test: a few decaying notes over quiet noise, mono
    float32 at 16 kHz, the same on every machine (numpy only, no file)."""
    rng = np.random.default_rng(20261210)
    count = int(SEGMENT_DURATION * SAMPLE_RATE)
    t = np.arange(count, dtype=np.float64) / SAMPLE_RATE
    signal = 0.002 * rng.standard_normal(count)
    for start, pitch in ((0.25, 48), (0.25, 60), (1.0, 64), (1.75, 67), (2.5, 72), (3.25, 55), (4.0, 60)):
        frequency = 440.0 * 2.0 ** ((pitch - 69) / 12.0)
        age = np.clip(t - start, 0.0, None)
        note = np.sin(2 * np.pi * frequency * age) + 0.4 * np.sin(4 * np.pi * frequency * age)
        signal += 0.12 * note * np.exp(-3.0 * age) * (t >= start)
    return signal.astype(np.float32)


def _is_out_of_memory(error: BaseException) -> bool:
    """Out of memory in every spelling the application knows (cuBLAS and cuDNN allocation failures,
    the host allocator, DirectML and ROCm), not only the words "out of memory"."""
    if isinstance(error, MemoryError):
        return True
    from uvr6.inference.performance import is_oom_error

    if is_oom_error(error):
        return True
    kinds = tuple(k for k in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None))
                  if isinstance(k, type))
    return (bool(kinds) and isinstance(error, kinds)) or "out of memory" in str(error).lower()


def _passes_through(error: BaseException) -> bool:
    """Stop and out of memory are never turned into a reason: the caller handles them."""
    from uvr6.inference.progress import CancelledError

    return isinstance(error, CancelledError) or _is_out_of_memory(error)


def _first_line(error: BaseException) -> str:
    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    text = lines[0] if lines else type(error).__name__
    return text if len(text) <= 200 else text[:197] + "..."


def _check_pass(net: M.LMModel, device, signal: torch.Tensor, steps: int, forced: list | None = None, check=None):
    """One short pass of the network on its device: the mel condition of the fixed signal, the
    chunk's first step and ``steps`` more greedy steps. Returns the tokens and, per step, the
    logits (on the CPU). With ``forced`` the pass follows those tokens and not its own, so two
    devices can be compared step by step."""
    device = torch.device(device)
    conditions = [
        M.ConditioningAttributes(
            wav={"self_wav": M.WavCondition(
                wav=signal.to(device).reshape(1, 1, -1),
                length=torch.tensor([signal.shape[-1]], device=device),
                sample_rate=[SAMPLE_RATE], path=[None], seek_time=[0.0])},
            text={"instrument_group": None, "dataset_name": None},
        )
    ]
    tokens: list = []
    logits_seen: list = []
    with M.lm.grad_free(device):
        prepared = net.condition_provider.tokenize(conditions)
        cfg_conditions = net.condition_provider(prepared)
        prepend_length = sum(cond.shape[1] for cond, _ in cfg_conditions.values())
        total = steps + 1
        state = M.lm.init_states(net, batch_size=1, sequence_length=prepend_length + total)
        sequence = torch.full((1, total + 1), net.ungenerated_token_id, device=device, dtype=torch.long)
        sequence[:, 0] = net.initial_token_id
        with net.autocast:
            for offset in range(total):
                if check is not None:
                    check()
                first = offset == 0
                input_ = sequence[:, :1] if first else sequence[:, offset:offset + 1]
                logits = net._compute_logits(input_, cfg_conditions, state, first_step=first, cfg_coef=1.0, check=check)
                M.lm.increment_steps(net.transformer, state, increment=1 + (prepend_length if first else 0))
                row = logits[0].detach().to("cpu", torch.float32)
                token = int(forced[offset]) if forced is not None else int(torch.argmax(row))
                sequence[:, offset + 1] = token
                tokens.append(token)
                logits_seen.append(row)
    return tokens, logits_seen


def _compare_passes(device_tokens: list, device_logits: list, cpu_logits: list, tolerance: float) -> tuple:
    """("" or the reason, the largest logit difference, how many steps chose another token)."""
    worst = 0.0
    other_tokens = 0
    reason = ""
    for token, got, expected in zip(device_tokens, device_logits, cpu_logits):
        finite = torch.isfinite(expected)
        if got.shape != expected.shape or not bool(torch.isfinite(got[finite]).all()):
            return NOT_NUMBERS, float("inf"), other_tokens
        difference = float((got[finite] - expected[finite]).abs().max()) if bool(finite.any()) else 0.0
        worst = max(worst, difference)
        cpu_token = int(torch.argmax(expected))
        if cpu_token != token:
            other_tokens += 1
            # Another token is a fault unless the CPU itself holds the two within the tolerance:
            # a tie that rounding alone decides.
            if float(expected[cpu_token] - expected[token]) > 2 * tolerance:
                reason = DIFFERENT_RESULTS
        if difference > tolerance:
            reason = DIFFERENT_RESULTS
    return reason, worst, other_tokens


def needs_device_check(device) -> bool:
    """Whether a model on ``device`` is checked against the CPU before it is used: every device
    except the CPU and an NVIDIA card through CUDA (DirectML, AMD ROCm, Apple MPS, anything else)."""
    kind = torch.device(device).type
    if kind == "cpu":
        return False
    if kind == "cuda":
        return getattr(torch.version, "hip", None) is not None      # torch's ROCm build reports cuda
    return True


def device_check(model: MuScriptorModel, *, cancel=None) -> str:
    """Whether the model's device computes what the CPU computes: one short fixed pass (the mel
    condition of a fixed 5 second signal, the chunk's first step and CHECK_STEPS decode steps) on
    the device, and the same pass on a CPU copy of the network that is freed straight after (made
    from the loaded weights, the file is not read again).

    Returns "" when the device agrees with the CPU: every logit within CHECK_TOLERANCE and the
    same tokens. Otherwise one plain sentence fragment that says what failed. Never raises, except
    Stop (CancelledError) and out of memory, which pass through unchanged. A model on the CPU
    returns "" at once. What was measured is left in ``model.check_info``.
    """
    import time

    model.check_info = {}
    if model.device.type == "cpu":
        return ""
    check = cancel.check if cancel is not None else None
    started = time.perf_counter()
    cpu_net = None
    try:
        signal = torch.from_numpy(check_signal()).reshape(1, -1)
        device_tokens, device_logits = _check_pass(model.net, model.device, signal, CHECK_STEPS, check=check)
        device_seconds = time.perf_counter() - started
        config = model.config
        cpu_net = M.build_model(config["dim"], config["num_heads"], config["num_layers"], config["card"], "cpu")
        cpu_net.eval()
        cpu_net.load_state_dict({k: v.to("cpu", torch.float32) if v.is_floating_point() else v.to("cpu")
                                 for k, v in model.net.state_dict().items()}, strict=True)
        _, cpu_logits = _check_pass(cpu_net, "cpu", signal, CHECK_STEPS, forced=device_tokens, check=check)
        reason, worst, other_tokens = _compare_passes(device_tokens, device_logits, cpu_logits, CHECK_TOLERANCE)
        model.check_info = {"seconds": time.perf_counter() - started, "device_seconds": device_seconds,
                            "largest_logit_difference": worst, "other_tokens": other_tokens,
                            "steps": CHECK_STEPS + 1, "tokens": device_tokens}
        return reason
    except Exception as e:  # noqa: BLE001 (any failure of the device is a reason to use the CPU)
        if _passes_through(e):
            raise
        model.check_info = {"seconds": time.perf_counter() - started, "error": f"{type(e).__name__}: {_first_line(e)}"}
        return f"{COULD_NOT_RUN} ({_first_line(e)})"
    finally:
        del cpu_net


def load_muscriptor_model_checked(path, device, *, autocast: bool = False, cancel=None) -> MuScriptorModel:
    """``load_muscriptor_model`` for any device: a model on a device other than the CPU or an
    NVIDIA card (DirectML, AMD ROCm, Apple MPS, anything unknown) is checked against the CPU
    first (``device_check``). When the device cannot load or run the model, or computes something
    else, the model is loaded on the CPU and its ``fallback_reason`` says why (one plain sentence
    fragment, "" when the model runs where it was asked to). ``model.device`` is where it runs.

    A file that is not a MuScriptor model, Stop and out of memory are raised as they are.
    """
    device = torch.device(device)
    if not needs_device_check(device):
        return load_muscriptor_model(path, device, autocast=autocast)
    model = None
    try:
        model = load_muscriptor_model(path, device, autocast=autocast)
        reason = device_check(model, cancel=cancel)
    except Exception as e:  # noqa: BLE001 (a device that cannot even hold the model: the CPU, with the reason)
        if _passes_through(e) or (isinstance(e, ValueError) and str(e) == NOT_A_MODEL):
            raise
        reason = f"{COULD_NOT_RUN} ({_first_line(e)})"
    if not reason:
        return model
    info = dict(getattr(model, "check_info", {}) or {})
    del model
    fallback = load_muscriptor_model(path, "cpu")
    fallback.fallback_reason = reason
    fallback.check_info = info
    return fallback


# --- MIDI -----------------------------------------------------------------------------------------------

def _is_groups(value) -> bool:
    if isinstance(value, dict):
        return True
    if isinstance(value, (list, tuple)) and value:
        first = value[0]
        return isinstance(first, (list, tuple)) and len(first) == 2 and isinstance(first[0], str)
    return False


def notes_to_midi_bytes(notes_or_groups, bpm: float = DEFAULT_BPM, *, time_signature=None) -> bytes:
    """The bytes of a Standard MIDI File (format 1) for transcribed notes.

    ``notes_or_groups``: the list ``transcribe`` returned, or a list of ``(label, notes)`` pairs.
    With pairs, every pair gets its own tracks: an empty label names them by the instrument alone
    ("electric bass"), a stem label such as "Bass" names them "Bass: electric bass".
    ``bpm``: the tempo written into the file (note times are seconds, so the tempo moves the bar
    lines and never the notes). ``time_signature``: for example ``(4, 4)``, or None for none.
    """
    if _is_groups(notes_or_groups):
        return midi_writer.write_midi(groups=notes_or_groups, bpm=bpm, time_signature=time_signature)
    return midi_writer.write_midi(list(notes_or_groups or []), bpm=bpm, time_signature=time_signature)
