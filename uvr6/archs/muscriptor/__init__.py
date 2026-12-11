"""MuScriptor music to MIDI transcription, the inference code vendored in plain torch.

MuScriptor, Copyright (c) 2026 Kyutai x Mirelo, MIT License (see the LICENSE file in this folder).
Source: https://github.com/muscriptor/muscriptor (version 0.4.0).

What is here is the network and the token decoding of the published package, with the same maths
and the same state dict key names, so the published model.safetensors loads with strict keys:

  lm.py               LMModel (the causal transformer language model over MT3 tokens) and its
                      greedy generate loop with classifier free guidance, forbidden tokens and a
                      forced prompt (the tie prologue of a chunk)
  transformer.py      StreamingTransformer with a preallocated key and value cache
  streaming.py        the state API of the transformer
  conditioners.py     the log mel spectrogram conditioner and the class conditioners
  mel_spectrogram.py  the mel spectrogram (htk scale) the conditioner uses
  mt3.py, notes.py    the MT3 tokenizer, the MT3_FULL_PLUS instrument groups and the note clean up
  events.py           token stream to note events (OpenNoteTracker, decode_model_tokens)
  resample.py         the sinc resampler of the package (julius, MIT License, Alexandre Defossez)
  midi_writer.py      UVR's own Standard MIDI File writer (not part of MuScriptor)

Not carried over: the server, the web application, sheet music, auralization, sound fonts,
downloads, the command line, beat tracking, beam search and sampling (greedy decoding is the
published default). The timing prints of the package are removed. Half precision is off unless
the builder is asked for it.
"""
from __future__ import annotations

import torch

from uvr6.archs.muscriptor.conditioners import (
    ClassConditioner,
    ConditioningAttributes,
    ConditioningProvider,
    MelSpectrogramConditioner,
    WavCondition,
)
from uvr6.archs.muscriptor.events import (
    ChunkBoundary,
    NoteEndEvent,
    NoteStartEvent,
    OpenNoteTracker,
    ProgressEvent,
    decode_model_tokens,
)
from uvr6.archs.muscriptor.lm import LMModel, TorchAutocast
from uvr6.archs.muscriptor.mt3 import (
    MT3_FULL_PLUS_GROUP_NAMES,
    MT3Tokenizer,
    instrument_group_from_names,
)
from uvr6.archs.muscriptor.notes import (
    DRUM_PROGRAM,
    MINIMUM_NOTE_DURATION_SEC,
    Note,
    trim_overlapping_notes,
    validate_notes,
)

SAMPLE_RATE = 16000
# Must match the segment duration used during training and evaluation.
SEGMENT_DURATION = 5.0
# The number of token ids the tokenizer defines. The model's card may be larger (reserved ids).
VOCAB_SIZE = 1393

__all__ = [
    "SAMPLE_RATE", "SEGMENT_DURATION", "VOCAB_SIZE", "DRUM_PROGRAM", "MINIMUM_NOTE_DURATION_SEC",
    "MT3_FULL_PLUS_GROUP_NAMES", "ChunkBoundary", "ClassConditioner", "ConditioningAttributes",
    "ConditioningProvider", "LMModel", "MT3Tokenizer", "MelSpectrogramConditioner", "Note",
    "NoteEndEvent", "NoteStartEvent", "OpenNoteTracker", "ProgressEvent", "TorchAutocast",
    "WavCondition", "build_model", "build_tokenizer", "decode_model_tokens",
    "instrument_group_from_names", "remap_single_codebook_keys", "trim_overlapping_notes",
    "validate_notes",
]


def remap_single_codebook_keys(state_dict: dict) -> dict:
    """Adapt legacy multi codebook checkpoints to the single stream LMModel.

    Older checkpoints store the token embedding and output head as the first entry of an
    ``nn.ModuleList`` (``emb.0.*`` and ``linears.0.*``). LMModel is single stream, so those map
    to ``emb.*`` and ``linear.*``. Checkpoints with a second codebook are rejected.
    """
    if any(k.startswith(("emb.1.", "linears.1.")) for k in state_dict):
        raise ValueError("Checkpoint has more than one codebook (n_q > 1). "
                         "Only single stream models are supported.")
    remapped = {}
    for key, value in state_dict.items():
        if key.startswith("emb.0."):
            key = "emb." + key[len("emb.0."):]
        elif key.startswith("linears.0."):
            key = "linear." + key[len("linears.0."):]
        remapped[key] = value
    return remapped


def build_model(dim: int, num_heads: int, num_layers: int, card: int, device, autocast: bool = False) -> LMModel:
    """The network as the package's ``_build_model`` builds it, on ``device``, in float32.

    ``autocast`` turns on the package's half precision autocast, which it uses on CUDA only. It is
    off by default here: UVR computes in float32.
    """
    device = torch.device(device)
    mel_cond = MelSpectrogramConditioner(
        output_dim=dim,
        device=device,
        sample_rate=SAMPLE_RATE,
        n_fft=2048,
        frame_rate=100,
        n_mel_bins=512,
        log_scale=True,
        eps=1e-6,
        normalize_audio=False,
    )
    inst_cond = ClassConditioner(num_classes=1000, output_dim=dim, device=device)
    ds_cond = ClassConditioner(num_classes=4, output_dim=dim, device=device)
    condition_provider = ConditioningProvider(
        conditioners={
            "self_wav": mel_cond,
            "instrument_group": inst_cond,
            "dataset_name": ds_cond,
        },
        device=device,
    )
    cast = TorchAutocast(enabled=False)
    if autocast and device.type == "cuda":
        cast = TorchAutocast(enabled=True, device_type="cuda", dtype=torch.float16)
    return LMModel(
        condition_provider=condition_provider,
        card=card,
        dim=dim,
        num_heads=num_heads,
        hidden_scale=4,
        cfg_coef=1.0,
        autocast=cast,
        num_layers=num_layers,
        max_period=10000,
        device=device,
    )


def build_tokenizer() -> MT3Tokenizer:
    """The tokenizer of the published models."""
    return MT3Tokenizer(instrument_vocabulary="MT3_FULL_PLUS", max_shift_steps=1001)
