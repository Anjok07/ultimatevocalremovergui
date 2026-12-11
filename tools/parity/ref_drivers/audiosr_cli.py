"""Run AudioSR's own command line entry point (``python -m audiosr``) against a cached checkpoint.

usage: audiosr_cli.py <repo> <checkpoint.bin> <hf cache dir> [the entry point's arguments]

The entry point is the repository's ``audiosr/__main__.py``, run unchanged through ``runpy``. The
one redirection is ``download_checkpoint``: the pipeline would fetch the 6 GB file from the Hub
into the user's cache, here it is given the file the parity cache already holds (pinned by
SHA-256). The RoBERTa tokenizer and config the reference's CLAP branch asks the Hub for at
construction go to ``<hf cache dir>`` (outside the tree); that branch is never used by inference.
"""
import os
import runpy
import sys

repo, checkpoint, hf_cache = sys.argv[1:4]
rest = sys.argv[4:]
os.environ.setdefault("HF_HOME", hf_cache)
sys.path.insert(0, repo)
os.chdir(repo)


def _soundfile_load(path, *args, **kwargs):
    """torchaudio.load through soundfile: torchaudio 2.11's own reader needs torchcodec, which is not
    installed here. A PCM or float wav decodes to the same float32 samples either way."""
    import soundfile as sf
    import torch

    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), sr


import torchaudio  # noqa: E402

torchaudio.load = _soundfile_load

import audiosr.pipeline  # noqa: E402

audiosr.pipeline.download_checkpoint = lambda name="basic": checkpoint
sys.argv = ["audiosr"] + rest
runpy.run_module("audiosr", run_name="__main__", alter_sys=True)
