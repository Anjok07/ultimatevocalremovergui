"""asteroid's ``LambdaOverlapAdd`` as MedleyVox's ``ola`` mode uses it: window ``seq_dur``
seconds, hop a quarter of it, no synthesis window (each chunk divided by the overlap count), and
the sources of each chunk reordered to the permutation that best correlates with the previous
chunk's overlapping part (``_reorder_sources``, a two source PIT by negative mean correlation)."""
from __future__ import annotations

import itertools

import torch
import torch.nn.functional as F


def _reorder_sources(current, previous, n_src: int, window_size: int, hop_size: int):
    batch, frames = current.size()
    current = current.reshape(-1, n_src, frames)
    previous = previous.reshape(-1, n_src, frames)
    overlap_f = window_size - hop_size
    x = current[..., :overlap_f]
    y = previous[..., -overlap_f:]
    x = x - x.mean(-1, keepdim=True)
    y = y - y.mean(-1, keepdim=True)
    # pairwise negative correlation (asteroid: -sum(x.unsqueeze(1) * y.unsqueeze(2))) -> (b, n_src, n_src)
    pair = -torch.sum(x.unsqueeze(1) * y.unsqueeze(2), dim=-1)
    # PITReorder: the permutation of the current sources with the least total loss against the previous
    perms = list(itertools.permutations(range(n_src)))
    perms_t = torch.tensor(perms, device=pair.device)
    losses = torch.stack([pair[:, torch.arange(n_src), perms_t[k]].mean(-1) for k in range(len(perms))], dim=1)
    best = losses.argmin(dim=1)
    reordered = torch.stack([current[b, perms_t[best[b]]] for b in range(current.shape[0])])
    return reordered.reshape(batch, frames)


def overlap_add_separate(net, x, n_src: int, window_size: int, hop_size: int, reorder_chunks: bool = True):
    """``LambdaOverlapAdd.ola_forward`` with ``window=None``: ``x`` is (batch, channels, time)."""
    assert x.ndim == 3
    batch, channels, n_frames = x.size()
    unfolded = F.unfold(x.unsqueeze(-1), kernel_size=(window_size, 1), padding=(window_size, 0), stride=(hop_size, 1))
    out = []
    n_chunks = unfolded.shape[-1]
    for frame_idx in range(n_chunks):
        frame = net(unfolded[..., frame_idx])
        if frame_idx == 0:
            assert frame.ndim == 3, "nnet should return (batch, n_src, time)"
            assert frame.shape[1] == n_src, "nnet should return (batch, n_src, time)"
        frame = frame.reshape(batch * n_src, -1)
        if frame_idx != 0 and reorder_chunks:
            frame = _reorder_sources(frame, out[-1], n_src, window_size, hop_size)
        frame = frame / (window_size / hop_size)
        out.append(frame)
    out = torch.stack(out).reshape(n_chunks, batch * n_src, window_size)
    out = out.permute(1, 2, 0)
    out = F.fold(out, (n_frames, 1), kernel_size=(window_size, 1), padding=(window_size, 0), stride=(hop_size, 1))
    return out.squeeze(-1).reshape(batch, n_src, -1)
