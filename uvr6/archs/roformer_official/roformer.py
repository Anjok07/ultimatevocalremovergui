"""RoformerBlock and constituent layers, and the spectral helpers both networks share.

Vendored from ``models/BSRoFormer_official/roformer.py`` of MSST at commit 10b47380 (see the
package docstring for the origin and the licence finding). ``stft_real_imag`` and
``masked_istft`` are the first and the last step of the reference forward, moved here so the CPU
detour is written once.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as TAF

from uvr6.archs.device_ops import cpu_for


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = dim ** -0.5
        self.g = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.norm(x, dim=-1, keepdim=True) * self.scale
        return x / rms.clamp(min=1e-8) * self.g


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim, heads, dim_head, dropout):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.dim_head = dim_head
        self.dropout_p = dropout
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.out_proj = nn.Linear(inner_dim, dim)
        self.out_drop = nn.Dropout(dropout)

    def forward(self, x, rotary_emb=None):
        b, n, _ = x.shape
        h, d = self.heads, self.dim_head
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        # (b, n, h*d) -> (b, h, n, d)
        q = q.view(b, n, h, d).transpose(1, 2)
        k = k.view(b, n, h, d).transpose(1, 2)
        v = v.view(b, n, h, d).transpose(1, 2)
        if rotary_emb is not None:
            q = rotary_emb.rotate_queries_or_keys(q)
            k = rotary_emb.rotate_queries_or_keys(k)
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout_p)
        # (b, h, n, d) -> (b, n, h*d)
        out = attn_out.transpose(1, 2).contiguous().view(b, n, h * d)
        return self.out_drop(self.out_proj(out))


class Transformer(nn.Module):
    """Single-layer pre-norm transformer (RMSNorm -> Attention, RMSNorm -> FFN)."""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout):
        super().__init__()
        self.norm_0 = RMSNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, heads, dim_head, dropout)
        self.norm_1 = RMSNorm(dim)
        self.ff = FeedForward(dim, mlp_dim, dropout)

    def forward(self, x, rotary_emb=None):
        x = self.attn(self.norm_0(x), rotary_emb) + x
        x = self.ff(self.norm_1(x)) + x
        return x


class RoFormerBlock(nn.Module):
    """One depth layer: time-domain transformer + band-domain transformer."""

    def __init__(self, num_feature, heads, dim_head, mlp_dim, dropout):
        super().__init__()
        self.transform_t = Transformer(num_feature, heads, dim_head, mlp_dim, dropout)
        self.transform_k = Transformer(num_feature, heads, dim_head, mlp_dim, dropout)


# ----------------------------------------------------------------------------------------------- spectral helpers


def stft_real_imag(stft, mix):
    """The first step of the reference forward: ``stft(mix.float())`` and its real and imaginary
    parts as ``(b, c, t, f)``. ``stft`` is the network's ``torchaudio.transforms.Spectrogram``.

    On a device without the STFT or complex tensors, the function the transform calls runs on the
    CPU with the transform's window and settings, and the two real tensors go back to the device."""
    device = mix.device
    if cpu_for(device, "stft", "complex"):
        complex_spec = TAF.spectrogram(
            mix.float().cpu(), stft.pad, stft.window.cpu(), stft.n_fft, stft.hop_length, stft.win_length,
            stft.power, stft.normalized, stft.center, stft.pad_mode, stft.onesided)
        # (b, c, f, t) -> (b, c, t, f)
        real = complex_spec.real.transpose(2, 3).to(device)
        imag = complex_spec.imag.transpose(2, 3).to(device)
        return real, imag
    complex_spec = stft(mix.float())
    # (b, c, f, t) -> (b, c, t, f)
    real = complex_spec.real.transpose(2, 3)
    imag = complex_spec.imag.transpose(2, 3)
    return real, imag


def masked_istft(istft, real, imag, mask_real, mask_imag):
    """The last step of the reference forward: the complex mask times the input spectrogram,
    written out in real arithmetic, then ``istft`` (the network's
    ``torchaudio.transforms.InverseSpectrogram``).

    The four products stay on the device. The complex tensor and the iSTFT run on the CPU when
    the device cannot do them, and the audio goes back to the device."""
    device = real.device
    separated_real = real.float() * mask_real.float() - imag.float() * mask_imag.float()
    separated_imag = real.float() * mask_imag.float() + imag.float() * mask_real.float()
    # (b, c, t, f) -> (b, c, f, t) for iSTFT
    separated_real = separated_real.transpose(2, 3).contiguous()
    separated_imag = separated_imag.transpose(2, 3).contiguous()
    if cpu_for(device, "complex", "istft"):
        spec = torch.complex(separated_real.cpu(), separated_imag.cpu())
        audio = TAF.inverse_spectrogram(
            spec, None, istft.pad, istft.window.cpu(), istft.n_fft, istft.hop_length, istft.win_length,
            istft.normalized, istft.center, istft.pad_mode, istft.onesided)
        return audio.to(device)
    return istft(torch.complex(separated_real, separated_imag))
