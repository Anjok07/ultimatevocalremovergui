"""BS-Roformer with pcunwa's HyperACE mask estimator (versions 1 and 2).

pcunwa's ``bs_roformer.py`` (Hugging Face, https://huggingface.co/pcunwa/BS-Roformer-HyperACE,
fine tuned from anvuew's BS-RoFormer weights, https://huggingface.co/anvuew/BS-RoFormer) keeps
the stock BS-Roformer trunk (band split, the time and frequency transformers, the final norm and
the per band mask MLPs) and adds a convolutional "SegmModel" to every mask estimator: a
depthwise separable backbone over the (time, band) feature map, a HyperACE block (adaptive
hypergraph computation after the paper https://arxiv.org/abs/2506.17733, YOLOv13), a gated
decoder and a progressive frequency pixel shuffle head that produces a full resolution complex
mask. ``MaskEstimator.forward`` returns the band MLP masks plus that mask. The trunk's tensors
are byte for byte the vendored ``uvr6.archs.roformer.bs_roformer.BSRoformer``, so this module
subclasses it and only swaps ``mask_estimators`` (same attribute names, the vendored forward
and its device handling are unchanged).

Two flavours exist and are told apart by the checkpoint (the yaml is a plain BS-Roformer yaml):

* v1 (``bs_hyperace.ckpt``): every backbone stage strides the time axis only, 16 hyperedges,
  HyperACE with k=3 high order branches and l=2 low order blocks, a pixel shuffle head whose
  channels go c, c, c/2, c/2, c/4 with a 1x1 output conv (398 ``segm`` tensors).
* v2 (``bs_roformer_inst_hyperacev2.ckpt`` and ``bs_roformer_voc_hyperacev2.ckpt``): the p4
  and p5 stages stride both axes, 32 hyperedges, k=2 and l=1, each pixel shuffle block ends in a
  TFC_TDF block (the ``.out_conv.`` tensors, absent in v1), the head's channels go c/2 .. c/16
  with a 3x3 "same" output conv (471 ``segm`` tensors).

Markers: a tensor name containing ``mask_estimators.0.segm.`` means HyperACE, ``.segm.`` with
``.out_conv.`` means v2. Plain BS-Roformer checkpoints have no ``segm`` tensors and keep the
legacy path.

Licence: the Hugging Face repository has no LICENSE file and states no licence for the script.
Its README credits anvuew/BS-RoFormer (whose model card is GPL-3.0) and the HyperACE paper. The
SegmModel code below is ported from pcunwa's script as published (classes, parameter names and
arithmetic kept). The ``channels`` and ``base_channels`` options of the backbone exist so a
small network can be built, their defaults are the script's constants.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from beartype.typing import List
from einops import rearrange
from torch import nn

from uvr6.archs.roformer.bs_roformer import BSRoformer, MaskEstimator
from uvr6.inference import variants as V

FAMILY = "BS-Roformer"
KIND_V1 = "BS-Roformer (HyperACE)"
KIND_V2 = "BS-Roformer (HyperACE v2)"
SEGM_MARKER = "mask_estimators.0.segm."
V2_MARKER = ".out_conv."          # inside a .segm. name: the TFC_TDF of a v2 pixel shuffle block

# the script's constants (not in the yaml)
BACKBONE_CHANNELS = (256, 384, 512, 768)
BASE_CHANNELS = 64
BASE_DEPTH = 2
NUM_HEADS = 8
VERSION_SETTINGS = {
    1: dict(num_hyperedges=16, hyperace_k=3, hyperace_l=2),
    2: dict(num_hyperedges=32, hyperace_k=2, hyperace_l=1),
}


# ----------------------------------------------------------------------------------------------- SegmModel


def autopad(k, p=None):
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g, bias=False)
        self.bn = nn.InstanceNorm2d(c2, affine=True, eps=1e-8)
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DSConv(nn.Module):
    def __init__(self, c1, c2, k=3, s=1, p=None, act=True):
        super().__init__()
        self.dwconv = nn.Conv2d(c1, c1, k, s, autopad(k, p), groups=c1, bias=False)
        self.pwconv = nn.Conv2d(c1, c2, 1, 1, 0, bias=False)
        self.bn = nn.InstanceNorm2d(c2, affine=True, eps=1e-8)
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.pwconv(self.dwconv(x))))


class DS_Bottleneck(nn.Module):
    def __init__(self, c1, c2, k=3, shortcut=True):
        super().__init__()
        c_ = c1
        self.dsconv1 = DSConv(c1, c_, k=3, s=1)
        self.dsconv2 = DSConv(c_, c2, k=k, s=1)
        self.shortcut = shortcut and c1 == c2

    def forward(self, x):
        return x + self.dsconv2(self.dsconv1(x)) if self.shortcut else self.dsconv2(self.dsconv1(x))


class DS_C3k(nn.Module):
    def __init__(self, c1, c2, n=1, k=3, e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1, 1)
        self.m = nn.Sequential(*[DS_Bottleneck(c_, c_, k=k, shortcut=True) for _ in range(n)])

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))


class DS_C3k2(nn.Module):
    def __init__(self, c1, c2, n=1, k=3, e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.m = DS_C3k(c_, c_, n=n, k=k, e=1.0)
        self.cv2 = Conv(c_, c2, 1, 1)

    def forward(self, x):
        x_ = self.cv1(x)
        x_ = self.m(x_)
        return self.cv2(x_)


class AdaptiveHyperedgeGeneration(nn.Module):
    def __init__(self, in_channels, num_hyperedges, num_heads=8):
        super().__init__()
        self.num_hyperedges = num_hyperedges
        self.num_heads = num_heads
        self.head_dim = in_channels // num_heads

        self.global_proto = nn.Parameter(torch.randn(num_hyperedges, in_channels))

        self.context_mapper = nn.Linear(2 * in_channels, num_hyperedges * in_channels, bias=False)

        self.query_proj = nn.Linear(in_channels, in_channels, bias=False)

        self.scale = self.head_dim ** -0.5

    def forward(self, x):
        B, N, C = x.shape

        f_avg = F.adaptive_avg_pool1d(x.permute(0, 2, 1), 1).squeeze(-1)
        f_max = F.adaptive_max_pool1d(x.permute(0, 2, 1), 1).squeeze(-1)
        f_ctx = torch.cat((f_avg, f_max), dim=1)

        delta_P = self.context_mapper(f_ctx).view(B, self.num_hyperedges, C)
        P = self.global_proto.unsqueeze(0) + delta_P

        z = self.query_proj(x)

        z = z.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        P = P.view(B, self.num_hyperedges, self.num_heads, self.head_dim).permute(0, 2, 3, 1)

        sim = (z @ P) * self.scale

        s_bar = sim.mean(dim=1)

        A = F.softmax(s_bar.permute(0, 2, 1), dim=-1)

        return A


class HypergraphConvolution(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.W_e = nn.Linear(in_channels, in_channels, bias=False)
        self.W_v = nn.Linear(in_channels, out_channels, bias=False)
        self.act = nn.SiLU()

    def forward(self, x, A):
        f_m = torch.bmm(A, x)
        f_m = self.act(self.W_e(f_m))

        x_out = torch.bmm(A.transpose(1, 2), f_m)
        x_out = self.act(self.W_v(x_out))

        return x + x_out


class AdaptiveHypergraphComputation(nn.Module):
    def __init__(self, in_channels, out_channels, num_hyperedges=8, num_heads=8):
        super().__init__()
        self.adaptive_hyperedge_gen = AdaptiveHyperedgeGeneration(
            in_channels, num_hyperedges, num_heads
        )
        self.hypergraph_conv = HypergraphConvolution(in_channels, out_channels)

    def forward(self, x):
        B, C, H, W = x.shape
        x_flat = x.flatten(2).permute(0, 2, 1)

        A = self.adaptive_hyperedge_gen(x_flat)

        x_out_flat = self.hypergraph_conv(x_flat, A)

        x_out = x_out_flat.permute(0, 2, 1).view(B, -1, H, W)
        return x_out


class C3AH(nn.Module):
    def __init__(self, c1, c2, num_hyperedges=8, num_heads=8, e=0.5):
        super().__init__()
        c_ = int(c1 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.ahc = AdaptiveHypergraphComputation(
            c_, c_, num_hyperedges, num_heads
        )
        self.cv3 = Conv(2 * c_, c2, 1, 1)

    def forward(self, x):
        x_lateral = self.cv1(x)
        x_ahc = self.ahc(self.cv2(x))
        return self.cv3(torch.cat((x_ahc, x_lateral), dim=1))


class HyperACE(nn.Module):
    def __init__(self, in_channels: List[int], out_channels: int,
                 num_hyperedges=8, num_heads=8, k=2, l=1, c_h=0.5, c_l=0.25):
        super().__init__()

        c2, c3, c4, c5 = in_channels
        c_mid = c4

        self.fuse_conv = Conv(c2 + c3 + c4 + c5, c_mid, 1, 1)

        self.c_h = int(c_mid * c_h)
        self.c_l = int(c_mid * c_l)
        self.c_s = c_mid - self.c_h - self.c_l
        assert self.c_s > 0, "Channel split error"

        self.high_order_branch = nn.ModuleList(
            [C3AH(self.c_h, self.c_h, num_hyperedges, num_heads, e=1.0) for _ in range(k)]
        )
        self.high_order_fuse = Conv(self.c_h * k, self.c_h, 1, 1)

        self.low_order_branch = nn.Sequential(
            *[DS_C3k(self.c_l, self.c_l, n=1, k=3, e=1.0) for _ in range(l)]
        )

        self.final_fuse = Conv(self.c_h + self.c_l + self.c_s, out_channels, 1, 1)

    def forward(self, x: List[torch.Tensor]) -> torch.Tensor:
        B2, B3, B4, B5 = x

        B, _, H4, W4 = B4.shape

        B2_resized = F.interpolate(B2, size=(H4, W4), mode='bilinear', align_corners=False)
        B3_resized = F.interpolate(B3, size=(H4, W4), mode='bilinear', align_corners=False)
        B5_resized = F.interpolate(B5, size=(H4, W4), mode='bilinear', align_corners=False)

        x_b = self.fuse_conv(torch.cat((B2_resized, B3_resized, B4, B5_resized), dim=1))

        x_h, x_l, x_s = torch.split(x_b, [self.c_h, self.c_l, self.c_s], dim=1)

        x_h_outs = [m(x_h) for m in self.high_order_branch]
        x_h_fused = self.high_order_fuse(torch.cat(x_h_outs, dim=1))

        x_l_out = self.low_order_branch(x_l)

        y = self.final_fuse(torch.cat((x_h_fused, x_l_out, x_s), dim=1))

        return y


class GatedFusion(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, in_channels, 1, 1))

    def forward(self, f_in, h):
        if f_in.shape[1] != h.shape[1]:
            raise ValueError(f"Channel mismatch: f_in={f_in.shape}, h={h.shape}")
        return f_in + self.gamma * h


class Backbone(nn.Module):
    """The script's Backbone. ``deep_stride`` is the stride of the p4 and p5 stages: (2, 1) in
    v1 (time only, like the earlier stages), 2 in v2 (time and band). ``channels`` are the
    script's constants 256, 384, 512, 768 (c3 .. c6). The option exists for small test models."""

    def __init__(self, in_channels=256, base_channels=64, base_depth=3, deep_stride=(2, 1),
                 channels=BACKBONE_CHANNELS):
        super().__init__()
        c2 = base_channels
        c3, c4, c5, c6 = channels

        self.stem = DSConv(in_channels, c2, k=3, s=(2, 1), p=1)

        self.p2 = nn.Sequential(
            DSConv(c2, c3, k=3, s=(2, 1), p=1),
            DS_C3k2(c3, c3, n=base_depth)
        )

        self.p3 = nn.Sequential(
            DSConv(c3, c4, k=3, s=(2, 1), p=1),
            DS_C3k2(c4, c4, n=base_depth * 2)
        )

        self.p4 = nn.Sequential(
            DSConv(c4, c5, k=3, s=deep_stride, p=1),
            DS_C3k2(c5, c5, n=base_depth * 2)
        )

        self.p5 = nn.Sequential(
            DSConv(c5, c6, k=3, s=deep_stride, p=1),
            DS_C3k2(c6, c6, n=base_depth)
        )

        self.out_channels = [c3, c4, c5, c6]

    def forward(self, x):
        x = self.stem(x)
        x2 = self.p2(x)
        x3 = self.p3(x2)
        x4 = self.p4(x3)
        x5 = self.p5(x4)
        return [x2, x3, x4, x5]


class Decoder(nn.Module):
    def __init__(self, encoder_channels: List[int], hyperace_out_c: int, decoder_channels: List[int]):
        super().__init__()
        c_p2, c_p3, c_p4, c_p5 = encoder_channels
        c_d2, c_d3, c_d4, c_d5 = decoder_channels

        self.h_to_d5 = Conv(hyperace_out_c, c_d5, 1, 1)
        self.h_to_d4 = Conv(hyperace_out_c, c_d4, 1, 1)
        self.h_to_d3 = Conv(hyperace_out_c, c_d3, 1, 1)
        self.h_to_d2 = Conv(hyperace_out_c, c_d2, 1, 1)

        self.fusion_d5 = GatedFusion(c_d5)
        self.fusion_d4 = GatedFusion(c_d4)
        self.fusion_d3 = GatedFusion(c_d3)
        self.fusion_d2 = GatedFusion(c_d2)

        self.skip_p5 = Conv(c_p5, c_d5, 1, 1)
        self.skip_p4 = Conv(c_p4, c_d4, 1, 1)
        self.skip_p3 = Conv(c_p3, c_d3, 1, 1)
        self.skip_p2 = Conv(c_p2, c_d2, 1, 1)

        self.up_d5 = DS_C3k2(c_d5, c_d4, n=1)
        self.up_d4 = DS_C3k2(c_d4, c_d3, n=1)
        self.up_d3 = DS_C3k2(c_d3, c_d2, n=1)

        self.final_d2 = DS_C3k2(c_d2, c_d2, n=1)

    def forward(self, enc_feats: List[torch.Tensor], h_ace: torch.Tensor):
        p2, p3, p4, p5 = enc_feats

        d5 = self.skip_p5(p5)
        h_d5 = self.h_to_d5(F.interpolate(h_ace, size=d5.shape[2:], mode='bilinear'))
        d5 = self.fusion_d5(d5, h_d5)

        d5_up = F.interpolate(d5, size=p4.shape[2:], mode='bilinear')
        d4_skip = self.skip_p4(p4)
        d4 = self.up_d5(d5_up) + d4_skip

        h_d4 = self.h_to_d4(F.interpolate(h_ace, size=d4.shape[2:], mode='bilinear'))
        d4 = self.fusion_d4(d4, h_d4)

        d4_up = F.interpolate(d4, size=p3.shape[2:], mode='bilinear')
        d3_skip = self.skip_p3(p3)
        d3 = self.up_d4(d4_up) + d3_skip

        h_d3 = self.h_to_d3(F.interpolate(h_ace, size=d3.shape[2:], mode='bilinear'))
        d3 = self.fusion_d3(d3, h_d3)

        d3_up = F.interpolate(d3, size=p2.shape[2:], mode='bilinear')
        d2_skip = self.skip_p2(p2)
        d2 = self.up_d3(d3_up) + d2_skip

        h_d2 = self.h_to_d2(F.interpolate(h_ace, size=d2.shape[2:], mode='bilinear'))
        d2 = self.fusion_d2(d2, h_d2)

        d2_final = self.final_d2(d2)

        return d2_final


class TFC_TDF(nn.Module):
    """v2 only: the TFC_TDF block that ends every pixel shuffle block."""

    def __init__(self, in_c, c, l, f, bn=4):
        super().__init__()

        self.blocks = nn.ModuleList()
        for i in range(l):
            block = nn.Module()

            block.tfc1 = nn.Sequential(
                nn.InstanceNorm2d(in_c, affine=True, eps=1e-8),
                nn.SiLU(),
                nn.Conv2d(in_c, c, 3, 1, 1, bias=False),
            )
            block.tdf = nn.Sequential(
                nn.InstanceNorm2d(c, affine=True, eps=1e-8),
                nn.SiLU(),
                nn.Linear(f, f // bn, bias=False),
                nn.InstanceNorm2d(c, affine=True, eps=1e-8),
                nn.SiLU(),
                nn.Linear(f // bn, f, bias=False),
            )
            block.tfc2 = nn.Sequential(
                nn.InstanceNorm2d(c, affine=True, eps=1e-8),
                nn.SiLU(),
                nn.Conv2d(c, c, 3, 1, 1, bias=False),
            )
            block.shortcut = nn.Conv2d(in_c, c, 1, 1, 0, bias=False)

            self.blocks.append(block)
            in_c = c

    def forward(self, x):
        for block in self.blocks:
            s = block.shortcut(x)
            x = block.tfc1(x)
            x = x + block.tdf(x)
            x = block.tfc2(x)
            x = x + s
        return x


class FreqPixelShuffle(nn.Module):
    """Doubles the band axis by a pixel shuffle of ``scale`` channel groups. v1 (``f`` None)
    returns the shuffled map (the script's unused ``act`` is kept so the module tree matches).
    v2 runs it through a TFC_TDF block over the ``f`` bands it now has."""

    def __init__(self, in_channels, out_channels, scale=2, f=None):
        super().__init__()
        self.scale = scale
        self.conv = DSConv(in_channels, out_channels * scale, k=3, s=1, p=1)
        if f is None:
            self.act = nn.SiLU()
            self.out_conv = None
        else:
            self.out_conv = TFC_TDF(out_channels, out_channels, 2, f)

    def forward(self, x):
        x = self.conv(x)
        B, C_r, H, W = x.shape
        out_c = C_r // self.scale

        x = x.view(B, out_c, self.scale, H, W)

        x = x.permute(0, 1, 3, 4, 2).contiguous()
        x = x.view(B, out_c, H, W * self.scale)

        if self.out_conv is None:
            return x
        return self.out_conv(x)


class ProgressiveUpsampleHead(nn.Module):
    """Four pixel shuffle doublings of the band axis, a resize to ``target_bins`` and the output
    conv. v1: channels c, c, c/2, c/2, c/4 and a 1x1 conv. v2: channels c/2, c/4, c/8, c/16,
    each block with its TFC_TDF over 2, 4, 8, 16 times ``in_bands`` bands, and a 3x3 conv."""

    def __init__(self, in_channels, out_channels, target_bins=1025, in_bands=62, version=1):
        super().__init__()
        self.target_bins = target_bins

        c = in_channels

        if version == 1:
            self.block1 = FreqPixelShuffle(c, c, scale=2)
            self.block2 = FreqPixelShuffle(c, c // 2, scale=2)
            self.block3 = FreqPixelShuffle(c // 2, c // 2, scale=2)
            self.block4 = FreqPixelShuffle(c // 2, c // 4, scale=2)

            self.final_conv = nn.Conv2d(c // 4, out_channels, kernel_size=1, bias=False)
        else:
            self.block1 = FreqPixelShuffle(c, c // 2, scale=2, f=in_bands * 2)
            self.block2 = FreqPixelShuffle(c // 2, c // 4, scale=2, f=in_bands * 4)
            self.block3 = FreqPixelShuffle(c // 4, c // 8, scale=2, f=in_bands * 8)
            self.block4 = FreqPixelShuffle(c // 8, c // 16, scale=2, f=in_bands * 16)

            self.final_conv = nn.Conv2d(c // 16, out_channels, kernel_size=3, stride=1, padding='same', bias=False)

    def forward(self, x):

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        if x.shape[-1] != self.target_bins:
            x = F.interpolate(x, size=(x.shape[2], self.target_bins), mode='bilinear', align_corners=False)

        x = self.final_conv(x)
        return x


class SegmModel(nn.Module):
    """The convolutional mask branch: backbone, HyperACE, decoder, upsample head. Takes the
    transformer features as (batch, dim, frames, bands) and returns (batch, out_channels,
    frames, out_bins), the real and imaginary mask of each audio channel."""

    def __init__(self, in_bands=62, in_dim=256, out_bins=1025, out_channels=4,
                 base_channels=BASE_CHANNELS, base_depth=BASE_DEPTH,
                 num_hyperedges=None, num_heads=NUM_HEADS, version=1, channels=BACKBONE_CHANNELS):
        super().__init__()
        settings = VERSION_SETTINGS[version]
        if num_hyperedges is None:
            num_hyperedges = settings["num_hyperedges"]

        self.backbone = Backbone(in_channels=in_dim, base_channels=base_channels, base_depth=base_depth,
                                 deep_stride=(2, 1) if version == 1 else 2, channels=tuple(channels))
        enc_channels = self.backbone.out_channels
        c2, c3, c4, c5 = enc_channels

        hyperace_in_channels = enc_channels
        hyperace_out_channels = c4
        self.hyperace = HyperACE(
            hyperace_in_channels, hyperace_out_channels,
            num_hyperedges, num_heads, k=settings["hyperace_k"], l=settings["hyperace_l"]
        )

        decoder_channels = [c2, c3, c4, c5]
        self.decoder = Decoder(
            enc_channels, hyperace_out_channels, decoder_channels
        )

        self.upsample_head = ProgressiveUpsampleHead(
            in_channels=decoder_channels[0],
            out_channels=out_channels,
            target_bins=out_bins,
            in_bands=in_bands,
            version=version,
        )

    def forward(self, x):
        H, W = x.shape[2:]

        enc_feats = self.backbone(x)

        h_ace_feats = self.hyperace(enc_feats)

        dec_feat = self.decoder(enc_feats, h_ace_feats)

        feat_time_restored = F.interpolate(dec_feat, size=(H, dec_feat.shape[-1]), mode='bilinear', align_corners=False)

        out = self.upsample_head(feat_time_restored)

        return out


# ----------------------------------------------------------------------------------------------- the network


class HyperACEMaskEstimator(MaskEstimator):
    """The vendored MaskEstimator (``to_freqs``: one MLP per band) plus the SegmModel as
    ``segm``. The mask is the sum of both, as in the script."""

    def __init__(self, dim, dim_inputs, depth, mlp_expansion_factor=4, version=1, segm_options=None):
        super().__init__(dim, dim_inputs, depth, mlp_expansion_factor=mlp_expansion_factor)
        options = dict(segm_options or {})
        self.segm = SegmModel(in_bands=len(dim_inputs), in_dim=dim, out_bins=sum(dim_inputs) // 4,
                              version=version, **options)

    def forward(self, x):
        y = rearrange(x, 'b t f c -> b c t f')
        y = self.segm(y)
        y = rearrange(y, 'b c t f -> b t (f c)')

        x = x.unbind(dim=-2)

        outs = []

        for band_features, mlp in zip(x, self.to_freqs):
            freq_out = mlp(band_features)
            outs.append(freq_out)

        return torch.cat(outs, dim=-1) + y


class BSRoformerHyperACE(BSRoformer):
    """The vendored BSRoformer with HyperACE mask estimators. ``hyperace_version`` is 1 or 2,
    every other keyword is the stock BSRoformer's (``config.model`` of the yaml).
    ``segm_options`` (``base_channels``, ``base_depth``, ``channels``, ``num_hyperedges``,
    ``num_heads``) override the script's constants, for small test networks only."""

    def __init__(self, dim, *, hyperace_version=1, segm_options=None, **kwargs):
        if hyperace_version not in VERSION_SETTINGS:
            raise ValueError(f"Unknown HyperACE version {hyperace_version!r} (1 or 2).")
        super().__init__(dim, **kwargs)
        self.hyperace_version = hyperace_version
        dim_inputs = tuple(self.band_split.dim_inputs)
        depth = kwargs.get("mask_estimator_depth", 2)
        mlp_expansion_factor = kwargs.get("mlp_expansion_factor", 4)
        self.mask_estimators = nn.ModuleList([
            HyperACEMaskEstimator(dim=dim, dim_inputs=dim_inputs, depth=depth, mlp_expansion_factor=mlp_expansion_factor,
                                  version=hyperace_version, segm_options=segm_options)
            for _ in range(self.num_stems)
        ])


# ----------------------------------------------------------------------------------------------- the variants


def hyperace_version_of(keys) -> int | None:
    """1 or 2 from a checkpoint's tensor names, None when it is not a HyperACE checkpoint."""
    if not keys or not any(SEGM_MARKER in k for k in keys):
        return None
    return 2 if any(".segm." in k and V2_MARKER in k for k in keys) else 1


def _claims(version: int):
    def claims_state_dict(keys) -> bool:
        return hyperace_version_of(keys) == version

    return claims_state_dict


def _detect(version: int, kind: str):
    def detect(signals: V.Signals) -> bool:
        if signals.state_keys:
            return hyperace_version_of(signals.state_keys) == version
        # no tensor names to read: only the metadata's own kind says so
        return signals.model_type == kind

    return detect


def _build(version: int):
    def build(config, device):
        section = V.config_section(config, "model")
        kwargs = V.network_kwargs(BSRoformerHyperACE, section)
        kwargs.pop("hyperace_version", None)
        options = kwargs.pop("segm_options", None)
        if options is not None:
            options = {k: (tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in dict(options).items()}
        return BSRoformerHyperACE(hyperace_version=version, segm_options=options, **kwargs)

    return build


for _version, _kind, _label in ((1, KIND_V1, "BS-Roformer with pcunwa's HyperACE mask estimator"),
                                (2, KIND_V2, "BS-Roformer with pcunwa's HyperACE v2 mask estimator")):
    V.register(V.ModelVariant(
        name=f"bs_roformer_hyperace_v{_version}",
        family=FAMILY,
        label=_label,
        model_type=None,
        kind=_kind,
        detect=_detect(_version, _kind),
        build=_build(_version),
        priority=10,
        claims_state_dict=_claims(_version),
    ))
