"""The DeFormer checkpoint's own config: read, checked and sized before any network is built.

A DeFormer file is ``{"format_version": 1, "config": {...}, "model": state_dict}``. The config is
inside the file, so it comes from whoever made the file: every value is checked for its type and a
range no real model leaves, and the band layout is walked level by level so a config that would
build an impossible or enormous network is refused with a plain reason instead.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

FORMAT_VERSION = 1
CONFIG_KEYS = ("sources", "sample_rate", "audio_channels", "segment_samples", "dims", "nfft", "hop_size",
               "band_ratios", "band_strides", "band_kernels", "band_depths", "band_compress", "conv_kernel",
               "slot_width", "n_demix_layers", "mlp_ratio")

MAX_SOURCES = 64
MAX_LEVELS = 6
MAX_BANDS = 8
MAX_DIM = 4096
MAX_PARAMETERS = 2_000_000_000        # far above the largest published model (156 M)


class DeFormerConfigError(ValueError):
    """The checkpoint's config is not one a DeFormer network can be built from."""


def heads_for(dim: int) -> int:
    """The number of attention heads for a width: of every h with dim % h == 0 and (dim / h) % 4 == 0,
    the one whose head size is nearest to 64, the larger h on a tie."""
    best = None
    for h in range(1, dim + 1):
        if dim % h or (dim // h) % 4:
            continue
        key = (abs(dim // h - 64), -h)
        if best is None or key < best[0]:
            best = (key, h)
    if best is None:
        raise DeFormerConfigError(f"no head layout fits a width of {dim}")
    return best[1]


def band_sizes(bins: int, ratios) -> list[int]:
    """The bins of each band: the first ones end at ceil(bins * cumulative ratio), the last takes the rest."""
    ends, total = [], 0.0
    for r in list(ratios)[:-1]:
        total += r
        ends.append(int(math.ceil(bins * total)))
    sizes, start = [], 0
    for end in ends:
        sizes.append(end - start)
        start = end
    sizes.append(bins - start)
    return sizes


def padded_length(length: int, hop: int) -> int:
    """The wave length after the right padding: to a whole number of hops, plus one more hop when
    that number is even."""
    pad = hop - length % hop
    if ((length + pad) // hop) % 2 == 0:
        pad += hop
    return length + pad


def _int(cfg, key, lo, hi) -> int:
    value = cfg.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise DeFormerConfigError(f"{key} must be a whole number")
    if not lo <= value <= hi:
        raise DeFormerConfigError(f"{key} = {value} is outside {lo} to {hi}")
    return int(value)


def _number(cfg, key, lo, hi) -> float:
    value = cfg.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        raise DeFormerConfigError(f"{key} must be a number")
    if not lo <= value <= hi:
        raise DeFormerConfigError(f"{key} = {value} is outside {lo} to {hi}")
    return float(value)


def _list(cfg, key, kind, lo, hi, min_len=1, max_len=MAX_BANDS) -> tuple:
    value = cfg.get(key)
    if not isinstance(value, (list, tuple)) or not min_len <= len(value) <= max_len:
        raise DeFormerConfigError(f"{key} must be a list of {min_len} to {max_len} values")
    out = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float) if kind is float else int) or item != item:
            raise DeFormerConfigError(f"{key} holds a value of the wrong type")
        if not lo <= item <= hi:
            raise DeFormerConfigError(f"{key} holds {item}, outside {lo} to {hi}")
        out.append(kind(item))
    return tuple(out)


@dataclass(frozen=True)
class DeFormerConfig:
    sources: tuple[str, ...]
    sample_rate: int
    audio_channels: int
    segment_samples: int
    dims: tuple[int, ...]
    nfft: int
    hop_size: int
    band_ratios: tuple[float, ...]
    band_strides: tuple[int, ...]
    band_kernels: tuple[int, ...]
    band_depths: tuple[int, ...]
    band_compress: tuple[float, ...]
    conv_kernel: int
    slot_width: int
    n_demix_layers: int
    mlp_ratio: float

    @property
    def num_sources(self) -> int:
        return len(self.sources)

    @classmethod
    def from_mapping(cls, cfg) -> "DeFormerConfig":
        """Checked: raises DeFormerConfigError with the reason for anything out of place."""
        if not isinstance(cfg, dict):
            raise DeFormerConfigError("the config is not a table")
        missing = [k for k in CONFIG_KEYS if k not in cfg]
        if missing:
            raise DeFormerConfigError(f"the config has no {', '.join(missing)}")
        sources = cfg.get("sources")
        if (not isinstance(sources, (list, tuple)) or not 1 <= len(sources) <= MAX_SOURCES
                or not all(isinstance(s, str) and 0 < len(s) <= 64 and s.isprintable() for s in sources)
                or len({s.lower() for s in sources}) != len(sources)):
            raise DeFormerConfigError(f"sources must be 1 to {MAX_SOURCES} different short names")
        sample_rate = _int(cfg, "sample_rate", 8000, 192000)
        channels = _int(cfg, "audio_channels", 1, 2)
        segment = _int(cfg, "segment_samples", 1024, 60 * 192000)
        dims = _list(cfg, "dims", int, 1, MAX_DIM, 2, MAX_LEVELS + 1)
        if dims[0] != 2 * channels:
            raise DeFormerConfigError("dims must start with two values per audio channel")
        nfft = _int(cfg, "nfft", 32, 16384)
        if nfft % 2:
            raise DeFormerConfigError("nfft must be even")
        hop = _int(cfg, "hop_size", 8, nfft)
        ratios = _list(cfg, "band_ratios", float, 1e-6, 1.0)
        bands = len(ratios)
        strides = _list(cfg, "band_strides", int, 1, 64, bands, bands)
        kernels = _list(cfg, "band_kernels", int, 1, 128, bands, bands)
        depths = _list(cfg, "band_depths", int, 0, 32, bands, bands)
        compress = _list(cfg, "band_compress", float, 0.01, 1024.0, bands, bands)
        if abs(sum(ratios) - 1.0) > 1e-3:
            raise DeFormerConfigError("band_ratios must add up to 1")
        out = cls(
            sources=tuple(sources), sample_rate=sample_rate, audio_channels=channels, segment_samples=segment,
            dims=dims, nfft=nfft, hop_size=hop, band_ratios=ratios, band_strides=strides, band_kernels=kernels,
            band_depths=depths, band_compress=compress, conv_kernel=_int(cfg, "conv_kernel", 1, 63),
            slot_width=_int(cfg, "slot_width", 4, MAX_DIM), n_demix_layers=_int(cfg, "n_demix_layers", 0, 64),
            mlp_ratio=_number(cfg, "mlp_ratio", 0.1, 16.0))
        out.check_layout()
        return out

    def check_layout(self) -> None:
        """Walk the levels: every band keeps at least one bin, every mixer one channel, and every
        width has a head layout. Also refuses a network far bigger than any real model."""
        for width in (self.slot_width, *self.dims[1:]):
            heads_for(width)
        bins = self.nfft // 2 + 1
        for level in range(len(self.dims) - 1):
            channels = self.dims[level + 1]
            sizes = band_sizes(bins, self.band_ratios)
            if min(sizes) < 1:
                raise DeFormerConfigError("a band has no frequency bins left")
            after = []
            for n, k, s, cp in zip(sizes, self.band_kernels, self.band_strides, self.band_compress):
                if int(channels / cp) < 1:
                    raise DeFormerConfigError("band_compress leaves a mixer with no channels")
                total = k - 1 if s == 1 else (-n) % s
                if n + total < k:
                    raise DeFormerConfigError("a band is narrower than its kernel")
                m = (n + total - k) // s + 1
                if (m - 1) * s + k < n:
                    raise DeFormerConfigError("a band cannot be rebuilt to its width")
                after.append(m)
            bins = sum(after)
        if self.parameter_estimate() > MAX_PARAMETERS:
            raise DeFormerConfigError("the config describes a network far bigger than any DeFormer model")

    def parameter_estimate(self) -> int:
        d, w, k = self.dims, self.slot_width, self.num_sources
        total = 0
        for i in range(len(d) - 1):
            total += sum(d[i] * d[i + 1] * kk for kk in self.band_kernels) * 2 + 9 * d[i + 1] ** 2
            total += sum(dep * 4 * d[i + 1] * d[i + 1] for dep in self.band_depths)
        total += (8 + 2 * self.mlp_ratio) * w * w * self.n_demix_layers + 2 * k * w * d[-1]
        total += sum((6 + 2 * self.mlp_ratio) * x * x for x in d[1:])
        return int(total)

    def as_dict(self) -> dict:
        return {key: (list(v) if isinstance(v, tuple) else v) for key in CONFIG_KEYS for v in [getattr(self, key)]}


# ------------------------------------------------------------------------------------------- the three file forms
# The values the published models use: a field a file leaves out takes these, unless the shapes of
# its weights say otherwise (the widths, the depths, the kernels and the number of stems are read from
# them). The stems are the twelve of the published models in their order.
DEFAULTS = {
    "sources": ["drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar", "wind", "pitched_perc", "keys", "sitar",
                "sfx", "strings"],
    "sample_rate": 44100, "audio_channels": 2, "segment_samples": 176400, "dims": [4, 240, 480, 960], "nfft": 4096,
    "hop_size": 1024, "band_ratios": [0.175, 0.392, 0.433], "band_strides": [1, 4, 16], "band_kernels": [3, 4, 16],
    "band_depths": [3, 2, 1], "band_compress": [4, 4, 4], "conv_kernel": 3, "slot_width": 896, "n_demix_layers": 6,
    "mlp_ratio": 4.0,
}
# fields a training config has that only decide how training ran: ignored without a word
TRAINING_ONLY = frozenset({"n_checkpointed", "checkpoint_fusion"})
# the entries a bare state dict is found under, and the prefixes training wrappers put on every name
STATE_KEYS = ("model", "state_dict", "model_state_dict", "state")
PREFIXES = ("module.", "_orig_mod.")


def _is_tensor_dict(d) -> bool:
    import torch

    return isinstance(d, dict) and bool(d) and all(isinstance(v, torch.Tensor) for v in list(d.values())[:16])


def strip_prefixes(state: dict) -> dict:
    """Without the ``module.`` and ``_orig_mod.`` prefixes DataParallel and torch.compile add to every name."""
    changed = True
    while changed and state:
        changed = False
        for prefix in PREFIXES:
            if all(isinstance(k, str) and k.startswith(prefix) for k in state):
                state = {k[len(prefix):]: v for k, v in state.items()}
                changed = True
    return state


def split_checkpoint(obj) -> tuple[dict, dict | None]:
    """(state dict, the architecture fields the file carries or None) of any of the three forms: a
    release file (``config`` holds the fields), a training file (``config["model"]`` holds them, the
    optimizer and the rest are left alone), or bare weights."""
    if not isinstance(obj, dict) or not obj:
        raise DeFormerConfigError("the file holds no network weights")
    version = obj.get("format_version")
    if version is not None and (isinstance(version, bool) or version != FORMAT_VERSION):
        raise DeFormerConfigError(f"the checkpoint's format_version {version!r} is not one UVR reads")
    if _is_tensor_dict(obj):
        return strip_prefixes(obj), None
    state = next((obj[k] for k in STATE_KEYS if _is_tensor_dict(obj.get(k))), None)
    if state is None:
        raise DeFormerConfigError("the file holds no network weights")
    raw = obj.get("config")
    if isinstance(raw, dict) and isinstance(raw.get("model"), dict):
        raw = raw["model"]                                  # a training file: config["model"]
    return strip_prefixes(state), (raw if isinstance(raw, dict) else None)


def _count(shapes, prefix_fmt, start=0) -> int:
    n = start
    while any(k.startswith(prefix_fmt.format(n)) for k in shapes):
        n += 1
    return n


def from_shapes(shapes: dict) -> dict:
    """The fields the weights decide, read from the tensor shapes (name to shape)."""
    try:
        levels = _count(shapes, "encoder.{}.")
        bands = _count(shapes, "encoder.0.band_convs.{}.")
        if not levels or not bands:
            raise KeyError("encoder")
        first = shapes["encoder.0.band_convs.0.weight"]
        dims = [int(first[1])] + [int(shapes[f"encoder.{i}.merge.weight"][0]) for i in range(levels)]
        k, _, _, width = (int(v) for v in shapes["bottleneck.embed"])
        hidden = int(shapes["bottleneck.blocks.0.mlp.mlp.0.weight"][0]) if "bottleneck.blocks.0.mlp.mlp.0.weight" in shapes \
            else int(shapes["fusions.0.mlp.mlp.0.weight"][0]) * width // dims[-1]
        depths, compress = [], []
        for b in range(bands):
            depth = _count(shapes, f"encoder.0.band_mixers.{b}.layers.{{}}.")
            depths.append(depth)
            if depth:
                compress.append(dims[1] / int(shapes[f"encoder.0.band_mixers.{b}.layers.0.depthwise.weight"][0]))
            else:
                compress.append(None)
        conv = next((int(v[2]) for n, v in shapes.items() if n.endswith(".layers.0.expand.weight")), None)
        out = {
            "audio_channels": dims[0] // 2 if dims[0] in (2, 4) else None,
            "dims": dims, "slot_width": width, "n_demix_layers": _count(shapes, "bottleneck.blocks.{}."),
            "band_kernels": [int(shapes[f"encoder.0.band_convs.{b}.weight"][2]) for b in range(bands)],
            "band_depths": depths, "mlp_ratio": hidden / width, "num_sources": k,
        }
        if all(cp is not None for cp in compress):
            out["band_compress"] = compress
        if conv is not None:
            out["conv_kernel"] = conv
        return out
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as e:
        raise DeFormerConfigError("the weights are not a whole DeFormer network") from e


def resolve_config(raw: dict | None, shapes: dict, log=None) -> DeFormerConfig:
    """The checked config of a file: its own fields, the shapes for what it leaves out, the defaults
    for the rest. A field the network does not have is ignored (and logged): the strict load of the
    weights afterwards still refuses a file it would change."""
    raw = dict(raw or {})
    unknown = sorted(k for k in raw if k not in CONFIG_KEYS and k not in TRAINING_ONLY)
    if unknown and log is not None:
        log.info("DeFormer config: ignored fields the network does not have: %s", ", ".join(map(str, unknown)))
    cfg = {k: raw[k] for k in CONFIG_KEYS if k in raw and raw[k] is not None}
    read = from_shapes(shapes)
    for key, value in read.items():
        if key != "num_sources" and key not in cfg and value is not None:
            cfg[key] = value
    if "sources" not in cfg:
        if read["num_sources"] != len(DEFAULTS["sources"]):
            raise DeFormerConfigError(f"the file names no stems and its network makes {read['num_sources']}, "
                                      "so the stem names are missing (put its config beside it)")
        cfg["sources"] = list(DEFAULTS["sources"])
    for key, value in DEFAULTS.items():
        cfg.setdefault(key, value)
    bands = len(cfg["band_kernels"])
    for key in ("band_ratios", "band_strides", "band_compress", "band_depths"):
        if isinstance(cfg[key], (list, tuple)) and len(cfg[key]) != bands:
            if key in raw:
                raise DeFormerConfigError(f"{key} does not have one value per band")
            raise DeFormerConfigError(f"the file has {bands} bands and no {key} for them (put its config beside it)")
    out = DeFormerConfig.from_mapping(cfg)
    if out.num_sources != read["num_sources"]:
        raise DeFormerConfigError(f"the config names {out.num_sources} stems, the weights make {read['num_sources']}")
    # the sizes must be the weights' own before anything is built: a small file that claims a huge
    # network would otherwise fill the memory first and fail afterwards
    for key in ("dims", "slot_width", "n_demix_layers", "band_kernels", "band_depths"):
        value = getattr(out, key)
        if (list(value) if isinstance(value, tuple) else value) != read[key]:
            raise DeFormerConfigError(f"the config's {key} is not the weights' own")
    if abs(out.mlp_ratio - read["mlp_ratio"]) > 0.01 + 1.0 / out.slot_width:
        raise DeFormerConfigError("the config's mlp_ratio is not the weights' own")
    return out


def config_of_checkpoint(obj, fallback: dict | None = None, log=None) -> DeFormerConfig:
    """The checked config of a loaded DeFormer file of any form. ``fallback`` holds the fields when the
    file has none (a yaml beside bare weights, or the yaml UVR wrote at install)."""
    state, raw = split_checkpoint(obj)
    shapes = {k: tuple(v.shape) for k, v in state.items()}
    return resolve_config(raw if raw is not None else fallback, shapes, log=log)
