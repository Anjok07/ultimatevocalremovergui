"""Capability-aware device helpers for the vendored networks.

UVR5's networks treated every device that was not CUDA as an "other GPU"
and moved their STFT, complex arithmetic and iSTFT to the CPU, because
the MPS backend of 2022 could not run them. UVR6 asks
``uvr6.inference.capabilities`` per operation instead, so Apple Silicon
keeps its spectral work on the GPU while torch-directml keeps the CPU
detour it still needs. The vendored code keeps its structure: each site
computes a "do this on the CPU" flag with ``cpu_for`` and then runs the
same torch calls it always ran, on the CPU or on the device. Nothing in
the math changes, only where it runs.

``sdp_kernel`` replaces the deprecated ``torch.backends.cuda.sdp_kernel``
context manager used by the RoFormer attention with the backend list it
expands to, so the networks keep working when torch removes the old name.
"""
from __future__ import annotations

from functools import lru_cache

import torch

from uvr6.inference import capabilities as caps


def cpu_for(device, *ops: str) -> bool:
    """True when any of ``ops`` must run on the CPU for tensors on ``device``.

    ``ops`` are the names from ``capabilities.OPS``: "stft", "istft",
    "complex" and "fft".
    """
    return any(caps.needs_cpu(device, op) for op in ops)


@lru_cache(maxsize=None)
def _complex_scatter_add(dev_type: str) -> bool:
    """``scatter_add_`` with complex tensors on this kind of device, tried once with three numbers.

    A Mel-Band Roformer adds its band masks up that way. Apple's MPS stops there ("scatter(): Yet
    not supported for complex") although it runs the STFT, the complex multiply and the iSTFT,
    which is all the capability table asks about. The CPU and CUDA are not tried, they have it.
    torch-directml is not tried either: its spectral steps are on the CPU already.
    """
    if dev_type in caps.ALWAYS:
        return True
    if dev_type in caps.NEVER:
        return False
    try:
        device = torch.device(dev_type)
        index = torch.tensor([[0, 1, 1]], device=device)
        ones = torch.ones(1, 3, device=device)
        source = torch.complex(ones, 2 * ones)
        summed = torch.zeros(1, 2, dtype=source.dtype, device=device).scatter_add_(1, index, source)
        return torch.view_as_real(summed).cpu().tolist() == [[[1.0, 2.0], [2.0, 4.0]]]
    except Exception:
        return False


def complex_scatter_add(device) -> bool:
    """Whether ``scatter_add_`` takes complex tensors on ``device`` (see ``_complex_scatter_add``).
    Asked once per forward beside ``cpu_for``, and answered from the cache after the first time."""
    return _complex_scatter_add(caps.device_type(device))


@lru_cache(maxsize=None)
def _long_convolution(dev_type: str) -> bool:
    """A convolution whose result is over 65,536 samples long, tried once on this kind of device.

    torch 2.11.0 refuses it on MPS with macOS 14 ("Output channels > 65536 not supported at the MPS
    device."). With torch 2.2.2 it runs and its samples are right. Nothing but MPS is tried."""
    if dev_type != "mps":
        return True
    try:
        signal = torch.arange(70000, dtype=torch.float32).remainder(7).reshape(1, 1, -1)
        weight = torch.tensor([[[1.0, 2.0, 3.0]]])
        found = torch.nn.functional.conv1d(signal.to(dev_type), weight.to(dev_type)).cpu()
        return torch.equal(found, torch.nn.functional.conv1d(signal, weight))
    except Exception:
        return False


def long_convolution(device) -> bool:
    """Whether ``device`` takes a convolution with a long result (see ``_long_convolution``)."""
    return _long_convolution(caps.device_type(device))


def to_device(tensor: torch.Tensor, device, when: bool = True) -> torch.Tensor:
    """Move ``tensor`` to ``device`` when ``when`` is set, otherwise return it unchanged."""
    return tensor.to(device) if when else tensor


class HostWeightedBands:
    """A mixin for the mask estimation modules of the Bandit networks, whose per band frequency
    weights are float64 buffers (the checkpoints hold them in double, so they load in double).

    A device without float64 (Apple's MPS) cannot take those buffers, and ``model.to(device)``
    used to fail on the first of them, in UVR5 as well. With this mixin ``Module.to`` leaves the
    weights on the host for such a device (every other tensor moves) and ``accumulate_band``,
    the one place that uses them, runs that band's arithmetic on the host: the double multiply,
    the add in double and the rounding to the mask's dtype, the same operations in the same
    order as on a device that has float64. The network's own layers stay on the device.
    """

    WEIGHT_PREFIX = "freq_weights/"

    def _apply(self, fn, *args, **kwargs):
        weights = [b for name, b in self._buffers.items()
                   if name.startswith(self.WEIGHT_PREFIX) and b is not None and b.dtype == torch.float64]
        if weights:
            destination = fn(torch.zeros(1)).device     # where fn sends a tensor
            if not caps.supports(destination, "float64"):
                kept = {id(w) for w in weights}
                move = fn

                def fn(t):
                    return t if id(t) in kept else move(t)

                if destination.type != "cpu" and not getattr(self, "_host_bands_noted", False):
                    from uvr6.inference import process_log

                    self._host_bands_noted = True
                    process_log.LOG.line(f"compatibility: {destination.type} does not support the float64 band weights "
                                         "of this network. UVR kept them on the CPU with their band arithmetic and "
                                         "ran the network's layers on the device.")
        return super()._apply(fn, *args, **kwargs)

    @staticmethod
    def bands_on_host(device) -> bool:
        """Whether the weighted band arithmetic of a forward on ``device`` runs on the host:
        asked once per forward, before the band loop."""
        return not caps.supports(device, "float64")

    @staticmethod
    def accumulate_band(masks: torch.Tensor, fstart: int, fend: int, mask: torch.Tensor, fw: torch.Tensor,
                        on_host: bool = False) -> None:
        """``masks[:, :, fstart:fend, :] += mask * fw[:, None]`` (the band's float64 weights, a
        float32 or complex64 mask: the product and the sum in double, rounded into ``masks``),
        on the host when the weights stayed there."""
        if not on_host:
            masks[:, :, fstart:fend, :] += mask * fw[:, None]
            return
        band = masks[:, :, fstart:fend, :]
        fw = fw if fw.device.type == "cpu" else fw.cpu()
        masks[:, :, fstart:fend, :] = (band.cpu() + mask.cpu() * fw[:, None]).to(band.dtype).to(band.device)


def attention_math(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None):
    """Scaled dot product attention written out: the formula of torch's own math kernel
    (``torch.nn.functional.scaled_dot_product_attention``'s documented reference)."""
    import math

    scale = 1.0 / math.sqrt(q.size(-1)) if scale is None else scale
    weights = torch.matmul(q, k.transpose(-2, -1)) * scale
    if is_causal:
        keep = torch.ones(q.size(-2), k.size(-2), dtype=torch.bool, device=q.device).tril()
        weights = weights.masked_fill(~keep, float("-inf"))
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            weights = weights.masked_fill(~attn_mask, float("-inf"))
        else:
            weights = weights + attn_mask
    weights = weights.softmax(dim=-1)
    if dropout_p > 0.0:
        weights = torch.dropout(weights, dropout_p, train=True)
    return torch.matmul(weights, v)


_torch_sdpa = None
# DirectML holds no tensor of 4 GB or more ("The parameter is incorrect."): a BS-Roformer's attention
# weights over 62 bands are 62 x 8 x 1536 x 1536 floats, 4.7 GB. The batch is cut into pieces whose
# weights stay under this, each piece computed exactly as the whole would be.
DIRECTML_PIECE_BYTES = 1 << 30


def _attention_in_pieces(q, k, v, attn_mask, dropout_p, is_causal, scale):
    batch = q.shape[0] if q.dim() > 3 else 1
    per_item = q[0].numel() // q.size(-1) * k.size(-2) * q.element_size() if q.dim() > 3 else 0
    if q.dim() <= 3 or batch < 2 or per_item * batch <= DIRECTML_PIECE_BYTES or (
            attn_mask is not None and attn_mask.dim() > 2 and attn_mask.shape[0] not in (1, batch)):
        return attention_math(q, k, v, attn_mask, dropout_p, is_causal, scale)
    step = max(1, DIRECTML_PIECE_BYTES // max(1, per_item))
    pieces = []
    for start in range(0, batch, step):
        end = min(batch, start + step)
        mask = attn_mask
        if mask is not None and mask.dim() > 2 and mask.shape[0] == batch:
            mask = mask[start:end]
        pieces.append(attention_math(q[start:end], k[start:end], v[start:end], mask, dropout_p, is_causal, scale))
    return torch.cat(pieces, dim=0)


def pieces_on_directml(run, x: torch.Tensor, widest: int) -> torch.Tensor:
    """``run(x)``, for a layer whose batch items never meet and whose largest tensor is ``widest`` times
    its input. On a DirectML device a batch that would reach the limit above goes through in pieces (an
    Apollo chunk of 30 seconds stopped with "The parameter is incorrect."). Everywhere else, and for a
    batch that fits, it is the plain call."""
    if x.device.type != "privateuseone":
        return run(x)
    per_item = x[0].numel() * x.element_size() * widest
    if per_item * x.shape[0] <= DIRECTML_PIECE_BYTES:
        return run(x)
    step = max(1, DIRECTML_PIECE_BYTES // per_item)
    return torch.cat([run(x[start:start + step]) for start in range(0, x.shape[0], step)], dim=0)


def use_math_attention_on_directml() -> None:
    """torch-directml cannot run ``scaled_dot_product_attention``: every Roformer stopped with
    "The parameter is incorrect." on a DirectML device. Once DirectML is loaded,
    the function is wrapped so that tensors on a DirectML device (``privateuseone``) take
    ``attention_math``, and every other device calls torch's own function exactly as before."""
    global _torch_sdpa
    import torch.nn.functional as F

    if _torch_sdpa is not None:
        return
    _torch_sdpa = F.scaled_dot_product_attention

    def scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
                                     scale=None, **kwargs):
        if query.device.type == "privateuseone":
            return _attention_in_pieces(query, key, value, attn_mask, dropout_p, is_causal, scale)
        if scale is not None:
            kwargs["scale"] = scale
        return _torch_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kwargs)

    F.scaled_dot_product_attention = scaled_dot_product_attention

    # torch-directml returns wrong values from a constant pad whose amounts are all zero
    # (every full length chunk of an HTDemucs trained in MSST came out wrong, the
    # padded last chunks right, and the stems were 3 dB from the CPU's). A pad of nothing is the
    # tensor itself, so on a DirectML device it is a copy. Every other pad goes to torch as before.
    torch_pad = F.pad

    def pad(input, pad, mode="constant", value=None):
        if (input.device.type == "privateuseone" and mode == "constant"
                and all(int(amount) == 0 for amount in pad)):
            return input.clone()
        return torch_pad(input, pad, mode=mode, value=value)

    F.pad = pad

    # torch-directml ends the whole process (an access violation, no error to catch) on torch.flip: the
    # rotary embedding of Apollo and SCNet Roformer. Picking the rows in reverse order is the same copy.
    torch_flip, tensor_flip = torch.flip, torch.Tensor.flip

    def flip(input, dims):
        if input.device.type == "privateuseone":
            return flip_by_index(input, dims)
        return torch_flip(input, dims)

    def method_flip(self, *dims, **kwargs):
        if self.device.type == "privateuseone":
            return flip_by_index(self, kwargs.get("dims", dims))
        return tensor_flip(self, *dims, **kwargs)

    torch.flip = flip
    torch.Tensor.flip = method_flip


def flip_by_index(tensor: torch.Tensor, dims) -> torch.Tensor:
    """``torch.flip`` written with ``index_select``: the same values in the same places."""
    if isinstance(dims, int):
        dims = (dims,)
    elif len(dims) == 1 and not isinstance(dims[0], int):
        dims = dims[0]          # tensor.flip([0, 1])
    for dim in dims:
        order = torch.arange(tensor.shape[dim] - 1, -1, -1)
        tensor = tensor.index_select(dim, order.to(tensor.device))
    return tensor


def mps_to_cpu(*tensors: torch.Tensor) -> tuple:
    """Tensors that are on Apple's MPS, on the CPU, read after the device has finished its work.

    The Roformers do their attention step on the CPU when their tensors are on MPS (see
    ``mps_attention`` below, ``Attend.forward`` in ``roformer/attend.py`` and ``attend_new.py``,
    and ``variants/_pope.py``): torch's attention on MPS gave some of them other numbers than
    the CPU (one BS-Roformer with 63 bands and 751 frames was some 2,000 steps of 16 bit away in
    every second), and the Polarformers gave another sound altogether.

    Why the device is told to finish first: on Apple Silicon and through Rosetta, the output of a
    Linear layer read back straight away came back wrong at times (22 of 300 reads with torch
    2.11.0, 121 of 300 with torch 2.2.2, macOS 14.3). Read as the rearranged views the attention
    gets, or after ``torch.mps.synchronize()``, it was right every time (300 of 300).
    Tensors that are on the CPU already are given back as they are and nothing is waited for.
    """
    if any(tensor.device.type == "mps" for tensor in tensors):
        torch.mps.synchronize()
    return tuple(tensor.cpu() for tensor in tensors)


def mps_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """The attention of a Mel-Band Roformer whose tensors are on Apple's MPS: computed on the CPU
    with torch's own function, the result moved back to the device. The network's layers stay
    on the device.

    On MPS, torch's ``scaled_dot_product_attention`` gave that network other numbers than the CPU
    from its second chunk on: the first chunk right, the later ones 158 to 850 steps of 16 bit
    away where the stem peaks at 17,932 (measured with torch 2.11.0 on Apple Silicon and with
    torch 2.2.2, both on macOS 14.3). The written-out formula on the device was right with the one
    torch and wrong with the other. On the CPU it is the CPU's result with both, every chunk.
    Only the Mel-Band Roformers call this, and only for MPS tensors.
    """
    import torch.nn.functional as F

    device = q.device
    q, k, v = mps_to_cpu(q, k, v)
    return F.scaled_dot_product_attention(q, k, v).to(device)


def sdp_kernel(enable_flash: bool = True, enable_math: bool = True, enable_mem_efficient: bool = True,
               enable_cudnn: bool = True):
    """Scaled dot product attention backend selector, same semantics as the deprecated
    ``torch.backends.cuda.sdp_kernel`` (which is a thin wrapper over this list)."""
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:  # torch < 2.3
        return torch.backends.cuda.sdp_kernel(enable_flash=enable_flash, enable_math=enable_math,
                                              enable_mem_efficient=enable_mem_efficient)
    try:
        from uvr6.inference import amd_setup

        if amd_setup.math_attention_only():
            # the AMD build on Windows: the fast kernels do not run float32 there
            return sdpa_kernel([SDPBackend.MATH])
    except ImportError:
        pass
    backends = []
    if enable_flash:
        backends.append(SDPBackend.FLASH_ATTENTION)
    if enable_mem_efficient:
        backends.append(SDPBackend.EFFICIENT_ATTENTION)
    if enable_math:
        backends.append(SDPBackend.MATH)
    if enable_cudnn and hasattr(SDPBackend, "CUDNN_ATTENTION"):
        backends.append(SDPBackend.CUDNN_ATTENTION)
    return sdpa_kernel(backends)
