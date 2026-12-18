"""The rotary position step of the Roformers, with one guard for Apple's MPS.

``RotaryEmbedding`` here is the ``rotary_embedding_torch`` package's own class. Nothing about its
weights, its buffers or its numbers is changed, and a network that takes it from here loads and
saves the very same state dict.

The one thing more: on Apple's MPS (torch 2.11.0, macOS 14.3, measured on 15 December 2026) the
package's ``rotate_queries_or_keys`` gave wrong numbers, and other wrong numbers every time, when
the tensor it was given was a view into a block of more than 2 GiB. A Roformer cuts q, k and v as
views out of the one block its ``to_qkv`` layer makes, and at a Batch Size of 8 that block is
larger than 2 GiB (480 rows x 801 frames x 1,536 numbers x 4 bytes for a Mel-Band Roformer). The
stems were then some 2,000 steps of 16 bit off with no error. At a Batch Size of 7 and below the
block is smaller and everything was right. Given a tidy copy in place of the view, the step was
right at a Batch Size of 8 and 12 (0.0 to 0.4 steps of 16 bit from the CPU).

So a view on MPS into a block of ``MPS_VIEW_LIMIT`` bytes or more is copied first. Anything
smaller, and every tensor on another device, goes to the package's own lines as it is, so Windows
and the default Batch Size run exactly what they ran before.
"""
import torch
from rotary_embedding_torch import RotaryEmbedding as _PackageRotaryEmbedding

MPS_VIEW_LIMIT = 2 ** 31     # bytes of the block a view looks into


def tidy_for_mps(t: torch.Tensor) -> torch.Tensor:
    """``t`` itself, or a tidy copy of it when it is a view on MPS into a block of MPS_VIEW_LIMIT bytes or more."""
    if t.device.type == "mps" and not t.is_contiguous() and t.untyped_storage().nbytes() >= MPS_VIEW_LIMIT:
        return t.contiguous()
    return t


class RotaryEmbedding(_PackageRotaryEmbedding):
    """The package's class. Only ``rotate_queries_or_keys`` looks at its tensor first (see above)."""

    def rotate_queries_or_keys(self, t, *args, **kwargs):
        return super().rotate_queries_or_keys(tidy_for_mps(t), *args, **kwargs)
