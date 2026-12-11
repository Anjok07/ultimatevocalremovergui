"""Architecture backends. One module per family, each a Separator subclass."""
from __future__ import annotations

from uvr6 import constants as c


def separator_for(model_data, process_data, **kwargs):
    """UVR5 picked the separator class in three places. One place now."""
    if model_data.process_method == c.VR_ARCH_TYPE:
        from uvr6.inference.backends.vr import VRSeparator

        return VRSeparator(model_data, process_data, **kwargs)
    if model_data.process_method == c.MDX_ARCH_TYPE:
        if model_data.is_mdx_c:
            from uvr6.inference.backends.mdxc import MDXCSeparator

            return MDXCSeparator(model_data, process_data, **kwargs)
        from uvr6.inference.backends.mdx import MDXSeparator

        return MDXSeparator(model_data, process_data, **kwargs)
    if model_data.process_method == c.DEMUCS_ARCH_TYPE:
        from uvr6.inference.backends.demucs import DemucsSeparator

        return DemucsSeparator(model_data, process_data, **kwargs)
    raise ValueError(f"No backend for process method {model_data.process_method!r}")
