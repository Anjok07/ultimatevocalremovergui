"""The page keys of the Settings Guide, importable by every window without importing the dialog.

The keys stay English (the help window, the drawers' "More ... Settings..." links and the error
texts refer to them), the sidebar shows ``tr(key)``.
"""
from __future__ import annotations

PAGE_GENERAL = "General"
PAGE_DOWNLOADS = "Download Center"
PAGE_MODELS = "Installed Models"
PAGE_VR = "VR Architecture"
PAGE_MDX = "MDX-Net"
# MDX23C, BS-Roformer, Mel-Band Roformer, SCNet and Bandit: their own page
# (UVR5 kept them on the MDX-Net page)
PAGE_ROFORMER = "Roformer & MDX23C"
PAGE_DEMUCS = "Demucs"
PAGE_ENSEMBLE = "Ensemble"
PAGE_SECONDARY = "Secondary Models"
PAGE_PREPROC = "Pre-process & Vocal Split"
PAGE_ALIGN = "Align Inputs"
# the Rubber Band options of Time Stretch, Change Pitch and AutoMashup
PAGE_TIME_PITCH = "Time Stretch & Pitch"
PAGE_PROCESS_LOG = "Process Log"
PAGE_ERROR = "Error Log"
PAGES = [PAGE_GENERAL, PAGE_DOWNLOADS, PAGE_MODELS, PAGE_VR, PAGE_MDX, PAGE_ROFORMER, PAGE_DEMUCS, PAGE_ENSEMBLE, PAGE_SECONDARY,
         PAGE_PREPROC, PAGE_ALIGN, PAGE_TIME_PITCH, PAGE_PROCESS_LOG, PAGE_ERROR]
# the name the page had in earlier versions, so a saved deep link still opens it
PAGE_ALIASES = {"Align Tool": PAGE_ALIGN}


def page_key(name: str) -> str:
    """A page key as the sidebar knows it (an old name is mapped to the page it became)."""
    return PAGE_ALIASES.get(name, name)


__all__ = ["PAGE_GENERAL", "PAGE_DOWNLOADS", "PAGE_MODELS", "PAGE_VR", "PAGE_MDX", "PAGE_ROFORMER", "PAGE_DEMUCS", "PAGE_ENSEMBLE", "PAGE_SECONDARY",
           "PAGE_PREPROC", "PAGE_ALIGN", "PAGE_TIME_PITCH", "PAGE_PROCESS_LOG", "PAGE_ERROR", "PAGES", "PAGE_ALIASES", "page_key"]
