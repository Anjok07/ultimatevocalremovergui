"""AutoMashup, an automatic remix engine, ported into UVR6.

UVR6 runs its Remix mode as the AutoMashup Audio Tool (uvr6.tools.automashup_tool): one
main track keeps its whole structure, and parts of the other songs are layered into it
where they fit. The analysis, matching and mixing code is the original engine's, kept as it was with
these changes for UVR:

- only the modules Remix mode needs (the transition, mashup, song builder and cover
  renderers and both of the original interfaces are left out)
- decoding through UVR's own decoder, stretching through UVR's Rubber Band runner (with
  the built-in phase vocoder as the fallback), so no extra library is needed
- nothing is written to a settings file, log file or analysis cache of its own
- per remix track levels (``render_remix(..., donor_gain_db=...)``)

Nothing here imports Qt.
"""
