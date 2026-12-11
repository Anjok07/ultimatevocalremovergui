"""Waveforms for the Input Manager and the Finished Results player.

``peaks``: a track as a few thousand (min, max) pairs, computed in one pass.
``cache``: the envelopes and durations of files, analyzed off the GUI thread
and kept while the file is unchanged, with the track on screen first.
``view``: the widgets that draw an envelope with a playhead, follow the
mouse, seek on a click, scrub on a drag, and (``RangeWaveformView``) carry
In and Out handles for a processing range.
"""
