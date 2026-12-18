"""Phase Swapper (UVR5 AudioTools.phase_repair_inputs).

The target keeps its magnitudes and takes the reference's phase, blended
by frequency between the low and high cut offs, as strongly as the Scale Factor says
(spec_utils.transfer_magnitude_phase). Written as ``{target}_(Corrected).wav``.
"""
from __future__ import annotations

import os

from uvr6.audio import spec_utils
from uvr6.inference import timing
from uvr6.inference.outputs import StemOutput
from uvr6.inference.progress import CancelToken, ProgressReporter
from uvr6.settings import Settings
from uvr6.tools import ToolOptions, command_text
from uvr6.translate import tr


def phase_repair_inputs(settings: Settings, audio_inputs: tuple[str, str], export_dir: str,
                        reporter: ProgressReporter, cancel: CancelToken,
                        options: ToolOptions | None = None) -> list[StemOutput]:
    options = options or ToolOptions.from_settings(settings)
    cancel.check()

    target = audio_inputs[0]
    reference = audio_inputs[1]
    audio_file_base = os.path.splitext(os.path.basename(target))[0]
    # read as the start check reads them: a stored "500.0" (settings.json, a preset, the command
    # line) is a valid value
    phase_low_cutoff_val = int(float(settings.phase_low_cutoff))
    phase_high_cutoff_val = int(float(settings.phase_high_cutoff))
    scale_factor = float(settings.phase_scale_factor)

    command_text(reporter, tr("Processing... "))
    # a reference shorter than the target leaves the target's end with no phase to borrow, which
    # sounds distorted there (UVR5 does the same): said, not refused
    try:
        from uvr6.audio.io import get_duration

        gap = get_duration(target) - get_duration(reference)
    except Exception:  # noqa: BLE001 (the note is a courtesy, never a reason to stop)
        gap = 0.0
    if gap > 0.5:
        command_text(reporter, tr("Note: The reference is {gap:.1f} seconds shorter than the target. The end of the target "
                                  "has no phase to borrow and can sound distorted there. A reference at least as long as "
                                  "the target avoids this.\n").format(gap=gap))

    save_path = os.path.join(export_dir, f"{options.is_testing_audio}{audio_file_base}_(Corrected).wav")
    with timing.stage(timing.PROCESS):
        modified_audio, target_sr = spec_utils.transfer_magnitude_phase(reference, target, low_cutoff=phase_low_cutoff_val,
                                                                        high_cutoff=phase_high_cutoff_val, cancel=cancel.check,
                                                                        scale_factor=scale_factor)

    # The output keeps the target's magnitudes by definition: the output levels are bypassed on purpose
    # (see uvr6.inference.finishing), the format, the conflict policy and the safe write still apply.
    final_path = options.write_raw(save_path, modified_audio.T, target_sr, label="Corrected", source_path=target)
    return [StemOutput(source_path=target, stem="Corrected", path=final_path)] if final_path else []
