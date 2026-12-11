"""Matchering (UVR5 AudioTools.match_inputs).

The target is mastered to the reference's loudness, frequency response,
peak and stereo width with the matchering library. UVR5 shipped a patched
copy whose ``save_audiofile(path, wav_set)`` was ``Result(path, subtype)``.
The PyPI package (2.0.6) has the same Result class, so that is used
directly. matchering is imported lazily so the rest of UVR6 runs without it.
"""
from __future__ import annotations

import logging
import os
from contextlib import contextmanager

from uvr6.inference import timing
from uvr6.inference.outputs import StemOutput
from uvr6.inference.progress import CancelToken, ProgressReporter
from uvr6.settings import Settings
from uvr6.tools import ToolOptions, command_text
from uvr6.translate import tr, tr_noop

log = logging.getLogger(__name__)

MATCHERING_TOO_LONG_TEXT = tr_noop("Matchering works on files of up to 15 minutes. One of the two files is longer. "
                            "Cut it to the part you want matched and try again.")
MATCHERING_SAME_FILE_TEXT = tr_noop("The target and the reference are the same audio, so there is nothing to match. "
                             "Choose a different reference.")
MATCHERING_MAY_CLIP_TEXT = tr_noop("With Use Limiter and Normalize Result both off on the Align Inputs page, the result can go above full scale and clip "
                                    "in a fixed point WAV type. Choose a float WAV Type on the General page to keep the "
                                    "peaks.")
FLOAT_SUBTYPES = ("FLOAT", "DOUBLE")


def result_options(settings: Settings) -> dict:
    """The switches of ``matchering.Result`` from the settings. The defaults (both on) are the
    library's own.

    limiter on: the library's limiter brings the matched signal under full scale (Normalize is not
    used). limiter off, Normalize on: the matched signal is scaled so its peak sits just under full
    scale. Both off: the matched signal as it is, which may pass full scale."""
    return {"use_limiter": bool(settings.get("matchering_limiter", True)),
            "normalize": bool(settings.get("matchering_normalize", True))}


MATCHERING_TARGET_TOO_SHORT_TEXT = tr_noop("The target file is too short for Matchering to measure. Please choose a longer "
                                           "file and try again.")
MATCHERING_REFERENCE_TOO_SHORT_TEXT = tr_noop("The reference file is too short for Matchering to measure. Please choose a "
                                              "longer file and try again.")
MATCHERING_SILENT_TEXT = tr_noop("One of the two files is silent, so Matchering has nothing to measure. Please check that "
                                 "the target and the reference both have sound in them, then try again.")


def friendly_error(error: BaseException) -> str | None:
    """The plain sentence for the refusals of the library a user can run into, else None: a file
    longer than 15 minutes, the same audio twice, a file too short to measure, and a
    silent file (the library takes the logarithm of its level, which fails on zero)."""
    text = f"{type(error).__name__} {error}".lower()
    # a file error carries a path, and a word of it ("Equalized mix.wav", a folder named "Same") must
    # not read as one of the library's refusals
    if isinstance(error, OSError) or "libsndfile" in text or "soundfile" in text:
        return None
    if "length" in text and ("exceed" in text or "maximum" in text or "too long" in text or "max" in text):
        return MATCHERING_TOO_LONG_TEXT
    if "length" in text and ("too small" in text or "too short" in text):
        return MATCHERING_REFERENCE_TOO_SHORT_TEXT if "reference" in text else MATCHERING_TARGET_TOO_SHORT_TEXT
    if "same" in text or "equal" in text or "identical" in text:
        return MATCHERING_SAME_FILE_TEXT
    if isinstance(error, ValueError) and "math domain error" in text:
        return MATCHERING_SILENT_TEXT
    return None


# shown through tr() in the start check (uvr6.tools.runner.validate_tool_job), raised in English
MATCHERING_MISSING_TEXT = tr_noop("Matchering is missing from this installation. Please reinstall UVR. If you run UVR "
                                  "from its source code, install it with: pip install matchering")


def import_matchering():
    try:
        import matchering as match
    except ImportError as e:
        raise RuntimeError(MATCHERING_MISSING_TEXT) from e
    return match


def prepare_input(path: str, export_dir: str) -> tuple[str, str | None, bool]:
    """What matchering should read for ``path``: (the path, a temporary file to remove afterwards or
    None, whether FFmpeg decoded it). A WAV, FLAC, MP3 or other file libsndfile reads with one or two
    channels is read by matchering itself. Two cases matchering cannot handle itself get
    a temporary WAV:

    - a format libsndfile cannot read (M4A, AAC and the like): matchering calls a bare ``ffmpeg``,
      which only works when one is on the PATH. UVR's own FFmpeg makes the same 16 bit WAV
      matchering's ``ffmpeg -i file temp.wav`` makes, so the audio matchering reads is the same.
    - more than two channels: matchering refuses the file. The first two are kept, the rule every
      other tool follows (uvr6.audio.io), written as 64 bit float so the samples are exactly the ones
      matchering would have read."""
    import subprocess

    import soundfile as sf

    from uvr6.audio.output import remove_quietly, temp_path_beside
    from uvr6.platform import find_ffmpeg, subprocess_no_window_flags

    try:
        channels = int(sf.info(path).channels)
    except Exception:  # noqa: BLE001 (not a format libsndfile reads)
        channels = 0
    if 0 < channels <= 2:
        return path, None, False
    temp = None
    decoded = False
    source = path
    if channels == 0:
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            return path, None, False     # matchering tries its own way and reports the file it cannot load
        temp = temp_path_beside(os.path.join(export_dir, "matchering_input.wav"))
        try:
            subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-y", "-i", path, temp], capture_output=True, check=True,
                           creationflags=subprocess_no_window_flags())
            channels = int(sf.info(temp).channels)
        except (OSError, subprocess.CalledProcessError, RuntimeError) as e:
            log.debug("FFmpeg could not decode %s for Matchering: %s", path, e)
            remove_quietly(temp)
            return path, None, False
        source, decoded = temp, True
    if channels > 2:
        try:
            data, rate = sf.read(source, always_2d=True)   # float64, as matchering reads
        except BaseException:
            remove_quietly(temp)       # FFmpeg's decoded copy is not left in the export folder
            raise
        two = temp_path_beside(os.path.join(export_dir, "matchering_input.wav"))
        try:
            sf.write(two, data[:, :2], rate, subtype="DOUBLE")
        except BaseException:
            remove_quietly(two)
            remove_quietly(temp)
            raise
        log.warning("%s has %d channels, using the first two", os.path.basename(path), channels)
        remove_quietly(temp)
        temp, source = two, two
    return source, temp, decoded


@contextmanager
def _removed_on_error(path: str):
    """The temporary result is removed when the run ends in an error before matchering wrote it
    (a Stop while waiting for the lock, another matchering version), so nothing is left behind.
    """
    from uvr6.audio.output import remove_quietly

    try:
        yield
    except BaseException:
        remove_quietly(path)
        raise


def match_inputs(settings: Settings, audio_inputs: tuple[str, str], export_dir: str, reporter: ProgressReporter,
                 cancel: CancelToken, options: ToolOptions | None = None) -> list[StemOutput]:
    from uvr6.audio.output import remove_quietly
    from uvr6.inference.progress import CancelledError

    options = options or ToolOptions.from_settings(settings)
    cancel.check()
    match = import_matchering()

    target = audio_inputs[0]
    reference = audio_inputs[1]
    audio_file_base = os.path.splitext(os.path.basename(target))[0]

    command_text(reporter, tr("Processing... "))

    save_path = os.path.join(export_dir, f"{options.is_testing_audio}{audio_file_base}_(Matched).wav")
    # matchering writes the WAV itself, to a temporary name beside the destination; the finisher then
    # makes it the final file (the output format, the conflict policy, the safe move). The output
    # levels are bypassed on purpose: the level is the reference's, matched and limited by matchering.
    temp_file = options.temp_path(save_path)

    # Stop is checked at every message matchering sends (it reports each stage of its work), so a
    # stopped run ends at the next stage instead of finishing and writing its file
    def info_handler(text: str) -> None:
        cancel.check()
        command_text(reporter, text, "\n")

    def warning_handler(text: str) -> None:
        cancel.check()
        command_text(reporter, tr("Warning: {text}").format(text=text), "\n")

    def debug_handler(text) -> None:
        cancel.check()
        log.debug(text)

    from uvr6.tools import matchering_options as mo

    # the Matchering options: with Output Ceiling on Standard and every
    # other option on its default the plan is empty and the call below is matchering's plain call (the
    # default ceiling is -1.0 dB)
    plan = mo.plan_for(settings, result_options(settings))
    switches = plan.switches
    for line in mo.describe(plan):
        log.debug(line)
    for note in plan.notes:
        command_text(reporter, tr(note), "\n")
    if not switches["use_limiter"]:
        command_text(reporter, tr("Limiter off, result normalized") if switches["normalize"]
                     else tr("Limiter off, result not normalized"), "\n")
        if not switches["normalize"] and str(options.wav_type_set).upper() not in FLOAT_SUBTYPES:
            command_text(reporter, tr("Warning: {text}").format(text=tr(MATCHERING_MAY_CLIP_TEXT)), "\n")
    # one Matchering run at a time in the process: the library's message handlers and its stage helpers
    # are module globals, so the lock covers both, from the handlers set to the handlers dropped. A run
    # waiting for it can still be stopped.
    with _removed_on_error(temp_file), mo.matchering_call(plan, cancel):
        prepared: list[str] = []
        match.log(warning_handler=warning_handler, info_handler=info_handler, debug_handler=debug_handler)
        try:
            target_read, temp, target_decoded = prepare_input(target, export_dir)
            if temp:
                prepared.append(temp)
            reference_read, temp, reference_decoded = prepare_input(reference, export_dir)
            if temp:
                prepared.append(temp)
            if target_decoded or reference_decoded:
                # the notes matchering gives when its own FFmpeg call decodes a file
                from matchering.log import Code, info as match_info, warning as match_warning

                if target_decoded:
                    match_warning(Code.WARNING_TARGET_IS_LOSSY)
                if reference_decoded:
                    match_info(Code.INFO_REFERENCE_IS_LOSSY)
            with timing.stage(timing.PROCESS):
                if plan.config:
                    match.process(
                        target=target_read,
                        reference=reference_read,
                        results=[match.Result(temp_file, subtype=options.wav_type_set, **switches)],
                        config=match.Config(**plan.config),
                    )
                else:
                    match.process(
                        target=target_read,
                        reference=reference_read,
                        results=[match.Result(temp_file, subtype=options.wav_type_set, **switches)],
                    )
            cancel.check()
        except BaseException as e:
            remove_quietly(temp_file)
            from uvr6.inference.recovery import user_message_category

            plain = (None if isinstance(e, (CancelledError, KeyboardInterrupt, SystemExit)) or user_message_category(e)
                     else friendly_error(e))
            if plain:
                from uvr6.inference.recovery import plain_error

                raise plain_error(RuntimeError, plain) from e
            raise
        finally:
            match.log()  # drop the handlers that hold the reporter
            for path in prepared:
                remove_quietly(path)

    final_path = options.publish(temp_file, save_path, label="Matched", source_path=target)
    return [StemOutput(source_path=target, stem="Matched", path=final_path)] if final_path else []
