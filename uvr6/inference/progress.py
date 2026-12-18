"""Progress reporting and cancellation for long running work.

The inference code was written against two UVR5 callbacks:

    write_to_console(text, base_text="")      append text to the console
    set_progress_bar(step, inference_iterations=0)   move the bar

A ProgressReporter keeps those names so the ported separators read the
same, and the UI implements them with Qt signals. CancelToken replaces
UVR5's thread kill: the pipeline and every chunk loop call check(), and a
cancelled run unwinds through CancelledError.
"""
from __future__ import annotations

import threading
from typing import Callable

from uvr6.translate import tr


class CancelledError(Exception):
    """Raised inside the worker when the user stops the process."""


class CancelToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def reset(self) -> None:
        self._event.clear()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self._event.is_set():
            raise CancelledError()


LOG_POINTER = "More details are available in the Process Log."


def _done_words() -> tuple[str, ...]:
    """ " Done!" as the console shows it: the English, and the translation when one is loaded."""
    from uvr6.inference.messages import DONE

    return ("Done!", tr(DONE).strip())


def detail(reporter, text: str) -> None:
    """``ProgressReporter.detail`` for any reporter: one without it (a test double, an older
    caller) writes the line to its console."""
    if reporter is None:
        return
    method = getattr(reporter, "detail", None)
    if method is not None:
        method(text)
    else:
        reporter.write_to_console(str(text).rstrip("\n") + "\n", "")


def point_to_log(reporter) -> None:
    """``ProgressReporter.point_to_log`` for any reporter (nothing for one without it)."""
    method = getattr(reporter, "point_to_log", None) if reporter is not None else None
    if method is not None:
        method()


def file_progress(reporter, percent: float) -> None:
    """``percent`` (0 to 100) of the file that runs now, on the whole bar: in a batch every file has its own
    share, so the bar never starts over with the next file."""
    if getattr(reporter, "total_steps", 1) > 1 and getattr(reporter, "iteration", 0) >= 1:
        reporter.set_progress_bar(percent / 100.0)
    else:
        reporter.on_progress(percent)


class ProgressReporter:
    """Base reporter: console lines and a 0 to 100 progress value.

    The pipeline sets total_steps (number of inference passes across all
    files, UVR5's true_model_count * file count) and bumps iteration as
    passes complete. set_progress_bar(step, inference_iterations) maps the
    position inside the current pass onto the overall bar, exactly like
    UVR5 process_update_progress.
    """

    def __init__(self) -> None:
        self.total_steps = 1
        self.iteration = 0
        self.base_text = ""
        self.cancel_token = CancelToken()
        self.verbose = False            # Settings > General > Verbose Mode, set by the run
        self._log_pointed = False       # the reminder of the Process Log was given in this run
        self._line_open = False         # the console's last line waits for its " Done!"
        self._tail = ""                 # the last character written to the console
        self._pending_notes: list[str] = []

    def begin_run(self, verbose: bool = False) -> None:
        """A run starts: Verbose Mode as it is set now, and the reminder of the Process Log is
        allowed once again."""
        self.verbose = bool(verbose)
        self._log_pointed = False

    def detail(self, text: str) -> None:
        """A technical detail (what was measured, what was chosen and why). The Process Log always
        gets it. The console gets it in Verbose Mode only, on a line of its own."""
        line = str(text).rstrip("\n")
        if not line:
            return
        try:
            from uvr6.inference import process_log

            process_log.LOG.line(line)
        except Exception:  # noqa: BLE001 (the log is never a reason to stop a run)
            pass
        if self.verbose:
            self.write_to_console(f"{line}\n", "")

    def point_to_log(self) -> None:
        """One quiet reminder per run that the Process Log has more (after a fallback, a warning).
        Never repeated in the same run, and not needed in Verbose Mode, which shows the details."""
        if self._log_pointed or self.verbose:
            return
        self._log_pointed = True
        self.write_to_console(f"{tr(LOG_POINTER)}\n", "")

    # --- UVR5 callback names ------------------------------------------------------
    def write_to_console(self, text: str, base_text: str | None = None) -> None:
        prefix = self.base_text if base_text is None else base_text
        out = f"{prefix}{text}"
        if out and getattr(self, "_line_open", False) and out.endswith("\n") and not out[0].isspace():
            # A whole line of its own, written while the console is in the middle of a step
            # ("Process starting... "): it waits until the step's line is finished with " Done!"
            # and follows on its own line, so it never lands in the middle of the step's line.
            # What finishes or continues the open line starts with a space or a line break.
            self.note(out)
            return
        if out.startswith(" ") and (getattr(self, "_tail", "") == " "
                                    or (not getattr(self, "_line_open", False) and out.strip() in _done_words())):
            # "Process starting... " then " Done!": one space between them, not two. And a " Done!"
            # that starts a line (a tool that wrote its report on lines of their own first) has no
            # space in front of it.
            out = out[1:]
        self.on_console(out)
        if out:
            self._tail = out[-1]
            self._line_open = not out.endswith("\n")
        if not getattr(self, "_line_open", False) and getattr(self, "_pending_notes", None):
            notes, self._pending_notes = self._pending_notes, []
            for note in notes:
                self.on_console(note)
                self._tail = note[-1:] or self._tail

    def note(self, text: str) -> None:
        """A line of its own (a warning, a policy decision) that never lands inside a line the
        console is still writing: "Saving Vocals stem..." is finished with "Done!" first, the
        note follows on its own line (console presentation only)."""
        if getattr(self, "_line_open", False):
            if not hasattr(self, "_pending_notes"):
                self._pending_notes = []
            self._pending_notes.append(text)
        else:
            self.on_console(text)
            if text:
                self._tail = text[-1]
                self._line_open = not text.endswith("\n")

    def set_progress_bar(self, step: float, inference_iterations: float = 0) -> None:
        total = max(self.total_steps, 1)
        base = 100 / total
        progress = base * self.iteration - base + base * (step + inference_iterations)
        if int(progress) >= 101:
            progress = 99
        self.on_progress(max(0.0, progress))

    def process_iteration(self) -> None:
        self.iteration += 1

    # --- overridable sinks -----------------------------------------------------------
    def on_console(self, text: str) -> None:
        pass

    def on_progress(self, value: float) -> None:
        pass

    def on_status(self, text: str) -> None:
        """Short status for a button label or status bar ("Process Progress: 42%")."""
        pass

    def on_file_done(self, index: int, total: int, outputs: list[str]) -> None:
        pass

    def check_cancelled(self) -> None:
        self.cancel_token.check()
        # GPU Safe Mode: a short rest after each chunk (uvr6.inference.gpu_guard.Rest). The backends
        # check for Stop once per chunk or batch, so this is the one place every one of them passes.
        rest = getattr(self, "rest", None)
        if rest is not None:
            rest.pause()

    def confirm(self, question: str) -> bool:
        """A yes or no question from the worker (an out of memory fallback that would change the
        result). Without anyone to ask the answer is no: nothing changes a result on its own."""
        return False

    def resolve_conflict(self, conflict) -> str:
        """A final output would land on a file that exists (``uvr6.audio.output.OutputConflict``):
        the answer, one of the ``Decision`` values. With nobody to ask, keep both: nothing is lost."""
        return "keep_both"


class ConsoleReporter(ProgressReporter):
    """Prints to stdout. Used by the CLI and the tests."""

    def __init__(self, echo: Callable[[str], None] | None = None, show_progress: bool = False) -> None:
        super().__init__()
        self.echo = echo or (lambda s: print(s, end="", flush=True))
        self.show_progress = show_progress
        self.lines: list[str] = []
        self.last_progress = 0.0

    def on_console(self, text: str) -> None:
        self.lines.append(text)
        self.echo(text if text.endswith("\n") else text + "\n")

    def on_progress(self, value: float) -> None:
        self.last_progress = value
        if self.show_progress:
            self.echo(f"\r[{int(value):3d}%]")


class RecordingReporter(ProgressReporter):
    """Collects everything, for tests."""

    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []
        self.progress: list[float] = []

    def on_console(self, text: str) -> None:
        self.lines.append(text)

    def on_progress(self, value: float) -> None:
        self.progress.append(value)
