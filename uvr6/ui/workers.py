"""Background work for the window.

SeparationWorker runs the pipeline on a QThread. The window never touches
inference objects directly, and the pipeline never touches widgets: the
QtReporter turns progress callbacks into signals delivered on the GUI
thread. Stopping sets the cancel token and the pipeline unwinds.
"""
from __future__ import annotations

import logging
import time
import traceback

import shiboken6
from PySide6.QtCore import QObject, QThread, Signal, Slot

from uvr6.inference.job import JobResult, SeparationJob, keep_error
from uvr6.inference.progress import ProgressReporter
from uvr6.models.metadata import MetadataTables
from uvr6.models.registry import ModelRegistry
from uvr6.paths import AppPaths
from uvr6.ui.i18n import tr

log = logging.getLogger(__name__)


class QtReporter(QObject, ProgressReporter):
    """Progress callbacks as queued signals, throttled.

    The backends report after every chunk or batch, which on a fast GPU is many
    times a second, and every signal makes the GUI thread repaint the bar and
    the Start button. The bar shows whole percents, so a value that rounds to
    the percent already shown is dropped unless a quarter second has passed
    (the bar still moves on long passes), and the last value always goes out.
    """

    console_text = Signal(str)
    progress_value = Signal(float)
    status_text = Signal(str)
    file_done = Signal(int, int, list)

    MIN_INTERVAL = 0.25     # seconds between two signals that show the same percent

    def __init__(self) -> None:
        QObject.__init__(self)
        ProgressReporter.__init__(self)
        self._last_percent = -1
        self._last_emit = 0.0
        self.emitted = 0
        self.dropped = 0

    def on_console(self, text: str) -> None:
        self.console_text.emit(text)

    def on_progress(self, value: float) -> None:
        percent = int(value)
        now = time.monotonic()
        if percent == self._last_percent and value < 99.5 and now - self._last_emit < self.MIN_INTERVAL:
            self.dropped += 1
            return
        self._last_percent = percent
        self._last_emit = now
        self.emitted += 1
        self.progress_value.emit(value)
        self.status_text.emit(tr("Process Progress: {percent}%").format(percent=percent))

    def on_file_done(self, index: int, total: int, outputs: list) -> None:
        self.file_done.emit(index, total, list(outputs))

    def resolve_conflict(self, conflict):
        """Asked on the worker thread when a final output would land on an existing file: the
        window's ConflictPrompt shows the dialog on the GUI thread and the worker waits for the
        answer. Without a prompt attached (a test), the run keeps both."""
        prompt = getattr(self, "conflict_prompt", None)
        if prompt is None:
            return "keep_both"
        return prompt.ask(conflict, self.cancel_token)

    @property
    def can_confirm(self) -> bool:
        """Whether ``confirm`` reaches a person (uvr6.inference.performance.someone_to_ask)."""
        return getattr(self, "question_prompt", None) is not None

    def confirm(self, question: str) -> bool:
        """A yes or no question from the worker (an out of memory fallback that would change the
        result): the window's QuestionPrompt asks on the GUI thread. Without one, no."""
        prompt = getattr(self, "question_prompt", None)
        if prompt is None:
            return False
        return bool(prompt.ask(question, self.cancel_token))


class SeparationWorker(QThread):
    finished_with_result = Signal(object)  # JobResult

    def __init__(self, job: SeparationJob, paths: AppPaths, registry: ModelRegistry, metadata: MetadataTables,
                 reporter: QtReporter, parent: QObject | None = None, model_cache=None):
        super().__init__(parent)
        self.job = job
        self.paths = paths
        self.registry = registry
        self.metadata = metadata
        self.reporter = reporter
        # the application's cache: the network of the last job is still loaded
        self.model_cache = model_cache
        self.result: JobResult | None = None
        # a finished job deletes its thread (after finished_with_result, which Qt queued first): the
        # job, its Settings copy and the result would otherwise stay with the window as its children
        self.finished.connect(self.deleteLater)

    def _cache(self):
        """The application's cache, or one of this worker's own when none was handed in (tests)."""
        if self.model_cache is None:
            from uvr6.inference.model_cache import ModelCache

            self.model_cache = ModelCache()
        return self.model_cache

    def run(self) -> None:
        try:
            # the pipeline (torch, the backends) is imported here, on the worker, the first time a job runs
            from uvr6.inference.pipeline import run_separation

            from uvr6.inference import child_job

            if child_job.wants_child(self.job.settings):
                # DirectML keeps its graphics memory until the process ends: the job gets its own
                self.result = child_job.run_in_child("separation", self.job, self.paths, self.reporter)
            else:
                self.result = run_separation(self.job, self.paths, self.registry, self.metadata, self.reporter, self._cache())
        except Exception as e:  # the pipeline catches its own errors, this is a last resort
            log.error("worker crashed: %s", traceback.format_exc())
            self.result = JobResult(ok=False, error=keep_error(e))
        try:
            self.registry.save_cache()
        except Exception:
            pass
        self.finished_with_result.emit(self.result)

    def stop(self) -> None:
        self.reporter.cancel_token.cancel()


_detached: list = []   # FunctionWorkers finishing after their window closed
_running: set = set()  # every FunctionWorker between start and finished (see the class)


def still_running(worker) -> bool:
    """True while a worker thread runs. A finished worker deletes itself (see FunctionWorker), so an
    owner's list may hold a wrapper whose Qt object is gone: that counts as not running."""
    return shiboken6.isValid(worker) and worker.isRunning()


def wait_for_background(timeout_ms: int = 15000) -> bool:
    """Wait for every running FunctionWorker (the DSP warm up, a model lookup, the device probe) to
    finish, up to ``timeout_ms`` in all. Called once at the application's exit: Python tearing down
    a module while one of its QThreads still runs makes Qt abort the process ("QThread: Destroyed
    while thread is still running"), which a window closed within seconds of launch could do.
    Returns True when nothing runs any more."""
    import time

    end = time.monotonic() + timeout_ms / 1000.0
    for worker in list(_running):
        remaining = max(0, int((end - time.monotonic()) * 1000))
        if still_running(worker):
            worker.wait(remaining)
    return not any(still_running(w) for w in list(_running))


class FunctionWorker(QThread):
    """Run any callable off the GUI thread (model scans, device probing, hashing).

    ``on_done`` and ``on_fail`` are plain callables. They are delivered through
    this QThread object, which lives in the thread that created it (the GUI
    thread), so Qt queues the call back onto the GUI thread. Connecting a
    lambda straight to a worker signal would run it on the worker thread.

    A finished worker deletes itself (``deleteLater`` on ``finished``, after
    the callbacks, which Qt queued first). Parented to a window, it would
    otherwise live, with its closure (a Settings copy, a job context), until
    the window dies.

    While it runs, the module keeps a reference to it. PySide destroys a
    QThread whose last Python reference goes, running or not, and Qt aborts
    the process when that happens to a running thread: an owner that drops
    its reference in the ``done`` callback (which can run while the thread
    is still returning from ``run``) must not be the last one holding it.
    """

    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, parent: QObject | None = None, on_done=None, on_fail=None):
        super().__init__(parent)
        self.fn = fn
        self._on_done = on_done
        self._on_fail = on_fail
        self.done.connect(self._deliver_done)
        self.failed.connect(self._deliver_fail)
        self.finished.connect(self._finished_running)
        self.finished.connect(self.deleteLater)

    def start(self, *args, **kwargs) -> None:
        _running.add(self)
        super().start(*args, **kwargs)

    @Slot()
    def _finished_running(self) -> None:
        _running.discard(self)

    def run(self) -> None:
        try:
            self.done.emit(self.fn())
        except Exception as e:
            log.debug("background task failed: %s", traceback.format_exc())
            self.failed.emit(f"{type(e).__name__}: {e}")

    def detach(self) -> None:
        """Let a running task finish on its own after its owner closes: the callbacks are
        dropped, the thread leaves its parent and deletes itself when done. Nothing waits."""
        self._on_done = None
        self._on_fail = None
        if not still_running(self):
            return
        self.setParent(None)
        _detached.append(self)
        self.finished.connect(self._forget)

    @Slot()
    def _forget(self) -> None:
        if self in _detached:
            _detached.remove(self)

    @Slot(object)
    def _deliver_done(self, result) -> None:
        if self._on_done is not None:
            self._on_done(result)

    @Slot(str)
    def _deliver_fail(self, message: str) -> None:
        if self._on_fail is not None:
            self._on_fail(message)
        else:
            log.warning("background task: %s", message)


class AudioToolWorker(QThread):
    """Runs an Audio Tools job (uvr6.tools.runner) exactly like SeparationWorker runs a separation."""

    finished_with_result = Signal(object)  # JobResult

    def __init__(self, job, paths: AppPaths, registry: ModelRegistry, metadata: MetadataTables,
                 reporter: QtReporter, parent: QObject | None = None, model_cache=None):
        super().__init__(parent)
        self.job = job
        self.paths = paths
        self.registry = registry
        self.metadata = metadata
        self.reporter = reporter
        self.model_cache = model_cache
        self.result: JobResult | None = None
        self.finished.connect(self.deleteLater)

    _cache = SeparationWorker._cache

    def run(self) -> None:
        from uvr6.tools.runner import run_audio_tool

        try:
            from uvr6.inference import child_job

            if child_job.wants_child(self.job.settings):
                self.result = child_job.run_in_child("tool", self.job, self.paths, self.reporter)
            else:
                self.result = run_audio_tool(self.job, self.paths, self.registry, self.metadata, self.reporter, self._cache())
        except Exception as e:  # the runner catches its own errors, this is a last resort
            log.error("audio tool worker crashed: %s", traceback.format_exc())
            self.result = JobResult(ok=False, error=keep_error(e))
        try:
            self.registry.save_cache()
        except Exception:
            pass
        self.finished_with_result.emit(self.result)

    def stop(self) -> None:
        self.reporter.cancel_token.cancel()


class DownloadWorker(QThread):
    """Downloads one catalog entry on its own thread.

    progress carries a uvr6.models.download.DownloadProgress, finished_ok the installed
    paths, failed the user facing message (DownloadCancelled included, with cancelled=True).
    """

    progress = Signal(object)
    finished_ok = Signal(list)
    failed = Signal(str, bool)  # message, was_cancelled

    def __init__(self, entry, downloader, parent: QObject | None = None):
        super().__init__(parent)
        self.entry = entry
        self.downloader = downloader
        from uvr6.inference.progress import CancelToken

        self.cancel_token = CancelToken()
        self.progress.connect(self._deliver_progress)
        self._on_progress = None
        self.finished.connect(self.deleteLater)    # as FunctionWorker: nothing outlives its download

    def set_progress_callback(self, fn) -> None:
        self._on_progress = fn

    @Slot(object)
    def _deliver_progress(self, value) -> None:
        if self._on_progress is not None:
            self._on_progress(value)

    def run(self) -> None:
        from uvr6.models.download import DownloadCancelled, DownloadError

        try:
            installed = self.downloader.download(self.entry, cancel=self.cancel_token, progress=self.progress.emit)
            self.finished_ok.emit([str(p) for p in installed])
        except DownloadCancelled as e:
            self.failed.emit(str(e), True)
        except DownloadError as e:
            self.failed.emit(str(e), False)
        except Exception as e:
            log.error("download worker crashed: %s", traceback.format_exc())
            self.failed.emit(f"{type(e).__name__}: {e}", False)

    def stop(self) -> None:
        self.cancel_token.cancel()
