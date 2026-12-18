"""Run a job in a process of its own, so the graphics card's memory goes back when the job ends.

torch-directml keeps every block of graphics memory it ever allocated for
the life of the process and has no way to hand it back (no ``empty_cache``): the memory of a run
stays taken after the network is released and after Stop, until the process ends. A job that runs on
DirectML therefore runs in a child process, and when the job ends the process ends and Windows takes
all of its memory back. Stop asks the child to stop (it stops between layers, as a job here does)
and ends it outright when it does not answer in time.

The window does not notice the difference: the child's reporter sends every console line, progress
value, status, finished file and question back over a local pipe, the window's reporter shows them,
the Process Log lines arrive in the window's Process Log, and the JobResult comes back whole.
Only a job that would run on DirectML goes there (``wants_child``): CUDA, ROCm, Apple and the CPU
run in the window's process. ``UVR_CHILD_JOBS=1`` sends every job there (for testing),
``UVR_CHILD_JOBS=0`` none.
"""
from __future__ import annotations

import dataclasses
import logging
import os
import pickle
import queue
import subprocess
import sys
import threading
import time

from uvr6.inference.progress import ProgressReporter

log = logging.getLogger(__name__)

FLAG = "--uvr6-child-job"
ENV_ADDRESS = "UVR6_CHILD_ADDRESS"
ENV_KEY = "UVR6_CHILD_KEY"
ENV_LOG = "UVR6_CHILD_LOG"
ENV_LANGUAGE = "UVR6_CHILD_LANGUAGE"    # the window's language, so the child's console matches it
STOP_GRACE_S = 10.0          # a stopped child that has not ended by then is ended outright
CONNECT_TIMEOUT_S = 120.0    # the child imports torch before it connects


def wants_child(settings) -> bool:
    """Whether this job runs in a child process: only when it would compute on DirectML."""
    forced = os.environ.get("UVR_CHILD_JOBS", "")
    if forced in ("0", "1"):
        return forced == "1"
    try:
        if not getattr(settings, "is_gpu_conversion", False):
            return False
        from uvr6.inference import device

        if not device.directml_installed():
            return False
        choice = device.select_device(True, getattr(settings, "device_set", "Default"),
                                      bool(getattr(settings, "is_use_directml", False)))
        return choice.backend == device.DIRECTML
    except Exception as e:  # never stop a job over this question
        log.debug("child job check failed: %s", e)
        return False


def child_command() -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, FLAG]
    return [sys.executable, "-m", "uvr6.inference.child_job"]


def _portable(result):
    """The JobResult as it can cross the pipe: a field that cannot be pickled is dropped (its
    default), an error that cannot be pickled becomes a RuntimeError with the same text."""
    try:
        pickle.dumps(result)
        return result
    except Exception:
        pass
    for f in dataclasses.fields(result):
        value = getattr(result, f.name)
        try:
            pickle.dumps(value)
        except Exception:
            if f.name == "error" and value is not None:
                setattr(result, f.name, RuntimeError(str(value)))
            elif f.default is not dataclasses.MISSING:
                setattr(result, f.name, f.default)
            elif f.default_factory is not dataclasses.MISSING:
                setattr(result, f.name, f.default_factory())
            else:
                setattr(result, f.name, None)
    return result


# ---------------------------------------------------------------------------------- the window's side
def run_in_child(kind: str, job, paths, reporter: ProgressReporter):
    """Run ``job`` ("separation" or "tool") in a child process and return its JobResult."""
    from multiprocessing.connection import Listener

    from uvr6.inference import process_log
    from uvr6.inference.job import JobResult

    key = os.urandom(32)
    listener = Listener(family="AF_PIPE" if os.name == "nt" else "AF_UNIX", authkey=key)
    env = dict(os.environ, **{ENV_ADDRESS: listener.address, ENV_KEY: key.hex()})
    env.pop("UVR_CHILD_JOBS", None)
    env.pop(ENV_LANGUAGE, None)
    language = _window_language()
    if language:
        env[ENV_LANGUAGE] = language
    if not getattr(sys, "frozen", False):
        # run from source: the child finds this uvr6 package whatever the working folder is
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        env["PYTHONPATH"] = os.pathsep.join(p for p in (root, env.get("PYTHONPATH", "")) if p)
    err_path = paths.logs_dir / "child_job_stderr.txt" if getattr(paths, "logs_dir", None) is not None else None
    if err_path is not None:
        err_path.parent.mkdir(parents=True, exist_ok=True)
        env[ENV_LOG] = str(err_path)
    err = open(err_path, "w", encoding="utf-8", errors="replace") if err_path else subprocess.DEVNULL
    from uvr6.platform import subprocess_no_window_flags

    started = time.perf_counter()
    proc = subprocess.Popen(child_command(), env=env, stdin=subprocess.DEVNULL, stdout=err, stderr=err,
                            creationflags=subprocess_no_window_flags(), cwd=os.getcwd())
    accepted: list = []
    threading.Thread(target=lambda: accepted.append(_accept(listener)), daemon=True).start()
    try:
        while not accepted:
            if proc.poll() is not None or time.perf_counter() - started > CONNECT_TIMEOUT_S:
                return _failed(proc, err_path, "The processing process did not start.")
            if reporter.cancel_token.is_cancelled:
                proc.kill()
                return JobResult(ok=False, cancelled=True)
            time.sleep(0.05)
        conn = accepted[0]
        if isinstance(conn, BaseException):
            return _failed(proc, err_path, f"The processing process could not connect: {conn}")
        conn.send((kind, job, paths))
        stop_sent_at = None
        while True:
            if reporter.cancel_token.is_cancelled and stop_sent_at is None:
                stop_sent_at = time.perf_counter()
                try:
                    conn.send(("cancel",))
                except Exception:
                    pass
            if stop_sent_at is not None and time.perf_counter() - stop_sent_at > STOP_GRACE_S:
                proc.kill()
                try:        # the user's Stop, not a crash: the next run is not put under protection for it
                    from uvr6.inference import gpu_guard

                    gpu_guard.forget_run(paths, proc.pid)
                except Exception:  # noqa: BLE001
                    pass
                return JobResult(ok=False, cancelled=True)
            try:
                if not conn.poll(0.05):
                    if proc.poll() is not None:
                        return _failed(proc, err_path, "The processing process ended unexpectedly.")
                    continue
                message = conn.recv()
            except (EOFError, OSError):
                if stop_sent_at is not None:
                    return JobResult(ok=False, cancelled=True)
                return _failed(proc, err_path, "The processing process ended unexpectedly.")
            what = message[0]
            if what == "result":
                return message[1]
            if what == "console":
                reporter.on_console(message[1])
            elif what == "progress":
                if len(message) > 2:
                    reporter.total_steps = message[2]       # how many passes the bar is made of (time_left)
                reporter.on_progress(message[1])
            elif what == "status":
                reporter.on_status(message[1])
            elif what == "file_done":
                reporter.on_file_done(*message[1:])
            elif what == "log":
                getattr(process_log.LOG, message[1])(*message[2])
            elif what == "confirm":
                conn.send(("answer", reporter.confirm(message[1])))
            elif what == "conflict":
                # with whether the answer holds for the rest of the run: the window sets that on this
                # process's copy of the question, which the child never sees
                asked = message[1]
                decision = reporter.resolve_conflict(asked)
                conn.send(("answer", (decision, bool(getattr(asked, "apply_to_rest", False)))))
    finally:
        try:
            listener.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=30)
        except Exception:
            proc.kill()
        if err is not subprocess.DEVNULL:
            err.close()


def _accept(listener):
    try:
        return listener.accept()
    except BaseException as e:  # noqa: BLE001 (handed to the waiting thread)
        return e


def _failed(proc, err_path, text: str):
    from uvr6.inference.job import JobResult

    if proc.poll() is None:
        proc.kill()
        proc.wait(timeout=30)
    tail = ""
    try:
        if err_path is not None and err_path.is_file():
            tail = err_path.read_text(encoding="utf-8", errors="replace")[-2000:]
    except Exception:
        pass
    log.error("child job failed (exit code %s): %s\n%s", proc.returncode, text, tail)
    return JobResult(ok=False, error=RuntimeError(f"{text} (exit code {proc.returncode})" + (f"\n{tail}" if tail else "")))


# ---------------------------------------------------------------------------------- the child's side
class _ChildReporter(ProgressReporter):
    """Formats the console exactly as the window's reporter would (the base class does that) and
    sends what comes out over the pipe."""

    def __init__(self, conn) -> None:
        super().__init__()
        self._conn = conn
        self._send_lock = threading.Lock()
        self._answers: queue.Queue = queue.Queue()

    def send(self, *message) -> None:
        with self._send_lock:
            self._conn.send(message)

    def on_console(self, text: str) -> None:
        self.send("console", text)

    def on_progress(self, value: float) -> None:
        self.send("progress", value, self.total_steps)

    def on_status(self, text: str) -> None:
        self.send("status", text)

    def on_file_done(self, index: int, total: int, outputs) -> None:
        self.send("file_done", index, total, list(outputs))

    def confirm(self, question: str) -> bool:
        began = time.perf_counter()
        self.send("confirm", question)
        answer = bool(self._answers.get())
        self._note_wait(began)
        return answer

    def resolve_conflict(self, conflict):
        began = time.perf_counter()
        self.send("conflict", conflict)
        answer = self._answers.get()
        self._note_wait(began)
        if isinstance(answer, tuple) and len(answer) == 2:
            answer, rest = answer
            try:
                conflict.apply_to_rest = bool(rest)
            except Exception:  # noqa: BLE001
                pass
        return answer

    @staticmethod
    def _note_wait(began: float) -> None:
        """Time Elapsed leaves out what a question waited for the user: the clock runs in this process, the
        question is asked in the window's."""
        try:
            from uvr6.inference import run_clock

            run_clock.note_wait(began, time.perf_counter() - began)
        except Exception:  # noqa: BLE001
            pass

    def listen(self) -> None:
        """The pipe's other direction, on a thread: Stop and the answers to questions."""
        while True:
            try:
                message = self._conn.recv()
            except (EOFError, OSError):
                self.cancel_token.cancel()      # the window is gone: stop
                self._answers.put(False)
                return
            if message[0] == "cancel":
                self.cancel_token.cancel()
            elif message[0] == "answer":
                self._answers.put(message[1])


def _forward_process_log(reporter: _ChildReporter) -> None:
    from uvr6.inference import process_log

    plog = process_log.LOG
    for name in ("begin_run", "line", "end_run"):
        original = getattr(plog, name)

        def forward(*args, _name=name, _original=original):
            _original(*args)
            try:
                reporter.send("log", _name, args)
            except Exception:
                pass

        setattr(plog, name, forward)


def child_main() -> int:
    from multiprocessing.connection import Client

    # the windowed executable has no streams of its own: what the child prints (and a traceback
    # if it fails) goes to the log the window named, so a failure can be read afterwards
    log_path = os.environ.get(ENV_LOG)
    if log_path and (sys.stderr is None or getattr(sys.stderr, "name", "") == os.devnull):
        try:
            sys.stdout = sys.stderr = open(log_path, "a", encoding="utf-8", errors="replace", buffering=1)
        except OSError:
            pass
    try:
        return _child_main(Client)
    except BaseException:
        import traceback

        traceback.print_exc()
        raise


def _window_language() -> str:
    """The language the window shows ("" for English or when no window was loaded)."""
    i18n = sys.modules.get("uvr6.ui.i18n")
    if i18n is None:
        return ""
    code = i18n.current_choice()        # "pack:<code>" for a language pack
    return "" if code in (i18n.DEFAULT_LANGUAGE, "pseudo") else code


_child_app = None       # the child's QCoreApplication, kept alive for its translator


def _load_language(paths=None) -> None:
    """Load the window's translation in the child, so what it writes to the console reads the same
    as in the window. English (nothing to load) when the variable is missing or the load fails.
    ``paths`` are the window's: an installed language pack is in its user data folder."""
    global _child_app
    language = os.environ.get(ENV_LANGUAGE, "")
    if not language:
        return
    try:
        from PySide6.QtCore import QCoreApplication

        from uvr6.ui import language_packs
        from uvr6.ui.i18n import install_translator

        language_packs.set_packs_dir(getattr(paths, "languages_dir", None))
        _child_app = QCoreApplication.instance() or QCoreApplication([sys.argv[0] if sys.argv else "uvr6"])
        install_translator(_child_app, language)
    except Exception as e:  # noqa: BLE001 (the run goes on in English)
        print(f"child job: no translation for {language}: {e}", file=sys.stderr)


def _child_main(Client) -> int:
    conn = Client(os.environ[ENV_ADDRESS], authkey=bytes.fromhex(os.environ[ENV_KEY]))
    kind, job, paths = conn.recv()
    _load_language(paths)
    reporter = _ChildReporter(conn)
    threading.Thread(target=reporter.listen, daemon=True).start()
    _forward_process_log(reporter)
    from uvr6.inference.job import JobResult

    try:
        from uvr6.models import MetadataTables, ModelRegistry

        registry, metadata = ModelRegistry(paths), MetadataTables(paths)
        if kind == "tool":
            from uvr6.tools.runner import run_audio_tool

            result = run_audio_tool(job, paths, registry, metadata, reporter)
        else:
            from uvr6.inference.pipeline import run_separation

            result = run_separation(job, paths, registry, metadata, reporter)
        try:
            registry.save_cache()
        except Exception:
            pass
    except BaseException as e:  # noqa: BLE001 (sent to the window, which shows it)
        from uvr6.inference.job import keep_error

        result = JobResult(ok=False, error=keep_error(e) if isinstance(e, Exception) else RuntimeError(str(e)))
    reporter.send("result", _portable(result))
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(child_main())
