"""UVR6 application bootstrap.

Builds the objects the window needs (paths, settings, presets, model
registry, metadata tables), applies the UVR theme and runs the Qt event
loop. ``build_context`` is kept separate from ``main`` so tests and the
CLI can assemble the same objects without a QApplication.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from uvr6.paths import AppPaths
from uvr6.version import VERSION

log = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="uvr6", description=f"Ultimate Vocal Remover {VERSION}")
    parser.add_argument("--models-dir", help="models folder (default: <app>/models or UVR_MODELS_DIR)")
    parser.add_argument("--user-data-dir", help="settings, logs and presets folder (default: per user, or UVR_USER_DATA_DIR)")
    parser.add_argument("--debug", action="store_true", help="verbose logging to the terminal")
    parser.add_argument("--offline", action="store_true", help="skip the connectivity check (Download Center hidden)")
    parser.add_argument("inputs", nargs="*", help="audio files or folders to load as inputs")
    return parser.parse_args(argv)


def make_paths(models_dir: str | None = None, user_data_dir: str | None = None) -> AppPaths:
    kwargs = {}
    if models_dir:
        kwargs["models_dir"] = Path(models_dir)
    if user_data_dir:
        kwargs["user_data_dir"] = Path(user_data_dir)
    paths = AppPaths(**kwargs)
    paths.ensure_dirs()
    from uvr6.packs import loader as packs

    packs.set_packs_dir(paths.packs_dir)     # the network packs of this user data folder
    return paths


BUNDLED_MODEL_FILE = "UVR-MDX-NET-Inst_HQ_5"     # the model the installers ship, in MDX_Net_Models


def seed_first_run_model(settings, registry) -> bool:
    """A new user starts on the model that came with the installer, as in UVR5. Only when nothing was
    chosen (MDX-Net, Choose Model) and the file is there. True when the model was set."""
    from uvr6 import constants as c

    try:
        if settings["chosen_process_method"] != c.MDX_ARCH_TYPE:
            return False
        if str(settings["mdx_net_model"] or c.CHOOSE_MODEL) != c.CHOOSE_MODEL:
            return False
        model = registry.find(c.MDX_ARCH_TYPE, BUNDLED_MODEL_FILE)
        if model is None:
            return False
        settings["mdx_net_model"] = model.display_name
        return True
    except Exception as e:  # noqa: BLE001 (a convenience never stops the start)
        log.warning("the first model could not be chosen: %s", e)
        return False


NO_USER_DATA_TITLE = "Ultimate Vocal Remover"
# English only: the language is kept in the folder that could not be reached
NO_USER_DATA_TEXT = (
    "UVR could not start because it cannot use its settings folder:\n\n{folder}\n\n"
    "This happens when the folder is on a network drive that is not connected, or when the folder "
    "is read only.\n\nPlease make sure the folder can be reached and written to, then start UVR again."
    "\n\nDetails: {error}"
)


def _say_no_user_data_folder(user_data_dir: str | None, error: OSError) -> int:
    """Tell the user that the user data folder cannot be used, and end the start with exit code 1."""
    folder = getattr(error, "filename", None) or user_data_dir
    if not folder:
        try:
            folder = str(AppPaths().user_data_dir)
        except Exception:  # noqa: BLE001
            folder = ""
    text = NO_USER_DATA_TEXT.format(folder=folder, error=error)
    try:
        print(text, file=sys.stderr)
    except Exception:  # noqa: BLE001
        pass                    # the windowed build has no stderr
    try:
        from uvr6.ui import splash_window

        if splash_window.has_real_screen():
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.critical(None, NO_USER_DATA_TITLE, text)
    except Exception:  # noqa: BLE001
        pass
    return 1


def build_context(paths: AppPaths):
    """Assemble the UIContext (no QApplication needed, but Qt must be importable)."""
    from uvr6.models.metadata import MetadataTables
    from uvr6.models.registry import ModelRegistry
    from uvr6.settings import PresetStore, SettingsStore
    from uvr6.ui.binding import SettingsBinder
    from uvr6.ui.context import UIContext
    from uvr6.ui.widgets.common import HoverHint

    settings_store = SettingsStore(paths)
    settings = settings_store.load()
    from uvr6.ui import language_packs

    language_packs.set_packs_dir(paths.languages_dir)

    presets = PresetStore(paths)
    copied = presets.migrate_legacy()
    if copied:
        log.info("migrated %d preset file(s) from the UVR5 layout", copied)

    registry = ModelRegistry(paths)      # scans the model folders once, in its constructor
    metadata = MetadataTables(paths)

    binder = SettingsBinder(settings)
    hints = HoverHint()
    hints.set_enabled(bool(settings.help_hints_var))
    # a help hint shows only once the pointer rests on a control, never the moment it passes over one
    from uvr6.ui import hint_pace

    hint_pace.install()

    from uvr6.models.favorites import FavoriteStore

    def cached_hash(arch: str, basename: str) -> str | None:
        """A hash the cache already holds (never computed here)."""
        model = registry.find(arch, basename)
        if model is None:
            return None
        return registry.cached_hash(model.path)

    favorites = FavoriteStore(paths.favorites_file, hash_lookup=cached_hash)

    # Whether a GPU is there is not known yet: asking torch means importing it (seconds, half a
    # gigabyte), which the window's device probe does on a worker once the window is up.
    ctx = UIContext(paths=paths, settings=settings, settings_store=settings_store, presets=presets,
                    registry=registry, metadata=metadata, binder=binder, hints=hints, favorites=favorites)
    return ctx


def check_online(timeout: float = 4.0) -> bool:
    """Whether github.com can be reached, which decides whether the Download Center is usable."""
    import urllib.request

    from uvr6 import tls

    tls.install()     # github.com's newer root certificates: without them a computer would be taken for offline
    try:
        urllib.request.urlopen("https://github.com", timeout=timeout).close()
        return True
    except Exception:
        return False


LOG_FILE_BYTES = 2 * 1024 * 1024      # uvr6.log rotates at this size
LOG_FILE_BACKUPS = 3                   # uvr6.log.1 to uvr6.log.3 are kept, older ones go


def log_file_handler(logs_dir) -> logging.Handler:
    """The application log file: uvr6.log, rotated at a modest size with a few backups, so a user
    who processes every day never finds a log of hundreds of megabytes in the user data folder."""
    from logging.handlers import RotatingFileHandler

    return RotatingFileHandler(logs_dir / "uvr6.log", maxBytes=LOG_FILE_BYTES, backupCount=LOG_FILE_BACKUPS,
                               encoding="utf-8")


_crash_log = None       # kept open for the life of the process (faulthandler writes to its descriptor)


def _enable_crash_log(paths: AppPaths) -> None:
    """A crash inside a native library (a CUDA or audio library) ends the process without a Python
    error. The windowed application has no console to show it, so the interpreter's own crash
    report goes to logs/uvr6_crash.log, which a user can send."""
    global _crash_log
    try:
        import faulthandler

        if _crash_log is None:
            path = paths.logs_dir / "uvr6_crash.log"
            if path.is_file() and path.stat().st_size > LOG_FILE_BYTES:
                path.unlink()                   # never a crash log of unbounded size
            _crash_log = open(path, "a", encoding="utf-8")
        faulthandler.enable(file=_crash_log, all_threads=True)
    except Exception:  # noqa: BLE001 (no crash log is never a reason not to start)
        pass


def _configure_logging(debug: bool, paths: AppPaths) -> None:
    level = logging.DEBUG if debug else logging.INFO
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    try:
        paths.logs_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(log_file_handler(paths.logs_dir))
    except OSError:
        pass
    _enable_crash_log(paths)
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", handlers=handlers)
    if not debug:
        logging.getLogger("uvr6.audio.spec_utils").setLevel(logging.WARNING)
    _log_uncaught()


def _log_uncaught() -> None:
    """An error no code caught (a click's handler that raised: Qt hands it to sys.excepthook) goes into
    uvr6.log. The windowed build has no console, so such an error vanished and the click simply did
    nothing (a tester's Start with Align Inputs, 13 December 2026). Another hook already set (a test
    runner's) is still called after."""
    previous = sys.excepthook
    if getattr(previous, "uvr_logs", False):
        return

    def hook(kind, value, trace):
        if not issubclass(kind, KeyboardInterrupt):
            try:
                logging.getLogger("uvr6").error("an error no code caught", exc_info=(kind, value, trace))
            except Exception:  # noqa: BLE001
                pass
            if previous is sys.__excepthook__:
                return          # already in the log (and on the console, when there is one)
        previous(kind, value, trace)

    hook.uvr_logs = True
    sys.excepthook = hook


def freeze_startup_objects(collect: bool = False) -> None:
    """Move every object alive now out of the garbage collector's way (``gc.freeze``). Called before
    the window shows, when it is up, and again when the inference libraries have been imported, so
    the collection at the end of every job costs what the job allocated, not the libraries.

    ``collect``: a full collection first. Only the call before the window shows asks for it, behind
    the splash. The later calls run on the window's thread while the user may already be clicking,
    where a full collection would stop the window for several frames. ``gc.freeze`` alone takes no
    time. Its cost is that the little garbage made since the last collection stays for good."""
    import gc

    if collect:
        gc.collect()
    gc.freeze()
    log.debug("frozen %d startup objects", gc.get_freeze_count())


def keep_widgets_plain() -> bool:
    """Tell Qt, before the application exists, that a widget does not become a native window of its
    own because a native window stands beside it (``Qt.AA_DontCreateNativeWidgetSiblings``). The
    reason is in ``uvr6.ui.popup_motion.keep_widgets_plain``, which this calls: creating dozens of
    native child windows stalls the first hover fade and the first drawer slide of a session.

    ``UVR6_NATIVE_SIBLINGS=on`` in the environment gives Qt's own rule back."""
    from uvr6.ui import popup_motion

    return popup_motion.keep_widgets_plain()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # UVR says it is running (a named mutex) for as long as it runs, so an installer can see it
    from uvr6 import app_update

    app_update.hold_running_mutex()

    # The splash: one window in a process of its own, the same in the installed
    # build and the dev build, with a load bar that follows the real steps of this function. The
    # installed launcher has started it already and this only picks up its link. The dev build
    # starts it here, before Qt is imported. Each stages.report below is one short line on a pipe,
    # it never waits and never fails (uvr6/ui/splash_window.py).
    from uvr6.ui import splash_window

    stages = splash_window.start_for_app(args.user_data_dir or "")

    from uvr6.platform import set_dpi_awareness

    set_dpi_awareness()
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    # Mac-style text on Windows. Qt's FreeType engine draws letters the
    # way macOS does, smoothed in grey with no ClearType colour fringes and no hinting (the outlines
    # kept as designed, theme.apply_theme asks for no hinting). The same fonts and widths, so no layout
    # moves. UVR6_TEXT=cleartype brings back Windows' own drawing.
    if sys.platform == "win32" and not os.environ.get("QT_QPA_PLATFORM")             and os.environ.get("UVR6_TEXT", "").strip().lower() != "cleartype":
        os.environ["QT_QPA_PLATFORM"] = "windows:fontengine=freetype"

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from uvr6.ui import theme

    keep_widgets_plain()        # before the application is made: no native child windows
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("Ultimate Vocal Remover")
    app.setApplicationVersion(VERSION)
    app.setOrganizationName("UVR")

    try:
        paths = make_paths(args.models_dir, args.user_data_dir)
    except OSError as error:
        # the folder UVR keeps its settings in cannot be made or written (a network drive that is
        # offline, a read only place): a plain message, never a raw error
        stages.close()
        return _say_no_user_data_folder(args.user_data_dir, error)
    # before the crash log is opened: did the last session end in a crash (uvr6/crash_notice.py)
    from uvr6 import crash_notice

    last_crash = crash_notice.begin_session(paths)
    _configure_logging(args.debug, paths)
    # the AMD build: integrated graphics beside a real Radeon card are hidden before torch loads
    from uvr6.inference import amd_setup

    amd_setup.hide_integrated(paths)
    log.info("Ultimate Vocal Remover %s starting (base=%s, models=%s, user data=%s)",
             VERSION, paths.base_dir, paths.models_dir, paths.user_data_dir)

    stages.report("models")
    first_run = not paths.settings_file.exists()
    ctx = build_context(paths)
    if first_run:
        # a new user starts at the first run text size (one step smaller)
        from uvr6.settings.schema import FIRST_RUN_VALUES

        for key, value in FIRST_RUN_VALUES.items():
            ctx.settings[key] = value
        seed_first_run_model(ctx.settings, ctx.registry)

    # torch loads behind the splash screen while the theme
    # and the window are built, so no menu stutters while it loads once the window is up. The
    # splash comes first (in the chosen theme's colours), torch after the settings and the model
    # folders are read (its import would slow them down), and after
    # amd_setup.hide_integrated above, which must run before torch loads.
    from uvr6.ui.splash import TorchLoader, show_splash

    # One splash only: the splash process when there is one (the installed launcher's, or the dev
    # build's on Windows). The plain splash screen of this process is for everything else (macOS,
    # Linux, a start with no screen), where no splash process runs.
    splash = None
    if not stages.active and not splash_window.launcher_splash_is_up():
        splash = show_splash(app, str(ctx.settings.ui_theme))
    stages.report("window")
    torch_loader = TorchLoader().start()

    # Look and language come from the user's settings, before any widget exists.
    from uvr6.ui.i18n import install_translator

    theme.set_strong_outlines(bool(ctx.settings.get("is_high_contrast_outlines", False)))
    theme.apply_theme(app, str(ctx.settings.ui_theme), float(ctx.settings.ui_scale), str(getattr(ctx.settings, "ui_font", "") or ""))
    install_translator(app, str(ctx.settings.ui_language))

    from uvr6.ui.main_window import MainWindow

    window = MainWindow(ctx)
    if args.inputs:
        window.set_inputs(list(args.inputs))
    # the splash says "Getting things ready" while the next two run
    # (nothing that names a part of the application)
    stages.report("menus")
    # the Settings Guide built and drawn once behind the splash, so its first open never drags.
    # Only the real application does this, never a window a test builds
    window.prepare_settings_guide()
    # and every other page of it, so no page drags the first time it is shown. The engine loads meanwhile
    window.prepare_settings_pages(app.processEvents)
    # the banner's lines drawn by the graphics card from here on, loaded unseen
    window.prepare_banner()
    stages.report("engine")
    torch_loader.wait(app.processEvents)
    # the one full collection of the start, behind the splash, before the window can be clicked. The
    # freezes that follow (below, and after the device probe and the DSP warm up) collect nothing
    freeze_startup_objects(collect=True)
    # shown whole: on Windows the window stays cloaked until its first picture is drawn, and the splash
    # is told "ready" only then, so the splash goes away only milliseconds before the main window
    # opens. uvr6/ui/first_show.py
    from uvr6.ui.first_show import show_whole

    show_whole(app, window)
    stages.report("ready")
    if splash is not None:
        splash.finish(window)
    # asked once on a computer with UVR5: bring its models and settings over.
    # Only the real application asks, never a window a test builds
    window.offer_uvr5_import_soon()
    # and, at the start after a crash, the offer to save a report of it
    window.offer_crash_report_soon(last_crash)
    # and, until it was answered once, whether UVR may update itself (a minute and a half in)
    window.offer_auto_update_question_soon()
    if stages.durations():
        log.info("the steps of this start: %s", stages.describe())
    # at close: the logo as this theme shows it and the times of the steps above, for the next splash
    app.aboutToQuit.connect(lambda: splash_window.remember(paths.user_data_dir, stages))
    # closed by Windows (a sign out, a shut down) or by an installer: an update waiting for the close is
    # never started then, it waits for a close by the user
    app.commitDataRequest.connect(lambda *_: app_update.cancel_install_at_close())
    # Once the window is up, the objects of startup (the modules, the widgets) move
    # to the permanent generation. The garbage collections a job runs at its end and at a model
    # switch then walk only what the job allocated, instead of the quarter million objects of the
    # loaded libraries, which would stop the interface for about half a second.
    QTimer.singleShot(0, freeze_startup_objects)

    if not args.offline:
        from uvr6.ui.workers import FunctionWorker

        probe = FunctionWorker(check_online, parent=window, on_done=lambda result: window.on_online_state(bool(result)))
        QTimer.singleShot(0, probe.start)
        window._background.append(probe)

    code = app.exec()
    crash_notice.end_session()      # closed properly: the next start has nothing to ask
    # a worker the closed window detached (the DSP warm up of a window closed seconds after it
    # opened) finishes before the interpreter tears the modules down
    from uvr6.ui.workers import wait_for_background

    wait_for_background()
    # Update UVR Automatically: a patch downloaded during the session installs now, with no window.
    # The patch replaces UVR.exe, so once it has started this process ends at once and lets go of its
    # files before the installer reaches them (the settings are saved and every thread has ended)
    if app_update.run_install_at_close(log_file=Path(paths.logs_dir) / "update_install.log"):
        logging.shutdown()
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:  # noqa: BLE001 (a windowed build has no console)
                pass
        os._exit(code)
    return code


if __name__ == "__main__":
    sys.exit(main())
