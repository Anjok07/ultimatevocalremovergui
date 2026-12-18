"""Headless UVR6.

    python -m uvr6.cli list-models
    python -m uvr6.cli separate --method mdx --model "UVR-MDX-NET Inst HQ 5" --output ./out song.wav
    python -m uvr6.cli separate --method vr --model UVR-DeNoise-Lite --cpu --output ./out song.wav
    python -m uvr6.cli separate --method ensemble --stem-pair "Vocals/Instrumental" \
        --model "MDX-Net: UVR-MDX-NET Inst HQ 5" --model "VR Arc: 1_HP-UVR" --output ./out song.wav

Settings default to the saved application settings (the same file the
window uses) and can be overridden per run with --set key=value.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys

from uvr6 import constants as c
from uvr6.inference.context import EnsembleSelection
from uvr6.inference.pipeline import JobResult, SeparationJob, expand_input_paths, long_path_warning, run_separation, validate_job
from uvr6.inference.progress import ConsoleReporter
from uvr6.models.metadata import MetadataTables
from uvr6.models.registry import ModelRegistry
from uvr6.paths import AppPaths
from uvr6.settings import Settings, SettingsStore
from uvr6.translate import tr

METHODS = {
    "vr": c.VR_ARCH_PM,
    "mdx": c.MDX_ARCH_TYPE,
    "demucs": c.DEMUCS_ARCH_TYPE,
    "ensemble": c.ENSEMBLE_MODE,
}


_app = None     # the QCoreApplication the translator lives on, kept alive while the command runs


def _load_language(store) -> None:
    """Load the translation of the language the window shows (the saved ui_language), so what a run
    writes to the console reads as it does in the window. Nothing changes (English) when that
    language is English, when PySide6 cannot start an application, or when this process already has
    one: its translators are left as they are. The --help text is English: it is
    printed before the settings are read."""
    global _app
    try:
        language = str(store.load().ui_language or "")
        if language in ("", "en"):
            return
        from PySide6.QtCore import QCoreApplication

        if QCoreApplication.instance() is not None:
            return
        from uvr6.ui import language_packs
        from uvr6.ui.i18n import install_translator

        language_packs.set_packs_dir(store.paths.languages_dir)
        _app = QCoreApplication([sys.argv[0] if sys.argv else "uvr6"])
        install_translator(_app, language)
    except Exception as e:  # noqa: BLE001 (the command goes on in English)
        logging.getLogger(__name__).debug("no translation for the command line: %s", e)


def _parse_value(raw: str):
    if raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def _setting_value(key: str, raw: str):
    """A --set value read the way the window stores that setting: (value, problem).

    The type comes from the setting's default. A switch takes true or false, a number setting a
    number, and a text setting keeps the text as typed (Segment Size "256", Batch Size "4" and
    the MP3 bit rate "192k" are text in the window, as in UVR5). Anything else (lists) is read as
    JSON. A value that does not fit stops the command before anything runs."""
    from uvr6.settings.schema import DEFAULT_DATA

    default = DEFAULT_DATA.get(key)
    text = raw.strip()
    if isinstance(default, bool):
        if text.lower() in ("true", "false", "1", "0", "on", "off", "yes", "no"):
            return text.lower() in ("true", "1", "on", "yes"), ""
        return None, f"{key} is a switch: use true or false (got {raw!r})"
    if isinstance(default, (int, float)):
        try:
            number = float(text)
        except ValueError:
            return None, f"{key} takes a number (got {raw!r})"
        if isinstance(default, int) and number.is_integer():
            return int(number), ""
        return number, ""
    if isinstance(default, str):
        if len(text) >= 2 and text[0] == text[-1] == '"':
            text = text[1:-1]
        return text, ""
    return _parse_value(raw), ""


EXIT_OK = 0          # every file was separated and written
EXIT_FAILED = 1      # the run started and failed, or some files were not written
EXIT_USAGE = 2       # nothing ran: a bad argument, an unknown setting, a model or input that was not found

EPILOG = """exit codes:
  0  finished, every file written (make-model-card: uvr.json was written)
  1  the run failed or some files were not written (make-model-card: the model failed a check)
  2  nothing ran: a bad argument, an unknown --set key, or a model or input that was not found

The command line guide (COMMAND_LINE.md) has examples for every command."""


def _prog() -> str:
    """The name the help shows: UVR_CLI in the installed application, else the module."""
    name = os.path.basename(sys.executable or "").lower()
    return "UVR_CLI" if name.startswith("uvr_cli") else "python -m uvr6.cli"


def build_parser() -> argparse.ArgumentParser:
    from uvr6.version import VERSION, PATCH

    p = argparse.ArgumentParser(prog=_prog(), description="Ultimate Vocal Remover 6 (headless)", epilog=EPILOG,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"Ultimate Vocal Remover 6 {VERSION} ({PATCH})")
    p.add_argument("--models-dir", help="models folder (default: <app>/models or UVR_MODELS_DIR)")
    p.add_argument("--user-data-dir", help="settings and cache folder (default: platform app data)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("list-models", help="list installed models per architecture")
    sub.add_parser("devices", help="show the compute devices torch can see")

    sp = sub.add_parser("separate", help="separate one or more files", epilog=EPILOG,
                        formatter_class=argparse.RawDescriptionHelpFormatter)
    sp.add_argument("inputs", nargs="+", help="audio files or folders")
    sp.add_argument("--method", choices=sorted(METHODS), required=True)
    sp.add_argument("--model", action="append", default=[], help="model display name (repeat for ensembles, as '<arch>: <name>')")
    sp.add_argument("--output", required=True, help="export folder")
    sp.add_argument("--cpu", action="store_true", help="disable GPU conversion")
    sp.add_argument("--format", choices=[c.WAV, c.FLAC, c.MP3], help="output format")
    sp.add_argument("--stem-pair", default=c.VOCAL_PAIR,
                    help="ensemble stem pair: 'Vocals/Instrumental' (default), 'Other/No Other', 'Drums/No Drums', "
                         "'Bass/No Bass', '4 Stem Ensemble' or 'Multi-stem Ensemble'")
    sp.add_argument("--algorithm", default=None,
                    help="ensemble algorithm: a pair such as 'Max Spec/Min Spec' (the default) for a stem pair, "
                         "one name such as 'Max Spec' (the default) for 4 Stem and Multi-stem")
    sp.add_argument("--weight", action="append", default=[], metavar="MODEL=N",
                    help="ensemble: how many times a model counts in an average, a whole number from 1 to 10 "
                         "(repeat per model, the model written as in --model). Used by the Average and "
                         "Average Spec algorithms only")
    sp.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override any UVR setting")
    sp.add_argument("--defaults", action="store_true", help="start from default settings instead of the saved ones")
    sp.add_argument("--timings", action="store_true", help="print the time each stage took (decode, model load, inference ...)")

    mc = sub.add_parser("make-model-card", epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter,
                        help="write uvr.json so a model installs from its Hugging Face page",
                        description="Write uvr.json for a model and its yaml config, so UVR users can install it by "
                                    "pasting the model's Hugging Face link. Upload uvr.json next to the model.")
    mc.add_argument("model", help="the model file (.ckpt, .pth, .safetensors)")
    mc.add_argument("config", nargs="?", help="its yaml config")
    mc.add_argument("--name", help="the model's name as users see it (default: the file name)")
    mc.add_argument("--author", help="your name or Hugging Face user name")
    mc.add_argument("--license", help="the model's license, for example MIT or CC-BY-NC-SA-4.0 (default: Unknown)")
    mc.add_argument("--network", help="the network, when UVR can't tell it from the files (for example BS-Roformer)")
    mc.add_argument("--karaoke", action="store_true", help="the model keeps the backing vocals with the instrumental")
    mc.add_argument("--page", help="the link of the model's Hugging Face page (shown to users)")
    mc.add_argument("--source", help="a link to the model's code or paper (shown to users)")
    mc.add_argument("--out", help="where to write uvr.json (default: the model's folder). A uvr.json already "
                                  "there gets this model added, or replaced when it has the same name")
    return p


def make_environment(args) -> tuple[AppPaths, ModelRegistry, MetadataTables, SettingsStore]:
    kwargs = {}
    if args.models_dir:
        kwargs["models_dir"] = args.models_dir
    if args.user_data_dir:
        kwargs["user_data_dir"] = args.user_data_dir
    paths = AppPaths(**kwargs)
    paths.ensure_dirs()
    from uvr6.packs import loader as packs

    packs.set_packs_dir(paths.packs_dir)     # the network packs of this user data folder
    return paths, ModelRegistry(paths), MetadataTables(paths), SettingsStore(paths)


def cmd_list_models(paths, registry, metadata) -> int:
    for arch in (c.VR_ARCH_TYPE, c.MDX_ARCH_TYPE, c.DEMUCS_ARCH_TYPE, c.APOLLO_TYPE):
        models = registry.models(arch)
        print(f"{arch} ({len(models)}):")
        for mf in models:
            extra = ""
            if arch in (c.VR_ARCH_TYPE, c.MDX_ARCH_TYPE):
                h = registry.hash_of(mf.path)
                known = metadata.lookup(arch, h) is not None
                status = tr("known") if known else tr("needs setup")
                extra = f"  [{status}]"
            print(f"  {mf.display_name}{extra}")
    registry.save_cache()
    return 0


def cmd_devices() -> int:
    from uvr6.inference import device as devices

    print(devices.describe())
    for value, label in devices.list_gpu_devices():
        print(f"  {label}  (device_set={value!r})")
    return 0


ARCH_OF_METHOD = {c.VR_ARCH_PM: c.VR_ARCH_TYPE, c.MDX_ARCH_TYPE: c.MDX_ARCH_TYPE, c.DEMUCS_ARCH_TYPE: c.DEMUCS_ARCH_TYPE}


def _resolve_models(registry, method: str, names: list[str]) -> tuple[list[str], str]:
    """Each model as the window names it, or the message for the first one that is not installed.

    A model is found by the name list-models prints, by its file name, or by a name it used to show,
    as the window finds a saved model. A name that is not there stops the command before anything
    runs (exit code 2), instead of a failed run."""
    found: list[str] = []
    for name in names:
        if method == c.ENSEMBLE_MODE:
            if c.ENSEMBLE_PARTITION not in name:
                return [], (f"For an ensemble, write each model with its architecture in front, for example "
                            f"\"VR Arc: {name}\", \"MDX-Net: {name}\" or \"Demucs: {name}\".")
            model = registry.find_by_tag(name)
            if model is not None:
                found.append(model.ensemble_tag)
                continue
        else:
            model = registry.find(ARCH_OF_METHOD[method], name)
            if model is not None:
                found.append(model.display_name)
                continue
        return [], (f"Model not found: {name}\n"
                    f"Run list-models to see the names of the installed models, and copy the name exactly.")
    return found, ""


STEM_PAIRS = tuple(p for p in c.ENSEMBLE_MAIN_STEM if p != c.CHOOSE_STEM_PAIR)


def _ensemble_weights(registry, items: list[str], models: list[str], algorithm: str) -> tuple[dict[str, int], str]:
    """The --weight values as the table the window stores (model tag -> weight), or the message for
    the first wrong one. A weight of 1 is the model counting once, as without the option."""
    from uvr6.audio import ensemble_algorithms as EA

    table: dict[str, int] = {}
    for item in items:
        name, sep, raw = item.rpartition("=")
        name = name.strip()
        if not sep or not name:
            return {}, (f"bad --weight value: {item!r}\nWrite the model as in --model, then = and the weight, "
                        f"for example \"MDX-Net: UVR-MDX-NET Inst HQ 5=3\".")
        try:
            number = int(raw.strip())
        except ValueError:
            number = 0
        if not EA.MIN_WEIGHT <= number <= EA.MAX_WEIGHT:
            return {}, f"A weight is a whole number from {EA.MIN_WEIGHT} to {EA.MAX_WEIGHT} (got {raw.strip()!r} for {name})."
        model = registry.find_by_tag(name) if c.ENSEMBLE_PARTITION in name else None
        if model is None or model.ensemble_tag not in models:
            return {}, f"--weight names a model that is not in this ensemble: {name}\nWrite it exactly as in --model."
        table[model.ensemble_tag] = number
    if table and not EA.uses_weights(algorithm):
        return {}, (f"--weight does nothing with {algorithm}. A weight counts in an average only: "
                    f"use Average or Average Spec in --algorithm.")
    return EA.clean_weights(table), ""


def _ensemble_choices(stem_pair: str, algorithm: str | None) -> tuple[str, str, str]:
    """The stem pair and the algorithm the window would offer, or the message for a wrong one.

    The same lists as the Ensemble panel: algorithm pairs for a stem pair, single algorithms for
    4 Stem and Multi-stem, the first of the list when none is given. A wrong value stops the
    command before anything runs."""
    from uvr6.audio import ensemble_algorithms as EA

    pair = next((p for p in STEM_PAIRS if p.lower() == (stem_pair or "").strip().lower()), None)
    if pair is None:
        return "", "", (f"Unknown stem pair: {stem_pair}\nUse one of: " + ", ".join(f"'{p}'" for p in STEM_PAIRS))
    single = pair in (c.FOUR_STEM_ENSEMBLE, c.MULTI_STEM_ENSEMBLE)
    options = tuple(EA.ALGORITHMS) if single else tuple(EA.PAIRS)
    if algorithm is None:
        return pair, options[0], ""

    def known(name: str) -> str | None:
        name = EA.key_of(name.strip())
        return next((a for a in EA.ALGORITHMS if a.lower() == name.lower()), None)

    first, sep, second = algorithm.partition("/")
    if single and not sep:
        found = known(first)
    elif not single and sep:
        # any two algorithms, as a saved ensemble may hold: the menu lists the usual pairs
        a, b = known(first), known(second)
        found = f"{a}/{b}" if a and b else None
    else:
        found = None
    if found is None:
        how = "one algorithm" if single else "two algorithms joined by a slash"
        return "", "", (f"Unknown algorithm for {pair}: {algorithm}\nUse {how}, for example "
                        + ", ".join(f"'{o}'" for o in options[:4]) + ". The algorithms are: "
                        + ", ".join(EA.ALGORITHMS) + ".")
    return pair, found, ""


def cmd_separate(args, paths, registry, metadata, store) -> int:
    settings = Settings() if args.defaults else store.load()
    settings.export_path = args.output
    if args.cpu:
        settings.is_gpu_conversion = False
    if args.format:
        settings.save_format = args.format
    for item in args.set:
        key, _, value = item.partition("=")
        if not key or not value:
            print(f"bad --set value: {item!r}", file=sys.stderr)
            return EXIT_USAGE
        if key not in Settings.KEYS:
            print(f"unknown setting: {key}", file=sys.stderr)
            return EXIT_USAGE
        parsed, problem = _setting_value(key, value)
        if problem:
            print(problem, file=sys.stderr)
            return EXIT_USAGE
        settings[key] = parsed

    method = METHODS[args.method]
    ensemble = EnsembleSelection()
    if method == c.ENSEMBLE_MODE:
        models, problem = _resolve_models(registry, method, list(args.model))
        stem_pair, algorithm, choice_problem = _ensemble_choices(args.stem_pair, args.algorithm)
        problem = problem or choice_problem
        weights: dict[str, int] = {}
        if not problem:
            weights, problem = _ensemble_weights(registry, list(args.weight), models, algorithm)
        if problem:
            print(problem, file=sys.stderr)
            return EXIT_USAGE
        ensemble = EnsembleSelection(main_stem=stem_pair, algorithm=algorithm, selected_models=models, weights=weights)
    else:
        if args.weight:
            print("--weight is for ensembles: use it with --method ensemble.", file=sys.stderr)
            return EXIT_USAGE
        key = {c.VR_ARCH_PM: "vr_model", c.MDX_ARCH_TYPE: "mdx_net_model", c.DEMUCS_ARCH_TYPE: "demucs_model"}[method]
        name = args.model[-1] if args.model else str(settings[key] or "")
        if name and name not in (c.CHOOSE_MODEL, c.NO_MODEL):
            models, problem = _resolve_models(registry, method, [name])
            if problem:
                print(problem, file=sys.stderr)
                return EXIT_USAGE
            settings[key] = models[0]
        elif args.model:
            settings[key] = name

    inputs = expand_input_paths(args.inputs, settings.is_accept_any_input)
    job = SeparationJob(settings=settings, input_paths=inputs, process_method=method, ensemble=ensemble)
    os.makedirs(args.output, exist_ok=True)
    problem = validate_job(job)
    if problem:
        print(problem, file=sys.stderr)
        return EXIT_USAGE
    long_note = long_path_warning(job)
    if long_note:
        print(long_note, file=sys.stderr)

    reporter = ConsoleReporter()
    if args.timings:
        settings.is_show_timings = True
        settings.is_benchmark_mode = True     # exact stage times: the device is synchronized at stage ends
    result: JobResult = run_separation(job, paths, registry, metadata, reporter)
    registry.save_cache()
    if result.error:
        print(f"\nError: {result.error}", file=sys.stderr)
        return EXIT_FAILED
    print("\n" + tr("Written:"))
    for f in result.written_files:
        print(f"  {f}")
    return EXIT_OK if result.ok else EXIT_FAILED


def _ask(prompt: str) -> str:
    """One answer typed by the developer, or "" when nobody can type (a script, a pipe)."""
    if not sys.stdin or not sys.stdin.isatty():
        return ""
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        return ""


def cmd_make_model_card(args) -> int:
    """``make-model-card``: uvr.json for a config driven model. The arguments are checked
    first, nothing is written unless every check passes."""
    from pathlib import Path

    from uvr6.models import card_builder as B
    from uvr6.models import model_card as M
    from uvr6.version import VERSION

    model = Path(args.model)
    if not model.is_file():
        print(tr("The file {name} wasn't found.").format(name=args.model), file=sys.stderr)
        return EXIT_USAGE
    if args.config and not Path(args.config).is_file():
        print(tr("The file {name} wasn't found.").format(name=args.config), file=sys.stderr)
        return EXIT_USAGE
    name = args.name or _ask(tr("Model name [{default}]: ").format(default=model.stem)) or model.stem
    author = args.author or _ask(tr("Your name or Hugging Face user name: "))
    if not author:
        print(tr("Add --author with your name or Hugging Face user name."), file=sys.stderr)
        return EXIT_USAGE
    license = args.license or _ask(tr("License (for example MIT) [Unknown]: ")) or "Unknown"
    links = {"model_page": args.page, "source": args.source}
    for key, value in links.items():
        if value and M.link_problem(value):
            print(tr("The link {link} can't go in a card: {reason}").format(link=value, reason=M.link_problem(value)), file=sys.stderr)
            return EXIT_USAGE
    out = Path(args.out) if args.out else model.resolve().parent
    target = out if out.name == M.CARD_NAME else out / M.CARD_NAME
    add_to = target if target.is_file() else None
    try:
        result = B.make_card(model, args.config, name=name, author=author, license=license, network=args.network,
                             is_karaoke=args.karaoke, links=links, out=target, add_to=add_to,
                             made_with=f"UVR_CLI {VERSION}")
    except B.BuildError as e:
        print(e.message, file=sys.stderr)
        return EXIT_USAGE if e.code in ("not_found", "bad_text", "add_to") else EXIT_FAILED
    if add_to is not None:
        print(tr("The model was added to the uvr.json that was already there."))
    print(B.upload_text(result))
    return EXIT_OK


def _printable_streams() -> None:
    """A file name the output's encoding cannot write is printed with escapes, never raised.

    On Windows an output that is redirected to a file or a pipe is written in the ANSI code page.
    A track or folder name outside that page (Chinese, Japanese, Cyrillic on a Western machine)
    would otherwise raise UnicodeEncodeError in the middle of a separation."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError, OSError):
            pass                       # no stream (a windowed build) or one that cannot be reconfigured


def main(argv=None) -> int:
    _printable_streams()
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    from uvr6.inference import amd_setup

    if args.command == "devices":
        # the devices separate sees, with the same indices: the AMD integrated graphics are hidden
        # first here too (the folders are only read for the AMD tools and their cache)
        try:
            device_paths = make_environment(args)[0]
        except Exception:
            device_paths = None
        amd_setup.hide_integrated(device_paths)
        return cmd_devices()
    paths, registry, metadata, store = make_environment(args)
    amd_setup.hide_integrated(paths)    # the AMD build: before torch loads
    _load_language(store)
    if args.command == "list-models":
        return cmd_list_models(paths, registry, metadata)
    if args.command == "separate":
        return cmd_separate(args, paths, registry, metadata, store)
    if args.command == "make-model-card":
        return cmd_make_model_card(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
