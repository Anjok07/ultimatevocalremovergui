#!/usr/bin/env python3
"""Build the translation template for UVR6.

Collects every visible string: the literal tr("...") calls in uvr6/ui and
every value in uvr6/ui/strings.py (the UVR5 help texts and labels, which
reach the screen through tr(S.CONSTANT)). Writes a Qt .ts file that
translators edit with Qt Linguist (or any editor), then release with

    pyside6-lrelease uvr6/ui/translations/uvr6_de.ts -qm uvr6/ui/translations/uvr6_de.qm

To start a language, copy the template:

    python tools/i18n/extract_strings.py                 # refreshes uvr6_template.ts
    cp uvr6/ui/translations/uvr6_template.ts uvr6/ui/translations/uvr6_de.ts

Setting keys, model names, architecture ids and option values written to
settings files are never collected, because the code never passes them
through tr().
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
UI_DIR = ROOT / "uvr6" / "ui"
TEMPLATE = UI_DIR / "translations" / "uvr6_template.ts"
CONTEXT = "UVR"


# Calls whose literal arguments are source strings: the function or method name maps to the
# positions of the translated arguments. Keyword arguments named hint, tooltip or source count too.
SOURCE_CALLS = {
    "tr": (0,),
    "bind_text": (1,),
    "section_label": (0,),
    "hint_label": (0,),
    "title_label": (0,),
    "labeled": (0, 2),
    "section": (0,),
    "row_label": (0,),
    "spin": (1,),
    "combo": (1, 4),
    "check": (1, 3),
    "button": (1, 3),
    "_set_note": (0,),
    "_inline_section": (0,),
    "_icon_button": (1,),
    "_toggle": (1,),
    # the help registry (uvr6/ui/help_topics.py): the title, the tooltip and the guide text of a
    # topic, and a section's title and intro; the key (the first argument) is never translated
    "_t": (1, 2, 3),
    "HelpTopic": (1, 2, 3),
    "add_section": (1, 2),
    "still_label": (0,),
    "set_drawer_link": (0,),
    # the menu buttons (uvr6/ui/widgets/menu_button.py): a title with its short form,
    # a checkable option's name, and the title of an options menu
    "set_title": (0, 1),
    "add_option": (1,),
    "OptionsMenuButton": (1,),
    # a source string marked where it is defined and translated where it is shown
    "tr_noop": (0,),
    "keep_english_note": (0, 1),
    "group_heading": (0,),
    "SearchField": (0,),
}

# Choices that live in a table and are translated where they are shown (tr(variable)), so no literal call
# names them and no line above collects them. Without this table, these would show in English in every
# language.
EXTRA_SOURCES = {
    "uvr6/ui/theme.py": ("Compact", "Normal", "Larger", "Extra Large", "Huge"),
    "uvr6/audio/alignment.py": ("Best", "Normal", "Inverted", "Global", "Segmented"),
    "uvr6/tools/matchering_options.py": ("Smooth", "Detailed", "Fast", "Slow"),
    "uvr6/constants.py": ("Denoise Model", "Auto", "All Instruments"),
    "uvr6/tools/automashup_tool.py": ("Auto", "Full Mix"),
    "uvr6/audio/ensemble_algorithms.py": (
        "Max Spectrum / Min Spectrum",
        "Max Spectrum / Max Spectrum",
        "Max Spectrum / Avg Waveform",
        "Min Spectrum / Max Spectrum",
        "Min Spectrum / Min Spectrum",
        "Min Spectrum / Avg Waveform",
        "Avg Waveform / Max Spectrum",
        "Avg Waveform / Min Spectrum",
        "Avg Waveform / Avg Waveform",
        "Median Spectrum / Median Spectrum",
        "Avg Spectrum / Avg Spectrum",
        "Max Waveform / Max Waveform",
        "Min Waveform / Min Waveform",
        "Median Waveform / Median Waveform",
    ),
    "uvr6/inference/progress.py": ("More details are available in the Process Log.",),
    "uvr6/ui/dialogs/batch_ensemble.py": ("missing",),
    "uvr6/ui/panels/audio_tools.py": ("Batch Pairs...",),
}

# The console, the tools and the model installer translate too (uvr6.translate.tr):
# every module of the package is read, except the ported networks, which show nothing.
SKIP_DIRS = ("archs",)

# Constants shown through tr(c.NAME) or tr(M.NAME): the module each alias stands for. Only the names
# that really reach a tr() call are collected (most constants are setting values, never translated).
CONSTANT_MODULES = {
    "c": ROOT / "uvr6" / "constants.py",
    "M": ROOT / "uvr6" / "inference" / "messages.py",
    "messages": ROOT / "uvr6" / "inference" / "messages.py",
}


def translated_constants() -> list[tuple[str, int, str]]:
    """(text, line, module path) for every constant that reaches tr() as ``tr(alias.NAME)`` anywhere in
    the package, read from the module the alias stands for."""
    wanted: dict[str, set[str]] = {}
    for path in package_modules():
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and _call_name(node) in ("tr", "tr_noop") and node.args):
                continue
            arg = node.args[0]
            if isinstance(arg, ast.Attribute) and isinstance(arg.value, ast.Name) and arg.value.id in CONSTANT_MODULES:
                wanted.setdefault(arg.value.id, set()).add(arg.attr)
    found: list[tuple[str, int, str]] = []
    for alias, names in wanted.items():
        module = CONSTANT_MODULES[alias]
        for text, line in string_constants(module, names):
            found.append((text, line, str(module.relative_to(ROOT))))
    return found


# Saved values a dropdown shows: uvr6.ui.widgets.common.OptionCombo shows tr(value)
# and keeps the English value. The names of uvr6/constants.py whose values appear as choices, and the
# mappers whose keys do. Stem names stay English (the translators' glossary), so they are not here.
CONSTANTS_PY = ROOT / "uvr6" / "constants.py"
CONSTANTS_SHOWN = {
    "NO_MODEL", "DOWNLOAD_MORE", "MANAGE_MODELS", "ALL_STEMS", "SECONDARY_STEM", "PRIMARY_STEM_ONLY",
    "VOCAL_STEM_ONLY", "INST_STEM_ONLY", "WIND_INST_STEM", "NO_OTHER_STEM", "NO_BASS_STEM", "NO_DRUM_STEM",
    "NO_GUITAR_STEM", "NO_PIANO_STEM", "NO_SYNTH_STEM", "NO_STRINGS_STEM", "NO_WOODWINDS_STEM", "NO_WIND_INST_STEM",
    "NO_BRASS_STEM", "CHOOSE_STEM_PAIR", "VOCAL_PAIR", "INST_PAIR", "OTHER_PAIR", "DRUM_PAIR", "BASS_PAIR",
    "FOUR_STEM_ENSEMBLE", "MULTI_STEM_ENSEMBLE", "MIN_SPEC", "MAX_SPEC", "MAX_MIN", "MAX_MAX", "MAX_AVE", "MIN_MAX",
    "MIN_MIX", "MIN_AVE", "AVE_MAX", "AVE_MIN", "AVE_AVE", "CHOOSE_ENSEMBLE_OPTION", "CLEAR_ENSEMBLE",
    "COMBINE_INPUTS", "MEDLEYVOX_MODES", "UNIVERSR_BANDWIDTHS", "AUDIOSR_CHANNEL_MODES", "DENOISE_NONE",
    "DENOISE_S", "DENOISE_M", "DEMUD_PHASE_ROTATE", "DEMUD_PHASE_INVERT", "DEMUD_COMBINE_METHODS",
    "DEMUD_PHASE_SWAP", "DEMUD_ADJUST_CLIP", "VLOW_P", "VHIGH_P", "VMAX_P", "POSITIVE_PHASE", "NEGATIVE_PHASE",
    "OFF_PHASE", "RESET_TO_DEFAULT", "VR_ARCH_SETTING_LOAD", "MDX_SETTING_LOAD", "DEMUCS_SETTING_LOAD",
    "ALL_ARCH_SETTING_LOAD", "DOWNLOAD_FAILED", "DOWNLOAD_STOPPED", "DOWNLOAD_COMPLETE", "DOWNLOAD_UPDATE_COMPLETE",
    "NO_CONNECTION", "NO_NEW_MODELS", "SINGLE_DOWNLOAD", "DOWNLOADING_ITEM", "FILE_EXISTS", "DOWNLOADING_UPDATE",
}
MAPPER_KEYS_SHOWN = {"DEVERB_MAPPER", "TIME_WINDOW_MAPPER", "INTRO_MAPPER", "VOLUME_MAPPER"}


def mapper_keys(path: Path, names: set[str]) -> list[tuple[str, int]]:
    """The keys of the named dicts that are words (a dropdown shows them), not numbers."""
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    found: list[tuple[str, int]] = []
    for node in tree.body:
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict)
                and any(isinstance(t, ast.Name) and t.id in names for t in node.targets)):
            for key in node.value.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str) and not key.value.strip().isdigit():
                    found.append((key.value, key.lineno))
    return found


def package_modules() -> list[Path]:
    package = ROOT / "uvr6"
    return [path for path in sorted(package.rglob("*.py"))
            if not any(part in SKIP_DIRS for part in path.relative_to(package).parts[:-1])]
SOURCE_KEYWORDS = ("hint", "tooltip", "source")


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        # hints.add(widget, "text") is the one generic name accepted, only on a hints object
        if func.attr == "add" and isinstance(func.value, ast.Attribute) and func.value.attr == "hints":
            return "hints.add"
        return func.attr
    return ""


def literal_tr_calls(path: Path) -> list[tuple[str, int]]:
    """(text, line) for every source string literal passed to a translating call in a module."""
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    found: list[tuple[str, int]] = []

    def take(arg) -> None:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.strip():
            found.append((arg.value, arg.lineno))

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node)
        positions = (1,) if name == "hints.add" else SOURCE_CALLS.get(name)
        if positions is None:
            continue
        for index in positions:
            if index < len(node.args):
                take(node.args[index])
        for keyword in node.keywords:
            if keyword.arg in SOURCE_KEYWORDS:
                take(keyword.value)
    return found


# Modules whose module level constants are labels shown through tr(CONSTANT): the use case labels,
# the filter labels of the picker and the Download Center. Their keys are never translated, the
# values are, so the values go into the template like the strings of strings.py.
LABEL_MODULES = (
    ROOT / "uvr6" / "models" / "use_cases.py",
    UI_DIR / "panels" / "separation.py",
    UI_DIR / "panels" / "ensemble.py",
    UI_DIR / "dialogs" / "download_center.py",
    UI_DIR / "dialogs" / "model_details.py",
    UI_DIR / "dialogs" / "error_text.py",
    ROOT / "uvr6" / "inference" / "recovery.py",
    UI_DIR / "pages.py",
    UI_DIR / "widgets" / "common.py",
    # the Model Problem text of a Roformer config saved as MDX23C (shown through tr(NAME))
    ROOT / "uvr6" / "inference" / "backends" / "mdxc.py",
)
LABEL_NAMES = {"WRONG_MODEL_TYPE_TEXT",
               "LABELS", "DESCRIPTIONS", "FILTER_LABELS", "USE_CASE_FILTER_LABELS", "ALL_MODELS", "ANY_USE_CASE",
               # the tooltip's own lines (the F1 line, the shortcut line)
               "F1_LINE", "SHORTCUT_LINE",
               "ALL_LABEL", "LENGTH_HANDLING", "LENGTH_PAD", "LENGTH_TRIM",
               # the error dialog: the explanations under the title and the categories
               "APPLE_GPU_TEXT", "APPLE_GPU_CPU_FAILED_TEXT", "GPU_COMPAT_TEXT", "GPU_COMPAT_CPU_FAILED_TEXT",
               "UNEXPECTED_TEXT", "GPU_MEMORY_TEXT", "CONTACT_DEV",
               "APPLE_GPU", "GPU_COMPAT", "GPU_MEMORY", "SYSTEM_MEMORY", "MODEL_COMPAT", "AUDIO_FILE",
               "OUTPUT_PERMISSION", "MISSING_DEPENDENCY", "UNEXPECTED",
               # the explanations friendly_error() finds by the error's text, the one of a card that
               # stopped responding, and the GPU failure and cancelled categories
               "ERROR_MAPPER", "GPU_FAILURE_TEXT", "GPU_FAILURE", "CANCELLED",
               # the Off and On of every switch (TTA in the separation drawer, the switch combos)
               "SWITCH_OFF", "SWITCH_ON",
               # the Settings Guide's page names (the sidebar shows tr(name))
               "PAGE_GENERAL", "PAGE_DOWNLOADS", "PAGE_VR", "PAGE_MDX", "PAGE_DEMUCS", "PAGE_ENSEMBLE",
               "PAGE_SECONDARY", "PAGE_PREPROC", "PAGE_ALIGN", "PAGE_PROCESS_LOG", "PAGE_ERROR",
               "PAGE_MODELS", "PAGE_ROFORMER", "PAGE_TIME_PITCH",
               # View Details of the Download Center: the notes under a contributor's text, and what a
               # model without a description or without a license says
               "EDITORIAL_NOTE", "WORKFLOW_NOTE", "NO_DESCRIPTION", "LICENSE_NONE_DECLARED", "LICENSE_NOT_RECORDED",
               # the tooltip of a missing license in the table, and the question before an outside page opens
               "LICENSE_TIP_NONE_DECLARED", "LICENSE_TIP_NOT_RECORDED", "OPEN_QUESTION"}
# the help registry's sections: (key, title, intro) tuples, the key never translated
HELP_SECTIONS_MODULE = UI_DIR / "help_topics.py"


def string_constants(path: Path | None = None, names: set[str] | None = None) -> list[tuple[str, int]]:
    """Every string value in strings.py (or in the named constants of another module), including
    the tuples (title, body) and the values of dicts."""
    path = path if path is not None else UI_DIR / "strings.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    found: list[tuple[str, int]] = []
    # the module's string constants so far: an f-string made of them ("..." f"{CONTACT_DEV}") or a
    # dict value naming one (ERROR_MAPPER) is read as the text it is at run time
    known: dict[str, str] = {}

    def resolve(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name):
            return known.get(node.id)
        if isinstance(node, ast.JoinedStr):
            parts = []
            for part in node.values:
                if isinstance(part, ast.FormattedValue) and part.conversion == -1 and part.format_spec is None:
                    value = resolve(part.value)
                else:
                    value = resolve(part)
                if value is None:
                    return None
                parts.append(value)
            return "".join(parts)
        return None

    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            value = resolve(node.value)
            if value is None and isinstance(node.value, ast.BinOp):
                try:
                    value = ast.literal_eval(node.value)
                except Exception:
                    value = None
            if isinstance(value, str):
                known[node.targets[0].id] = value

    def collect(node, line):
        if isinstance(node, (ast.Name, ast.JoinedStr)):
            value = resolve(node)
            if value is not None and value.strip():
                found.append((value, line))
            return
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.strip():
            found.append((node.value, line))
        elif isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                collect(elt, line)
        elif isinstance(node, ast.Dict):
            for value in node.values:
                collect(value, line)
        elif isinstance(node, ast.BinOp):
            try:
                value = ast.literal_eval(node)
            except Exception:
                return
            if isinstance(value, str) and value.strip():
                found.append((value, line))
        elif isinstance(node, ast.JoinedStr):
            return

    for node in tree.body:
        if isinstance(node, ast.Assign):
            if names is not None and not any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
                continue
            collect(node.value, node.lineno)
    return found


def collect_all() -> dict[str, list[tuple[str, int]]]:
    messages: dict[str, list[tuple[str, int]]] = {}
    for path in package_modules():
        if path.name == "strings.py" and path.parent == UI_DIR:
            continue
        for text, line in literal_tr_calls(path):
            messages.setdefault(text, []).append((str(path.relative_to(ROOT)), line))
    for text, line, module in translated_constants():
        messages.setdefault(text, []).append((module, line))
    constants_name = str(CONSTANTS_PY.relative_to(ROOT))
    for text, line in string_constants(CONSTANTS_PY, CONSTANTS_SHOWN) + mapper_keys(CONSTANTS_PY, MAPPER_KEYS_SHOWN):
        messages.setdefault(text, []).append((constants_name, line))
    for text, line in string_constants():
        messages.setdefault(text, []).append(("uvr6/ui/strings.py", line))
    for path in LABEL_MODULES:
        for text, line in string_constants(path, LABEL_NAMES):
            messages.setdefault(text, []).append((str(path.relative_to(ROOT)), line))
    for text, line in help_sections(HELP_SECTIONS_MODULE):
        messages.setdefault(text, []).append((str(HELP_SECTIONS_MODULE.relative_to(ROOT)), line))
    for module, texts in EXTRA_SOURCES.items():
        for text in texts:
            messages.setdefault(text, []).append((module, 1))
    return messages


def help_sections(path: Path) -> list[tuple[str, int]]:
    """The title and the intro of every (key, title, intro) tuple in the SECTIONS list."""
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    found: list[tuple[str, int]] = []
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if not any(isinstance(t, ast.Name) and t.id == "SECTIONS" for t in targets):
            continue
        value = node.value
        if not isinstance(value, (ast.List, ast.Tuple)):
            continue
        for entry in value.elts:
            if isinstance(entry, ast.Tuple) and len(entry.elts) == 3:
                for part in entry.elts[1:]:
                    try:
                        text = ast.literal_eval(part)
                    except Exception:
                        continue
                    if isinstance(text, str) and text.strip():
                        found.append((text, entry.lineno))
    return found


def write_ts(messages: dict[str, list[tuple[str, int]]], out: Path, language: str = "") -> None:
    lines = ['<?xml version="1.0" encoding="utf-8"?>', "<!DOCTYPE TS>",
             f'<TS version="2.1"{f" language={chr(34)}{language}{chr(34)}" if language else ""}>', f"<context>", f"    <name>{CONTEXT}</name>"]
    for text in sorted(messages):
        lines.append("    <message>")
        for file_name, line in messages[text][:3]:
            lines.append(f'        <location filename="{escape(file_name)}" line="{line}"/>')
        lines.append(f"        <source>{escape(text)}</source>")
        lines.append('        <translation type="unfinished"></translation>')
        lines.append("    </message>")
    lines += ["</context>", "</TS>", ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str]) -> int:
    if any(a in ("-h", "--help") for a in argv[1:]):
        print(__doc__)
        print("usage: extract_strings.py [output.ts]   (default: uvr6/ui/translations/uvr6_template.ts)")
        return 0
    out = Path(argv[1]) if len(argv) > 1 else TEMPLATE
    messages = collect_all()
    write_ts(messages, out)
    print(f"{len(messages)} strings -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
