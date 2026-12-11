"""``tr`` for the code that runs without the window: the pipeline, the tools, the model installer.

The text the user reads in the console, the progress line and the install messages goes through
``tr`` so a translation can replace it. The English text is the source and the key, exactly as in
``uvr6.ui.i18n`` (whose ``tr`` this one matches). This module never imports Qt itself: when Qt is
not loaded, or no application exists (the command line before it starts one), the English comes
back unchanged.

    from uvr6.translate import tr
    reporter.write_to_console(tr("Loading {name}...").format(name=name))

What stays English on purpose: the Error Log, the Process Log and the
Verbose Mode details (``ProgressReporter.detail``), so the developer can always read what a user
sends. Exception messages stay English for the same reason: the Error Log shows them, and the
error dialog matches them in English (``ERROR_MAPPER``).
"""
from __future__ import annotations

import sys

CONTEXT = "UVR"


def tr_noop(text: str) -> str:
    """Mark ``text`` as a source string without translating it here: it is translated where it is
    shown (tools/i18n/extract_strings.py collects it)."""
    return text


def tr(text: str, context: str = CONTEXT, n: int = -1) -> str:
    """Translate ``text`` (the English source string) with the translator the application loaded."""
    if not text:
        return text
    qtcore = sys.modules.get("PySide6.QtCore")
    if qtcore is None:
        return text
    try:
        if qtcore.QCoreApplication.instance() is None:
            return text
        return qtcore.QCoreApplication.translate(context, text, None, n)
    except Exception:  # noqa: BLE001 (a translation is never a reason to stop a run)
        return text
