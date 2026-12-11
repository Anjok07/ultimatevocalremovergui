"""How long the window takes to appear, and what the process weighs when it has.

    python -m tools.perf.startup [--tree /path/to/checkout] [--repeat 3] [--models DIR]

Each repeat is a fresh interpreter (the import costs are what is measured), offscreen, that
imports Qt, the window's modules, builds the context and the window, shows it and runs the
event loop until the first paint, then until the device probe (the torch import on its worker)
has answered. It prints, per phase, the seconds since the interpreter started, and the resident
set at the first paint and once the probe is in, as medians over the repeats. The first repeat
after a reboot also pays for a cold disk cache.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

PROBE = r'''
import os, sys, time, json
t0 = time.perf_counter()
import resource
os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
t_qt = time.perf_counter()
from uvr6.app import build_context
from uvr6.paths import AppPaths
from uvr6.ui import theme
from uvr6.ui.main_window import MainWindow
t_modules = time.perf_counter()
app = QApplication([])
paths = AppPaths(user_data_dir=sys.argv[1], models_dir=sys.argv[2])
paths.ensure_dirs()
ctx = build_context(paths)
theme.apply_theme(app, theme.DEFAULT_THEME, 1.0)
t_context = time.perf_counter()
win = MainWindow(ctx)
t_built = time.perf_counter()
out = {"qt": t_qt - t0, "modules": t_modules - t0, "context": t_context - t0, "built": t_built - t0}
heavy = ("torch", "scipy.signal", "librosa")

def first_paint():
    out["first_paint"] = time.perf_counter() - t0
    out["rss_first_paint_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    out["heavy_at_first_paint"] = [m for m in heavy if m in sys.modules]

def check_probe():
    if ctx.is_gpu_available is not None or time.perf_counter() - t0 > 60:
        out["probe_done"] = time.perf_counter() - t0
        out["rss_probe_done_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        out["heavy_at_probe"] = [m for m in heavy if m in sys.modules]
        app.quit()
    else:
        QTimer.singleShot(20, check_probe)

original = win.paintEvent
def paint(event):
    original(event)
    if "first_paint" not in out:
        first_paint()
        QTimer.singleShot(0, check_probe)
win.paintEvent = paint
win.show()
app.exec()
pending = list(getattr(win, "_background", []))
win.close()
from uvr6.ui import workers
for worker in pending + list(workers._detached):
    try:
        worker.wait(30000)
    except RuntimeError:
        pass
print("RESULT " + json.dumps(out))
'''


def run_once(tree: Path, models: Path | None) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        user = Path(tmp) / "user"
        models_dir = models if models is not None else Path(tmp) / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, PYTHONPATH=str(tree), QT_QPA_PLATFORM="offscreen")
        proc = subprocess.run([sys.executable, "-c", PROBE, str(user), str(models_dir)], capture_output=True, text=True,
                              env=env, cwd=str(tree), timeout=300)
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT "):
                return json.loads(line[7:])
        raise RuntimeError(proc.stderr[-2000:])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--models", type=Path, help="a models folder (default: empty)")
    ap.add_argument("--json", type=Path, help="write the runs here")
    args = ap.parse_args()
    runs = [run_once(args.tree, args.models) for _ in range(args.repeat)]
    keys = ["qt", "modules", "context", "built", "first_paint", "probe_done", "rss_first_paint_mb", "rss_probe_done_mb"]
    print(f"{args.tree} ({args.repeat} fresh interpreters, offscreen)")
    for key in keys:
        values = [r[key] for r in runs if key in r]
        if not values:
            continue
        unit = "MB" if key.startswith("rss") else "s"
        print(f"  {key:20s} median {statistics.median(values):8.2f} {unit}   (min {min(values):.2f}, max {max(values):.2f})")
    print(f"  heavy modules at the first paint: {runs[0].get('heavy_at_first_paint')}, once probed: {runs[0].get('heavy_at_probe')}")
    if args.json:
        args.json.write_text(json.dumps(runs, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
