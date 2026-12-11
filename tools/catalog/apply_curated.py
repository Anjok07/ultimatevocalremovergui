"""Attach the curated descriptions to the models of uvr6/data/model_catalog.json they name.

    python tools/catalog/apply_curated.py

A description is attached only when its ``entry_name`` is the exact name of a model in the
catalog. One without an ``entry_name`` (its model is not in the catalog yet) is listed and left
alone: nothing is attached to the nearest name.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from uvr6.models import model_catalog as MC  # noqa: E402

CURATED = Path(__file__).with_name("curated_instrumental_descriptions.json")
CATALOG = ROOT / "uvr6" / "data" / MC.BUNDLED_FILE


def main() -> int:
    curated = MC.read_file(CURATED)
    document = MC.read_file(CATALOG)
    by_name = {m["match"]["name"]: m for m in document["models"] if isinstance(m.get("match"), dict)}
    attached, waiting = [], []
    for item in curated["descriptions"]:
        model = by_name.get(item.get("entry_name") or "")
        if model is None:
            waiting.append(item["label"])
            continue
        description = {k: v for k, v in item["description"].items() if v}
        model["description"] = description
        model["tier"] = item["tier"]
        model["model_type"] = item["model_type"]
        model.setdefault("categories", ["instrumental"])
        attached.append(f'{item["label"]} -> {model["id"]}')
    good, problems = MC.validate_document(document)
    for text in problems:
        print("PROBLEM", text)
    if problems:
        return 1
    CATALOG.write_text(MC.dumps(document), encoding="utf-8", newline="\n")
    print("attached:", *attached, sep="\n  ")
    print("waiting for their model to be in the catalog:", *waiting, sep="\n  ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
