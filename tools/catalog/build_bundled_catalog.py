"""Write uvr6/data/model_catalog.json from what the tree already records about every model.

    python tools/catalog/build_bundled_catalog.py            write the file
    python tools/catalog/build_bundled_catalog.py --check    say what would change, write nothing

One catalog model per entry of the bundled download lists. Nothing is invented: the network is
the family the Download Center already shows, the model type is the use case table's, the author
is the download lists' own statement (``model_info``, or the "(by NAME)" a name ends in), the
licence is ``model_info``'s. What the tree does not record stays out, and the Download Center
shows "Not specified" for it.

A model that is already in the file keeps its id and everything that was written by hand (its
description, tier, contributor, maintainer, model and source links): run it again after the
download lists change and only the derived fields follow. The ids are stable from the first run.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from uvr6 import constants as c  # noqa: E402
from uvr6.models import MetadataTables  # noqa: E402
from uvr6.models import catalog as cat  # noqa: E402
from uvr6.models import families as F  # noqa: E402
from uvr6.models import model_catalog as MC  # noqa: E402
from uvr6.models import use_cases as U  # noqa: E402
from uvr6.paths import AppPaths  # noqa: E402

ARCH_SHORT = {c.VR_ARCH_TYPE: "vr", c.MDX_ARCH_TYPE: "mdx", c.DEMUCS_ARCH_TYPE: "demucs", "Apollo": "apollo",
              "MedleyVox": "medleyvox", "AudioSR": "audiosr", "Historical Denoiser": "denoiser", "UniverSR": "universr"}
HAND_WRITTEN = ("description", "tier", "contributor", "maintainer", "model_url", "capabilities", "install", "download")
BY = re.compile(r"\|\s*\(by ([^)]+)\)\s*$")


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def make_id(entry, taken: set) -> str:
    primary = entry.primary_file
    stem = Path(primary.name).stem if primary is not None else entry.display_name
    base = f"{ARCH_SHORT.get(entry.arch, slug(entry.arch))}.{slug(stem)}"[:90]
    candidate, n = base, 1
    if candidate in taken:
        candidate = f"{base}.{slug(entry.family)}"[:94]
    while candidate in taken:
        n += 1
        candidate = f"{base}.{n}"
    return candidate


def derive(entry, metadata) -> dict:
    """The fields the tree itself states about ``entry``."""
    model: dict = {"match": {"arch": entry.arch, "name": entry.name}}
    family = F.catalog_family(entry, metadata)
    if family is not None and family.name:
        model["network"] = family.name
    uses = F.catalog_use_cases(entry)
    if uses:
        model["model_type"] = " / ".join(U.LABELS[u] for u in uses)
        model["categories"] = list(uses)
    info = entry.info or {}
    author = str(info.get("author") or "").strip()
    if not author:
        found = BY.search(entry.name)
        author = found.group(1).strip() if found else ""
    if author:
        model["author"] = author
    if str(info.get("source") or "").strip():
        model["source_url"] = info["source"].strip()
    if "license" in info or "license_url" in info:
        model["license"] = {"name": str(info.get("license") or "").strip(), "url": str(info.get("license_url") or "").strip()}
    return model


def build(paths) -> dict:
    metadata = MetadataTables(paths)
    data = cat.merge_catalog_data(cat.BundledCatalogSource(cat.bundled_catalog_file(paths)).fetch(), cat.uvr6_catalog_data(paths))
    entries = cat.parse_download_checks(data, paths).entries
    existing = []
    target = MC.bundled_file(paths)
    if target.is_file():
        existing = MC.read_file(target).get("models", [])
    by_match = {(m.get("match", {}).get("arch") or "", m.get("match", {}).get("name")): m for m in existing if isinstance(m.get("match"), dict)}
    taken = {m["id"] for m in existing if isinstance(m.get("id"), str)}
    models = []
    for entry in entries:
        old = by_match.get((entry.arch, entry.name))
        model = {"id": old["id"] if old else make_id(entry, taken)}
        taken.add(model["id"])
        model.update(derive(entry, metadata))
        if old:
            for key in HAND_WRITTEN:
                if key in old:
                    model[key] = old[key]
            for key in ("author", "source_url", "license", "network", "model_type", "categories", "name"):
                if key in old and key not in model:
                    model[key] = old[key]             # stated by hand where the tree states nothing
            if "recommended" in old:
                model["recommended"] = old["recommended"]     # its place in the Download Center's order
        models.append(model)
    # a model that carries its own download, or sits behind a sign-in (gated), is not in the download
    # lists: it stays as it is
    models += [m for m in existing if (isinstance(m.get("download"), dict) or isinstance(m.get("gated"), dict))
               and not isinstance(m.get("match"), dict)]
    # every model keeps the place it has in the file, a new one comes last
    place = {m["id"]: n for n, m in enumerate(existing) if isinstance(m.get("id"), str)}
    models.sort(key=lambda m: place.get(m["id"], len(place)))
    document = MC.new_document(models)
    if target.is_file():
        old_document = MC.read_file(target)
        if old_document.get("models") == models:
            document["updated"] = old_document.get("updated", document["updated"])
    return document


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    paths = AppPaths(base_dir=ROOT, user_data_dir=ROOT / ".catalog_build_unused", models_dir=ROOT / ".catalog_build_unused")
    document = build(paths)
    good, problems = MC.validate_document(document)
    for text in problems:
        print("PROBLEM", text)
    target = MC.bundled_file(paths)
    text = MC.dumps(document)
    current = target.read_text(encoding="utf-8") if target.is_file() else ""
    print(f"{len(good)} models, {len(problems)} problems, {'unchanged' if text == current else 'changed'}: {target}")
    if not args.check and text != current and not problems:
        target.write_text(text, encoding="utf-8", newline="\n")
        print("written")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
