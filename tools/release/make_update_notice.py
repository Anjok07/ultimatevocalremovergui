"""Writes update_notice.json for a new Windows release, with the patch of every build, so UVR6 can download and
install its own patch from inside the app (uvr6/app_update.py). Nothing is typed by hand: the links follow the
release's file names, and each patch's SHA-256 and size come from the release folder itself.

    python tools/release/make_update_notice.py v6.0.3 RELEASE_FOLDER OUT_FILE [--keep OLD_NOTICE]
                                               [--message TEXT] [--patch-from v6.0.0]

RELEASE_FOLDER holds the files exactly as they go up to the GitHub release: UVR_v6.0.3_patch.exe,
UVR_v6.0.3_RTX50_patch.exe, UVR_v6.0.3_AMD_patch.exe, UVR_v6.0.3_DirectML_patch.exe and SHA256SUMS.txt. Every
patch is hashed again and must match SHA256SUMS.txt. A build whose patch is not there is left out (that build
gets the download page). --keep copies the Mac and Linux entries of the notice that is online now.
--patch-from: the oldest version the patches can update (leave it out when every UVR6 can take them).

The file it writes is checked by reading it back the way UVR6 reads it."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from uvr6 import app_update as A  # noqa: E402
from uvr6 import constants as c  # noqa: E402
from uvr6 import update_check as U  # noqa: E402


def read_sums(path: Path) -> dict:
    sums = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 64:
            sums[parts[1].lstrip("*")] = parts[0].lower()
    return sums


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_notice(version: str, folder: Path, keep: dict | None = None, message: str = "", patch_from: str = "") -> dict:
    if not version.startswith("v") or U.parse_version(version) is None:
        raise SystemExit(f"{version} is not a version as the release tags write it (v6.0.3)")
    if patch_from and (not patch_from.startswith("v") or U.parse_version(patch_from) is None):
        raise SystemExit(f"--patch-from {patch_from} is not a version as the release tags write it (v6.0.0)")
    folder = Path(folder)
    sums = read_sums(folder / "SHA256SUMS.txt")
    patches = {}
    for build, suffix in A.BUILDS.items():
        name = f"UVR_{version}{suffix}_patch.exe"
        path = folder / name
        if not path.is_file():
            print(f"no {name}: the {build} build gets the download page")
            continue
        actual = sha256(path)
        if sums.get(name) != actual:
            raise SystemExit(f"{name}: SHA256SUMS.txt says {sums.get(name)}, the file is {actual}")
        patches[build] = {"url": A.patch_link(version, build), "sha256": actual, "size": path.stat().st_size}
    entry = {"version": version, "page": f"{c.UVR_GITHUB_LINK}/releases/tag/{version}", "message": message}
    if patch_from:
        entry["patch_from"] = patch_from
    if patches:
        entry["patches"] = patches
    notice = {"windows": entry}
    for platform in ("mac", "linux"):
        if keep and platform in keep:
            notice[platform] = keep[platform]
    return notice


def check_notice(notice: dict, version: str) -> None:
    """Reads the notice back as UVR6 reads it, from the oldest version the patches update: every build
    named gets its own patch, with the size and SHA-256 written."""
    before = notice["windows"].get("patch_from") or "v0.0.1"
    for build, written in notice["windows"].get("patches", {}).items():
        offered = U.read_notice(notice, current=before, platform="win32", build=build)
        if offered is None or offered.version != version or offered.patch is None or offered.patch.build != build \
                or offered.patch.sha256 != written["sha256"] or offered.patch.size != written["size"]:
            raise SystemExit(f"UVR6 would not read the {build} patch of this notice as written")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("version")
    p.add_argument("folder")
    p.add_argument("out")
    p.add_argument("--keep", help="the update_notice.json online now (its Mac and Linux entries are kept)")
    p.add_argument("--message", default="")
    p.add_argument("--patch-from", default="")
    args = p.parse_args(argv)
    keep = json.loads(Path(args.keep).read_text(encoding="utf-8-sig")) if args.keep else None
    notice = make_notice(args.version, Path(args.folder), keep, args.message, args.patch_from)
    check_notice(notice, args.version)
    lines = ["{"] + [f'"{k}": {json.dumps(v, ensure_ascii=False)}' + ("," if i < len(notice) - 1 else "")
                     for i, (k, v) in enumerate(notice.items())] + ["}"]
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: {len(notice['windows'].get('patches', {}))} patches")
    return 0


if __name__ == "__main__":
    sys.exit(main())
