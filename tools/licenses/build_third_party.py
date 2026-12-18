"""Write uvr6/data/third_party.json: what UVR 6 is built on, whose it is, and under which licence.

    <build environment's python> tools/licenses/build_third_party.py STAGED_FOLDER PYINSTALLER_BUILD_FOLDER [--check]

The Python libraries are read from the build environment this script runs in: each package's own
metadata gives its version, its licence, its authors and its home page, and the staged folder and
PyInstaller's archive listing say which packages are inside the bundle at all (the build tools are
not). Nothing is invented: a field a package does not state stays empty, and the home page falls
back to the package's page on PyPI.

The other components (the programs beside UVR.exe, the fonts, the networks whose code UVR's
architectures come from) are the tables below. Each licence there was read from the project
itself or from what the tree already records. "see the project page" means it was not confirmed.
"""
from __future__ import annotations

import json
import re
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "uvr6" / "data" / "third_party.json"
NOTICES = ROOT / "THIRD_PARTY_NOTICES.md"
NOT_IN_THE_BUNDLE = {"pytest", "pytest-timeout", "pip", "pyinstaller", "pyinstaller-hooks-contrib", "altgraph", "pefile",
                     "pywin32-ctypes", "iniconfig", "pluggy", "pygments"}
SEE = "see the project page"

# a licence as the package states it, made short where the statement is a paragraph
LICENCE_NAMES = {
    "scipy": "BSD-3-Clause", "numpy": "BSD-3-Clause and others (see its LICENSE)", "python-dateutil": "Apache-2.0 OR BSD-3-Clause",
    "pyside6": "LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only", "pyside6_addons": "LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only",
    "pyside6_essentials": "LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only", "shiboken6": "LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only",
    "llvmlite": "BSD-2-Clause AND Apache-2.0 WITH LLVM-exception", "matchering": "GPL-3.0",
}

PROGRAMS = [
    {"name": "Python", "author": "Python Software Foundation", "license": "PSF-2.0", "url": "https://www.python.org/",
     "note": "The language UVR is written in. Its runtime is inside the bundle."},
    {"name": "Qt for Python (PySide6) and Qt", "author": "The Qt Company", "license": "LGPL-3.0-only",
     "url": "https://www.qt.io/qt-for-python", "note": "The window and everything in it."},
    {"name": "PyTorch", "author": "The PyTorch Foundation and contributors", "license": "BSD-3-Clause",
     "url": "https://pytorch.org/", "note": "Runs every model."},
    {"name": "NVIDIA CUDA runtime libraries and cuDNN", "author": "NVIDIA Corporation",
     "license": "NVIDIA Software License Agreement (not open source)", "url": "https://developer.nvidia.com/cuda-toolkit",
     "note": "In the NVIDIA installers. They come with PyTorch and let it use an NVIDIA card."},
    {"name": "AMD ROCm libraries", "author": "Advanced Micro Devices, Inc.", "license": "several, per library (" + SEE + ")",
     "url": "https://www.amd.com/en/products/software/rocm.html",
     "note": "In the AMD installer. They let PyTorch use a Radeon card."},
    {"name": "FFmpeg", "author": "The FFmpeg developers", "license": "LGPL-3.0-or-later (FFmpeg 9.0.2, build n9.0.2-57-gd838f9f9ae of 16 November 2026, made with --enable-version3 and without --enable-gpl)",
     "url": "https://ffmpeg.org/", "note": "ffmpeg.exe and ffprobe.exe, run as separate programs to read and write audio formats. This FFmpeg build includes other libraries, LAME among them, and ffmpeg -version lists them all."},
    {"name": "LAME", "author": "The LAME project", "license": "LGPL-2.0-or-later", "url": "https://lame.sourceforge.io/",
     "note": "The MP3 encoder inside ffmpeg.exe (libmp3lame). UVR saves MP3 files with it."},
    {"name": "Rubber Band Library", "author": "Particular Programs Ltd (Breakfast Quay)", "license": "GPL-2.0-or-later",
     "url": "https://breakfastquay.com/rubberband/", "note": "rubberband.exe, run as a separate program for Time Stretch and Change Pitch."},
    {"name": "Signalsmith Stretch and Signalsmith Linear", "author": "Geraint Luff, Signalsmith Audio Ltd", "license": "MIT",
     "url": "https://github.com/Signalsmith-Audio/signalsmith-stretch",
     "note": "signalsmith_stretch.exe, UVR's own build of Signalsmith Stretch 1.4.0 and Linear 0.6.4, run as a separate program when Signalsmith is the Engine of Time Stretch, Change Pitch or AutoMashup. The licence texts are in signalsmith_stretch_LICENSE.txt."},
    {"name": "libsndfile", "author": "Erik de Castro Lopo and the libsndfile team", "license": "LGPL-2.1-or-later",
     "url": "https://libsndfile.github.io/libsndfile/", "note": "Reads and writes WAV and FLAC files."},
    {"name": "ONNX Runtime", "author": "Microsoft Corporation", "license": "MIT", "url": "https://onnxruntime.ai/",
     "note": "An optional way to run .onnx models."},
    {"name": "Inter (typeface)", "author": "Rasmus Andersson and the Inter Project Authors", "license": "SIL Open Font License 1.1",
     "url": "https://rsms.me/inter/", "note": "The interface font."},
    {"name": "Montserrat (typeface)", "author": "The Montserrat Project Authors", "license": "SIL Open Font License 1.1",
     "url": "https://github.com/JulietaUla/Montserrat", "note": "Headings in the UVR Classic theme."},
    {"name": "Questrial (typeface)", "author": "Joe Prince, Laura Meseguer and the Questrial Project Authors",
     "license": "SIL Open Font License 1.1", "url": "https://github.com/googlefonts/questrial",
     "note": "Labels in the UVR Classic theme."},
]

NETWORKS = [
    {"name": "vocal-remover (VR Architecture)", "author": "tsurumeso", "license": "MIT", "url": "https://github.com/tsurumeso/vocal-remover"},
    {"name": "KUIELab MDX-Net", "author": "KUIELab and Woosung Choi", "license": "MIT", "url": "https://github.com/kuielab/mdx-net"},
    {"name": "Demucs", "author": "Alexandre Defossez and Meta Platforms, Inc.", "license": "MIT", "url": "https://github.com/facebookresearch/demucs"},
    {"name": "Music Source Separation Training (MDX23C, Roformer, SCNet and Bandit training and reference code)",
     "author": "Roman Solovyev (ZFTurbo)", "license": "MIT", "url": "https://github.com/ZFTurbo/Music-Source-Separation-Training"},
    {"name": "BS-RoFormer and Mel-Band RoFormer", "author": "Phil Wang (lucidrains), after the papers by ByteDance", "license": "MIT",
     "url": "https://github.com/lucidrains/BS-RoFormer"},
    {"name": "SCNet", "author": "Weinan Tong (starrytong) and co-authors", "license": SEE, "url": "https://github.com/starrytong/SCNet"},
    {"name": "Bandit (cinematic audio source separation)", "author": "Karn N. Watcharasupat", "license": "Apache-2.0",
     "url": "https://github.com/kwatcharasupat/bandit"},
    {"name": "Bandit v2", "author": "Karn N. Watcharasupat, Chih-Wei Wu and Iroro Orife", "license": "Apache-2.0",
     "url": "https://github.com/kwatcharasupat/bandit-v2"},
    {"name": "Dynamic Band Splitting (DBS-BSRNN)", "author": "Kai Li (JusperLee)", "license": "Apache-2.0",
     "url": "https://github.com/JusperLee/Dynamic-Band-Splitting"},
    {"name": "SubRoformer", "author": "ArchiMickey", "license": "MIT", "url": "https://github.com/ArchiMickey/SubRoformer"},
    {"name": "Music source separation (ViT Mel RoFormer reference)", "author": "Qiuqiang Kong", "license": SEE,
     "url": "https://github.com/qiuqiangkong/music_source_separation"},
    {"name": "Apollo (audio restoration)", "author": "Kai Li (JusperLee)", "license": SEE, "url": "https://github.com/JusperLee/Apollo"},
    {"name": "MedleyVox", "author": "Chang-Bin Jeon and co-authors", "license": SEE, "url": "https://github.com/jeonchangbin49/MedleyVox"},
    {"name": "AudioSR (versatile audio super resolution)", "author": "Haohe Liu and co-authors", "license": SEE,
     "url": "https://github.com/haoheliu/versatile_audio_super_resolution"},
    {"name": "UniverSR", "author": "Woongjib Choi and co-authors", "license": "MIT", "url": "https://github.com/woongzip1/UniverSR"},
    {"name": "Historical recordings denoiser (bwe_historical_recordings)", "author": "Eloi Moliner and Vesa Valimaki", "license": SEE,
     "url": "https://github.com/eloimoliner/bwe_historical_recordings"},
    {"name": "MuScriptor",
     "author": "Simon Rouard, Michael Krause, Axel Roebel, Carl-Johann Simon-Gabriel, Alexandre Defossez (Kyutai, Mirelo AI, IRCAM)",
     "license": "MIT (code). The model weights are CC BY-NC 4.0 with conditions of use and are not distributed with UVR",
     "url": "https://github.com/muscriptor/muscriptor"},
    {"name": "DeFormer", "author": "Or Tal, Yossi Adi (Meta)",
     "license": "UVR's own implementation, under UVR's MIT license. The model weights are CC BY-NC 4.0 with conditions of use and are not distributed with UVR",
     "url": "https://github.com/facebookresearch/DeFormer"},
    {"name": "Matchering", "author": "Sergree", "license": "GPL-3.0", "url": "https://github.com/sergree/matchering"},
]


def shipped_names(staging: Path, build: Path) -> tuple[set, set]:
    on_disk = {p.name.split(".")[0].lower() for p in staging.iterdir()}
    archive = set()
    for toc in build.glob("PYZ-*.toc"):
        for name in re.findall(r"\('([A-Za-z_][A-Za-z0-9_]*)(?:\.[A-Za-z0-9_.]*)?',", toc.read_text(encoding="utf-8", errors="replace")):
            archive.add(name.lower())
    return on_disk, archive


def people(text: str) -> str:
    """Names without addresses: "A <a@b.c>, B <b@c.d>" gives "A, B"."""
    text = re.sub(r"\s*<[^>]*>", "", text or "")
    names = [n.strip(" \"'") for n in re.split(r",| and ", text) if n.strip(" \"'") and "@" not in n]
    out = []
    for name in names:
        if name not in out:
            out.append(name)
    return ", ".join(out)[:140]


def libraries(staging: Path, build: Path) -> list[dict]:
    on_disk, archive = shipped_names(staging, build)
    rows = []
    for dist in metadata.distributions():
        m = dist.metadata
        name = m.get("Name") or ""
        if not name or name.lower() in NOT_IN_THE_BUNDLE:
            continue
        tops = set()
        for f in dist.files or []:
            first = str(f).replace("\\", "/").split("/")[0]
            if not first.endswith((".dist-info", ".egg-info", ".data")) and first not in ("..", "__pycache__"):
                tops.add(first.split(".")[0].lower())
        if not (tops & on_disk or tops & archive):
            continue
        classifiers = [c.split("::")[-1].strip() for c in (m.get_all("Classifier") or []) if c.startswith("License ::")]
        stated = (m.get("License-Expression") or "").strip() or ((m.get("License") or "").strip().splitlines() or [""])[0].strip()
        licence = LICENCE_NAMES.get(name.lower()) or (stated if 0 < len(stated) <= 60 else "") or "; ".join(classifiers) or SEE
        urls = {}
        for line in m.get_all("Project-URL") or []:
            key, _, value = line.partition(",")
            urls[key.strip().lower()] = value.strip()
        home = (m.get("Home-page") or urls.get("homepage") or urls.get("home") or urls.get("repository") or urls.get("source")
                or urls.get("source code") or urls.get("documentation") or "").strip()
        if not home.startswith("https://") or "codeberg.og" in home:
            home = f"https://pypi.org/project/{name}/"
        author = people(m.get("Author") or "") or people(m.get("Author-email") or "") or people(m.get("Maintainer") or "") \
            or people(m.get("Maintainer-email") or "")
        rows.append({"name": name, "version": dist.version.split("+")[0], "license": licence, "author": author, "url": home})
    return sorted(rows, key=lambda r: r["name"].lower())


def notices_text(document: dict) -> str:
    """THIRD_PARTY_NOTICES.md: the same registry as a document to read and to ship beside UVR.exe."""
    lines = ["# Third party notices", "",
             "Ultimate Vocal Remover 6 is free and open source. The MIT license of UVR (the file `LICENSE`) covers the UVR "
             "code only. It does not cover the libraries UVR runs on, the programs and fonts that come with it, or the "
             "networks and models it can use. Each of those belongs to its authors and has its own license.", "",
             "UVR is meant to be a Swiss Army knife for audio: one free tool that brings the work of many authors together "
             "so that anyone can use it. Everything it is built on is listed here, with its authors, its license and its "
             "page. If you use UVR's code elsewhere, please credit UVR. If you use a library, a network or a model through "
             "UVR, please credit its authors and follow its license.", "",
             "Models are not part of UVR. Each model you download belongs to its authors, and its license is shown in the "
             "Download Center.", "",
             "In an installed copy, the license texts of the bundled libraries are in the `licenses` folder beside UVR.exe.", ""]
    for heading, key in (("Programs, runtimes and fonts", "programs"), ("Networks and research code", "networks"),
                         ("Libraries", "libraries")):
        lines += [f"## {heading}", "", "| Name | Authors | License | Page |", "|---|---|---|---|"]
        for row in document[key]:
            name = f"{row['name']} {row.get('version', '')}".strip()
            lines.append(f"| {name} | {row.get('author') or 'not stated'} | {row.get('license') or 'not stated'} | {row.get('url', '')} |")
        lines.append("")
    text = "\n".join(lines)
    assert "\u2014" not in text
    return text


def main(argv=None) -> int:
    args = [a for a in (argv or sys.argv[1:]) if not a.startswith("--")]
    check = "--check" in (argv or sys.argv[1:])
    if len(args) != 2:
        print(__doc__)
        return 2
    document = {
        "about": "What UVR 6 is built on. The MIT licence of UVR covers the UVR code only: every entry here belongs to its "
                 "authors and has its own licence. Written by tools/licenses/build_third_party.py.",
        "libraries": libraries(Path(args[0]), Path(args[1])),
        "programs": PROGRAMS,
        "networks": NETWORKS,
    }
    text = json.dumps(document, indent=1, ensure_ascii=False) + "\n"
    assert chr(0x2014) not in text
    current = TARGET.read_text(encoding="utf-8") if TARGET.is_file() else ""
    print(f"{len(document['libraries'])} libraries, {len(PROGRAMS)} programs and fonts, {len(NETWORKS)} networks, "
          f"{'unchanged' if text == current else 'changed'}: {TARGET}")
    notices = notices_text(document)
    old_notices = NOTICES.read_text(encoding="utf-8") if NOTICES.is_file() else ""
    if not check and text != current:
        TARGET.write_text(text, encoding="utf-8", newline="\n")
        print("written")
    if not check and notices != old_notices:
        NOTICES.write_text(notices, encoding="utf-8", newline="\n")
        print("written", NOTICES)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
