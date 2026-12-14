"""Build from the checkout root with pyinstaller --noconfirm tools/macos/UVR.spec."""
from pathlib import Path
from PyInstaller.utils.hooks import copy_metadata, collect_data_files, collect_dynamic_libs, collect_submodules
from uvr6.version import VERSION

root = Path(SPECPATH).parents[1]
name = "Ultimate Vocal Remover"
a = Analysis(
    [str(root / "run_uvr6.py")],
    pathex=[str(root)],
    # TorchVision loads _C_stable via torch.ops instead of Python imports.
    binaries=collect_dynamic_libs("torchvision", search_patterns=["*.so", "*.dylib"]),
    datas=copy_metadata("miniaudio") + collect_data_files("uvr6") + [(str(root / f), ".") for f in ("LICENSE", "THIRD_PARTY_NOTICES.md")],
    hiddenimports=collect_submodules("uvr6") + ["matchering", "samplerate", "resampy", "soxr", "spafe"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name=name, console=False)
folder = COLLECT(exe, a.binaries, a.datas, name=name)
app = BUNDLE(
    folder,
    name=name + ".app",
    icon=str(root / "uvr6/ui/resources/img/uvr_logo_1024.png"),
    bundle_identifier="local.uvr6.desktop",
    version=VERSION.lstrip("v"),
    info_plist={
        "NSHighResolutionCapable": True,
        "CFBundleDocumentTypes": [{
            "CFBundleTypeName": "Audio",
            "CFBundleTypeRole": "Viewer",
            "LSHandlerRank": "Alternate",
            "LSItemContentTypes": ["public.audio"],
        }],
    },
)
