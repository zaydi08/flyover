# PyInstaller recipe for the Mac app: pyinstaller packaging/flyover.spec
from pathlib import Path

root = Path(SPECPATH).parent
version = (root / "src/flyover/__init__.py").read_text().split('__version__ = "')[1].split('"')[0]
tools = root / "build/ffmpeg"  # made by packaging/build_ffmpeg.sh
verdicts = root / "src/flyover/m0_verdicts.json"
terrain = root / "build/dem_conus.npz"  # made by packaging/build_terrain.py
a = Analysis(
    [str(root / "packaging/launch.py")],
    pathex=[str(root / "src")],
    binaries=[(str(tools / "ffmpeg"), "bin"), (str(tools / "ffprobe"), "bin")],
    datas=[(str(root / "src/flyover/app/web"), "flyover/app/web"), (str(tools / "FFMPEG-LICENSE.txt"), "bin")]
    + [(str(verdicts), "flyover"), (str(terrain), "flyover")],
    hiddenimports=["flyover.audio", "flyover.api", "certifi"],
    excludes=["tkinter", "PIL", "pytest", "rasterio", "matplotlib"],
)
# Parts of Arrow for cloud storage and remote queries, which the app never uses. They are large.
unused = ("arrow_flight", "arrow_s3", "arrow_gcs", "arrow_azure")
unused_modules = ("_flight", "_s3fs", "_gcsfs", "_azurefs")


def needed(entry):
    path = Path(entry[0])
    if any(u in path.name for u in unused):  # also the links to them, or the signature is invalid
        return False
    if "pyarrow" not in path.parts:
        return True
    return not (path.name.startswith(unused_modules) or "include" in path.parts)


a.binaries = [e for e in a.binaries if needed(e)]
a.datas = [e for e in a.datas if needed(e)]
exe = EXE(PYZ(a.pure), a.scripts, exclude_binaries=True, name="Flyover", console=False)
files = COLLECT(exe, a.binaries, a.datas, name="Flyover")
app = BUNDLE(
    files,
    name="Flyover.app",
    icon=str(root / "packaging/icon.png"),
    bundle_identifier="io.github.zaydi08.flyover",
    info_plist={
        "CFBundleShortVersionString": version,
        "LSMinimumSystemVersion": "13.0",
        "NSHighResolutionCapable": True,
        "NSRequiresAquaSystemAppearance": False,
    },
)
