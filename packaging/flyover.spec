# PyInstaller recipe for the Mac app: pyinstaller packaging/flyover.spec
from pathlib import Path

root = Path(SPECPATH).parent
tools = root / "build/ffmpeg"  # made by packaging/build_ffmpeg.sh
verdicts = root / "src/flyover/m0_verdicts.json"
a = Analysis(
    [str(root / "packaging/launch.py")],
    pathex=[str(root / "src")],
    binaries=[(str(tools / "ffmpeg"), "bin"), (str(tools / "ffprobe"), "bin")],
    datas=[(str(root / "src/flyover/app/web"), "flyover/app/web"), (str(tools / "FFMPEG-LICENSE.txt"), "bin")]
    + ([(str(verdicts), "flyover")] if verdicts.exists() else []),
    hiddenimports=["flyover.audio"],
    excludes=["tkinter", "PIL", "pytest", "scipy", "numba", "pyarrow"],
)
exe = EXE(PYZ(a.pure), a.scripts, exclude_binaries=True, name="Flyover", console=False)
files = COLLECT(exe, a.binaries, a.datas, name="Flyover")
app = BUNDLE(
    files,
    name="Flyover.app",
    icon=str(root / "packaging/icon.png"),
    bundle_identifier="io.github.zaydi08.flyover",
    info_plist={
        "CFBundleShortVersionString": "0.0.1",
        "LSMinimumSystemVersion": "13.0",
        "NSHighResolutionCapable": True,
        "NSRequiresAquaSystemAppearance": False,
    },
)
