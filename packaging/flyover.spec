# PyInstaller recipe for the Mac app: pyinstaller packaging/flyover.spec
from pathlib import Path

root = Path(SPECPATH).parent
a = Analysis(
    [str(root / "packaging/launch.py")],
    pathex=[str(root / "src")],
    datas=[(str(root / "src/flyover/app/web"), "flyover/app/web")],
    excludes=["tkinter", "PIL", "pytest"],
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
