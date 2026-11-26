# -*- mode: python ; coding: utf-8 -*-
import json
import os
from pathlib import Path
from PyInstaller.utils.win32.versioninfo import (
    FixedFileInfo, StringFileInfo, StringStruct, StringTable, VarFileInfo, VarStruct, VSVersionInfo,
)

root = Path(SPECPATH)
metadata_path = Path(os.environ.get("FORECASTER_BUILD_METADATA", root / "app_version.json"))
version = json.loads(metadata_path.read_text(encoding="utf-8-sig"))["version"]
numbers = tuple(map(int, version.split("."))) + (0,)
version_info = VSVersionInfo(
    ffi=FixedFileInfo(filevers=numbers, prodvers=numbers, mask=0x3f, flags=0,
                      OS=0x40004, fileType=1, subtype=0, date=(0, 0)),
    kids=[
        StringFileInfo([StringTable("040904B0", [
            StringStruct("FileDescription", "Displacement Forecaster"),
            StringStruct("FileVersion", version),
            StringStruct("ProductName", "Forecaster"),
            StringStruct("ProductVersion", version),
            StringStruct("OriginalFilename", "Forecaster.exe"),
        ])]),
        VarFileInfo([VarStruct("Translation", [1033, 1200])]),
    ],
)

a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=[],
    datas=[(str(metadata_path), "."),
           (str(root / "logo.png"), "."),
           (str(root / "scripts" / "install.ps1"), "scripts"),
           (str(root / "scripts" / "update-helper.ps1"), "scripts")],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='Forecaster',
    icon=str(root / "logo.png"),
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    version=version_info,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
