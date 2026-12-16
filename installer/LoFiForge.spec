# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parent

sf_datas, sf_bins, sf_hidden = collect_all("soundfile")
ff_datas = collect_data_files("imageio_ffmpeg")

project_hidden = (
    collect_submodules("api")
    + collect_submodules("engine")
    + collect_submodules("tools.synth")
)

a = Analysis(
    [str(ROOT / "launcher.py")],
    pathex=[str(ROOT)],
    binaries=sf_bins,
    datas=[
        (str(ROOT / "static"), "static"),
        *sf_datas,
        *ff_datas,
    ],
    hiddenimports=[
        *sf_hidden,
        *project_hidden,
        "app",
        "uvicorn.logging",
        "uvicorn.loops",
        "uvicorn.loops.auto",
        "uvicorn.protocols",
        "uvicorn.protocols.http",
        "uvicorn.protocols.http.auto",
        "uvicorn.protocols.websockets",
        "uvicorn.protocols.websockets.auto",
        "uvicorn.lifespan",
        "uvicorn.lifespan.on",
        "pystray._win32",
        "PIL._tkinter_finder",
        "scipy.signal",
        "scipy.ndimage",
        "tools.gen_synth_assets",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "pytest", "ruff", "httpx", "IPython", "jupyter"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="LoFiForge",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(ROOT / "static" / "favicon.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="LoFiForge",
)
