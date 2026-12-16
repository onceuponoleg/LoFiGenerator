from __future__ import annotations

import glob
import os
import shutil
import sys
from pathlib import Path

IS_FROZEN: bool = bool(getattr(sys, "frozen", False))

if IS_FROZEN:
    # В собранном PyInstaller (--onedir) статика/ресурсы лежат в _MEIPASS,
    # а изменяемые папки (assets, output) — рядом с исполняемым файлом.
    BUNDLE_DIR: Path = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    APP_DIR: Path = Path(sys.executable).resolve().parent
else:
    BUNDLE_DIR = Path(__file__).resolve().parent.parent
    APP_DIR = BUNDLE_DIR

ASSETS_DIR: Path = APP_DIR / "assets"
ASSETS_DRUMS_DIR: Path = ASSETS_DIR / "drums"
ASSETS_AMBIENCE_DIR: Path = ASSETS_DIR / "ambience"
ASSETS_INSTRUMENTS_DIR: Path = ASSETS_DIR / "instruments"
ASSETS_FOLEY_DIR: Path = ASSETS_DIR / "foley"
ASSETS_VOX_DIR: Path = ASSETS_DIR / "vox"
SYS_VOICE_DIR: Path = ASSETS_DIR / "sys_voice"

RAW_SAMPLES_DIR: Path = APP_DIR / "raw_samples"
OUTPUT_DIR: Path = APP_DIR / "output"
STEMS_DIR: Path = OUTPUT_DIR / "_stems"
DJ_CACHE_DIR: Path = OUTPUT_DIR / "dj_cache"
DJ_DIR: Path = DJ_CACHE_DIR  # обратная совместимость
FAVORITES_DIR: Path = OUTPUT_DIR / "favorites"
STATIC_DIR: Path = BUNDLE_DIR / "static"


def ensure_runtime_dirs() -> None:
    """Создаёт необходимые рабочие каталоги при старте приложения."""
    for folder in (OUTPUT_DIR, STEMS_DIR, DJ_CACHE_DIR, FAVORITES_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def find_ffmpeg() -> str | None:
    """Находит ffmpeg в PATH, во встроенном imageio-ffmpeg или в пакетах WinGet."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe

    try:
        import imageio_ffmpeg

        ff = imageio_ffmpeg.get_ffmpeg_exe()
        if ff and Path(ff).exists():
            return ff
    except Exception:
        pass

    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        pattern = os.path.join(
            local_app, "Microsoft", "WinGet", "Packages", "*FFmpeg*", "**", "ffmpeg.exe"
        )
        hits = glob.glob(pattern, recursive=True)
        if hits:
            return hits[0]

    return None
