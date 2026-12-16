from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from engine.paths import find_ffmpeg

TARGET_SR = 44100
SUPPORTED_EXT = {".wav", ".flac", ".ogg", ".aif", ".aiff", ".mp3", ".m4a", ".webm"}


def safe_slug(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    return slug[:48] or "sample"


def load_audio_stereo(path: Path, target_sr: int = TARGET_SR) -> np.ndarray:
    """Читает аудио через soundfile, а mp3/m4a — через ffmpeg."""
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        else:
            data = data[:, :2]
        if sr != target_sr:
            g = int(np.gcd(target_sr, sr))
            data = signal.resample_poly(data, target_sr // g, sr // g, axis=0).astype(np.float32)
        return data
    except Exception:
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            raise RuntimeError(f"Не удалось прочитать {path.name} (для mp3/m4a нужен ffmpeg)")
        cmd = [
            ffmpeg, "-v", "error", "-i", str(path),
            "-f", "f32le", "-acodec", "pcm_f32le",
            "-ac", "2", "-ar", str(target_sr), "pipe:1",
        ]
        raw = subprocess.run(cmd, check=True, capture_output=True).stdout
        if not raw:
            raise RuntimeError(f"ffmpeg вернул пустой поток для {path.name}")
        return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()
