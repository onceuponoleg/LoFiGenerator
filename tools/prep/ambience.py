from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from .io_utils import SUPPORTED_EXT, TARGET_SR, load_audio_stereo, safe_slug

AMBIENCE_PROFILES: dict[str, dict[str, float]] = {
    "rain":   {"hpf": 260.0, "lpf": 1850.0, "rms": 0.030},
    "cafe":   {"hpf": 260.0, "lpf": 2100.0, "rms": 0.028},
    "forest": {"hpf": 280.0, "lpf": 2800.0, "rms": 0.028},
    "city":   {"hpf": 240.0, "lpf": 1700.0, "rms": 0.028},
    "sea":    {"hpf": 250.0, "lpf": 1650.0, "rms": 0.028},
    "fire":   {"hpf": 280.0, "lpf": 2400.0, "rms": 0.030},
    "wind":   {"hpf": 240.0, "lpf": 1600.0, "rms": 0.026},
    "vinyl":  {"hpf": 240.0, "lpf": 6500.0, "rms": 0.038},
}


def _select_steadiest_segment(audio: np.ndarray, sr: int, target_sec: float) -> np.ndarray:
    dur = len(audio) / sr
    if dur > 16.0:
        trim = int(1.5 * sr)
        audio = audio[trim:-trim]
        dur = len(audio) / sr

    if dur <= target_sec + 4.0:
        return audio.copy()

    sec_count = len(audio) // sr
    win_sec = min(int(target_sec), sec_count)
    mono = np.mean(audio[: sec_count * sr], axis=1).reshape(sec_count, sr)
    rms_1s = np.sqrt(np.mean(mono ** 2, axis=1)) + 1e-7

    best_start = 0
    best_score = float("inf")
    global_med = float(np.median(rms_1s))

    for s in range(0, sec_count - win_sec + 1):
        w = rms_1s[s : s + win_sec]
        med = float(np.median(w))
        if med < max(1e-4, global_med * 0.25):
            continue
        spike_ratio = float(np.max(w)) / med
        variation = float(np.std(w)) / (float(np.mean(w)) + 1e-7)
        score = spike_ratio + 2.0 * variation
        if score < best_score:
            best_score = score
            best_start = s

    return audio[best_start * sr : (best_start + win_sec) * sr].copy()


def _make_seamless_loop(audio: np.ndarray, sr: int, fade_sec: float = 3.5) -> np.ndarray:
    n = len(audio)
    fade_n = min(int(fade_sec * sr), n // 3)
    if fade_n < int(0.2 * sr):
        return audio

    body = audio[:-fade_n].copy()
    tail = audio[-fade_n:]
    theta = np.linspace(0.0, np.pi * 0.5, fade_n, dtype=np.float32)[:, None]
    body[:fade_n] = body[:fade_n] * np.sin(theta) + tail * np.cos(theta)
    return body


def process_ambience_clip(
    audio: np.ndarray,
    sr: int,
    category: str,
    target_sec: float = 45.0,
    fade_sec: float = 3.5,
) -> np.ndarray | None:
    prof = AMBIENCE_PROFILES[category]
    audio = audio - np.mean(audio, axis=0, keepdims=True)
    if len(audio) < int(4.0 * sr) or float(np.max(np.abs(audio))) < 1e-4:
        return None

    seg = _select_steadiest_segment(audio, sr, target_sec=target_sec)
    sos_hp = signal.butter(2, prof["hpf"], btype="high", fs=sr, output="sos")
    sos_lp = signal.butter(2, prof["lpf"], btype="low", fs=sr, output="sos")
    seg = signal.sosfilt(sos_hp, seg, axis=0)
    seg = signal.sosfilt(sos_lp, seg, axis=0).astype(np.float32)

    rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-7
    ceil = rms * 5.0
    seg = (np.tanh(seg / ceil) * ceil).astype(np.float32)

    loop = _make_seamless_loop(seg, sr, fade_sec=fade_sec)
    cur_rms = float(np.sqrt(np.mean(loop ** 2))) + 1e-7
    loop = loop * np.float32(prof["rms"] / cur_rms)

    peak = float(np.max(np.abs(loop)))
    if peak > 0.65:
        loop = (np.tanh(loop * (1.2 / peak)) * np.float32(0.60)).astype(np.float32)
    return loop


def cmd_ambience(raw_dir: Path, out_dir: Path, clear: bool, max_sec: float) -> None:
    print("=== Подготовка группы: ФОНОВЫЕ ПОДЛОЖКИ (ambience) ===")
    total_saved = 0

    for cat in AMBIENCE_PROFILES:
        in_cat = raw_dir / cat
        out_cat = out_dir / cat
        in_cat.mkdir(parents=True, exist_ok=True)
        out_cat.mkdir(parents=True, exist_ok=True)

        if clear:
            for old in out_cat.glob("*.wav"):
                old.unlink()

        files = sorted(
            p for p in in_cat.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXT
        )
        if not files:
            print(f"  [{cat:6s}] пусто — положите исходники в {in_cat}")
            continue

        cat_count = 0
        for src in files:
            try:
                audio = load_audio_stereo(src, TARGET_SR)
            except Exception as exc:
                print(f"  [SKIP] {src.name}: {exc}")
                continue

            loop = process_ambience_clip(audio, TARGET_SR, cat, target_sec=max_sec)
            if loop is None:
                print(f"  [SKIP] {src.name}: слишком короткий (< 4с) или тихий")
                continue

            dest = out_cat / f"{safe_slug(src.stem)}.wav"
            sf.write(dest, loop, TARGET_SR, subtype="PCM_16")
            print(f"  [{cat:6s}] {src.name} -> {dest.name} (бесшовный луп {len(loop)/TARGET_SR:.1f}с)")
            cat_count += 1
            total_saved += 1

        print(f"  [{cat:6s}] готово: {cat_count} лупов -> {out_cat}")

    print(f"\nИтого готовых фоновых лупов: {total_saved}")
