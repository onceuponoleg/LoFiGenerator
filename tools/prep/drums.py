from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from .io_utils import SUPPORTED_EXT, TARGET_SR, load_audio_stereo, safe_slug

DRUM_PROFILES: dict[str, dict[str, float]] = {
    "kick":  {"hpf": 28.0,  "lpf": 6800.0,  "max_dur": 0.55, "min_gap": 0.25},
    "snare": {"hpf": 110.0, "lpf": 11000.0, "max_dur": 0.50, "min_gap": 0.22},
    "hat":   {"hpf": 320.0, "lpf": 12000.0, "max_dur": 0.26, "min_gap": 0.14},
    "perc":  {"hpf": 160.0, "lpf": 11000.0, "max_dur": 0.38, "min_gap": 0.18},
}


def slice_long_recording(
    data: np.ndarray,
    sr: int,
    max_dur: float,
    min_gap: float,
    max_slices: int = 16,
) -> list[np.ndarray]:
    mono = np.max(np.abs(data), axis=1)
    global_peak = float(np.max(mono))
    if global_peak < 1e-4:
        return []

    hop = int(0.005 * sr)
    win = int(0.012 * sr)
    n_frames = max(1, (len(mono) - win) // hop)
    env = np.array(
        [float(np.max(mono[i * hop : i * hop + win])) for i in range(n_frames)],
        dtype=np.float32,
    )

    thresh = max(global_peak * 0.14, 0.015)
    min_gap_frames = max(1, int(min_gap / 0.005))

    onsets: list[int] = []
    last_f = -min_gap_frames
    for i in range(1, n_frames):
        if i - last_f < min_gap_frames:
            continue
        is_rise = env[i] >= thresh and (env[i] > env[i - 1] * 1.45 or env[i - 1] < thresh * 0.5)
        if is_rise:
            onsets.append(i * hop)
            last_f = i
            if len(onsets) >= max_slices:
                break

    if not onsets:
        return [data[: int(max_dur * sr)]]

    segments: list[np.ndarray] = []
    pre_pad = int(0.004 * sr)
    max_len = int(max_dur * sr)
    for idx, start in enumerate(onsets):
        s = max(0, start - pre_pad)
        next_s = onsets[idx + 1] - pre_pad if idx + 1 < len(onsets) else len(data)
        e = min(len(data), next_s, s + max_len)
        if e - s > int(0.03 * sr):
            segments.append(data[s:e].copy())
    return segments


def process_oneshot(seg: np.ndarray, sr: int, category: str) -> np.ndarray | None:
    prof = DRUM_PROFILES[category]
    seg = seg - np.mean(seg, axis=0, keepdims=True)
    mono_abs = np.max(np.abs(seg), axis=1)
    peak = float(np.max(mono_abs))
    if peak < 1e-4:
        return None

    start_hits = np.flatnonzero(mono_abs >= peak * 0.016)
    if len(start_hits) == 0:
        return None
    start_idx = max(0, int(start_hits[0]) - int(0.0015 * sr))
    seg = seg[start_idx:]

    max_samples = int(prof["max_dur"] * sr)
    seg = seg[:max_samples]
    mono_abs = np.max(np.abs(seg), axis=1)
    end_hits = np.flatnonzero(mono_abs >= peak * 0.006)
    if len(end_hits) > 0:
        end_idx = min(len(seg), int(end_hits[-1]) + int(0.045 * sr))
        seg = seg[:end_idx]

    if len(seg) < int(0.025 * sr):
        return None

    sos_hp = signal.butter(2, prof["hpf"], btype="high", fs=sr, output="sos")
    sos_lp = signal.butter(2, prof["lpf"], btype="low", fs=sr, output="sos")
    seg = signal.sosfilt(sos_hp, seg, axis=0)
    seg = signal.sosfilt(sos_lp, seg, axis=0).astype(np.float32)

    fi = min(len(seg), int(0.0015 * sr))
    seg[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]

    fo = min(len(seg) // 2, int(0.030 * sr))
    if fo > 4:
        seg[-fo:] *= (np.linspace(1.0, 0.0, fo, dtype=np.float32) ** 1.4)[:, None]

    cur_peak = float(np.max(np.abs(seg)))
    if cur_peak < 1e-5:
        return None
    seg = np.tanh((seg / cur_peak) * 1.18).astype(np.float32)
    final_peak = float(np.max(np.abs(seg)))
    return (seg / final_peak) * np.float32(0.89)


def cmd_drums(raw_dir: Path, out_dir: Path, clear: bool, auto_slice: bool) -> None:
    print("=== Подготовка группы: УДАРНЫЕ (drums) ===")
    total_saved = 0

    for cat, prof in DRUM_PROFILES.items():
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
            print(f"  [{cat:5s}] пусто — положите исходники в {in_cat}")
            continue

        cat_count = 0
        for src in files:
            try:
                audio = load_audio_stereo(src, TARGET_SR)
            except Exception as exc:
                print(f"  [SKIP] {src.name}: {exc}")
                continue

            dur_sec = len(audio) / TARGET_SR
            if auto_slice and dur_sec > 2.2:
                raw_segments = slice_long_recording(
                    audio, TARGET_SR, prof["max_dur"], prof["min_gap"]
                )
                print(f"  [{cat:5s}] {src.name} ({dur_sec:.1f}с) -> нарезано ударов: {len(raw_segments)}")
            else:
                raw_segments = [audio]

            base = safe_slug(src.stem)
            for idx, seg in enumerate(raw_segments):
                cleaned = process_oneshot(seg, TARGET_SR, cat)
                if cleaned is None:
                    continue
                suffix = f"_{idx + 1:02d}" if len(raw_segments) > 1 else ""
                dest = out_cat / f"{base}{suffix}.wav"
                sf.write(dest, cleaned, TARGET_SR, subtype="PCM_16")
                cat_count += 1
                total_saved += 1

        print(f"  [{cat:5s}] готово: {cat_count} семплов -> {out_cat}")

    print(f"\nИтого готовых ударных семплов: {total_saved}")
