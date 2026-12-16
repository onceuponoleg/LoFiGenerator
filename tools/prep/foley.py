from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import ndimage, signal

from .io_utils import SUPPORTED_EXT, TARGET_SR, load_audio_stereo, safe_slug

FOLEY_CATEGORIES = ("rain", "cafe", "forest", "city", "sea", "fire", "wind", "cassette")


def _spectral_denoise_stereo(audio: np.ndarray, sr: int, strength: float = 0.85, floor: float = 0.06) -> np.ndarray:
    """Вычитает монотонный стационарный шум (шипение воды/гул) через мягкую STFT-маску без артефактов."""
    out = np.empty_like(audio, dtype=np.float32)
    n = len(audio)
    for ch in range(2):
        _, _, zxx = signal.stft(audio[:, ch], fs=sr, nperseg=1024, noverlap=768)
        mag = np.abs(zxx)
        # 35-й перцентиль по времени фиксирует именно постоянный фоновый шум, не задевая редкие события
        noise_spec = np.percentile(mag, 35, axis=1, keepdims=True)
        excess = np.maximum(mag - np.float32(strength) * noise_spec, 0.0)
        gain = excess / (mag + 1e-8)
        # 2D-сглаживание маски полностью убирает «булькающие» цифровые артефакты
        gain = ndimage.uniform_filter(gain, size=(3, 7)).astype(np.float32)
        gain = np.maximum(gain, np.float32(floor))
        _, cleaned = signal.istft(zxx * gain, fs=sr, nperseg=1024, noverlap=768)
        out[:, ch] = cleaned[:n].astype(np.float32)
    return out


def _extract_foley_events(
    audio: np.ndarray,
    sr: int,
    max_clips: int = 6,
) -> list[np.ndarray]:
    """Чистит фон от шипения и вырезает только яркие интересные моменты (2–4.2с)."""
    # Ограничиваем анализ первыми 3 минутами на случай гигантских файлов
    audio = audio[: int(180.0 * sr)].copy()
    audio = audio - np.mean(audio, axis=0, keepdims=True)
    dur = len(audio) / sr
    if dur < 0.35 or float(np.max(np.abs(audio))) < 1e-4:
        return []

    # Короткий одиночный звук (щелчок кассеты, страница, кружка) — чистим мягко и оставляем целиком
    if dur <= 5.5:
        clean = _spectral_denoise_stereo(audio, sr, strength=0.60, floor=0.10)
        sos_bp = signal.butter(2, [220.0, 5200.0], btype="band", fs=sr, output="sos")
        clean = np.stack([signal.sosfilt(sos_bp, clean[:, 0]), signal.sosfilt(sos_bp, clean[:, 1])], axis=1).astype(np.float32)
        fi = min(len(clean) // 4, int(0.015 * sr))
        fo = min(len(clean) // 3, int(0.18 * sr))
        clean[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
        clean[-fo:] *= (np.linspace(1.0, 0.0, fo, dtype=np.float32) ** 1.4)[:, None]
        peak = float(np.max(np.abs(clean))) + 1e-7
        return [(clean / peak * np.float32(0.48)).astype(np.float32)]

    # Длинная запись окружения: вычитаем постоянный поток шума и ищем пики интересных событий
    clean = _spectral_denoise_stereo(audio, sr, strength=0.88, floor=0.05)
    sos_bp = signal.butter(2, [260.0, 4000.0], btype="band", fs=sr, output="sos")
    clean = np.stack([signal.sosfilt(sos_bp, clean[:, 0]), signal.sosfilt(sos_bp, clean[:, 1])], axis=1).astype(np.float32)

    # Анализируем энергию очищенного сигнала окнами по 0.15с
    hop = int(0.15 * sr)
    n_fr = len(clean) // hop
    if n_fr < 12:
        return []
    rms = np.sqrt(np.mean(clean[: n_fr * hop].reshape(n_fr, hop, 2) ** 2, axis=(1, 2))) + 1e-8
    med = float(np.median(rms))

    # Ищем локальные пики, заметно выбивающиеся над фоном (отступаем 1с от краёв)
    margin = max(6, int(1.0 / 0.15))
    candidates: list[tuple[float, int]] = []
    for i in range(margin, n_fr - margin):
        if rms[i] >= rms[i - 1] and rms[i] >= rms[i + 1] and rms[i] > med * 1.38:
            candidates.append((float(rms[i]), i))

    candidates.sort(key=lambda item: item[0], reverse=True)
    min_gap_fr = int(4.8 / 0.15)
    chosen_frames: list[int] = []
    for _, fr in candidates:
        if all(abs(fr - prev) >= min_gap_fr for prev in chosen_frames):
            chosen_frames.append(fr)
            if len(chosen_frames) >= max_clips:
                break

    # Если запись очень ровная (без ярких пиков) — берём 2 самых выразительных коротких акцента
    if not chosen_frames:
        top_idx = int(margin + np.argmax(rms[margin : n_fr - margin]))
        chosen_frames = [top_idx]

    clips: list[np.ndarray] = []
    for fr in sorted(chosen_frames):
        peak_val = rms[fr]
        # Расширяем окно вокруг пика, пока держится событие (в пределах 1.8–4.2 сек)
        left = fr
        while left > 0 and (fr - left) * 0.15 < 1.1 and rms[left] > peak_val * 0.25:
            left -= 1
        right = fr
        while right < n_fr - 1 and (right - fr) * 0.15 < 2.6 and rms[right] > peak_val * 0.20:
            right += 1

        s = max(0, int((left * 0.15 - 0.35) * sr))
        e = min(len(clean), int((right * 0.15 + 0.65) * sr))
        min_len = int(1.8 * sr)
        max_len = int(4.2 * sr)
        if e - s < min_len:
            mid = (s + e) // 2
            s = max(0, mid - min_len // 2)
            e = min(len(clean), s + min_len)
        elif e - s > max_len:
            e = s + max_len

        seg = clean[s:e].copy()
        if len(seg) < int(1.0 * sr):
            continue

        # Шелковистые косинусные фейды (событие мягко вплывает и растворяется без стыка)
        fi = min(len(seg) // 3, int(0.38 * sr))
        fo = min(len(seg) // 2, int(0.70 * sr))
        seg[:fi] *= (0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fi, dtype=np.float32))))[:, None]
        seg[-fo:] *= (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fo, dtype=np.float32))))[:, None]

        # Деликатный единый уровень (чтобы птицы или кружка не пугали громкостью)
        seg_rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-7
        seg = seg * np.float32(0.062 / seg_rms)
        seg_peak = float(np.max(np.abs(seg)))
        if seg_peak > 0.45:
            seg = seg * np.float32(0.45 / seg_peak)
        clips.append(seg.astype(np.float32))

    return clips


def cmd_foley(raw_amb_dir: Path, raw_foley_dir: Path, out_dir: Path, clear: bool, max_clips: int) -> None:
    print("=== Подготовка группы: КОРОТКИЕ ФОЛИ-ДЕТАЛИ (только < 6с из raw_samples/foley) ===")
    total_saved = 0

    for cat in FOLEY_CATEGORIES:
        in_cat = raw_foley_dir / cat
        out_cat = out_dir / cat
        in_cat.mkdir(parents=True, exist_ok=True)
        out_cat.mkdir(parents=True, exist_ok=True)

        if clear:
            for old in out_cat.glob("*.wav"):
                old.unlink()

        sources = sorted(p for p in in_cat.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXT)
        if not sources:
            continue

        cat_count = 0
        for src in sources:
            try:
                audio = load_audio_stereo(src, TARGET_SR)
            except Exception as exc:
                print(f"  [SKIP] {src.name}: {exc}")
                continue

            dur = len(audio) / TARGET_SR
            if dur > 6.5:
                print(f"  [SKIP] {src.name} ({dur:.1f}с): длинный фон — для фоли нужны короткие одиночные звуки (< 6с)")
                continue

            clips = _extract_foley_events(audio, TARGET_SR, max_clips=1)
            for clip in clips:
                dest = out_cat / f"{safe_slug(src.stem)}.wav"
                sf.write(dest, clip, TARGET_SR, subtype="PCM_16")
                cat_count += 1
                total_saved += 1
                print(f"  [{cat:8s}] готово: {dest.name} ({len(clip)/TARGET_SR:.1f}с)")

    print(f"\nИтого коротких фоли-деталей: {total_saved}")
