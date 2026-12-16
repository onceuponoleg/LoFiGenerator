from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from .io_utils import SUPPORTED_EXT, TARGET_SR, load_audio_stereo, safe_slug

LOFI_VOX_PHRASES = [
    # Ночь / Дождь / Винтаж (английский, тёплая киношная подача)
    ("night", "en_late_rest",     "en-US-GuyNeural",         "-14%", "-6Hz", "It's late. You should probably get some rest... just let the music play."),
    ("night", "en_rain_slower",   "en-GB-SoniaNeural",       "-14%", "-4Hz", "Funny how the rain makes everything feel a little slower."),
    ("night", "en_still_awake",   "en-US-ChristopherNeural", "-16%", "-8Hz", "Still awake? Leave the light off. The night is quiet."),
    ("night", "en_nowhere_to_be", "en-GB-LibbyNeural",       "-14%", "-4Hz", "Just breathe. There is nowhere else you need to be right now."),
    ("night", "en_tape_run",      "en-US-GuyNeural",         "-14%", "-6Hz", "Let the tape run a little longer. Morning can wait."),
    # Токио / Ночной город (японский — классика Lofi Girl / Nujabes)
    ("tokyo", "ja_last_train",    "ja-JP-NanamiNeural",      "-10%", "-2Hz", "まもなく、終電の時間です。お忘れ物のないようご注意ください。"),
    ("tokyo", "ja_quiet_night",   "ja-JP-KeitaNeural",       "-12%", "-4Hz", "静かな夜ですね。もう少しだけ、このままでいましょう。"),
    ("tokyo", "ja_two_am",        "ja-JP-NanamiNeural",      "-14%", "-3Hz", "深夜二時。雨の音だけが、遠くから聞こえます。"),
    ("tokyo", "ja_night_breeze",  "ja-JP-KeitaNeural",       "-10%", "-3Hz", "次は、渋谷。夜風が気持ちいいですね。"),
    # Кофейня / Закат / Осень / Лето (французский + мягкий английский)
    ("cozy",  "fr_cafe_calme",    "fr-FR-DeniseNeural",      "-12%", "-2Hz", "Un café chaud, un peu de calme... et le temps s'arrête."),
    ("cozy",  "fr_pluie_fenetre", "fr-FR-HenriNeural",       "-14%", "-4Hz", "La pluie contre la fenêtre... on est bien ici."),
    ("cozy",  "en_coffee_warm",   "en-GB-SoniaNeural",       "-12%", "-3Hz", "Take your time. The coffee is still warm."),
    ("cozy",  "en_one_page",      "en-US-AriaNeural",        "-14%", "-4Hz", "One page at a time. No need to rush."),
    # Облака / Рассвет / Лес (воздушные фразы)
    ("dreamy", "en_close_eyes",   "en-GB-LibbyNeural",       "-16%", "-4Hz", "Close your eyes for a second... and just listen."),
    ("dreamy", "en_morning_light","en-US-AriaNeural",        "-14%", "-4Hz", "The morning light always finds its way back."),
    ("dreamy", "fr_nuages",       "fr-FR-DeniseNeural",      "-14%", "-3Hz", "Regarde les nuages passer... tout finit par s'apaiser."),
    ("dreamy", "en_memory",       "en-US-ChristopherNeural", "-16%", "-6Hz", "Some moments feel like a memory even while they are happening."),
]


async def _generate_lofi_tts(raw_vox_dir: Path) -> None:
    try:
        import edge_tts
    except ImportError:
        print("[VOX] edge-tts не установлен. Выполните: pip install edge-tts")
        print("      (Либо просто положите свои голосовые файлы в raw_samples/vox/<vibe>/)")
        return

    for vibe, stem, voice, rate, pitch, text in LOFI_VOX_PHRASES:
        vibe_dir = raw_vox_dir / vibe
        vibe_dir.mkdir(parents=True, exist_ok=True)
        out_mp3 = vibe_dir / f"{stem}.mp3"
        if out_mp3.exists():
            continue
        print(f"  [TTS] Генерация {vibe}/{stem}.mp3 ({voice})...")
        try:
            comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
            await comm.save(str(out_mp3))
        except Exception as exc:
            print(f"  [TTS ERROR] {stem}: {exc}")


def _process_vintage_vox(audio: np.ndarray, sr: int) -> np.ndarray | None:
    """Винтажный полупрозрачный кино-голос (мягко обрезан по краям, без резкой дикторской чёткости)."""
    mono = np.mean(audio, axis=1).astype(np.float32)
    mono -= float(np.mean(mono))
    peak = float(np.max(np.abs(mono)))
    if peak < 1e-4:
        return None

    hits = np.flatnonzero(np.abs(mono) >= peak * 0.025)
    if len(hits) == 0:
        return None
    s = max(0, int(hits[0]) - int(0.02 * sr))
    e = min(len(mono), int(hits[-1]) + int(0.10 * sr))
    # Ограничиваем длину до 3.2с, чтобы фраза всегда оставалась коротким штрихом
    seg = mono[s:e][: int(3.2 * sr)].copy()
    if len(seg) < int(0.35 * sr):
        return None

    # Узкое тёплое кино-окно: голос становится мягким и слегка «приглушённым»
    sos_hp = signal.butter(3, 480.0, btype="high", fs=sr, output="sos")
    sos_lp = signal.butter(3, 1950.0, btype="low", fs=sr, output="sos")
    seg = signal.sosfilt(sos_lp, signal.sosfilt(sos_hp, seg)).astype(np.float32)

    # Мягкое выравнивание динамики
    rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-7
    seg = np.tanh((seg / rms) * np.float32(0.38)).astype(np.float32)
    seg = signal.sosfilt(signal.butter(2, 2000.0, btype="low", fs=sr, output="sos"), seg).astype(np.float32)

    # Длинные плавные края: первые и последние слоги слегка «тают», создавая эффект недочитанной фразы
    fi = min(len(seg) // 3, int(0.14 * sr))
    fo = min(len(seg) // 2, int(0.36 * sr))
    seg[:fi] *= (0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fi, dtype=np.float32))))
    seg[-fo:] *= (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fo, dtype=np.float32))))

    cur_rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-7
    seg = seg * np.float32(0.068 / cur_rms)
    cur_peak = float(np.max(np.abs(seg)))
    if cur_peak > 0.55:
        seg = seg * np.float32(0.55 / cur_peak)

    return np.stack([seg, seg], axis=1).astype(np.float32)


def cmd_vox(raw_dir: Path, out_dir: Path, clear: bool, skip_tts: bool) -> None:
    print("=== Подготовка группы: LO-FI ГОЛОСОВЫЕ ФРАЗЫ (vox) ===")
    if not skip_tts:
        asyncio.run(_generate_lofi_tts(raw_dir))

    total_saved = 0
    vibe_dirs = sorted(p for p in raw_dir.iterdir() if p.is_dir()) if raw_dir.exists() else []
    for vibe_dir in vibe_dirs:
        vibe = safe_slug(vibe_dir.name)
        out_vibe = out_dir / vibe
        out_vibe.mkdir(parents=True, exist_ok=True)
        if clear:
            for old in out_vibe.glob("*.wav"):
                old.unlink()

        files = sorted(p for p in vibe_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXT)
        for src in files:
            try:
                audio = load_audio_stereo(src, TARGET_SR)
                cleaned = _process_vintage_vox(audio, TARGET_SR)
                if cleaned is None:
                    continue
                dest = out_vibe / f"{safe_slug(src.stem)}.wav"
                sf.write(dest, cleaned, TARGET_SR, subtype="PCM_16")
                total_saved += 1
                print(f"  [{vibe:7s}] {dest.name} ({len(cleaned)/TARGET_SR:.1f}с)")
            except Exception as exc:
                print(f"  [SKIP] {src.name}: {exc}")

    print(f"\nИтого готовых lo-fi фраз: {total_saved}")
