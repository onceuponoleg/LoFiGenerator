from __future__ import annotations

import argparse
import asyncio
import glob
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

SR = 44100

SYS_VOICE_CUES: dict[str, dict[str, tuple[str, str, str, str]]] = {
    "en": {
        # cue_id: (voice, rate, pitch, text)
        "boot_ready":      ("en-GB-SoniaNeural",  "-8%",  "-2Hz", "System online... Lo-Fi Forge is ready."),
        "stream_start":    ("en-US-AndrewNeural", "-10%", "-3Hz", "Tuning in... starting lo-fi stream."),
        "mood_switch":     ("en-GB-SoniaNeural",  "-8%",  "-2Hz", "Switching frequency... preparing new atmosphere."),
        "bt_connecting":   ("en-US-AndrewNeural", "-8%",  "-2Hz", "Searching for Bluetooth speaker."),
        "bt_connected":    ("en-GB-SoniaNeural",  "-6%",  "-1Hz", "Bluetooth audio connected."),
        "bt_disconnected": ("en-US-AndrewNeural", "-8%",  "-3Hz", "Audio output disconnected. Checking signal."),
        "buffer_delay":    ("en-GB-SoniaNeural",  "-8%",  "-2Hz", "Background buffer low... generating next tape."),
        "engine_error":    ("en-US-AndrewNeural", "-10%", "-4Hz", "Signal interrupted... restarting audio engine."),
    },
    "ru": {
        "boot_ready":      ("ru-RU-SvetlanaNeural", "-8%",  "-2Hz", "Система запущена... Лоу-фай фордж готов к работе."),
        "stream_start":    ("ru-RU-DmitryNeural",   "-10%", "-3Hz", "Настраиваю волну... запускаю поток."),
        "mood_switch":     ("ru-RU-SvetlanaNeural", "-8%",  "-2Hz", "Переключаю частоту... готовлю новое настроение."),
        "bt_connecting":   ("ru-RU-DmitryNeural",   "-8%",  "-2Hz", "Ищу блютуз колонку."),
        "bt_connected":    ("ru-RU-SvetlanaNeural", "-6%",  "-1Hz", "Блютуз аудио подключено."),
        "bt_disconnected": ("ru-RU-DmitryNeural",   "-8%",  "-3Hz", "Выход звука отключён. Проверяю сигнал."),
        "buffer_delay":    ("ru-RU-SvetlanaNeural", "-8%",  "-2Hz", "Буфер пуст... готовлю следующую кассету."),
        "engine_error":    ("ru-RU-DmitryNeural",   "-10%", "-4Hz", "Сбой сигнала... перезапускаю звуковой движок."),
    },
}


def _find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        hits = glob.glob(
            os.path.join(local_app, "Microsoft", "WinGet", "Packages", "*FFmpeg*", "**", "ffmpeg.exe"),
            recursive=True,
        )
        if hits:
            return hits[0]
    return None


def _read_mono(path: Path) -> np.ndarray:
    try:
        data, file_sr = sf.read(path, dtype="float32", always_2d=True)
        mono = np.mean(data, axis=1)
        if file_sr != SR:
            g = int(np.gcd(SR, file_sr))
            mono = signal.resample_poly(mono, SR // g, file_sr // g).astype(np.float32)
        return mono
    except Exception:
        ffmpeg = _find_ffmpeg()
        if not ffmpeg:
            raise RuntimeError("Нужен ffmpeg для декодирования MP3 от edge-tts")
        cmd = [
            ffmpeg, "-v", "error", "-i", str(path),
            "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(SR), "pipe:1",
        ]
        raw = subprocess.run(cmd, check=True, capture_output=True).stdout
        return np.frombuffer(raw, dtype=np.float32).copy()


def _radio_chime(is_error: bool, rng: np.random.Generator) -> np.ndarray:
    """Короткий тёплый радио-сигнал (перед системным сообщением)."""
    n = int(0.32 * SR)
    t = np.arange(n, dtype=np.float32) / SR
    f1, f2 = (440.0, 311.13) if is_error else (523.25, 659.25)

    n1 = np.sin(2 * np.pi * f1 * t) * np.exp(-t * 14.0) * (t < 0.14)
    dt2 = np.maximum(0.0, t - 0.11)
    n2 = np.sin(2 * np.pi * f2 * dt2) * np.exp(-dt2 * 12.0) * (t >= 0.11)
    click = rng.standard_normal(n).astype(np.float32) * np.exp(-np.abs(t - 0.015) * 260.0) * 0.25

    sig = (n1 * 0.32 + n2 * 0.30 + click).astype(np.float32)
    sos = signal.butter(2, [320.0, 2600.0], btype="band", fs=SR, output="sos")
    return signal.sosfilt(sos, sig).astype(np.float32)


def _process_radio_voice(mono: np.ndarray, is_error: bool, rng: np.random.Generator) -> np.ndarray:
    mono = np.nan_to_num(mono - float(np.mean(mono)), nan=0.0).astype(np.float32)
    peak = float(np.max(np.abs(mono))) + 1e-7
    hits = np.flatnonzero(np.abs(mono) >= peak * 0.015)
    if len(hits) > 0:
        s = max(0, int(hits[0]) - int(0.03 * SR))
        e = min(len(mono), int(hits[-1]) + int(0.10 * SR))
        mono = mono[s:e].copy()

    # Интерком / старое FM-радио (разборчиво, но с тёплой lo-fi фактурой)
    sos_bp = signal.butter(3, [420.0, 2550.0], btype="band", fs=SR, output="sos")
    seg = signal.sosfilt(sos_bp, mono).astype(np.float32)

    rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-7
    seg = np.tanh((seg / (rms * 2.8)) * 1.50).astype(np.float32)

    # Приклеиваем короткий радио-тон спереди и тонкий шип плёнки на фон
    prefix = _radio_chime(is_error=is_error, rng=rng)
    gap = np.zeros(int(0.08 * SR), dtype=np.float32)
    tail = np.zeros(int(0.12 * SR), dtype=np.float32)
    full = np.concatenate([prefix, gap, seg, tail]).astype(np.float32)

    hiss = rng.standard_normal(len(full)).astype(np.float32)
    sos_h = signal.butter(2, [600.0, 3200.0], btype="band", fs=SR, output="sos")
    full += signal.sosfilt(sos_h, hiss).astype(np.float32) * np.float32(0.010)

    # Плавные края и единый комфортный уровень
    fi = min(len(full) // 8, int(0.015 * SR))
    fo = min(len(full) // 6, int(0.08 * SR))
    full[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    full[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)

    cur_rms = float(np.sqrt(np.mean(full ** 2))) + 1e-7
    full *= np.float32(0.13 / cur_rms)
    max_p = float(np.max(np.abs(full))) + 1e-7
    if max_p > 0.72:
        full *= np.float32(0.72 / max_p)

    # Лёгкий стерео-объём
    shift = int(0.0006 * SR)
    right = np.concatenate([np.zeros(shift, dtype=np.float32), full[:-shift]])
    return np.stack([full, right * np.float32(0.96)], axis=1).astype(np.float32)


async def _run_generation(out_dir: Path, lang: str, force: bool, offline: bool) -> int:
    cues = SYS_VOICE_CUES[lang]
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(707)
    created = 0

    has_tts = False
    if not offline:
        try:
            import edge_tts  # noqa: F401
            has_tts = True
        except ImportError:
            print("[sys_voice] edge-tts не установлен — генерирую оффлайн радио-сигналы.")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for cue_id, (voice, rate, pitch, text) in cues.items():
            wav_path = out_dir / f"{cue_id}.wav"
            if not force and wav_path.exists():
                continue
            is_err = cue_id in ("engine_error", "bt_disconnected", "buffer_delay")

            ok = False
            if has_tts:
                import edge_tts
                mp3_path = tmp / f"{cue_id}.mp3"
                for attempt in range(3):
                    try:
                        comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
                        await comm.save(str(mp3_path))
                        mono = _read_mono(mp3_path)
                        stereo = _process_radio_voice(mono, is_error=is_err, rng=rng)
                        sf.write(wav_path, stereo, SR, subtype="PCM_16")
                        print(f"  [sys_voice] {cue_id}.wav <- «{text}»")
                        created += 1
                        ok = True
                        break
                    except Exception as exc:
                        await asyncio.sleep(1.0 + attempt)
                        if attempt == 2:
                            print(f"  [sys_voice][FALLBACK] {cue_id}: {exc}")

            if not ok:
                # Оффлайн-фоллбэк: чистый ретро-радио сигнал (коробочка не замолчит даже без TTS)
                chime = _radio_chime(is_error=is_err, rng=rng)
                stereo = np.stack([chime, chime], axis=1)
                sf.write(wav_path, stereo, SR, subtype="PCM_16")
                created += 1

    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Генератор винтажных голосовых уведомлений LoFi Forge.")
    parser.add_argument("--lang", choices=("en", "ru"), default="en", help="Язык озвучки (en или ru)")
    parser.add_argument("--out", type=Path, default=Path("assets/sys_voice"), help="Папка назначения")
    parser.add_argument("--force", action="store_true", help="Пересоздать существующие файлы")
    parser.add_argument("--offline", action="store_true", help="Создать только радио-сигналы без TTS")
    args = parser.parse_args()

    print(f"=== Генерация системных уведомлений ({args.lang}) -> '{args.out}' ===")
    n = asyncio.run(_run_generation(args.out, args.lang, args.force, args.offline))
    print(f"Готово! Создано файлов: {n}")


if __name__ == "__main__":
    main()
