from __future__ import annotations

import asyncio
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from engine.paths import find_ffmpeg

from .dsp_utils import (
    SR,
    apply_fades,
    apply_micro_room,
    clear_wavs,
    norm_active_rms,
    remove_dc,
    to_stereo,
    tube_saturate,
)

VOX_PHRASES: dict[str, list[tuple[str, str, str, str, str]]] = {
    "night": [
        ("en_night_01", "en-US-AndrewNeural", "-18%", "-4Hz", "The city sleeps, while the streetlights stay awake."),
        ("en_night_02", "en-GB-SoniaNeural", "-16%", "-2Hz", "Midnight coffee and a quiet window."),
        ("en_night_03", "en-US-AvaNeural", "-18%", "-3Hz", "Sometimes silence says everything you needed to hear."),
        ("en_night_04", "en-US-BrianNeural", "-20%", "-5Hz", "Slow down. There is nowhere else to be tonight."),
        ("en_night_05", "en-GB-RyanNeural", "-18%", "-3Hz", "Just rain on the glass and tape turning slowly."),
    ],
    "tokyo": [
        ("ja_tokyo_01", "ja-JP-NanamiNeural", "-16%", "-2Hz", "夜の東京は、少しだけ優しい。"),
        ("ja_tokyo_02", "ja-JP-KeitaNeural", "-18%", "-3Hz", "雨の音を聞きながら、ゆっくり深呼吸しよう。"),
        ("ja_tokyo_03", "ja-JP-NanamiNeural", "-18%", "-2Hz", "終電のあとの静かな街。"),
        ("ja_tokyo_04", "ja-JP-KeitaNeural", "-16%", "-3Hz", "今夜は急がなくていいよ。"),
        ("ja_tokyo_05", "ja-JP-NanamiNeural", "-15%", "-2Hz", "ネオンの光が濡れた道に揺れている。"),
    ],
    "cozy": [
        ("fr_cozy_01", "fr-FR-DeniseNeural", "-16%", "-2Hz", "Un café chaud, la pluie dehors, et le temps qui s'arrête."),
        ("fr_cozy_02", "fr-FR-HenriNeural", "-18%", "-3Hz", "Rien ne presse ce soir. Respire doucement."),
        ("fr_cozy_03", "fr-FR-DeniseNeural", "-18%", "-2Hz", "Les pages tournent au rythme du vinyle."),
        ("en_cozy_04", "en-GB-SoniaNeural", "-16%", "-2Hz", "Warm lamp light, old records, and a gentle breeze."),
        ("en_cozy_05", "en-US-AndrewNeural", "-18%", "-4Hz", "Stay right here for a little while."),
    ],
    "dreamy": [
        ("en_dream_01", "en-US-AvaNeural", "-20%", "-3Hz", "Drifting somewhere between yesterday and tomorrow."),
        ("en_dream_02", "en-GB-SoniaNeural", "-18%", "-2Hz", "Floating softly above the clouds."),
        ("en_dream_03", "en-US-BrianNeural", "-20%", "-4Hz", "Every memory sounds warmer on old tape."),
        ("en_dream_04", "en-US-AvaNeural", "-18%", "-2Hz", "Close your eyes and let the melody carry you."),
        ("en_dream_05", "en-GB-RyanNeural", "-18%", "-3Hz", "Soft light before the morning begins."),
    ],
}


def _read_audio_any(path: Path) -> np.ndarray:
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        mono = np.mean(data, axis=1)
        if sr != SR:
            g = int(np.gcd(SR, sr))
            mono = signal.resample_poly(mono, SR // g, sr // g).astype(np.float32)
        return mono
    except Exception:
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            raise RuntimeError("Для чтения mp3 нужен ffmpeg (или пакет imageio-ffmpeg)")
        cmd = [
            ffmpeg, "-v", "error", "-i", str(path),
            "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(SR), "pipe:1",
        ]
        raw = subprocess.run(cmd, check=True, capture_output=True).stdout
        return np.frombuffer(raw, dtype=np.float32).copy()


def _process_vintage_vox(mono: np.ndarray) -> np.ndarray | None:
    mono = remove_dc(mono)
    peak = float(np.max(np.abs(mono)))
    if peak < 1e-4:
        return None
    hits = np.flatnonzero(np.abs(mono) >= peak * 0.015)
    if len(hits) == 0:
        return None
    s = max(0, int(hits[0]) - int(0.03 * SR))
    e = min(len(mono), int(hits[-1]) + int(0.18 * SR))
    seg = mono[s:e][: int(5.5 * SR)]
    if len(seg) < int(0.35 * SR):
        return None
    sos = signal.butter(3, [380.0, 2900.0], btype="band", fs=SR, output="sos")
    seg = signal.sosfilt(sos, seg).astype(np.float32)
    seg = tube_saturate(seg, drive=1.45, bias=0.12)
    seg = apply_fades(seg, attack_ms=25.0, release_ms=140.0)
    st = apply_micro_room(to_stereo(seg, spread_ms=1.5, gain_r=0.96), wet=0.24, size=1.15, damp_hz=2400.0)
    return norm_active_rms(st, target_rms=0.072, max_peak=0.45, active_sec=None)


async def _tts_generate_file(text: str, voice: str, rate: str, pitch: str, out_mp3: Path) -> None:
    import edge_tts

    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
    await comm.save(str(out_mp3))


def generate_vox(assets_root: Path, force: bool) -> int:
    try:
        import edge_tts  # noqa: F401
    except ImportError:
        print("  [vox] edge-tts не установлен — пропускаем (pip install edge-tts при желании).")
        return 0

    vox_root = assets_root / "vox"
    count = 0

    async def _run() -> None:
        nonlocal count
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for vibe, entries in VOX_PHRASES.items():
                v_dir = vox_root / vibe
                if force:
                    clear_wavs(v_dir)
                v_dir.mkdir(parents=True, exist_ok=True)
                for stem, voice, rate, pitch, text in entries:
                    out_wav = v_dir / f"{stem}.wav"
                    if not force and out_wav.exists():
                        continue
                    mp3_path = tmp / f"{stem}.mp3"
                    ok = False
                    last_err: Exception | None = None
                    for attempt in range(3):
                        try:
                            await _tts_generate_file(text, voice, rate, pitch, mp3_path)
                            mono = _read_audio_any(mp3_path)
                            wav = _process_vintage_vox(mono)
                            if wav is not None:
                                sf.write(out_wav, wav, SR, subtype="PCM_16")
                                count += 1
                                ok = True
                                break
                        except Exception as exc:
                            last_err = exc
                            await asyncio.sleep(1.0 + attempt)
                    if not ok:
                        print(f"  [vox][SKIP] {vibe}/{stem}: {last_err}")
                print(f"  [vox] {vibe}: готово")

    asyncio.run(_run())
    return count
