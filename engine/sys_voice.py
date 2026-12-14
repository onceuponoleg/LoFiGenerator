from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import threading

SYS_VOICE_DIR = Path("assets/sys_voice")

CUE_LABELS: dict[str, str] = {
    "boot_ready": "Система готова",
    "stream_start": "Запуск потока",
    "mood_switch": "Смена частоты / настроения",
    "bt_connecting": "Поиск Bluetooth",
    "bt_connected": "Bluetooth подключён",
    "bt_disconnected": "Потеря выхода звука",
    "buffer_delay": "Ожидание буфера",
    "engine_error": "Сбой / перезапуск движка",
}


def list_cues() -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for cue_id, label in CUE_LABELS.items():
        wav = SYS_VOICE_DIR / f"{cue_id}.wav"
        if wav.exists():
            items.append({
                "id": cue_id,
                "label": label,
                "url": f"/api/voice/{cue_id}",
            })
    return items


def get_cue_path(cue_id: str) -> Path | None:
    safe = Path(cue_id).name
    if safe not in CUE_LABELS:
        return None
    p = (SYS_VOICE_DIR / f"{safe}.wav").resolve()
    if p.exists() and p.parent == SYS_VOICE_DIR.resolve():
        return p
    return None


def speak_local(cue_id: str) -> bool:
    """
    Неблокирующее локальное озвучивание для Raspberry Pi (PipeWire / PulseAudio / ALSA).
    На Windows безопасно возвращает False (там озвучку играет браузер).
    """
    wav = get_cue_path(cue_id)
    if wav is None:
        return False

    player = shutil.which("pw-play") or shutil.which("paplay") or shutil.which("aplay")
    if not player:
        return False

    def _run() -> None:
        try:
            subprocess.run([player, str(wav)], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

    threading.Thread(target=_run, name=f"SysVoice-{cue_id}", daemon=True).start()
    return True