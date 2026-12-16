from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SR = 44100

DRUM_TARGET_GAIN: dict[str, float] = {
    "kick": 0.72,
    "snare": 0.56,
    "hat": 0.25,
    "perc": 0.36,
}

DRUM_MAX_RMS: dict[str, float] = {
    "kick": 0.20,
    "snare": 0.125,
    "hat": 0.042,
    "perc": 0.072,
}

DRUM_LOUDNESS_PROFILE: dict[str, dict[str, float]] = {
    "kick":  {"rms": 0.205, "max_peak": 0.80},
    "snare": {"rms": 0.145, "max_peak": 0.68},
    "hat":   {"rms": 0.072, "max_peak": 0.40},
    "perc":  {"rms": 0.092, "max_peak": 0.48},
}

INST_NOTE_LOUDNESS: dict[str, dict[str, float]] = {
    "felt_piano": {"rms": 0.125, "max_peak": 0.68},
    "rhodes":     {"rms": 0.118, "max_peak": 0.64},
    "guitar":     {"rms": 0.118, "max_peak": 0.65},
    "bass":       {"rms": 0.165, "max_peak": 0.78},
}


def _normalize_active_loudness(
    data: np.ndarray,
    sr: int,
    target_rms: float,
    max_peak: float,
    max_window_sec: float = 0.45,
) -> np.ndarray:
    """Выравнивает громкость семпла строго по его звучащему участку (игнорируя тишину и пики)."""
    if data.size == 0:
        return data
    peak = float(np.max(np.abs(data)))
    if peak < 1e-5:
        return data

    win = data[: min(len(data), int(max_window_sec * sr))]
    env = np.max(np.abs(win), axis=1) if win.ndim == 2 else np.abs(win)
    # Берём только реальную атаку и тело звука (> 8% от пика), чтобы короткие ноты не задирались
    active = win[env >= peak * 0.08]
    if len(active) < 16:
        active = win

    cur_rms = float(np.sqrt(np.mean(active ** 2))) + 1e-7
    gain = float(np.clip(target_rms / cur_rms, 0.20, 3.80))
    out = (data * np.float32(gain)).astype(np.float32)

    out_peak = float(np.max(np.abs(out)))
    if out_peak > max_peak:
        out = (out * np.float32(max_peak / out_peak)).astype(np.float32)
    return out

SOFT_STYLES = {"sleepy_halftime", "minimal_study"}
SOFT_MOODS = {"forest", "dawn", "dreamy", "summer", "autumn"}
FELT_FAVORITE_MOODS = {"rainy", "autumn", "dawn", "forest", "dreamy"}
CHIP_FRIENDLY_MOODS = {"cyber", "tokyo"}


def _resolve_use_chip(sound_pack: str, mood: str, rng: np.random.Generator) -> bool:
    if sound_pack == "chiptune":
        return True
    if sound_pack == "auto" and mood in CHIP_FRIENDLY_MOODS:
        return bool(rng.random() < 0.55)
    return False


def _filter_pack_pool(
    packs: list[tuple[str, dict[int, np.ndarray]]],
    use_chip: bool,
) -> list[tuple[str, dict[int, np.ndarray]]]:
    if not packs:
        return []
    if use_chip:
        chips = [p for p in packs if p[0].split("/")[-1].startswith("chip_")]
        return chips if chips else packs
    organics = [p for p in packs if not p[0].split("/")[-1].startswith("chip_")]
    return organics if organics else packs


@dataclass
class RenderedStems:
    chords: np.ndarray  # (N, 2) float32
    pad: np.ndarray     # (N, 2) float32
    bass: np.ndarray    # (N, 2) float32
    lead: np.ndarray    # (N, 2) float32
    drums: np.ndarray   # (N, 2) float32
    kick_times: list[float]
    sr: int
    custom_drums_used: list[str]
    instruments_used: list[str] = field(default_factory=list)


def _midi_to_hz(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _mix_mono_to_stereo(buf: np.ndarray, mono: np.ndarray, start_idx: int, pan: float = 0.0) -> None:
    n_buf = buf.shape[0]
    if start_idx < 0:
        mono = mono[-start_idx:]
        start_idx = 0
    if start_idx >= n_buf or len(mono) == 0:
        return
    end_idx = min(n_buf, start_idx + len(mono))
    chunk = mono[: end_idx - start_idx]
    angle = (pan + 1.0) * 0.25 * np.pi
    buf[start_idx:end_idx, 0] += chunk * np.float32(np.cos(angle))
    buf[start_idx:end_idx, 1] += chunk * np.float32(np.sin(angle))


def _mix_stereo(buf: np.ndarray, stereo: np.ndarray, start_idx: int, gain: float = 1.0, pan: float = 0.0) -> None:
    n_buf = buf.shape[0]
    if start_idx < 0:
        stereo = stereo[-start_idx:]
        start_idx = 0
    if start_idx >= n_buf or stereo.shape[0] == 0:
        return
    end_idx = min(n_buf, start_idx + stereo.shape[0])
    chunk = stereo[: end_idx - start_idx]
    if abs(pan) > 1e-3:
        g_l = np.float32(gain * min(1.0, 1.0 - pan * 0.55))
        g_r = np.float32(gain * min(1.0, 1.0 + pan * 0.55))
        buf[start_idx:end_idx, 0] += chunk[:, 0] * g_l
        buf[start_idx:end_idx, 1] += chunk[:, 1] * g_r
    else:
        buf[start_idx:end_idx] += chunk * np.float32(gain)
