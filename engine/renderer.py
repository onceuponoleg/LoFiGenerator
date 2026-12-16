from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import numpy as np
from scipy import signal
import soundfile as sf

from .composer import Composition
from .schema import Blueprint

SR = 44100
ASSETS_DRUMS_DIR = Path("assets/drums")
ASSETS_AMBIENCE_DIR = Path("assets/ambience")
ASSETS_INSTRUMENTS_DIR = Path("assets/instruments")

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


# Кэш загруженных нот в памяти (чтобы не читать диск на каждой генерации)
_INST_CACHE: dict[tuple[str, str], tuple[float, dict[int, np.ndarray]]] = {}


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


# ===================== ЖИВОЙ МУЛЬТИСЕМПЛЕР =====================

def _load_single_bank(folder: Path, cache_key: tuple[str, str], sr: int) -> dict[int, np.ndarray]:
    wavs = sorted(folder.glob("m*.wav"))
    if not wavs:
        return {}
    latest_mtime = max(p.stat().st_mtime for p in wavs)
    cached = _INST_CACHE.get(cache_key)
    if cached is not None and cached[0] == latest_mtime:
        return cached[1]

    bank: dict[int, np.ndarray] = {}
    for p in wavs:
        m = re.match(r"m(\d{2,3})_", p.name)
        if not m:
            continue
        midi = int(m.group(1))
        try:
            data, file_sr = sf.read(p, dtype="float32", always_2d=True)
            if data.shape[1] == 1:
                data = np.repeat(data, 2, axis=1)
            else:
                data = data[:, :2]
            if file_sr != sr:
                g = int(np.gcd(sr, file_sr))
                data = signal.resample_poly(data, sr // g, file_sr // g, axis=0).astype(np.float32)
            inst_prof = INST_NOTE_LOUDNESS.get(cache_key[0], {"rms": 0.125, "max_peak": 0.68})
            data = _normalize_active_loudness(
                data,
                sr,
                target_rms=inst_prof["rms"],
                max_peak=inst_prof["max_peak"],
                max_window_sec=0.45,
            )
            bank[midi] = data
        except Exception:
            continue

    _INST_CACHE[cache_key] = (latest_mtime, bank)
    return bank


def _load_instrument_packs(inst_name: str, sr: int) -> list[tuple[str, dict[int, np.ndarray]]]:
    """Загружает все паки из подпапок assets/instruments/<inst_name>/<pack>/."""
    root = ASSETS_INSTRUMENTS_DIR / inst_name
    if not root.exists():
        return []

    packs: list[tuple[str, dict[int, np.ndarray]]] = []
    # 1. Подпапки-паки
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        bank = _load_single_bank(sub, (inst_name, sub.name), sr)
        if bank:
            packs.append((f"{inst_name}/{sub.name}", bank))
    # 2. Обратная совместимость, если WAV лежат прямо в корне
    if not packs:
        bank = _load_single_bank(root, (inst_name, "default"), sr)
        if bank:
            packs.append((f"{inst_name}/default", bank))
    return packs


def _render_sampled_note(
    bank: dict[int, np.ndarray],
    target_midi: int,
    dur: float,
    vel: float,
    sr: int,
    rng: np.random.Generator,
    release_sec: float = 0.45,
    base_gain: float = 0.52,
    attack_sec: float = 0.004,
) -> np.ndarray:
    """Проигрывает ближайший живой семпл без щелчков и резких обрывов."""
    avail = list(bank.keys())
    nearest = min(avail, key=lambda m: abs(m - target_midi))
    src = bank[nearest]

    detune_cents = float(rng.uniform(-2.5, 2.5))
    semis = (target_midi - nearest) + detune_cents / 100.0
    rate = float(2.0 ** (semis / 12.0))

    want_samples = int((dur + release_sec) * sr)
    max_out = int(len(src) / rate)
    n_out = min(want_samples, max_out)
    if n_out < 64:
        return np.zeros((64, 2), dtype=np.float32)

    idx = np.clip(np.arange(n_out, dtype=np.float32) * np.float32(rate), 0.0, float(len(src) - 1))
    i0 = idx.astype(np.int32)
    i1 = np.minimum(i0 + 1, len(src) - 1)
    frac = (idx - i0)[:, None]
    out = (src[i0] * (1.0 - frac) + src[i1] * frac).astype(np.float32)

    if vel < 0.78:
        alpha = float(np.clip(0.32 + 0.55 * vel, 0.30, 0.85))
        out[1:] = alpha * out[1:] + (1.0 - alpha) * out[:-1]

    # Плавная атака (для баса 8 мс — полностью убирает щелчок на старте низкой волны)
    att = min(n_out // 4, max(8, int(attack_sec * sr)))
    out[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)[:, None]

    # Релиз при отпускании ноты, либо плавный 220-мс хвост, если сам семпл кончился раньше
    rel_start = int(dur * sr)
    if rel_start < n_out - 16:
        rel_len = n_out - rel_start
        out[rel_start:] *= (np.linspace(1.0, 0.0, rel_len, dtype=np.float32) ** 1.5)[:, None]
    else:
        fo = min(n_out // 2, int(0.22 * sr))
        if fo > 8:
            out[-fo:] *= (np.linspace(1.0, 0.0, fo, dtype=np.float32) ** 1.5)[:, None]

    return (out * np.float32(base_gain * vel)).astype(np.float32)


# ===================== ЗАПАСНЫЕ СИНТЕЗАТОРЫ (если папка пуста) =====================

def _synth_rhodes(freq: float, dur: float, vel: float, sr: int) -> np.ndarray:
    """Мягкое тёплое электропиано без резинового FM-щелчка."""
    tail = 0.55
    n = int((dur + tail) * sr)
    t = np.arange(n, dtype=np.float32) / sr
    body_env = np.exp(-t * (1.10 + freq / 1100.0))
    sig = (
        1.00 * np.sin(2.0 * np.pi * freq * t)
        + 0.24 * np.sin(2.0 * np.pi * 2.0 * freq * t) * np.exp(-t * 2.2)
        + 0.08 * np.sin(2.0 * np.pi * 3.0 * freq * t) * np.exp(-t * 4.0)
        + 0.04 * np.sin(2.0 * np.pi * 4.0 * freq * t) * np.exp(-t * 9.0)
    ) * body_env * np.float32(0.145 * vel)

    att = min(n, int(0.012 * sr))
    sig[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    rel_start = min(n, int(dur * sr))
    if rel_start < n:
        sig[rel_start:] *= np.linspace(1.0, 0.0, n - rel_start, dtype=np.float32) ** 1.5
    return sig.astype(np.float32)


def _synth_pad(freq: float, dur: float, vel: float, sr: int) -> np.ndarray:
    n = int((dur + 0.8) * sr)
    t = np.arange(n, dtype=np.float32) / sr
    sig = (
        0.55 * np.sin(2.0 * np.pi * freq * 0.997 * t)
        + 0.55 * np.sin(2.0 * np.pi * freq * 1.003 * t)
        + 0.10 * np.sin(2.0 * np.pi * freq * 2.0 * t)
    )
    att = min(n, int(0.45 * sr))
    rel = min(n, int(0.75 * sr))
    env = np.ones(n, dtype=np.float32)
    env[:att] = np.linspace(0.0, 1.0, att, dtype=np.float32)
    env[-rel:] *= np.linspace(1.0, 0.0, rel, dtype=np.float32)
    return (sig * env * np.float32(0.048 * vel)).astype(np.float32)


def _synth_bass(freq: float, dur: float, vel: float, sr: int) -> np.ndarray:
    if freq < 55.0:
        freq *= 2.0
    tail = 0.25
    n = int((dur + tail) * sr)
    t = np.arange(n, dtype=np.float32) / sr
    pitch_env = 1.0 + 0.015 * np.exp(-t * 42.0)
    phase = (2.0 * np.pi * np.cumsum(freq * pitch_env, dtype=np.float64) / sr).astype(np.float32)
    sig = (
        1.00 * np.sin(phase)
        + 0.58 * np.sin(2.0 * phase) * np.exp(-t * 2.0)
        + 0.32 * np.sin(3.0 * phase) * np.exp(-t * 3.6)
        + 0.16 * np.sin(4.0 * phase) * np.exp(-t * 6.5)
        + 0.10 * np.sin(5.0 * phase) * np.exp(-t * 24.0)
    )
    env = np.exp(-t * 0.85)
    att = min(n, int(0.012 * sr))
    env[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    rel_start = min(n, int(dur * sr))
    if rel_start < n:
        env[rel_start:] *= np.linspace(1.0, 0.0, n - rel_start, dtype=np.float32) ** 1.4
    warm = np.tanh(sig * env * np.float32(1.35)) / np.float32(np.tanh(1.35))
    return (warm * np.float32(0.58 * vel)).astype(np.float32)


def _synth_lead(freq: float, dur: float, vel: float, sr: int, variant: int) -> np.ndarray:
    tail = 0.65
    n = int((dur + tail) * sr)
    t = np.arange(n, dtype=np.float32) / sr
    if variant == 1:
        sig = np.zeros(n, dtype=np.float32)
        for h in range(1, 7):
            amp = 1.0 / (h ** 1.40)
            decay = 1.8 + 1.5 * (h ** 1.45)
            sig += amp * np.sin(2.0 * np.pi * freq * h * t) * np.exp(-t * decay)
        att = min(n, int(0.008 * sr))
        sig[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
        sig *= np.float32(0.18 * vel)
    else:
        vib = 1.0 + 0.003 * np.sin(2.0 * np.pi * 4.5 * t) * np.minimum(1.0, t / 0.3)
        phase = 2.0 * np.pi * np.cumsum(freq * vib) / sr
        env = np.exp(-t * 1.9)
        sig = (
            1.0 * np.sin(phase)
            + 0.22 * np.sin(2.0 * phase) * np.exp(-t * 4.0)
            + 0.10 * np.sin(3.0 * phase) * np.exp(-t * 9.0)
        ) * env
        att = min(n, int(0.015 * sr))
        sig[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
        sig *= np.float32(0.16 * vel)
    rel = min(n, int(0.25 * sr))
    sig[-rel:] *= np.linspace(1.0, 0.0, rel, dtype=np.float32)
    return sig.astype(np.float32)


# ===================== УДАРНЫЕ =====================

def _build_synth_drums(sr: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    kit: dict[str, np.ndarray] = {}
    n_k = int(0.32 * sr)
    tk = np.arange(n_k, dtype=np.float32) / sr
    f0 = float(rng.uniform(46.0, 54.0))
    f_sweep = f0 + 90.0 * np.exp(-tk * 38.0)
    ph = 2.0 * np.pi * np.cumsum(f_sweep) / sr
    kick = np.sin(ph) * np.exp(-tk * 9.5)
    click = rng.standard_normal(n_k).astype(np.float32) * np.exp(-tk * 160.0) * 0.22
    sos_k = signal.butter(2, 1600, btype="low", fs=sr, output="sos")
    kick = (kick + signal.sosfilt(sos_k, click)) * 0.65
    kit["kick"] = np.stack([kick, kick], axis=1).astype(np.float32)

    n_s = int(0.26 * sr)
    ts = np.arange(n_s, dtype=np.float32) / sr
    body_f = float(rng.uniform(175.0, 205.0))
    body = np.sin(2.0 * np.pi * (body_f + 35.0 * np.exp(-ts * 40.0)) * ts) * np.exp(-ts * 18.0)
    noise = rng.standard_normal(n_s).astype(np.float32)
    sos_s = signal.butter(2, [900, 4600], btype="band", fs=sr, output="sos")
    wires = signal.sosfilt(sos_s, noise) * np.exp(-ts * 15.0) * 1.15
    snare = (0.50 * body + 0.55 * wires) * 0.48
    kit["snare"] = np.stack([snare, snare * 0.96], axis=1).astype(np.float32)

    n_h = int(0.08 * sr)
    th = np.arange(n_h, dtype=np.float32) / sr
    hn = rng.standard_normal(n_h).astype(np.float32)
    sos_h = signal.butter(3, [4800, 9200], btype="band", fs=sr, output="sos")
    hat = signal.sosfilt(sos_h, hn) * np.exp(-th * 46.0) * 0.22
    kit["hat"] = np.stack([hat * 0.85, hat * 1.05], axis=1).astype(np.float32)

    n_p = int(0.11 * sr)
    tp = np.arange(n_p, dtype=np.float32) / sr
    p_tone = (
        np.sin(2.0 * np.pi * 820.0 * tp) * np.exp(-tp * 55.0)
        + 0.5 * np.sin(2.0 * np.pi * 1900.0 * tp) * np.exp(-tp * 85.0)
    )
    pn = rng.standard_normal(n_p).astype(np.float32) * np.exp(-tp * 110.0) * 0.30
    perc = (p_tone + pn) * 0.34
    kit["perc"] = np.stack([perc * 1.08, perc * 0.82], axis=1).astype(np.float32)
    return kit


def _drum_brightness(data: np.ndarray, sr: int) -> float:
    mono = np.mean(data, axis=1)
    n = min(len(mono), int(0.25 * sr))
    if n < 64:
        return 1000.0
    spec = np.abs(np.fft.rfft(mono[:n])) + 1e-9
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    return float(np.sum(freqs * spec) / np.sum(spec))


def _load_custom_drums(
    sr: int,
    rng: np.random.Generator,
    prefer_soft: bool = False,
    use_chip: bool = False,
) -> tuple[dict[str, np.ndarray], list[str]]:
    loaded: dict[str, np.ndarray] = {}
    used_names: list[str] = []

    for drum_type in ("kick", "snare", "hat", "perc"):
        folder = ASSETS_DRUMS_DIR / drum_type
        if not folder.exists():
            continue
        wavs = sorted(folder.glob("*.wav"))
        if not wavs:
            continue
        if use_chip:
            chip_wavs = [p for p in wavs if p.name.startswith("chip_")]
            if chip_wavs:
                wavs = chip_wavs
        else:
            org_wavs = [p for p in wavs if not p.name.startswith("chip_")]
            if org_wavs:
                wavs = org_wavs

        candidates: list[tuple[float, Path, np.ndarray]] = []
        for path in wavs:
            try:
                data, file_sr = sf.read(path, dtype="float32", always_2d=True)
                if data.shape[1] == 1:
                    data = np.repeat(data, 2, axis=1)
                else:
                    data = data[:, :2]
                if file_sr != sr:
                    g = int(np.gcd(sr, file_sr))
                    data = signal.resample_poly(data, sr // g, file_sr // g, axis=0).astype(np.float32)

                data = data - np.mean(data, axis=0, keepdims=True)
                peak = float(np.max(np.abs(data)))
                if peak < 1e-5:
                    continue

                if drum_type == "hat":
                    data = data[: int(0.16 * sr)].copy()
                    sos_h = signal.butter(2, 8200.0, btype="low", fs=sr, output="sos")
                    data = signal.sosfilt(sos_h, data, axis=0).astype(np.float32)
                    t_h = np.arange(len(data), dtype=np.float32) / sr
                    decay = np.where(t_h > 0.035, np.exp(-(t_h - 0.035) * 24.0), 1.0).astype(np.float32)
                    data *= decay[:, None]
                    peak = float(np.max(np.abs(data))) + 1e-7
                else:
                    data = data[: int(0.65 * sr)].copy()

                prof = DRUM_LOUDNESS_PROFILE[drum_type]
                data = data[: int(1.0 * sr)]
                data = _normalize_active_loudness(
                    data, sr, target_rms=prof["rms"], max_peak=prof["max_peak"], max_window_sec=0.30
                )
                active_len = min(len(data), int(0.18 * sr))
                rms = float(np.sqrt(np.mean(data[:active_len] ** 2))) + 1e-7
                max_rms = DRUM_MAX_RMS[drum_type]
                if rms > max_rms:
                    data *= np.float32(max_rms / rms)

                fo = min(len(data) // 3, int(0.015 * sr))
                if fo > 4:
                    data[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]

                candidates.append((_drum_brightness(data, sr), path, data))
            except Exception:
                continue

        if not candidates:
            continue

        candidates.sort(key=lambda item: item[0])
        if len(candidates) >= 3:
            split = max(2, int(np.ceil(len(candidates) * 0.6)))
            pool = candidates[:split] if prefer_soft else candidates[-split:]
        else:
            pool = candidates

        _, chosen_path, chosen_data = pool[int(rng.integers(0, len(pool)))]
        loaded[drum_type] = chosen_data
        used_names.append(f"{drum_type}:{chosen_path.name}")

    return loaded, used_names


def _humanize_drum_hit(sample: np.ndarray, velocity: float, rng: np.random.Generator) -> np.ndarray:
    n = sample.shape[0]
    if n < 32:
        return sample
    rate = float(rng.uniform(0.985, 1.015))
    new_n = max(16, int(round(n / rate)))
    x_old = np.linspace(0.0, 1.0, n, dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, new_n, dtype=np.float32)
    out = np.empty((new_n, 2), dtype=np.float32)
    out[:, 0] = np.interp(x_new, x_old, sample[:, 0])
    out[:, 1] = np.interp(x_new, x_old, sample[:, 1])
    if velocity < 0.42 and new_n > 8:
        out[1:] = 0.65 * out[1:] + 0.35 * out[:-1]
    return out


def inspect_assets() -> dict:
    drums_info = {}
    for drum_type in ("kick", "snare", "hat", "perc"):
        folder = ASSETS_DRUMS_DIR / drum_type
        drums_info[drum_type] = [p.name for p in sorted(folder.glob("*.wav"))] if folder.exists() else []

    amb_info = {}
    if ASSETS_AMBIENCE_DIR.exists():
        for sub in sorted(ASSETS_AMBIENCE_DIR.iterdir()):
            if sub.is_dir():
                amb_info[sub.name] = [p.name for p in sorted(sub.glob("*.wav"))]

    inst_packs = []
    for inst_name in ("felt_piano", "rhodes", "guitar", "bass"):
        root = ASSETS_INSTRUMENTS_DIR / inst_name
        if not root.exists():
            continue
        subs = sorted(p for p in root.iterdir() if p.is_dir())
        if subs:
            for sub in subs:
                cnt = len(list(sub.glob("m*.wav")))
                if cnt > 0:
                    inst_packs.append({"id": f"{inst_name}/{sub.name}", "category": inst_name, "notes": cnt})
        else:
            cnt = len(list(root.glob("m*.wav")))
            if cnt > 0:
                inst_packs.append({"id": f"{inst_name}/default", "category": inst_name, "notes": cnt})

    return {"drums": drums_info, "ambience": amb_info, "instruments": inst_packs}


def render(comp: Composition, bp: Blueprint) -> RenderedStems:
    rng = np.random.default_rng(bp.seed + 777)
    n_samples = int((comp.total_duration + 2.5) * SR)

    chords_bus = np.zeros((n_samples, 2), dtype=np.float32)
    pad_bus = np.zeros((n_samples, 2), dtype=np.float32)
    bass_bus = np.zeros((n_samples, 2), dtype=np.float32)
    lead_bus = np.zeros((n_samples, 2), dtype=np.float32)
    drums_bus = np.zeros((n_samples, 2), dtype=np.float32)

    # Загружаем ВСЕ доступные паки по категориям
    all_felt = _load_instrument_packs("felt_piano", SR)
    all_rhodes = _load_instrument_packs("rhodes", SR)
    all_guitars = _load_instrument_packs("guitar", SR)
    all_basses = _load_instrument_packs("bass", SR)

    use_chip = _resolve_use_chip(getattr(bp, "sound_pack", "organic"), bp.mood, rng)

    all_felt = _filter_pack_pool(_load_instrument_packs("felt_piano", SR), use_chip)
    all_rhodes = _filter_pack_pool(_load_instrument_packs("rhodes", SR), use_chip)
    all_guitars = _filter_pack_pool(_load_instrument_packs("guitar", SR), use_chip)
    all_basses = _filter_pack_pool(_load_instrument_packs("bass", SR), use_chip)

    # Полный пул для гармонии: Felt Piano + Rhodes + Гитары
    harmony_pool = all_felt + all_rhodes + all_guitars
    harmony_by_id = dict(harmony_pool)

    keys_label: str | None = None
    keys_bank: dict[int, np.ndarray] | None = None
    req_inst = getattr(bp, "harmony_instrument", "auto")

    if req_inst == "synth":
        keys_label, keys_bank = "synth:warm_keys", None
    elif req_inst != "auto" and req_inst in harmony_by_id:
        keys_label, keys_bank = req_inst, harmony_by_id[req_inst]
    elif harmony_pool:
        # В режиме Auto равномерно чередуем категории (пианино, rhodes, гитара)
        cat_pools = [p for p in (all_felt, all_rhodes, all_guitars) if p]
        chosen_cat = cat_pools[int(rng.integers(0, len(cat_pools)))]
        keys_label, keys_bank = chosen_cat[int(rng.integers(0, len(chosen_cat)))]

    # Мелодия: стараемся брать контрастный инструмент к гармонии
    lead_pool_g = [p for p in all_guitars if p[0] != keys_label] or all_guitars
    lead_guitar_label, lead_guitar_bank = (
        lead_pool_g[int(rng.integers(0, len(lead_pool_g)))] if lead_pool_g else (None, None)
    )
    alt_keys = [p for p in (all_felt + all_rhodes) if p[0] != keys_label]
    lead_keys_label, lead_keys_bank = (
        alt_keys[int(rng.integers(0, len(alt_keys)))] if alt_keys else (keys_label, keys_bank)
    )

    bass_label, bass_bank = (
        all_basses[int(rng.integers(0, len(all_basses)))] if all_basses else (None, None)
    )

    instruments_used: list[str] = []
    if keys_label:
        instruments_used.append(f"harmony:{keys_label}")
    if lead_guitar_label:
        instruments_used.append(f"lead:{lead_guitar_label}")
    if bass_label:
        instruments_used.append(f"bass:{bass_label}")

    has_live_keys = keys_bank is not None

    for ev in comp.notes:
        idx = int(ev.time * SR)
        freq = _midi_to_hz(ev.midi)

        if ev.track == "rhodes":
            pan = float(np.clip((ev.midi - 64) / 28.0, -0.38, 0.38))
            if keys_bank is not None:
                stereo = _render_sampled_note(
                    keys_bank, ev.midi, ev.duration * 0.96, ev.velocity, SR, rng,
                    release_sec=0.38, base_gain=0.46, attack_sec=0.006,
                )
                _mix_stereo(chords_bus, stereo, idx, gain=1.0, pan=pan)
            else:
                mono = _synth_rhodes(freq, ev.duration, ev.velocity, SR)
                _mix_mono_to_stereo(chords_bus, mono, idx, pan=pan)

        elif ev.track == "pad":
            # На живом пианино/Rhodes пэд только еле-еле подсвечивает воздух (без тёмного гула)
            pad_scale = 0.22 if has_live_keys else 1.0
            if pad_scale > 0.05:
                mono = _synth_pad(freq, ev.duration, ev.velocity * pad_scale, SR)
                pan = float(rng.uniform(-0.55, 0.55))
                _mix_mono_to_stereo(pad_bus, mono, idx, pan=pan)

        elif ev.track == "bass":
            continue

        elif ev.track == "lead":
            pan = float(rng.uniform(-0.28, 0.28))
            chosen_lead = lead_guitar_bank if (ev.variant == 1 and lead_guitar_bank is not None) else (lead_keys_bank or lead_guitar_bank)
            if chosen_lead is not None:
                stereo = _render_sampled_note(
                    chosen_lead, ev.midi, ev.duration, ev.velocity, SR, rng,
                    release_sec=0.42, base_gain=0.58,
                )
                _mix_stereo(lead_bus, stereo, idx, gain=1.0, pan=pan)
            else:
                mono = _synth_lead(freq, ev.duration, ev.velocity, SR, ev.variant)
                _mix_mono_to_stereo(lead_bus, mono, idx, pan=pan)

    # Строго монофонический рендер баса: следующая нота чисто глушит предыдущую (ноль наложений и грязи)
    bass_events = sorted((ev for ev in comp.notes if ev.track == "bass"), key=lambda e: e.time)
    for i, ev in enumerate(bass_events):
        idx = int(ev.time * SR)
        eff_dur = ev.duration
        rel_sec = 0.16

        if i + 1 < len(bass_events):
            gap = bass_events[i + 1].time - ev.time
            if gap < 0.06:
                continue  # пропускаем случайный дубликат ноты в ту же долю
            if eff_dur + 0.04 > gap:
                eff_dur = max(0.08, gap - 0.04)
                rel_sec = 0.04

        if bass_bank is not None:
            stereo = _render_sampled_note(
                bass_bank, ev.midi, eff_dur, ev.velocity, SR, rng,
                release_sec=rel_sec, base_gain=0.74, attack_sec=0.008,
            )
            mono_b = np.mean(stereo, axis=1)
        else:
            mono_b = _synth_bass(_midi_to_hz(ev.midi), eff_dur, ev.velocity, SR)
            max_s = int((eff_dur + rel_sec) * SR)
            if len(mono_b) > max_s:
                mono_b = mono_b[:max_s].copy()
                fo = min(len(mono_b) // 2, int(rel_sec * SR))
                if fo > 8:
                    mono_b[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)

        _mix_mono_to_stereo(bass_bus, mono_b, idx, pan=0.0)

    drum_style = comp.meta.get("drum_style", "") if hasattr(comp, "meta") else ""
    prefer_soft = (drum_style in SOFT_STYLES) or (bp.mood in SOFT_MOODS)

    kit = _build_synth_drums(SR, rng)
    custom_kit, custom_used = _load_custom_drums(SR, rng, prefer_soft=prefer_soft, use_chip=use_chip)
    kit.update(custom_kit)

    kick_times: list[float] = []
    for d in comp.drums:
        idx = int(d.time * SR)
        sample = kit.get(d.drum)
        if sample is not None:
            hit = _humanize_drum_hit(sample, d.velocity, rng)
            _mix_stereo(drums_bus, hit, idx, gain=d.velocity)
        if d.drum == "kick":
            kick_times.append(d.time)

    return RenderedStems(
        chords=chords_bus,
        pad=pad_bus,
        bass=bass_bus,
        lead=lead_bus,
        drums=drums_bus,
        kick_times=kick_times,
        sr=SR,
        custom_drums_used=custom_used,
        instruments_used=instruments_used,
    )