from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from ..paths import ASSETS_AMBIENCE_DIR, ASSETS_DRUMS_DIR, ASSETS_INSTRUMENTS_DIR
from .models import (
    DRUM_LOUDNESS_PROFILE,
    DRUM_MAX_RMS,
    INST_NOTE_LOUDNESS,
    _normalize_active_loudness,
)

# Кэш загруженных нот в памяти (чтобы не читать диск на каждой генерации)
_INST_CACHE: dict[tuple[str, str], tuple[float, dict[int, np.ndarray]]] = {}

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
