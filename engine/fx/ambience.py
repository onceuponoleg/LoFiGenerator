from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import ndimage, signal

from ..composer import Composition
from ..paths import ASSETS_AMBIENCE_DIR, ASSETS_FOLEY_DIR, ASSETS_VOX_DIR
from ..schema import Blueprint
from .dsp import (
    _apply_stereo_reverb,
    _apply_tape_wow_flutter,
    _apply_tempo_tape_delay,
    _clean_peak_limiter,
    _pink_noise,
    _sosfilt_stereo,
)

MOOD_TO_VOX_VIBE: dict[str, str] = {
    "rainy": "night",
    "night": "night",
    "vintage": "night",
    "tokyo": "tokyo",
    "cyber": "tokyo",
    "coffee": "cozy",
    "warm": "cozy",
    "summer": "cozy",
    "autumn": "cozy",
    "dreamy": "dreamy",
    "dawn": "dreamy",
    "forest": "dreamy",
}

# Привязка сцен (не винила!) к 12 настроениям в режиме "Авто"
MOOD_TO_SCENE: dict[str, list[str]] = {
    "rainy":   ["rain"],
    "warm":    ["sea", "wind"],
    "night":   ["city", "rain"],
    "dreamy":  ["wind", "rain"],
    "coffee":  ["cafe", "rain"],
    "forest":  ["forest", "wind"],
    "tokyo":   ["city", "rain"],
    "summer":  ["sea", "forest"],
    "autumn":  ["fire", "rain"],
    "cyber":   ["rain", "city"],
    "dawn":    ["forest", "wind"],
    "vintage": ["cafe", "rain"],
}


def _mix_fx_clip(buf: np.ndarray, clip: np.ndarray, start_idx: int, gain: float = 1.0, pan: float = 0.0) -> None:
    n_buf = buf.shape[0]
    if start_idx < 0:
        clip = clip[-start_idx:]
        start_idx = 0
    if start_idx >= n_buf or len(clip) == 0:
        return
    end_idx = min(n_buf, start_idx + len(clip))
    chunk = clip[: end_idx - start_idx]
    g_l = np.float32(gain * min(1.0, 1.0 - pan * 0.55))
    g_r = np.float32(gain * min(1.0, 1.0 + pan * 0.55))
    buf[start_idx:end_idx, 0] += chunk[:, 0] * g_l
    buf[start_idx:end_idx, 1] += chunk[:, 1] * g_r


def _read_wav_stereo(path: Path, sr: int) -> np.ndarray | None:
    try:
        data, file_sr = sf.read(path, dtype="float32", always_2d=True)
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        else:
            data = data[:, :2]
        if file_sr != sr:
            g = int(np.gcd(sr, file_sr))
            data = signal.resample_poly(data, sr // g, file_sr // g, axis=0).astype(np.float32)
        return data
    except Exception:
        return None


def _load_real_ambience(
    category: str,
    n: int,
    sr: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray | None, str | None]:
    folder = ASSETS_AMBIENCE_DIR / category
    if not folder.exists():
        return None, None
    wavs = sorted(folder.glob("*.wav"))
    if not wavs:
        return None, None

    chosen = wavs[int(rng.integers(0, len(wavs)))]
    data = _read_wav_stereo(chosen, sr)
    if data is None or len(data) < int(1.0 * sr):
        return None, None

    shift = int(rng.integers(0, len(data)))
    data = np.roll(data, -shift, axis=0)
    reps = (n // len(data)) + 2
    tiled = np.tile(data, (reps, 1))[:n].astype(np.float32)
    return tiled, f"{category}:{chosen.name}"


# ===================== АТМОСФЕРА, ФОЛИ, ГОЛОС И ВИНИЛ =====================

def _build_episodic_envelope(comp: Composition, n: int, sr: int) -> np.ndarray:
    """Сверхплавный наплыв фона (~4.5с): дышит в Intro/Breath/Outro и мягко отходит в Groove."""
    levels = comp.ambience_bar_levels
    if not levels or comp.bar_sec <= 0.0:
        return np.full(n, 0.35, dtype=np.float32)

    ctrl_rate = 10
    total_sec = n / sr
    n_ctrl = max(8, int(np.ceil(total_sec * ctrl_rate)))
    t_ctrl = np.linspace(0.0, total_sec, n_ctrl, dtype=np.float32)
    bar_idx = np.clip((t_ctrl / comp.bar_sec).astype(int), 0, len(levels) - 1)
    raw_ctrl = 0.16 + 0.69 * np.array(levels, dtype=np.float32)[bar_idx]

    smooth_ctrl = ndimage.gaussian_filter1d(raw_ctrl, sigma=45.0, mode="nearest").astype(np.float32)
    t_full = np.linspace(0.0, total_sec, n, dtype=np.float32)
    return np.clip(np.interp(t_full, t_ctrl, smooth_ctrl), 0.14, 0.90).astype(np.float32)


def _synth_cassette_click(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Короткий механический щелчок кнопки кассетной деки в начале трека."""
    n = int(0.22 * sr)
    sig = np.zeros(n, dtype=np.float32)

    for pos_sec, f_body, amp in ((0.012, 480.0, 0.34), (0.058, 920.0, 0.26)):
        i0 = int(pos_sec * sr)
        ln = min(n - i0, int(0.035 * sr))
        if ln <= 8:
            continue
        tl = np.arange(ln, dtype=np.float32) / sr
        click_n = rng.standard_normal(ln).astype(np.float32) * np.exp(-tl * 190.0)
        body = np.sin(2.0 * np.pi * f_body * tl) * np.exp(-tl * 130.0)
        sig[i0 : i0 + ln] += (0.55 * click_n + 0.45 * body) * np.float32(amp)

    sos = signal.butter(2, [320.0, 3200.0], btype="band", fs=sr, output="sos")
    sig = signal.sosfilt(sos, sig).astype(np.float32)
    return np.stack([sig, sig * 0.94], axis=1).astype(np.float32)


def _synth_foley_detail(category: str, role: str, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Мягкие процедурные lo-fi детали (запасной слой, если папка assets/foley пустая)."""
    if role == "intro":
        n = int(0.55 * sr)
        t = np.arange(n, dtype=np.float32) / sr
        thump = np.sin(2.0 * np.pi * (85.0 * np.exp(-t * 14.0)) * t) * np.exp(-t * 32.0) * 0.28
        brush = rng.standard_normal(n).astype(np.float32) * np.exp(-((t - 0.09) / 0.07) ** 2) * 0.14
        sos = signal.butter(2, [700.0, 2900.0], btype="band", fs=sr, output="sos")
        brush = signal.sosfilt(sos, brush).astype(np.float32)
        sig = (thump + brush).astype(np.float32)
        return np.stack([sig, sig * 0.92], axis=1)

    if category in ("rain", "sea", "city"):
        n = int(2.2 * sr)
        out = np.zeros((n, 2), dtype=np.float32)
        for _ in range(int(rng.integers(4, 7))):
            i0 = int(rng.uniform(0.08, 1.85) * sr)
            ln = int(0.024 * sr)
            if i0 + ln >= n:
                continue
            tl = np.arange(ln, dtype=np.float32) / sr
            f0 = float(rng.uniform(680.0, 1380.0))
            freq = f0 * (1.0 + 0.42 * (tl / 0.024))
            ph = 2.0 * np.pi * np.cumsum(freq) / sr
            drop = np.sin(ph) * (np.maximum(0.0, np.sin(np.pi * tl / 0.024)) ** 1.5) * np.float32(rng.uniform(0.05, 0.11))
            pan = float(rng.uniform(-0.55, 0.55))
            out[i0 : i0 + ln, 0] += drop * np.float32(1.0 - max(0.0, pan) * 0.6)
            out[i0 : i0 + ln, 1] += drop * np.float32(1.0 - max(0.0, -pan) * 0.6)
        return out

    if category in ("fire", "cafe", "vintage"):
        n = int(2.0 * sr)
        out = np.zeros((n, 2), dtype=np.float32)
        for _ in range(int(rng.integers(4, 8))):
            i0 = int(rng.uniform(0.05, 1.7) * sr)
            ln = int(0.018 * sr)
            if i0 + ln >= n:
                continue
            tl = np.arange(ln, dtype=np.float32) / sr
            snap = rng.standard_normal(ln).astype(np.float32) * np.exp(-tl * 260.0) * np.float32(rng.uniform(0.08, 0.18))
            ch = int(rng.integers(0, 2))
            out[i0 : i0 + ln, ch] += snap
            out[i0 : i0 + ln, 1 - ch] += snap * 0.35
        if category == "cafe":
            i0 = int(0.35 * sr)
            ln = int(0.18 * sr)
            tl = np.arange(ln, dtype=np.float32) / sr
            clink = (
                np.sin(2.0 * np.pi * 1850.0 * tl) * np.exp(-tl * 26.0)
                + 0.45 * np.sin(2.0 * np.pi * 3120.0 * tl) * np.exp(-tl * 38.0)
            ) * np.float32(0.075)
            out[i0 : i0 + ln, 0] += clink
            out[i0 : i0 + ln, 1] += clink * 0.75
        sos = signal.butter(2, [600.0, 3400.0], btype="band", fs=sr, output="sos")
        return _sosfilt_stereo(sos, out)

    n = int(2.6 * sr)
    t = np.arange(n, dtype=np.float32) / sr
    env = (np.sin(np.pi * t / 2.6) ** 2).astype(np.float32)
    nl = _pink_noise(n, rng)
    nr = _pink_noise(n, rng)
    sos = signal.butter(2, [380.0, 1450.0], btype="band", fs=sr, output="sos")
    sig = np.stack([signal.sosfilt(sos, nl), signal.sosfilt(sos, nr)], axis=1).astype(np.float32)
    return (sig * env[:, None] * np.float32(0.065)).astype(np.float32)


def _build_scene_ambience(
    n: int,
    sr: int,
    bp: Blueprint,
    comp: Composition,
    rng: np.random.Generator,
) -> tuple[np.ndarray, str]:
    """Тихая «комната за стеклом» + короткие фоли-детали (из assets/foley/ или встроенный фоллбэк)."""
    out = np.zeros((n, 2), dtype=np.float32)
    if bp.ambience in ("none", "vinyl"):
        return out, "none"

    if bp.ambience in ("auto", "both"):
        candidates = ["rain"] if bp.ambience == "both" else MOOD_TO_SCENE.get(bp.mood, ["rain"])
        avail = [
            c for c in candidates
            if (ASSETS_AMBIENCE_DIR / c).exists() and any((ASSETS_AMBIENCE_DIR / c).glob("*.wav"))
        ]
        chosen_cat = avail[int(rng.integers(0, len(avail)))] if avail else candidates[0]
    else:
        chosen_cat = bp.ambience

    labels: list[str] = []

    # 1. Мягкая глухая подложка «за закрытым окном»
    real_bed, name = _load_real_ambience(chosen_cat, n, sr, rng)
    if real_bed is not None and name is not None:
        sos_win = signal.butter(2, [260.0, 1850.0], btype="band", fs=sr, output="sos")
        soft_bed = _sosfilt_stereo(sos_win, real_bed)
        env = _build_episodic_envelope(comp, n, sr)
        out += soft_bed * env[:, None] * np.float32(0.45)
        labels.append(f"veil:{name}")

    # 2. Фоли-слой: щелчок кассеты на старте + детали в точках foley_spots
    foley_bus = np.zeros((n, 2), dtype=np.float32)

    cass_dir = ASSETS_FOLEY_DIR / "cassette"
    cass_wavs = sorted(cass_dir.glob("*.wav")) if cass_dir.exists() else []
    if cass_wavs:
        c_clip = _read_wav_stereo(cass_wavs[int(rng.integers(0, len(cass_wavs)))], sr)
        if c_clip is not None:
            _mix_fx_clip(foley_bus, c_clip, int(0.06 * sr), gain=0.55, pan=0.0)
    else:
        _mix_fx_clip(foley_bus, _synth_cassette_click(sr, rng), int(0.06 * sr), gain=0.80, pan=0.0)

    foley_dir = ASSETS_FOLEY_DIR / chosen_cat
    foley_wavs = sorted(foley_dir.glob("*.wav")) if foley_dir.exists() else []
    spots = getattr(comp, "foley_spots", [])

    if spots:
        if foley_wavs:
            order = list(rng.permutation(len(foley_wavs)))
            for idx_s, spot in enumerate(spots):
                clip = _read_wav_stereo(foley_wavs[order[idx_s % len(order)]], sr)
                if clip is not None:
                    _mix_fx_clip(
                        foley_bus,
                        clip,
                        int(spot["time"] * sr),
                        gain=float(spot.get("gain", 0.65)),
                        pan=float(rng.uniform(-0.35, 0.35)),
                    )
            labels.append(f"foley:{chosen_cat} ({len(spots)})")
        else:
            for spot in spots:
                clip = _synth_foley_detail(chosen_cat, str(spot.get("role", "pocket")), sr, rng)
                _mix_fx_clip(
                    foley_bus,
                    clip,
                    int(spot["time"] * sr),
                    gain=float(spot.get("gain", 0.70)),
                    pan=float(rng.uniform(-0.30, 0.30)),
                )
            labels.append(f"foley:synth_{chosen_cat} ({len(spots)})")

        foley_bus = _apply_stereo_reverb(foley_bus, sr, wet=0.38, decay_sec=1.6, seed=bp.seed + 55)
        out += foley_bus * np.float32(0.75)

    return out.astype(np.float32), " + ".join(labels) if labels else "none"


def _build_vox(
    n: int,
    sr: int,
    bp: Blueprint,
    comp: Composition,
    rng: np.random.Generator,
) -> tuple[np.ndarray, str]:
    """Вплетает короткую полупрозрачную кино-фразу через плёночное эхо в темп и глубокий реверб."""
    out = np.zeros((n, 2), dtype=np.float32)
    spots = getattr(comp, "vox_spots", [])
    if bp.voiceover_mode or bp.vox_mode == "none" or not spots or not ASSETS_VOX_DIR.exists():
        return out, "none"

    if bp.vox_mode == "auto":
        vibe = MOOD_TO_VOX_VIBE.get(bp.mood, "night")
        vibe_dir = ASSETS_VOX_DIR / vibe
        wavs = sorted(vibe_dir.glob("*.wav")) if vibe_dir.exists() else sorted(ASSETS_VOX_DIR.rglob("*.wav"))
    else:
        prefix = f"{bp.vox_mode}_"
        wavs = sorted(p for p in ASSETS_VOX_DIR.rglob("*.wav") if p.name.startswith(prefix))
        if not wavs:
            wavs = sorted(ASSETS_VOX_DIR.rglob("*.wav"))

    if not wavs:
        return out, "none"

    order = list(rng.permutation(len(wavs)))
    used_names: list[str] = []
    for i, spot in enumerate(spots):
        path = wavs[order[i % len(order)]]
        clip = _read_wav_stereo(path, sr)
        if clip is None:
            continue

        c_len = len(clip)
        if c_len > int(0.6 * sr):
            tail_n = int(c_len * 0.35)
            clip = clip.copy()
            clip[-tail_n:] *= np.linspace(1.0, 0.35, tail_n, dtype=np.float32)[:, None]

        pan = float(rng.uniform(-0.15, 0.15))
        _mix_fx_clip(out, clip, int(spot["time"] * sr), gain=float(spot.get("gain", 0.80)), pan=pan)
        used_names.append(path.stem)

    if not used_names:
        return out, "none"

    beat_sec = 60.0 / bp.bpm
    out = _apply_tempo_tape_delay(out, sr, delay_sec=beat_sec * 0.75, taps=4, decay=0.46, lpf_hz=1300.0)
    out = _apply_tape_wow_flutter(out, sr, max(0.35, bp.tape_age), rng)
    out = _apply_stereo_reverb(out, sr, wet=0.52, decay_sec=2.4, seed=bp.seed + 66)
    out = _clean_peak_limiter(out * np.float32(0.85), sr, ceiling=0.42)
    return out.astype(np.float32), ", ".join(used_names)


def _build_texture(
    n: int,
    sr: int,
    bp: Blueprint,
    rng: np.random.Generator,
) -> tuple[np.ndarray, str]:
    """Постоянный живой виниловый/плёночный треск (клей микса)."""
    t = np.arange(n, dtype=np.float32) / sr
    dur_sec = n / sr

    hiss_l = _pink_noise(n, rng)
    hiss_r = _pink_noise(n, rng)
    sos_hiss = signal.butter(2, [450.0, 5200.0], btype="band", fs=sr, output="sos")
    hiss = np.stack([signal.sosfilt(sos_hiss, hiss_l), signal.sosfilt(sos_hiss, hiss_r)], axis=1)
    hiss *= np.float32(0.012 + 0.010 * bp.tape_age)

    dust = np.zeros((n, 2), dtype=np.float32)
    n_dust = int(dur_sec * (10.0 + 12.0 * bp.tape_age))
    d_pos = rng.integers(0, max(1, n - 30), size=n_dust)
    d_amp = np.clip(rng.exponential(scale=0.06, size=n_dust).astype(np.float32), 0.01, 0.22)
    d_ch = rng.integers(0, 2, size=n_dust)
    dust[d_pos, d_ch] += d_amp
    sos_dust = signal.butter(2, [2200.0, 7600.0], btype="band", fs=sr, output="sos")
    dust = _sosfilt_stereo(sos_dust, dust)

    pops = np.zeros((n, 2), dtype=np.float32)
    n_pops = int(dur_sec * (2.5 + 3.5 * bp.tape_age))
    p_pos = rng.integers(0, max(1, n - 60), size=n_pops)
    p_amp = np.clip(rng.exponential(scale=0.14, size=n_pops).astype(np.float32), 0.03, 0.42)
    p_ch = rng.integers(0, 2, size=n_pops)
    pops[p_pos, p_ch] += p_amp
    pops[p_pos, 1 - p_ch] += p_amp * 0.25
    sos_pop = signal.butter(2, [700.0, 3800.0], btype="band", fs=sr, output="sos")
    pops = _sosfilt_stereo(sos_pop, pops)

    drift = 0.72 + 0.28 * np.sin(2.0 * np.pi * 0.045 * t + float(rng.uniform(0, 6.28)))
    proc = (hiss + (dust * 0.45 + pops * 0.50) * drift[:, None]).astype(np.float32)

    real_vinyl, v_name = _load_real_ambience("vinyl", n, sr, rng)
    if real_vinyl is not None and v_name is not None:
        out = real_vinyl * np.float32(0.55) + proc * np.float32(0.65)
        label = f"{v_name} + tape"
    else:
        out = proc * np.float32(1.15)
        label = "vinyl/tape"

    return out.astype(np.float32), label
