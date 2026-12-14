from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy import ndimage, signal
import soundfile as sf

from .composer import Composition
from .renderer import RenderedStems
from .schema import Blueprint, eval_curve

ASSETS_AMBIENCE_DIR = Path("assets/ambience")
ASSETS_FOLEY_DIR = Path("assets/foley")
ASSETS_VOX_DIR = Path("assets/vox")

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

# Калиброванные целевые уровни активного RMS (с опорой на глубокий бас и тихой плёнкой)
STEM_BALANCE_TARGETS: dict[str, dict[str, float]] = {
    "harmony":  {"target": 0.090, "pct": 70.0, "min_g": 0.30, "max_g": 2.40, "ceil": 0.62},
    "drums":    {"target": 0.096, "pct": 75.0, "min_g": 0.30, "max_g": 2.40, "ceil": 0.68},
    "bass":     {"target": 0.148, "pct": 70.0, "min_g": 0.45, "max_g": 3.20, "ceil": 0.78},
    "lead":     {"target": 0.070, "pct": 75.0, "min_g": 0.30, "max_g": 2.40, "ceil": 0.56},
    "ambience": {"target": 0.026, "pct": 75.0, "min_g": 0.25, "max_g": 2.00, "ceil": 0.54},
    "texture":  {"target": 0.015, "pct": 65.0, "min_g": 0.20, "max_g": 1.60, "ceil": 0.30},
    "vox":      {"target": 0.056, "pct": 80.0, "min_g": 0.35, "max_g": 2.20, "ceil": 0.46},
}


# ===================== БАЗОВЫЕ УТИЛИТЫ DSP =====================

def _sosfilt_stereo(sos: np.ndarray, audio: np.ndarray) -> np.ndarray:
    """Быстрая фильтрация по непрерывным каналам (в 3–4 раза быстрее strided axis=0)."""
    out = np.empty_like(audio, dtype=np.float32)
    out[:, 0] = signal.sosfilt(sos, np.ascontiguousarray(audio[:, 0])).astype(np.float32)
    out[:, 1] = signal.sosfilt(sos, np.ascontiguousarray(audio[:, 1])).astype(np.float32)
    return out


def _low_shelf_sos(freq: float, gain_db: float, sr: int, slope: float = 0.85) -> np.ndarray:
    """Классический RBJ biquad Low-Shelf (плавный подъём глубокого низа без фазовых провалов)."""
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq / sr
    cos_w = np.cos(w0)
    sin_w = np.sin(w0)
    alpha = (sin_w * 0.5) * np.sqrt((a_amp + 1.0 / a_amp) * (1.0 / slope - 1.0) + 2.0)
    two_sq_a = 2.0 * np.sqrt(a_amp) * alpha

    b0 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w + two_sq_a)
    b1 = 2.0 * a_amp * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w)
    b2 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w - two_sq_a)
    a0 = (a_amp + 1.0) + (a_amp - 1.0) * cos_w + two_sq_a
    a1 = -2.0 * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w)
    a2 = (a_amp + 1.0) + (a_amp - 1.0) * cos_w - two_sq_a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _enhance_deep_bass(bass_audio: np.ndarray, sr: int) -> np.ndarray:
    """Глубокий, округлый и моно-собранный lo-fi бас с тёплыми обертонами."""
    mono = np.mean(bass_audio, axis=1).astype(np.float32)

    sos_hp = signal.butter(2, 30.0, btype="high", fs=sr, output="sos")
    sos_lp = signal.butter(2, 720.0, btype="low", fs=sr, output="sos")
    sos_shelf = _low_shelf_sos(freq=115.0, gain_db=5.5, sr=sr, slope=0.80)

    out = signal.sosfilt(sos_hp, mono)
    out = signal.sosfilt(sos_lp, out)
    out = signal.sosfilt(sos_shelf, out).astype(np.float32)

    # Лёгкий аналоговый прогрев (делает бас слышимым даже на небольших колонках)
    out = (np.tanh(out * np.float32(1.40)) / np.float32(np.tanh(1.40))).astype(np.float32)
    return np.stack([out, out], axis=1)


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n).astype(np.float32)
    sos = signal.butter(1, 350.0, btype="low", fs=44100, output="sos")
    low = signal.sosfilt(sos, white)
    sos_m = signal.butter(1, 2200.0, btype="low", fs=44100, output="sos")
    mid = signal.sosfilt(sos_m, white)
    out = 0.65 * low + 0.35 * mid
    peak = float(np.max(np.abs(out))) + 1e-6
    return (out / peak).astype(np.float32)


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


def _apply_tempo_tape_delay(
    audio: np.ndarray,
    sr: int,
    delay_sec: float,
    taps: int = 4,
    decay: float = 0.50,
    lpf_hz: float = 1350.0,
) -> np.ndarray:
    """Плёночное стерео-эхо в темп трека (растворяет голосовую фразу в музыке)."""
    n = audio.shape[0]
    d_samples = int(delay_sec * sr)
    if d_samples < 64 or d_samples >= n:
        return audio

    sos_fb = signal.butter(2, lpf_hz, btype="low", fs=sr, output="sos")
    out = audio.copy()
    tap_sig = audio.copy()

    for k in range(1, taps + 1):
        tap_sig = _sosfilt_stereo(sos_fb, tap_sig) * np.float32(decay)
        shift = d_samples * k
        if shift >= n:
            break
        pan_l = np.float32(1.0 if k % 2 == 1 else 0.55)
        pan_r = np.float32(0.55 if k % 2 == 1 else 1.0)
        out[shift:, 0] += tap_sig[: n - shift, 0] * pan_l
        out[shift:, 1] += tap_sig[: n - shift, 1] * pan_r
    return out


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


# ===================== ЭФФЕКТЫ, ПЕРЕХОДЫ И ДИНАМИКА =====================

def _apply_sidechain(
    audio: np.ndarray,
    kick_times: list[float],
    sr: int,
    depth: float = 0.28,
    attack_ms: float = 16.0,
    release_ms: float = 190.0,
) -> np.ndarray:
    if not kick_times or depth <= 0.01:
        return audio
    n = audio.shape[0]
    gain = np.ones(n, dtype=np.float32)
    att_n = max(8, int(attack_ms * 0.001 * sr))
    rel_n = max(32, int(release_ms * 0.001 * sr))
    env_len = att_n + rel_n
    duck_curve = np.concatenate(
        [
            np.linspace(1.0, 1.0 - depth, att_n, dtype=np.float32),
            np.linspace(1.0 - depth, 1.0, rel_n, dtype=np.float32) ** 0.80,
        ]
    )
    for kt in kick_times:
        idx = int(kt * sr)
        if 0 <= idx < n:
            end = min(n, idx + env_len)
            gain[idx:end] = np.minimum(gain[idx:end], duck_curve[: end - idx])
    return audio * gain[:, None]


def _apply_stereo_reverb(audio: np.ndarray, sr: int, wet: float, decay_sec: float = 2.0, seed: int = 1) -> np.ndarray:
    """Быстрая блочная стерео-реверберация (oaconvolve)."""
    if wet <= 0.01:
        return audio
    rng = np.random.default_rng(seed)
    ir_len = int(decay_sec * sr)
    t = np.arange(ir_len, dtype=np.float32) / sr
    env = np.exp(-t * (5.2 / decay_sec))

    ir_l = rng.standard_normal(ir_len).astype(np.float32) * env
    ir_r = rng.standard_normal(ir_len).astype(np.float32) * env
    sos = signal.butter(2, [180, 3200], btype="band", fs=sr, output="sos")
    ir_l = signal.sosfilt(sos, ir_l).astype(np.float32)
    ir_r = signal.sosfilt(sos, ir_r).astype(np.float32)
    pre = int(0.018 * sr)
    ir_l[:pre] *= 0.1
    ir_r[:pre] *= 0.1
    norm = float(np.sqrt(np.sum(ir_l ** 2))) + 1e-6
    ir_l /= norm
    ir_r /= norm

    wet_l = signal.oaconvolve(np.ascontiguousarray(audio[:, 0]), ir_l, mode="full")[: audio.shape[0]]
    wet_r = signal.oaconvolve(np.ascontiguousarray(audio[:, 1]), ir_r, mode="full")[: audio.shape[0]]
    out = np.empty_like(audio, dtype=np.float32)
    dry_g = np.float32(1.0 - wet * 0.35)
    wet_g = np.float32(wet)
    out[:, 0] = audio[:, 0] * dry_g + wet_l * wet_g
    out[:, 1] = audio[:, 1] * dry_g + wet_r * wet_g
    return out


def _apply_dynamic_depth_filter(audio: np.ndarray, bp: Blueprint, sr: int) -> np.ndarray:
    """Тёплый lo-fi фильтр по кривой «Глубина»."""
    n = audio.shape[0]
    sos_dark = signal.butter(2, 1650.0, btype="low", fs=sr, output="sos")
    sos_open = signal.butter(2, 5400.0, btype="low", fs=sr, output="sos")

    y_dark = _sosfilt_stereo(sos_dark, audio)
    y_open = _sosfilt_stereo(sos_open, audio)

    grid_t = np.linspace(0.0, 1.0, 128, dtype=np.float32)
    max_shift = 0.22 * bp.tape_age
    grid_d = np.array(
        [max(0.0, eval_curve(bp.curves.depth, float(gt), 0.5) - max_shift) for gt in grid_t],
        dtype=np.float32,
    )
    d_curve = np.interp(np.linspace(0.0, 1.0, n, dtype=np.float32), grid_t, grid_d).astype(np.float32)
    w_open = np.clip(d_curve, 0.0, 1.0)[:, None]
    return (y_dark * (1.0 - w_open) + y_open * w_open).astype(np.float32)


def _apply_voiceover_pocket(audio: np.ndarray, sr: int) -> np.ndarray:
    sos_bp = signal.butter(2, [900.0, 3200.0], btype="band", fs=sr, output="sos")
    mid_band = _sosfilt_stereo(sos_bp, audio)
    return (audio - 0.34 * mid_band).astype(np.float32)


def _fast_interp_stereo(
    audio: np.ndarray,
    idx_l: np.ndarray,
    idx_r: np.ndarray | None = None,
) -> np.ndarray:
    n_max = audio.shape[0] - 1
    cl_l = np.clip(idx_l, 0.0, float(n_max))
    lo_l = cl_l.astype(np.int32)
    hi_l = np.minimum(lo_l + 1, n_max)
    fr_l = (cl_l - lo_l).astype(np.float32)

    if idx_r is None:
        f = fr_l[:, None]
        return (audio[lo_l] * (1.0 - f) + audio[hi_l] * f).astype(np.float32)

    cl_r = np.clip(idx_r, 0.0, float(n_max))
    lo_r = cl_r.astype(np.int32)
    hi_r = np.minimum(lo_r + 1, n_max)
    fr_r = (cl_r - lo_r).astype(np.float32)

    out = np.empty_like(audio)
    out[:, 0] = audio[lo_l, 0] * (1.0 - fr_l) + audio[hi_l, 0] * fr_l
    out[:, 1] = audio[lo_r, 1] * (1.0 - fr_r) + audio[hi_r, 1] * fr_r
    return out


def _apply_tape_wow_flutter(audio: np.ndarray, sr: int, amount: float, rng: np.random.Generator) -> np.ndarray:
    if amount <= 0.02:
        return audio
    n = audio.shape[0]
    t = np.arange(n, dtype=np.float32) / sr
    ph1 = float(rng.uniform(0, 2 * np.pi))
    ph2 = float(rng.uniform(0, 2 * np.pi))

    mod_samples = (
        (0.0022 * amount * sr) * np.sin(2.0 * np.pi * 0.36 * t + ph1)
        + (0.00032 * amount * sr) * np.sin(2.0 * np.pi * 5.0 * t + ph2)
    )
    idx = np.arange(n, dtype=np.float64) + mod_samples
    return _fast_interp_stereo(audio, idx)


def _apply_tape_chorus(audio: np.ndarray, sr: int, mix: float = 0.22) -> np.ndarray:
    if mix <= 0.01:
        return audio
    n = audio.shape[0]
    t = np.arange(n, dtype=np.float32) / sr
    base = np.arange(n, dtype=np.float64)

    d_l = (0.0065 + 0.0022 * np.sin(2.0 * np.pi * 0.42 * t)) * sr
    d_r = (0.0072 + 0.0022 * np.sin(2.0 * np.pi * 0.42 * t + np.pi)) * sr
    wet = _fast_interp_stereo(audio, base - d_l, base - d_r)
    return (audio * np.float32(1.0 - mix * 0.45) + wet * np.float32(mix)).astype(np.float32)


def _clean_peak_limiter(audio: np.ndarray, sr: int, ceiling: float = 0.88) -> np.ndarray:
    """Быстрый прозрачный lookahead-лимитер по 1.5мс блокам."""
    abs_peak = np.max(np.abs(audio), axis=1)
    if float(np.max(abs_peak)) <= ceiling:
        return audio

    n = len(abs_peak)
    block = 64
    pad_n = (-n) % block
    abs_padded = np.pad(abs_peak, (0, pad_n), mode="edge") if pad_n else abs_peak
    blk_peak = np.max(abs_padded.reshape(-1, block), axis=1)

    req_gain = np.where(blk_peak > ceiling, ceiling / (blk_peak + 1e-8), 1.0).astype(np.float32)
    r = max(3, int(round(0.008 * sr / block)))
    g_min = ndimage.minimum_filter1d(req_gain, size=2 * r + 1, mode="nearest")

    win = np.hanning(2 * r - 1).astype(np.float32)
    win /= float(np.sum(win))
    g_pad = np.pad(g_min, (r - 1, r - 1), mode="edge")
    smooth_blk = np.clip(np.convolve(g_pad, win, mode="valid"), 0.05, 1.0).astype(np.float32)

    ar = np.arange(n, dtype=np.int32)
    b0 = ar // block
    b1 = np.minimum(b0 + 1, len(smooth_blk) - 1)
    frac = (ar - b0 * block).astype(np.float32) * np.float32(1.0 / block)
    gain = smooth_blk[b0] * (1.0 - frac) + smooth_blk[b1] * frac

    out = audio * gain[:, None]
    return np.clip(out, -0.96, 0.96).astype(np.float32)


def _active_rms(audio: np.ndarray, sr: int) -> float:
    win = max(1, int(0.5 * sr))
    n_blocks = len(audio) // win
    if n_blocks < 2:
        return float(np.sqrt(np.mean(audio ** 2))) + 1e-7
    trimmed = audio[: n_blocks * win].reshape(n_blocks, win, 2)
    block_rms = np.sqrt(np.mean(trimmed ** 2, axis=(1, 2)))
    p75 = float(np.percentile(block_rms, 75))
    active = block_rms[block_rms >= p75 * 0.35]
    if len(active) == 0:
        return float(np.sqrt(np.mean(audio ** 2))) + 1e-7
    return float(np.mean(active)) + 1e-7


def _stem_active_rms(
    audio: np.ndarray,
    sr: int,
    floor: float = 0.0025,
    percentile: float = 70.0,
) -> float:
    """Измеряет RMS только по непустым 250-мс окнам (корректно для редких vox/lead/foley)."""
    win = max(1, int(0.25 * sr))
    n_blocks = len(audio) // win
    if n_blocks < 2:
        val = float(np.sqrt(np.mean(audio ** 2)))
        return val if val > floor else 0.0

    trimmed = audio[: n_blocks * win].reshape(n_blocks, win, 2)
    block_rms = np.sqrt(np.mean(trimmed ** 2, axis=(1, 2)))
    active = block_rms[block_rms > floor]
    if len(active) == 0:
        return 0.0
    return float(np.percentile(active, percentile))


def auto_balance_stems(mix_stems: dict[str, np.ndarray], sr: int) -> dict[str, np.ndarray]:
    """Выравнивает разные паки инструментов, ударных и фонов к единому студийному балансу."""
    balanced: dict[str, np.ndarray] = {}
    for name, arr in mix_stems.items():
        cfg = STEM_BALANCE_TARGETS.get(name)
        if not cfg:
            balanced[name] = arr
            continue

        cur_rms = _stem_active_rms(arr, sr, percentile=cfg["pct"])
        if cur_rms <= 1e-6:
            balanced[name] = arr
            continue

        gain = float(np.clip(cfg["target"] / cur_rms, cfg["min_g"], cfg["max_g"]))
        scaled = (arr * np.float32(gain)).astype(np.float32)
        balanced[name] = _clean_peak_limiter(scaled, sr, ceiling=cfg["ceil"])
    return balanced


def _apply_reverse_swells(audio: np.ndarray, transitions: list[dict], sr: int) -> np.ndarray:
    """Реверсивный наплыв нового аккорда за 1.2с до входа Peak / Groove."""
    if not transitions:
        return audio
    n = audio.shape[0]
    out = audio.copy()
    sos_sw = signal.butter(2, 2600.0, btype="low", fs=sr, output="sos")

    for tr in transitions:
        if tr.get("type") != "reverse_swell":
            continue
        hit = int(tr["time"] * sr)
        sw_len = int(min(1.35, float(tr.get("dur", 1.2))) * sr)
        if hit - sw_len < 0 or hit + sw_len > n or sw_len < 256:
            continue

        src = audio[hit : hit + sw_len].copy()
        if float(np.max(np.abs(src))) < 1e-4:
            continue
        rev = src[::-1].copy()
        rev = _sosfilt_stereo(sos_sw, rev)
        env = (np.linspace(0.0, 1.0, sw_len, dtype=np.float32) ** 2.6)[:, None]
        cut = min(sw_len // 4, int(0.012 * sr))
        env[-cut:] *= np.linspace(1.0, 0.0, cut, dtype=np.float32)[:, None]
        out[hit - sw_len : hit] += rev * env * np.float32(0.55)

    return out


def _apply_tape_stops(audio: np.ndarray, transitions: list[dict], sr: int) -> np.ndarray:
    """Короткое замедление кассеты (SP-404 Vinyl Brake) перед маркером Выдох (Breath)."""
    if not transitions:
        return audio
    n = audio.shape[0]
    out = audio.copy()

    for tr in transitions:
        if tr.get("type") != "tape_stop":
            continue
        stop_idx = int(tr["time"] * sr)
        stop_n = int(float(tr.get("dur", 0.36)) * sr)
        start_idx = stop_idx - stop_n
        if start_idx < 0 or stop_idx >= n or stop_n < 256:
            continue

        speeds = np.linspace(1.0, 0.22, stop_n, dtype=np.float64) ** 1.15
        rel_idx = np.cumsum(speeds)
        abs_idx = np.clip(start_idx + rel_idx, 0.0, float(n - 1))
        slowed = _fast_interp_stereo(audio, abs_idx)
        fade = (np.linspace(1.0, 0.0, stop_n, dtype=np.float32) ** 1.35)[:, None]
        out[start_idx:stop_idx] = slowed * fade

        fi = min(n - stop_idx, int(0.020 * sr))
        if fi > 8:
            out[stop_idx : stop_idx + fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]

    return out


def _apply_mute_drops(audio: np.ndarray, transitions: list[dict], sr: int) -> np.ndarray:
    """Полудольный «немой брейк» (тишина в барабанах и басе прямо перед Пиком/Сменой)."""
    if not transitions:
        return audio
    n = audio.shape[0]
    out = audio.copy()
    fade = int(0.012 * sr)

    for tr in transitions:
        if tr.get("type") != "mute_drop":
            continue
        s = max(0, int(tr["start"] * sr))
        e = min(n, int(tr["end"] * sr))
        if e - s <= 2 * fade + 16:
            continue
        out[s : s + fade] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
        out[s + fade : e - fade] = 0.0
        out[e - fade : e] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]

    return out


def _apply_bus_glue(audio: np.ndarray, sr: int, threshold: float = 0.14, ratio: float = 2.4) -> np.ndarray:
    """Быстрый оптический шинный компрессор (SP-404 Bus Glue)."""
    n = audio.shape[0]
    block = 64
    pad_n = (-n) % block
    padded = np.pad(audio, ((0, pad_n), (0, 0)), mode="edge") if pad_n else audio
    blk_rms = np.sqrt(np.mean(padded.reshape(-1, block, 2) ** 2, axis=(1, 2))).astype(np.float32) + 1e-7

    alpha = float(np.exp(-block / (0.085 * sr)))
    env = signal.lfilter([1.0 - alpha], [1.0, -alpha], blk_rms).astype(np.float32)
    over = np.maximum(env / np.float32(threshold), 1.0)
    gr_blk = (over ** np.float32(1.0 / ratio - 1.0)).astype(np.float32)

    ar = np.arange(n, dtype=np.int32)
    b0 = ar // block
    b1 = np.minimum(b0 + 1, len(gr_blk) - 1)
    frac = (ar - b0 * block).astype(np.float32) * np.float32(1.0 / block)
    gain = gr_blk[b0] * (1.0 - frac) + gr_blk[b1] * frac

    makeup = np.float32(1.0 / max(0.75, float(np.percentile(gr_blk, 75))))
    return (audio * gain[:, None] * makeup).astype(np.float32)


# ===================== СБОРКА СТЕМОВ И МАСТЕРИНГ =====================

def prepare_mix_stems(
    stems: RenderedStems,
    bp: Blueprint,
    comp: Composition,
) -> tuple[dict[str, np.ndarray], str]:
    """Готовит 7 сбалансированных стемов с чистым разделением низа под глубокий бас."""
    sr = stems.sr
    rng = np.random.default_rng(bp.seed + 999)
    n = stems.chords.shape[0]
    transitions = getattr(comp, "transitions", [])

    # 1. Гармония (чистим низ <145 Гц и на входе, и после пэда/реверба, чтобы бас звучал глубоко и чисто)
    sos_h_hp = signal.butter(2, 145.0, btype="high", fs=sr, output="sos")
    chords_clean = _sosfilt_stereo(sos_h_hp, stems.chords)
    chords_wet = _apply_stereo_reverb(chords_clean, sr, wet=0.15, decay_sec=1.20, seed=bp.seed + 11)
    pad_wet = _apply_stereo_reverb(stems.pad, sr, wet=0.35, decay_sec=1.9, seed=bp.seed + 22)
    harmony = _apply_tape_chorus(chords_wet + pad_wet, sr, mix=0.18)
    harmony = _sosfilt_stereo(sos_h_hp, harmony)
    harmony = _apply_tape_wow_flutter(harmony, sr, bp.tape_age, rng)
    harmony = _apply_dynamic_depth_filter(harmony, bp, sr)
    harmony = _apply_reverse_swells(harmony, transitions, sr)
    harmony = _apply_tape_stops(harmony, transitions, sr)
    harmony = _apply_sidechain(harmony, stems.kick_times, sr, depth=0.26, attack_ms=16.0, release_ms=185.0)
    if bp.voiceover_mode:
        harmony = _apply_voiceover_pocket(harmony, sr)
    harmony = _clean_peak_limiter(harmony * np.float32(0.88), sr, ceiling=0.64)

    # 2. Мелодия (чистый верхний регистр >180 Гц)
    sos_l_hp = signal.butter(2, 180.0, btype="high", fs=sr, output="sos")
    lead_clean = _sosfilt_stereo(sos_l_hp, stems.lead)
    lead_wet = _apply_stereo_reverb(lead_clean, sr, wet=0.22, decay_sec=1.45, seed=bp.seed + 33)
    lead = _sosfilt_stereo(sos_l_hp, lead_wet)
    lead = _apply_tape_wow_flutter(lead, sr, bp.tape_age * 0.85, rng)
    lead = _apply_dynamic_depth_filter(lead, bp, sr)
    lead = _apply_tape_stops(lead, transitions, sr)
    lead = _apply_sidechain(lead, stems.kick_times, sr, depth=0.20, attack_ms=16.0, release_ms=170.0)
    if bp.voiceover_mode:
        lead = _apply_voiceover_pocket(lead, sr) * np.float32(0.75)
    lead = _clean_peak_limiter(lead * np.float32(0.86), sr, ceiling=0.58)

    # 3. Бас (глубокий, моно-собранный, с Low-Shelf +5.5 дБ и немым брейком перед Пиком/Сменой)
    bass = _enhance_deep_bass(stems.bass, sr)
    bass = _apply_mute_drops(bass, transitions, sr)
    bass = _apply_sidechain(bass, stems.kick_times, sr, depth=0.14)
    bass = _clean_peak_limiter(bass * np.float32(1.25), sr, ceiling=0.78)

    # 4. Ударные (с тёплой поддержкой низа бочки +2.5 дБ ниже 85 Гц)
    sos_dr_hp = signal.butter(2, 30.0, btype="high", fs=sr, output="sos")
    sos_dr_lp = signal.butter(2, 6800.0 - 2200.0 * bp.tape_age, btype="low", fs=sr, output="sos")
    drums = _sosfilt_stereo(sos_dr_lp, _sosfilt_stereo(sos_dr_hp, stems.drums))
    drums = _apply_mute_drops(drums, transitions, sr)
    drums = _apply_stereo_reverb(drums, sr, wet=0.09, decay_sec=0.70, seed=bp.seed + 44)
    sos_kick_warm = _low_shelf_sos(freq=85.0, gain_db=2.5, sr=sr, slope=0.85)
    drums = _sosfilt_stereo(sos_kick_warm, drums)
    drums = _clean_peak_limiter(drums * np.float32(0.60), sr, ceiling=0.66)

    # 5. Эпизодическая атмосфера и фоли
    amb_raw, scene_label = _build_scene_ambience(n, sr, bp, comp, rng)
    ambience = _apply_sidechain(amb_raw, stems.kick_times, sr, depth=0.14)
    ambience = _clean_peak_limiter(ambience, sr, ceiling=0.45)

    # 6. Постоянный виниловый/плёночный треск
    tex_raw, tex_label = _build_texture(n, sr, bp, rng)
    texture = _clean_peak_limiter(tex_raw, sr, ceiling=0.40)

    # 7. Винтажные голосовые фразы
    vox, vox_label = _build_vox(n, sr, bp, comp, rng)
    vox = _apply_sidechain(vox, stems.kick_times, sr, depth=0.24, attack_ms=14.0, release_ms=170.0)

    mix_stems = {
        "drums": drums,
        "bass": bass,
        "harmony": harmony,
        "lead": lead,
        "ambience": ambience,
        "texture": texture,
        "vox": vox,
    }

    # Авто-выравнивание всех 7 дорожек к целевому студийному балансу
    mix_stems = auto_balance_stems(mix_stems, sr)

    fade_in = min(n, int(1.5 * sr))
    fade_out = min(n, int(4.0 * sr))
    short_fi = min(n, int(0.025 * sr))
    fi_env = np.linspace(0.0, 1.0, fade_in, dtype=np.float32)[:, None]
    short_fi_env = np.linspace(0.0, 1.0, short_fi, dtype=np.float32)[:, None]
    fo_env = (np.linspace(1.0, 0.0, fade_out, dtype=np.float32) ** 1.4)[:, None]

    for key, arr in mix_stems.items():
        if key in ("ambience", "texture"):
            arr[:short_fi] *= short_fi_env
        else:
            arr[:fade_in] *= fi_env
        arr[-fade_out:] *= fo_env
        mix_stems[key] = arr.astype(np.float32)

    parts = [p for p in (scene_label, tex_label, f"vox:{vox_label}" if vox_label != "none" else "none") if p != "none"]
    return mix_stems, " + ".join(parts) if parts else "none"


def mix_and_master(
    mix_stems: dict[str, np.ndarray],
    levels: dict[str, float],
    tape_age: float,
    voiceover_mode: bool,
    sr: int,
) -> np.ndarray:
    first = next(iter(mix_stems.values()))
    mix = np.zeros_like(first, dtype=np.float32)

    for key, stem in mix_stems.items():
        g = float(np.clip(levels.get(key, 1.0), 0.0, 1.5))
        if g > 1e-4:
            mix += stem * np.float32(g)

    sos_hp = signal.butter(2, 28.0, btype="high", fs=sr, output="sos")
    mix = _sosfilt_stereo(sos_hp, mix)

    # SP-404 Bus Glue: склеивает ударные, клавиши, бас и винил в единую дышащую запись
    mix = _apply_bus_glue(mix, sr, threshold=0.14, ratio=2.4)
    mix = _clean_peak_limiter(mix, sr, ceiling=0.82)

    if tape_age > 0.05:
        drive = 1.0 + 0.24 * float(tape_age)
        mix = (np.tanh(mix * drive) / np.tanh(drive)).astype(np.float32)

    rms = _active_rms(mix, sr)
    target_rms = 0.078 if voiceover_mode else 0.135
    if rms > 1e-5:
        gain = min(2.2, target_rms / rms)
        mix *= np.float32(gain)

    return _clean_peak_limiter(mix, sr, ceiling=0.88)


def render_balanced_master(
    stems: RenderedStems,
    bp: Blueprint,
    comp: Composition,
) -> tuple[np.ndarray, str]:
    """Быстрый режим рендера для DJ: сразу собирает 1 готовый мастер-файл."""
    mix_stems, ambience_summary = prepare_mix_stems(stems, bp, comp)
    levels = bp.mix.model_dump()
    master = mix_and_master(mix_stems, levels, bp.tape_age, bp.voiceover_mode, stems.sr)
    return master, ambience_summary


def compute_waveform(audio: np.ndarray, bins: int = 320) -> list[float]:
    mono = np.mean(np.abs(audio), axis=1)
    step = max(1, len(mono) // bins)
    peaks = [float(np.max(mono[i : i + step])) for i in range(0, len(mono), step)][:bins]
    m = max(peaks) if peaks else 1.0
    if m < 1e-6:
        return [0.0] * len(peaks)
    return [round(p / m, 3) for p in peaks]


def compute_waveform_from_stems(
    mix_stems: dict[str, np.ndarray],
    levels: dict[str, float],
    bins: int = 320,
) -> list[float]:
    """Считает волну напрямую по стемам за ~15 мс (без полного прогона mix_and_master)."""
    first = next(iter(mix_stems.values()))
    n = first.shape[0]
    step = max(1, n // bins)
    stride = max(1, step // 256)
    peaks = np.zeros(bins, dtype=np.float32)

    for b in range(bins):
        s = b * step
        e = min(n, s + step)
        if s >= e:
            break
        chunk = np.zeros((len(range(s, e, stride)), 2), dtype=np.float32)
        for key, arr in mix_stems.items():
            g = float(levels.get(key, 1.0))
            if g > 1e-4:
                chunk += arr[s:e:stride] * np.float32(g)
        peaks[b] = float(np.max(np.mean(np.abs(chunk), axis=1)))

    m = float(np.max(peaks)) if len(peaks) else 1.0
    if m < 1e-6:
        return [0.0] * bins
    return [round(float(p / m), 3) for p in peaks]