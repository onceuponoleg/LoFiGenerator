from __future__ import annotations

import numpy as np
from scipy import signal

from ..composer import Composition
from ..renderer import RenderedStems
from ..schema import Blueprint
from .ambience import _build_scene_ambience, _build_texture, _build_vox
from .dsp import (
    _active_rms,
    _apply_bus_glue,
    _apply_dynamic_depth_filter,
    _apply_sidechain,
    _apply_stereo_reverb,
    _apply_tape_chorus,
    _apply_tape_wow_flutter,
    _apply_voiceover_pocket,
    _clean_peak_limiter,
    _enhance_deep_bass,
    _low_shelf_sos,
    _sosfilt_stereo,
    _stem_active_rms,
)
from .transitions import _apply_mute_drops, _apply_reverse_swells, _apply_tape_stops

STEM_BALANCE_TARGETS: dict[str, dict[str, float]] = {
    "harmony":  {"target": 0.090, "pct": 70.0, "min_g": 0.30, "max_g": 2.40, "ceil": 0.62},
    "drums":    {"target": 0.096, "pct": 75.0, "min_g": 0.30, "max_g": 2.40, "ceil": 0.68},
    "bass":     {"target": 0.148, "pct": 70.0, "min_g": 0.45, "max_g": 3.20, "ceil": 0.78},
    "lead":     {"target": 0.070, "pct": 75.0, "min_g": 0.30, "max_g": 2.40, "ceil": 0.56},
    "ambience": {"target": 0.026, "pct": 75.0, "min_g": 0.25, "max_g": 2.00, "ceil": 0.54},
    "texture":  {"target": 0.015, "pct": 65.0, "min_g": 0.20, "max_g": 1.60, "ceil": 0.30},
    "vox":      {"target": 0.056, "pct": 80.0, "min_g": 0.35, "max_g": 2.20, "ceil": 0.46},
}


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
