from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from .dsp_utils import (
    SR,
    clear_wavs,
    make_seamless_loop,
    norm_active_rms,
    pink_noise,
    should_generate,
)


def generate_ambience(assets_root: Path, force: bool, rng: np.random.Generator) -> int:
    count = 0
    amb_root = assets_root / "ambience"
    loop_sec = 16.0
    raw_n = int((loop_sec + 3.5) * SR)
    t = np.arange(raw_n, dtype=np.float32) / SR

    def stereo_band_pink(lo: float, hi: float, rms: float) -> np.ndarray:
        left = pink_noise(raw_n, rng)
        right = pink_noise(raw_n, rng)
        sos = signal.butter(2, [lo, hi], btype="band", fs=SR, output="sos")
        st = np.stack([signal.sosfilt(sos, left), signal.sosfilt(sos, right)], axis=1).astype(np.float32)
        return norm_active_rms(st, rms, 0.42, active_sec=None)

    def add_micro_droplets(
        st: np.ndarray,
        n_drops: int,
        f_range: tuple[float, float],
        amp_range: tuple[float, float],
    ) -> np.ndarray:
        out = st.copy()
        for _ in range(n_drops):
            idx = int(rng.integers(0, raw_n - 900))
            plen = int(rng.integers(140, 520))
            tp = np.arange(plen, dtype=np.float32) / SR
            f_d = float(rng.uniform(*f_range))
            drop = (
                np.sin(2.0 * np.pi * (f_d + 450.0 * tp * 6.0) * tp) * 0.45
                + rng.standard_normal(plen).astype(np.float32) * 0.55
            ) * np.exp(-tp * float(rng.uniform(45.0, 110.0))) * float(rng.uniform(*amp_range))
            ch = int(rng.integers(0, 2))
            out[idx : idx + plen, ch] += drop
            out[idx : idx + plen, 1 - ch] += drop * 0.32
        return out

    amb_recipes: dict[str, list[tuple[str, Callable[[], np.ndarray]]]] = {
        "rain": [
            ("rain_window_soft.wav", lambda: add_micro_droplets(stereo_band_pink(260, 2100, 0.032) * (0.88 + 0.12 * np.sin(2 * np.pi * 0.13 * t))[:, None], 160, (900, 2200), (0.008, 0.024))),
            ("rain_porch_steady.wav", lambda: add_micro_droplets(stereo_band_pink(220, 2600, 0.036) * (0.85 + 0.15 * np.sin(2 * np.pi * 0.09 * t))[:, None], 260, (700, 1900), (0.010, 0.030))),
            ("rain_night_distant.wav", lambda: stereo_band_pink(200, 1550, 0.030) * (0.82 + 0.18 * np.sin(2 * np.pi * 0.11 * t))[:, None]),
        ],
        "cafe": [
            ("cafe_warm_murmur.wav", lambda: stereo_band_pink(220, 1750, 0.030) * (0.78 + 0.22 * np.sin(2 * np.pi * 0.21 * t) * np.cos(2 * np.pi * 0.08 * t))[:, None]),
            ("cafe_evening_quiet.wav", lambda: add_micro_droplets(stereo_band_pink(240, 1600, 0.026), 28, (1400, 2600), (0.006, 0.016))),
            ("cafe_rainy_glass.wav", lambda: stereo_band_pink(240, 1950, 0.031) * (0.84 + 0.16 * np.sin(2 * np.pi * 0.16 * t))[:, None]),
        ],
        "forest": [
            ("forest_breeze_leaves.wav", lambda: stereo_band_pink(320, 2900, 0.028) * (0.65 + 0.35 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.14 * t)))[:, None]),
            ("forest_dusk_calm.wav", lambda: stereo_band_pink(260, 2200, 0.026) * (0.76 + 0.24 * np.sin(2 * np.pi * 0.11 * t))[:, None]),
            ("forest_pine_wind.wav", lambda: stereo_band_pink(220, 1850, 0.028) * (0.62 + 0.38 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.09 * t)))[:, None]),
        ],
        "city": [
            ("city_night_hum.wav", lambda: stereo_band_pink(140, 1350, 0.030) * (0.84 + 0.16 * np.sin(2 * np.pi * 0.08 * t))[:, None]),
            ("city_tokyo_drizzle.wav", lambda: add_micro_droplets(stereo_band_pink(180, 1700, 0.030), 90, (800, 1800), (0.006, 0.018))),
            ("city_distant_avenue.wav", lambda: stereo_band_pink(150, 1450, 0.028) * (0.76 + 0.24 * np.sin(2 * np.pi * 0.12 * t))[:, None]),
        ],
        "sea": [
            ("sea_slow_surf.wav", lambda: stereo_band_pink(180, 1850, 0.034) * (0.38 + 0.62 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.125 * t)) ** 1.4)[:, None]),
            ("sea_night_tide.wav", lambda: stereo_band_pink(160, 1500, 0.030) * (0.45 + 0.55 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.10 * t + 0.8)))[:, None]),
            ("sea_harbor_air.wav", lambda: stereo_band_pink(210, 1700, 0.028) * (0.58 + 0.42 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.15 * t)))[:, None]),
        ],
        "wind": [
            ("wind_window_draft.wav", lambda: stereo_band_pink(190, 1350, 0.028) * (0.52 + 0.48 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.11 * t)))[:, None]),
            ("wind_autumn_trees.wav", lambda: stereo_band_pink(240, 1750, 0.028) * (0.58 + 0.42 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.14 * t)))[:, None]),
            ("wind_rooftop_night.wav", lambda: stereo_band_pink(165, 1150, 0.027) * (0.60 + 0.40 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.09 * t)))[:, None]),
        ],
        "fire": [
            ("fire_hearth_warm.wav", lambda: add_micro_droplets(stereo_band_pink(160, 1300, 0.028), 85, (1400, 3800), (0.015, 0.045))),
            ("fire_embers_soft.wav", lambda: add_micro_droplets(stereo_band_pink(180, 1150, 0.024), 55, (1600, 4000), (0.012, 0.036))),
            ("fire_cabin_crackles.wav", lambda: add_micro_droplets(stereo_band_pink(170, 1450, 0.030), 120, (1200, 3600), (0.018, 0.052))),
        ],
        "vinyl": [
            ("vinyl_dust_warm.wav", lambda: add_micro_droplets(stereo_band_pink(260, 4800, 0.018), 110, (2200, 5200), (0.008, 0.028))),
            ("vinyl_crate_old.wav", lambda: add_micro_droplets(stereo_band_pink(240, 5400, 0.022), 170, (2000, 5600), (0.010, 0.036))),
            ("vinyl_tape_hiss.wav", lambda: add_micro_droplets(stereo_band_pink(320, 4200, 0.016), 55, (2400, 4800), (0.005, 0.018))),
        ],
    }

    for cat, items in amb_recipes.items():
        folder = amb_root / cat
        if not should_generate(folder, force):
            continue
        if force:
            clear_wavs(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for fname, builder in items:
            raw = builder()
            loop = make_seamless_loop(raw, loop_sec=loop_sec, xfade_sec=3.0)
            rms_tgt = 0.034 if cat == "vinyl" else 0.030
            loop = norm_active_rms(loop, rms_tgt, max_peak=0.38, active_sec=None)
            sf.write(folder / fname, loop, SR, subtype="PCM_16")
            count += 1

    print(f"  [ambience] готово: {count} бесшовных стерео-лупов")
    return count
