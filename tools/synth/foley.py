from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from .dsp_utils import (
    SR,
    apply_micro_room,
    brown_noise,
    clear_wavs,
    norm_active_rms,
    pink_noise,
    should_generate,
    to_stereo,
)


def generate_foley(assets_root: Path, force: bool, rng: np.random.Generator) -> int:
    count = 0
    foley_root = assets_root / "foley"

    def save_cat(cat: str, entries: list[tuple[str, np.ndarray]]) -> None:
        nonlocal count
        folder = foley_root / cat
        if not should_generate(folder, force):
            return
        if force:
            clear_wavs(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for fname, wav in entries:
            sf.write(folder / fname, wav, SR, subtype="PCM_16")
            count += 1

    def mk_cassette_click(t1: float, t2: float, f_thud: float) -> np.ndarray:
        n = int(0.48 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        c1 = rng.standard_normal(n).astype(np.float32) * np.exp(-np.abs(t - t1) * 190.0)
        c2 = rng.standard_normal(n).astype(np.float32) * np.exp(-np.abs(t - t2) * 150.0) * 1.25
        th = np.sin(2 * np.pi * f_thud * t) * np.exp(-np.maximum(0.0, t - t2) * 36.0) * (t >= t2)
        sos = signal.butter(2, [220.0, 3800.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, c1 + c2).astype(np.float32) + th.astype(np.float32) * 0.35
        return norm_active_rms(apply_micro_room(to_stereo(sig, 0.4), wet=0.10), 0.105, 0.50, active_sec=0.35)

    def mk_sleeve(dur: float = 0.78) -> np.ndarray:
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float32) / SR
        env = np.maximum(0.0, np.sin(np.pi * np.clip(t / dur, 0.0, 1.0))) ** 1.4
        noise = pink_noise(n, rng) * env
        sos = signal.butter(2, [450.0, 3400.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, noise).astype(np.float32)
        return norm_active_rms(to_stereo(sig, 1.2, 0.94), 0.075, 0.38, active_sec=None)

    def mk_needle_drop() -> np.ndarray:
        n = int(1.05 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        drop = np.sin(2 * np.pi * 76.0 * t) * np.exp(-np.maximum(0.0, t - 0.09) * 20.0) * (t >= 0.09)
        hiss = pink_noise(n, rng) * np.clip((t - 0.08) / 0.14, 0.0, 1.0) * np.exp(-t * 2.1) * 0.25
        sig = (drop * 0.48 + hiss).astype(np.float32)
        return norm_active_rms(to_stereo(sig, 0.6), 0.088, 0.46, active_sec=0.5)

    def mk_cup_clink(f1: float, f2: float) -> np.ndarray:
        n = int(0.62 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        sig = (
            np.sin(2 * np.pi * f1 * t) * np.exp(-t * 17.0)
            + 0.52 * np.sin(2 * np.pi * f2 * t) * np.exp(-t * 25.0)
            + 0.20 * np.sin(2 * np.pi * (f2 * 1.48) * t) * np.exp(-t * 36.0)
        ).astype(np.float32)
        return norm_active_rms(apply_micro_room(to_stereo(sig, 1.1, 0.93), wet=0.18), 0.075, 0.40, active_sec=0.3)

    def mk_thunder(dur: float = 3.2, peak_t: float = 0.42) -> np.ndarray:
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float32) / SR
        env = np.clip(t / peak_t, 0.0, 1.0) * np.exp(-np.maximum(0.0, t - peak_t * 0.85) * 1.25)
        rumble = brown_noise(n, rng) * env * (0.72 + 0.28 * np.sin(2 * np.pi * 1.45 * t))
        sos = signal.butter(2, [42.0, 240.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, rumble).astype(np.float32)
        return norm_active_rms(to_stereo(sig, 3.8, 0.94), 0.095, 0.44, active_sec=None)

    def mk_wave_wash(dur: float = 2.8) -> np.ndarray:
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float32) / SR
        env = np.maximum(0.0, np.sin(np.pi * np.clip(t / dur, 0.0, 1.0))) ** 1.7
        wash = pink_noise(n, rng) * env
        sos = signal.butter(2, [190.0, 1850.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, wash).astype(np.float32)
        return norm_active_rms(to_stereo(sig, 2.5, 0.96), 0.078, 0.38, active_sec=None)

    def mk_bird(f_base: float, f_mod: float) -> np.ndarray:
        n = int(1.15 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        f_b = f_base + f_mod * np.sin(2 * np.pi * 4.4 * t)
        env = (np.exp(-((t - 0.26) / 0.075) ** 2) + 0.72 * np.exp(-((t - 0.64) / 0.095) ** 2)).astype(np.float32)
        sig = (np.sin(2 * np.pi * np.cumsum(f_b) / SR) * env).astype(np.float32)
        return norm_active_rms(apply_micro_room(to_stereo(sig, 2.2, 0.89), wet=0.24), 0.068, 0.34, active_sec=None)

    def mk_cicada() -> np.ndarray:
        n = int(1.8 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        env = (np.maximum(0.0, np.sin(np.pi * np.clip(t / 1.8, 0.0, 1.0))) ** 1.5) * (
            0.42 + 0.58 * (0.5 + 0.5 * np.sin(2 * np.pi * 8.5 * t))
        )
        sig = (pink_noise(n, rng) * env).astype(np.float32)
        sos = signal.butter(3, [3200.0, 5600.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, sig).astype(np.float32)
        return norm_active_rms(to_stereo(sig, 1.8, 0.92), 0.055, 0.28, active_sec=None)

    def mk_wood_pop(t1: float, t2: float) -> np.ndarray:
        n = int(0.48 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        pop = rng.standard_normal(n).astype(np.float32) * (
            np.exp(-np.abs(t - t1) * 155.0) + 0.62 * np.exp(-np.abs(t - t2) * 175.0)
        )
        sos = signal.butter(2, [520.0, 4100.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, pop).astype(np.float32)
        return norm_active_rms(apply_micro_room(to_stereo(sig, 0.9), wet=0.12), 0.095, 0.46, active_sec=0.35)

    def mk_wind_chime() -> np.ndarray:
        n = int(1.6 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        sig = np.zeros(n, dtype=np.float32)
        for off_s, f_c in ((0.05, 1174.7), (0.28, 1396.9), (0.54, 1760.0)):
            off = int(off_s * SR)
            tl = t[: n - off]
            sig[off:] += (np.sin(2 * np.pi * f_c * tl) * np.exp(-tl * 2.8) * 0.55).astype(np.float32)
        return norm_active_rms(apply_micro_room(to_stereo(sig, 1.8, 0.90), wet=0.25), 0.065, 0.34, active_sec=None)

    def mk_train_distant() -> np.ndarray:
        n = int(2.6 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        env = np.maximum(0.0, np.sin(np.pi * np.clip(t / 2.6, 0.0, 1.0))) ** 1.3
        rhythm = 0.72 + 0.28 * np.sin(2 * np.pi * 2.6 * t)
        sig = brown_noise(n, rng) * env * rhythm
        sos = signal.butter(2, [90.0, 620.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, sig).astype(np.float32)
        return norm_active_rms(to_stereo(sig, 2.8, 0.93), 0.082, 0.38, active_sec=None)

    save_cat("cassette", [
        ("deck_play_click.wav", mk_cassette_click(0.04, 0.13, 118.0)),
        ("deck_stop_latch.wav", mk_cassette_click(0.03, 0.11, 96.0)),
        ("tape_motor_whir.wav", mk_sleeve(0.65)),
        ("tape_case_close.wav", mk_cassette_click(0.05, 0.16, 142.0)),
    ])
    save_cat("vinyl", [
        ("needle_drop_warm.wav", mk_needle_drop()),
        ("record_sleeve_slide.wav", mk_sleeve(0.75)),
        ("stylus_lift_soft.wav", mk_cassette_click(0.04, 0.18, 84.0)),
        ("vinyl_leadin_hiss.wav", mk_sleeve(0.95)),
    ])
    save_cat("cafe", [
        ("cup_clink_ceramic.wav", mk_cup_clink(1720.0, 3180.0)),
        ("spoon_stir_soft.wav", mk_cup_clink(2180.0, 3840.0)),
        ("page_turn_cafe.wav", mk_sleeve(0.70)),
        ("book_page_flip.wav", mk_sleeve(0.58)),
    ])
    save_cat("rain", [
        ("distant_thunder_low.wav", mk_thunder(3.2, 0.42)),
        ("distant_thunder_soft.wav", mk_thunder(2.8, 0.55)),
        ("window_drop_tap.wav", mk_cup_clink(980.0, 1850.0)),
        ("gutter_water_drip.wav", mk_cup_clink(1180.0, 2120.0)),
    ])
    save_cat("fire", [
        ("wood_pop_hearth.wav", mk_wood_pop(0.08, 0.21)),
        ("ember_spark_snap.wav", mk_wood_pop(0.05, 0.16)),
        ("log_settle_soft.wav", mk_wood_pop(0.10, 0.28)),
    ])
    save_cat("forest", [
        ("soft_bird_morning.wav", mk_bird(2350.0, 360.0)),
        ("distant_dove_call.wav", mk_bird(1680.0, 180.0)),
        ("evening_cicada.wav", mk_cicada()),
        ("bamboo_wind_chime.wav", mk_wind_chime()),
    ])
    save_cat("city", [
        ("distant_train_hum.wav", mk_train_distant()),
        ("subway_air_whoosh.wav", mk_wave_wash(2.2)),
        ("night_wind_chime.wav", mk_wind_chime()),
        ("crosswalk_soft_tap.wav", mk_cup_clink(1520.0, 2650.0)),
    ])
    save_cat("sea", [
        ("soft_wave_wash.wav", mk_wave_wash(2.9)),
        ("harbor_ripple.wav", mk_wave_wash(2.1)),
        ("distant_gull_soft.wav", mk_bird(1920.0, 290.0)),
    ])

    print(f"  [foley] готово: {count} one-shot деталей")
    return count
