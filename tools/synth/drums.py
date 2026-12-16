from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from .dsp_utils import (
    SR,
    apply_fades,
    apply_micro_room,
    clear_wavs,
    norm_active_rms,
    should_generate,
    to_stereo,
    tube_saturate,
    vintage_crush,
)


def _synth_kick(
    rng: np.random.Generator,
    f0: float,
    punch_hz: float,
    punch_rate: float,
    body_decay: float,
    click_gain: float,
    click_band: tuple[float, float],
    lpf_hz: float,
    drive: float = 1.45,
    dur: float = 0.40,
    room: float = 0.08,
    sub_mode_gain: float = 0.14,
    crush: tuple[float, float] | None = None,
) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    f_inst = f0 + punch_hz * np.exp(-t * punch_rate) + 22.0 * np.exp(-t * 115.0)
    ph = (2.0 * np.pi * np.cumsum(f_inst, dtype=np.float64) / SR).astype(np.float32)
    body = np.sin(ph) * np.exp(-t * body_decay)
    shell = np.sin(1.59 * ph + 0.4) * np.exp(-t * (body_decay * 2.8)) * sub_mode_gain

    beater_raw = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 165.0)
    sos_b = signal.butter(2, [click_band[0], click_band[1]], btype="band", fs=SR, output="sos")
    beater = signal.sosfilt(sos_b, beater_raw).astype(np.float32) * click_gain

    sig = body + shell + beater
    sos_lp = signal.butter(2, lpf_hz, btype="low", fs=SR, output="sos")
    sig = signal.sosfilt(sos_lp, sig).astype(np.float32)
    sig = tube_saturate(sig, drive=drive, bias=0.10)

    if crush is not None:
        sig = vintage_crush(sig, down_sr=crush[0], bits=crush[1], interp_mode="linear", lpf_hz=lpf_hz, rng=rng)

    sig = apply_fades(sig, attack_ms=1.2, release_ms=35.0)
    st = apply_micro_room(to_stereo(sig, spread_ms=0.25, gain_r=0.99), wet=room, size=0.8, damp_hz=1800.0)
    return norm_active_rms(st, target_rms=0.195, max_peak=0.78, active_sec=0.16)


def _synth_chip_kick(rng: np.random.Generator, variant: int) -> np.ndarray:
    dur = 0.28
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    if variant == 0:
        f_inst = 46.0 + 135.0 * np.exp(-t * 52.0)
        ph = np.cumsum(f_inst, dtype=np.float64) / SR
        tri = (2.0 * np.abs(2.0 * (ph % 1.0) - 1.0) - 1.0).astype(np.float32)
        sig = tri * np.exp(-t * 11.5)
        sig = vintage_crush(sig, down_sr=22050.0, bits=4.5, interp_mode="hold", lpf_hz=2400.0, rng=rng)
    elif variant == 1:
        f_inst = 52.0 + 165.0 * np.exp(-t * 62.0)
        ph = (2.0 * np.pi * np.cumsum(f_inst, dtype=np.float64) / SR).astype(np.float32)
        sig = np.tanh(np.sin(ph) * 2.2) * np.exp(-t * 12.5)
        click = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 220.0) * 0.25
        sig = vintage_crush(sig + click, down_sr=16000.0, bits=5.5, interp_mode="linear", lpf_hz=2800.0, rng=rng)
    elif variant == 2:
        f_inst = 48.0 + 105.0 * np.exp(-t * 44.0)
        ph = (2.0 * np.pi * np.cumsum(f_inst, dtype=np.float64) / SR).astype(np.float32)
        sig = (np.sin(ph) + 0.25 * np.sin(2.0 * ph) * np.exp(-t * 28.0)) * np.exp(-t * 10.0)
        sig = vintage_crush(sig, down_sr=14000.0, bits=8.0, interp_mode="linear", lpf_hz=2100.0, rng=rng)
    else:
        f_inst = 44.0 + 125.0 * np.exp(-t * 48.0)
        ph = (2.0 * np.pi * np.cumsum(f_inst, dtype=np.float64) / SR).astype(np.float32)
        sig = tube_saturate(np.sin(ph) * np.exp(-t * 9.5), drive=1.8)
        sig = vintage_crush(sig, down_sr=18000.0, bits=7.0, interp_mode="linear", lpf_hz=2600.0, rng=rng)

    sig = apply_fades(sig, attack_ms=1.0, release_ms=25.0)
    st = apply_micro_room(to_stereo(sig, spread_ms=0.15), wet=0.06, size=0.6, damp_hz=1800.0)
    return norm_active_rms(st, target_rms=0.195, max_peak=0.78, active_sec=0.14)


def _synth_snare(
    rng: np.random.Generator,
    f0: float,
    body_gain: float,
    wire_gain: float,
    decay: float,
    wire_band: tuple[float, float],
    dur: float = 0.30,
    towel_damp: float = 0.0,
    rim_mode: bool = False,
    clap_layers: int = 0,
    room: float = 0.14,
    crush: tuple[float, float] | None = None,
) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR

    f_sweep = f0 + (48.0 if not rim_mode else 25.0) * np.exp(-t * 58.0)
    ph1 = (2.0 * np.pi * np.cumsum(f_sweep, dtype=np.float64) / SR).astype(np.float32)
    d_body = decay * (1.35 + 0.8 * towel_damp)
    mem = (
        1.00 * np.sin(ph1) * np.exp(-t * d_body)
        + 0.42 * np.sin(1.593 * ph1 + 0.7) * np.exp(-t * (d_body * 1.45))
        + 0.22 * np.sin(2.136 * ph1 + 1.3) * np.exp(-t * (d_body * 2.1))
        + 0.12 * np.sin(2.296 * ph1 + 2.1) * np.exp(-t * (d_body * 2.7))
    )
    if rim_mode:
        mem += (
            0.55 * np.sin(2.0 * np.pi * (f0 * 2.45) * t) * np.exp(-t * 38.0)
            + 0.32 * np.sin(2.0 * np.pi * (f0 * 4.12) * t) * np.exp(-t * 58.0)
        )

    wires_raw = rng.standard_normal(n).astype(np.float32)
    sos_w = signal.butter(2, [wire_band[0], wire_band[1]], btype="band", fs=SR, output="sos")
    wire_env = np.exp(-t * (decay * (1.0 + 0.5 * towel_damp)))
    wires = signal.sosfilt(sos_w, wires_raw).astype(np.float32) * wire_env
    lag = int(0.0025 * SR)
    wires = np.concatenate([np.zeros(lag, dtype=np.float32), wires[:-lag]])

    stick = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 280.0) * 0.32
    sos_st = signal.butter(2, [1400.0, 6200.0], btype="band", fs=SR, output="sos")
    stick = signal.sosfilt(sos_st, stick).astype(np.float32)

    sig = body_gain * mem + wire_gain * wires + stick

    if clap_layers > 0:
        clap = np.zeros(n, dtype=np.float32)
        for k in range(clap_layers):
            off = int((0.008 * k + float(rng.uniform(0.0, 0.004))) * SR)
            if off < n:
                burst = rng.standard_normal(n - off).astype(np.float32) * np.exp(
                    -t[: n - off] * (48.0 if k < clap_layers - 1 else 16.0)
                )
                clap[off:] += burst * (0.45 if k < clap_layers - 1 else 0.95)
        sos_cl = signal.butter(2, [850.0, 4200.0], btype="band", fs=SR, output="sos")
        sig += signal.sosfilt(sos_cl, clap).astype(np.float32) * 0.48

    if towel_damp > 0.05:
        cut = 4200.0 - 1800.0 * towel_damp
        sos_t = signal.butter(2, cut, btype="low", fs=SR, output="sos")
        sig = signal.sosfilt(sos_t, sig).astype(np.float32)

    sig = tube_saturate(sig, drive=1.32, bias=0.12)
    if crush is not None:
        sig = vintage_crush(sig, down_sr=crush[0], bits=crush[1], interp_mode="linear", lpf_hz=4800.0, rng=rng)

    sig = apply_fades(sig, attack_ms=1.0, release_ms=30.0)
    st = apply_micro_room(to_stereo(sig, spread_ms=0.45, gain_r=0.96), wet=room, size=1.0, damp_hz=3200.0)
    return norm_active_rms(st, target_rms=0.130, max_peak=0.64, active_sec=0.15)


def _synth_chip_snare(rng: np.random.Generator, variant: int) -> np.ndarray:
    dur = 0.22
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    step = [6, 9, 5, 7][variant % 4]
    raw_steps = rng.choice([-1.0, 1.0], size=(n // step) + 2).astype(np.float32)
    lfsr = np.repeat(raw_steps, step)[:n]

    if variant == 0:
        tone = np.sin(2.0 * np.pi * (190.0 + 70.0 * np.exp(-t * 60.0)) * t) * np.exp(-t * 28.0)
        sig = 0.45 * tone + 0.55 * lfsr * np.exp(-t * 19.0)
        sos = signal.butter(2, [380.0, 4600.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, sig).astype(np.float32)
    elif variant == 1:
        sig = lfsr * np.exp(-t * 26.0)
        sos = signal.butter(2, [650.0, 4200.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, sig).astype(np.float32)
    elif variant == 2:
        tone = np.sin(2.0 * np.pi * 175.0 * t) * np.exp(-t * 20.0)
        sig = 0.50 * tone + 0.55 * lfsr * np.exp(-t * 16.0)
        sig = vintage_crush(sig, down_sr=14000.0, bits=7.0, interp_mode="linear", lpf_hz=3600.0, rng=rng)
    else:
        sig = np.zeros(n, dtype=np.float32)
        for k, off_s in enumerate((0.0, 0.011, 0.022)):
            off = int(off_s * SR)
            dec = 55.0 if k < 2 else 18.0
            sig[off:] += lfsr[: n - off] * np.exp(-t[: n - off] * dec) * (0.55 if k < 2 else 1.0)
        sos = signal.butter(2, [700.0, 4400.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, sig).astype(np.float32)

    sig = apply_fades(sig, attack_ms=1.0, release_ms=22.0)
    st = apply_micro_room(to_stereo(sig, spread_ms=0.35, gain_r=0.97), wet=0.08, size=0.7, damp_hz=2800.0)
    return norm_active_rms(st, target_rms=0.125, max_peak=0.62, active_sec=0.12)


def _synth_hat(
    rng: np.random.Generator,
    base_f: float,
    decay: float,
    band: tuple[float, float],
    metal_mix: float = 0.55,
    shaker_attack_ms: float = 1.0,
    dur: float = 0.14,
    room: float = 0.08,
    crush: tuple[float, float] | None = None,
) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    ratios = (1.0, 1.342, 1.231, 1.653, 1.952, 2.152)
    metal = np.zeros(n, dtype=np.float32)
    for r in ratios:
        f = base_f * r
        ph0 = float(rng.uniform(0.0, 2.0 * np.pi))
        metal += np.tanh(np.sin(2.0 * np.pi * f * t + ph0) * 1.8)
    metal /= float(len(ratios))

    air = rng.standard_normal(n).astype(np.float32)
    raw = metal_mix * metal + (1.0 - metal_mix * 0.5) * air
    sos = signal.butter(3, [band[0], band[1]], btype="band", fs=SR, output="sos")
    sig = signal.sosfilt(sos, raw).astype(np.float32) * np.exp(-t * decay)

    if crush is not None:
        sig = vintage_crush(sig, down_sr=crush[0], bits=crush[1], interp_mode="linear", lpf_hz=band[1], rng=rng)

    sig = apply_fades(sig, attack_ms=shaker_attack_ms, release_ms=18.0)
    st = apply_micro_room(to_stereo(sig, spread_ms=0.5, gain_r=1.06), wet=room, size=0.7, damp_hz=4500.0)
    return norm_active_rms(st, target_rms=0.056, max_peak=0.32, active_sec=0.09)


def _synth_chip_hat(rng: np.random.Generator, variant: int) -> np.ndarray:
    dur = 0.09
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    step = [3, 4, 2, 5][variant % 4]
    lfsr = np.repeat(rng.choice([-1.0, 1.0], size=(n // step) + 2).astype(np.float32), step)[:n]
    dec = [68.0, 52.0, 38.0, 32.0][variant % 4]
    env = np.exp(-t * dec)
    if variant == 3:
        att = int(0.010 * SR)
        env[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    sig = lfsr * env
    sos = signal.butter(2, [3400.0, 7400.0], btype="band", fs=SR, output="sos")
    sig = signal.sosfilt(sos, sig).astype(np.float32)
    sig = apply_fades(sig, attack_ms=1.0, release_ms=12.0)
    return norm_active_rms(to_stereo(sig, spread_ms=0.4, gain_r=1.05), target_rms=0.052, max_peak=0.30, active_sec=0.07)


def _synth_perc(rng: np.random.Generator, kind: str) -> np.ndarray:
    dur = 0.18
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR

    if kind == "wood_clave":
        sig = (
            np.sin(2 * np.pi * 740.0 * t) * np.exp(-t * 36.0)
            + 0.45 * np.sin(2 * np.pi * 1980.0 * t) * np.exp(-t * 58.0)
            + 0.20 * np.sin(2 * np.pi * 3420.0 * t) * np.exp(-t * 85.0)
        )
    elif kind == "bongo_low":
        f = 195.0 + 55.0 * np.exp(-t * 48.0)
        ph = 2 * np.pi * np.cumsum(f) / SR
        sig = np.sin(ph) * np.exp(-t * 18.0) + 0.35 * np.sin(1.59 * ph) * np.exp(-t * 34.0)
        sig += rng.standard_normal(n).astype(np.float32) * np.exp(-t * 160.0) * 0.14
    elif kind == "bongo_high":
        f = 315.0 + 75.0 * np.exp(-t * 56.0)
        ph = 2 * np.pi * np.cumsum(f) / SR
        sig = np.sin(ph) * np.exp(-t * 22.0) + 0.30 * np.sin(1.59 * ph) * np.exp(-t * 42.0)
        sig += rng.standard_normal(n).astype(np.float32) * np.exp(-t * 180.0) * 0.16
    elif kind == "finger_snap":
        sig = np.zeros(n, dtype=np.float32)
        for off_s, amp in ((0.0, 0.35), (0.007, 1.0), (0.015, 0.42)):
            off = int(off_s * SR)
            tl = t[: n - off]
            burst = (
                rng.standard_normal(n - off).astype(np.float32) * np.exp(-tl * 135.0)
                + 0.65 * np.sin(2 * np.pi * 1680.0 * tl) * np.exp(-tl * 75.0)
            )
            sig[off:] += burst * amp
        sos = signal.butter(2, [750.0, 5200.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, sig).astype(np.float32)
    elif kind == "pencil_desk":
        sig = (
            0.7 * np.sin(2 * np.pi * 540.0 * t) * np.exp(-t * 48.0)
            + 0.55 * np.sin(2 * np.pi * 1360.0 * t) * np.exp(-t * 72.0)
            + 0.30 * rng.standard_normal(n).astype(np.float32) * np.exp(-t * 190.0)
        )
        sos = signal.butter(2, [300.0, 4800.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, sig).astype(np.float32)
    elif kind == "muted_cowbell":
        sig = (
            np.sin(2 * np.pi * 545.0 * t) * np.exp(-t * 22.0)
            + 0.85 * np.sin(2 * np.pi * 815.0 * t) * np.exp(-t * 26.0)
        )
        sig = tube_saturate(sig, drive=1.5)
        sos = signal.butter(2, [380.0, 3200.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, sig).astype(np.float32)
    elif kind == "mug_rim":
        sig = (
            np.sin(2 * np.pi * 1420.0 * t) * np.exp(-t * 26.0)
            + 0.5 * np.sin(2 * np.pi * 2790.0 * t) * np.exp(-t * 38.0)
        )
    elif kind == "woodblock_warm":
        sig = (
            np.sin(2 * np.pi * 620.0 * t) * np.exp(-t * 42.0)
            + 0.35 * np.sin(2 * np.pi * 1580.0 * t) * np.exp(-t * 68.0)
        )
    elif kind == "brush_rim_click":
        sig = (
            0.6 * np.sin(2 * np.pi * 920.0 * t) * np.exp(-t * 58.0)
            + 0.5 * rng.standard_normal(n).astype(np.float32) * np.exp(-t * 95.0)
        )
        sos = signal.butter(2, [550.0, 4400.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, sig).astype(np.float32)
    elif kind == "cassette_tick":
        sig = (
            rng.standard_normal(n).astype(np.float32) * np.exp(-t * 165.0)
            + 0.45 * np.sin(2 * np.pi * 410.0 * t) * np.exp(-t * 62.0)
        )
        sos = signal.butter(2, [300.0, 3900.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, sig).astype(np.float32)
    elif kind == "chip_gb_blip":
        f = 880.0 * (2.0 ** (-t * 14.0))
        ph = 2 * np.pi * np.cumsum(f) / SR
        sig = np.where(np.sin(ph) >= 0, 1.0, -1.0).astype(np.float32) * np.exp(-t * 36.0)
        sig = vintage_crush(sig, down_sr=16000.0, bits=5.0, interp_mode="linear", lpf_hz=3400.0, rng=rng)
    elif kind == "chip_soft_coin":
        sig = (
            np.sin(2 * np.pi * 987.8 * t) * (t < 0.045) * np.exp(-t * 22.0)
            + np.sin(2 * np.pi * 1318.5 * t) * (t >= 0.045) * np.exp(-(t - 0.045) * 26.0)
        ).astype(np.float32)
        sig = vintage_crush(sig, down_sr=18000.0, bits=6.0, interp_mode="linear", lpf_hz=3600.0, rng=rng)
    elif kind == "chip_tri_bongo":
        f = 280.0 + 110.0 * np.exp(-t * 58.0)
        ph = np.cumsum(f) / SR
        tri = (2.0 * np.abs(2.0 * (ph % 1.0) - 1.0) - 1.0).astype(np.float32)
        sig = vintage_crush(tri * np.exp(-t * 24.0), down_sr=18000.0, bits=5.0, interp_mode="hold", lpf_hz=2800.0, rng=rng)
    else:
        f = 690.0 * np.exp(-t * 6.0)
        ph = 2 * np.pi * np.cumsum(f) / SR
        sig = np.tanh(np.sin(ph) * 2.5) * np.exp(-t * 48.0)
        sig = vintage_crush(sig, down_sr=16000.0, bits=6.0, interp_mode="linear", lpf_hz=3200.0, rng=rng)

    sig = apply_fades(sig.astype(np.float32), attack_ms=1.0, release_ms=20.0)
    st = apply_micro_room(to_stereo(sig, spread_ms=0.65, gain_r=0.92), wet=0.11, size=0.85, damp_hz=3400.0)
    return norm_active_rms(st, target_rms=0.078, max_peak=0.42, active_sec=0.10)


def generate_drums(assets_root: Path, force: bool, rng: np.random.Generator) -> int:
    count = 0
    drums_root = assets_root / "drums"

    k_dir = drums_root / "kick"
    if should_generate(k_dir, force):
        if force:
            clear_wavs(k_dir)
        k_dir.mkdir(parents=True, exist_ok=True)
        kick_recipes = [
            ("kick_felt_beater.wav", dict(f0=48.0, punch_hz=85.0, punch_rate=42.0, body_decay=9.8, click_gain=0.22, click_band=(260, 1400), lpf_hz=1400, drive=1.30, room=0.12)),
            ("kick_dusty_boombap.wav", dict(f0=44.0, punch_hz=122.0, punch_rate=38.0, body_decay=8.4, click_gain=0.34, click_band=(400, 2400), lpf_hz=2100, drive=1.65, room=0.10, crush=(22050, 11))),
            ("kick_sp404_warm.wav", dict(f0=46.0, punch_hz=104.0, punch_rate=44.0, body_decay=9.2, click_gain=0.28, click_band=(320, 1800), lpf_hz=1650, drive=1.75, room=0.07, crush=(18000, 10))),
            ("kick_pillow_muted.wav", dict(f0=52.0, punch_hz=64.0, punch_rate=52.0, body_decay=12.5, click_gain=0.18, click_band=(180, 950), lpf_hz=920, drive=1.20, room=0.09)),
            ("kick_jazz_room.wav", dict(f0=55.0, punch_hz=72.0, punch_rate=46.0, body_decay=10.5, click_gain=0.26, click_band=(300, 1900), lpf_hz=1850, drive=1.25, room=0.18, sub_mode_gain=0.22)),
            ("kick_mpc_punch.wav", dict(f0=45.0, punch_hz=135.0, punch_rate=46.0, body_decay=9.0, click_gain=0.38, click_band=(500, 2800), lpf_hz=2400, drive=1.60, room=0.08, crush=(24000, 12))),
            ("kick_tape_soft.wav", dict(f0=50.0, punch_hz=78.0, punch_rate=40.0, body_decay=10.8, click_gain=0.20, click_band=(220, 1200), lpf_hz=1150, drive=1.40, room=0.11)),
            ("kick_deep_night.wav", dict(f0=42.0, punch_hz=92.0, punch_rate=34.0, body_decay=7.2, click_gain=0.20, click_band=(280, 1300), lpf_hz=1250, drive=1.35, room=0.08)),
            ("kick_vinyl_crunch.wav", dict(f0=49.0, punch_hz=110.0, punch_rate=42.0, body_decay=9.4, click_gain=0.32, click_band=(450, 2600), lpf_hz=1950, drive=1.80, room=0.09, crush=(16000, 9.5))),
            ("kick_dry_vintage.wav", dict(f0=53.0, punch_hz=88.0, punch_rate=50.0, body_decay=11.8, click_gain=0.30, click_band=(350, 2100), lpf_hz=1750, drive=1.38, room=0.05)),
        ]
        for fname, kw in kick_recipes:
            sf.write(k_dir / fname, _synth_kick(rng, **kw), SR, subtype="PCM_16")
            count += 1
        for idx, fname in enumerate([
            "chip_kick_nes_tri.wav",
            "chip_kick_gb_punch.wav",
            "chip_kick_snes_muffled.wav",
            "chip_kick_12bit_arcade.wav",
        ]):
            sf.write(k_dir / fname, _synth_chip_kick(rng, idx), SR, subtype="PCM_16")
            count += 1

    s_dir = drums_root / "snare"
    if should_generate(s_dir, force):
        if force:
            clear_wavs(s_dir)
        s_dir.mkdir(parents=True, exist_ok=True)
        snare_recipes = [
            ("snare_teatowel_dead.wav", dict(f0=168.0, body_gain=0.68, wire_gain=0.44, decay=18.5, wire_band=(550, 2900), towel_damp=0.85, room=0.12)),
            ("snare_dusty_boombap.wav", dict(f0=188.0, body_gain=0.58, wire_gain=0.68, decay=13.5, wire_band=(700, 4400), room=0.14, crush=(22050, 11))),
            ("snare_maple_rimshot.wav", dict(f0=310.0, body_gain=0.62, wire_gain=0.32, decay=24.0, wire_band=(850, 3900), rim_mode=True, room=0.13)),
            ("snare_cross_stick.wav", dict(f0=380.0, body_gain=0.72, wire_gain=0.14, decay=34.0, wire_band=(900, 3400), rim_mode=True, room=0.15)),
            ("snare_jazz_brush.wav", dict(f0=176.0, body_gain=0.32, wire_gain=0.82, decay=11.0, wire_band=(950, 4800), towel_damp=0.35, room=0.18)),
            ("snare_layered_clap.wav", dict(f0=195.0, body_gain=0.44, wire_gain=0.40, decay=16.0, wire_band=(800, 4100), clap_layers=3, room=0.15)),
            ("snare_sp1200_crunch.wav", dict(f0=182.0, body_gain=0.56, wire_gain=0.72, decay=14.8, wire_band=(750, 4500), room=0.10, crush=(15000, 9.5))),
            ("snare_ludwig_warm.wav", dict(f0=172.0, body_gain=0.62, wire_gain=0.60, decay=13.2, wire_band=(650, 4200), room=0.19)),
            ("snare_pillow_soft.wav", dict(f0=162.0, body_gain=0.64, wire_gain=0.48, decay=17.0, wire_band=(550, 2700), towel_damp=0.70, room=0.13)),
            ("snare_vinyl_snap.wav", dict(f0=212.0, body_gain=0.48, wire_gain=0.62, decay=19.5, wire_band=(900, 4300), clap_layers=2, room=0.11, crush=(19000, 10))),
        ]
        for fname, kw in snare_recipes:
            sf.write(s_dir / fname, _synth_snare(rng, **kw), SR, subtype="PCM_16")
            count += 1
        for idx, fname in enumerate([
            "chip_snare_nes_lfsr.wav",
            "chip_snare_gb_snap.wav",
            "chip_snare_snes_lofi.wav",
            "chip_snare_8bit_clap.wav",
        ]):
            sf.write(s_dir / fname, _synth_chip_snare(rng, idx), SR, subtype="PCM_16")
            count += 1

    h_dir = drums_root / "hat"
    if should_generate(h_dir, force):
        if force:
            clear_wavs(h_dir)
        h_dir.mkdir(parents=True, exist_ok=True)
        hat_recipes = [
            ("hat_bronze_closed.wav", dict(base_f=340.0, decay=52.0, band=(4200, 8400), metal_mix=0.62)),
            ("hat_felt_muted.wav", dict(base_f=310.0, decay=44.0, band=(3200, 6600), metal_mix=0.45)),
            ("hat_jazz_chick.wav", dict(base_f=380.0, decay=58.0, band=(4500, 8600), metal_mix=0.70)),
            ("hat_loose_wash.wav", dict(base_f=330.0, decay=24.0, band=(3800, 7800), metal_mix=0.58, dur=0.18)),
            ("hat_dusty_12bit.wav", dict(base_f=350.0, decay=48.0, band=(3800, 7400), metal_mix=0.55, crush=(18000, 10))),
            ("hat_sand_shaker.wav", dict(base_f=420.0, decay=26.0, band=(3000, 7200), metal_mix=0.12, shaker_attack_ms=13.0, dur=0.15)),
            ("hat_bamboo_shaker.wav", dict(base_f=390.0, decay=32.0, band=(2600, 6400), metal_mix=0.15, shaker_attack_ms=10.0, dur=0.14)),
            ("hat_brush_sweep.wav", dict(base_f=360.0, decay=22.0, band=(2800, 6800), metal_mix=0.18, shaker_attack_ms=16.0, dur=0.17)),
            ("hat_dark_ride_tip.wav", dict(base_f=295.0, decay=28.0, band=(3400, 7100), metal_mix=0.74, dur=0.18)),
            ("hat_vinyl_micro.wav", dict(base_f=410.0, decay=64.0, band=(4000, 7600), metal_mix=0.48, crush=(16000, 9.5))),
        ]
        for fname, kw in hat_recipes:
            sf.write(h_dir / fname, _synth_hat(rng, **kw), SR, subtype="PCM_16")
            count += 1
        for idx, fname in enumerate([
            "chip_hat_gb_tick.wav",
            "chip_hat_nes_chick.wav",
            "chip_hat_snes_metal.wav",
            "chip_hat_8bit_shaker.wav",
        ]):
            sf.write(h_dir / fname, _synth_chip_hat(rng, idx), SR, subtype="PCM_16")
            count += 1

    p_dir = drums_root / "perc"
    if should_generate(p_dir, force):
        if force:
            clear_wavs(p_dir)
        p_dir.mkdir(parents=True, exist_ok=True)
        perc_kinds = [
            ("perc_wood_clave.wav", "wood_clave"),
            ("perc_bongo_low.wav", "bongo_low"),
            ("perc_bongo_high.wav", "bongo_high"),
            ("perc_finger_snap.wav", "finger_snap"),
            ("perc_pencil_desk.wav", "pencil_desk"),
            ("perc_muted_cowbell.wav", "muted_cowbell"),
            ("perc_mug_rim.wav", "mug_rim"),
            ("perc_woodblock_warm.wav", "woodblock_warm"),
            ("perc_brush_rim.wav", "brush_rim_click"),
            ("perc_cassette_tick.wav", "cassette_tick"),
            ("chip_perc_gb_blip.wav", "chip_gb_blip"),
            ("chip_perc_soft_coin.wav", "chip_soft_coin"),
            ("chip_perc_tri_bongo.wav", "chip_tri_bongo"),
            ("chip_perc_wood_8bit.wav", "chip_wood_click"),
        ]
        for fname, kind in perc_kinds:
            sf.write(p_dir / fname, _synth_perc(rng, kind), SR, subtype="PCM_16")
            count += 1

    print(f"  [drums] готово: {count} семплов (включая 16 chip_ 8-bit)")
    return count
