from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from .dsp_utils import (
    SR,
    apply_fades,
    apply_micro_room,
    body_resonator,
    clear_wavs,
    midi_to_hz,
    midi_to_name,
    norm_active_rms,
    should_generate,
    to_stereo,
    tube_saturate,
    vintage_crush,
)


def _synth_piano_note(
    freq: float,
    dur: float,
    rng: np.random.Generator,
    felt_amount: float = 0.75,
    detune_cents: float = 1.6,
    decay_scale: float = 1.0,
    lpf_hz: float = 4200.0,
    hammer_gain: float = 0.16,
    room_wet: float = 0.14,
    tape_wow: float = 0.0,
    drive: float = 1.15,
    crush: tuple[float, float] | None = None,
) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR

    if tape_wow > 0.0001:
        w_ph = float(rng.uniform(0.0, 2.0 * np.pi))
        t_eff = t + np.float32(tape_wow) * np.sin(2.0 * np.pi * 0.65 * t + w_ph)
    else:
        t_eff = t

    b_inharm = 0.00015 * ((freq / 261.63) ** 0.75)
    sig = np.zeros(n, dtype=np.float32)
    detunes = (-detune_cents, 0.0, detune_cents * 1.12)
    reg_scale = 0.65 + 0.55 * (freq / 440.0)
    rolloff_exp = 1.35 + 1.05 * felt_amount

    for d_idx, dc in enumerate(detunes):
        f_str = freq * (2.0 ** (dc / 1200.0))
        ph_jitter = float(rng.uniform(0.0, 0.35)) if d_idx != 1 else 0.0
        for h in range(1, 9):
            fk = h * f_str * np.sqrt(1.0 + b_inharm * (h**2))
            if fk > min(8200.0, lpf_hz * 1.65):
                break
            amp = (1.0 / (h**rolloff_exp)) * (0.333 if d_idx != 1 else 0.36)
            fast_d = (1.65 + 0.75 * (h**1.35)) * reg_scale * decay_scale
            slow_d = (0.48 + 0.24 * (h**1.25)) * reg_scale * decay_scale
            env = 0.42 * np.exp(-t * fast_d) + 0.58 * np.exp(-t * slow_d)
            sig += np.float32(amp) * np.sin(2.0 * np.pi * np.float32(fk) * t_eff + ph_jitter) * env

    hammer = rng.standard_normal(n).astype(np.float32) * np.exp(-t * (68.0 + 35.0 * felt_amount))
    sos_h = signal.butter(2, [140.0, 1500.0 - 500.0 * felt_amount], btype="band", fs=SR, output="sos")
    key_thump = np.sin(2.0 * np.pi * float(rng.uniform(95.0, 145.0)) * t) * np.exp(-t * 52.0) * 0.06
    sig += signal.sosfilt(sos_h, hammer).astype(np.float32) * np.float32(hammer_gain) + key_thump

    sig = body_resonator(sig, [(125.0, 2.2, 2.0), (275.0, 2.5, 1.8), (640.0, 2.0, 1.2)])
    sos_hp = signal.butter(2, 75.0, btype="high", fs=SR, output="sos")
    sos_lp = signal.butter(2, lpf_hz, btype="low", fs=SR, output="sos")
    sig = signal.sosfilt(sos_hp, sig).astype(np.float32)
    sig = signal.sosfilt(sos_lp, sig).astype(np.float32)

    if drive > 1.02:
        sig = tube_saturate(sig, drive=drive, bias=0.09)
    if crush is not None:
        sig = vintage_crush(sig, down_sr=crush[0], bits=crush[1], interp_mode="linear", lpf_hz=lpf_hz, rng=rng)

    sig = apply_fades(sig, attack_ms=8.5 + 4.0 * felt_amount, release_ms=190.0)
    st = apply_micro_room(to_stereo(sig, spread_ms=0.95, gain_r=0.98), wet=room_wet, size=1.05, damp_hz=2800.0)
    return norm_active_rms(st, target_rms=0.126, max_peak=0.66, active_sec=0.65)


def _synth_ep_note(freq: float, dur: float, rng: np.random.Generator, style: str = "rhodes_mk1") -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    reg = 0.75 + 0.45 * (freq / 440.0)

    if style == "chip_lofi_ep":
        ph = 2.0 * np.pi * freq * t
        tri = (2.0 / np.pi) * np.arcsin(np.sin(ph))
        pwm = np.tanh(np.sin(ph + 0.35 * np.sin(2.0 * np.pi * 2.2 * t)) * 1.9)
        bell = np.sin(2.0 * np.pi * (freq * 3.0) * t) * np.exp(-t * 11.0) * 0.22
        sig = (0.62 * tri + 0.38 * pwm) * np.exp(-t * (0.95 * reg)) + bell
        sig = vintage_crush(sig, down_sr=16000.0, bits=7.5, interp_mode="linear", lpf_hz=3600.0, rng=rng)
        sig = apply_fades(sig, attack_ms=6.0, release_ms=180.0)
        st = apply_micro_room(to_stereo(sig, spread_ms=1.1, gain_r=1.01), wet=0.12, size=0.9, damp_hz=2800.0)
        return norm_active_rms(st, target_rms=0.122, max_peak=0.62, active_sec=0.60)

    if style == "dream_celesta":
        modes = [(1.0, 1.0, 0.9), (2.0, 0.34, 1.9), (3.005, 0.14, 3.6), (5.40, 0.08, 12.0)]
        sig = np.zeros(n, dtype=np.float32)
        for mult, amp, dec in modes:
            if freq * mult < 7200.0:
                sig += np.float32(amp) * np.sin(2.0 * np.pi * np.float32(freq * mult) * t) * np.exp(-t * (dec * reg))
        mallet = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 140.0) * 0.08
        sos_m = signal.butter(2, [900.0, 3800.0], btype="band", fs=SR, output="sos")
        sig += signal.sosfilt(sos_m, mallet).astype(np.float32)
        sig = apply_fades(sig, attack_ms=5.0, release_ms=210.0)
        st = apply_micro_room(to_stereo(sig, spread_ms=1.4, gain_r=0.98), wet=0.22, size=1.2, damp_hz=3800.0)
        return norm_active_rms(st, target_rms=0.118, max_peak=0.60, active_sec=0.60)

    is_wurli = "wurli" in style
    is_muted = "muted" in style
    trem_rate = 4.6 if is_wurli else 3.6
    trem_depth = 0.055 if not is_muted else 0.030
    trem_l = 1.0 + trem_depth * np.sin(2.0 * np.pi * trem_rate * t)
    trem_r = 1.0 + trem_depth * np.sin(2.0 * np.pi * trem_rate * t + (np.pi if not is_wurli else 0.4))

    base_dec = (1.35 if is_wurli else 0.80) * (1.25 if is_muted else 1.0) * reg
    if is_wurli:
        bark = 0.34 * np.sin(2.0 * np.pi * 3.0 * freq * t) * np.exp(-t * (4.8 * reg))
        body = (
            1.00 * np.sin(2.0 * np.pi * freq * t) * np.exp(-t * base_dec)
            + 0.32 * np.sin(2.0 * np.pi * 2.0 * freq * t) * np.exp(-t * (base_dec * 1.9))
            + bark
            + (0.10 if not is_muted else 0.04) * np.sin(2.0 * np.pi * 5.0 * freq * t) * np.exp(-t * 14.0)
        )
        bell = np.zeros(n, dtype=np.float32)
    else:
        body = (
            1.00 * np.sin(2.0 * np.pi * freq * t) * np.exp(-t * base_dec)
            + 0.24 * np.sin(2.0 * np.pi * 2.0 * freq * t) * np.exp(-t * (base_dec * 2.1))
            + 0.08 * np.sin(2.0 * np.pi * 3.0 * freq * t) * np.exp(-t * (base_dec * 3.8))
        )
        bell_f = freq * 6.25
        if bell_f < 6800.0:
            bell_amp = 0.095 if not is_muted else 0.035
            bell = bell_amp * np.sin(2.0 * np.pi * bell_f * t) * np.exp(-t * 17.5)
        else:
            bell = np.zeros(n, dtype=np.float32)

    sig = tube_saturate(body + bell, drive=(1.42 if is_wurli else 1.24), bias=0.14)
    cut = 2800.0 if is_muted else (3900.0 if is_wurli else 4600.0)
    sos_lp = signal.butter(2, cut, btype="low", fs=SR, output="sos")
    sig = signal.sosfilt(sos_lp, sig).astype(np.float32)
    sig = apply_fades(sig, attack_ms=7.0, release_ms=190.0)

    st = np.stack([sig * trem_l, sig * trem_r], axis=1).astype(np.float32)
    st = apply_micro_room(st, wet=(0.11 if is_muted else 0.16), size=1.0, damp_hz=3000.0)
    return norm_active_rms(st, target_rms=0.122, max_peak=0.62, active_sec=0.65)


def _karplus_strong_exact(
    freq: float,
    dur: float,
    rng: np.random.Generator,
    damp_gain: float = 0.9962,
    lp_alpha: float = 0.42,
    pluck_pos: float = 0.28,
    exc_lpf_mult: float = 4.5,
) -> np.ndarray:
    """Точный Karplus-Strong с дробной задержкой Thiran 1-го порядка (< 1 цента погрешности)."""
    n = int(dur * SR)
    exact_period = SR / freq
    d_int = max(4, int(np.floor(exact_period - lp_alpha - 0.15)))
    delta = exact_period - d_int - lp_alpha
    c_ap = float(np.clip((1.0 - delta) / (1.0 + delta), -0.45, 0.82))

    p_len = max(8, d_int + 2)
    exc = rng.standard_normal(p_len).astype(np.float64)
    exc -= np.mean(exc)
    cut = min(SR * 0.42, max(650.0, freq * exc_lpf_mult))
    sos_e = signal.butter(2, cut, btype="low", fs=SR, output="sos")
    exc = signal.sosfilt(sos_e, exc)

    comb_lag = max(1, min(p_len - 1, int(round(pluck_pos * exact_period))))
    exc_comb = exc.copy()
    exc_comb[comb_lag:] -= 0.72 * exc[:-comb_lag]
    exc_comb *= np.hanning(p_len)

    x = np.zeros(n, dtype=np.float64)
    x[:p_len] = exc_comb

    g = float(np.clip(damp_gain, 0.92, 0.9992))
    a_poly = np.zeros(d_int + 3, dtype=np.float64)
    a_poly[0] = 1.0
    a_poly[1] += c_ap
    a_poly[d_int] -= g * (1.0 - lp_alpha) * c_ap
    a_poly[d_int + 1] -= g * ((1.0 - lp_alpha) + lp_alpha * c_ap)
    a_poly[d_int + 2] -= g * lp_alpha
    b_poly = np.array([1.0, c_ap], dtype=np.float64)

    y = signal.lfilter(b_poly, a_poly, x).astype(np.float32)
    return np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)


def _synth_guitar_note(freq: float, dur: float, rng: np.random.Generator, style: str) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR

    if style == "kalimba_vibe":
        reg = 0.75 + 0.40 * (freq / 440.0)
        sig = (
            1.00 * np.sin(2.0 * np.pi * freq * t) * np.exp(-t * (1.35 * reg))
            + 0.20 * np.sin(2.0 * np.pi * (freq * 2.0) * t) * np.exp(-t * (3.2 * reg))
            + 0.14 * np.sin(2.0 * np.pi * (freq * 2.756) * t) * np.exp(-t * 14.0)
            + 0.06 * np.sin(2.0 * np.pi * (freq * 5.404) * t) * np.exp(-t * 28.0)
        )
        thumb = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 150.0) * 0.12
        sos_th = signal.butter(2, [400.0, 2600.0], btype="band", fs=SR, output="sos")
        sig += signal.sosfilt(sos_th, thumb).astype(np.float32)
        sig = body_resonator(sig, [(260.0, 2.8, 3.2), (520.0, 2.4, 1.8)])
        sig = apply_fades(sig, attack_ms=3.5, release_ms=180.0)
        st = apply_micro_room(to_stereo(sig, spread_ms=1.1, gain_r=0.97), wet=0.18, size=1.0, damp_hz=3400.0)
        return norm_active_rms(st, target_rms=0.120, max_peak=0.62, active_sec=0.55)

    if style == "chip_arp_pluck":
        ph = (freq * t) % 1.0
        duty = 0.25 + 0.20 * np.exp(-t * 7.5)
        raw = np.where(ph < duty, 1.0, -1.0).astype(np.float32)
        sig = raw * np.exp(-t * (2.6 + freq / 700.0))
        sig = vintage_crush(sig, down_sr=18000.0, bits=6.5, interp_mode="linear", lpf_hz=min(3400.0, freq * 5.0), rng=rng)
        sig = apply_fades(sig, attack_ms=4.0, release_ms=140.0)
        st = apply_micro_room(to_stereo(sig, spread_ms=0.9, gain_r=0.98), wet=0.14, size=0.95, damp_hz=2800.0)
        return norm_active_rms(st, target_rms=0.118, max_peak=0.60, active_sec=0.45)

    cfg = {
        "nylon_finger": dict(damp=0.9964, lp=0.44, pos=0.28, exc=4.2, lpf=3900, room=0.16, drive=1.08, body=[(105.0, 2.8, 3.2), (215.0, 3.0, 2.4), (440.0, 2.2, 1.5)], finger=0.11),
        "nylon_muted": dict(damp=0.9885, lp=0.48, pos=0.33, exc=3.0, lpf=2500, room=0.13, drive=1.08, body=[(110.0, 2.6, 3.0), (225.0, 2.8, 2.2)], finger=0.15),
        "jazz_hollowbody": dict(damp=0.9968, lp=0.42, pos=0.24, exc=3.8, lpf=3100, room=0.14, drive=1.36, body=[(145.0, 2.2, 2.4), (360.0, 2.0, 2.2), (780.0, 1.8, -1.5)], finger=0.07),
        "jazz_palm_muted": dict(damp=0.9860, lp=0.49, pos=0.30, exc=2.8, lpf=2150, room=0.11, drive=1.32, body=[(150.0, 2.2, 2.6), (340.0, 2.2, 1.8)], finger=0.14),
    }[style]

    damp_eff = float(np.clip(cfg["damp"] - (freq - 180.0) / 260_000.0, 0.972, 0.9972))
    sig = _karplus_strong_exact(
        freq, dur, rng,
        damp_gain=damp_eff, lp_alpha=cfg["lp"], pluck_pos=cfg["pos"], exc_lpf_mult=cfg["exc"],
    )

    finger = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 155.0)
    sos_f = signal.butter(2, [350.0, 2200.0], btype="band", fs=SR, output="sos")
    sig = sig + signal.sosfilt(sos_f, finger).astype(np.float32) * np.float32(cfg["finger"] * np.max(np.abs(sig) + 1e-6))

    sig = body_resonator(sig, cfg["body"])
    sos_bp = signal.butter(2, [95.0, cfg["lpf"]], btype="band", fs=SR, output="sos")
    sig = signal.sosfilt(sos_bp, sig).astype(np.float32)
    sig = tube_saturate(sig, drive=cfg["drive"], bias=0.10)
    sig = apply_fades(sig, attack_ms=4.5, release_ms=180.0)

    st = apply_micro_room(to_stereo(sig, spread_ms=0.85, gain_r=0.97), wet=cfg["room"], size=0.95, damp_hz=2900.0)
    return norm_active_rms(st, target_rms=0.122, max_peak=0.64, active_sec=0.55)


def _synth_bass_note(freq: float, dur: float, rng: np.random.Generator, style: str) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR

    if style == "chip_triangle_sub":
        p_env = 1.0 + 0.010 * np.exp(-t * 50.0)
        ph = np.cumsum(freq * p_env, dtype=np.float64) / SR
        tri = (2.0 * np.abs(2.0 * (ph % 1.0) - 1.0) - 1.0).astype(np.float32)
        sub = np.sin(2.0 * np.pi * ph).astype(np.float32)
        sig = (0.68 * tri + 0.32 * sub) * np.exp(-t * 0.82)
        sig = vintage_crush(sig, down_sr=22050.0, bits=5.0, interp_mode="linear", lpf_hz=950.0, rng=rng)
        sig = apply_fades(sig, attack_ms=8.0, release_ms=150.0)
        return norm_active_rms(to_stereo(sig), target_rms=0.168, max_peak=0.76, active_sec=0.55)

    if style == "upright_wood":
        ks = _karplus_strong_exact(freq, dur, rng, damp_gain=0.9925, lp_alpha=0.47, pluck_pos=0.22, exc_lpf_mult=3.6)
        p_env = 1.0 + 0.014 * np.exp(-t * 38.0)
        ph = (2.0 * np.pi * np.cumsum(freq * p_env, dtype=np.float64) / SR).astype(np.float32)
        fund = np.sin(ph) * np.exp(-t * 1.15)
        ks_n = ks / (float(np.max(np.abs(ks))) + 1e-6)
        wood_tap = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 115.0)
        sos_w = signal.butter(2, [220.0, 1250.0], btype="band", fs=SR, output="sos")
        sig = 0.56 * ks_n + 0.44 * fund + signal.sosfilt(sos_w, wood_tap).astype(np.float32) * 0.14
        sig = body_resonator(sig, [(72.0, 2.2, 2.5), (145.0, 2.4, 2.2), (310.0, 2.2, 1.4)])
        sos_lp = signal.butter(2, 1450.0, btype="low", fs=SR, output="sos")
        sig = tube_saturate(signal.sosfilt(sos_lp, sig).astype(np.float32), drive=1.22, bias=0.08)
        sig = apply_fades(sig, attack_ms=9.0, release_ms=170.0)
        st = apply_micro_room(to_stereo(sig, spread_ms=0.25), wet=0.08, size=0.9, damp_hz=1200.0)
        return norm_active_rms(st, target_rms=0.168, max_peak=0.76, active_sec=0.55)

    is_foam = style == "pbass_foam_muted"
    p_env = 1.0 + (0.011 if is_foam else 0.008) * np.exp(-t * 48.0)
    ph = (2.0 * np.pi * np.cumsum(freq * p_env, dtype=np.float64) / SR).astype(np.float32)
    base_dec = 1.38 if is_foam else 0.78
    sig = (
        1.00 * np.sin(ph) * np.exp(-t * base_dec)
        + (0.44 if is_foam else 0.56) * np.sin(2.0 * ph) * np.exp(-t * (base_dec * 1.9))
        + (0.16 if is_foam else 0.26) * np.sin(3.0 * ph) * np.exp(-t * (base_dec * 3.4))
        + (0.06 if is_foam else 0.12) * np.sin(4.0 * ph) * np.exp(-t * (base_dec * 5.8))
    )
    thump = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 130.0)
    sos_th = signal.butter(2, [160.0, 900.0], btype="band", fs=SR, output="sos")
    sig += signal.sosfilt(sos_th, thump).astype(np.float32) * (0.16 if is_foam else 0.10)

    sig = tube_saturate(sig, drive=(1.40 if is_foam else 1.28), bias=0.12)
    sos_lp = signal.butter(2, (880.0 if is_foam else 1350.0), btype="low", fs=SR, output="sos")
    sig = signal.sosfilt(sos_lp, sig).astype(np.float32)
    sig = apply_fades(sig, attack_ms=8.5, release_ms=160.0)
    return norm_active_rms(to_stereo(sig), target_rms=0.168, max_peak=0.76, active_sec=0.55)


def generate_instruments(assets_root: Path, force: bool, rng: np.random.Generator) -> int:
    """Генерирует 22 мультисемпловых пака (шаг 2 полутона, 18 органических + 4 chip_ 8-bit)."""
    count = 0
    inst_root = assets_root / "instruments"
    keys_range = range(44, 85, 2)
    gtr_range = range(46, 85, 2)
    bass_range = range(32, 61, 2)

    pack_specs = [
        ("felt_piano", "felt_intimate", keys_range, lambda f: _synth_piano_note(f, 2.8, rng, felt_amount=0.88, detune_cents=1.4, decay_scale=1.05, lpf_hz=3400, hammer_gain=0.18, room_wet=0.15)),
        ("felt_piano", "upright_muted", keys_range, lambda f: _synth_piano_note(f, 2.5, rng, felt_amount=0.95, detune_cents=1.8, decay_scale=1.35, lpf_hz=2600, hammer_gain=0.22, room_wet=0.12)),
        ("felt_piano", "upright_dusty", keys_range, lambda f: _synth_piano_note(f, 2.7, rng, felt_amount=0.55, detune_cents=4.2, decay_scale=1.10, lpf_hz=3900, hammer_gain=0.16, room_wet=0.16, drive=1.32)),
        ("felt_piano", "grand_soft_room", keys_range, lambda f: _synth_piano_note(f, 3.0, rng, felt_amount=0.35, detune_cents=1.1, decay_scale=0.88, lpf_hz=4900, hammer_gain=0.11, room_wet=0.20)),
        ("felt_piano", "tape_piano_lofi", keys_range, lambda f: _synth_piano_note(f, 2.7, rng, felt_amount=0.72, detune_cents=2.6, decay_scale=1.05, lpf_hz=3100, hammer_gain=0.14, room_wet=0.14, tape_wow=0.0014, drive=1.38, crush=(22050, 11.5))),
        ("felt_piano", "chip_snes_piano", keys_range, lambda f: _synth_piano_note(f, 2.5, rng, felt_amount=0.60, detune_cents=1.5, decay_scale=1.15, lpf_hz=3300, hammer_gain=0.10, room_wet=0.12, drive=1.15, crush=(15000, 8.5))),
        ("rhodes", "rhodes_mk1_warm", keys_range, lambda f: _synth_ep_note(f, 2.8, rng, "rhodes_mk1")),
        ("rhodes", "rhodes_muted_pillow", keys_range, lambda f: _synth_ep_note(f, 2.6, rng, "rhodes_muted")),
        ("rhodes", "wurlitzer_200a", keys_range, lambda f: _synth_ep_note(f, 2.6, rng, "wurlitzer")),
        ("rhodes", "wurlitzer_muted", keys_range, lambda f: _synth_ep_note(f, 2.4, rng, "wurlitzer_muted")),
        ("rhodes", "dream_celesta_ep", keys_range, lambda f: _synth_ep_note(f, 2.7, rng, "dream_celesta")),
        ("rhodes", "chip_lofi_ep", keys_range, lambda f: _synth_ep_note(f, 2.6, rng, "chip_lofi_ep")),
        ("guitar", "nylon_finger", gtr_range, lambda f: _synth_guitar_note(f, 2.6, rng, "nylon_finger")),
        ("guitar", "nylon_muted", gtr_range, lambda f: _synth_guitar_note(f, 2.1, rng, "nylon_muted")),
        ("guitar", "jazz_hollowbody", gtr_range, lambda f: _synth_guitar_note(f, 2.6, rng, "jazz_hollowbody")),
        ("guitar", "jazz_palm_muted", gtr_range, lambda f: _synth_guitar_note(f, 2.0, rng, "jazz_palm_muted")),
        ("guitar", "kalimba_vibe", gtr_range, lambda f: _synth_guitar_note(f, 2.4, rng, "kalimba_vibe")),
        ("guitar", "chip_arp_pluck", gtr_range, lambda f: _synth_guitar_note(f, 2.0, rng, "chip_arp_pluck")),
        ("bass", "upright_wood", bass_range, lambda f: _synth_bass_note(f, 2.4, rng, "upright_wood")),
        ("bass", "pbass_foam_muted", bass_range, lambda f: _synth_bass_note(f, 2.2, rng, "pbass_foam_muted")),
        ("bass", "jazz_flatwound", bass_range, lambda f: _synth_bass_note(f, 2.5, rng, "jazz_flatwound")),
        ("bass", "chip_triangle_sub", bass_range, lambda f: _synth_bass_note(f, 2.2, rng, "chip_triangle_sub")),
    ]

    for cat, pack_name, midi_range, fn in pack_specs:
        pack_dir = inst_root / cat / pack_name
        if not should_generate(pack_dir, force):
            continue
        if force:
            clear_wavs(pack_dir)
        pack_dir.mkdir(parents=True, exist_ok=True)
        notes_list = list(midi_range)
        for midi in notes_list:
            wav = fn(midi_to_hz(midi))
            fname = f"m{midi:03d}_{midi_to_name(midi)}.wav"
            sf.write(pack_dir / fname, wav, SR, subtype="PCM_16")
            count += 1
        print(f"  [inst] {cat}/{pack_name}: {len(notes_list)} нот")

    return count
