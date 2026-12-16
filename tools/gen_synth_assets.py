from __future__ import annotations

import argparse
import asyncio
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy import signal
import soundfile as sf

SR = 44100
NOTE_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

# ===================== БАЗОВЫЕ DSP-УТИЛИТЫ =====================

def _midi_to_hz(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _midi_to_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{(midi // 12) - 1}"


def _clear_wavs(folder: Path) -> None:
    if folder.exists():
        for p in folder.glob("*.wav"):
            try:
                p.unlink()
            except OSError:
                pass


def _should_generate(folder: Path, force: bool) -> bool:
    if force or not folder.exists():
        return True
    return not any(folder.rglob("*.wav"))


def _remove_dc(x: np.ndarray) -> np.ndarray:
    return (x - np.mean(x, axis=0, keepdims=True)).astype(np.float32)


def _tube_saturate(x: np.ndarray, drive: float = 1.4, bias: float = 0.14) -> np.ndarray:
    """Асимметричное ламповое/ленточное насыщение (добавляет тёплые чётные гармоники)."""
    y = np.tanh(drive * (x + bias)) - np.tanh(drive * bias)
    y = y / max(1e-5, drive * (1.0 - np.tanh(drive * bias) ** 2))
    return _remove_dc(y.astype(np.float32))


def _vintage_crush(
    x: np.ndarray,
    down_sr: float = 16000.0,
    bits: float = 10.0,
    interp_mode: str = "linear",
    lpf_hz: float | None = 5800.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Мягкая ретро-деградация (SNES/GameBoy/SP-1200) без режущего цифрового звона."""
    n = len(x)
    step = max(1, int(round(SR / down_sr)))
    if step > 1 and n > step * 2:
        coarse = x[::step]
        if interp_mode == "hold":
            y = np.repeat(coarse, step)[:n]
            if len(y) < n:
                y = np.pad(y, (0, n - len(y)), mode="edge")
        else:
            x_c = np.arange(len(coarse), dtype=np.float32) * step
            x_f = np.arange(n, dtype=np.float32)
            y = np.interp(x_f, x_c, coarse).astype(np.float32)
    else:
        y = x.astype(np.float32).copy()

    # Квантование битности с лёгким TPDF-дизерингом
    peak = float(np.max(np.abs(y))) + 1e-7
    yn = y / peak
    levels = max(4.0, float(2 ** (bits - 1)))
    if rng is not None:
        dither = (rng.uniform(-0.5, 0.5, n) + rng.uniform(-0.5, 0.5, n)).astype(np.float32) / levels
        yn = yn + dither * 0.6
    yq = np.round(yn * levels) / levels
    out = (yq * peak).astype(np.float32)

    if lpf_hz is not None and lpf_hz < SR * 0.45:
        sos = signal.butter(2, lpf_hz, btype="low", fs=SR, output="sos")
        out = signal.sosfilt(sos, out).astype(np.float32)
    return out


def _apply_micro_room(
    stereo: np.ndarray,
    wet: float = 0.14,
    size: float = 1.0,
    damp_hz: float = 3200.0,
) -> np.ndarray:
    """Сверхкороткие ранние отражения уютной деревянной комнаты (40–95 мс) без мутного хвоста."""
    if wet <= 0.005:
        return stereo.astype(np.float32)
    n = stereo.shape[0]
    taps = [
        (0.0073,  0.34,  0.22),
        (0.0118,  0.20,  0.32),
        (0.0174, -0.26,  0.18),
        (0.0239,  0.15, -0.24),
        (0.0315,  0.20,  0.14),
        (0.0412, -0.13,  0.17),
        (0.0528,  0.11, -0.12),
        (0.0675, -0.08, -0.09),
        (0.0840,  0.06,  0.05),
    ]
    ref = np.zeros_like(stereo, dtype=np.float32)
    for dt, gl, gr in taps:
        d = int(round(dt * size * SR))
        if 1 <= d < n:
            ref[d:, 0] += stereo[:-d, 0] * np.float32(gl) + stereo[:-d, 1] * np.float32(gl * 0.35)
            ref[d:, 1] += stereo[:-d, 1] * np.float32(gr) + stereo[:-d, 0] * np.float32(gr * 0.35)

    sos = signal.butter(2, damp_hz, btype="low", fs=SR, output="sos")
    ref = signal.sosfilt(sos, ref, axis=0).astype(np.float32)
    return (stereo * np.float32(1.0 - wet * 0.35) + ref * np.float32(wet)).astype(np.float32)


def _to_stereo(mono: np.ndarray, spread_ms: float = 0.0, gain_r: float = 1.0) -> np.ndarray:
    left = mono.astype(np.float32)
    right = (mono * np.float32(gain_r)).astype(np.float32)
    if spread_ms > 0.08:
        shift = max(1, int(round(spread_ms * 0.001 * SR)))
        if shift < len(right):
            right = np.concatenate([np.zeros(shift, dtype=np.float32), right[:-shift]])
    return np.stack([left, right], axis=1)


def _norm_active_rms(
    audio: np.ndarray,
    target_rms: float,
    max_peak: float = 0.84,
    active_sec: float | None = 0.65,
) -> np.ndarray:
    """Нормализация по активному RMS с защитой от NaN/Inf и жёсткого клиппинга."""
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    audio = _remove_dc(audio)
    if active_sec is not None:
        win = min(len(audio), max(64, int(active_sec * SR)))
        rms = float(np.sqrt(np.mean(audio[:win] ** 2))) + 1e-8
    else:
        rms = float(np.sqrt(np.mean(audio ** 2))) + 1e-8
    out = audio * np.float32(target_rms / rms)
    peak = float(np.max(np.abs(out))) + 1e-8
    if peak > max_peak:
        out = out * np.float32(max_peak / peak)
    return np.clip(out, -0.96, 0.96).astype(np.float32)


def _apply_fades(x: np.ndarray, attack_ms: float = 4.0, release_ms: float = 160.0) -> np.ndarray:
    out = x.copy()
    n = len(out)
    att = min(n // 4, max(2, int(attack_ms * 0.001 * SR)))
    rel = min(n // 2, max(4, int(release_ms * 0.001 * SR)))
    att_env = np.linspace(0.0, 1.0, att, dtype=np.float32)
    rel_env = np.linspace(1.0, 0.0, rel, dtype=np.float32) ** 1.4
    if out.ndim == 2:
        out[:att] *= att_env[:, None]
        out[-rel:] *= rel_env[:, None]
    else:
        out[:att] *= att_env
        out[-rel:] *= rel_env
    return out


def _make_seamless_loop(raw: np.ndarray, loop_sec: float, xfade_sec: float = 3.0) -> np.ndarray:
    n_loop = int(loop_sec * SR)
    n_xf = min(int(xfade_sec * SR), n_loop // 3, len(raw) - n_loop)
    if n_xf < 64:
        return raw[:n_loop].astype(np.float32)
    body = raw[:n_loop].copy()
    tail = raw[n_loop : n_loop + n_xf]
    angle = np.linspace(0.0, np.pi * 0.5, n_xf, dtype=np.float32)[:, None]
    body[:n_xf] = body[:n_xf] * np.sin(angle) + tail * np.cos(angle)
    return body.astype(np.float32)


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n).astype(np.float64)
    b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
    a = [1.0, -2.494956002, 2.017265875, -0.522189400]
    pink = signal.lfilter(b, a, white).astype(np.float32)
    pink /= float(np.max(np.abs(pink))) + 1e-6
    return pink


def _brown_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n).astype(np.float64)
    sos = signal.butter(1, 140.0, btype="low", fs=SR, output="sos")
    br = signal.sosfilt(sos, white).astype(np.float32)
    br /= float(np.max(np.abs(br))) + 1e-6
    return br


def _biquad_peak(audio: np.ndarray, freq: float, q: float, gain_db: float) -> np.ndarray:
    """Мягкий параметрический резонатор корпуса инструмента (biquad peaking EQ)."""
    if abs(gain_db) < 0.05 or freq <= 20.0 or freq >= SR * 0.45:
        return audio
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq / SR
    alpha = np.sin(w0) / (2.0 * q)
    cos_w0 = np.cos(w0)
    b0 = 1.0 + alpha * a_amp
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_amp
    a0 = 1.0 + alpha / a_amp
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_amp
    b = np.array([b0, b1, b2], dtype=np.float64) / a0
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return signal.lfilter(b, a, audio, axis=0).astype(np.float32)


def _body_resonator(mono: np.ndarray, modes: list[tuple[float, float, float]]) -> np.ndarray:
    """Параллельный/последовательный резонатор деревянной деки по списку (freq, Q, gain_db)."""
    out = mono.astype(np.float32)
    for f, q, db in modes:
        out = _biquad_peak(out, f, q, db)
    return out


# ===================== 1. УДАРНЫЕ (МОДАЛЬНЫЙ DSP v2 + 8-BIT PACKS) =====================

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
    # Основная мембрана + быстрая нелинейная протяжка натяжения пластика
    f_inst = f0 + punch_hz * np.exp(-t * punch_rate) + 22.0 * np.exp(-t * 115.0)
    ph = (2.0 * np.pi * np.cumsum(f_inst, dtype=np.float64) / SR).astype(np.float32)
    body = np.sin(ph) * np.exp(-t * body_decay)
    # Вторая мода корпуса бочки (1.59x Бесселя) — даёт ощущение реального барабана
    shell = np.sin(1.59 * ph + 0.4) * np.exp(-t * (body_decay * 2.8)) * sub_mode_gain

    # Войлочная или деревянная колотушка
    beater_raw = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 165.0)
    sos_b = signal.butter(2, [click_band[0], click_band[1]], btype="band", fs=SR, output="sos")
    beater = signal.sosfilt(sos_b, beater_raw).astype(np.float32) * click_gain

    sig = body + shell + beater
    sos_lp = signal.butter(2, lpf_hz, btype="low", fs=SR, output="sos")
    sig = signal.sosfilt(sos_lp, sig).astype(np.float32)
    sig = _tube_saturate(sig, drive=drive, bias=0.10)

    if crush is not None:
        sig = _vintage_crush(sig, down_sr=crush[0], bits=crush[1], interp_mode="linear", lpf_hz=lpf_hz, rng=rng)

    sig = _apply_fades(sig, attack_ms=1.2, release_ms=35.0)
    st = _apply_micro_room(_to_stereo(sig, spread_ms=0.25, gain_r=0.99), wet=room, size=0.8, damp_hz=1800.0)
    return _norm_active_rms(st, target_rms=0.195, max_peak=0.78, active_sec=0.16)


def _synth_chip_kick(rng: np.random.Generator, variant: int) -> np.ndarray:
    """Аутентичная 8-bit/16-bit бочка (NES triangle / GameBoy sweep / SNES / 12-bit arcade)."""
    dur = 0.28
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    if variant == 0:
        # NES 4-bit triangle kick
        f_inst = 46.0 + 135.0 * np.exp(-t * 52.0)
        ph = np.cumsum(f_inst, dtype=np.float64) / SR
        tri = (2.0 * np.abs(2.0 * (ph % 1.0) - 1.0) - 1.0).astype(np.float32)
        sig = tri * np.exp(-t * 11.5)
        sig = _vintage_crush(sig, down_sr=22050.0, bits=4.5, interp_mode="hold", lpf_hz=2400.0, rng=rng)
    elif variant == 1:
        # GameBoy pulse-sweep punch
        f_inst = 52.0 + 165.0 * np.exp(-t * 62.0)
        ph = (2.0 * np.pi * np.cumsum(f_inst, dtype=np.float64) / SR).astype(np.float32)
        sig = np.tanh(np.sin(ph) * 2.2) * np.exp(-t * 12.5)
        click = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 220.0) * 0.25
        sig = _vintage_crush(sig + click, down_sr=16000.0, bits=5.5, interp_mode="linear", lpf_hz=2800.0, rng=rng)
    elif variant == 2:
        # SNES muffled lo-fi kick (BRR feel)
        f_inst = 48.0 + 105.0 * np.exp(-t * 44.0)
        ph = (2.0 * np.pi * np.cumsum(f_inst, dtype=np.float64) / SR).astype(np.float32)
        sig = (np.sin(ph) + 0.25 * np.sin(2.0 * ph) * np.exp(-t * 28.0)) * np.exp(-t * 10.0)
        sig = _vintage_crush(sig, down_sr=14000.0, bits=8.0, interp_mode="linear", lpf_hz=2100.0, rng=rng)
    else:
        # 12-bit retro arcade / SP-1200 chip punch
        f_inst = 44.0 + 125.0 * np.exp(-t * 48.0)
        ph = (2.0 * np.pi * np.cumsum(f_inst, dtype=np.float64) / SR).astype(np.float32)
        sig = _tube_saturate(np.sin(ph) * np.exp(-t * 9.5), drive=1.8)
        sig = _vintage_crush(sig, down_sr=18000.0, bits=7.0, interp_mode="linear", lpf_hz=2600.0, rng=rng)

    sig = _apply_fades(sig, attack_ms=1.0, release_ms=25.0)
    st = _apply_micro_room(_to_stereo(sig, spread_ms=0.15), wet=0.06, size=0.6, damp_hz=1800.0)
    return _norm_active_rms(st, target_rms=0.195, max_peak=0.78, active_sec=0.14)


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

    # Модальный синтез круглой мембраны (Бессель: 1.00, 1.59, 2.14, 2.30)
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
        # Деревянный обод / римшот (узкие высокие моды корпуса)
        mem += (
            0.55 * np.sin(2.0 * np.pi * (f0 * 2.45) * t) * np.exp(-t * 38.0)
            + 0.32 * np.sin(2.0 * np.pi * (f0 * 4.12) * t) * np.exp(-t * 58.0)
        )

    # Пружина снейра с физической микрозадержкой 2.5 мс от удара по верхнему пластику
    wires_raw = rng.standard_normal(n).astype(np.float32)
    sos_w = signal.butter(2, [wire_band[0], wire_band[1]], btype="band", fs=SR, output="sos")
    wire_env = np.exp(-t * (decay * (1.0 + 0.5 * towel_damp)))
    wires = signal.sosfilt(sos_w, wires_raw).astype(np.float32) * wire_env
    lag = int(0.0025 * SR)
    wires = np.concatenate([np.zeros(lag, dtype=np.float32), wires[:-lag]])

    # Щелчок палочки
    stick = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 280.0) * 0.32
    sos_st = signal.butter(2, [1400.0, 6200.0], btype="band", fs=SR, output="sos")
    stick = signal.sosfilt(sos_st, stick).astype(np.float32)

    sig = body_gain * mem + wire_gain * wires + stick

    # Опционально многослойный мягкий хлопок (lo-fi clap/snare)
    if clap_layers > 0:
        clap = np.zeros(n, dtype=np.float32)
        for k in range(clap_layers):
            off = int((0.008 * k + float(rng.uniform(0.0, 0.004))) * SR)
            if off < n:
                burst = rng.standard_normal(n - off).astype(np.float32) * np.exp(-t[: n - off] * (48.0 if k < clap_layers - 1 else 16.0))
                clap[off:] += burst * (0.45 if k < clap_layers - 1 else 0.95)
        sos_cl = signal.butter(2, [850.0, 4200.0], btype="band", fs=SR, output="sos")
        sig += signal.sosfilt(sos_cl, clap).astype(np.float32) * 0.48

    if towel_damp > 0.05:
        # "Полотенце на пластике" — классика lo-fi (приглушённый верх, тёплый бубнёж)
        cut = 4200.0 - 1800.0 * towel_damp
        sos_t = signal.butter(2, cut, btype="low", fs=SR, output="sos")
        sig = signal.sosfilt(sos_t, sig).astype(np.float32)

    sig = _tube_saturate(sig, drive=1.32, bias=0.12)
    if crush is not None:
        sig = _vintage_crush(sig, down_sr=crush[0], bits=crush[1], interp_mode="linear", lpf_hz=4800.0, rng=rng)

    sig = _apply_fades(sig, attack_ms=1.0, release_ms=30.0)
    st = _apply_micro_room(_to_stereo(sig, spread_ms=0.45, gain_r=0.96), wet=room, size=1.0, damp_hz=3200.0)
    return _norm_active_rms(st, target_rms=0.130, max_peak=0.64, active_sec=0.15)


def _synth_chip_snare(rng: np.random.Generator, variant: int) -> np.ndarray:
    """8-bit / 16-bit ретро-снейры (LFSR-шум, GameBoy, SNES, чиптюн-клэп)."""
    dur = 0.22
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    # Эмуляция ступенчатого LFSR-шума (hold-stepped)
    step = [6, 9, 5, 7][variant % 4]
    raw_steps = rng.choice([-1.0, 1.0], size=(n // step) + 2).astype(np.float32)
    lfsr = np.repeat(raw_steps, step)[:n]

    if variant == 0:
        # NES crisp LFSR snare
        tone = np.sin(2.0 * np.pi * (190.0 + 70.0 * np.exp(-t * 60.0)) * t) * np.exp(-t * 28.0)
        sig = 0.45 * tone + 0.55 * lfsr * np.exp(-t * 19.0)
        sos = signal.butter(2, [380.0, 4600.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, sig).astype(np.float32)
    elif variant == 1:
        # GameBoy tight snap
        sig = lfsr * np.exp(-t * 26.0)
        sos = signal.butter(2, [650.0, 4200.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, sig).astype(np.float32)
    elif variant == 2:
        # SNES warm lo-fi snare
        tone = np.sin(2.0 * np.pi * 175.0 * t) * np.exp(-t * 20.0)
        sig = 0.50 * tone + 0.55 * lfsr * np.exp(-t * 16.0)
        sig = _vintage_crush(sig, down_sr=14000.0, bits=7.0, interp_mode="linear", lpf_hz=3600.0, rng=rng)
    else:
        # 8-bit layered soft clap
        sig = np.zeros(n, dtype=np.float32)
        for k, off_s in enumerate((0.0, 0.011, 0.022)):
            off = int(off_s * SR)
            dec = 55.0 if k < 2 else 18.0
            sig[off:] += lfsr[: n - off] * np.exp(-t[: n - off] * dec) * (0.55 if k < 2 else 1.0)
        sos = signal.butter(2, [700.0, 4400.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, sig).astype(np.float32)

    sig = _apply_fades(sig, attack_ms=1.0, release_ms=22.0)
    st = _apply_micro_room(_to_stereo(sig, spread_ms=0.35, gain_r=0.97), wet=0.08, size=0.7, damp_hz=2800.0)
    return _norm_active_rms(st, target_rms=0.125, max_peak=0.62, active_sec=0.12)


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
    """Модальный бронзовый хэт: 6 негармонических металлических осцилляторов + воздушный шум."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    ratios = (1.0, 1.342, 1.231, 1.653, 1.952, 2.152)
    metal = np.zeros(n, dtype=np.float32)
    for r in ratios:
        f = base_f * r
        ph0 = float(rng.uniform(0.0, 2.0 * np.pi))
        # Лёгкая квадратичная нелинейность бронзовой тарелки
        metal += np.tanh(np.sin(2.0 * np.pi * f * t + ph0) * 1.8)
    metal /= float(len(ratios))

    air = rng.standard_normal(n).astype(np.float32)
    raw = metal_mix * metal + (1.0 - metal_mix * 0.5) * air
    sos = signal.butter(3, [band[0], band[1]], btype="band", fs=SR, output="sos")
    sig = signal.sosfilt(sos, raw).astype(np.float32) * np.exp(-t * decay)

    if crush is not None:
        sig = _vintage_crush(sig, down_sr=crush[0], bits=crush[1], interp_mode="linear", lpf_hz=band[1], rng=rng)

    sig = _apply_fades(sig, attack_ms=shaker_attack_ms, release_ms=18.0)
    st = _apply_micro_room(_to_stereo(sig, spread_ms=0.5, gain_r=1.06), wet=room, size=0.7, damp_hz=4500.0)
    return _norm_active_rms(st, target_rms=0.056, max_peak=0.32, active_sec=0.09)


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
    sig = _apply_fades(sig, attack_ms=1.0, release_ms=12.0)
    return _norm_active_rms(_to_stereo(sig, spread_ms=0.4, gain_r=1.05), target_rms=0.052, max_peak=0.30, active_sec=0.07)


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
        sig = (np.sin(ph) * np.exp(-t * 18.0) + 0.35 * np.sin(1.59 * ph) * np.exp(-t * 34.0))
        sig += rng.standard_normal(n).astype(np.float32) * np.exp(-t * 160.0) * 0.14
    elif kind == "bongo_high":
        f = 315.0 + 75.0 * np.exp(-t * 56.0)
        ph = 2 * np.pi * np.cumsum(f) / SR
        sig = (np.sin(ph) * np.exp(-t * 22.0) + 0.30 * np.sin(1.59 * ph) * np.exp(-t * 42.0))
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
        sig = _tube_saturate(sig, drive=1.5)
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
        sig = _vintage_crush(sig, down_sr=16000.0, bits=5.0, interp_mode="linear", lpf_hz=3400.0, rng=rng)
    elif kind == "chip_soft_coin":
        sig = (
            np.sin(2 * np.pi * 987.8 * t) * (t < 0.045) * np.exp(-t * 22.0)
            + np.sin(2 * np.pi * 1318.5 * t) * (t >= 0.045) * np.exp(-(t - 0.045) * 26.0)
        ).astype(np.float32)
        sig = _vintage_crush(sig, down_sr=18000.0, bits=6.0, interp_mode="linear", lpf_hz=3600.0, rng=rng)
    elif kind == "chip_tri_bongo":
        f = 280.0 + 110.0 * np.exp(-t * 58.0)
        ph = np.cumsum(f) / SR
        tri = (2.0 * np.abs(2.0 * (ph % 1.0) - 1.0) - 1.0).astype(np.float32)
        sig = _vintage_crush(tri * np.exp(-t * 24.0), down_sr=18000.0, bits=5.0, interp_mode="hold", lpf_hz=2800.0, rng=rng)
    else:  # chip_wood_click
        f = 690.0 * np.exp(-t * 6.0)
        ph = 2 * np.pi * np.cumsum(f) / SR
        sig = np.tanh(np.sin(ph) * 2.5) * np.exp(-t * 48.0)
        sig = _vintage_crush(sig, down_sr=16000.0, bits=6.0, interp_mode="linear", lpf_hz=3200.0, rng=rng)

    sig = _apply_fades(sig.astype(np.float32), attack_ms=1.0, release_ms=20.0)
    st = _apply_micro_room(_to_stereo(sig, spread_ms=0.65, gain_r=0.92), wet=0.11, size=0.85, damp_hz=3400.0)
    return _norm_active_rms(st, target_rms=0.078, max_peak=0.42, active_sec=0.10)


def generate_drums(assets_root: Path, force: bool, rng: np.random.Generator) -> int:
    count = 0
    drums_root = assets_root / "drums"

    # --- KICKS (14 шт: 10 органических/lo-fi + 4 chip_ 8-bit) ---
    k_dir = drums_root / "kick"
    if _should_generate(k_dir, force):
        if force:
            _clear_wavs(k_dir)
        k_dir.mkdir(parents=True, exist_ok=True)
        kick_recipes = [
            ("kick_felt_beater.wav",    dict(f0=48.0, punch_hz=85.0,  punch_rate=42.0, body_decay=9.8,  click_gain=0.22, click_band=(260, 1400),  lpf_hz=1400, drive=1.30, room=0.12)),
            ("kick_dusty_boombap.wav",  dict(f0=44.0, punch_hz=122.0, punch_rate=38.0, body_decay=8.4,  click_gain=0.34, click_band=(400, 2400),  lpf_hz=2100, drive=1.65, room=0.10, crush=(22050, 11))),
            ("kick_sp404_warm.wav",     dict(f0=46.0, punch_hz=104.0, punch_rate=44.0, body_decay=9.2,  click_gain=0.28, click_band=(320, 1800),  lpf_hz=1650, drive=1.75, room=0.07, crush=(18000, 10))),
            ("kick_pillow_muted.wav",   dict(f0=52.0, punch_hz=64.0,  punch_rate=52.0, body_decay=12.5, click_gain=0.18, click_band=(180, 950),   lpf_hz=920,  drive=1.20, room=0.09)),
            ("kick_jazz_room.wav",      dict(f0=55.0, punch_hz=72.0,  punch_rate=46.0, body_decay=10.5, click_gain=0.26, click_band=(300, 1900),  lpf_hz=1850, drive=1.25, room=0.18, sub_mode_gain=0.22)),
            ("kick_mpc_punch.wav",      dict(f0=45.0, punch_hz=135.0, punch_rate=46.0, body_decay=9.0,  click_gain=0.38, click_band=(500, 2800),  lpf_hz=2400, drive=1.60, room=0.08, crush=(24000, 12))),
            ("kick_tape_soft.wav",      dict(f0=50.0, punch_hz=78.0,  punch_rate=40.0, body_decay=10.8, click_gain=0.20, click_band=(220, 1200),  lpf_hz=1150, drive=1.40, room=0.11)),
            ("kick_deep_night.wav",     dict(f0=42.0, punch_hz=92.0,  punch_rate=34.0, body_decay=7.2,  click_gain=0.20, click_band=(280, 1300),  lpf_hz=1250, drive=1.35, room=0.08)),
            ("kick_vinyl_crunch.wav",   dict(f0=49.0, punch_hz=110.0, punch_rate=42.0, body_decay=9.4,  click_gain=0.32, click_band=(450, 2600),  lpf_hz=1950, drive=1.80, room=0.09, crush=(16000, 9.5))),
            ("kick_dry_vintage.wav",    dict(f0=53.0, punch_hz=88.0,  punch_rate=50.0, body_decay=11.8, click_gain=0.30, click_band=(350, 2100),  lpf_hz=1750, drive=1.38, room=0.05)),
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

    # --- SNARES (14 шт: 10 органических/lo-fi + 4 chip_ 8-bit) ---
    s_dir = drums_root / "snare"
    if _should_generate(s_dir, force):
        if force:
            _clear_wavs(s_dir)
        s_dir.mkdir(parents=True, exist_ok=True)
        snare_recipes = [
            ("snare_teatowel_dead.wav",  dict(f0=168.0, body_gain=0.68, wire_gain=0.44, decay=18.5, wire_band=(550, 2900), towel_damp=0.85, room=0.12)),
            ("snare_dusty_boombap.wav",  dict(f0=188.0, body_gain=0.58, wire_gain=0.68, decay=13.5, wire_band=(700, 4400), room=0.14, crush=(22050, 11))),
            ("snare_maple_rimshot.wav",  dict(f0=310.0, body_gain=0.62, wire_gain=0.32, decay=24.0, wire_band=(850, 3900), rim_mode=True, room=0.13)),
            ("snare_cross_stick.wav",    dict(f0=380.0, body_gain=0.72, wire_gain=0.14, decay=34.0, wire_band=(900, 3400), rim_mode=True, room=0.15)),
            ("snare_jazz_brush.wav",     dict(f0=176.0, body_gain=0.32, wire_gain=0.82, decay=11.0, wire_band=(950, 4800), towel_damp=0.35, room=0.18)),
            ("snare_layered_clap.wav",   dict(f0=195.0, body_gain=0.44, wire_gain=0.40, decay=16.0, wire_band=(800, 4100), clap_layers=3, room=0.15)),
            ("snare_sp1200_crunch.wav",  dict(f0=182.0, body_gain=0.56, wire_gain=0.72, decay=14.8, wire_band=(750, 4500), room=0.10, crush=(15000, 9.5))),
            ("snare_ludwig_warm.wav",    dict(f0=172.0, body_gain=0.62, wire_gain=0.60, decay=13.2, wire_band=(650, 4200), room=0.19)),
            ("snare_pillow_soft.wav",    dict(f0=162.0, body_gain=0.64, wire_gain=0.48, decay=17.0, wire_band=(550, 2700), towel_damp=0.70, room=0.13)),
            ("snare_vinyl_snap.wav",     dict(f0=212.0, body_gain=0.48, wire_gain=0.62, decay=19.5, wire_band=(900, 4300), clap_layers=2, room=0.11, crush=(19000, 10))),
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

    # --- HATS (14 шт: 10 органических/lo-fi + 4 chip_ 8-bit) ---
    h_dir = drums_root / "hat"
    if _should_generate(h_dir, force):
        if force:
            _clear_wavs(h_dir)
        h_dir.mkdir(parents=True, exist_ok=True)
        hat_recipes = [
            ("hat_bronze_closed.wav",   dict(base_f=340.0, decay=52.0, band=(4200, 8400), metal_mix=0.62)),
            ("hat_felt_muted.wav",      dict(base_f=310.0, decay=44.0, band=(3200, 6600), metal_mix=0.45)),
            ("hat_jazz_chick.wav",      dict(base_f=380.0, decay=58.0, band=(4500, 8600), metal_mix=0.70)),
            ("hat_loose_wash.wav",      dict(base_f=330.0, decay=24.0, band=(3800, 7800), metal_mix=0.58, dur=0.18)),
            ("hat_dusty_12bit.wav",     dict(base_f=350.0, decay=48.0, band=(3800, 7400), metal_mix=0.55, crush=(18000, 10))),
            ("hat_sand_shaker.wav",     dict(base_f=420.0, decay=26.0, band=(3000, 7200), metal_mix=0.12, shaker_attack_ms=13.0, dur=0.15)),
            ("hat_bamboo_shaker.wav",   dict(base_f=390.0, decay=32.0, band=(2600, 6400), metal_mix=0.15, shaker_attack_ms=10.0, dur=0.14)),
            ("hat_brush_sweep.wav",     dict(base_f=360.0, decay=22.0, band=(2800, 6800), metal_mix=0.18, shaker_attack_ms=16.0, dur=0.17)),
            ("hat_dark_ride_tip.wav",   dict(base_f=295.0, decay=28.0, band=(3400, 7100), metal_mix=0.74, dur=0.18)),
            ("hat_vinyl_micro.wav",     dict(base_f=410.0, decay=64.0, band=(4000, 7600), metal_mix=0.48, crush=(16000, 9.5))),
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

    # --- PERC (14 шт: 10 органических + 4 chip_ 8-bit) ---
    p_dir = drums_root / "perc"
    if _should_generate(p_dir, force):
        if force:
            _clear_wavs(p_dir)
        p_dir.mkdir(parents=True, exist_ok=True)
        perc_kinds = [
            ("perc_wood_clave.wav",     "wood_clave"),
            ("perc_bongo_low.wav",      "bongo_low"),
            ("perc_bongo_high.wav",     "bongo_high"),
            ("perc_finger_snap.wav",    "finger_snap"),
            ("perc_pencil_desk.wav",    "pencil_desk"),
            ("perc_muted_cowbell.wav",  "muted_cowbell"),
            ("perc_mug_rim.wav",        "mug_rim"),
            ("perc_woodblock_warm.wav", "woodblock_warm"),
            ("perc_brush_rim.wav",      "brush_rim_click"),
            ("perc_cassette_tick.wav",  "cassette_tick"),
            ("chip_perc_gb_blip.wav",   "chip_gb_blip"),
            ("chip_perc_soft_coin.wav", "chip_soft_coin"),
            ("chip_perc_tri_bongo.wav", "chip_tri_bongo"),
            ("chip_perc_wood_8bit.wav", "chip_wood_click"),
        ]
        for fname, kind in perc_kinds:
            sf.write(p_dir / fname, _synth_perc(rng, kind), SR, subtype="PCM_16")
            count += 1

    print(f"  [drums] готово: {count} семплов (включая 16 chip_ 8-bit)")
    return count


# ===================== 2. ИНСТРУМЕНТЫ (ФИЗИЧЕСКОЕ МОДЕЛИРОВАНИЕ v2) =====================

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
    """Физическая модель фортепиано: ингармоничность жёсткой струны, 3 унисон-струны,
    двухфазное затухание, войлочный молоточек, резонанс деревянной деки и микро-рум."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR

    # Лёгкий дрейф плёнки для tape_piano
    if tape_wow > 0.0001:
        w_ph = float(rng.uniform(0.0, 2.0 * np.pi))
        t_eff = t + np.float32(tape_wow) * np.sin(2.0 * np.pi * 0.65 * t + w_ph)
    else:
        t_eff = t

    # Коэффициент жёсткости струны B (выше на высоких нотах)
    b_inharm = 0.00015 * ((freq / 261.63) ** 0.75)
    sig = np.zeros(n, dtype=np.float32)
    detunes = (-detune_cents, 0.0, detune_cents * 1.12)
    reg_scale = 0.65 + 0.55 * (freq / 440.0)

    # Спектр молоточка: войлок сильнее гасит верхние обертоны
    rolloff_exp = 1.35 + 1.05 * felt_amount
    for d_idx, dc in enumerate(detunes):
        f_str = freq * (2.0 ** (dc / 1200.0))
        ph_jitter = float(rng.uniform(0.0, 0.35)) if d_idx != 1 else 0.0
        for h in range(1, 9):
            fk = h * f_str * np.sqrt(1.0 + b_inharm * (h ** 2))
            if fk > min(8200.0, lpf_hz * 1.65):
                break
            amp = (1.0 / (h ** rolloff_exp)) * (0.333 if d_idx != 1 else 0.36)
            # Двухфазное затухание: быстрый спад атаки + тёплый долгий хвост деки
            fast_d = (1.65 + 0.75 * (h ** 1.35)) * reg_scale * decay_scale
            slow_d = (0.48 + 0.24 * (h ** 1.25)) * reg_scale * decay_scale
            env = 0.42 * np.exp(-t * fast_d) + 0.58 * np.exp(-t * slow_d)
            sig += np.float32(amp) * np.sin(2.0 * np.pi * np.float32(fk) * t_eff + ph_jitter) * env

    # Войлочный удар молоточка + тихий деревянный стук механики клавиши
    hammer = rng.standard_normal(n).astype(np.float32) * np.exp(-t * (68.0 + 35.0 * felt_amount))
    sos_h = signal.butter(2, [140.0, 1500.0 - 500.0 * felt_amount], btype="band", fs=SR, output="sos")
    key_thump = np.sin(2.0 * np.pi * float(rng.uniform(95.0, 145.0)) * t) * np.exp(-t * 52.0) * 0.06
    sig += signal.sosfilt(sos_h, hammer).astype(np.float32) * np.float32(hammer_gain) + key_thump

    # Резонанс деревянной деки пианино
    sig = _body_resonator(sig, [(125.0, 2.2, 2.0), (275.0, 2.5, 1.8), (640.0, 2.0, 1.2)])
    sos_hp = signal.butter(2, 75.0, btype="high", fs=SR, output="sos")
    sos_lp = signal.butter(2, lpf_hz, btype="low", fs=SR, output="sos")
    sig = signal.sosfilt(sos_hp, sig).astype(np.float32)
    sig = signal.sosfilt(sos_lp, sig).astype(np.float32)

    if drive > 1.02:
        sig = _tube_saturate(sig, drive=drive, bias=0.09)
    if crush is not None:
        sig = _vintage_crush(sig, down_sr=crush[0], bits=crush[1], interp_mode="linear", lpf_hz=lpf_hz, rng=rng)

    sig = _apply_fades(sig, attack_ms=8.5 + 4.0 * felt_amount, release_ms=190.0)
    st = _to_stereo(sig, spread_ms=0.95, gain_r=0.98)
    st = _apply_micro_room(st, wet=room_wet, size=1.05, damp_hz=2800.0)
    return _norm_active_rms(st, target_rms=0.126, max_peak=0.66, active_sec=0.65)


def _synth_ep_note(
    freq: float,
    dur: float,
    rng: np.random.Generator,
    style: str = "rhodes_mk1",
) -> np.ndarray:
    """Физическая модель электропиано: Rhodes MkI, Suitcase Muted, Wurlitzer 200A, Celesta EP и 8/16-bit EP."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    reg = 0.75 + 0.45 * (freq / 440.0)

    if style == "chip_lofi_ep":
        # Мягкий 8/16-bit электропиано (Poké & Chill / SNES vibe)
        ph = 2.0 * np.pi * freq * t
        # Тёплая комбинация треугольника и скруглённого 25%-пульса
        tri = (2.0 / np.pi) * np.arcsin(np.sin(ph))
        pwm = np.tanh(np.sin(ph + 0.35 * np.sin(2.0 * np.pi * 2.2 * t)) * 1.9)
        bell = np.sin(2.0 * np.pi * (freq * 3.0) * t) * np.exp(-t * 11.0) * 0.22
        env = np.exp(-t * (0.95 * reg))
        sig = (0.62 * tri + 0.38 * pwm) * env + bell
        sig = _vintage_crush(sig, down_sr=16000.0, bits=7.5, interp_mode="linear", lpf_hz=3600.0, rng=rng)
        sig = _apply_fades(sig, attack_ms=6.0, release_ms=180.0)
        st = _apply_micro_room(_to_stereo(sig, spread_ms=1.1, gain_r=1.01), wet=0.12, size=0.9, damp_hz=2800.0)
        return _norm_active_rms(st, target_rms=0.122, max_peak=0.62, active_sec=0.60)

    if style == "dream_celesta":
        # Стеклянно-бархатная челеста / dream bell EP
        modes = [(1.0, 1.0, 0.9), (2.0, 0.34, 1.9), (3.005, 0.14, 3.6), (5.40, 0.08, 12.0)]
        sig = np.zeros(n, dtype=np.float32)
        for mult, amp, dec in modes:
            if freq * mult < 7200.0:
                sig += np.float32(amp) * np.sin(2.0 * np.pi * np.float32(freq * mult) * t) * np.exp(-t * (dec * reg))
        mallet = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 140.0) * 0.08
        sos_m = signal.butter(2, [900.0, 3800.0], btype="band", fs=SR, output="sos")
        sig += signal.sosfilt(sos_m, mallet).astype(np.float32)
        sig = _apply_fades(sig, attack_ms=5.0, release_ms=210.0)
        st = _apply_micro_room(_to_stereo(sig, spread_ms=1.4, gain_r=0.98), wet=0.22, size=1.2, damp_hz=3800.0)
        return _norm_active_rms(st, target_rms=0.118, max_peak=0.60, active_sec=0.60)

    is_wurli = "wurli" in style
    is_muted = "muted" in style

    # Модуляция тремоло/вибрато
    trem_rate = 4.6 if is_wurli else 3.6
    trem_depth = 0.055 if not is_muted else 0.030
    trem_l = 1.0 + trem_depth * np.sin(2.0 * np.pi * trem_rate * t)
    trem_r = 1.0 + trem_depth * np.sin(2.0 * np.pi * trem_rate * t + (np.pi if not is_wurli else 0.4))

    # Основной корпус и обертоны язычка (Wurlitzer) или камертона (Rhodes)
    base_dec = (1.35 if is_wurli else 0.80) * (1.25 if is_muted else 1.0) * reg
    if is_wurli:
        # Wurlitzer 200A: более выраженные 2-я и 3-я гармоники ("деревянный" барк)
        bark = 0.34 * np.sin(2.0 * np.pi * 3.0 * freq * t) * np.exp(-t * (4.8 * reg))
        body = (
            1.00 * np.sin(2.0 * np.pi * freq * t) * np.exp(-t * base_dec)
            + 0.32 * np.sin(2.0 * np.pi * 2.0 * freq * t) * np.exp(-t * (base_dec * 1.9))
            + bark
            + (0.10 if not is_muted else 0.04) * np.sin(2.0 * np.pi * 5.0 * freq * t) * np.exp(-t * 14.0)
        )
        bell = np.zeros(n, dtype=np.float32)
    else:
        # Fender Rhodes: чистый колокольчик tine на ~6.25x (негармоническая мода стержня)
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

    # Нелинейность электромагнитного датчика (асимметрия)
    sig = _tube_saturate(body + bell, drive=(1.42 if is_wurli else 1.24), bias=0.14)
    cut = 2800.0 if is_muted else (3900.0 if is_wurli else 4600.0)
    sos_lp = signal.butter(2, cut, btype="low", fs=SR, output="sos")
    sig = signal.sosfilt(sos_lp, sig).astype(np.float32)
    sig = _apply_fades(sig, attack_ms=7.0, release_ms=190.0)

    st = np.stack([sig * trem_l, sig * trem_r], axis=1).astype(np.float32)
    st = _apply_micro_room(st, wet=(0.11 if is_muted else 0.16), size=1.0, damp_hz=3000.0)
    return _norm_active_rms(st, target_rms=0.122, max_peak=0.62, active_sec=0.65)


def _karplus_strong_exact(
    freq: float,
    dur: float,
    rng: np.random.Generator,
    damp_gain: float = 0.9962,
    lp_alpha: float = 0.42,
    pluck_pos: float = 0.28,
    exc_lpf_mult: float = 4.5,
) -> np.ndarray:
    """Точный Karplus-Strong с дробной задержкой Thiran 1-го порядка в одном C-вызове lfilter.
    Погрешность строя < 1 цента по всему грифу!"""
    n = int(dur * SR)
    exact_period = SR / freq
    d_int = max(4, int(np.floor(exact_period - lp_alpha - 0.15)))
    delta = exact_period - d_int - lp_alpha
    c_ap = float(np.clip((1.0 - delta) / (1.0 + delta), -0.45, 0.82))

    # Начальное возбуждение щипком (длина = 1 период)
    p_len = max(8, d_int + 2)
    exc = rng.standard_normal(p_len).astype(np.float64)
    exc -= np.mean(exc)
    cut = min(SR * 0.42, max(650.0, freq * exc_lpf_mult))
    sos_e = signal.butter(2, cut, btype="low", fs=SR, output="sos")
    exc = signal.sosfilt(sos_e, exc)

    # Comb-фильтр позиции щипка (у грифа теплее, у бриджа острее)
    comb_lag = max(1, min(p_len - 1, int(round(pluck_pos * exact_period))))
    exc_comb = exc.copy()
    exc_comb[comb_lag:] -= 0.72 * exc[:-comb_lag]
    # Плавная огибающая импульса щипка
    exc_comb *= np.hanning(p_len)

    x = np.zeros(n, dtype=np.float64)
    x[:p_len] = exc_comb

    # Передаточная функция: (1 + c*z^-1)*Y - g*((1-a)+a*z^-1)*(c+z^-1)*z^-D*Y = (1 + c*z^-1)*X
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
    """Живые щипковые инструменты: нейлон, приглушённый нейлон, джазовая полуакустика,
    palm-mute, калимба/вибрафон и мягкий 8-bit плак."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR

    if style == "kalimba_vibe":
        # Модальная калимба / мягкий вибрафон (негармонические моды язычка + полая тыква)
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
        sig = _body_resonator(sig, [(260.0, 2.8, 3.2), (520.0, 2.4, 1.8)])
        sig = _apply_fades(sig, attack_ms=3.5, release_ms=180.0)
        st = _apply_micro_room(_to_stereo(sig, spread_ms=1.1, gain_r=0.97), wet=0.18, size=1.0, damp_hz=3400.0)
        return _norm_active_rms(st, target_rms=0.120, max_peak=0.62, active_sec=0.55)

    if style == "chip_arp_pluck":
        # Мягкий 8-bit пульс-плак с изменением скважности (duty envelope)
        ph = (freq * t) % 1.0
        duty = 0.25 + 0.20 * np.exp(-t * 7.5)
        raw = np.where(ph < duty, 1.0, -1.0).astype(np.float32)
        env = np.exp(-t * (2.6 + freq / 700.0))
        sig = raw * env
        sig = _vintage_crush(sig, down_sr=18000.0, bits=6.5, interp_mode="linear", lpf_hz=min(3400.0, freq * 5.0), rng=rng)
        sig = _apply_fades(sig, attack_ms=4.0, release_ms=140.0)
        st = _apply_micro_room(_to_stereo(sig, spread_ms=0.9, gain_r=0.98), wet=0.14, size=0.95, damp_hz=2800.0)
        return _norm_active_rms(st, target_rms=0.118, max_peak=0.60, active_sec=0.45)

    # Настройки точного Karplus-Strong под каждый гитарный тембр
    cfg = {
        "nylon_finger":      dict(damp=0.9964, lp=0.44, pos=0.28, exc=4.2, lpf=3900, room=0.16, drive=1.08,
                                  body=[(105.0, 2.8, 3.2), (215.0, 3.0, 2.4), (440.0, 2.2, 1.5)], finger=0.11),
        "nylon_muted":       dict(damp=0.9885, lp=0.48, pos=0.33, exc=3.0, lpf=2500, room=0.13, drive=1.08,
                                  body=[(110.0, 2.6, 3.0), (225.0, 2.8, 2.2)], finger=0.15),
        "jazz_hollowbody":   dict(damp=0.9968, lp=0.42, pos=0.24, exc=3.8, lpf=3100, room=0.14, drive=1.36,
                                  body=[(145.0, 2.2, 2.4), (360.0, 2.0, 2.2), (780.0, 1.8, -1.5)], finger=0.07),
        "jazz_palm_muted":   dict(damp=0.9860, lp=0.49, pos=0.30, exc=2.8, lpf=2150, room=0.11, drive=1.32,
                                  body=[(150.0, 2.2, 2.6), (340.0, 2.2, 1.8)], finger=0.14),
    }[style]

    # Частотно-зависимое затухание (высокие ноты затухают естественнее быстрее)
    damp_eff = float(np.clip(cfg["damp"] - (freq - 180.0) / 260_000.0, 0.972, 0.9972))
    sig = _karplus_strong_exact(
        freq, dur, rng,
        damp_gain=damp_eff,
        lp_alpha=cfg["lp"],
        pluck_pos=cfg["pos"],
        exc_lpf_mult=cfg["exc"],
    )

    # Призвук подушечки пальца / медиатора
    finger = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 155.0)
    sos_f = signal.butter(2, [350.0, 2200.0], btype="band", fs=SR, output="sos")
    sig = sig + signal.sosfilt(sos_f, finger).astype(np.float32) * np.float32(cfg["finger"] * np.max(np.abs(sig) + 1e-6))

    # Резонанс деревянного корпуса + мягкий EQ
    sig = _body_resonator(sig, cfg["body"])
    sos_bp = signal.butter(2, [95.0, cfg["lpf"]], btype="band", fs=SR, output="sos")
    sig = signal.sosfilt(sos_bp, sig).astype(np.float32)
    sig = _tube_saturate(sig, drive=cfg["drive"], bias=0.10)
    sig = _apply_fades(sig, attack_ms=4.5, release_ms=180.0)

    st = _apply_micro_room(_to_stereo(sig, spread_ms=0.85, gain_r=0.97), wet=cfg["room"], size=0.95, damp_hz=2900.0)
    return _norm_active_rms(st, target_rms=0.122, max_peak=0.64, active_sec=0.55)


def _synth_bass_note(freq: float, dur: float, rng: np.random.Generator, style: str) -> np.ndarray:
    """Физическая модель баса: контрабас pizzicato (KS + дека), P-Bass с поролоном,
    flatwound jazz bass и 8-bit NES triangle sub."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR

    if style == "chip_triangle_sub":
        p_env = 1.0 + 0.010 * np.exp(-t * 50.0)
        ph = np.cumsum(freq * p_env, dtype=np.float64) / SR
        tri = (2.0 * np.abs(2.0 * (ph % 1.0) - 1.0) - 1.0).astype(np.float32)
        sub = np.sin(2.0 * np.pi * ph).astype(np.float32)
        sig = (0.68 * tri + 0.32 * sub) * np.exp(-t * 0.82)
        sig = _vintage_crush(sig, down_sr=22050.0, bits=5.0, interp_mode="linear", lpf_hz=950.0, rng=rng)
        sig = _apply_fades(sig, attack_ms=8.0, release_ms=150.0)
        return _norm_active_rms(_to_stereo(sig), target_rms=0.168, max_peak=0.76, active_sec=0.55)

    if style == "upright_wood":
        # Контрабас pizzicato: точный KS + большой деревянный корпус + шлепок пальца о гриф
        ks = _karplus_strong_exact(freq, dur, rng, damp_gain=0.9925, lp_alpha=0.47, pluck_pos=0.22, exc_lpf_mult=3.6)
        # Поддерживаем стабильный фундаментал для ровного низа в миксе
        p_env = 1.0 + 0.014 * np.exp(-t * 38.0)
        ph = (2.0 * np.pi * np.cumsum(freq * p_env, dtype=np.float64) / SR).astype(np.float32)
        fund = np.sin(ph) * np.exp(-t * 1.15)
        ks_n = ks / (float(np.max(np.abs(ks))) + 1e-6)
        wood_tap = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 115.0)
        sos_w = signal.butter(2, [220.0, 1250.0], btype="band", fs=SR, output="sos")
        sig = 0.56 * ks_n + 0.44 * fund + signal.sosfilt(sos_w, wood_tap).astype(np.float32) * 0.14
        sig = _body_resonator(sig, [(72.0, 2.2, 2.5), (145.0, 2.4, 2.2), (310.0, 2.2, 1.4)])
        sos_lp = signal.butter(2, 1450.0, btype="low", fs=SR, output="sos")
        sig = _tube_saturate(signal.sosfilt(sos_lp, sig).astype(np.float32), drive=1.22, bias=0.08)
        sig = _apply_fades(sig, attack_ms=9.0, release_ms=170.0)
        st = _apply_micro_room(_to_stereo(sig, spread_ms=0.25), wet=0.08, size=0.9, damp_hz=1200.0)
        return _norm_active_rms(st, target_rms=0.168, max_peak=0.76, active_sec=0.55)

    # P-Bass foam muted или Jazz Flatwound
    is_foam = (style == "pbass_foam_muted")
    p_env = 1.0 + (0.011 if is_foam else 0.008) * np.exp(-t * 48.0)
    ph = (2.0 * np.pi * np.cumsum(freq * p_env, dtype=np.float64) / SR).astype(np.float32)
    base_dec = 1.38 if is_foam else 0.78
    sig = (
        1.00 * np.sin(ph) * np.exp(-t * base_dec)
        + (0.44 if is_foam else 0.56) * np.sin(2.0 * ph) * np.exp(-t * (base_dec * 1.9))
        + (0.16 if is_foam else 0.26) * np.sin(3.0 * ph) * np.exp(-t * (base_dec * 3.4))
        + (0.06 if is_foam else 0.12) * np.sin(4.0 * ph) * np.exp(-t * (base_dec * 5.8))
    )
    # Мягкий толчок пальца по струне
    thump = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 130.0)
    sos_th = signal.butter(2, [160.0, 900.0], btype="band", fs=SR, output="sos")
    sig += signal.sosfilt(sos_th, thump).astype(np.float32) * (0.16 if is_foam else 0.10)

    sig = _tube_saturate(sig, drive=(1.40 if is_foam else 1.28), bias=0.12)
    sos_lp = signal.butter(2, (880.0 if is_foam else 1350.0), btype="low", fs=SR, output="sos")
    sig = signal.sosfilt(sos_lp, sig).astype(np.float32)
    sig = _apply_fades(sig, attack_ms=8.5, release_ms=160.0)
    return _norm_active_rms(_to_stereo(sig), target_rms=0.168, max_peak=0.76, active_sec=0.55)


def generate_instruments(assets_root: Path, force: bool, rng: np.random.Generator) -> int:
    """Генерирует 22 мультисемпловых пака (шаг 2 полутона, 18 органических + 4 chip_ 8-bit)."""
    count = 0
    inst_root = assets_root / "instruments"
    keys_range = range(44, 85, 2)   # 21 нота (Ab2..C6, макс. питч-шифт ±1 полутон!)
    gtr_range = range(46, 85, 2)    # 20 нот (Bb2..C6)
    bass_range = range(32, 61, 2)   # 15 нот (Ab1..C4)

    pack_specs = [
        # --- FELT PIANO (6 паков) ---
        ("felt_piano", "felt_intimate",    keys_range, 2.8, lambda f: _synth_piano_note(f, 2.8, rng, felt_amount=0.88, detune_cents=1.4, decay_scale=1.05, lpf_hz=3400, hammer_gain=0.18, room_wet=0.15)),
        ("felt_piano", "upright_muted",    keys_range, 2.5, lambda f: _synth_piano_note(f, 2.5, rng, felt_amount=0.95, detune_cents=1.8, decay_scale=1.35, lpf_hz=2600, hammer_gain=0.22, room_wet=0.12)),
        ("felt_piano", "upright_dusty",    keys_range, 2.7, lambda f: _synth_piano_note(f, 2.7, rng, felt_amount=0.55, detune_cents=4.2, decay_scale=1.10, lpf_hz=3900, hammer_gain=0.16, room_wet=0.16, drive=1.32)),
        ("felt_piano", "grand_soft_room",  keys_range, 3.0, lambda f: _synth_piano_note(f, 3.0, rng, felt_amount=0.35, detune_cents=1.1, decay_scale=0.88, lpf_hz=4900, hammer_gain=0.11, room_wet=0.20)),
        ("felt_piano", "tape_piano_lofi",  keys_range, 2.7, lambda f: _synth_piano_note(f, 2.7, rng, felt_amount=0.72, detune_cents=2.6, decay_scale=1.05, lpf_hz=3100, hammer_gain=0.14, room_wet=0.14, tape_wow=0.0014, drive=1.38, crush=(22050, 11.5))),
        ("felt_piano", "chip_snes_piano",  keys_range, 2.5, lambda f: _synth_piano_note(f, 2.5, rng, felt_amount=0.60, detune_cents=1.5, decay_scale=1.15, lpf_hz=3300, hammer_gain=0.10, room_wet=0.12, drive=1.15, crush=(15000, 8.5))),

        # --- RHODES / ELECTRIC PIANO (6 паков) ---
        ("rhodes", "rhodes_mk1_warm",      keys_range, 2.8, lambda f: _synth_ep_note(f, 2.8, rng, "rhodes_mk1")),
        ("rhodes", "rhodes_muted_pillow",  keys_range, 2.6, lambda f: _synth_ep_note(f, 2.6, rng, "rhodes_muted")),
        ("rhodes", "wurlitzer_200a",       keys_range, 2.6, lambda f: _synth_ep_note(f, 2.6, rng, "wurlitzer")),
        ("rhodes", "wurlitzer_muted",      keys_range, 2.4, lambda f: _synth_ep_note(f, 2.4, rng, "wurlitzer_muted")),
        ("rhodes", "dream_celesta_ep",     keys_range, 2.7, lambda f: _synth_ep_note(f, 2.7, rng, "dream_celesta")),
        ("rhodes", "chip_lofi_ep",         keys_range, 2.6, lambda f: _synth_ep_note(f, 2.6, rng, "chip_lofi_ep")),

        # --- GUITAR / PLUCK (6 паков) ---
        ("guitar", "nylon_finger",         gtr_range,  2.6, lambda f: _synth_guitar_note(f, 2.6, rng, "nylon_finger")),
        ("guitar", "nylon_muted",          gtr_range,  2.1, lambda f: _synth_guitar_note(f, 2.1, rng, "nylon_muted")),
        ("guitar", "jazz_hollowbody",      gtr_range,  2.6, lambda f: _synth_guitar_note(f, 2.6, rng, "jazz_hollowbody")),
        ("guitar", "jazz_palm_muted",      gtr_range,  2.0, lambda f: _synth_guitar_note(f, 2.0, rng, "jazz_palm_muted")),
        ("guitar", "kalimba_vibe",         gtr_range,  2.4, lambda f: _synth_guitar_note(f, 2.4, rng, "kalimba_vibe")),
        ("guitar", "chip_arp_pluck",       gtr_range,  2.0, lambda f: _synth_guitar_note(f, 2.0, rng, "chip_arp_pluck")),

        # --- BASS (4 пака) ---
        ("bass", "upright_wood",           bass_range, 2.4, lambda f: _synth_bass_note(f, 2.4, rng, "upright_wood")),
        ("bass", "pbass_foam_muted",       bass_range, 2.2, lambda f: _synth_bass_note(f, 2.2, rng, "pbass_foam_muted")),
        ("bass", "jazz_flatwound",         bass_range, 2.5, lambda f: _synth_bass_note(f, 2.5, rng, "jazz_flatwound")),
        ("bass", "chip_triangle_sub",      bass_range, 2.2, lambda f: _synth_bass_note(f, 2.2, rng, "chip_triangle_sub")),
    ]

    for cat, pack_name, midi_range, _dur, fn in pack_specs:
        pack_dir = inst_root / cat / pack_name
        if not _should_generate(pack_dir, force):
            continue
        if force:
            _clear_wavs(pack_dir)
        pack_dir.mkdir(parents=True, exist_ok=True)
        notes_list = list(midi_range)
        for midi in notes_list:
            wav = fn(_midi_to_hz(midi))
            fname = f"m{midi:03d}_{_midi_to_name(midi)}.wav"
            sf.write(pack_dir / fname, wav, SR, subtype="PCM_16")
            count += 1
        print(f"  [inst] {cat}/{pack_name}: {len(notes_list)} нот")

    return count


# ===================== 3. AMBIENCE (24 БЕСШОВНЫХ СТЕРЕО-ЛУПА) =====================

def generate_ambience(assets_root: Path, force: bool, rng: np.random.Generator) -> int:
    count = 0
    amb_root = assets_root / "ambience"
    loop_sec = 16.0
    raw_n = int((loop_sec + 3.5) * SR)
    t = np.arange(raw_n, dtype=np.float32) / SR

    def stereo_band_pink(lo: float, hi: float, rms: float) -> np.ndarray:
        l = _pink_noise(raw_n, rng)
        r = _pink_noise(raw_n, rng)
        sos = signal.butter(2, [lo, hi], btype="band", fs=SR, output="sos")
        st = np.stack([signal.sosfilt(sos, l), signal.sosfilt(sos, r)], axis=1).astype(np.float32)
        return _norm_active_rms(st, rms, 0.42, active_sec=None)

    def add_micro_droplets(st: np.ndarray, n_drops: int, f_range: tuple[float, float], amp_range: tuple[float, float]) -> np.ndarray:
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

    amb_recipes: dict[str, list[tuple[str, callable]]] = {
        "rain": [
            ("rain_window_soft.wav",  lambda: add_micro_droplets(stereo_band_pink(260, 2100, 0.032) * (0.88 + 0.12 * np.sin(2 * np.pi * 0.13 * t))[:, None], 160, (900, 2200), (0.008, 0.024))),
            ("rain_porch_steady.wav", lambda: add_micro_droplets(stereo_band_pink(220, 2600, 0.036) * (0.85 + 0.15 * np.sin(2 * np.pi * 0.09 * t))[:, None], 260, (700, 1900), (0.010, 0.030))),
            ("rain_night_distant.wav",lambda: stereo_band_pink(200, 1550, 0.030) * (0.82 + 0.18 * np.sin(2 * np.pi * 0.11 * t))[:, None]),
        ],
        "cafe": [
            ("cafe_warm_murmur.wav",  lambda: stereo_band_pink(220, 1750, 0.030) * (0.78 + 0.22 * np.sin(2 * np.pi * 0.21 * t) * np.cos(2 * np.pi * 0.08 * t))[:, None]),
            ("cafe_evening_quiet.wav",lambda: add_micro_droplets(stereo_band_pink(240, 1600, 0.026), 28, (1400, 2600), (0.006, 0.016))),
            ("cafe_rainy_glass.wav",  lambda: stereo_band_pink(240, 1950, 0.031) * (0.84 + 0.16 * np.sin(2 * np.pi * 0.16 * t))[:, None]),
        ],
        "forest": [
            ("forest_breeze_leaves.wav", lambda: stereo_band_pink(320, 2900, 0.028) * (0.65 + 0.35 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.14 * t)))[:, None]),
            ("forest_dusk_calm.wav",     lambda: stereo_band_pink(260, 2200, 0.026) * (0.76 + 0.24 * np.sin(2 * np.pi * 0.11 * t))[:, None]),
            ("forest_pine_wind.wav",     lambda: stereo_band_pink(220, 1850, 0.028) * (0.62 + 0.38 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.09 * t)))[:, None]),
        ],
        "city": [
            ("city_night_hum.wav",       lambda: stereo_band_pink(140, 1350, 0.030) * (0.84 + 0.16 * np.sin(2 * np.pi * 0.08 * t))[:, None]),
            ("city_tokyo_drizzle.wav",   lambda: add_micro_droplets(stereo_band_pink(180, 1700, 0.030), 90, (800, 1800), (0.006, 0.018))),
            ("city_distant_avenue.wav",  lambda: stereo_band_pink(150, 1450, 0.028) * (0.76 + 0.24 * np.sin(2 * np.pi * 0.12 * t))[:, None]),
        ],
        "sea": [
            ("sea_slow_surf.wav",   lambda: stereo_band_pink(180, 1850, 0.034) * (0.38 + 0.62 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.125 * t)) ** 1.4)[:, None]),
            ("sea_night_tide.wav",  lambda: stereo_band_pink(160, 1500, 0.030) * (0.45 + 0.55 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.10 * t + 0.8)))[:, None]),
            ("sea_harbor_air.wav",  lambda: stereo_band_pink(210, 1700, 0.028) * (0.58 + 0.42 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.15 * t)))[:, None]),
        ],
        "wind": [
            ("wind_window_draft.wav",  lambda: stereo_band_pink(190, 1350, 0.028) * (0.52 + 0.48 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.11 * t)))[:, None]),
            ("wind_autumn_trees.wav",  lambda: stereo_band_pink(240, 1750, 0.028) * (0.58 + 0.42 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.14 * t)))[:, None]),
            ("wind_rooftop_night.wav", lambda: stereo_band_pink(165, 1150, 0.027) * (0.60 + 0.40 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.09 * t)))[:, None]),
        ],
        "fire": [
            ("fire_hearth_warm.wav",    lambda: add_micro_droplets(stereo_band_pink(160, 1300, 0.028), 85, (1400, 3800), (0.015, 0.045))),
            ("fire_embers_soft.wav",    lambda: add_micro_droplets(stereo_band_pink(180, 1150, 0.024), 55, (1600, 4000), (0.012, 0.036))),
            ("fire_cabin_crackles.wav", lambda: add_micro_droplets(stereo_band_pink(170, 1450, 0.030), 120, (1200, 3600), (0.018, 0.052))),
        ],
        "vinyl": [
            ("vinyl_dust_warm.wav",     lambda: add_micro_droplets(stereo_band_pink(260, 4800, 0.018), 110, (2200, 5200), (0.008, 0.028))),
            ("vinyl_crate_old.wav",     lambda: add_micro_droplets(stereo_band_pink(240, 5400, 0.022), 170, (2000, 5600), (0.010, 0.036))),
            ("vinyl_tape_hiss.wav",     lambda: add_micro_droplets(stereo_band_pink(320, 4200, 0.016), 55, (2400, 4800), (0.005, 0.018))),
        ],
    }

    for cat, items in amb_recipes.items():
        folder = amb_root / cat
        if not _should_generate(folder, force):
            continue
        if force:
            _clear_wavs(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for fname, builder in items:
            raw = builder()
            loop = _make_seamless_loop(raw, loop_sec=loop_sec, xfade_sec=3.0)
            rms_tgt = 0.034 if cat == "vinyl" else 0.030
            loop = _norm_active_rms(loop, rms_tgt, max_peak=0.38, active_sec=None)
            sf.write(folder / fname, loop, SR, subtype="PCM_16")
            count += 1

    print(f"  [ambience] готово: {count} бесшовных стерео-лупов")
    return count


# ===================== 4. FOLEY (30 ONE-SHOT ДЕТАЛЕЙ, 0 NaN) =====================

def generate_foley(assets_root: Path, force: bool, rng: np.random.Generator) -> int:
    count = 0
    foley_root = assets_root / "foley"

    def save_cat(cat: str, entries: list[tuple[str, np.ndarray]]) -> None:
        nonlocal count
        folder = foley_root / cat
        if not _should_generate(folder, force):
            return
        if force:
            _clear_wavs(folder)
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
        return _norm_active_rms(_apply_micro_room(_to_stereo(sig, 0.4), wet=0.10), 0.105, 0.50, active_sec=0.35)

    def mk_sleeve(dur: float = 0.78) -> np.ndarray:
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float32) / SR
        env = np.maximum(0.0, np.sin(np.pi * np.clip(t / dur, 0.0, 1.0))) ** 1.4
        noise = _pink_noise(n, rng) * env
        sos = signal.butter(2, [450.0, 3400.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, noise).astype(np.float32)
        return _norm_active_rms(_to_stereo(sig, 1.2, 0.94), 0.075, 0.38, active_sec=None)

    def mk_needle_drop() -> np.ndarray:
        n = int(1.05 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        drop = np.sin(2 * np.pi * 76.0 * t) * np.exp(-np.maximum(0.0, t - 0.09) * 20.0) * (t >= 0.09)
        hiss = _pink_noise(n, rng) * np.clip((t - 0.08) / 0.14, 0.0, 1.0) * np.exp(-t * 2.1) * 0.25
        sig = (drop * 0.48 + hiss).astype(np.float32)
        return _norm_active_rms(_to_stereo(sig, 0.6), 0.088, 0.46, active_sec=0.5)

    def mk_cup_clink(f1: float, f2: float) -> np.ndarray:
        n = int(0.62 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        sig = (
            np.sin(2 * np.pi * f1 * t) * np.exp(-t * 17.0)
            + 0.52 * np.sin(2 * np.pi * f2 * t) * np.exp(-t * 25.0)
            + 0.20 * np.sin(2 * np.pi * (f2 * 1.48) * t) * np.exp(-t * 36.0)
        ).astype(np.float32)
        return _norm_active_rms(_apply_micro_room(_to_stereo(sig, 1.1, 0.93), wet=0.18), 0.075, 0.40, active_sec=0.3)

    def mk_thunder(dur: float = 3.2, peak_t: float = 0.42) -> np.ndarray:
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float32) / SR
        env = np.clip(t / peak_t, 0.0, 1.0) * np.exp(-np.maximum(0.0, t - peak_t * 0.85) * 1.25)
        rumble = _brown_noise(n, rng) * env * (0.72 + 0.28 * np.sin(2 * np.pi * 1.45 * t))
        sos = signal.butter(2, [42.0, 240.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, rumble).astype(np.float32)
        return _norm_active_rms(_to_stereo(sig, 3.8, 0.94), 0.095, 0.44, active_sec=None)

    def mk_wave_wash(dur: float = 2.8) -> np.ndarray:
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float32) / SR
        env = np.maximum(0.0, np.sin(np.pi * np.clip(t / dur, 0.0, 1.0))) ** 1.7
        wash = _pink_noise(n, rng) * env
        sos = signal.butter(2, [190.0, 1850.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, wash).astype(np.float32)
        return _norm_active_rms(_to_stereo(sig, 2.5, 0.96), 0.078, 0.38, active_sec=None)

    def mk_bird(f_base: float, f_mod: float) -> np.ndarray:
        n = int(1.15 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        f_b = f_base + f_mod * np.sin(2 * np.pi * 4.4 * t)
        env = (np.exp(-((t - 0.26) / 0.075) ** 2) + 0.72 * np.exp(-((t - 0.64) / 0.095) ** 2)).astype(np.float32)
        sig = (np.sin(2 * np.pi * np.cumsum(f_b) / SR) * env).astype(np.float32)
        return _norm_active_rms(_apply_micro_room(_to_stereo(sig, 2.2, 0.89), wet=0.24), 0.068, 0.34, active_sec=None)

    def mk_cicada() -> np.ndarray:
        n = int(1.8 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        env = (np.maximum(0.0, np.sin(np.pi * np.clip(t / 1.8, 0.0, 1.0))) ** 1.5) * (
            0.42 + 0.58 * (0.5 + 0.5 * np.sin(2 * np.pi * 8.5 * t))
        )
        sig = (_pink_noise(n, rng) * env).astype(np.float32)
        sos = signal.butter(3, [3200.0, 5600.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, sig).astype(np.float32)
        return _norm_active_rms(_to_stereo(sig, 1.8, 0.92), 0.055, 0.28, active_sec=None)

    def mk_wood_pop(t1: float, t2: float) -> np.ndarray:
        n = int(0.48 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        pop = rng.standard_normal(n).astype(np.float32) * (
            np.exp(-np.abs(t - t1) * 155.0) + 0.62 * np.exp(-np.abs(t - t2) * 175.0)
        )
        sos = signal.butter(2, [520.0, 4100.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, pop).astype(np.float32)
        return _norm_active_rms(_apply_micro_room(_to_stereo(sig, 0.9), wet=0.12), 0.095, 0.46, active_sec=0.35)

    def mk_wind_chime() -> np.ndarray:
        n = int(1.6 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        sig = np.zeros(n, dtype=np.float32)
        for off_s, f_c in ((0.05, 1174.7), (0.28, 1396.9), (0.54, 1760.0)):
            off = int(off_s * SR)
            tl = t[: n - off]
            sig[off:] += (np.sin(2 * np.pi * f_c * tl) * np.exp(-tl * 2.8) * 0.55).astype(np.float32)
        return _norm_active_rms(_apply_micro_room(_to_stereo(sig, 1.8, 0.90), wet=0.25), 0.065, 0.34, active_sec=None)

    def mk_train_distant() -> np.ndarray:
        n = int(2.6 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        env = np.maximum(0.0, np.sin(np.pi * np.clip(t / 2.6, 0.0, 1.0))) ** 1.3
        rhythm = 0.72 + 0.28 * np.sin(2 * np.pi * 2.6 * t)
        sig = _brown_noise(n, rng) * env * rhythm
        sos = signal.butter(2, [90.0, 620.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, sig).astype(np.float32)
        return _norm_active_rms(_to_stereo(sig, 2.8, 0.93), 0.082, 0.38, active_sec=None)

    save_cat("cassette", [
        ("deck_play_click.wav",  mk_cassette_click(0.04, 0.13, 118.0)),
        ("deck_stop_latch.wav",  mk_cassette_click(0.03, 0.11, 96.0)),
        ("tape_motor_whir.wav",  mk_sleeve(0.65)),
        ("tape_case_close.wav",  mk_cassette_click(0.05, 0.16, 142.0)),
    ])
    save_cat("vinyl", [
        ("needle_drop_warm.wav",    mk_needle_drop()),
        ("record_sleeve_slide.wav", mk_sleeve(0.75)),
        ("stylus_lift_soft.wav",    mk_cassette_click(0.04, 0.18, 84.0)),
        ("vinyl_leadin_hiss.wav",   mk_sleeve(0.95)),
    ])
    save_cat("cafe", [
        ("cup_clink_ceramic.wav", mk_cup_clink(1720.0, 3180.0)),
        ("spoon_stir_soft.wav",   mk_cup_clink(2180.0, 3840.0)),
        ("page_turn_cafe.wav",    mk_sleeve(0.70)),
        ("book_page_flip.wav",    mk_sleeve(0.58)),
    ])
    save_cat("rain", [
        ("distant_thunder_low.wav",  mk_thunder(3.2, 0.42)),
        ("distant_thunder_soft.wav", mk_thunder(2.8, 0.55)),
        ("window_drop_tap.wav",      mk_cup_clink(980.0, 1850.0)),
        ("gutter_water_drip.wav",    mk_cup_clink(1180.0, 2120.0)),
    ])
    save_cat("fire", [
        ("wood_pop_hearth.wav",  mk_wood_pop(0.08, 0.21)),
        ("ember_spark_snap.wav", mk_wood_pop(0.05, 0.16)),
        ("log_settle_soft.wav",  mk_wood_pop(0.10, 0.28)),
    ])
    save_cat("forest", [
        ("soft_bird_morning.wav", mk_bird(2350.0, 360.0)),
        ("distant_dove_call.wav", mk_bird(1680.0, 180.0)),
        ("evening_cicada.wav",    mk_cicada()),
        ("bamboo_wind_chime.wav", mk_wind_chime()),
    ])
    save_cat("city", [
        ("distant_train_hum.wav", mk_train_distant()),
        ("subway_air_whoosh.wav", mk_wave_wash(2.2)),
        ("night_wind_chime.wav",  mk_wind_chime()),
        ("crosswalk_soft_tap.wav",mk_cup_clink(1520.0, 2650.0)),
    ])
    save_cat("sea", [
        ("soft_wave_wash.wav",    mk_wave_wash(2.9)),
        ("harbor_ripple.wav",     mk_wave_wash(2.1)),
        ("distant_gull_soft.wav", mk_bird(1920.0, 290.0)),
    ])

    print(f"  [foley] готово: {count} one-shot деталей")
    return count


# ===================== 5. VOX (LO-FI ФРАЗЫ ЧЕРЕЗ EDGE-TTS, ОПЦИОНАЛЬНО) =====================

VOX_PHRASES: dict[str, list[tuple[str, str, str, str, str]]] = {
    "night": [
        ("en_night_01", "en-US-AndrewNeural", "-18%", "-4Hz", "The city sleeps, while the streetlights stay awake."),
        ("en_night_02", "en-GB-SoniaNeural",  "-16%", "-2Hz", "Midnight coffee and a quiet window."),
        ("en_night_03", "en-US-AvaNeural",    "-18%", "-3Hz", "Sometimes silence says everything you needed to hear."),
        ("en_night_04", "en-US-BrianNeural",  "-20%", "-5Hz", "Slow down. There is nowhere else to be tonight."),
        ("en_night_05", "en-GB-RyanNeural",   "-18%", "-3Hz", "Just rain on the glass and tape turning slowly."),
    ],
    "tokyo": [
        ("ja_tokyo_01", "ja-JP-NanamiNeural", "-16%", "-2Hz", "夜の東京は、少しだけ優しい。"),
        ("ja_tokyo_02", "ja-JP-KeitaNeural",  "-18%", "-3Hz", "雨の音を聞きながら、ゆっくり深呼吸しよう。"),
        ("ja_tokyo_03", "ja-JP-NanamiNeural", "-18%", "-2Hz", "終電のあとの静かな街。"),
        ("ja_tokyo_04", "ja-JP-KeitaNeural",  "-16%", "-3Hz", "今夜は急がなくていいよ。"),
        ("ja_tokyo_05", "ja-JP-NanamiNeural", "-15%", "-2Hz", "ネオンの光が濡れた道に揺れている。"),
    ],
    "cozy": [
        ("fr_cozy_01", "fr-FR-DeniseNeural", "-16%", "-2Hz", "Un café chaud, la pluie dehors, et le temps qui s'arrête."),
        ("fr_cozy_02", "fr-FR-HenriNeural",  "-18%", "-3Hz", "Rien ne presse ce soir. Respire doucement."),
        ("fr_cozy_03", "fr-FR-DeniseNeural", "-18%", "-2Hz", "Les pages tournent au rythme du vinyle."),
        ("en_cozy_04", "en-GB-SoniaNeural",  "-16%", "-2Hz", "Warm lamp light, old records, and a gentle breeze."),
        ("en_cozy_05", "en-US-AndrewNeural", "-18%", "-4Hz", "Stay right here for a little while."),
    ],
    "dreamy": [
        ("en_dream_01", "en-US-AvaNeural",   "-20%", "-3Hz", "Drifting somewhere between yesterday and tomorrow."),
        ("en_dream_02", "en-GB-SoniaNeural", "-18%", "-2Hz", "Floating softly above the clouds."),
        ("en_dream_03", "en-US-BrianNeural", "-20%", "-4Hz", "Every memory sounds warmer on old tape."),
        ("en_dream_04", "en-US-AvaNeural",   "-18%", "-2Hz", "Close your eyes and let the melody carry you."),
        ("en_dream_05", "en-GB-RyanNeural",  "-18%", "-3Hz", "Soft light before the morning begins."),
    ],
}


def _read_audio_any(path: Path) -> np.ndarray:
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        mono = np.mean(data, axis=1)
        if sr != SR:
            g = int(np.gcd(SR, sr))
            mono = signal.resample_poly(mono, SR // g, sr // g).astype(np.float32)
        return mono
    except Exception:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("Для чтения mp3 нужен ffmpeg в PATH")
        cmd = [ffmpeg, "-v", "error", "-i", str(path), "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(SR), "pipe:1"]
        raw = subprocess.run(cmd, check=True, capture_output=True).stdout
        return np.frombuffer(raw, dtype=np.float32).copy()


def _process_vintage_vox(mono: np.ndarray) -> np.ndarray | None:
    mono = _remove_dc(mono)
    peak = float(np.max(np.abs(mono)))
    if peak < 1e-4:
        return None
    hits = np.flatnonzero(np.abs(mono) >= peak * 0.015)
    if len(hits) == 0:
        return None
    s = max(0, int(hits[0]) - int(0.03 * SR))
    e = min(len(mono), int(hits[-1]) + int(0.18 * SR))
    seg = mono[s:e][: int(5.5 * SR)]
    if len(seg) < int(0.35 * SR):
        return None
    # Винтажный кино-/радио-фильтр (380..2900 Гц + тёплое насыщение + короткий рум)
    sos = signal.butter(3, [380.0, 2900.0], btype="band", fs=SR, output="sos")
    seg = signal.sosfilt(sos, seg).astype(np.float32)
    seg = _tube_saturate(seg, drive=1.45, bias=0.12)
    seg = _apply_fades(seg, attack_ms=25.0, release_ms=140.0)
    st = _apply_micro_room(_to_stereo(seg, spread_ms=1.5, gain_r=0.96), wet=0.24, size=1.15, damp_hz=2400.0)
    return _norm_active_rms(st, target_rms=0.072, max_peak=0.45, active_sec=None)


async def _tts_generate_file(text: str, voice: str, rate: str, pitch: str, out_mp3: Path) -> None:
    import edge_tts
    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
    await comm.save(str(out_mp3))


def generate_vox(assets_root: Path, force: bool) -> int:
    try:
        import edge_tts  # noqa: F401
    except ImportError:
        print("  [vox] edge-tts не установлен — пропускаем (pip install edge-tts при желании).")
        return 0

    vox_root = assets_root / "vox"
    count = 0

    async def _run() -> None:
        nonlocal count
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for vibe, entries in VOX_PHRASES.items():
                v_dir = vox_root / vibe
                if force:
                    _clear_wavs(v_dir)
                v_dir.mkdir(parents=True, exist_ok=True)
                for stem, voice, rate, pitch, text in entries:
                    out_wav = v_dir / f"{stem}.wav"
                    if not force and out_wav.exists():
                        continue
                    mp3_path = tmp / f"{stem}.mp3"
                    ok = False
                    last_err: Exception | None = None
                    for attempt in range(3):
                        try:
                            await _tts_generate_file(text, voice, rate, pitch, mp3_path)
                            mono = _read_audio_any(mp3_path)
                            wav = _process_vintage_vox(mono)
                            if wav is not None:
                                sf.write(out_wav, wav, SR, subtype="PCM_16")
                                count += 1
                                ok = True
                                break
                        except Exception as exc:
                            last_err = exc
                            await asyncio.sleep(1.0 + attempt)
                    if not ok:
                        print(f"  [vox][SKIP] {vibe}/{stem}: {last_err}")
                print(f"  [vox] {vibe}: готово")

    asyncio.run(_run())
    return count


# ===================== CLI =====================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="LoFi Forge DSP v2 — генератор расширенной автономной базы студийных и 8-bit семплов."
    )
    parser.add_argument("--out", type=Path, default=Path("assets"), help="Корневая папка ассетов (по умолчанию: assets)")
    parser.add_argument("--force", action="store_true", help="Перезаписать существующие файлы")
    parser.add_argument("--seed", type=int, default=2026, help="Seed для воспроизводимости")
    parser.add_argument(
        "--only",
        choices=["all", "drums", "instruments", "ambience", "foley", "vox"],
        default="all",
        help="Сгенерировать только выбранную группу",
    )
    parser.add_argument("--no-vox", action="store_true", help="Пропустить сетевую генерацию фраз edge-tts")
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    print(f"=== LoFi Forge DSP v2 -> '{args.out}' (only={args.only}, force={args.force}) ===")

    n_drums = generate_drums(args.out, args.force, rng) if args.only in ("all", "drums") else 0
    n_inst = generate_instruments(args.out, args.force, rng) if args.only in ("all", "instruments") else 0
    n_amb = generate_ambience(args.out, args.force, rng) if args.only in ("all", "ambience") else 0
    n_foley = generate_foley(args.out, args.force, rng) if args.only in ("all", "foley") else 0
    n_vox = generate_vox(args.out, args.force) if (args.only in ("all", "vox") and not args.no_vox) else 0

    total = n_drums + n_inst + n_amb + n_foley + n_vox
    dt = time.perf_counter() - t0
    print(
        f"\nГотово за {dt:.1f}с! Создано файлов: {total} "
        f"(drums={n_drums}, instruments={n_inst}, ambience={n_amb}, foley={n_foley}, vox={n_vox})"
    )


if __name__ == "__main__":
    main()