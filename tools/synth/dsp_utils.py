from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import signal

SR = 44100
NOTE_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]


def midi_to_hz(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def midi_to_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{(midi // 12) - 1}"


def clear_wavs(folder: Path) -> None:
    if folder.exists():
        for p in folder.glob("*.wav"):
            try:
                p.unlink()
            except OSError:
                pass


def should_generate(folder: Path, force: bool) -> bool:
    if force or not folder.exists():
        return True
    return not any(folder.rglob("*.wav"))


def remove_dc(x: np.ndarray) -> np.ndarray:
    return (x - np.mean(x, axis=0, keepdims=True)).astype(np.float32)


def tube_saturate(x: np.ndarray, drive: float = 1.4, bias: float = 0.14) -> np.ndarray:
    """Асимметричное ламповое/ленточное насыщение (добавляет тёплые чётные гармоники)."""
    y = np.tanh(drive * (x + bias)) - np.tanh(drive * bias)
    y = y / max(1e-5, drive * (1.0 - np.tanh(drive * bias) ** 2))
    return remove_dc(y.astype(np.float32))


def vintage_crush(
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


def apply_micro_room(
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
        (0.0073, 0.34, 0.22),
        (0.0118, 0.20, 0.32),
        (0.0174, -0.26, 0.18),
        (0.0239, 0.15, -0.24),
        (0.0315, 0.20, 0.14),
        (0.0412, -0.13, 0.17),
        (0.0528, 0.11, -0.12),
        (0.0675, -0.08, -0.09),
        (0.0840, 0.06, 0.05),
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


def to_stereo(mono: np.ndarray, spread_ms: float = 0.0, gain_r: float = 1.0) -> np.ndarray:
    left = mono.astype(np.float32)
    right = (mono * np.float32(gain_r)).astype(np.float32)
    if spread_ms > 0.08:
        shift = max(1, int(round(spread_ms * 0.001 * SR)))
        if shift < len(right):
            right = np.concatenate([np.zeros(shift, dtype=np.float32), right[:-shift]])
    return np.stack([left, right], axis=1)


def norm_active_rms(
    audio: np.ndarray,
    target_rms: float,
    max_peak: float = 0.84,
    active_sec: float | None = 0.65,
) -> np.ndarray:
    """Нормализация по активному RMS с защитой от NaN/Inf и жёсткого клиппинга."""
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    audio = remove_dc(audio)
    if active_sec is not None:
        win = min(len(audio), max(64, int(active_sec * SR)))
        rms = float(np.sqrt(np.mean(audio[:win] ** 2))) + 1e-8
    else:
        rms = float(np.sqrt(np.mean(audio**2))) + 1e-8
    out = audio * np.float32(target_rms / rms)
    peak = float(np.max(np.abs(out))) + 1e-8
    if peak > max_peak:
        out = out * np.float32(max_peak / peak)
    return np.clip(out, -0.96, 0.96).astype(np.float32)


def apply_fades(x: np.ndarray, attack_ms: float = 4.0, release_ms: float = 160.0) -> np.ndarray:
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


def make_seamless_loop(raw: np.ndarray, loop_sec: float, xfade_sec: float = 3.0) -> np.ndarray:
    n_loop = int(loop_sec * SR)
    n_xf = min(int(xfade_sec * SR), n_loop // 3, len(raw) - n_loop)
    if n_xf < 64:
        return raw[:n_loop].astype(np.float32)
    body = raw[:n_loop].copy()
    tail = raw[n_loop : n_loop + n_xf]
    angle = np.linspace(0.0, np.pi * 0.5, n_xf, dtype=np.float32)[:, None]
    body[:n_xf] = body[:n_xf] * np.sin(angle) + tail * np.cos(angle)
    return body.astype(np.float32)


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n).astype(np.float64)
    b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
    a = [1.0, -2.494956002, 2.017265875, -0.522189400]
    pink = signal.lfilter(b, a, white).astype(np.float32)
    pink /= float(np.max(np.abs(pink))) + 1e-6
    return pink


def brown_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n).astype(np.float64)
    sos = signal.butter(1, 140.0, btype="low", fs=SR, output="sos")
    br = signal.sosfilt(sos, white).astype(np.float32)
    br /= float(np.max(np.abs(br))) + 1e-6
    return br


def biquad_peak(audio: np.ndarray, freq: float, q: float, gain_db: float) -> np.ndarray:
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


def body_resonator(mono: np.ndarray, modes: list[tuple[float, float, float]]) -> np.ndarray:
    out = mono.astype(np.float32)
    for f, q, db in modes:
        out = biquad_peak(out, f, q, db)
    return out
