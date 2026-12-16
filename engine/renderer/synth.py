from __future__ import annotations

import numpy as np
from scipy import signal


def _synth_rhodes(freq: float, dur: float, vel: float, sr: int) -> np.ndarray:
    """Мягкое тёплое электропиано без резинового FM-щелчка."""
    tail = 0.55
    n = int((dur + tail) * sr)
    t = np.arange(n, dtype=np.float32) / sr
    body_env = np.exp(-t * (1.10 + freq / 1100.0))
    sig = (
        1.00 * np.sin(2.0 * np.pi * freq * t)
        + 0.24 * np.sin(2.0 * np.pi * 2.0 * freq * t) * np.exp(-t * 2.2)
        + 0.08 * np.sin(2.0 * np.pi * 3.0 * freq * t) * np.exp(-t * 4.0)
        + 0.04 * np.sin(2.0 * np.pi * 4.0 * freq * t) * np.exp(-t * 9.0)
    ) * body_env * np.float32(0.145 * vel)

    att = min(n, int(0.012 * sr))
    sig[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    rel_start = min(n, int(dur * sr))
    if rel_start < n:
        sig[rel_start:] *= np.linspace(1.0, 0.0, n - rel_start, dtype=np.float32) ** 1.5
    return sig.astype(np.float32)


def _synth_pad(freq: float, dur: float, vel: float, sr: int) -> np.ndarray:
    n = int((dur + 0.8) * sr)
    t = np.arange(n, dtype=np.float32) / sr
    sig = (
        0.55 * np.sin(2.0 * np.pi * freq * 0.997 * t)
        + 0.55 * np.sin(2.0 * np.pi * freq * 1.003 * t)
        + 0.10 * np.sin(2.0 * np.pi * freq * 2.0 * t)
    )
    att = min(n, int(0.45 * sr))
    rel = min(n, int(0.75 * sr))
    env = np.ones(n, dtype=np.float32)
    env[:att] = np.linspace(0.0, 1.0, att, dtype=np.float32)
    env[-rel:] *= np.linspace(1.0, 0.0, rel, dtype=np.float32)
    return (sig * env * np.float32(0.048 * vel)).astype(np.float32)


def _synth_bass(freq: float, dur: float, vel: float, sr: int) -> np.ndarray:
    if freq < 55.0:
        freq *= 2.0
    tail = 0.25
    n = int((dur + tail) * sr)
    t = np.arange(n, dtype=np.float32) / sr
    pitch_env = 1.0 + 0.015 * np.exp(-t * 42.0)
    phase = (2.0 * np.pi * np.cumsum(freq * pitch_env, dtype=np.float64) / sr).astype(np.float32)
    sig = (
        1.00 * np.sin(phase)
        + 0.58 * np.sin(2.0 * phase) * np.exp(-t * 2.0)
        + 0.32 * np.sin(3.0 * phase) * np.exp(-t * 3.6)
        + 0.16 * np.sin(4.0 * phase) * np.exp(-t * 6.5)
        + 0.10 * np.sin(5.0 * phase) * np.exp(-t * 24.0)
    )
    env = np.exp(-t * 0.85)
    att = min(n, int(0.012 * sr))
    env[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    rel_start = min(n, int(dur * sr))
    if rel_start < n:
        env[rel_start:] *= np.linspace(1.0, 0.0, n - rel_start, dtype=np.float32) ** 1.4
    warm = np.tanh(sig * env * np.float32(1.35)) / np.float32(np.tanh(1.35))
    return (warm * np.float32(0.58 * vel)).astype(np.float32)


def _synth_lead(freq: float, dur: float, vel: float, sr: int, variant: int) -> np.ndarray:
    tail = 0.65
    n = int((dur + tail) * sr)
    t = np.arange(n, dtype=np.float32) / sr
    if variant == 1:
        sig = np.zeros(n, dtype=np.float32)
        for h in range(1, 7):
            amp = 1.0 / (h ** 1.40)
            decay = 1.8 + 1.5 * (h ** 1.45)
            sig += amp * np.sin(2.0 * np.pi * freq * h * t) * np.exp(-t * decay)
        att = min(n, int(0.008 * sr))
        sig[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
        sig *= np.float32(0.18 * vel)
    else:
        vib = 1.0 + 0.003 * np.sin(2.0 * np.pi * 4.5 * t) * np.minimum(1.0, t / 0.3)
        phase = 2.0 * np.pi * np.cumsum(freq * vib) / sr
        env = np.exp(-t * 1.9)
        sig = (
            1.0 * np.sin(phase)
            + 0.22 * np.sin(2.0 * phase) * np.exp(-t * 4.0)
            + 0.10 * np.sin(3.0 * phase) * np.exp(-t * 9.0)
        ) * env
        att = min(n, int(0.015 * sr))
        sig[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
        sig *= np.float32(0.16 * vel)
    rel = min(n, int(0.25 * sr))
    sig[-rel:] *= np.linspace(1.0, 0.0, rel, dtype=np.float32)
    return sig.astype(np.float32)


# ===================== УДАРНЫЕ =====================

def _build_synth_drums(sr: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    kit: dict[str, np.ndarray] = {}
    n_k = int(0.32 * sr)
    tk = np.arange(n_k, dtype=np.float32) / sr
    f0 = float(rng.uniform(46.0, 54.0))
    f_sweep = f0 + 90.0 * np.exp(-tk * 38.0)
    ph = 2.0 * np.pi * np.cumsum(f_sweep) / sr
    kick = np.sin(ph) * np.exp(-tk * 9.5)
    click = rng.standard_normal(n_k).astype(np.float32) * np.exp(-tk * 160.0) * 0.22
    sos_k = signal.butter(2, 1600, btype="low", fs=sr, output="sos")
    kick = (kick + signal.sosfilt(sos_k, click)) * 0.65
    kit["kick"] = np.stack([kick, kick], axis=1).astype(np.float32)

    n_s = int(0.26 * sr)
    ts = np.arange(n_s, dtype=np.float32) / sr
    body_f = float(rng.uniform(175.0, 205.0))
    body = np.sin(2.0 * np.pi * (body_f + 35.0 * np.exp(-ts * 40.0)) * ts) * np.exp(-ts * 18.0)
    noise = rng.standard_normal(n_s).astype(np.float32)
    sos_s = signal.butter(2, [900, 4600], btype="band", fs=sr, output="sos")
    wires = signal.sosfilt(sos_s, noise) * np.exp(-ts * 15.0) * 1.15
    snare = (0.50 * body + 0.55 * wires) * 0.48
    kit["snare"] = np.stack([snare, snare * 0.96], axis=1).astype(np.float32)

    n_h = int(0.08 * sr)
    th = np.arange(n_h, dtype=np.float32) / sr
    hn = rng.standard_normal(n_h).astype(np.float32)
    sos_h = signal.butter(3, [4800, 9200], btype="band", fs=sr, output="sos")
    hat = signal.sosfilt(sos_h, hn) * np.exp(-th * 46.0) * 0.22
    kit["hat"] = np.stack([hat * 0.85, hat * 1.05], axis=1).astype(np.float32)

    n_p = int(0.11 * sr)
    tp = np.arange(n_p, dtype=np.float32) / sr
    p_tone = (
        np.sin(2.0 * np.pi * 820.0 * tp) * np.exp(-tp * 55.0)
        + 0.5 * np.sin(2.0 * np.pi * 1900.0 * tp) * np.exp(-tp * 85.0)
    )
    pn = rng.standard_normal(n_p).astype(np.float32) * np.exp(-tp * 110.0) * 0.30
    perc = (p_tone + pn) * 0.34
    kit["perc"] = np.stack([perc * 1.08, perc * 0.82], axis=1).astype(np.float32)
    return kit
