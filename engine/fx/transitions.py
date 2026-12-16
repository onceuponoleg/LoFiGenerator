from __future__ import annotations

import numpy as np
from scipy import signal

from .dsp import _fast_interp_stereo, _sosfilt_stereo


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
