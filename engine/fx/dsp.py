from __future__ import annotations

import numpy as np
from scipy import ndimage, signal

from ..schema import Blueprint, eval_curve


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
