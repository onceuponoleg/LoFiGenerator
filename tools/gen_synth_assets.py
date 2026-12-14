from __future__ import annotations

import argparse
import asyncio
import glob
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np
from scipy import signal
import soundfile as sf

SR = 44100
NOTE_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

# Короткие атмосферные фразы под все 4 вайба и 3 языка (EN / JA / FR)
VOX_PHRASES: dict[str, list[tuple[str, str, str, str, str]]] = {
    # (filename_stem, voice, rate, pitch, text)
    "night": [
        ("en_night_01", "en-US-AndrewNeural", "-14%", "-4Hz", "Two in the morning... and the city finally breathes."),
        ("en_night_02", "en-GB-SoniaNeural",  "-12%", "-2Hz", "Stay right here... until the rain stops."),
        ("en_night_03", "en-US-AvaNeural",    "-14%", "-3Hz", "Late night radio... just static and streetlights."),
        ("en_night_04", "en-GB-RyanNeural",   "-15%", "-4Hz", "Nothing left to rush for tonight."),
        ("en_night_05", "en-US-JennyNeural",  "-12%", "-2Hz", "Turn the volume down... let it drift."),
    ],
    "tokyo": [
        ("ja_tokyo_01", "ja-JP-NanamiNeural", "-12%", "-2Hz", "まもなく、終電が発車します。"),
        ("ja_tokyo_02", "ja-JP-KeitaNeural",  "-14%", "-3Hz", "雨の夜、東京の灯りが静かに揺れている。"),
        ("ja_tokyo_03", "ja-JP-NanamiNeural", "-10%", "-1Hz", "もう少しだけ、このまま聴いていよう。"),
        ("ja_tokyo_04", "ja-JP-KeitaNeural",  "-12%", "-2Hz", "深夜二時、ネオンの下でひと休み。"),
        ("en_tokyo_05", "en-US-AvaNeural",    "-12%", "-2Hz", "Last train to Shibuya... next stop, midnight."),
    ],
    "cozy": [
        ("fr_cozy_01",  "fr-FR-DeniseNeural", "-12%", "-2Hz", "Un café chaud... et le temps s'arrête."),
        ("fr_cozy_02",  "fr-FR-HenriNeural",  "-14%", "-3Hz", "Il pleut doucement sur les fenêtres."),
        ("en_cozy_03",  "en-GB-SoniaNeural",  "-12%", "-2Hz", "Warm coffee, old pages, quiet afternoon."),
        ("en_cozy_04",  "en-US-AndrewNeural", "-12%", "-3Hz", "Take a slow breath... we have all morning."),
        ("fr_cozy_05",  "fr-FR-DeniseNeural", "-10%", "-1Hz", "Reste encore un peu... ici tout est calme."),
    ],
    "dreamy": [
        ("en_dreamy_01", "en-GB-LibbyNeural",  "-14%", "-2Hz", "Somewhere between a memory... and a dream."),
        ("en_dreamy_02", "en-US-AvaNeural",    "-15%", "-3Hz", "The sky is turning pale blue... almost dawn."),
        ("fr_dreamy_03", "fr-FR-DeniseNeural", "-14%", "-2Hz", "Les nuages passent sans faire de bruit."),
        ("en_dreamy_04", "en-US-JennyNeural",  "-14%", "-2Hz", "Close your eyes... let the tape keep spinning."),
        ("ja_dreamy_05", "ja-JP-NanamiNeural", "-14%", "-2Hz", "朝の光が、そっと部屋に届く。"),
    ],
}


# ===================== ВСПОМОГАТЕЛЬНЫЕ DSP-УТИЛИТЫ =====================

def _midi_to_hz(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _midi_to_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{(midi // 12) - 1}"


def _to_stereo(mono: np.ndarray, spread_ms: float = 0.0, gain_r: float = 1.0) -> np.ndarray:
    left = mono.astype(np.float32)
    right = (mono * np.float32(gain_r)).astype(np.float32)
    if spread_ms > 0.1:
        shift = max(1, int(spread_ms * 0.001 * SR))
        right = np.concatenate([np.zeros(shift, dtype=np.float32), right[:-shift]])
    return np.stack([left, right], axis=1)


def _norm_active_rms(audio: np.ndarray, target_rms: float, max_peak: float = 0.80) -> np.ndarray:
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    if audio.size == 0:
        return audio.astype(np.float32)
    audio = audio - np.mean(audio, axis=0, keepdims=True)
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-6:
        return audio.astype(np.float32)

    env = np.max(np.abs(audio), axis=1) if audio.ndim == 2 else np.abs(audio)
    active = audio[env >= peak * 0.08]
    if len(active) < 16:
        active = audio
    rms = float(np.sqrt(np.mean(active ** 2))) + 1e-8

    out = audio * np.float32(target_rms / rms)
    out_peak = float(np.max(np.abs(out))) + 1e-8
    if out_peak > max_peak:
        out *= np.float32(max_peak / out_peak)
    return np.clip(out, -0.95, 0.95).astype(np.float32)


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
    white = rng.standard_normal(n).astype(np.float32)
    sos = signal.butter(1, 180.0, btype="low", fs=SR, output="sos")
    out = signal.sosfilt(sos, white).astype(np.float32)
    out /= float(np.max(np.abs(out))) + 1e-6
    return out


def _simple_reverb(stereo: np.ndarray, decay_sec: float, wet: float, rng: np.random.Generator) -> np.ndarray:
    ir_len = max(256, int(decay_sec * SR))
    t = np.arange(ir_len, dtype=np.float32) / SR
    env = np.exp(-t * (5.5 / max(0.2, decay_sec)))
    ir_l = rng.standard_normal(ir_len).astype(np.float32) * env
    ir_r = rng.standard_normal(ir_len).astype(np.float32) * env
    sos = signal.butter(2, [220.0, 3200.0], btype="band", fs=SR, output="sos")
    ir_l = signal.sosfilt(sos, ir_l)
    ir_r = signal.sosfilt(sos, ir_r)
    norm = float(np.sqrt(np.sum(ir_l ** 2))) + 1e-6
    ir_l /= norm
    ir_r /= norm
    wl = signal.fftconvolve(stereo[:, 0], ir_l, mode="full")[: len(stereo)]
    wr = signal.fftconvolve(stereo[:, 1], ir_r, mode="full")[: len(stereo)]
    return (stereo * (1.0 - wet * 0.4) + np.stack([wl, wr], axis=1) * wet).astype(np.float32)


def _should_generate(folder: Path, force: bool) -> bool:
    if force or not folder.exists():
        return True
    return not any(folder.rglob("*.wav"))


def _clear_wavs(folder: Path) -> None:
    if folder.exists():
        for p in folder.rglob("*.wav"):
            p.unlink(missing_ok=True)


def _find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        hits = glob.glob(
            os.path.join(local_app, "Microsoft", "WinGet", "Packages", "*FFmpeg*", "**", "ffmpeg.exe"),
            recursive=True,
        )
        if hits:
            return hits[0]
    return None


# ===================== 1. DRUMS (22 РАЗНОХАРАКТЕРНЫХ СЕМПЛА) =====================

def generate_drums(assets_root: Path, force: bool, rng: np.random.Generator) -> int:
    count = 0
    drums_root = assets_root / "drums"

    # --- KICK (6 вариантов: от мягкой джазовой до плотного бум-бэпа) ---
    k_dir = drums_root / "kick"
    if _should_generate(k_dir, force):
        if force:
            _clear_wavs(k_dir)
        k_dir.mkdir(parents=True, exist_ok=True)
        kicks = [
            # name, f0, punch_hz, sweep_k, decay, lpf, drive, click_amt
            ("synth_kick_feathered.wav", 54.0, 48.0, 32.0, 12.5, 650.0,  1.15, 0.08),
            ("synth_kick_soft.wav",      50.0, 70.0, 38.0, 10.5, 920.0,  1.25, 0.14),
            ("synth_kick_warm_sub.wav",  45.0, 62.0, 34.0, 7.6,  800.0,  1.35, 0.12),
            ("synth_kick_dusty.wav",     48.0, 96.0, 42.0, 9.2,  1350.0, 1.50, 0.24),
            ("synth_kick_vinyl.wav",     52.0, 110.0, 46.0, 10.0, 1750.0, 1.65, 0.28),
            ("synth_kick_boombap.wav",   44.0, 132.0, 48.0, 8.4,  2100.0, 1.80, 0.34),
        ]
        for name, f0, punch, sw, dec, lpf, drv, clk in kicks:
            n = int(0.40 * SR)
            t = np.arange(n, dtype=np.float32) / SR
            ph = 2.0 * np.pi * np.cumsum(f0 + punch * np.exp(-t * sw)) / SR
            body = np.sin(ph) * np.exp(-t * dec)
            click = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 150.0) * clk
            sos = signal.butter(2, lpf, btype="low", fs=SR, output="sos")
            sig = np.tanh((body + signal.sosfilt(sos, click)) * drv)
            fo = int(0.025 * SR)
            sig[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
            sf.write(k_dir / name, _norm_active_rms(_to_stereo(sig), 0.205, 0.78), SR, subtype="PCM_16")
            count += 1

    # --- SNARE (6 вариантов: щётки, римшот, пыльный lo-fi, клэп-снейр, студийный) ---
    s_dir = drums_root / "snare"
    if _should_generate(s_dir, force):
        if force:
            _clear_wavs(s_dir)
        s_dir.mkdir(parents=True, exist_ok=True)
        snares = [
            # name, body_f, body_mix, wire_mix, dec_b, dec_w, lo_w, hi_w, mode
            ("synth_snare_brush.wav",   165.0, 0.22, 0.85, 16.0, 9.5,  550.0,  2600.0, "brush"),
            ("synth_snare_soft.wav",    175.0, 0.55, 0.52, 16.0, 15.0, 650.0,  2900.0, "std"),
            ("synth_snare_rim.wav",     360.0, 0.72, 0.25, 28.0, 26.0, 900.0,  3400.0, "rim"),
            ("synth_snare_dusty.wav",   188.0, 0.52, 0.68, 14.5, 13.5, 750.0,  4100.0, "std"),
            ("synth_snare_clap.wav",    210.0, 0.28, 0.82, 22.0, 14.0, 850.0,  4400.0, "clap"),
            ("synth_snare_boombap.wav", 196.0, 0.58, 0.78, 13.0, 12.5, 950.0,  5200.0, "std"),
        ]
        for name, bf, bm, wm, db, dw, lo_w, hi_w, mode in snares:
            n = int(0.32 * SR)
            t = np.arange(n, dtype=np.float32) / SR
            body = np.sin(2.0 * np.pi * (bf + 45.0 * np.exp(-t * 50.0)) * t) * np.exp(-t * db)
            noise = rng.standard_normal(n).astype(np.float32)
            sos = signal.butter(2, [lo_w, hi_w], btype="band", fs=SR, output="sos")
            wires = signal.sosfilt(sos, noise).astype(np.float32)

            if mode == "brush":
                att = int(0.016 * SR)
                env_w = np.exp(-t * dw)
                env_w[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
                wires *= env_w
            elif mode == "clap":
                # Тройной микро-флэм ладоней (0, 11, 22 мс)
                env_c = (
                    np.exp(-np.abs(t - 0.002) * 140.0)
                    + 0.85 * np.exp(-np.abs(t - 0.013) * 140.0)
                    + 0.95 * np.exp(-np.maximum(0.0, t - 0.023) * dw) * (t >= 0.021)
                )
                wires *= env_c.astype(np.float32)
            elif mode == "rim":
                body += 0.35 * np.sin(2.0 * np.pi * (bf * 2.42) * t) * np.exp(-t * 36.0)
                wires *= np.exp(-t * dw)
            else:
                wires *= np.exp(-t * dw)

            sig = np.tanh((bm * body + wm * wires) * 1.35)
            sf.write(s_dir / name, _norm_active_rms(_to_stereo(sig, 0.45, 0.96), 0.145, 0.66), SR, subtype="PCM_16")
            count += 1

    # --- HI-HAT (5 вариантов) ---
    h_dir = drums_root / "hat"
    if _should_generate(h_dir, force):
        if force:
            _clear_wavs(h_dir)
        h_dir.mkdir(parents=True, exist_ok=True)
        hats = [
            ("synth_hat_muffled.wav", 3200.0, 5800.0, 48.0, 0.002),
            ("synth_hat_shaker.wav",  2900.0, 6600.0, 26.0, 0.014),
            ("synth_hat_soft.wav",    3800.0, 7000.0, 40.0, 0.003),
            ("synth_hat_dusty.wav",   4400.0, 7800.0, 54.0, 0.002),
            ("synth_hat_crisp.wav",   5000.0, 8600.0, 60.0, 0.001),
        ]
        for name, lo, hi, dec, att_s in hats:
            n = int(0.14 * SR)
            t = np.arange(n, dtype=np.float32) / SR
            noise = rng.standard_normal(n).astype(np.float32)
            # Небольшой металлический призвук из 3 негармоничных частот
            metal = (
                np.sin(2 * np.pi * 3140.0 * t)
                + 0.7 * np.sin(2 * np.pi * 4730.0 * t)
                + 0.5 * np.sin(2 * np.pi * 6290.0 * t)
            ) * 0.10
            sos = signal.butter(3, [lo, hi], btype="band", fs=SR, output="sos")
            env = np.exp(-t * dec)
            att = max(1, int(att_s * SR))
            env[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
            sig = signal.sosfilt(sos, noise + metal) * env
            sf.write(h_dir / name, _norm_active_rms(_to_stereo(sig, 0.55, 1.06), 0.070, 0.38), SR, subtype="PCM_16")
            count += 1

    # --- PERC (5 вариантов) ---
    p_dir = drums_root / "perc"
    if _should_generate(p_dir, force):
        if force:
            _clear_wavs(p_dir)
        p_dir.mkdir(parents=True, exist_ok=True)
        percs = [
            ("synth_perc_conga.wav",  245.0, 390.0,  22.0, 0.15),
            ("synth_perc_wood.wav",   680.0, 1460.0, 44.0, 0.22),
            ("synth_perc_clave.wav",  1120.0, 2380.0, 56.0, 0.18),
            ("synth_perc_snap.wav",   1420.0, 2900.0, 52.0, 0.55),
            ("synth_perc_tick.wav",   920.0, 2150.0, 68.0, 0.35),
        ]
        for name, f1, f2, dec, n_amt in percs:
            n = int(0.16 * SR)
            t = np.arange(n, dtype=np.float32) / SR
            f_sw = f1 * (1.0 + 0.09 * np.exp(-t * 45.0))
            tone = (
                np.sin(2.0 * np.pi * np.cumsum(f_sw) / SR) * np.exp(-t * dec)
                + 0.42 * np.sin(2.0 * np.pi * f2 * t) * np.exp(-t * dec * 1.45)
            )
            snap = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 115.0) * n_amt
            sos = signal.butter(2, [300.0, 5200.0], btype="band", fs=SR, output="sos")
            sig = tone + signal.sosfilt(sos, snap)
            sf.write(p_dir / name, _norm_active_rms(_to_stereo(sig, 0.75, 0.90), 0.090, 0.46), SR, subtype="PCM_16")
            count += 1

    print(f"  [drums] готово: {count} семплов")
    return count


# ===================== 2. INSTRUMENTS (11 ПАКОВ, 4 КАТЕГОРИИ) =====================

def _karplus_strong_frac(
    freq: float,
    dur: float,
    damp: float,
    bright_a: float,
    pick_lpf: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Быстрый блочно-векторизованный Karplus-Strong с компенсацией фазовой задержки
    и дробной интерполяцией — держит идеальный строй на всех октавах.
    """
    n = int(dur * SR)
    # Групповая задержка фильтра (a + (1-a) z^-1) на низких частотах равна (1 - a) семплам
    exact_delay = (SR / freq) - (1.0 - bright_a)
    d_int = max(4, int(np.floor(exact_delay)))
    frac = float(exact_delay - d_int)

    init_len = d_int + 2
    exc = rng.standard_normal(init_len).astype(np.float32)
    sos_e = signal.butter(2, min(pick_lpf, SR * 0.42), btype="low", fs=SR, output="sos")
    exc = signal.sosfilt(sos_e, exc).astype(np.float32)
    exc -= float(np.mean(exc))

    buf = np.zeros(n, dtype=np.float32)
    buf[:init_len] = exc

    c0 = np.float32(1.0 - frac)
    c1 = np.float32(frac)
    a0 = np.float32(bright_a)
    a1 = np.float32(1.0 - bright_a)
    g = np.float32(damp)

    pos = init_len
    while pos < n:
        step = min(d_int, n - pos)
        x0 = buf[pos - d_int : pos - d_int + step]
        x1 = buf[pos - d_int - 1 : pos - d_int - 1 + step]
        x2 = buf[pos - d_int - 2 : pos - d_int - 2 + step]
        s0 = c0 * x0 + c1 * x1
        s1 = c0 * x1 + c1 * x2
        buf[pos : pos + step] = g * (a0 * s0 + a1 * s1)
        pos += step

    return buf


# --- FELT PIANO PACKS ---

def _synth_felt_intimate(freq: float, dur: float, rng: np.random.Generator) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    sig = np.zeros(n, dtype=np.float32)
    for det in (-0.0013, 0.0, 0.0015):
        f = freq * (1.0 + det)
        for h, amp in [(1, 1.0), (2, 0.34), (3, 0.13), (4, 0.045), (5, 0.018)]:
            if f * h > 5800.0:
                continue
            decay = (0.70 + 0.42 * (h ** 1.38)) * (1.0 + freq / 850.0)
            sig += (amp / 3.0) * np.sin(2.0 * np.pi * f * h * t) * np.exp(-t * decay)
    # Мягкий войлочный удар молоточка
    hammer = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 80.0)
    sos_h = signal.butter(2, [160.0, 1200.0], btype="band", fs=SR, output="sos")
    sig += signal.sosfilt(sos_h, hammer).astype(np.float32) * 0.17

    att = int(0.013 * SR)
    sig[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    fo = int(0.20 * SR)
    sig[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    sos_lp = signal.butter(2, 3600.0, btype="low", fs=SR, output="sos")
    sig = signal.sosfilt(sos_lp, sig).astype(np.float32)
    return _norm_active_rms(_to_stereo(sig, spread_ms=1.1, gain_r=0.98), 0.125, 0.66)


def _synth_upright_dusty(freq: float, dur: float, rng: np.random.Generator) -> np.ndarray:
    """Винтажное домашнее пианино: лёгкий детюн струн, богаче обертоны и деревянный корпус."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    sig = np.zeros(n, dtype=np.float32)
    for det in (-0.0028, 0.0, 0.0025):
        f = freq * (1.0 + det)
        for h, amp in [(1, 1.0), (2, 0.48), (3, 0.24), (4, 0.11), (5, 0.055), (6, 0.025)]:
            if f * h > 7200.0:
                continue
            # Лёгкая негармоничность струны пианино (B = 0.00018)
            fh = f * h * np.sqrt(1.0 + 0.00018 * (h ** 2))
            decay = (0.78 + 0.35 * (h ** 1.32)) * (1.0 + freq / 950.0)
            sig += (amp / 3.0) * np.sin(2.0 * np.pi * fh * t) * np.exp(-t * decay)
    hammer = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 105.0)
    sos_h = signal.butter(2, [300.0, 2600.0], btype="band", fs=SR, output="sos")
    sig += signal.sosfilt(sos_h, hammer).astype(np.float32) * 0.14
    sig = np.tanh(sig * 1.15)

    att = int(0.007 * SR)
    sig[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    fo = int(0.18 * SR)
    sig[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    sos_lp = signal.butter(2, 5400.0, btype="low", fs=SR, output="sos")
    sig = signal.sosfilt(sos_lp, sig).astype(np.float32)
    return _norm_active_rms(_to_stereo(sig, spread_ms=1.5, gain_r=1.03), 0.125, 0.66)


# --- RHODES / EP PACKS ---

def _synth_rhodes_mk1(freq: float, dur: float) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    trem_l = 1.0 + 0.08 * np.sin(2.0 * np.pi * 3.6 * t)
    trem_r = 1.0 - 0.08 * np.sin(2.0 * np.pi * 3.6 * t)
    body = (
        1.00 * np.sin(2.0 * np.pi * freq * t) * np.exp(-t * 0.80)
        + 0.28 * np.sin(2.0 * np.pi * 2.0 * freq * t) * np.exp(-t * 1.85)
        + 0.09 * np.sin(2.0 * np.pi * 3.0 * freq * t) * np.exp(-t * 3.4)
        + 0.045 * np.sin(2.0 * np.pi * 4.0 * freq * t) * np.exp(-t * 7.2)
    )
    bell = 0.065 * np.sin(2.0 * np.pi * 6.0 * freq * t) * np.exp(-t * 19.0) if freq * 6 < 7000 else 0.0
    mono = np.tanh((body + bell) * 1.15)
    att = int(0.008 * SR)
    mono[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    fo = int(0.18 * SR)
    mono[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    st = np.stack([mono * trem_l, mono * trem_r], axis=1).astype(np.float32)
    return _norm_active_rms(st, 0.118, 0.62)


def _synth_wurlitzer_vintage(freq: float, dur: float) -> np.ndarray:
    """Тёплый Wurlitzer 200A: плотная середина, нечётные гармоники и мягкий драйв."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    vib = 1.0 + 0.0022 * np.sin(2.0 * np.pi * 5.2 * t)
    ph = (2.0 * np.pi * np.cumsum(freq * vib, dtype=np.float64) / SR).astype(np.float32)
    sig = (
        1.00 * np.sin(ph) * np.exp(-t * 1.05)
        + 0.34 * np.sin(2.0 * ph) * np.exp(-t * 2.1)
        + 0.24 * np.sin(3.0 * ph) * np.exp(-t * 3.0)
        + 0.11 * np.sin(5.0 * ph) * np.exp(-t * 8.5)
    )
    bark = 0.10 * np.sin(4.0 * ph) * np.exp(-t * 24.0)
    sig = np.tanh((sig + bark) * 1.55) / np.tanh(1.55)
    att = int(0.006 * SR)
    sig[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    fo = int(0.18 * SR)
    sig[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    sos_lp = signal.butter(2, 4600.0, btype="low", fs=SR, output="sos")
    sig = signal.sosfilt(sos_lp, sig).astype(np.float32)
    return _norm_active_rms(_to_stereo(sig, spread_ms=1.2, gain_r=0.97), 0.118, 0.62)


def _synth_dream_ep_bell(freq: float, dur: float) -> np.ndarray:
    """Мягкий FM-колокольчик / вибрафон для dreamy, tokyo, cyber и dawn."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    mod_idx = 0.42 * np.exp(-t * 5.5)
    fm = np.sin(2.0 * np.pi * freq * t + mod_idx * np.sin(2.0 * np.pi * (freq * 3.0) * t)) * np.exp(-t * 0.92)
    warm = 0.45 * np.sin(2.0 * np.pi * freq * 1.0018 * t) * np.exp(-t * 0.78)
    shimmer = 0.08 * np.sin(2.0 * np.pi * freq * 4.0 * t) * np.exp(-t * 6.5) if freq * 4 < 7500 else 0.0
    sig = fm + warm + shimmer
    att = int(0.015 * SR)
    sig[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    fo = int(0.22 * SR)
    sig[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return _norm_active_rms(_to_stereo(sig, spread_ms=2.2, gain_r=1.02), 0.116, 0.60)


# --- GUITAR PACKS ---

def _synth_nylon_warm(freq: float, dur: float, rng: np.random.Generator) -> np.ndarray:
    damp = float(np.clip(0.9968 - freq / 220_000.0, 0.988, 0.9968))
    buf = _karplus_strong_frac(freq, dur, damp=damp, bright_a=0.56, pick_lpf=min(3200.0, freq * 5.5), rng=rng)
    sos_body = signal.butter(2, [130.0, 3900.0], btype="band", fs=SR, output="sos")
    sig = signal.sosfilt(sos_body, buf).astype(np.float32)
    att = int(0.006 * SR)
    sig[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    fo = int(0.20 * SR)
    sig[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return _norm_active_rms(_to_stereo(sig, spread_ms=0.9, gain_r=0.97), 0.118, 0.64)


def _synth_jazz_hollowbody(freq: float, dur: float, rng: np.random.Generator) -> np.ndarray:
    """Полуакустическая джаз-гитара с приглушённым тоном и тёплым сустейном."""
    damp = float(np.clip(0.9978 - freq / 260_000.0, 0.990, 0.9978))
    buf = _karplus_strong_frac(freq, dur, damp=damp, bright_a=0.62, pick_lpf=min(2400.0, freq * 4.5), rng=rng)
    # Мягкий джазовый хамбакер + лёгкая ламповая теплота
    sos_hb = signal.butter(2, [150.0, 2600.0], btype="band", fs=SR, output="sos")
    sig = signal.sosfilt(sos_hb, buf).astype(np.float32)
    sig = np.tanh(sig * 1.45)
    att = int(0.009 * SR)
    sig[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    fo = int(0.20 * SR)
    sig[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return _norm_active_rms(_to_stereo(sig, spread_ms=1.4, gain_r=1.02), 0.118, 0.64)


def _synth_muted_lofi_pluck(freq: float, dur: float, rng: np.random.Generator) -> np.ndarray:
    """Приглушённая пальцевая гитара (palm-mute) для уютного ритмичного аккомпанемента."""
    damp = float(np.clip(0.9915 - freq / 160_000.0, 0.980, 0.9915))
    buf = _karplus_strong_frac(freq, dur, damp=damp, bright_a=0.50, pick_lpf=min(2200.0, freq * 4.0), rng=rng)
    t = np.arange(len(buf), dtype=np.float32) / SR
    # Подмешиваем капельку чистого деревянного резонанса в атаке
    wood = 0.12 * np.sin(2.0 * np.pi * freq * t) * np.exp(-t * 3.8)
    sos_m = signal.butter(2, [160.0, 3100.0], btype="band", fs=SR, output="sos")
    sig = signal.sosfilt(sos_m, buf).astype(np.float32) + wood
    att = int(0.005 * SR)
    sig[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    fo = int(0.18 * SR)
    sig[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return _norm_active_rms(_to_stereo(sig, spread_ms=0.7, gain_r=0.95), 0.118, 0.64)


# --- BASS PACKS ---

def _synth_upright_wood(freq: float, dur: float, rng: np.random.Generator) -> np.ndarray:
    """Акустический контрабас с живым щипком пальца и деревянной серединой."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    p_env = 1.0 + 0.018 * np.exp(-t * 32.0)
    ph = (2.0 * np.pi * np.cumsum(freq * p_env, dtype=np.float64) / SR).astype(np.float32)
    sig = (
        1.00 * np.sin(ph) * np.exp(-t * 1.15)
        + 0.52 * np.sin(2.0 * ph) * np.exp(-t * 2.1)
        + 0.28 * np.sin(3.0 * ph) * np.exp(-t * 3.8)
        + 0.14 * np.sin(4.0 * ph) * np.exp(-t * 7.0)
    )
    pluck = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 65.0)
    sos_p = signal.butter(2, [180.0, 950.0], btype="band", fs=SR, output="sos")
    sig += signal.sosfilt(sos_p, pluck).astype(np.float32) * 0.22
    sig = np.tanh(sig * 1.25)
    att = int(0.012 * SR)
    sig[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    fo = int(0.18 * SR)
    sig[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return _norm_active_rms(_to_stereo(sig), 0.165, 0.76)


def _synth_muted_pbass(freq: float, dur: float) -> np.ndarray:
    """Глухой винтажный Precision Bass (flatwound)."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    p_env = 1.0 + 0.010 * np.exp(-t * 50.0)
    ph = (2.0 * np.pi * np.cumsum(freq * p_env, dtype=np.float64) / SR).astype(np.float32)
    sig = (
        1.00 * np.sin(ph) * np.exp(-t * 0.68)
        + 0.45 * np.sin(2.0 * ph) * np.exp(-t * 1.55)
        + 0.20 * np.sin(3.0 * ph) * np.exp(-t * 3.0)
        + 0.08 * np.sin(4.0 * ph) * np.exp(-t * 6.5)
    )
    sig = np.tanh(sig * 1.45)
    att = int(0.008 * SR)
    sig[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    fo = int(0.16 * SR)
    sig[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return _norm_active_rms(_to_stereo(sig), 0.165, 0.76)


def _synth_warm_sub_tape(freq: float, dur: float) -> np.ndarray:
    """Мягкий аналоговый плёночный бас (LPF saw+sine для tokyo/cyber/dreamy)."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    ph = 2.0 * np.pi * freq * t
    saw = np.zeros(n, dtype=np.float32)
    for h in range(1, 7):
        saw += (1.0 / h) * np.sin(h * ph) * np.exp(-t * (0.45 + 0.45 * h))
    sig = 0.75 * np.sin(ph) * np.exp(-t * 0.45) + 0.45 * saw
    sos = signal.butter(3, min(420.0, freq * 4.5), btype="low", fs=SR, output="sos")
    sig = np.tanh(signal.sosfilt(sos, sig).astype(np.float32) * 1.4)
    att = int(0.015 * SR)
    sig[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    fo = int(0.18 * SR)
    sig[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return _norm_active_rms(_to_stereo(sig), 0.165, 0.76)


def generate_instruments(assets_root: Path, force: bool, rng: np.random.Generator) -> int:
    count = 0
    inst_root = assets_root / "instruments"
    specs = [
        ("felt_piano", "felt_intimate",     range(42, 85, 3), lambda f: _synth_felt_intimate(f, 2.8, rng)),
        ("felt_piano", "upright_dusty",     range(42, 85, 3), lambda f: _synth_upright_dusty(f, 2.8, rng)),
        ("rhodes",     "rhodes_mk1_warm",   range(42, 85, 3), lambda f: _synth_rhodes_mk1(f, 2.8)),
        ("rhodes",     "wurlitzer_vintage", range(42, 85, 3), lambda f: _synth_wurlitzer_vintage(f, 2.8)),
        ("rhodes",     "dream_ep_bell",     range(45, 85, 3), lambda f: _synth_dream_ep_bell(f, 2.8)),
        ("guitar",     "nylon_warm",        range(45, 85, 3), lambda f: _synth_nylon_warm(f, 2.6, rng)),
        ("guitar",     "jazz_hollowbody",   range(45, 85, 3), lambda f: _synth_jazz_hollowbody(f, 2.6, rng)),
        ("guitar",     "muted_lofi_pluck",  range(48, 85, 3), lambda f: _synth_muted_lofi_pluck(f, 2.4, rng)),
        ("bass",       "upright_wood",      range(31, 62, 3), lambda f: _synth_upright_wood(f, 2.4, rng)),
        ("bass",       "muted_pbass",       range(31, 62, 3), lambda f: _synth_muted_pbass(f, 2.4)),
        ("bass",       "warm_sub_tape",     range(31, 62, 3), lambda f: _synth_warm_sub_tape(f, 2.4)),
    ]

    for cat, pack_name, midi_range, fn in specs:
        pack_dir = inst_root / cat / pack_name
        if not _should_generate(pack_dir, force):
            continue
        if force:
            _clear_wavs(pack_dir)
        pack_dir.mkdir(parents=True, exist_ok=True)
        for midi in midi_range:
            wav = fn(_midi_to_hz(midi))
            fname = f"m{midi:03d}_{_midi_to_name(midi)}.wav"
            sf.write(pack_dir / fname, wav, SR, subtype="PCM_16")
            count += 1
        print(f"  [inst] {cat}/{pack_name}: {len(list(midi_range))} нот")

    return count


# ===================== 3. AMBIENCE (16 БЕСШОВНЫХ СТЕРЕО-ЛУПОВ) =====================

def generate_ambience(assets_root: Path, force: bool, rng: np.random.Generator) -> int:
    count = 0
    amb_root = assets_root / "ambience"
    loop_sec = 18.0
    raw_n = int((loop_sec + 3.5) * SR)
    t = np.arange(raw_n, dtype=np.float32) / SR

    def stereo_band(lo: float, hi: float, rms: float, brown: bool = False) -> np.ndarray:
        gen = _brown_noise if brown else _pink_noise
        l, r = gen(raw_n, rng), gen(raw_n, rng)
        sos = signal.butter(2, [lo, hi], btype="band", fs=SR, output="sos")
        st = np.stack([signal.sosfilt(sos, l), signal.sosfilt(sos, r)], axis=1).astype(np.float32)
        return _norm_active_rms(st, rms, 0.35)

    def add_micro_drops(base: np.ndarray, n_drops: int, freq_range: tuple[float, float], amp: float) -> np.ndarray:
        out = base.copy()
        for _ in range(n_drops):
            idx = int(rng.integers(0, raw_n - 2000))
            plen = int(rng.integers(400, 1400))
            tp = np.arange(plen, dtype=np.float32) / SR
            f0 = float(rng.uniform(*freq_range))
            drop = np.sin(2.0 * np.pi * (f0 * (1.0 + 0.35 * tp * 12.0)) * tp) * np.exp(-tp * 55.0)
            ch = int(rng.integers(0, 2))
            out[idx : idx + plen, ch] += drop * np.float32(rng.uniform(0.3, 1.0) * amp)
        return out

    def save_scene(cat: str, fname: str, raw_audio: np.ndarray, rms: float) -> None:
        nonlocal count
        folder = amb_root / cat
        folder.mkdir(parents=True, exist_ok=True)
        loop = _make_seamless_loop(_norm_active_rms(raw_audio, rms, 0.35), loop_sec=loop_sec, xfade_sec=3.0)
        sf.write(folder / fname, loop, SR, subtype="PCM_16")
        count += 1

    # 1. RAIN (2 сцены — глухой уютный дождь «за стеклом»)
    if _should_generate(amb_root / "rain", force):
        if force:
            _clear_wavs(amb_root / "rain")
        r1 = stereo_band(260.0, 1850.0, 0.030) * (0.88 + 0.12 * np.sin(2 * np.pi * 0.11 * t)[:, None])
        r1 = add_micro_drops(r1, 85, (750.0, 1650.0), 0.025)
        save_scene("rain", "rain_window_soft.wav", r1, 0.030)

        r2 = stereo_band(200.0, 1550.0, 0.028) + stereo_band(110.0, 420.0, 0.012, brown=True)
        r2 = add_micro_drops(r2, 60, (550.0, 1200.0), 0.022)
        save_scene("rain", "rain_night_porch.wav", r2, 0.030)

    # 2. CAFE (2 сцены)
    if _should_generate(amb_root / "cafe", force):
        if force:
            _clear_wavs(amb_root / "cafe")
        c1 = stereo_band(240.0, 1750.0, 0.026) * (0.78 + 0.22 * np.sin(2 * np.pi * 0.23 * t)[:, None])
        # Мягкий далёкий звон посуды в ревербе
        for _ in range(9):
            idx = int(rng.integers(0, raw_n - 8000))
            tp = np.arange(6000, dtype=np.float32) / SR
            clink = (np.sin(2 * np.pi * float(rng.uniform(1450, 2100)) * tp) * np.exp(-tp * 22.0)) * 0.020
            ch = int(rng.integers(0, 2))
            c1[idx : idx + 6000, ch] += clink
        save_scene("cafe", "cafe_cozy_murmur.wav", c1, 0.028)

        c2 = stereo_band(250.0, 1950.0, 0.025) * (0.82 + 0.18 * np.sin(2 * np.pi * 0.17 * t + 1.1)[:, None])
        save_scene("cafe", "cafe_rainy_morning.wav", c2, 0.028)

    # 3. FOREST (2 сцены)
    if _should_generate(amb_root / "forest", force):
        if force:
            _clear_wavs(amb_root / "forest")
        f1 = stereo_band(280.0, 2400.0, 0.024) * (0.70 + 0.30 * np.sin(2 * np.pi * 0.15 * t)[:, None])
        for _ in range(7):
            idx = int(rng.integers(0, raw_n - 20000))
            tp = np.arange(16000, dtype=np.float32) / SR
            fb = float(rng.uniform(1950, 2650)) + 260.0 * np.sin(2 * np.pi * 5.0 * tp)
            bird = np.sin(2 * np.pi * np.cumsum(fb) / SR) * np.exp(-((tp - 0.16) / 0.055) ** 2) * 0.018
            ch = int(rng.integers(0, 2))
            f1[idx : idx + 16000, ch] += bird
        save_scene("forest", "forest_morning_breeze.wav", f1, 0.028)

        f2 = stereo_band(260.0, 2100.0, 0.026) * (0.80 + 0.20 * np.sin(2 * np.pi * 0.31 * t)[:, None])
        save_scene("forest", "forest_brook_leaves.wav", f2, 0.028)

    # 4. CITY (2 сцены)
    if _should_generate(amb_root / "city", force):
        if force:
            _clear_wavs(amb_root / "city")
        ci1 = stereo_band(180.0, 1450.0, 0.026, brown=True) * (0.82 + 0.18 * np.sin(2 * np.pi * 0.09 * t)[:, None])
        save_scene("city", "city_distant_night.wav", ci1, 0.028)

        # Ночной далёкий поезд / метро Токио (лёгкая пульсация колёс)
        ci2 = stereo_band(160.0, 1550.0, 0.025)
        rail = 0.86 + 0.14 * np.sin(2 * np.pi * 2.4 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.12 * t))
        ci2 *= rail[:, None]
        save_scene("city", "city_tokyo_subway.wav", ci2, 0.028)

    # 5. SEA (2 сцены)
    if _should_generate(amb_root / "sea", force):
        if force:
            _clear_wavs(amb_root / "sea")
        wave_env = 0.42 + 0.58 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.125 * t)) ** 1.6
        s1 = stereo_band(220.0, 1600.0, 0.028) * wave_env[:, None]
        save_scene("sea", "sea_calm_waves.wav", s1, 0.028)

        # Тёплый берег + деликатные вечерние цикады
        s2 = stereo_band(220.0, 1500.0, 0.022) * wave_env[:, None]
        cic = np.sin(2 * np.pi * 3450.0 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 7.5 * t)) * 0.005
        s2 += np.stack([cic, cic * 0.85], axis=1)
        save_scene("sea", "sea_summer_evening.wav", s2, 0.028)

    # 6. FIRE (2 сцены)
    if _should_generate(amb_root / "fire", force):
        if force:
            _clear_wavs(amb_root / "fire")
        for fname, n_pops, hi_cut in [("fire_cozy_hearth.wav", 65, 2200.0), ("fire_autumn_cabin.wav", 42, 1800.0)]:
            base = stereo_band(210.0, hi_cut, 0.024)
            for _ in range(n_pops):
                idx = int(rng.integers(0, raw_n - 900))
                plen = int(rng.integers(140, 480))
                tp = np.arange(plen, dtype=np.float32) / SR
                pop = rng.standard_normal(plen).astype(np.float32) * np.exp(-tp * 85.0)
                sos_p = signal.butter(2, [500.0, 3400.0], btype="band", fs=SR, output="sos")
                pop = signal.sosfilt(sos_p, pop).astype(np.float32) * float(rng.uniform(0.03, 0.11))
                ch = int(rng.integers(0, 2))
                base[idx : idx + plen, ch] += pop
            save_scene("fire", fname, base, 0.030)

    # 7. WIND (2 сцены)
    if _should_generate(amb_root / "wind", force):
        if force:
            _clear_wavs(amb_root / "wind")
        w1 = stereo_band(220.0, 1400.0, 0.026) * (0.62 + 0.38 * np.sin(2 * np.pi * 0.10 * t)[:, None])
        save_scene("wind", "wind_soft_dusk.wav", w1, 0.026)

        w2 = stereo_band(260.0, 1750.0, 0.024) * (0.70 + 0.30 * np.sin(2 * np.pi * 0.075 * t + 0.8)[:, None])
        save_scene("wind", "wind_high_clouds.wav", w2, 0.026)

    # 8. VINYL (2 текстурные сцены — пластинка и старая кассета)
    if _should_generate(amb_root / "vinyl", force):
        if force:
            _clear_wavs(amb_root / "vinyl")
        v1 = stereo_band(280.0, 4800.0, 0.016)
        for _ in range(110):
            idx = int(rng.integers(0, raw_n - 400))
            plen = int(rng.integers(35, 140))
            tp = np.arange(plen, dtype=np.float32) / SR
            tick = rng.standard_normal(plen).astype(np.float32) * np.exp(-tp * 220.0) * float(rng.uniform(0.02, 0.09))
            ch = int(rng.integers(0, 2))
            v1[idx : idx + plen, ch] += tick
        save_scene("vinyl", "vinyl_warm_dust.wav", v1, 0.028)

        v2 = stereo_band(340.0, 4200.0, 0.020) * (0.90 + 0.10 * np.sin(2 * np.pi * 0.35 * t)[:, None])
        for _ in range(45):
            idx = int(rng.integers(0, raw_n - 400))
            plen = int(rng.integers(50, 180))
            tp = np.arange(plen, dtype=np.float32) / SR
            tick = rng.standard_normal(plen).astype(np.float32) * np.exp(-tp * 180.0) * float(rng.uniform(0.02, 0.07))
            ch = int(rng.integers(0, 2))
            v2[idx : idx + plen, ch] += tick
        save_scene("vinyl", "vinyl_tape_cassette.wav", v2, 0.028)

    print(f"  [ambience] готово: {count} бесшовных лупов")
    return count


# ===================== 4. FOLEY (26 ДЕТАЛЕЙ ПО ВСЕМ 8 КАТЕГОРИЯМ) =====================

def generate_foley(assets_root: Path, force: bool, rng: np.random.Generator) -> int:
    count = 0
    foley_root = assets_root / "foley"

    def save_cat(cat: str, items: list[tuple[str, np.ndarray]]) -> None:
        nonlocal count
        folder = foley_root / cat
        if not _should_generate(folder, force):
            return
        if force:
            _clear_wavs(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for fname, audio in items:
            # Мягкий микро-фейд по краям против щелчков
            fi = min(len(audio) // 8, int(0.006 * SR))
            fo = min(len(audio) // 4, int(0.06 * SR))
            a = audio.copy()
            a[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
            a[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]
            sf.write(folder / fname, a, SR, subtype="PCM_16")
            count += 1

    # 1. CASSETTE (3 механических звука деки)
    def mk_click(dur: float, hits: list[tuple[float, float, float]], thud_t: float, thud_f: float) -> np.ndarray:
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float32) / SR
        sig = np.zeros(n, dtype=np.float32)
        for pos, amp, k in hits:
            sig += rng.standard_normal(n).astype(np.float32) * np.exp(-np.abs(t - pos) * k) * amp
        thud = np.sin(2 * np.pi * thud_f * t) * np.exp(-np.maximum(0.0, t - thud_t) * 32.0) * (t >= thud_t)
        sos = signal.butter(2, [240.0, 3800.0], btype="band", fs=SR, output="sos")
        out = signal.sosfilt(sos, sig).astype(np.float32) + thud * 0.34
        return _norm_active_rms(_to_stereo(out, 0.45), 0.11, 0.52)

    save_cat("cassette", [
        ("deck_play_click.wav",   mk_click(0.45, [(0.04, 0.9, 180.0), (0.13, 1.2, 130.0)], 0.12, 115.0)),
        ("tape_insert_clack.wav", mk_click(0.65, [(0.06, 0.7, 120.0), (0.24, 1.3, 145.0), (0.31, 0.6, 170.0)], 0.24, 96.0)),
        ("tape_stop_click.wav",   mk_click(0.38, [(0.05, 1.1, 160.0), (0.11, 0.5, 200.0)], 0.05, 132.0)),
    ])

    # 2. VINYL (3 звука проигрывателя)
    def mk_needle(dur: float, drop_t: float) -> np.ndarray:
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float32) / SR
        thump = np.sin(2 * np.pi * 76.0 * t) * np.exp(-np.maximum(0.0, t - drop_t) * 18.0) * (t >= drop_t)
        hiss = _pink_noise(n, rng) * np.clip((t - drop_t) / 0.14, 0.0, 1.0) * np.exp(-t * 1.9) * 0.24
        sos = signal.butter(2, [60.0, 4200.0], btype="band", fs=SR, output="sos")
        out = signal.sosfilt(sos, thump * 0.48 + hiss).astype(np.float32)
        return _norm_active_rms(_to_stereo(out, 0.65), 0.085, 0.45)

    def mk_sleeve() -> np.ndarray:
        n = int(0.85 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        env = np.maximum(0.0, np.sin(np.pi * np.clip(t / 0.75, 0.0, 1.0))) ** 1.4
        noise = _pink_noise(n, rng) * env
        sos = signal.butter(2, [650.0, 3200.0], btype="band", fs=SR, output="sos")
        return _norm_active_rms(_to_stereo(signal.sosfilt(sos, noise), 1.4), 0.075, 0.40)

    save_cat("vinyl", [
        ("needle_drop_warm.wav",    mk_needle(1.05, 0.08)),
        ("needle_drop_soft.wav",    mk_needle(0.90, 0.12)),
        ("record_sleeve_slide.wav", mk_sleeve()),
    ])

    # 3. CAFE (4 уютные детали кофейни)
    def mk_cup(f1: float, f2: float, double: bool = False) -> np.ndarray:
        n = int(0.95 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        def hit(ts: float, amp: float) -> np.ndarray:
            dt = np.maximum(0.0, t - ts)
            m = (t >= ts).astype(np.float32)
            return m * amp * (
                np.sin(2 * np.pi * f1 * dt) * np.exp(-dt * 17.0)
                + 0.55 * np.sin(2 * np.pi * f2 * dt) * np.exp(-dt * 25.0)
                + 0.25 * np.sin(2 * np.pi * (f2 * 1.48) * dt) * np.exp(-dt * 36.0)
            )
        sig = hit(0.05, 1.0) + (hit(0.32, 0.72) if double else 0.0)
        st = _simple_reverb(_to_stereo(sig, 1.2, 0.92), decay_sec=0.8, wet=0.35, rng=rng)
        return _norm_active_rms(st, 0.080, 0.42)

    def mk_steam_short() -> np.ndarray:
        n = int(1.3 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        env = np.clip(t / 0.18, 0.0, 1.0) * np.exp(-np.maximum(0.0, t - 0.20) * 2.8)
        sos = signal.butter(2, [900.0, 3600.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, _pink_noise(n, rng) * env).astype(np.float32)
        return _norm_active_rms(_to_stereo(sig, 1.0), 0.072, 0.38)

    save_cat("cafe", [
        ("cup_clink_soft.wav",  mk_cup(1680.0, 3120.0, double=False)),
        ("spoon_stir_mug.wav",  mk_cup(1920.0, 3480.0, double=True)),
        ("steam_wand_short.wav", mk_steam_short()),
        ("page_turn_cafe.wav",  mk_sleeve()),
    ])

    # 4. RAIN (3 дождливые детали)
    def mk_thunder(dur: float, peak_t: float, hi_cut: float) -> np.ndarray:
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float32) / SR
        env = np.clip(t / peak_t, 0.0, 1.0) * np.exp(-np.maximum(0.0, t - peak_t) * 1.05)
        rumble = _pink_noise(n, rng) * env * (0.72 + 0.28 * np.sin(2 * np.pi * 1.7 * t))
        sos = signal.butter(2, [48.0, hi_cut], btype="band", fs=SR, output="sos")
        st = _to_stereo(signal.sosfilt(sos, rumble), spread_ms=5.5, gain_r=0.95)
        return _norm_active_rms(st, 0.095, 0.44)

    def mk_drops_cluster() -> np.ndarray:
        n = int(1.6 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        sig = np.zeros(n, dtype=np.float32)
        for pos, f0 in [(0.12, 920.0), (0.38, 1280.0), (0.61, 840.0), (1.05, 1140.0)]:
            dt = np.maximum(0.0, t - pos)
            m = (t >= pos).astype(np.float32)
            sig += m * np.sin(2 * np.pi * f0 * (1.0 + 3.5 * dt) * dt) * np.exp(-dt * 42.0)
        st = _simple_reverb(_to_stereo(sig, 1.8), decay_sec=0.9, wet=0.45, rng=rng)
        return _norm_active_rms(st, 0.075, 0.40)

    save_cat("rain", [
        ("distant_thunder_low.wav",  mk_thunder(3.6, 0.45, 240.0)),
        ("deep_thunder_roll.wav",    mk_thunder(4.2, 0.70, 200.0)),
        ("window_drops_cluster.wav", mk_drops_cluster()),
    ])

    # 5. CITY (3 ночных городских детали, включая японский сигнал станции)
    def mk_passby(dur: float, lo: float, hi: float) -> np.ndarray:
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float32) / SR
        env = np.exp(-((t - dur * 0.48) / (dur * 0.22)) ** 2)
        raw = _pink_noise(n, rng) * env
        sos = signal.butter(2, [lo, hi], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, raw).astype(np.float32)
        # Плавная панорама слева направо
        pan = np.linspace(0.0, 1.0, n, dtype=np.float32)
        st = np.stack([sig * np.cos(pan * np.pi * 0.5), sig * np.sin(pan * np.pi * 0.5)], axis=1)
        return _norm_active_rms(st, 0.082, 0.42)

    def mk_tokyo_chime() -> np.ndarray:
        """Мягкий 3-нотный сигнал японской станции в далёком ревербе."""
        n = int(2.6 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        sig = np.zeros(n, dtype=np.float32)
        for pos, freq in [(0.10, 659.25), (0.48, 783.99), (0.86, 1046.50)]:
            dt = np.maximum(0.0, t - pos)
            m = (t >= pos).astype(np.float32)
            note = (np.sin(2 * np.pi * freq * dt) + 0.22 * np.sin(4 * np.pi * freq * dt)) * np.exp(-dt * 2.8)
            sig += m * note
        sos = signal.butter(2, [320.0, 2600.0], btype="band", fs=SR, output="sos")
        st = _simple_reverb(_to_stereo(signal.sosfilt(sos, sig), 2.5), decay_sec=1.6, wet=0.62, rng=rng)
        return _norm_active_rms(st, 0.072, 0.36)

    save_cat("city", [
        ("distant_train_whoosh.wav", mk_passby(3.4, 140.0, 1300.0)),
        ("wet_car_pass.wav",         mk_passby(2.6, 220.0, 1800.0)),
        ("tokyo_station_chime.wav",  mk_tokyo_chime()),
    ])

    # 6. FIRE (4 осенне-домашние детали)
    def mk_wood_pop() -> np.ndarray:
        n = int(0.55 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        env = np.exp(-np.abs(t - 0.08) * 145.0) + 0.65 * np.exp(-np.abs(t - 0.23) * 165.0)
        sos = signal.butter(2, [520.0, 3900.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, rng.standard_normal(n).astype(np.float32) * env).astype(np.float32)
        return _norm_active_rms(_to_stereo(sig, 0.9), 0.095, 0.45)

    def mk_match() -> np.ndarray:
        n = int(1.05 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        strike = np.exp(-np.abs(t - 0.14) * 55.0)
        flare = np.clip((t - 0.20) / 0.08, 0.0, 1.0) * np.exp(-np.maximum(0.0, t - 0.24) * 4.2) * (t >= 0.20)
        sos_s = signal.butter(2, [900.0, 4200.0], btype="band", fs=SR, output="sos")
        sos_f = signal.butter(2, [280.0, 2200.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos_s, rng.standard_normal(n).astype(np.float32) * strike) + 0.6 * signal.sosfilt(sos_f, _pink_noise(n, rng) * flare)
        return _norm_active_rms(_to_stereo(sig, 0.8), 0.088, 0.42)

    def mk_pencil() -> np.ndarray:
        n = int(0.90 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        strokes = (
            np.exp(-((t - 0.18) / 0.07) ** 2)
            + 0.8 * np.exp(-((t - 0.42) / 0.06) ** 2)
            + 0.9 * np.exp(-((t - 0.65) / 0.08) ** 2)
        )
        sos = signal.butter(2, [1100.0, 3800.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, rng.standard_normal(n).astype(np.float32) * strokes).astype(np.float32)
        return _norm_active_rms(_to_stereo(sig, 0.6), 0.072, 0.36)

    save_cat("fire", [
        ("wood_crackle_double.wav", mk_wood_pop()),
        ("match_strike_light.wav",  mk_match()),
        ("book_page_flip.wav",      mk_sleeve()),
        ("pencil_sketch_short.wav", mk_pencil()),
    ])

    # 7. FOREST (3 природные детали)
    def mk_bird() -> np.ndarray:
        n = int(1.4 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        f = 2280.0 + 360.0 * np.sin(2 * np.pi * 4.5 * t)
        env = np.exp(-((t - 0.28) / 0.075) ** 2) + 0.78 * np.exp(-((t - 0.68) / 0.095) ** 2)
        sig = np.sin(2 * np.pi * np.cumsum(f) / SR) * env
        st = _simple_reverb(_to_stereo(sig, 2.5, 0.88), decay_sec=1.3, wet=0.55, rng=rng)
        return _norm_active_rms(st, 0.070, 0.36)

    def mk_owl() -> np.ndarray:
        n = int(1.9 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        f = 420.0 - 45.0 * np.clip(t / 1.5, 0.0, 1.0)
        env = np.exp(-((t - 0.35) / 0.14) ** 2) + 0.85 * np.exp(-((t - 1.05) / 0.22) ** 2)
        sig = np.sin(2 * np.pi * np.cumsum(f) / SR) * env
        st = _simple_reverb(_to_stereo(sig, 3.0), decay_sec=1.6, wet=0.60, rng=rng)
        return _norm_active_rms(st, 0.075, 0.38)

    def mk_wind_chime() -> np.ndarray:
        n = int(2.2 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        sig = np.zeros(n, dtype=np.float32)
        for pos, f0 in [(0.08, 1046.5), (0.28, 1318.5), (0.52, 1568.0), (0.88, 1174.7)]:
            dt = np.maximum(0.0, t - pos)
            m = (t >= pos).astype(np.float32)
            sig += m * (np.sin(2 * np.pi * f0 * dt) + 0.3 * np.sin(2 * np.pi * f0 * 2.75 * dt)) * np.exp(-dt * 2.6)
        sos = signal.butter(2, 3200.0, btype="low", fs=SR, output="sos")
        st = _simple_reverb(_to_stereo(signal.sosfilt(sos, sig), 2.2), decay_sec=1.4, wet=0.55, rng=rng)
        return _norm_active_rms(st, 0.068, 0.36)

    save_cat("forest", [
        ("soft_bird_two_notes.wav", mk_bird()),
        ("distant_owl_call.wav",    mk_owl()),
        ("bamboo_wind_chime.wav",   mk_wind_chime()),
    ])

    # 8. SEA (3 летние детали)
    def mk_wave_wash() -> np.ndarray:
        n = int(3.2 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        env = np.maximum(0.0, np.sin(np.pi * np.clip(t / 3.0, 0.0, 1.0))) ** 1.7
        sos = signal.butter(2, [220.0, 1750.0], btype="band", fs=SR, output="sos")
        sig = signal.sosfilt(sos, _pink_noise(n, rng) * env).astype(np.float32)
        return _norm_active_rms(_to_stereo(sig, 3.2), 0.080, 0.40)

    def mk_gull() -> np.ndarray:
        n = int(1.6 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        f = 1580.0 - 420.0 * np.clip((t - 0.15) / 0.65, 0.0, 1.0)
        env = np.exp(-((t - 0.42) / 0.18) ** 2)
        sig = (np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.25 * np.sin(4 * np.pi * np.cumsum(f) / SR)) * env
        sos = signal.butter(2, [500.0, 2600.0], btype="band", fs=SR, output="sos")
        st = _simple_reverb(_to_stereo(signal.sosfilt(sos, sig), 3.0), decay_sec=1.6, wet=0.65, rng=rng)
        return _norm_active_rms(st, 0.064, 0.34)

    def mk_cicada() -> np.ndarray:
        n = int(1.8 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        env = (np.maximum(0.0, np.sin(np.pi * np.clip(t / 1.8, 0.0, 1.0))) ** 1.5) * (0.4 + 0.6 * (0.5 + 0.5 * np.sin(2 * np.pi * 8.0 * t)))
        sig = np.sin(2 * np.pi * 3350.0 * t) * env
        return _norm_active_rms(_to_stereo(sig, 2.0), 0.055, 0.30)

    save_cat("sea", [
        ("soft_wave_wash.wav",    mk_wave_wash()),
        ("distant_gull_echo.wav", mk_gull()),
        ("warm_cicada_pulse.wav", mk_cicada()),
    ])

    print(f"  [foley] готово: {count} one-shot деталей")
    return count


# ===================== 5. VOX (EDGE-TTS + ВИНТАЖНЫЙ КИНО-ФИЛЬТР) =====================

def _read_audio_any(path: Path) -> np.ndarray:
    try:
        data, file_sr = sf.read(path, dtype="float32", always_2d=True)
        mono = np.mean(data, axis=1)
        if file_sr != SR:
            g = int(np.gcd(SR, file_sr))
            mono = signal.resample_poly(mono, SR // g, file_sr // g).astype(np.float32)
        return mono
    except Exception:
        ffmpeg = _find_ffmpeg()
        if not ffmpeg:
            raise RuntimeError("Для декодирования MP3 от edge-tts нужен ffmpeg или обновлённый soundfile")
        cmd = [
            ffmpeg, "-v", "error", "-i", str(path),
            "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(SR), "pipe:1",
        ]
        raw = subprocess.run(cmd, check=True, capture_output=True).stdout
        return np.frombuffer(raw, dtype=np.float32).copy()


def _process_vintage_vox(mono: np.ndarray) -> np.ndarray | None:
    """Превращает чистый TTS в мягкую винтажную реплику из старого кино/радио."""
    mono = mono - float(np.mean(mono))
    peak = float(np.max(np.abs(mono)))
    if peak < 1e-4:
        return None

    # 1. Обрезаем лишнюю тишину по краям
    hits = np.flatnonzero(np.abs(mono) >= peak * 0.015)
    if len(hits) == 0:
        return None
    s = max(0, int(hits[0]) - int(0.04 * SR))
    e = min(len(mono), int(hits[-1]) + int(0.12 * SR))
    seg = mono[s:e].copy()
    if len(seg) < int(0.25 * SR):
        return None

    # 2. Киношный / радио-фильтр (срезаем гул и современную резкость диктора)
    sos_hp = signal.butter(3, 360.0, btype="high", fs=SR, output="sos")
    sos_lp = signal.butter(3, 2350.0, btype="low", fs=SR, output="sos")
    seg = signal.sosfilt(sos_hp, seg).astype(np.float32)
    seg = signal.sosfilt(sos_lp, seg).astype(np.float32)

    # 3. Мягкая ламповая/плёночная компрессия и теплота
    rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-7
    seg = np.tanh((seg / (rms * 3.0)) * 1.45).astype(np.float32)

    # 4. Мягкие края
    fi = min(len(seg) // 6, int(0.03 * SR))
    fo = min(len(seg) // 4, int(0.10 * SR))
    seg[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    seg[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)

    return _norm_active_rms(_to_stereo(seg, spread_ms=0.8, gain_r=0.98), 0.115, 0.58)


async def _tts_generate_file(text: str, voice: str, rate: str, pitch: str, out_mp3: Path) -> None:
    import edge_tts
    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
    await comm.save(str(out_mp3))


def generate_vox(assets_root: Path, force: bool) -> int:
    try:
        import edge_tts  # noqa: F401
    except ImportError:
        print("  [vox] edge-tts не установлен — пропуск. Установите: pip install edge-tts")
        return 0

    count = 0
    vox_root = assets_root / "vox"

    async def _run_all() -> int:
        nonlocal count
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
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
        return count

    try:
        return asyncio.run(_run_all())
    except Exception as exc:
        print(f"  [vox] не удалось сгенерировать (нет сети?): {exc}")
        return count


# ===================== CLI =====================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Полный синтетический генератор библиотеки LoFi Forge (drums, instruments, ambience, foley, vox)."
    )
    parser.add_argument("--out", type=Path, default=Path("assets"), help="Папка назначения (по умолчанию: assets)")
    parser.add_argument("--force", action="store_true", help="Перезаписать даже непустые папки")
    parser.add_argument(
        "--only",
        type=str,
        default="drums,instruments,ambience,foley,vox",
        help="Какие группы собирать через запятую (drums,instruments,ambience,foley,vox)",
    )
    parser.add_argument("--no-tts", action="store_true", help="Пропустить генерацию голосовых фраз через edge-tts")
    parser.add_argument("--seed", type=int, default=2026, help="Seed генератора")
    args = parser.parse_args()

    groups = {g.strip().lower() for g in args.only.split(",") if g.strip()}
    if args.no_tts:
        groups.discard("vox")

    rng = np.random.default_rng(args.seed)
    print(f"=== Полный синтез ассетов LoFi Forge -> '{args.out}' (force={args.force}) ===")

    n_drums = generate_drums(args.out, args.force, rng) if "drums" in groups else 0
    n_inst = generate_instruments(args.out, args.force, rng) if "instruments" in groups else 0
    n_amb = generate_ambience(args.out, args.force, rng) if "ambience" in groups else 0
    n_foley = generate_foley(args.out, args.force, rng) if "foley" in groups else 0
    n_vox = generate_vox(args.out, args.force) if "vox" in groups else 0

    total = n_drums + n_inst + n_amb + n_foley + n_vox
    print(
        f"\nГотово! Всего файлов: {total} "
        f"(drums={n_drums}, instruments={n_inst}, ambience={n_amb}, foley={n_foley}, vox={n_vox})"
    )


if __name__ == "__main__":
    main()