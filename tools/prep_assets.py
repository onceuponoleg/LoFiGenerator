from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import ndimage, signal

import argparse
import asyncio
import glob
import os
import re
import shutil
import subprocess
from pathlib import Path


TARGET_SR = 44100
SUPPORTED_EXT = {".wav", ".flac", ".ogg", ".aif", ".aiff", ".mp3", ".m4a", ".webm"}

DRUM_PROFILES: dict[str, dict[str, float]] = {
    "kick":  {"hpf": 28.0,  "lpf": 6800.0,  "max_dur": 0.55, "min_gap": 0.25},
    "snare": {"hpf": 110.0, "lpf": 11000.0, "max_dur": 0.50, "min_gap": 0.22},
    "hat":   {"hpf": 320.0, "lpf": 12000.0, "max_dur": 0.26, "min_gap": 0.14},
    "perc":  {"hpf": 160.0, "lpf": 11000.0, "max_dur": 0.38, "min_gap": 0.18},
}

AMBIENCE_PROFILES: dict[str, dict[str, float]] = {
    "rain":   {"hpf": 260.0, "lpf": 1850.0, "rms": 0.030},
    "cafe":   {"hpf": 260.0, "lpf": 2100.0, "rms": 0.028},
    "forest": {"hpf": 280.0, "lpf": 2800.0, "rms": 0.028},
    "city":   {"hpf": 240.0, "lpf": 1700.0, "rms": 0.028},
    "sea":    {"hpf": 250.0, "lpf": 1650.0, "rms": 0.028},
    "fire":   {"hpf": 280.0, "lpf": 2400.0, "rms": 0.030},
    "wind":   {"hpf": 240.0, "lpf": 1600.0, "rms": 0.026},
    "vinyl":  {"hpf": 240.0, "lpf": 6500.0, "rms": 0.038},
}

INSTRUMENT_PROFILES: dict[str, dict[str, float]] = {
    "felt_piano": {"hpf": 110.0, "lpf": 8500.0, "max_dur": 3.8, "min_midi": 40, "max_midi": 88, "rms": 0.13},
    "rhodes":     {"hpf": 110.0, "lpf": 8500.0, "max_dur": 3.8, "min_midi": 40, "max_midi": 88, "rms": 0.13},
    "guitar":     {"hpf": 120.0, "lpf": 8500.0, "max_dur": 3.6, "min_midi": 43, "max_midi": 86, "rms": 0.13},
    "bass":       {"hpf": 32.0,  "lpf": 2800.0, "max_dur": 3.2, "min_midi": 28, "max_midi": 60, "rms": 0.18},
}

SKIP_KEYWORDS = (
    "release", "rel_", "_rel", "pedal", "noise", "mech", "keyoff",
    "hammer", "fret", "slide", "scrape", "click", "thump", "knock", "fx", "rt_", "_rt",
)

NOTE_TO_SEMI = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
MIDI_NOTE_NAMES = ["C", "Cs", "D", "Eb", "E", "F", "Fs", "G", "Ab", "A", "Bb", "B"]


def safe_slug(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    return slug[:48] or "sample"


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
        hits = glob.glob(os.path.join(local_app, "Microsoft", "WinGet", "Packages", "*FFmpeg*", "**", "ffmpeg.exe"), recursive=True)
        if hits:
            return hits[0]
    return None

def load_audio_stereo(path: Path, target_sr: int = TARGET_SR) -> np.ndarray:
    """Читает аудио через soundfile, а mp3/m4a — через ffmpeg."""
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        else:
            data = data[:, :2]
        if sr != target_sr:
            g = int(np.gcd(target_sr, sr))
            data = signal.resample_poly(data, target_sr // g, sr // g, axis=0).astype(np.float32)
        return data
    except Exception:
        ffmpeg = _find_ffmpeg()
        if not ffmpeg:
            raise RuntimeError(f"Не удалось прочитать {path.name} (для mp3/m4a нужен ffmpeg в PATH)")
        cmd = [
            ffmpeg, "-v", "error", "-i", str(path),
            "-f", "f32le", "-acodec", "pcm_f32le",
            "-ac", "2", "-ar", str(target_sr), "pipe:1",
        ]
        raw = subprocess.run(cmd, check=True, capture_output=True).stdout
        if not raw:
            raise RuntimeError(f"ffmpeg вернул пустой поток для {path.name}")
        return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()


# ===================== DRUMS =====================

def slice_long_recording(
    data: np.ndarray,
    sr: int,
    max_dur: float,
    min_gap: float,
    max_slices: int = 16,
) -> list[np.ndarray]:
    mono = np.max(np.abs(data), axis=1)
    global_peak = float(np.max(mono))
    if global_peak < 1e-4:
        return []

    hop = int(0.005 * sr)
    win = int(0.012 * sr)
    n_frames = max(1, (len(mono) - win) // hop)
    env = np.array(
        [float(np.max(mono[i * hop : i * hop + win])) for i in range(n_frames)],
        dtype=np.float32,
    )

    thresh = max(global_peak * 0.14, 0.015)
    min_gap_frames = max(1, int(min_gap / 0.005))

    onsets: list[int] = []
    last_f = -min_gap_frames
    for i in range(1, n_frames):
        if i - last_f < min_gap_frames:
            continue
        is_rise = env[i] >= thresh and (env[i] > env[i - 1] * 1.45 or env[i - 1] < thresh * 0.5)
        if is_rise:
            onsets.append(i * hop)
            last_f = i
            if len(onsets) >= max_slices:
                break

    if not onsets:
        return [data[: int(max_dur * sr)]]

    segments: list[np.ndarray] = []
    pre_pad = int(0.004 * sr)
    max_len = int(max_dur * sr)
    for idx, start in enumerate(onsets):
        s = max(0, start - pre_pad)
        next_s = onsets[idx + 1] - pre_pad if idx + 1 < len(onsets) else len(data)
        e = min(len(data), next_s, s + max_len)
        if e - s > int(0.03 * sr):
            segments.append(data[s:e].copy())
    return segments


def process_oneshot(seg: np.ndarray, sr: int, category: str) -> np.ndarray | None:
    prof = DRUM_PROFILES[category]
    seg = seg - np.mean(seg, axis=0, keepdims=True)
    mono_abs = np.max(np.abs(seg), axis=1)
    peak = float(np.max(mono_abs))
    if peak < 1e-4:
        return None

    start_hits = np.flatnonzero(mono_abs >= peak * 0.016)
    if len(start_hits) == 0:
        return None
    start_idx = max(0, int(start_hits[0]) - int(0.0015 * sr))
    seg = seg[start_idx:]

    max_samples = int(prof["max_dur"] * sr)
    seg = seg[:max_samples]
    mono_abs = np.max(np.abs(seg), axis=1)
    end_hits = np.flatnonzero(mono_abs >= peak * 0.006)
    if len(end_hits) > 0:
        end_idx = min(len(seg), int(end_hits[-1]) + int(0.045 * sr))
        seg = seg[:end_idx]

    if len(seg) < int(0.025 * sr):
        return None

    sos_hp = signal.butter(2, prof["hpf"], btype="high", fs=sr, output="sos")
    sos_lp = signal.butter(2, prof["lpf"], btype="low", fs=sr, output="sos")
    seg = signal.sosfilt(sos_hp, seg, axis=0)
    seg = signal.sosfilt(sos_lp, seg, axis=0).astype(np.float32)

    fi = min(len(seg), int(0.0015 * sr))
    seg[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]

    fo = min(len(seg) // 2, int(0.030 * sr))
    if fo > 4:
        seg[-fo:] *= (np.linspace(1.0, 0.0, fo, dtype=np.float32) ** 1.4)[:, None]

    cur_peak = float(np.max(np.abs(seg)))
    if cur_peak < 1e-5:
        return None
    seg = np.tanh((seg / cur_peak) * 1.18).astype(np.float32)
    final_peak = float(np.max(np.abs(seg)))
    return (seg / final_peak) * np.float32(0.89)


def cmd_drums(raw_dir: Path, out_dir: Path, clear: bool, auto_slice: bool) -> None:
    print("=== Подготовка группы: УДАРНЫЕ (drums) ===")
    total_saved = 0

    for cat, prof in DRUM_PROFILES.items():
        in_cat = raw_dir / cat
        out_cat = out_dir / cat
        in_cat.mkdir(parents=True, exist_ok=True)
        out_cat.mkdir(parents=True, exist_ok=True)

        if clear:
            for old in out_cat.glob("*.wav"):
                old.unlink()

        files = sorted(
            p for p in in_cat.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXT
        )
        if not files:
            print(f"  [{cat:5s}] пусто — положите исходники в {in_cat}")
            continue

        cat_count = 0
        for src in files:
            try:
                audio = load_audio_stereo(src, TARGET_SR)
            except Exception as exc:
                print(f"  [SKIP] {src.name}: {exc}")
                continue

            dur_sec = len(audio) / TARGET_SR
            if auto_slice and dur_sec > 2.2:
                raw_segments = slice_long_recording(
                    audio, TARGET_SR, prof["max_dur"], prof["min_gap"]
                )
                print(f"  [{cat:5s}] {src.name} ({dur_sec:.1f}с) -> нарезано ударов: {len(raw_segments)}")
            else:
                raw_segments = [audio]

            base = safe_slug(src.stem)
            for idx, seg in enumerate(raw_segments):
                cleaned = process_oneshot(seg, TARGET_SR, cat)
                if cleaned is None:
                    continue
                suffix = f"_{idx + 1:02d}" if len(raw_segments) > 1 else ""
                dest = out_cat / f"{base}{suffix}.wav"
                sf.write(dest, cleaned, TARGET_SR, subtype="PCM_16")
                cat_count += 1
                total_saved += 1

        print(f"  [{cat:5s}] готово: {cat_count} семплов -> {out_cat}")

    print(f"\nИтого готовых ударных семплов: {total_saved}")


# ===================== AMBIENCE =====================

def _select_steadiest_segment(audio: np.ndarray, sr: int, target_sec: float) -> np.ndarray:
    dur = len(audio) / sr
    if dur > 16.0:
        trim = int(1.5 * sr)
        audio = audio[trim:-trim]
        dur = len(audio) / sr

    if dur <= target_sec + 4.0:
        return audio.copy()

    sec_count = len(audio) // sr
    win_sec = min(int(target_sec), sec_count)
    mono = np.mean(audio[: sec_count * sr], axis=1).reshape(sec_count, sr)
    rms_1s = np.sqrt(np.mean(mono ** 2, axis=1)) + 1e-7

    best_start = 0
    best_score = float("inf")
    global_med = float(np.median(rms_1s))

    for s in range(0, sec_count - win_sec + 1):
        w = rms_1s[s : s + win_sec]
        med = float(np.median(w))
        if med < max(1e-4, global_med * 0.25):
            continue
        spike_ratio = float(np.max(w)) / med
        variation = float(np.std(w)) / (float(np.mean(w)) + 1e-7)
        score = spike_ratio + 2.0 * variation
        if score < best_score:
            best_score = score
            best_start = s

    return audio[best_start * sr : (best_start + win_sec) * sr].copy()


def _make_seamless_loop(audio: np.ndarray, sr: int, fade_sec: float = 3.5) -> np.ndarray:
    n = len(audio)
    fade_n = min(int(fade_sec * sr), n // 3)
    if fade_n < int(0.2 * sr):
        return audio

    body = audio[:-fade_n].copy()
    tail = audio[-fade_n:]
    theta = np.linspace(0.0, np.pi * 0.5, fade_n, dtype=np.float32)[:, None]
    body[:fade_n] = body[:fade_n] * np.sin(theta) + tail * np.cos(theta)
    return body


def process_ambience_clip(
    audio: np.ndarray,
    sr: int,
    category: str,
    target_sec: float = 45.0,
    fade_sec: float = 3.5,
) -> np.ndarray | None:
    prof = AMBIENCE_PROFILES[category]
    audio = audio - np.mean(audio, axis=0, keepdims=True)
    if len(audio) < int(4.0 * sr) or float(np.max(np.abs(audio))) < 1e-4:
        return None

    seg = _select_steadiest_segment(audio, sr, target_sec=target_sec)
    sos_hp = signal.butter(2, prof["hpf"], btype="high", fs=sr, output="sos")
    sos_lp = signal.butter(2, prof["lpf"], btype="low", fs=sr, output="sos")
    seg = signal.sosfilt(sos_hp, seg, axis=0)
    seg = signal.sosfilt(sos_lp, seg, axis=0).astype(np.float32)

    rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-7
    ceil = rms * 5.0
    seg = (np.tanh(seg / ceil) * ceil).astype(np.float32)

    loop = _make_seamless_loop(seg, sr, fade_sec=fade_sec)
    cur_rms = float(np.sqrt(np.mean(loop ** 2))) + 1e-7
    loop = loop * np.float32(prof["rms"] / cur_rms)

    peak = float(np.max(np.abs(loop)))
    if peak > 0.65:
        loop = (np.tanh(loop * (1.2 / peak)) * np.float32(0.60)).astype(np.float32)
    return loop


def cmd_ambience(raw_dir: Path, out_dir: Path, clear: bool, max_sec: float) -> None:
    print("=== Подготовка группы: ФОНОВЫЕ ПОДЛОЖКИ (ambience) ===")
    total_saved = 0

    for cat in AMBIENCE_PROFILES:
        in_cat = raw_dir / cat
        out_cat = out_dir / cat
        in_cat.mkdir(parents=True, exist_ok=True)
        out_cat.mkdir(parents=True, exist_ok=True)

        if clear:
            for old in out_cat.glob("*.wav"):
                old.unlink()

        files = sorted(
            p for p in in_cat.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXT
        )
        if not files:
            print(f"  [{cat:6s}] пусто — положите исходники в {in_cat}")
            continue

        cat_count = 0
        for src in files:
            try:
                audio = load_audio_stereo(src, TARGET_SR)
            except Exception as exc:
                print(f"  [SKIP] {src.name}: {exc}")
                continue

            loop = process_ambience_clip(audio, TARGET_SR, cat, target_sec=max_sec)
            if loop is None:
                print(f"  [SKIP] {src.name}: слишком короткий (< 4с) или тихий")
                continue

            dest = out_cat / f"{safe_slug(src.stem)}.wav"
            sf.write(dest, loop, TARGET_SR, subtype="PCM_16")
            print(f"  [{cat:6s}] {src.name} -> {dest.name} (бесшовный луп {len(loop)/TARGET_SR:.1f}с)")
            cat_count += 1
            total_saved += 1

        print(f"  [{cat:6s}] готово: {cat_count} лупов -> {out_cat}")

    print(f"\nИтого готовых фоновых лупов: {total_saved}")


# ===================== INSTRUMENTS (MULTI-SAMPLER) =====================

def _should_skip_instrument_file(path: Path) -> bool:
    low = path.stem.lower()
    return any(kw in low for kw in SKIP_KEYWORDS)


def _parse_midi_from_filename(stem: str) -> int | None:
    """Ищет обозначение ноты в имени файла (C3, F#4, Fs4, Eb2, D-3, m060, 60)."""
    # 1. Явная нота: C3, F#4, Bb2, Fs3, C-3
    pat = re.compile(r"(?<![A-Za-z0-9])([A-Ga-g])(#|b|s)?-?([0-7])(?![0-9A-Za-z])")
    matches = list(pat.finditer(stem))
    for m in reversed(matches):
        letter = m.group(1).lower()
        acc = (m.group(2) or "").lower()
        octave = int(m.group(3))
        if acc == "s" and letter not in ("c", "d", "f", "g", "a"):
            continue
        semi = NOTE_TO_SEMI[letter]
        if acc in ("#", "s"):
            semi += 1
        elif acc == "b":
            semi -= 1
        midi = (octave + 1) * 12 + semi
        if 21 <= midi <= 108:
            return midi

    # 2. Только если имя файла целиком или токен вида m060 / midi60
    m_num = re.fullmatch(r"(?:m|midi)?0?(\d{2,3})", stem.strip().lower())
    if m_num:
        val = int(m_num.group(1))
        if 21 <= val <= 108:
            return val
    return None


def _layer_warmth_score(path: Path) -> int:
    """Оценивает предпочтительность файла при выборе из нескольких слоёв одной ноты (выше = мягче/теплее)."""
    low = path.stem.lower()
    score = 0
    if any(k in low for k in ("_mp", "-mp", "mp_", "soft", "felt", "warm", "v2", "vl2", "vel2", "med")):
        score += 30
    if any(k in low for k in ("_p_", "_pp", "-pp", "v1", "vl1", "vel1", "quiet")):
        score += 22
    if any(k in low for k in ("_mf", "-mf", "v3", "vl3")):
        score += 10
    if any(k in low for k in ("_ff", "-ff", "_f_", "hard", "loud", "v4", "v5", "vl4", "vl5", "vel4")):
        score -= 25
    if any(k in low for k in ("rr1", "_1", "mic1", "close")):
        score += 5
    return score





def _thin_notes(midi_list: list[int], max_notes: int = 18) -> list[int]:
    """Если в паке 60–88 клавиш, аккуратно прореживает их равномерно (шаг 2–3 полутона)."""
    if len(midi_list) <= max_notes:
        return midi_list
    idxs = np.linspace(0, len(midi_list) - 1, max_notes)
    selected = sorted({midi_list[int(round(i))] for i in idxs})
    return selected


def _is_multi_note_recording(audio: np.ndarray, sr: int) -> bool:
    """Отсекает только длинные файлы (>7.5с), где реально записано несколько отдельных нот через тишину."""
    dur = len(audio) / sr
    if dur > 22.0:
        return True
    if dur < 7.5:
        return False
    mono = np.max(np.abs(audio), axis=1)
    peak = float(np.max(mono))
    if peak < 1e-4:
        return False

    hop = int(0.025 * sr)
    n_frames = len(mono) // hop
    if n_frames < 40:
        return False
    env = np.max(mono[: n_frames * hop].reshape(n_frames, hop), axis=1) / peak
    first = int(np.argmax(env > 0.25))

    in_silence = False
    hits = 1
    for i in range(first + 30, n_frames):
        if env[i] < 0.045:
            in_silence = True
        elif in_silence and env[i] > 0.38:
            hits += 1
            in_silence = False
            if hits >= 2:
                return True
    return False


def _detect_midi_yin(audio: np.ndarray, sr: int, min_midi: int, max_midi: int) -> tuple[int | None, float]:
    """YIN-детектор основного тона: возвращает (midi, уверенность_cmndf; меньше = точнее)."""
    mono = np.mean(audio, axis=1).astype(np.float64)
    start = min(int(0.06 * sr), max(0, len(mono) // 6))
    seg = mono[start : start + int(0.40 * sr)]
    if len(seg) < int(0.08 * sr):
        return None, 1.0

    x = seg[::2]
    sr2 = sr // 2
    x = x - np.mean(x)

    min_hz = 440.0 * (2.0 ** ((min_midi - 1 - 69) / 12.0))
    max_hz = 440.0 * (2.0 ** ((max_midi + 1 - 69) / 12.0))
    min_lag = max(8, int(sr2 / max_hz))
    max_lag = min(len(x) // 2 - 1, int(sr2 / min_hz))
    if max_lag <= min_lag + 4:
        return None, 1.0

    w = min(2048, len(x) - max_lag - 1)
    if w < 256:
        return None, 1.0

    x_sq = np.concatenate([[0.0], np.cumsum(x ** 2)])
    e1 = x_sq[w] - x_sq[0]
    e2 = x_sq[w + np.arange(max_lag + 1)] - x_sq[np.arange(max_lag + 1)]
    corr = signal.correlate(x[: w + max_lag], x[:w], mode="valid")[: max_lag + 1]
    d = np.maximum(0.0, e1 + e2 - 2.0 * corr)

    cmndf = np.ones(max_lag + 1, dtype=np.float64)
    cum = np.cumsum(d[1:])
    taus = np.arange(1, max_lag + 1, dtype=np.float64)
    cmndf[1:] = d[1:] * taus / np.maximum(cum, 1e-12)

    sub = cmndf[min_lag : max_lag + 1]
    best_tau = None
    best_conf = 1.0
    for i in range(1, len(sub) - 1):
        if sub[i] < 0.16 and sub[i] <= sub[i - 1] and sub[i] <= sub[i + 1]:
            best_tau = min_lag + i
            best_conf = float(sub[i])
            break
    if best_tau is None:
        idx = int(np.argmin(sub))
        if sub[idx] > 0.38:
            return None, 1.0
        best_tau = min_lag + idx
        best_conf = float(sub[idx])

    freq = sr2 / float(best_tau)
    midi = int(round(69.0 + 12.0 * np.log2(freq / 440.0)))
    if min_midi <= midi <= max_midi:
        return midi, best_conf
    return None, 1.0


def _process_instrument_note(audio: np.ndarray, sr: int, inst: str) -> np.ndarray | None:
    prof = INSTRUMENT_PROFILES[inst]
    audio = audio - np.mean(audio, axis=0, keepdims=True)
    mono_abs = np.max(np.abs(audio), axis=1)
    peak = float(np.max(mono_abs))
    if peak < 1e-4:
        return None

    hits = np.flatnonzero(mono_abs >= peak * 0.012)
    if len(hits) == 0:
        return None
    start_idx = max(0, int(hits[0]) - int(0.002 * sr))
    seg = audio[start_idx : start_idx + int(prof["max_dur"] * sr)].copy()

    seg_abs = np.max(np.abs(seg), axis=1)
    end_hits = np.flatnonzero(seg_abs >= peak * 0.005)
    if len(end_hits) > 0:
        end_idx = min(len(seg), int(end_hits[-1]) + int(0.14 * sr))
        seg = seg[:end_idx]

    if len(seg) < int(0.22 * sr):
        return None

    sos_hp = signal.butter(2, prof["hpf"], btype="high", fs=sr, output="sos")
    sos_lp = signal.butter(2, prof["lpf"], btype="low", fs=sr, output="sos")
    seg = signal.sosfilt(sos_hp, seg, axis=0)
    seg = signal.sosfilt(sos_lp, seg, axis=0).astype(np.float32)

    fi = min(len(seg), int(0.002 * sr))
    seg[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]

    fo = min(len(seg) // 3, int(0.14 * sr))
    if fo > 8:
        seg[-fo:] *= (np.linspace(1.0, 0.0, fo, dtype=np.float32) ** 1.4)[:, None]

    rms_win = min(len(seg), int(0.55 * sr))
    rms = float(np.sqrt(np.mean(seg[:rms_win] ** 2))) + 1e-7
    seg = seg * np.float32(prof["rms"] / rms)

    cur_peak = float(np.max(np.abs(seg)))
    if cur_peak > 0.82:
        seg = seg * np.float32(0.82 / cur_peak)
    return seg.astype(np.float32)


def _discover_packs(in_dir: Path) -> list[tuple[str, list[Path]]]:
    """Каждую подпапку внутри raw_samples/instruments/<cat>/ считает отдельным паком."""
    packs: list[tuple[str, list[Path]]] = []
    loose = sorted(
        p for p in in_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXT and not _should_skip_instrument_file(p)
    )
    if loose:
        packs.append(("default", loose))

    for sub in sorted(p for p in in_dir.iterdir() if p.is_dir()):
        files = sorted(
            p for p in sub.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXT and not _should_skip_instrument_file(p)
        )
        if files:
            packs.append((safe_slug(sub.name), files))
    return packs


def _calibrate_pack_octave(files: list[Path], sr: int) -> int:
    """Проверяет на 8–10 файлах пака, нет ли сдвига октавы в именах (например, C3 vs C4 = Middle C)."""
    named = [(p, _parse_midi_from_filename(p.stem)) for p in files]
    named = [(p, m) for p, m in named if m is not None]
    if len(named) < 3:
        return 0

    sample_idxs = np.linspace(0, len(named) - 1, min(10, len(named)))
    diffs: list[int] = []
    for idx in sorted({int(round(i)) for i in sample_idxs}):
        p, f_midi = named[idx]
        try:
            audio = load_audio_stereo(p, sr)
            if _is_multi_note_recording(audio, sr):
                continue
            y_midi, conf = _detect_midi_yin(audio, sr, 24, 96)
            if y_midi is not None and conf < 0.14:
                diffs.append(y_midi - f_midi)
        except Exception:
            continue

    if len(diffs) < 2:
        return 0
    med = float(np.median(diffs))
    if 10.0 <= med <= 14.0:
        return 12
    if -14.0 <= med <= -10.0:
        return -12
    return 0


def cmd_instruments(raw_dir: Path, out_dir: Path, clear: bool, max_notes: int) -> None:
    print("=== Подготовка группы: ЖИВЫЕ ИНСТРУМЕНТЫ (по пакам) ===")
    total_saved = 0

    for inst, prof in INSTRUMENT_PROFILES.items():
        in_dir = raw_dir / inst
        out_inst = out_dir / inst
        in_dir.mkdir(parents=True, exist_ok=True)
        out_inst.mkdir(parents=True, exist_ok=True)

        if clear:
            for item in out_inst.iterdir():
                if item.is_dir():
                    shutil.rmtree(item, ignore_errors=True)
                elif item.suffix.lower() == ".wav":
                    item.unlink()

        packs = _discover_packs(in_dir)
        if not packs:
            print(f"  [{inst:10s}] пусто — положите паки в подпапки внутри {in_dir}")
            continue

        min_m = int(prof["min_midi"])
        max_m = int(prof["max_midi"])

        for pack_name, files in packs:
            octave_shift = _calibrate_pack_octave(files, TARGET_SR)
            if octave_shift != 0:
                print(f"  [{inst}/{pack_name}] авто-калибровка октавы: {octave_shift:+d} полутонов")

            by_midi: dict[int, list[tuple[int, Path, str]]] = {}
            skipped_multi = 0

            for src in files:
                f_midi = _parse_midi_from_filename(src.stem)
                if f_midi is not None:
                    midi = f_midi + octave_shift
                    method = "имя"
                else:
                    try:
                        tmp = load_audio_stereo(src, TARGET_SR)
                        if _is_multi_note_recording(tmp, TARGET_SR):
                            skipped_multi += 1
                            continue
                        midi, _ = _detect_midi_yin(tmp, TARGET_SR, min_m, max_m)
                        method = "тюнер"
                    except Exception:
                        continue

                if midi is None or not (min_m <= midi <= max_m):
                    continue
                by_midi.setdefault(midi, []).append((_layer_warmth_score(src), src, method))

            if skipped_multi:
                print(f"  [{inst}/{pack_name}] пропущено многонотных файлов: {skipped_multi}")

            if not by_midi:
                print(f"  [{inst}/{pack_name}] не удалось извлечь одиночные ноты — проверьте исходники")
                continue

            pack_out = out_inst / pack_name
            pack_out.mkdir(parents=True, exist_ok=True)
            chosen_midis = _thin_notes(sorted(by_midi.keys()), max_notes=max_notes)
            saved_here = 0

            for midi in chosen_midis:
                candidates = sorted(by_midi[midi], key=lambda item: item[0], reverse=True)
                for _, cand_path, method in candidates:
                    try:
                        audio = load_audio_stereo(cand_path, TARGET_SR)
                        if _is_multi_note_recording(audio, TARGET_SR):
                            skipped_multi += 1
                            continue
                        cleaned = _process_instrument_note(audio, TARGET_SR, inst)
                        if cleaned is None:
                            continue
                        note_label = f"{MIDI_NOTE_NAMES[midi % 12]}{(midi // 12) - 1}"
                        dest = pack_out / f"m{midi:03d}_{note_label}.wav"
                        sf.write(dest, cleaned, TARGET_SR, subtype="PCM_16")
                        saved_here += 1
                        total_saved += 1
                        break
                    except Exception:
                        continue

            if saved_here:
                lo = f"{MIDI_NOTE_NAMES[chosen_midis[0] % 12]}{(chosen_midis[0] // 12) - 1}"
                hi = f"{MIDI_NOTE_NAMES[chosen_midis[-1] % 12]}{(chosen_midis[-1] // 12) - 1}"
                print(f"  [{inst}/{pack_name}] готово: {saved_here} нот ({lo}..{hi}) -> {pack_out}")
            else:
                shutil.rmtree(pack_out, ignore_errors=True)
                print(f"  [{inst}/{pack_name}] пропущен (все файлы оказались многонотные или пустые)")

    print(f"\nИтого готовых нот инструментов: {total_saved}")


# ===================== FOLEY (ОЧИСТКА ШУМА + ВЫРЕЗКА СОБЫТИЙ) =====================

FOLEY_CATEGORIES = ("rain", "cafe", "forest", "city", "sea", "fire", "wind", "cassette")


def _spectral_denoise_stereo(audio: np.ndarray, sr: int, strength: float = 0.85, floor: float = 0.06) -> np.ndarray:
    """Вычитает монотонный стационарный шум (шипение воды/гул) через мягкую STFT-маску без артефактов."""
    out = np.empty_like(audio, dtype=np.float32)
    n = len(audio)
    for ch in range(2):
        _, _, zxx = signal.stft(audio[:, ch], fs=sr, nperseg=1024, noverlap=768)
        mag = np.abs(zxx)
        # 35-й перцентиль по времени фиксирует именно постоянный фоновый шум, не задевая редкие события
        noise_spec = np.percentile(mag, 35, axis=1, keepdims=True)
        excess = np.maximum(mag - np.float32(strength) * noise_spec, 0.0)
        gain = excess / (mag + 1e-8)
        # 2D-сглаживание маски полностью убирает «булькающие» цифровые артефакты
        gain = ndimage.uniform_filter(gain, size=(3, 7)).astype(np.float32)
        gain = np.maximum(gain, np.float32(floor))
        _, cleaned = signal.istft(zxx * gain, fs=sr, nperseg=1024, noverlap=768)
        out[:, ch] = cleaned[:n].astype(np.float32)
    return out


def _extract_foley_events(
    audio: np.ndarray,
    sr: int,
    max_clips: int = 6,
) -> list[np.ndarray]:
    """Чистит фон от шипения и вырезает только яркие интересные моменты (2–4.2с)."""
    # Ограничиваем анализ первыми 3 минутами на случай гигантских файлов
    audio = audio[: int(180.0 * sr)].copy()
    audio = audio - np.mean(audio, axis=0, keepdims=True)
    dur = len(audio) / sr
    if dur < 0.35 or float(np.max(np.abs(audio))) < 1e-4:
        return []

    # Короткий одиночный звук (щелчок кассеты, страница, кружка) — чистим мягко и оставляем целиком
    if dur <= 5.5:
        clean = _spectral_denoise_stereo(audio, sr, strength=0.60, floor=0.10)
        sos_bp = signal.butter(2, [220.0, 5200.0], btype="band", fs=sr, output="sos")
        clean = np.stack([signal.sosfilt(sos_bp, clean[:, 0]), signal.sosfilt(sos_bp, clean[:, 1])], axis=1).astype(np.float32)
        fi = min(len(clean) // 4, int(0.015 * sr))
        fo = min(len(clean) // 3, int(0.18 * sr))
        clean[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
        clean[-fo:] *= (np.linspace(1.0, 0.0, fo, dtype=np.float32) ** 1.4)[:, None]
        peak = float(np.max(np.abs(clean))) + 1e-7
        return [(clean / peak * np.float32(0.48)).astype(np.float32)]

    # Длинная запись окружения: вычитаем постоянный поток шума и ищем пики интересных событий
    clean = _spectral_denoise_stereo(audio, sr, strength=0.88, floor=0.05)
    sos_bp = signal.butter(2, [260.0, 4000.0], btype="band", fs=sr, output="sos")
    clean = np.stack([signal.sosfilt(sos_bp, clean[:, 0]), signal.sosfilt(sos_bp, clean[:, 1])], axis=1).astype(np.float32)

    # Анализируем энергию очищенного сигнала окнами по 0.15с
    hop = int(0.15 * sr)
    n_fr = len(clean) // hop
    if n_fr < 12:
        return []
    rms = np.sqrt(np.mean(clean[: n_fr * hop].reshape(n_fr, hop, 2) ** 2, axis=(1, 2))) + 1e-8
    med = float(np.median(rms))

    # Ищем локальные пики, заметно выбивающиеся над фоном (отступаем 1с от краёв)
    margin = max(6, int(1.0 / 0.15))
    candidates: list[tuple[float, int]] = []
    for i in range(margin, n_fr - margin):
        if rms[i] >= rms[i - 1] and rms[i] >= rms[i + 1] and rms[i] > med * 1.38:
            candidates.append((float(rms[i]), i))

    candidates.sort(key=lambda item: item[0], reverse=True)
    min_gap_fr = int(4.8 / 0.15)
    chosen_frames: list[int] = []
    for _, fr in candidates:
        if all(abs(fr - prev) >= min_gap_fr for prev in chosen_frames):
            chosen_frames.append(fr)
            if len(chosen_frames) >= max_clips:
                break

    # Если запись очень ровная (без ярких пиков) — берём 2 самых выразительных коротких акцента
    if not chosen_frames:
        top_idx = int(margin + np.argmax(rms[margin : n_fr - margin]))
        chosen_frames = [top_idx]

    clips: list[np.ndarray] = []
    for fr in sorted(chosen_frames):
        peak_val = rms[fr]
        # Расширяем окно вокруг пика, пока держится событие (в пределах 1.8–4.2 сек)
        left = fr
        while left > 0 and (fr - left) * 0.15 < 1.1 and rms[left] > peak_val * 0.25:
            left -= 1
        right = fr
        while right < n_fr - 1 and (right - fr) * 0.15 < 2.6 and rms[right] > peak_val * 0.20:
            right += 1

        s = max(0, int((left * 0.15 - 0.35) * sr))
        e = min(len(clean), int((right * 0.15 + 0.65) * sr))
        min_len = int(1.8 * sr)
        max_len = int(4.2 * sr)
        if e - s < min_len:
            mid = (s + e) // 2
            s = max(0, mid - min_len // 2)
            e = min(len(clean), s + min_len)
        elif e - s > max_len:
            e = s + max_len

        seg = clean[s:e].copy()
        if len(seg) < int(1.0 * sr):
            continue

        # Шелковистые косинусные фейды (событие мягко вплывает и растворяется без стыка)
        fi = min(len(seg) // 3, int(0.38 * sr))
        fo = min(len(seg) // 2, int(0.70 * sr))
        seg[:fi] *= (0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fi, dtype=np.float32))))[:, None]
        seg[-fo:] *= (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fo, dtype=np.float32))))[:, None]

        # Деликатный единый уровень (чтобы птицы или кружка не пугали громкостью)
        seg_rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-7
        seg = seg * np.float32(0.062 / seg_rms)
        seg_peak = float(np.max(np.abs(seg)))
        if seg_peak > 0.45:
            seg = seg * np.float32(0.45 / seg_peak)
        clips.append(seg.astype(np.float32))

    return clips


def cmd_foley(raw_amb_dir: Path, raw_foley_dir: Path, out_dir: Path, clear: bool, max_clips: int) -> None:
    print("=== Подготовка группы: КОРОТКИЕ ФОЛИ-ДЕТАЛИ (только < 6с из raw_samples/foley) ===")
    total_saved = 0

    for cat in FOLEY_CATEGORIES:
        in_cat = raw_foley_dir / cat
        out_cat = out_dir / cat
        in_cat.mkdir(parents=True, exist_ok=True)
        out_cat.mkdir(parents=True, exist_ok=True)

        if clear:
            for old in out_cat.glob("*.wav"):
                old.unlink()

        sources = sorted(p for p in in_cat.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXT)
        if not sources:
            continue

        cat_count = 0
        for src in sources:
            try:
                audio = load_audio_stereo(src, TARGET_SR)
            except Exception as exc:
                print(f"  [SKIP] {src.name}: {exc}")
                continue

            dur = len(audio) / TARGET_SR
            if dur > 6.5:
                print(f"  [SKIP] {src.name} ({dur:.1f}с): длинный фон — для фоли нужны короткие одиночные звуки (< 6с)")
                continue

            clips = _extract_foley_events(audio, TARGET_SR, max_clips=1)
            for clip in clips:
                dest = out_cat / f"{safe_slug(src.stem)}.wav"
                sf.write(dest, clip, TARGET_SR, subtype="PCM_16")
                cat_count += 1
                total_saved += 1
                print(f"  [{cat:8s}] готово: {dest.name} ({len(clip)/TARGET_SR:.1f}с)")

    print(f"\nИтого коротких фоли-деталей: {total_saved}")


# ===================== VOX (LO-FI ГЕНЕРАТИВНЫЕ ФРАЗЫ) =====================

# (vibe_folder, file_stem, edge_tts_voice, rate, pitch, text)
LOFI_VOX_PHRASES = [
    # Ночь / Дождь / Винтаж (английский, тёплая киношная подача)
    ("night", "en_late_rest",     "en-US-GuyNeural",         "-14%", "-6Hz", "It's late. You should probably get some rest... just let the music play."),
    ("night", "en_rain_slower",   "en-GB-SoniaNeural",       "-14%", "-4Hz", "Funny how the rain makes everything feel a little slower."),
    ("night", "en_still_awake",   "en-US-ChristopherNeural", "-16%", "-8Hz", "Still awake? Leave the light off. The night is quiet."),
    ("night", "en_nowhere_to_be", "en-GB-LibbyNeural",       "-14%", "-4Hz", "Just breathe. There is nowhere else you need to be right now."),
    ("night", "en_tape_run",      "en-US-GuyNeural",         "-14%", "-6Hz", "Let the tape run a little longer. Morning can wait."),
    # Токио / Ночной город (японский — классика Lofi Girl / Nujabes)
    ("tokyo", "ja_last_train",    "ja-JP-NanamiNeural",      "-10%", "-2Hz", "まもなく、終電の時間です。お忘れ物のないようご注意ください。"),
    ("tokyo", "ja_quiet_night",   "ja-JP-KeitaNeural",       "-12%", "-4Hz", "静かな夜ですね。もう少しだけ、このままでいましょう。"),
    ("tokyo", "ja_two_am",        "ja-JP-NanamiNeural",      "-14%", "-3Hz", "深夜二時。雨の音だけが、遠くから聞こえます。"),
    ("tokyo", "ja_night_breeze",  "ja-JP-KeitaNeural",       "-10%", "-3Hz", "次は、渋谷。夜風が気持ちいいですね。"),
    # Кофейня / Закат / Осень / Лето (французский + мягкий английский)
    ("cozy",  "fr_cafe_calme",    "fr-FR-DeniseNeural",      "-12%", "-2Hz", "Un café chaud, un peu de calme... et le temps s'arrête."),
    ("cozy",  "fr_pluie_fenetre", "fr-FR-HenriNeural",       "-14%", "-4Hz", "La pluie contre la fenêtre... on est bien ici."),
    ("cozy",  "en_coffee_warm",   "en-GB-SoniaNeural",       "-12%", "-3Hz", "Take your time. The coffee is still warm."),
    ("cozy",  "en_one_page",      "en-US-AriaNeural",        "-14%", "-4Hz", "One page at a time. No need to rush."),
    # Облака / Рассвет / Лес (воздушные фразы)
    ("dreamy", "en_close_eyes",   "en-GB-LibbyNeural",       "-16%", "-4Hz", "Close your eyes for a second... and just listen."),
    ("dreamy", "en_morning_light","en-US-AriaNeural",        "-14%", "-4Hz", "The morning light always finds its way back."),
    ("dreamy", "fr_nuages",       "fr-FR-DeniseNeural",      "-14%", "-3Hz", "Regarde les nuages passer... tout finit par s'apaiser."),
    ("dreamy", "en_memory",       "en-US-ChristopherNeural", "-16%", "-6Hz", "Some moments feel like a memory even while they are happening."),
]


async def _generate_lofi_tts(raw_vox_dir: Path) -> None:
    try:
        import edge_tts
    except ImportError:
        print("[VOX] edge-tts не установлен. Выполните: pip install edge-tts")
        print("      (Либо просто положите свои голосовые файлы в raw_samples/vox/<vibe>/)")
        return

    for vibe, stem, voice, rate, pitch, text in LOFI_VOX_PHRASES:
        vibe_dir = raw_vox_dir / vibe
        vibe_dir.mkdir(parents=True, exist_ok=True)
        out_mp3 = vibe_dir / f"{stem}.mp3"
        if out_mp3.exists():
            continue
        print(f"  [TTS] Генерация {vibe}/{stem}.mp3 ({voice})...")
        try:
            comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
            await comm.save(str(out_mp3))
        except Exception as exc:
            print(f"  [TTS ERROR] {stem}: {exc}")


def _process_vintage_vox(audio: np.ndarray, sr: int) -> np.ndarray | None:
    """Винтажный полупрозрачный кино-голос (мягко обрезан по краям, без резкой дикторской чёткости)."""
    mono = np.mean(audio, axis=1).astype(np.float32)
    mono -= float(np.mean(mono))
    peak = float(np.max(np.abs(mono)))
    if peak < 1e-4:
        return None

    hits = np.flatnonzero(np.abs(mono) >= peak * 0.025)
    if len(hits) == 0:
        return None
    s = max(0, int(hits[0]) - int(0.02 * sr))
    e = min(len(mono), int(hits[-1]) + int(0.10 * sr))
    # Ограничиваем длину до 3.2с, чтобы фраза всегда оставалась коротким штрихом
    seg = mono[s:e][: int(3.2 * sr)].copy()
    if len(seg) < int(0.35 * sr):
        return None

    # Узкое тёплое кино-окно: голос становится мягким и слегка «приглушённым»
    sos_hp = signal.butter(3, 480.0, btype="high", fs=sr, output="sos")
    sos_lp = signal.butter(3, 1950.0, btype="low", fs=sr, output="sos")
    seg = signal.sosfilt(sos_lp, signal.sosfilt(sos_hp, seg)).astype(np.float32)

    # Мягкое выравнивание динамики
    rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-7
    seg = np.tanh((seg / rms) * np.float32(0.38)).astype(np.float32)
    seg = signal.sosfilt(signal.butter(2, 2000.0, btype="low", fs=sr, output="sos"), seg).astype(np.float32)

    # Длинные плавные края: первые и последние слоги слегка «тают», создавая эффект недочитанной фразы
    fi = min(len(seg) // 3, int(0.14 * sr))
    fo = min(len(seg) // 2, int(0.36 * sr))
    seg[:fi] *= (0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fi, dtype=np.float32))))
    seg[-fo:] *= (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fo, dtype=np.float32))))

    cur_rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-7
    seg = seg * np.float32(0.068 / cur_rms)
    cur_peak = float(np.max(np.abs(seg)))
    if cur_peak > 0.55:
        seg = seg * np.float32(0.55 / cur_peak)

    return np.stack([seg, seg], axis=1).astype(np.float32)


def cmd_vox(raw_dir: Path, out_dir: Path, clear: bool, skip_tts: bool) -> None:
    print("=== Подготовка группы: LO-FI ГОЛОСОВЫЕ ФРАЗЫ (vox) ===")
    if not skip_tts:
        asyncio.run(_generate_lofi_tts(raw_dir))

    total_saved = 0
    vibe_dirs = sorted(p for p in raw_dir.iterdir() if p.is_dir()) if raw_dir.exists() else []
    for vibe_dir in vibe_dirs:
        vibe = safe_slug(vibe_dir.name)
        out_vibe = out_dir / vibe
        out_vibe.mkdir(parents=True, exist_ok=True)
        if clear:
            for old in out_vibe.glob("*.wav"):
                old.unlink()

        files = sorted(p for p in vibe_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXT)
        for src in files:
            try:
                audio = load_audio_stereo(src, TARGET_SR)
                cleaned = _process_vintage_vox(audio, TARGET_SR)
                if cleaned is None:
                    continue
                dest = out_vibe / f"{safe_slug(src.stem)}.wav"
                sf.write(dest, cleaned, TARGET_SR, subtype="PCM_16")
                total_saved += 1
                print(f"  [{vibe:7s}] {dest.name} ({len(cleaned)/TARGET_SR:.1f}с)")
            except Exception as exc:
                print(f"  [SKIP] {src.name}: {exc}")

    print(f"\nИтого готовых lo-fi фраз: {total_saved}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LoFi Forge — подготовка аудио-ассетов")
    sub = parser.add_subparsers(dest="group", required=True)

    p_drums = sub.add_parser("drums", help="Подготовка one-shot ударных (kick, snare, hat, perc)")
    p_drums.add_argument("--raw", type=Path, default=Path("raw_samples/drums"))
    p_drums.add_argument("--out", type=Path, default=Path("assets/drums"))
    p_drums.add_argument("--clear", action="store_true")
    p_drums.add_argument("--no-slice", action="store_true")

    p_amb = sub.add_parser("ambience", help="Подготовка бесшовных фоновых лупов")
    p_amb.add_argument("--raw", type=Path, default=Path("raw_samples/ambience"))
    p_amb.add_argument("--out", type=Path, default=Path("assets/ambience"))
    p_amb.add_argument("--clear", action="store_true")
    p_amb.add_argument("--max-sec", type=float, default=45.0)

    p_inst = sub.add_parser("instruments", help="Подготовка живых мультисемплов (felt_piano, rhodes, guitar, bass)")
    p_inst.add_argument("--raw", type=Path, default=Path("raw_samples/instruments"))
    p_inst.add_argument("--out", type=Path, default=Path("assets/instruments"))
    p_inst.add_argument("--clear", action="store_true")
    p_inst.add_argument("--max-notes", type=int, default=18, help="Макс. число нот на инструмент (по умолчанию 18)")

    p_foley = sub.add_parser("foley", help="Очистка шума и вырезка интересных моментов из фонов")
    p_foley.add_argument("--raw-amb", type=Path, default=Path("raw_samples/ambience"))
    p_foley.add_argument("--raw-foley", type=Path, default=Path("raw_samples/foley"))
    p_foley.add_argument("--out", type=Path, default=Path("assets/foley"))
    p_foley.add_argument("--clear", action="store_true")
    p_foley.add_argument("--max-clips", type=int, default=6)

    p_vox = sub.add_parser("vox", help="Генерация и винтажная обработка lo-fi голосовых фраз")
    p_vox.add_argument("--raw", type=Path, default=Path("raw_samples/vox"))
    p_vox.add_argument("--out", type=Path, default=Path("assets/vox"))
    p_vox.add_argument("--clear", action="store_true")
    p_vox.add_argument("--no-tts", action="store_true", help="Обработать только уже лежащие файлы без edge-tts")

    args = parser.parse_args()
    if args.group == "drums":
        cmd_drums(args.raw, args.out, clear=args.clear, auto_slice=not args.no_slice)
    elif args.group == "ambience":
        cmd_ambience(args.raw, args.out, clear=args.clear, max_sec=args.max_sec)
    elif args.group == "instruments":
        cmd_instruments(args.raw, args.out, clear=args.clear, max_notes=args.max_notes)
    elif args.group == "foley":
        cmd_foley(args.raw_amb, args.raw_foley, args.out, clear=args.clear, max_clips=args.max_clips)
    elif args.group == "vox":
        cmd_vox(args.raw, args.out, clear=args.clear, skip_tts=args.no_tts)


if __name__ == "__main__":
    main()