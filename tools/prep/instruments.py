from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from .io_utils import SUPPORTED_EXT, TARGET_SR, load_audio_stereo, safe_slug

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
