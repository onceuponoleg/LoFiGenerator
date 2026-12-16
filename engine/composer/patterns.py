from __future__ import annotations

from typing import Any

import numpy as np

from .models import DrumEvent, NoteEvent
from .moods import CHORD_INTERVALS


def _pick(rng: np.random.Generator, seq: list[Any]) -> Any:
    return seq[int(rng.integers(0, len(seq)))]


def _instantiate_progression(
    cfg: dict[str, Any],
    degrees: list[str],
    rng: np.random.Generator,
) -> list[tuple[int, str, str]]:
    chords_map = cfg["chords"]
    return [(chords_map[deg][0], _pick(rng, chords_map[deg][1]), deg) for deg in degrees]


def _voice_lead(
    root_midi: int,
    chord_type: str,
    prev_center: float,
    richness: float,
    spread: bool = True,
) -> list[int]:
    """Компактный тёплый lo-fi войсинг строго в золотом регистре Late Night (MIDI 53..74)."""
    intervals = list(CHORD_INTERVALS[chord_type])
    if richness < 0.28 and len(intervals) > 3:
        intervals = intervals[:3]
    elif richness < 0.65 and len(intervals) > 4:
        intervals = intervals[:4]

    voiced: list[int] = []
    for iv in intervals:
        note = root_midi + iv
        while note - prev_center > 7:
            note -= 12
        while prev_center - note > 7:
            note += 12
        note = max(53, min(74, note))
        voiced.append(note)

    voiced = sorted(set(voiced))
    if spread and len(voiced) >= 4 and voiced[-2] - 12 >= 53:
        voiced[-2] -= 12
        voiced = sorted(set(voiced))
    return voiced


def _swing_offset(step_16: int, step_sec: float, swing: float, style: str) -> float:
    mult = {
        "dusty_dilla": 0.42,
        "chillhop": 0.30,
        "sleepy_halftime": 0.25,
        "minimal_study": 0.22,
    }.get(style, 0.28)
    return step_sec * mult * swing if (step_16 % 2 == 1) else 0.0


def _build_comping_events(
    style: str,
    bar_t: float,
    bar_sec: float,
    beat_sec: float,
    step_sec: float,
    voiced: list[int],
    harmony_level: float,
    kind: str,
    swing: float,
    drum_style: str,
    rng: np.random.Generator,
) -> list[NoteEvent]:
    """Тёплый гипнотический аккомпанемент Lofi Girl без механических арпеджио."""
    evs: list[NoteEvent] = []

    if kind == "breath" or style == "warm_hold":
        hits = [(0.0, bar_sec * 0.96, 1.0)]
    elif style == "lofi_push":
        if harmony_level > 0.45 and rng.random() < 0.68:
            hits = [(0.0, beat_sec * 2.35, 1.0), (2.5 * beat_sec, beat_sec * 1.40, 0.72)]
        else:
            hits = [(0.0, bar_sec * 0.96, 1.0)]
    else:  # lofi_sway — тёплый двойной кач (на раз + тихое мягкое касание на 3-ю долю)
        if harmony_level > 0.42 and rng.random() < 0.65:
            hits = [(0.0, beat_sec * 2.80, 1.0), (3.0 * beat_sec, beat_sec * 0.92, 0.64)]
        else:
            hits = [(0.0, bar_sec * 0.96, 1.0)]

    for h_off, dur, vel_mul in hits:
        s16 = int(round((h_off / beat_sec) * 4))
        sw = _swing_offset(s16, step_sec, swing, drum_style)
        base_vel = (0.48 + 0.24 * harmony_level) * vel_mul
        strum_step = rng.uniform(0.020, 0.044)
        for n_i, midi in enumerate(voiced):
            onset = max(0.0, bar_t + h_off + sw + n_i * strum_step + rng.uniform(-0.005, 0.005))
            vel = float(np.clip(base_vel + rng.uniform(-0.06, 0.06), 0.24, 0.88))
            evs.append(NoteEvent("rhodes", onset, max(0.25, dur), midi, vel))

    return evs


def _fit_bass_register(midi: int) -> int:
    while midi > 47:
        midi -= 12
    while midi < 36:
        midi += 12
    return midi


def _build_bass_events(
    style: str,
    bar_t: float,
    beat_sec: float,
    step_sec: float,
    chord_root: int,
    tier: int,
    h_val: float,
    d_val: float,
    kind: str,
    swing: float,
    drum_style: str,
    rng: np.random.Generator,
) -> list[NoteEvent]:
    """Чистый lo-fi бас строго по долям бочки (длительность с запасом до следующей ноты)."""
    evs: list[NoteEvent] = []
    b0 = _fit_bass_register(chord_root)
    vel = 0.62 + 0.18 * max(h_val, d_val)

    def add_b(beat_pos: float, dur_b: float, note: int, v_mul: float = 1.0) -> None:
        s16 = int(round(beat_pos * 4))
        t = max(0.0, bar_t + beat_pos * beat_sec + _swing_offset(s16, step_sec, swing, drum_style))
        evs.append(NoteEvent("bass", t, max(0.22, dur_b * beat_sec), _fit_bass_register(note), float(np.clip(vel * v_mul, 0.30, 0.90))))

    if kind == "breath" or style == "sub_glide" or tier <= 1:
        add_b(0.0, 3.65, b0, 0.95)
        return evs

    # pocket_root: глубокий корень на раз + мягкий повтор/квинта на 2.5 доле (без наложений)
    if rng.random() < 0.72:
        add_b(0.0, 2.25, b0, 1.0)
        target = b0 if rng.random() < 0.62 else b0 + 7
        add_b(2.5, 1.25, target, 0.78)
    else:
        add_b(0.0, 3.65, b0, 0.96)

    return evs


def _nearest_chord_tone(target_midi: int, chord_pcs: set[int]) -> int:
    best = target_midi
    best_dist = 99
    for d in range(-6, 7):
        cand = target_midi + d
        if (cand % 12) in chord_pcs and abs(d) < best_dist:
            best = cand
            best_dist = abs(d)
    return best


def _build_lofi_theme(
    melody_scale: list[int],
    rng: np.random.Generator,
) -> list[list[tuple[int, int, float]]]:
    """Строит запоминающуюся 4-тактовую тему (2 такта фразы + 1 такт отклика + 1 такт воздуха)."""
    n_sc = len(melody_scale)
    theme: list[list[tuple[int, int, float]]] = []
    deg = int(rng.integers(0, n_sc))

    for bar_i in range(4):
        if bar_i == 3:
            # 4-й такт почти всегда воздух (максимум 1 длинная нота-вздох)
            if rng.random() < 0.45:
                deg = int(np.clip(deg + int(rng.choice([-1, 0, 1])), 0, n_sc))
                theme.append([(0, deg, 2.2)])
            else:
                theme.append([])
            continue

        slots = [0, 4, 6, 8, 10, 12] if bar_i == 0 else [0, 4, 6, 8]
        count = int(rng.integers(2, 4)) if bar_i == 0 else int(rng.integers(1, 3))
        steps = sorted(int(x) for x in rng.choice(slots, size=count, replace=False))
        bar_notes: list[tuple[int, int, float]] = []
        for s in steps:
            deg = int(np.clip(deg + int(rng.choice([-1, -1, 0, 1, 1])), 0, n_sc))
            dur = float(_pick(rng, [1.0, 1.5, 2.0]))
            bar_notes.append((s, deg, dur))
        theme.append(bar_notes)

    return theme


def _build_drum_bar(
    style: str,
    bar: int,
    bar_t: float,
    step_sec: float,
    tier: int,
    d_val: float,
    needs_fill: bool,
    swing: float,
    rng: np.random.Generator,
) -> list[DrumEvent]:
    evs: list[DrumEvent] = []
    if tier <= 0:
        return evs

    def add_d(drum: str, s16: int, vel: float, extra_ms: float = 0.0) -> None:
        t = (
            bar_t
            + s16 * step_sec
            + _swing_offset(s16, step_sec, swing, style)
            + extra_ms * 0.001
            + rng.uniform(-0.004, 0.006)
        )
        evs.append(DrumEvent(drum, max(0.0, t), float(np.clip(vel, 0.08, 0.92))))

    hat_steps = [0, 4, 8, 12] if (tier == 1 or style == "minimal_study") else list(range(0, 16, 2))
    for s16 in hat_steps:
        if needs_fill and s16 >= 12:
            continue
        if s16 % 4 != 0 and rng.random() < (0.45 if tier == 1 else 0.25):
            continue
        accent = 0.26 if s16 % 4 == 0 else 0.15
        extra_ms = rng.uniform(2.0, 10.0) if style == "dusty_dilla" else 0.0
        add_d("hat", s16, accent * (0.75 + 0.25 * d_val) + rng.uniform(-0.02, 0.02), extra_ms)

    if tier == 1:
        add_d("kick", 0, 0.56 + 0.12 * d_val)
        if bar % 2 == 1:
            add_d("kick", 10, 0.44)
        rim_steps = [8] if style == "sleepy_halftime" else [4, 12]
        for s16 in rim_steps:
            add_d("perc", s16, float(rng.uniform(0.32, 0.44)), extra_ms=rng.uniform(6.0, 14.0))
        return evs

    if style == "chillhop":
        kicks = [0, 10] if bar % 2 == 0 else [0, 7, 10]
        if tier == 3 and rng.random() < 0.45:
            kicks.append(14)
        snares = [4, 12]
        ghosts = [6, 15]
        snare_late = (8.0, 16.0)
    elif style == "dusty_dilla":
        kicks = [0, 7, 10] if bar % 2 == 0 else [0, 10, 14]
        snares = [4, 12]
        ghosts = [6, 9, 15]
        snare_late = (14.0, 26.0)
    elif style == "sleepy_halftime":
        kicks = [0, 10] if bar % 2 == 0 else [0, 6, 14]
        snares = [8]
        ghosts = [13]
        snare_late = (10.0, 20.0)
    else:  # minimal_study
        kicks = [0, 10]
        snares = [4, 12]
        ghosts = []
        snare_late = (8.0, 15.0)

    for s16 in kicks:
        if needs_fill and s16 >= 12:
            continue
        v_k = (0.82 if s16 == 0 else 0.62) * (0.82 + 0.18 * d_val)
        extra_ms = rng.uniform(-4.0, 12.0) if style == "dusty_dilla" else 0.0
        add_d("kick", s16, v_k, extra_ms)

    for s16 in snares:
        if needs_fill and s16 >= 12:
            continue
        v_s = (0.58 if style == "minimal_study" else 0.68) + 0.12 * d_val + rng.uniform(-0.03, 0.03)
        add_d("snare", s16, v_s, extra_ms=rng.uniform(*snare_late))

    if tier == 3:
        for g_s in ghosts:
            if not (needs_fill and g_s >= 12) and rng.random() < 0.32:
                add_d("snare", g_s, float(rng.uniform(0.14, 0.22)), extra_ms=rng.uniform(5.0, 14.0))
        if rng.random() < 0.35:
            add_d("perc", int(_pick(rng, [6, 11, 14])), float(rng.uniform(0.24, 0.36)))

    if needs_fill:
        fill_kind = int(rng.integers(0, 3))
        if fill_kind == 0:
            pattern = [(12, "perc", 0.44)]
        elif fill_kind == 1:
            pattern = [(12, "snare", 0.56), (14, "kick", 0.50), (15, "kick", 0.64)]
        else:
            pattern = [(12, "snare", 0.54), (14, "perc", 0.42), (15, "kick", 0.58)]
        for s16, d_name, d_vel in pattern:
            add_d(d_name, s16, d_vel)

    return evs


def _plan_ambience_episodes(
    bar_states: list[dict[str, Any]],
    total_bars: int,
    rng: np.random.Generator,
) -> list[float]:
    levels = [0.0] * total_bars
    for st in bar_states:
        b = st["bar"]
        kind = st["kind"]
        if kind in ("intro", "outro", "breath"):
            levels[b] = 1.0
        elif st["marker"] == "shift":
            levels[b] = 0.7
    return levels
