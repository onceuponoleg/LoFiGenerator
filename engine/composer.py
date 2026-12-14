from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np

from .schema import Blueprint, eval_curve


@dataclass
class NoteEvent:
    track: str  # "rhodes", "pad", "bass", "lead"
    time: float
    duration: float
    midi: int
    velocity: float
    variant: int = 0


@dataclass
class DrumEvent:
    drum: str  # "kick", "snare", "hat", "perc"
    time: float
    velocity: float


@dataclass
class SectionBlock:
    start: float
    end: float
    label: str
    kind: str  # "intro", "chill", "groove", "peak", "breath", "shift", "outro"


@dataclass
class Composition:
    notes: list[NoteEvent] = field(default_factory=list)
    drums: list[DrumEvent] = field(default_factory=list)
    sections: list[SectionBlock] = field(default_factory=list)
    ambience_bar_levels: list[float] = field(default_factory=list)
    transitions: list[dict[str, Any]] = field(default_factory=list)
    foley_spots: list[dict[str, Any]] = field(default_factory=list)
    vox_spots: list[dict[str, Any]] = field(default_factory=list)
    total_duration: float = 0.0
    total_bars: int = 0
    bar_sec: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)


NOTE_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

# Только тёплые ностальгические lo-fi аккорды (база Lofi Girl — 7/9/11 интервалы)
CHORD_INTERVALS: dict[str, list[int]] = {
    "maj7": [0, 4, 7, 11],
    "maj9": [0, 4, 7, 11, 14],
    "maj7s11": [0, 4, 7, 11, 18],
    "6_9": [0, 4, 7, 9, 14],
    "min7": [0, 3, 7, 10],
    "min9": [0, 3, 7, 10, 14],
    "min11": [0, 3, 7, 10, 14, 17],
    "sus9": [0, 5, 7, 10, 14],
    "dom9": [0, 4, 7, 10, 14],
}

# Все 12 настроений настроены по формуле Late Night: тёплый средний регистр (center ~62),
# 7/9-гармонии, живые chillhop/dilla/halftime грувы, без поп-арпеджио
MOOD_CONFIG: dict[str, dict[str, Any]] = {
    "rainy": {
        "name": "Rainy Lo-Fi",
        "roots": [50, 53, 48, 57, 55],
        "melody_scale": [0, 3, 5, 7, 10],
        "chords": {
            "i": (0, ["min9", "min11", "min7"]),
            "bIII": (3, ["maj9", "maj7"]),
            "iv": (5, ["min9", "min7"]),
            "v": (7, ["min7", "sus9"]),
            "bVI": (8, ["maj9", "maj7"]),
            "bVII": (10, ["maj9", "sus9"]),
        },
        "progressions": [
            ["i", "bVI", "bIII", "bVII"],
            ["i", "iv", "bVI", "v"],
            ["bVI", "bVII", "i", "i"],
            ["i", "bIII", "iv", "bVI"],
            ["iv", "bVII", "bIII", "i"],
            ["bVI", "v", "i", "bIII"],
        ],
        "comping": ["warm_hold", "lofi_push", "lofi_sway"],
        "drums": ["chillhop", "dusty_dilla", "sleepy_halftime"],
        "bass": ["sub_glide", "pocket_root"],
        "lead_pref": [0, 1],
        "voicing_center": 62.0,
        "spread": True,
    },
    "warm": {
        "name": "Warm Sunset",
        "roots": [53, 51, 48, 55, 56],
        "melody_scale": [0, 2, 4, 7, 9],
        "chords": {
            "I": (0, ["maj9", "maj7", "6_9"]),
            "ii": (2, ["min9", "min7"]),
            "iii": (4, ["min7", "min9"]),
            "IV": (5, ["maj9", "maj7"]),
            "iv": (5, ["min9", "min7"]),
            "V": (7, ["sus9", "dom9"]),
            "vi": (9, ["min9", "min7"]),
        },
        "progressions": [
            ["IV", "iii", "ii", "I"],
            ["IV", "iv", "I", "vi"],
            ["ii", "V", "I", "vi"],
            ["IV", "I", "vi", "iii"],
            ["I", "iii", "IV", "iv"],
            ["vi", "ii", "IV", "I"],
        ],
        "comping": ["warm_hold", "lofi_push", "lofi_sway"],
        "drums": ["chillhop", "dusty_dilla", "sleepy_halftime"],
        "bass": ["pocket_root", "sub_glide"],
        "lead_pref": [1, 0],
        "voicing_center": 63.0,
        "spread": True,
    },
    "night": {
        "name": "Late Night Study",
        "roots": [55, 51, 49, 52, 48],
        "melody_scale": [0, 3, 5, 7, 10],
        "chords": {
            "i": (0, ["min9", "min11", "min7"]),
            "bIII": (3, ["maj7", "maj9"]),
            "iv": (5, ["min9", "min7"]),
            "v": (7, ["min7", "sus9"]),
            "bVI": (8, ["maj9", "maj7"]),
            "bVII": (10, ["sus9", "maj7"]),
        },
        "progressions": [
            ["i", "bVI", "iv", "v"],
            ["i", "bVII", "bVI", "bVII"],
            ["bVI", "iv", "i", "i"],
            ["i", "bIII", "bVI", "v"],
            ["iv", "i", "bVI", "bVII"],
            ["i", "bVI"],
        ],
        "comping": ["warm_hold", "lofi_push"],
        "drums": ["sleepy_halftime", "dusty_dilla", "chillhop"],
        "bass": ["sub_glide", "pocket_root"],
        "lead_pref": [0, 0, 1],
        "voicing_center": 62.0,
        "spread": True,
    },
    "dreamy": {
        "name": "Dreamy Clouds",
        "roots": [49, 56, 52, 54, 51],
        "melody_scale": [0, 2, 4, 7, 9, 11],
        "chords": {
            "I": (0, ["maj9", "maj7s11", "maj7"]),
            "II": (2, ["maj7", "sus9"]),
            "iii": (4, ["min9", "min7"]),
            "IV": (5, ["maj9", "maj7"]),
            "V": (7, ["sus9", "maj7"]),
            "vi": (9, ["min9", "min11"]),
        },
        "progressions": [
            ["I", "iii", "IV", "V"],
            ["IV", "I", "vi", "iii"],
            ["vi", "IV", "I", "V"],
            ["IV", "V", "iii", "vi"],
            ["I", "IV"],
        ],
        "comping": ["warm_hold", "lofi_sway"],
        "drums": ["sleepy_halftime", "minimal_study"],
        "bass": ["sub_glide", "pocket_root"],
        "lead_pref": [0, 1],
        "voicing_center": 63.0,
        "spread": True,
    },
    "coffee": {
        "name": "Cozy Cafe Lo-Fi",
        "roots": [53, 51, 48, 55, 58],
        "melody_scale": [0, 2, 4, 7, 9],
        "chords": {
            "I": (0, ["maj9", "6_9", "maj7"]),
            "ii": (2, ["min9", "min11"]),
            "iii": (4, ["min9", "min7"]),
            "IV": (5, ["maj9", "maj7"]),
            "V": (7, ["sus9", "dom9"]),
            "vi": (9, ["min9", "min7"]),
        },
        "progressions": [
            ["ii", "V", "I", "vi"],
            ["IV", "iii", "ii", "I"],
            ["iii", "vi", "ii", "V"],
            ["I", "vi", "ii", "V"],
            ["ii", "V", "iii", "vi"],
        ],
        "comping": ["lofi_push", "warm_hold", "lofi_sway"],
        "drums": ["dusty_dilla", "chillhop"],
        "bass": ["pocket_root", "sub_glide"],
        "lead_pref": [0, 1],
        "voicing_center": 62.0,
        "spread": True,
    },
    "forest": {
        "name": "Morning Forest",
        "roots": [55, 50, 52, 57, 48],
        "melody_scale": [0, 2, 4, 7, 9],
        "chords": {
            "I": (0, ["maj9", "6_9", "maj7"]),
            "ii": (2, ["min9", "min7"]),
            "iii": (4, ["min7", "min9"]),
            "IV": (5, ["maj9", "maj7"]),
            "V": (7, ["sus9", "maj7"]),
            "vi": (9, ["min9", "min7"]),
        },
        "progressions": [
            ["IV", "I", "vi", "V"],
            ["I", "iii", "vi", "IV"],
            ["vi", "IV", "I", "iii"],
            ["ii", "V", "I", "IV"],
            ["IV", "iii", "vi", "ii"],
        ],
        "comping": ["warm_hold", "lofi_sway"],
        "drums": ["minimal_study", "sleepy_halftime", "chillhop"],
        "bass": ["sub_glide", "pocket_root"],
        "lead_pref": [1, 1, 0],
        "voicing_center": 63.0,
        "spread": True,
    },
    "tokyo": {
        "name": "Tokyo Midnight",
        "roots": [51, 56, 54, 49, 53],
        "melody_scale": [0, 3, 5, 7, 10],
        "chords": {
            "i": (0, ["min9", "min11"]),
            "bIII": (3, ["maj9", "maj7"]),
            "iv": (5, ["min9", "min7"]),
            "v": (7, ["min9", "sus9"]),
            "bVI": (8, ["maj9", "maj7"]),
            "bVII": (10, ["sus9", "maj9"]),
        },
        "progressions": [
            ["bVI", "bVII", "i", "bIII"],
            ["bVI", "v", "i", "iv"],
            ["iv", "bVII", "bIII", "bVI"],
            ["i", "bVI", "bVII", "v"],
            ["bVI", "bVII", "v", "i"],
        ],
        "comping": ["lofi_push", "warm_hold", "lofi_sway"],
        "drums": ["dusty_dilla", "chillhop", "sleepy_halftime"],
        "bass": ["pocket_root", "sub_glide"],
        "lead_pref": [0, 1],
        "voicing_center": 62.0,
        "spread": True,
    },
    "summer": {
        "name": "Summer Chillhop",
        "roots": [53, 55, 50, 48, 52],
        "melody_scale": [0, 2, 4, 7, 9],
        "chords": {
            "I": (0, ["maj9", "6_9", "maj7"]),
            "ii": (2, ["min9", "min7"]),
            "iii": (4, ["min7", "min9"]),
            "IV": (5, ["maj9", "maj7"]),
            "V": (7, ["sus9", "dom9"]),
            "vi": (9, ["min9", "min7"]),
        },
        "progressions": [
            ["IV", "iii", "vi", "ii"],
            ["I", "iii", "vi", "IV"],
            ["ii", "V", "I", "IV"],
            ["IV", "V", "iii", "vi"],
            ["I", "IV"],
        ],
        "comping": ["lofi_push", "lofi_sway", "warm_hold"],
        "drums": ["chillhop", "dusty_dilla"],
        "bass": ["pocket_root", "sub_glide"],
        "lead_pref": [1, 0],
        "voicing_center": 63.0,
        "spread": True,
    },
    "autumn": {
        "name": "Autumn Study",
        "roots": [57, 50, 52, 55, 48],
        "melody_scale": [0, 3, 5, 7, 10],
        "chords": {
            "i": (0, ["min9", "min11"]),
            "bIII": (3, ["maj9", "6_9"]),
            "iv": (5, ["min9", "min7"]),
            "v": (7, ["min7", "sus9"]),
            "bVI": (8, ["maj9", "maj7"]),
            "bVII": (10, ["maj7", "sus9"]),
        },
        "progressions": [
            ["i", "bVI", "bIII", "bVII"],
            ["bVI", "bIII", "bVII", "i"],
            ["i", "bIII", "bVI", "iv"],
            ["iv", "bVI", "bIII", "bVII"],
            ["i", "bVII", "bVI", "v"],
        ],
        "comping": ["warm_hold", "lofi_sway"],
        "drums": ["chillhop", "sleepy_halftime", "minimal_study"],
        "bass": ["sub_glide", "pocket_root"],
        "lead_pref": [1, 0],
        "voicing_center": 62.0,
        "spread": True,
    },
    "cyber": {
        "name": "Neon Noir Lo-Fi",
        "roots": [52, 49, 54, 48, 51],
        "melody_scale": [0, 3, 5, 7, 10],
        "chords": {
            "i": (0, ["min9", "min11"]),
            "bII": (1, ["maj7", "maj9"]),
            "iv": (5, ["min9", "min7"]),
            "bVI": (8, ["maj9", "maj7"]),
            "bVII": (10, ["min7", "sus9"]),
        },
        "progressions": [
            ["i", "bVI", "bII", "i"],
            ["i", "bVII", "bVI", "bII"],
            ["i", "iv", "bVI", "bVII"],
            ["i", "bII"],
            ["bVI", "bVII", "i", "i"],
        ],
        "comping": ["warm_hold", "lofi_push"],
        "drums": ["sleepy_halftime", "dusty_dilla"],
        "bass": ["sub_glide", "pocket_root"],
        "lead_pref": [0, 0, 1],
        "voicing_center": 61.0,
        "spread": True,
    },
    "dawn": {
        "name": "Quiet Dawn",
        "roots": [48, 53, 55, 50, 57],
        "melody_scale": [0, 2, 4, 7, 9],
        "chords": {
            "I": (0, ["maj9", "maj7", "6_9"]),
            "ii": (2, ["min9", "min11"]),
            "iii": (4, ["min7", "min9"]),
            "IV": (5, ["maj9", "maj7"]),
            "V": (7, ["sus9", "maj7"]),
            "vi": (9, ["min9", "min7"]),
        },
        "progressions": [
            ["I", "IV", "vi", "IV"],
            ["IV", "I", "vi", "iii"],
            ["I", "vi", "IV", "iii"],
            ["vi", "IV", "I", "ii"],
            ["I", "IV"],
        ],
        "comping": ["warm_hold", "lofi_sway"],
        "drums": ["minimal_study", "sleepy_halftime"],
        "bass": ["sub_glide"],
        "lead_pref": [0, 1],
        "voicing_center": 63.0,
        "spread": True,
    },
    "vintage": {
        "name": "Dusty Vinyl Beats",
        "roots": [51, 53, 49, 55, 50],
        "melody_scale": [0, 3, 5, 7, 10],
        "chords": {
            "i": (0, ["min9", "min11", "min7"]),
            "bIII": (3, ["maj9", "maj7"]),
            "iv": (5, ["min9", "min7"]),
            "v": (7, ["min7", "sus9"]),
            "bVI": (8, ["maj9", "maj7"]),
            "bVII": (10, ["dom9", "sus9"]),
        },
        "progressions": [
            ["i", "iv", "bVI", "bVII"],
            ["i", "bVII", "bVI", "v"],
            ["iv", "bVII", "i", "i"],
            ["bVI", "bVII", "i", "iv"],
            ["i", "bIII", "iv", "v"],
            ["i", "iv"],
        ],
        "comping": ["lofi_push", "warm_hold"],
        "drums": ["dusty_dilla", "chillhop"],
        "bass": ["pocket_root", "sub_glide"],
        "lead_pref": [0, 1],
        "voicing_center": 62.0,
        "spread": True,
    },
}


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


def compose(bp: Blueprint) -> Composition:
    rng = np.random.default_rng(bp.seed)
    beat_sec = 60.0 / bp.bpm
    bar_sec = beat_sec * 4.0
    step_sec = beat_sec / 4.0

    raw_bars = max(8, int(round(bp.duration_sec / bar_sec)))
    total_bars = max(8, int(round(raw_bars / 4.0)) * 4)
    total_duration = total_bars * bar_sec

    cfg = MOOD_CONFIG[bp.mood]
    key_root = int(_pick(rng, cfg["roots"]))

    progs = list(cfg["progressions"])
    idx_a = int(rng.integers(0, len(progs)))
    other_idxs = [i for i in range(len(progs)) if i != idx_a]
    idx_b = int(_pick(rng, other_idxs)) if other_idxs else idx_a

    prog_a = _instantiate_progression(cfg, progs[idx_a], rng)
    prog_b = _instantiate_progression(cfg, progs[idx_b], rng)

    drum_style = str(_pick(rng, cfg["drums"]))
    comping_a = str(_pick(rng, cfg["comping"]))
    other_comps = [c for c in cfg["comping"] if c != comping_a]
    comping_b = str(_pick(rng, other_comps)) if other_comps else comping_a
    bass_style = str(_pick(rng, cfg["bass"]))
    init_lead_variant = int(_pick(rng, cfg["lead_pref"]))

    bar_markers: dict[int, str] = {}
    last_marker_bar = -99
    for m in sorted(bp.markers, key=lambda x: x.t):
        snapped = int(round((m.t * total_bars) / 2.0)) * 2
        snapped = max(2, min(total_bars - 4, snapped))
        if snapped - last_marker_bar < 4:
            continue
        bar_markers[snapped] = m.type
        last_marker_bar = snapped

    drum_tier = 0
    active_bank = 0
    lead_variant = init_lead_variant
    breath_remaining = 0

    bar_states: list[dict[str, Any]] = []
    for bar in range(total_bars):
        t_norm = (bar + 0.5) / total_bars
        d_val = eval_curve(bp.curves.drums, t_norm, 0.5)
        h_val = eval_curve(bp.curves.harmony, t_norm, 0.55)
        m_val = eval_curve(bp.curves.melody, t_norm, 0.35)
        dep_val = eval_curve(bp.curves.depth, t_norm, 0.5)

        marker = bar_markers.get(bar)
        is_intro = bar < min(4, total_bars // 6) and d_val < 0.70
        is_outro = bar >= total_bars - min(4, total_bars // 6)

        if marker == "shift":
            active_bank = 1 - active_bank
            lead_variant = 1 - lead_variant
        elif marker == "breath":
            breath_remaining = 2

        if marker == "peak":
            breath_remaining = 0
            d_val = max(d_val, 0.82)
            h_val = max(h_val, 0.78)
            m_val = max(m_val, 0.65)

        if is_outro:
            target_tier = 0 if bar >= total_bars - 2 else min(drum_tier, 1)
        elif breath_remaining > 0:
            target_tier = 0
            breath_remaining -= 1
        elif is_intro and bar < 2:
            target_tier = 0
        else:
            if d_val < 0.16:
                target_tier = 0
            elif d_val < 0.40:
                target_tier = 1 if (drum_tier <= 1 or d_val < 0.34) else 2
            elif d_val < 0.72:
                target_tier = 2 if (drum_tier <= 2 or d_val < 0.66) else 3
            else:
                target_tier = 3

        if bar % 2 == 0 or marker in ("peak", "breath") or is_outro:
            drum_tier = target_tier

        next_marker = bar_markers.get(bar + 1)
        next_d = eval_curve(bp.curves.drums, min(1.0, (bar + 1.5) / total_bars), 0.5)
        needs_fill = (
            (next_marker == "peak")
            or (next_d - d_val > 0.24 and drum_tier > 0)
            or (bar % 8 == 7 and drum_tier >= 2 and not is_outro)
        )

        if is_intro:
            kind, label = "intro", "Intro"
        elif is_outro:
            kind, label = "outro", "Outro"
        elif marker == "breath" or (drum_tier == 0 and bar > 2 and d_val < 0.20):
            kind, label = "breath", "Breath"
        elif marker == "peak" or (drum_tier == 3 and h_val > 0.65):
            kind, label = "peak", "Peak"
        elif marker == "shift":
            kind, label = "shift", "Shift"
        elif drum_tier >= 2:
            kind, label = "groove", "Groove"
        else:
            kind, label = "chill", "Chill"

        bar_states.append(
            {
                "bar": bar,
                "d": d_val,
                "h": h_val,
                "m": m_val,
                "depth": dep_val,
                "tier": drum_tier,
                "bank": active_bank,
                "lead_variant": lead_variant,
                "fill": needs_fill,
                "marker": marker,
                "kind": kind,
                "label": label,
            }
        )

    ambience_bar_levels = _plan_ambience_episodes(bar_states, total_bars, rng)

    # Планируем фирменные lo-fi переходы: Reverse Swell, Tape-Stop и полудольный Mute Drop
    transitions: list[dict[str, Any]] = []
    for i, st in enumerate(bar_states):
        if i == 0:
            continue
        prev = bar_states[i - 1]
        t_bar = st["bar"] * bar_sec

        # 1. Reverse Chord Swell перед первым входом Groove после Intro/Breath и перед Peak
        entering_groove = prev["tier"] == 0 and st["tier"] >= 2
        if st["marker"] == "peak" or entering_groove:
            transitions.append({"type": "reverse_swell", "time": t_bar, "dur": min(1.5, beat_sec * 2.0)})

        # 2. Короткий Tape-Stop (эффект паузы кассетника) прямо на входе в маркер Выдох (Breath)
        if st["marker"] == "breath":
            transitions.append({"type": "tape_stop", "time": t_bar, "dur": min(0.40, beat_sec * 0.55)})

        # 3. Полудольный «немой брейк» (тишина в басе и барабанах прямо перед Пиком/Сменой)
        if st["marker"] in ("peak", "shift") and prev["tier"] >= 2:
            transitions.append({"type": "mute_drop", "start": t_bar - beat_sec * 0.5, "end": t_bar})

    # Осознанная расстановка фоли-деталей (в Intro, на Выдохе/Смене, в тихом окне и до fade-out в Outro)
    foley_spots: list[dict[str, Any]] = [
        {"time": 0.45, "role": "intro", "gain": 0.72},
    ]
    last_foley_bar = 1

    for st in bar_states:
        b = st["bar"]
        if b < 6 or b >= total_bars - 4 or (b - last_foley_bar) < 8:
            continue
        if st["kind"] == "breath" or st["marker"] == "breath":
            foley_spots.append({"time": b * bar_sec + beat_sec * 0.5, "role": "breath", "gain": 0.80})
            last_foley_bar = b
        elif st["marker"] == "shift":
            foley_spots.append({"time": b * bar_sec + beat_sec * 1.5, "role": "shift", "gain": 0.68})
            last_foley_bar = b
        elif st["m"] < 0.45 and (b - last_foley_bar) >= 14:
            foley_spots.append({"time": b * bar_sec + beat_sec * 2.0, "role": "pocket", "gain": 0.62})
            last_foley_bar = b

    if total_bars >= 8:
        foley_spots.append({"time": (total_bars - 4) * bar_sec + beat_sec, "role": "outro", "gain": 0.75})

    # Расстановка 1–2 винтажных голосовых фраз (убрали дубликат, не конфликтуют с мелодией)
    vox_spots: list[dict[str, Any]] = []
    if not bp.voiceover_mode and bp.vox_mode != "none":
        intro_t = max(0.9, min(bar_sec * 1.0, 2.8))
        vox_spots.append({"time": intro_t, "role": "intro", "gain": 0.85})
        for st in bar_states:
            if st["bar"] >= total_bars // 2 and st["kind"] == "breath":
                vox_spots.append({"time": st["bar"] * bar_sec + beat_sec * 0.25, "role": "breath", "gain": 0.78})
                break       

    sections: list[SectionBlock] = []
    for st in bar_states:
        b_start = st["bar"] * bar_sec
        b_end = (st["bar"] + 1) * bar_sec
        if sections and sections[-1].kind == st["kind"] and st["marker"] is None:
            sections[-1].end = b_end
        else:
            sections.append(SectionBlock(start=b_start, end=b_end, label=st["label"], kind=st["kind"]))

    notes: list[NoteEvent] = []
    drums: list[DrumEvent] = []
    target_center = float(cfg["voicing_center"])
    prev_center = target_center
    melody_scale = cfg["melody_scale"]

    # Две сквозные узнаваемые 4-тактовые темы на весь трек (A и B для смены)
    theme_a = _build_lofi_theme(melody_scale, rng)
    theme_b = _build_lofi_theme(melody_scale, rng)

    for st in bar_states:
        bar = st["bar"]
        bar_t = bar * bar_sec
        prog = prog_a if st["bank"] == 0 else prog_b
        comp_style = comping_a if st["bank"] == 0 else comping_b
        theme = theme_a if st["bank"] == 0 else theme_b

        root_off, chord_type, _ = prog[bar % len(prog)]
        chord_root = key_root + root_off

        # --- ГАРМОНИЯ ---
        voiced = _voice_lead(chord_root, chord_type, prev_center, st["h"], spread=cfg["spread"])
        prev_center = 0.70 * float(np.mean(voiced)) + 0.30 * target_center

        notes.extend(
            _build_comping_events(
                style=comp_style,
                bar_t=bar_t,
                bar_sec=bar_sec,
                beat_sec=beat_sec,
                step_sec=step_sec,
                voiced=voiced,
                harmony_level=st["h"],
                kind=st["kind"],
                swing=bp.swing,
                drum_style=drum_style,
                rng=rng,
            )
        )

        # --- ТЁПЛЫЙ ПЭД ---
        if st["h"] > 0.52 or st["kind"] == "breath":
            pad_vel = 0.22 + 0.22 * st["h"]
            for midi in voiced[:3]:
                notes.append(NoteEvent("pad", bar_t, bar_sec * 1.05, midi, pad_vel))

        # --- БАС ---
        if st["h"] > 0.22 or st["tier"] >= 1:
            notes.extend(
                _build_bass_events(
                    style=bass_style,
                    bar_t=bar_t,
                    beat_sec=beat_sec,
                    step_sec=step_sec,
                    chord_root=chord_root,
                    tier=st["tier"],
                    h_val=st["h"],
                    d_val=st["d"],
                    kind=st["kind"],
                    swing=bp.swing,
                    drum_style=drum_style,
                    rng=rng,
                )
            )

        # --- СКВОЗНАЯ УЗНАВАЕМАЯ ТЕМА (в тёплом регистре MIDI 60..78) ---
        m_level = st["m"]
        mel_prob = m_level * (0.65 if bp.voiceover_mode else 0.92)
        bar_notes = theme[bar % 4]

        if m_level > 0.16 and st["kind"] != "outro" and bar_notes:
            chord_pcs = {(chord_root + iv) % 12 for iv in CHORD_INTERVALS[chord_type][:4]}
            for n_idx, (s16, deg, dur_b) in enumerate(bar_notes):
                if rng.random() > min(0.95, mel_prob + 0.24):
                    continue
                n_sc = len(melody_scale)
                oct_shift = 12 * (deg // n_sc)
                semi = melody_scale[deg % n_sc]
                midi = key_root + 12 + semi + oct_shift
                while midi > 78:
                    midi -= 12
                while midi < 60:
                    midi += 12

                if n_idx == 0 or n_idx == len(bar_notes) - 1:
                    midi = _nearest_chord_tone(midi, chord_pcs)

                onset = max(
                    0.0,
                    bar_t
                    + s16 * step_sec
                    + _swing_offset(s16, step_sec, bp.swing, drum_style)
                    + rng.uniform(-0.006, 0.010),
                )
                # Не играем сольную мелодию поверх голосовой фразы и её хвоста эха
                if any(sp["time"] - 0.35 <= onset <= sp["time"] + 3.4 for sp in vox_spots):
                    continue
                vel = float(np.clip(0.34 + 0.34 * m_level + rng.uniform(-0.05, 0.05), 0.22, 0.78))
                notes.append(
                    NoteEvent(
                        "lead",
                        onset,
                        max(0.32, dur_b * beat_sec),
                        midi,
                        vel,
                        variant=st["lead_variant"],
                    )
                )

        # --- УДАРНЫЕ ---
        drums.extend(
            _build_drum_bar(
                style=drum_style,
                bar=bar,
                bar_t=bar_t,
                step_sec=step_sec,
                tier=st["tier"],
                d_val=st["d"],
                needs_fill=st["fill"],
                swing=bp.swing,
                rng=rng,
            )
        )

    key_name = f"{NOTE_NAMES[key_root % 12]} {cfg['name']}"
    prog_summary = " → ".join(d for _, _, d in prog_a)

    return Composition(
        notes=notes,
        drums=drums,
        sections=sections,
        ambience_bar_levels=ambience_bar_levels,
        total_duration=total_duration,
        total_bars=total_bars,
        bar_sec=bar_sec,
        meta={
            "key": key_name,
            "drum_style": drum_style,
            "comping_style": comping_a,
            "bass_style": bass_style,
            "prog_a": prog_summary,
            "prog_bars": len(prog_a),
        },
        transitions=transitions,
        foley_spots=foley_spots,
        vox_spots=vox_spots,
    )