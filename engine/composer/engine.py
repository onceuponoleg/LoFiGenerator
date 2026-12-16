from __future__ import annotations

from typing import Any

import numpy as np

from ..schema import Blueprint, eval_curve
from .models import Composition, DrumEvent, NoteEvent, SectionBlock
from .moods import CHORD_INTERVALS, MOOD_CONFIG, NOTE_NAMES
from .patterns import (
    _build_bass_events,
    _build_comping_events,
    _build_drum_bar,
    _build_lofi_theme,
    _instantiate_progression,
    _nearest_chord_tone,
    _pick,
    _plan_ambience_episodes,
    _swing_offset,
    _voice_lead,
)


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
