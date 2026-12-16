from __future__ import annotations

import numpy as np

from ..composer import Composition
from ..schema import Blueprint
from .models import (
    SOFT_MOODS,
    SOFT_STYLES,
    SR,
    RenderedStems,
    _filter_pack_pool,
    _midi_to_hz,
    _mix_mono_to_stereo,
    _mix_stereo,
    _resolve_use_chip,
)
from .samples import (
    _humanize_drum_hit,
    _load_custom_drums,
    _load_instrument_packs,
    _render_sampled_note,
)
from .synth import (
    _build_synth_drums,
    _synth_bass,
    _synth_lead,
    _synth_pad,
    _synth_rhodes,
)


def render(comp: Composition, bp: Blueprint) -> RenderedStems:
    rng = np.random.default_rng(bp.seed + 777)
    n_samples = int((comp.total_duration + 2.5) * SR)

    chords_bus = np.zeros((n_samples, 2), dtype=np.float32)
    pad_bus = np.zeros((n_samples, 2), dtype=np.float32)
    bass_bus = np.zeros((n_samples, 2), dtype=np.float32)
    lead_bus = np.zeros((n_samples, 2), dtype=np.float32)
    drums_bus = np.zeros((n_samples, 2), dtype=np.float32)

    # Загружаем ВСЕ доступные паки по категориям
    all_felt = _load_instrument_packs("felt_piano", SR)
    all_rhodes = _load_instrument_packs("rhodes", SR)
    all_guitars = _load_instrument_packs("guitar", SR)
    all_basses = _load_instrument_packs("bass", SR)

    use_chip = _resolve_use_chip(getattr(bp, "sound_pack", "organic"), bp.mood, rng)

    all_felt = _filter_pack_pool(_load_instrument_packs("felt_piano", SR), use_chip)
    all_rhodes = _filter_pack_pool(_load_instrument_packs("rhodes", SR), use_chip)
    all_guitars = _filter_pack_pool(_load_instrument_packs("guitar", SR), use_chip)
    all_basses = _filter_pack_pool(_load_instrument_packs("bass", SR), use_chip)

    # Полный пул для гармонии: Felt Piano + Rhodes + Гитары
    harmony_pool = all_felt + all_rhodes + all_guitars
    harmony_by_id = dict(harmony_pool)

    keys_label: str | None = None
    keys_bank: dict[int, np.ndarray] | None = None
    req_inst = getattr(bp, "harmony_instrument", "auto")

    if req_inst == "synth":
        keys_label, keys_bank = "synth:warm_keys", None
    elif req_inst != "auto" and req_inst in harmony_by_id:
        keys_label, keys_bank = req_inst, harmony_by_id[req_inst]
    elif harmony_pool:
        # В режиме Auto равномерно чередуем категории (пианино, rhodes, гитара)
        cat_pools = [p for p in (all_felt, all_rhodes, all_guitars) if p]
        chosen_cat = cat_pools[int(rng.integers(0, len(cat_pools)))]
        keys_label, keys_bank = chosen_cat[int(rng.integers(0, len(chosen_cat)))]

    # Мелодия: стараемся брать контрастный инструмент к гармонии
    lead_pool_g = [p for p in all_guitars if p[0] != keys_label] or all_guitars
    lead_guitar_label, lead_guitar_bank = (
        lead_pool_g[int(rng.integers(0, len(lead_pool_g)))] if lead_pool_g else (None, None)
    )
    alt_keys = [p for p in (all_felt + all_rhodes) if p[0] != keys_label]
    lead_keys_label, lead_keys_bank = (
        alt_keys[int(rng.integers(0, len(alt_keys)))] if alt_keys else (keys_label, keys_bank)
    )

    bass_label, bass_bank = (
        all_basses[int(rng.integers(0, len(all_basses)))] if all_basses else (None, None)
    )

    instruments_used: list[str] = []
    if keys_label:
        instruments_used.append(f"harmony:{keys_label}")
    if lead_guitar_label:
        instruments_used.append(f"lead:{lead_guitar_label}")
    if bass_label:
        instruments_used.append(f"bass:{bass_label}")

    has_live_keys = keys_bank is not None

    for ev in comp.notes:
        idx = int(ev.time * SR)
        freq = _midi_to_hz(ev.midi)

        if ev.track == "rhodes":
            pan = float(np.clip((ev.midi - 64) / 28.0, -0.38, 0.38))
            if keys_bank is not None:
                stereo = _render_sampled_note(
                    keys_bank, ev.midi, ev.duration * 0.96, ev.velocity, SR, rng,
                    release_sec=0.38, base_gain=0.46, attack_sec=0.006,
                )
                _mix_stereo(chords_bus, stereo, idx, gain=1.0, pan=pan)
            else:
                mono = _synth_rhodes(freq, ev.duration, ev.velocity, SR)
                _mix_mono_to_stereo(chords_bus, mono, idx, pan=pan)

        elif ev.track == "pad":
            # На живом пианино/Rhodes пэд только еле-еле подсвечивает воздух (без тёмного гула)
            pad_scale = 0.22 if has_live_keys else 1.0
            if pad_scale > 0.05:
                mono = _synth_pad(freq, ev.duration, ev.velocity * pad_scale, SR)
                pan = float(rng.uniform(-0.55, 0.55))
                _mix_mono_to_stereo(pad_bus, mono, idx, pan=pan)

        elif ev.track == "bass":
            continue

        elif ev.track == "lead":
            pan = float(rng.uniform(-0.28, 0.28))
            chosen_lead = lead_guitar_bank if (ev.variant == 1 and lead_guitar_bank is not None) else (lead_keys_bank or lead_guitar_bank)
            if chosen_lead is not None:
                stereo = _render_sampled_note(
                    chosen_lead, ev.midi, ev.duration, ev.velocity, SR, rng,
                    release_sec=0.42, base_gain=0.58,
                )
                _mix_stereo(lead_bus, stereo, idx, gain=1.0, pan=pan)
            else:
                mono = _synth_lead(freq, ev.duration, ev.velocity, SR, ev.variant)
                _mix_mono_to_stereo(lead_bus, mono, idx, pan=pan)

    # Строго монофонический рендер баса: следующая нота чисто глушит предыдущую (ноль наложений и грязи)
    bass_events = sorted((ev for ev in comp.notes if ev.track == "bass"), key=lambda e: e.time)
    for i, ev in enumerate(bass_events):
        idx = int(ev.time * SR)
        eff_dur = ev.duration
        rel_sec = 0.16

        if i + 1 < len(bass_events):
            gap = bass_events[i + 1].time - ev.time
            if gap < 0.06:
                continue  # пропускаем случайный дубликат ноты в ту же долю
            if eff_dur + 0.04 > gap:
                eff_dur = max(0.08, gap - 0.04)
                rel_sec = 0.04

        if bass_bank is not None:
            stereo = _render_sampled_note(
                bass_bank, ev.midi, eff_dur, ev.velocity, SR, rng,
                release_sec=rel_sec, base_gain=0.74, attack_sec=0.008,
            )
            mono_b = np.mean(stereo, axis=1)
        else:
            mono_b = _synth_bass(_midi_to_hz(ev.midi), eff_dur, ev.velocity, SR)
            max_s = int((eff_dur + rel_sec) * SR)
            if len(mono_b) > max_s:
                mono_b = mono_b[:max_s].copy()
                fo = min(len(mono_b) // 2, int(rel_sec * SR))
                if fo > 8:
                    mono_b[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)

        _mix_mono_to_stereo(bass_bus, mono_b, idx, pan=0.0)

    drum_style = comp.meta.get("drum_style", "") if hasattr(comp, "meta") else ""
    prefer_soft = (drum_style in SOFT_STYLES) or (bp.mood in SOFT_MOODS)

    kit = _build_synth_drums(SR, rng)
    custom_kit, custom_used = _load_custom_drums(SR, rng, prefer_soft=prefer_soft, use_chip=use_chip)
    kit.update(custom_kit)

    kick_times: list[float] = []
    for d in comp.drums:
        idx = int(d.time * SR)
        sample = kit.get(d.drum)
        if sample is not None:
            hit = _humanize_drum_hit(sample, d.velocity, rng)
            _mix_stereo(drums_bus, hit, idx, gain=d.velocity)
        if d.drum == "kick":
            kick_times.append(d.time)

    return RenderedStems(
        chords=chords_bus,
        pad=pad_bus,
        bass=bass_bus,
        lead=lead_bus,
        drums=drums_bus,
        kick_times=kick_times,
        sr=SR,
        custom_drums_used=custom_used,
        instruments_used=instruments_used,
    )
