from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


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
