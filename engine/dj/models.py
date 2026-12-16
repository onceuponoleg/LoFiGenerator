from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..schema import AmbienceType, Blueprint, SoundPackType, VoxMode

DJMoodType = Literal[
    "drift",
    "rainy",
    "warm",
    "night",
    "dreamy",
    "coffee",
    "forest",
    "tokyo",
    "summer",
    "autumn",
    "cyber",
    "dawn",
    "vintage",
]
EnergyPreset = Literal["chill", "balanced", "groove"]

# Кольцо плавного дрейфа настроений для режима "Auto Drift"
DRIFT_RING: list[str] = [
    "rainy", "coffee", "warm", "summer", "autumn",
    "night", "tokyo", "cyber", "dreamy", "dawn", "forest", "vintage",
]

# Естественные диапазоны BPM и свинга для каждого настроения
MOOD_PROFILES: dict[str, dict[str, Any]] = {
    "rainy":   {"bpm": (68, 76), "swing": 0.56},
    "warm":    {"bpm": (70, 78), "swing": 0.54},
    "night":   {"bpm": (70, 78), "swing": 0.58},
    "dreamy":  {"bpm": (66, 74), "swing": 0.50},
    "coffee":  {"bpm": (72, 80), "swing": 0.60},
    "forest":  {"bpm": (68, 75), "swing": 0.48},
    "tokyo":   {"bpm": (74, 82), "swing": 0.56},
    "summer":  {"bpm": (74, 82), "swing": 0.54},
    "autumn":  {"bpm": (68, 76), "swing": 0.55},
    "cyber":   {"bpm": (74, 83), "swing": 0.52},
    "dawn":    {"bpm": (66, 73), "swing": 0.48},
    "vintage": {"bpm": (75, 84), "swing": 0.64},
}


class DJSettings(BaseModel):
    mood: DJMoodType = "rainy"
    energy: EnergyPreset = "balanced"
    duration_min_sec: int = Field(105, ge=60, le=360)
    duration_max_sec: int = Field(215, ge=90, le=420)
    tape_age: float = Field(0.42, ge=0.0, le=1.0)
    ambience: AmbienceType = "auto"
    sound_pack: SoundPackType = "organic"
    vox_mode: VoxMode = "auto"
    crossfade_sec: float = Field(6.5, ge=2.0, le=12.0)


class DJSettingsRequest(DJSettings):
    immediate: bool = False


@dataclass
class DJTrack:
    track_id: str
    epoch: int
    wav_path: Path
    passport_path: Path
    duration_sec: float
    render_time_sec: float
    blueprint: Blueprint
    passport: dict[str, Any]
    created_at: str
