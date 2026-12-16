from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field

SoundPackType = Literal["organic", "auto", "chiptune"]

MoodType = Literal[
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

AmbienceType = Literal[
    "auto",
    "rain",
    "cafe",
    "forest",
    "city",
    "sea",
    "fire",
    "wind",
    "vinyl",
    "both",
    "none",
]

VoxMode = Literal["auto", "en", "ja", "fr", "none"]


class CurvePoint(BaseModel):
    t: float = Field(..., ge=0.0, le=1.0)
    v: float = Field(..., ge=0.0, le=1.0)


class Marker(BaseModel):
    t: float = Field(..., ge=0.0, le=1.0)
    type: Literal["peak", "breath", "shift"]


class Curves(BaseModel):
    drums: list[CurvePoint] = Field(default_factory=list)
    harmony: list[CurvePoint] = Field(default_factory=list)
    melody: list[CurvePoint] = Field(default_factory=list)
    depth: list[CurvePoint] = Field(default_factory=list)


class MixLevels(BaseModel):
    drums: float = Field(0.85, ge=0.0, le=1.5)
    bass: float = Field(1.05, ge=0.0, le=1.5)
    harmony: float = Field(1.0, ge=0.0, le=1.5)
    lead: float = Field(0.85, ge=0.0, le=1.5)
    ambience: float = Field(0.55, ge=0.0, le=1.5)
    texture: float = Field(0.55, ge=0.0, le=1.5)
    vox: float = Field(0.70, ge=0.0, le=1.5)


class Blueprint(BaseModel):
    duration_sec: int = Field(180, ge=60, le=600)
    bpm: int = Field(74, ge=60, le=92)
    seed: int = Field(42, ge=0, le=2_147_483_647)
    mood: MoodType = "rainy"
    harmony_instrument: str = "auto"
    ambience: AmbienceType = "auto"
    ambience_level: float = Field(1.0, ge=0.0, le=1.5)
    tape_age: float = Field(0.40, ge=0.0, le=1.0)
    swing: float = Field(0.55, ge=0.0, le=1.0)
    voiceover_mode: bool = False
    mix: MixLevels = Field(default_factory=MixLevels)
    curves: Curves = Field(default_factory=Curves)
    markers: list[Marker] = Field(default_factory=list)
    vox_mode: VoxMode = "auto"
    sound_pack: SoundPackType = "organic"


def eval_curve(points: list[CurvePoint], t: float, default: float = 0.5) -> float:
    """Плавная косинусная интерполяция кривой в точке t ∈ [0, 1]."""
    if not points:
        return default
    pts = sorted(points, key=lambda p: p.t)
    if len(pts) == 1 or t <= pts[0].t:
        return float(pts[0].v)
    if t >= pts[-1].t:
        return float(pts[-1].v)

    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        if p0.t <= t <= p1.t:
            span = p1.t - p0.t
            if span < 1e-6:
                return float(p1.v)
            alpha = (t - p0.t) / span
            mu = (1.0 - math.cos(math.pi * alpha)) * 0.5
            return float(p0.v * (1.0 - mu) + p1.v * mu)
    return float(pts[-1].v)
