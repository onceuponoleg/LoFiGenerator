from __future__ import annotations

import random
from typing import Any

from ..schema import Blueprint
from .models import EnergyPreset


def _detect_curve_schema() -> tuple[str, str, str]:
    """Определяет имя первой кривой (drums/beat) и имена координат точек (t/v или x/y)."""
    sample_bp = Blueprint()
    curve_fields = list(type(sample_bp.curves).model_fields.keys())
    drums_key = "drums" if "drums" in curve_fields else (curve_fields[0] if curve_fields else "drums")

    for field_name in curve_fields:
        pts = getattr(sample_bp.curves, field_name, None)
        if pts and len(pts) > 0:
            d = pts[0].model_dump() if hasattr(pts[0], "model_dump") else dict(pts[0])
            keys = list(d.keys())
            if len(keys) >= 2:
                return drums_key, keys[0], keys[1]
    return drums_key, "t", "v"


_CURVE_DRUMS_KEY, _CURVE_X_KEY, _CURVE_Y_KEY = _detect_curve_schema()


DJ_ARC_NAMES: list[str] = [
    "single_peak",      # Один плавный холм с кульминацией во второй половине
    "double_wave",      # Две контрастные волны с глубокой ямой-выдохом по центру
    "slow_burn",        # Долгий атмосферный разгон и мощный финал
    "early_groove",     # Быстрый вход в кач, затем плавное растворение в dreamy-финал
    "hypnotic_study",   # Ровное медитативное плато для фокуса с мягкой сменой краски
    "vinyl_breathe",    # Волнистое дыхание: три мягких пульса с короткими паузами
]


def _build_dj_arrangement(
    energy: EnergyPreset,
    rng: random.Random,
    arc_name: str,
) -> tuple[dict[str, list[dict[str, float]]], list[dict[str, Any]]]:
    """Строит 6 визуально и музыкально контрастных DJ-арок с плавным интро/аутро под кроссфейд."""
    k_d, k_x, k_y = _CURVE_DRUMS_KEY, _CURVE_X_KEY, _CURVE_Y_KEY

    e_scale = {"chill": 0.74, "balanced": 1.00, "groove": 1.18}[energy]
    e_bias = {"chill": -0.04, "balanced": 0.0, "groove": 0.05}[energy]

    def make_curve(raw: list[tuple[float, float]], jt: float = 0.035, jv: float = 0.07) -> list[dict[str, float]]:
        out: list[dict[str, float]] = []
        last_t = 0.0
        n = len(raw)
        for i, (t_base, v_base) in enumerate(raw):
            if i == 0:
                t = 0.0
            elif i == n - 1:
                t = 1.0
            else:
                t_raw = t_base + rng.uniform(-jt, jt)
                t_hi = min(0.94, raw[i + 1][0] - 0.045) if i + 1 < n - 1 else 0.94
                t = max(last_t + 0.045, min(t_hi, t_raw))
            last_t = t
            v = v_base * e_scale + e_bias + rng.uniform(-jv, jv)
            v = max(0.05, min(0.95, v))
            out.append({k_x: round(t, 3), k_y: round(v, 3)})
        return out

    def jt_m(t_val: float) -> float:
        return round(max(0.12, min(0.88, t_val + rng.uniform(-0.035, 0.035))), 3)

    if arc_name == "double_wave":
        drums   = make_curve([(0.0, 0.12), (0.14, 0.70), (0.30, 0.78), (0.50, 0.14), (0.72, 0.80), (0.88, 0.44), (1.0, 0.08)])
        harmony = make_curve([(0.0, 0.48), (0.22, 0.78), (0.50, 0.54), (0.76, 0.82), (1.0, 0.40)])
        melody  = make_curve([(0.0, 0.08), (0.24, 0.62), (0.50, 0.14), (0.74, 0.68), (1.0, 0.08)])
        depth   = make_curve([(0.0, 0.32), (0.26, 0.66), (0.50, 0.28), (0.74, 0.72), (1.0, 0.26)])
        markers = [{"t": jt_m(0.50), "type": "breath"}, {"t": jt_m(0.72), "type": "peak"}]
    elif arc_name == "slow_burn":
        drums   = make_curve([(0.0, 0.06), (0.24, 0.22), (0.48, 0.46), (0.74, 0.88), (0.90, 0.56), (1.0, 0.08)])
        harmony = make_curve([(0.0, 0.42), (0.28, 0.56), (0.56, 0.74), (0.78, 0.88), (1.0, 0.42)])
        melody  = make_curve([(0.0, 0.06), (0.36, 0.28), (0.72, 0.78), (0.88, 0.46), (1.0, 0.08)])
        depth   = make_curve([(0.0, 0.24), (0.32, 0.42), (0.72, 0.82), (0.88, 0.48), (1.0, 0.24)])
        markers = [{"t": jt_m(0.46), "type": "shift"}, {"t": jt_m(0.74), "type": "peak"}]
    elif arc_name == "early_groove":
        drums   = make_curve([(0.0, 0.18), (0.10, 0.82), (0.32, 0.84), (0.56, 0.46), (0.78, 0.34), (1.0, 0.08)])
        harmony = make_curve([(0.0, 0.56), (0.14, 0.84), (0.52, 0.72), (0.82, 0.58), (1.0, 0.38)])
        melody  = make_curve([(0.0, 0.14), (0.18, 0.70), (0.38, 0.72), (0.66, 0.30), (0.84, 0.26), (1.0, 0.08)])
        depth   = make_curve([(0.0, 0.40), (0.18, 0.76), (0.56, 0.44), (0.82, 0.34), (1.0, 0.24)])
        markers = [{"t": jt_m(0.28), "type": "peak"}, {"t": jt_m(0.58), "type": "breath"}]
    elif arc_name == "hypnotic_study":
        drums   = make_curve([(0.0, 0.12), (0.14, 0.54), (0.44, 0.58), (0.72, 0.56), (0.88, 0.48), (1.0, 0.10)], jv=0.04)
        harmony = make_curve([(0.0, 0.52), (0.18, 0.72), (0.52, 0.74), (0.84, 0.70), (1.0, 0.46)], jv=0.04)
        melody  = make_curve([(0.0, 0.08), (0.24, 0.44), (0.56, 0.48), (0.82, 0.40), (1.0, 0.08)], jv=0.04)
        depth   = make_curve([(0.0, 0.34), (0.22, 0.52), (0.56, 0.54), (0.84, 0.48), (1.0, 0.30)], jv=0.04)
        markers = [{"t": jt_m(0.52), "type": "shift"}]
    elif arc_name == "vinyl_breathe":
        drums   = make_curve([(0.0, 0.10), (0.16, 0.66), (0.34, 0.22), (0.54, 0.74), (0.72, 0.24), (0.86, 0.62), (1.0, 0.08)])
        harmony = make_curve([(0.0, 0.46), (0.20, 0.72), (0.48, 0.78), (0.74, 0.62), (1.0, 0.42)])
        melody  = make_curve([(0.0, 0.08), (0.20, 0.52), (0.38, 0.20), (0.56, 0.66), (0.76, 0.22), (0.88, 0.50), (1.0, 0.08)])
        depth   = make_curve([(0.0, 0.30), (0.22, 0.58), (0.54, 0.72), (0.74, 0.34), (1.0, 0.26)])
        markers = [
            {"t": jt_m(0.34), "type": "breath"},
            {"t": jt_m(0.54), "type": "peak"},
            {"t": jt_m(0.72), "type": "shift"},
        ]
    else:  # single_peak
        drums   = make_curve([(0.0, 0.10), (0.18, 0.48), (0.54, 0.86), (0.76, 0.62), (0.90, 0.36), (1.0, 0.08)])
        harmony = make_curve([(0.0, 0.48), (0.24, 0.72), (0.56, 0.86), (0.82, 0.68), (1.0, 0.42)])
        melody  = make_curve([(0.0, 0.08), (0.26, 0.44), (0.56, 0.76), (0.80, 0.42), (1.0, 0.08)])
        depth   = make_curve([(0.0, 0.30), (0.24, 0.56), (0.56, 0.80), (0.82, 0.48), (1.0, 0.26)])
        markers = [
            {"t": jt_m(0.54), "type": "peak"},
            {"t": jt_m(0.76), "type": "shift"},
        ]

    markers.sort(key=lambda m: m["t"])
    return {k_d: drums, "harmony": harmony, "melody": melody, "depth": depth}, markers
