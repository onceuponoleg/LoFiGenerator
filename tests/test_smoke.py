from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


def _min_valid_duration(bp_cls) -> int:
    field = bp_cls.model_fields.get("duration_sec")
    min_val = 30
    if field is not None:
        for meta in getattr(field, "metadata", ()):
            ge = getattr(meta, "ge", None)
            if isinstance(ge, (int, float)):
                min_val = max(min_val, int(ge))
    return min_val


def test_paths_module() -> None:
    from engine.paths import APP_DIR, ASSETS_DIR, BUNDLE_DIR, OUTPUT_DIR, STATIC_DIR

    assert APP_DIR.exists()
    assert BUNDLE_DIR.exists()
    assert STATIC_DIR.name == "static"
    assert ASSETS_DIR.parent == APP_DIR
    assert OUTPUT_DIR.parent == APP_DIR


def test_synth_drums_and_foley_clean(tmp_path: Path) -> None:
    from tools.synth import generate_drums, generate_foley

    rng = np.random.default_rng(1234)
    n_drums = generate_drums(tmp_path, force=True, rng=rng)
    n_foley = generate_foley(tmp_path, force=True, rng=rng)

    assert n_drums == 56
    assert n_foley == 30

    wavs = list(tmp_path.rglob("*.wav"))
    assert len(wavs) == 86
    for p in wavs:
        data, sr = sf.read(p, dtype="float32")
        assert sr == 44100
        assert np.isfinite(data).all(), f"NaN/Inf in {p}"
        assert float(np.max(np.abs(data))) > 0.01, f"Silent file {p}"


def test_compose_and_render_short_track() -> None:
    from engine.composer import compose
    from engine.fx_chain import prepare_mix_stems
    from engine.renderer import render
    from engine.schema import Blueprint

    kwargs = {
        "duration_sec": _min_valid_duration(Blueprint),
        "bpm": 74,
        "seed": 42,
        "mood": "rainy",
    }
    if "sound_pack" in Blueprint.model_fields:
        kwargs["sound_pack"] = "organic"
    if "vox_mode" in Blueprint.model_fields:
        kwargs["vox_mode"] = "none"

    bp = Blueprint(**kwargs)
    comp = compose(bp)
    assert len(comp.sections) >= 1

    stems = render(comp, bp)
    mix_stems, _amb_label = prepare_mix_stems(stems, bp, comp)
    assert "drums" in mix_stems and "harmony" in mix_stems
    for name, arr in mix_stems.items():
        assert arr.ndim == 2 and arr.shape[1] == 2
        assert np.isfinite(arr).all(), f"NaN/Inf in stem {name}"


def test_dj_arrangements_are_diverse() -> None:
    from engine import dj as dj_mod

    if not hasattr(dj_mod, "DJ_ARC_NAMES") or not hasattr(dj_mod, "_build_dj_arrangement"):
        pytest.skip("Архетипы DJ не найдены")

    rng = random.Random(2026)
    signatures = set()
    for arc in dj_mod.DJ_ARC_NAMES:
        curves, markers = dj_mod._build_dj_arrangement("balanced", rng, arc)
        assert set(curves.keys()) >= {"harmony", "melody", "depth"}
        assert len(markers) >= 1
        sig = tuple((m["type"], round(m["t"], 1)) for m in markers)
        signatures.add(sig)

    assert len(signatures) >= 4


def test_api_assets_endpoint() -> None:
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from app import app

    client = TestClient(app)
    resp = client.get("/api/assets")
    assert resp.status_code == 200
    payload = resp.json()
    assert "assets" in payload
    assert "ffmpeg_available" in payload
