from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import soundfile as sf
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from engine.composer import compose
from engine.fx import compute_waveform_from_stems, mix_and_master, prepare_mix_stems
from engine.paths import OUTPUT_DIR, STEMS_DIR, find_ffmpeg
from engine.renderer import render
from engine.schema import Blueprint

router = APIRouter(prefix="/api", tags=["studio"])

VALID_STEMS = ("drums", "bass", "harmony", "lead", "ambience", "texture", "vox")


def _cleanup_old_stems(keep: int = 5) -> None:
    """Оставляет на диске только последние N наборов стемов."""
    if not STEMS_DIR.exists():
        return
    dirs = sorted(
        (d for d in STEMS_DIR.iterdir() if d.is_dir()),
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )
    for old in dirs[keep:]:
        shutil.rmtree(old, ignore_errors=True)


@router.post("/generate")
def generate_track(bp: Blueprint):
    t0 = time.perf_counter()
    comp = compose(bp)
    t1 = time.perf_counter()
    stems = render(comp, bp)
    t2 = time.perf_counter()
    mix_stems, ambience_used = prepare_mix_stems(stems, bp, comp)
    t3 = time.perf_counter()

    stamp = int(time.time())
    track_id = f"lofi_{bp.mood}_s{bp.seed}_{bp.bpm}bpm_{stamp}"
    stem_dir = STEMS_DIR / track_id
    stem_dir.mkdir(parents=True, exist_ok=True)

    for name, data in mix_stems.items():
        sf.write(stem_dir / f"{name}.wav", data, stems.sr, subtype="PCM_16")

    meta_payload = {
        "sr": stems.sr,
        "tape_age": bp.tape_age,
        "voiceover_mode": bp.voiceover_mode,
        "track_id": track_id,
    }
    (stem_dir / "meta.json").write_text(json.dumps(meta_payload), encoding="utf-8")

    levels = bp.mix.model_dump()
    waveform = compute_waveform_from_stems(mix_stems, levels, bins=320)
    duration_sec = round(next(iter(mix_stems.values())).shape[0] / stems.sr, 2)

    _cleanup_old_stems(keep=5)
    t4 = time.perf_counter()
    elapsed = round(t4 - t0, 2)
    print(
        f"[LoFi] compose={t1 - t0:.2f}s render={t2 - t1:.2f}s "
        f"fx={t3 - t2:.2f}s write={t4 - t3:.2f}s total={elapsed:.2f}s"
    )

    return {
        "track_id": track_id,
        "stem_urls": {name: f"/api/stem/{track_id}/{name}" for name in VALID_STEMS},
        "duration_sec": duration_sec,
        "seed": bp.seed,
        "render_time_sec": elapsed,
        "sections": [
            {"start": round(s.start, 2), "end": round(s.end, 2), "label": s.label, "kind": s.kind}
            for s in comp.sections
        ],
        "waveform": waveform,
        "meta": comp.meta,
        "ambience_used": ambience_used,
        "custom_drums_used": stems.custom_drums_used,
        "instruments_used": stems.instruments_used,
    }


@router.get("/stem/{track_id}/{stem_name}")
def stream_stem(track_id: str, stem_name: str):
    if stem_name not in VALID_STEMS:
        raise HTTPException(status_code=404, detail="Неизвестный стем")
    path = (STEMS_DIR / Path(track_id).name / f"{stem_name}.wav").resolve()
    if not path.exists() or path.parent.parent != STEMS_DIR.resolve():
        raise HTTPException(status_code=404, detail="Стем не найден")
    return FileResponse(path, media_type="audio/wav", filename=path.name)


@router.get("/download/{track_id}")
def download_mixed(
    track_id: str,
    fmt: str = Query("wav", pattern="^(wav|mp3)$"),
    drums: float = Query(0.85, ge=0.0, le=1.5),
    bass: float = Query(0.90, ge=0.0, le=1.5),
    harmony: float = Query(1.0, ge=0.0, le=1.5),
    lead: float = Query(0.85, ge=0.0, le=1.5),
    ambience: float = Query(0.55, ge=0.0, le=1.5),
    texture: float = Query(0.55, ge=0.0, le=1.5),
    vox: float = Query(0.70, ge=0.0, le=1.5),
):
    safe_id = Path(track_id).name
    stem_dir = (STEMS_DIR / safe_id).resolve()
    if not stem_dir.exists() or stem_dir.parent != STEMS_DIR.resolve():
        raise HTTPException(status_code=404, detail="Трек не найден (возможно, устарел)")

    meta = json.loads((stem_dir / "meta.json").read_text(encoding="utf-8"))
    sr = int(meta["sr"])

    mix_stems = {}
    for name in VALID_STEMS:
        data, _ = sf.read(stem_dir / f"{name}.wav", dtype="float32", always_2d=True)
        mix_stems[name] = data

    levels = {
        "drums": drums,
        "bass": bass,
        "harmony": harmony,
        "lead": lead,
        "ambience": ambience,
        "texture": texture,
        "vox": vox,
    }
    master = mix_and_master(
        mix_stems,
        levels,
        tape_age=float(meta["tape_age"]),
        voiceover_mode=bool(meta["voiceover_mode"]),
        sr=sr,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    wav_path = OUTPUT_DIR / f"{safe_id}.wav"
    sf.write(wav_path, master, sr, subtype="PCM_16")

    if fmt == "wav":
        return FileResponse(wav_path, media_type="audio/wav", filename=wav_path.name)

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise HTTPException(status_code=400, detail="FFmpeg не найден — скачивайте WAV")

    mp3_path = OUTPUT_DIR / f"{safe_id}.mp3"
    subprocess.run(
        [ffmpeg, "-y", "-i", str(wav_path), "-b:a", "320k", str(mp3_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return FileResponse(mp3_path, media_type="audio/mpeg", filename=mp3_path.name)
