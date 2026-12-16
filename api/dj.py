from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from engine.dj import DJEngine, DJSettings, DJSettingsRequest
from engine.paths import DJ_CACHE_DIR, FAVORITES_DIR

router = APIRouter(prefix="/api/dj", tags=["dj"])

dj_engine = DJEngine(cache_dir=DJ_CACHE_DIR, favorites_dir=FAVORITES_DIR)


@router.post("/start")
def dj_start(settings: DJSettings):
    return dj_engine.start(settings)


@router.get("/state")
def dj_state():
    return dj_engine.get_state()


@router.post("/settings")
def dj_update_settings(req: DJSettingsRequest):
    return dj_engine.update_settings(req)


@router.post("/next")
def dj_next():
    return dj_engine.advance()


@router.get("/audio/{track_id}")
def dj_stream_audio(track_id: str):
    path = dj_engine.get_track_wav(track_id)
    if not path:
        raise HTTPException(status_code=404, detail="Аудиофайл DJ не найден")
    return FileResponse(path, media_type="audio/wav", filename=path.name)


@router.post("/save/{track_id}")
def dj_save_favorite(track_id: str):
    try:
        return dj_engine.save_favorite(track_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
