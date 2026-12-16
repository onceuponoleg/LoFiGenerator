from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from engine import sys_voice
from engine.paths import find_ffmpeg
from engine.renderer import inspect_assets

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/assets")
def get_assets():
    return {
        "assets": inspect_assets(),
        "ffmpeg_available": find_ffmpeg() is not None,
    }


@router.get("/voice/list")
def voice_list():
    return {"cues": sys_voice.list_cues()}


@router.get("/voice/{cue_id}")
def voice_stream(cue_id: str):
    path = sys_voice.get_cue_path(cue_id)
    if not path:
        raise HTTPException(status_code=404, detail="Голосовое уведомление не найдено")
    return FileResponse(path, media_type="audio/wav", filename=path.name)
