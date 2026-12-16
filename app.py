from __future__ import annotations

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from api.dj import dj_engine
from api.dj import router as dj_router
from api.studio import router as studio_router
from api.system import router as system_router
from engine.paths import STATIC_DIR, ensure_runtime_dirs

ensure_runtime_dirs()

app = FastAPI(title="LoFi Forge v2")

app.include_router(system_router)
app.include_router(studio_router)
app.include_router(dj_router)

if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

__all__ = ["app", "dj_engine"]
