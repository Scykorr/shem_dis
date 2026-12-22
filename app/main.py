from __future__ import annotations

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as api_router
from app.paths import ROOT
from app.ui.routes import router as ui_router

app = FastAPI(
    title="MAHD 5.1",
    description="Исследовательский программный комплекс многоагентного анализа гипотез",
    version="5.1.0",
    docs_url=None,
    redoc_url=None,
)
app.include_router(api_router, prefix="/api")
app.include_router(ui_router)
app.mount("/static", StaticFiles(directory=str(ROOT / "app" / "ui" / "static")), name="static")


@app.get("/health")
def health():
    return {"status": "ok", "app": "MAHD 5.1", "schema_version": "5.1-reg.1"}
