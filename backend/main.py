"""
Veritas AI — FastAPI Multi-Modal Deepfake & Voice Cloning Detection Server.

Endpoints:
  GET  /                        Serves frontend/index.html directly on the same origin
  GET  /api/health              Returns backend status and active ONNX models
  GET  /api/sample-demo         Returns pre-scored multi-modal forensic payloads for profiles 0..5
  POST /api/analyze-multimodal  Analyzes video (.mp4/.mov/.avi/.webm) across visual + diffusion + audio
  POST /api/analyze-audio       Analyzes standalone audio (.wav/.mp3/.flac/.m4a/.ogg) for voice cloning
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from forensics_engine import DeepfakeForensicsEngine

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
FRONTEND_HTML = PROJECT_ROOT / "frontend" / "index.html"

ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".webm", ".mkv"}
ALLOWED_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}

app = FastAPI(
    title="Veritas AI — Multi-Modal Deepfake & Voice Cloning Forensics API",
    version="2.0.0",
    description="CPU-compatible & cloud-deployable visual, generative AI diffusion, and acoustic spoof forensic server.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = DeepfakeForensicsEngine()


@app.get("/", include_in_schema=False)
async def serve_frontend() -> Any:
    if FRONTEND_HTML.exists():
        return FileResponse(str(FRONTEND_HTML), media_type="text/html")
    return JSONResponse(
        status_code=404,
        content={"detail": "frontend/index.html not found. Ensure the frontend directory is present."},
    )


@app.get("/api/health")
async def health_check() -> Dict[str, Any]:
    return engine.get_status()


@app.get("/api/sample-demo")
async def sample_demo(profile: int = Query(0, ge=0, le=5, description="Sample forensic profile index (0..5)")) -> Dict[str, Any]:
    return engine.get_sample_demo(profile=profile)


@app.post("/api/analyze-multimodal")
async def analyze_multimodal(file: UploadFile = File(...)) -> Dict[str, Any]:
    filename = file.filename or "upload.mp4"
    ext = Path(filename).suffix.lower() or ".mp4"
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Supported: {', '.join(sorted(ALLOWED_VIDEO_EXTS))}",
        )

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp_path = tmp.name
            shutil.copyfileobj(file.file, tmp, length=1024 * 1024)
            tmp.flush()
            if os.path.getsize(tmp_path) == 0:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        result = engine.analyze_multimodal(tmp_path)
        result["filename"] = filename
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Multimodal forensic analysis failed: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@app.post("/api/analyze-audio")
async def analyze_audio(file: UploadFile = File(...)) -> Dict[str, Any]:
    filename = file.filename or "upload.wav"
    ext = Path(filename).suffix.lower() or ".wav"
    if ext not in ALLOWED_AUDIO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format '{ext}'. Supported: {', '.join(sorted(ALLOWED_AUDIO_EXTS))}",
        )

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp_path = tmp.name
            shutil.copyfileobj(file.file, tmp, length=1024 * 1024)
            tmp.flush()
            if os.path.getsize(tmp_path) == 0:
                raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

        result = engine.analyze_audio_only(tmp_path)
        result["filename"] = filename
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Audio forensic analysis failed: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)