"""
LetsVerify FastAPI backend.
"""
import logging
from typing import Any
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from pydantic import BaseModel, Field
from detectors.ai_detector import preload_ai_models
from detectors.clip_detector import preload_clip_model
from pipeline.inference_pipeline import run_pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="LetsVerify", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif", "image/bmp", "image/tiff"}
_MAX_SIZE_MB = 20


class HealthResponse(BaseModel):
    status: str
    version: str
    ready: bool = False


class DetectResponse(BaseModel):
    result: str
    result_class: str
    confidence: float
    confidence_pct: float
    confidence_band: str
    signals: dict[str, dict[str, Any]]
    filename: str
    verdict: list[str]
    assessment_summary: str
    evidence_summary: list[str]
    model_available: bool
    consensus_conflict: bool
    signal_agreement: str
    reliability_band: str
    warnings: list[str] = Field(default_factory=list)
    active_detectors: int
    has_face: bool
    weights_used: dict[str, float]
    detector_timings_ms: dict[str, float] = Field(default_factory=dict)
    pipeline_time_ms: float = 0.0


def _to_builtin_types(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _to_builtin_types(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_builtin_types(item) for item in value]
    if isinstance(value, tuple):
        return [_to_builtin_types(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


@app.get("/health", response_model=HealthResponse)
def health():
    return {"status": "ok", "version": "2.0.0", "ready": getattr(app.state, "models_ready", False)}


@app.on_event("startup")
def warm_models():
    app.state.models_ready = False
    app.state.model_warmup = {}

    try:
        ai_status = preload_ai_models()
        clip_status = preload_clip_model()
        app.state.model_warmup = {
            "ai_model": ai_status,
            "clip": clip_status,
        }
        app.state.models_ready = True
        logger.info("model warmup complete")
    except Exception as exc:
        app.state.model_warmup = {"error": str(exc)}
        logger.exception("model warmup failed")


@app.post("/detect", response_model=DetectResponse)
async def detect(file: UploadFile = File(...)):
    if file.content_type not in _ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail=f"Unsupported file type: {file.content_type}")

    image_bytes = await file.read()

    if len(image_bytes) > _MAX_SIZE_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File too large (max {_MAX_SIZE_MB}MB)")

    if len(image_bytes) < 100:
        raise HTTPException(status_code=400, detail="File too small to analyze")

    result = await run_pipeline(image_bytes, file.filename or "unknown")

    if result.get("result") == "error":
        raise HTTPException(status_code=500, detail=result.get("error", "analysis failed"))

    return _to_builtin_types(result)
