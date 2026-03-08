"""
LetsVerify FastAPI backend.
"""
import logging
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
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


@app.get("/health")
def health():
    return {"status": "ok", "version": "2.0.0"}


@app.post("/detect")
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

    return result
