"""SkyWarden API — serves the drone detector and the analyst assistant.

Artifacts load once at startup; every request is pure inference. Endpoints:
  GET  /health          liveness + loaded model info
  POST /detect          image upload -> detections + threat read-out
  POST /explain         grounded, multilingual explanation of a detection
"""
from __future__ import annotations

import io
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from .assistant import Assistant
from .detector import CLASSES, DroneDetector
from .schemas import (DetectResponse, ExplainRequest, ExplainResponse,
                      HealthResponse)
from .threat import assess

MAX_BYTES = 12 * 1024 * 1024
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["detector"] = DroneDetector()
    state["assistant"] = Assistant()
    yield
    state.clear()


app = FastAPI(
    title="SkyWarden API",
    version="1.0.0",
    description="Optical drone detection, threat classification, and a grounded analyst assistant.",
    lifespan=lifespan,
)

origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    det: DroneDetector = state["detector"]
    return HealthResponse(
        status="ok",
        model=det.model_path.name,
        classes=CLASSES,
        assistant_backend=state["assistant"].backend,
    )


@app.post("/detect", response_model=DetectResponse)
async def detect(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.05, le=0.95),
    iou: float = Query(0.45, ge=0.1, le=0.9),
) -> DetectResponse:
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Empty upload.")
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Image exceeds 12 MB limit.")
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(415, "Unsupported or corrupt image file.")

    t0 = time.perf_counter()
    dets = state["detector"].detect(image, conf=conf, iou=iou)
    inference_ms = (time.perf_counter() - t0) * 1000
    det_dicts = [d.as_dict() for d in dets]
    threat = assess(det_dicts, image.width, image.height)

    return DetectResponse(
        width=image.width,
        height=image.height,
        detections=det_dicts,
        threat=threat,
        inference_ms=round(inference_ms, 1),
    )


@app.post("/explain", response_model=ExplainResponse)
def explain(req: ExplainRequest) -> ExplainResponse:
    result = state["assistant"].answer(req.question, req.context)
    return ExplainResponse(**result)
