"""Validated request/response models for the API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class DetectionOut(BaseModel):
    label: str
    score: float = Field(ge=0, le=1)
    box: list[float] = Field(min_length=4, max_length=4, description="[x1,y1,x2,y2] pixels")


class ThreatOut(BaseModel):
    level: str
    score: float
    count: int
    headline: str
    detail: str
    max_confidence: float | None = None


class DetectResponse(BaseModel):
    width: int
    height: int
    detections: list[DetectionOut]
    threat: ThreatOut
    inference_ms: float


class ExplainRequest(BaseModel):
    question: str = Field(default="", max_length=2000)
    context: dict = Field(default_factory=dict)


class ExplainResponse(BaseModel):
    answer: str
    backend: str
    sources: list[str]


class HealthResponse(BaseModel):
    status: str
    model: str
    classes: list[str]
    assistant_backend: str
