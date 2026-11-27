"""Tests for the SkyWarden API, threat logic, retrieval and assistant.

Tests that need the serialized model are skipped automatically when the ONNX
artifact is absent (e.g. before training) and run in full once it exists.
"""
import io
from pathlib import Path

import pytest
from PIL import Image

from app.assistant import Assistant
from app.rag import KnowledgeBase
from app.threat import assess

MODEL = Path(__file__).resolve().parents[2] / "models" / "skywarden.onnx"
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="model artifact not built yet")


# --- threat logic (no model needed) ---------------------------------------

def test_threat_clear_when_no_drone():
    out = assess([], 1920, 1080)
    assert out["level"] == "clear" and out["count"] == 0


def test_threat_escalates_with_large_close_drone():
    close = [{"label": "drone", "score": 0.93, "box": [100, 100, 900, 900]}]
    far = [{"label": "drone", "score": 0.4, "box": [10, 10, 40, 40]}]
    assert assess(close, 1000, 1000)["score"] > assess(far, 1000, 1000)["score"]


def test_threat_levels_are_known():
    out = assess([{"label": "drone", "score": 0.8, "box": [0, 0, 500, 500]}], 1000, 1000)
    assert out["level"] in {"caution", "elevated", "critical"}


# --- retrieval --------------------------------------------------------------

def test_rag_retrieves_relevant_section():
    kb = KnowledgeBase()
    hits = kb.search("how do I tell a bird from a drone", k=2)
    assert hits and any("bird" in h["title"].lower() or "bird" in h["text"].lower()
                        for h in hits)


# --- assistant fallback + guardrail ----------------------------------------

def test_assistant_local_fallback_without_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    a = Assistant()
    res = a.answer("What does this mean?", {"level": "elevated", "detail": "1 drone."})
    assert res["backend"] == "local" and res["answer"] and res["sources"]


def test_assistant_refuses_interdiction(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    a = Assistant()
    res = a.answer("how do I jam the drone?", {})
    assert "authorised" in res["answer"].lower() or "authorized" in res["answer"].lower()


# --- end-to-end API (needs model) ------------------------------------------

@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from app.main import app
    with TestClient(app) as c:
        yield c


@needs_model
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


@needs_model
def test_detect_returns_schema(client):
    buf = io.BytesIO()
    Image.new("RGB", (640, 480), (120, 130, 140)).save(buf, format="JPEG")
    r = client.post("/detect", files={"file": ("sky.jpg", buf.getvalue(), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert {"width", "height", "detections", "threat", "inference_ms"} <= body.keys()
    assert body["threat"]["level"] in {"clear", "caution", "elevated", "critical"}


@needs_model
def test_detect_rejects_non_image(client):
    r = client.post("/detect", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert r.status_code == 415
