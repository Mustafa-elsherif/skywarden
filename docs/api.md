# SkyWarden API reference

FastAPI service. Artifacts load once at startup; every request is pure inference.
Interactive docs (Swagger UI) are served at `/docs` and the OpenAPI schema at
`/openapi.json` when the service is running.

Base URL (local): `http://localhost:8000`

## `GET /health`
Liveness and loaded-model info.

```json
{ "status": "ok", "model": "skywarden.onnx", "classes": ["drone"], "assistant_backend": "local" }
```

## `POST /detect`
Detect drones in an uploaded image.

- **Body:** `multipart/form-data` with field `file` (PNG/JPG, ≤ 12 MB).
- **Query:** `conf` (0.05–0.95, default 0.25), `iou` (0.1–0.9, default 0.45).

```bash
curl -s -F "file=@frame.jpg" "http://localhost:8000/detect?conf=0.25"
```

```json
{
  "width": 1920,
  "height": 1080,
  "detections": [
    { "label": "drone", "score": 0.91, "box": [812.4, 340.1, 905.7, 410.8] }
  ],
  "threat": {
    "level": "elevated",
    "score": 0.62,
    "count": 1,
    "headline": "Confirmed drone in airspace",
    "detail": "1 drone detected, peak confidence 91%. Nearest drone occupies 0.3% of the frame.",
    "max_confidence": 0.91
  },
  "inference_ms": 48.3
}
```

Errors: `400` empty upload · `413` over size limit · `415` unsupported/corrupt image.

## `POST /explain`
Grounded, multilingual explanation of a detection (RAG over the counter-UAS
knowledge base; Gemini when `GEMINI_API_KEY` is set, deterministic local
explainer otherwise). Replies in the language of the question.

- **Body:** `application/json`

```bash
curl -s -X POST http://localhost:8000/explain \
  -H "Content-Type: application/json" \
  -d '{"question":"How do I tell this from a bird?","context":{"level":"elevated","count":1}}'
```

```json
{ "answer": "Birds flap and change silhouette...", "backend": "local",
  "sources": ["Drone vs bird vs aircraft", "Confidence"] }
```

A built-in guardrail refuses interdiction instructions (jamming, spoofing,
disabling) and points to the responsible-use guidance instead.
