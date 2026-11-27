<div align="center">

<img src="assets/logo.svg" width="72" alt="SkyWarden logo" />

# SkyWarden

**Airspace threat intelligence, on-device drone detection.**

Upload an image or a video frame and SkyWarden locates drones, draws bounding
boxes with confidence, and returns a plain-language threat read-out, running a
fine-tuned detector **entirely in the browser**, with an optional FastAPI
service and a grounded analyst assistant.

[**Live demo →**](https://mustafa-elsherif.github.io/skywarden/) · [API reference](docs/api.md) · [Model card](docs/model_card.md) · [Notebooks](notebooks/)

[![Deploy](https://github.com/Mustafa-elsherif/skywarden/actions/workflows/pages.yml/badge.svg)](https://github.com/Mustafa-elsherif/skywarden/actions/workflows/pages.yml)
![License: MIT](https://img.shields.io/badge/license-MIT-16181b)
![Model: YOLOv8n](https://img.shields.io/badge/model-YOLOv8n%20fine--tuned-e4572e)
![Inference: ONNX Runtime Web](https://img.shields.io/badge/inference-ONNX%20Runtime%20Web-2e7d5b)

</div>

---

## What it does

- **Detect & classify**: finds drones in an image/frame and returns boxes + confidence. Birds, aircraft and empty sky read as *no drone* (background), so the screen is quiet until something matters.
- **Threat read-out**: a transparent, rule-based assessment (clear → caution → elevated → critical) from count, confidence and apparent proximity. No hidden model, fully explainable.
- **Runs in your browser**: the model is exported to ONNX and executed client-side with ONNX Runtime Web. The public demo needs **no backend**, and images never leave the device.
- **API**: a validated FastAPI service exposes the same model over REST, Dockerized and tested.
- **Analyst assistant**: an LLM (Gemini) grounded in a counter-UAS knowledge base (RAG), multilingual (replies in the user's language), with a safe local fallback and a guardrail against interdiction advice.

## Architecture

<div align="center"><img src="docs/architecture.svg" width="860" alt="SkyWarden architecture" /></div>

The model is trained **once**, serialized to a single ONNX artifact, and that
same artifact drives both the in-browser demo and the API, so they agree
detection-for-detection. The app never trains; it only runs inference.

## Screenshot

In-browser detection on the bundled sample, dark and light themes:

<div align="center">
<img src="docs/screenshot.png" width="860" alt="SkyWarden console detecting a drone (dark theme)" />
<br /><br />
<img src="docs/screenshot-light.png" width="860" alt="SkyWarden console detecting a drone (light theme)" />
</div>

## Model & metrics

Transfer learning from COCO-pretrained **YOLOv8n** (~3.1M params), fine-tuned for
a single `drone` class on a public dataset (~1,359 images, 85/15 split). Measured
on the held-out validation set (203 images, 230 instances, 512 px). Real numbers,
not inflated:

<!-- METRICS:START -->
| Precision | Recall | mAP@50 | mAP@50-95 |
|:---:|:---:|:---:|:---:|
| 0.957 | 0.887 | 0.932 | 0.644 |
<!-- METRICS:END -->

Full details, intended use and limitations: [model card](docs/model_card.md).
Data, fine-tuning and evaluation are documented in the [notebooks](notebooks/).

### Why these choices
- **YOLOv8n**: small, anchor-free, exports to a compact ONNX graph that runs in a browser tab; strong small-object recall at 512 px (drones are small).
- **Transfer learning**: a COCO backbone already knows generic features, so a few hundred drone images reach a strong result fast, on CPU.
- **Single class**: honest and tractable; "no detection" is the background class, and the drone-vs-bird behaviour is measured rather than claimed.
- **NMS in the runtime** (not baked into the graph): the browser and the API share one decode/NMS implementation.

## Quickstart

### Web demo (in-browser)
```bash
cd web
npm install
npm run dev        # http://localhost:5173
```

### API
```bash
python -m pip install -r api/requirements.txt
uvicorn app.main:app --app-dir api --reload   # http://localhost:8000/docs
```
```bash
curl -F "file=@frame.jpg" "http://localhost:8000/detect"
```
See the [API reference](docs/api.md). Run the API in Docker and deploy it with
[DEPLOYMENT.md](DEPLOYMENT.md).

### Reproduce the model
```bash
python ml/download_data.py   # public, no login
python ml/prepare_data.py    # 85/15 split + data.yaml
python ml/train.py           # fine-tune -> models/skywarden.pt
python ml/evaluate.py        # metrics -> models/metrics.json
python ml/export.py          # -> models/skywarden.onnx (+ web asset)
```

## Project layout
```
ml/          data download, split, training, evaluation, ONNX export
models/      serialized artifacts (.pt, .onnx) + metrics.json
api/         FastAPI service, detector, threat logic, RAG + assistant, tests, Dockerfile
web/         Vite + TypeScript browser app (ONNX Runtime Web)
knowledge/   counter-UAS knowledge base for the assistant (RAG)
notebooks/   data exploration · fine-tuning · evaluation
docs/        architecture diagram, model card, API reference
```

## Tech
Python · PyTorch / Ultralytics YOLOv8 · ONNX · ONNX Runtime (Web + Python) ·
FastAPI · scikit-learn (TF-IDF retrieval) · Gemini · TypeScript · Vite.

## Responsible use
SkyWarden **detects and classifies only**. It does not jam, spoof, or disable
aircraft; interdiction is restricted to authorised operators and is illegal for
civilians in most jurisdictions. Respect aviation and privacy law.

## License
MIT © 2026 Mustafa ElSherif
