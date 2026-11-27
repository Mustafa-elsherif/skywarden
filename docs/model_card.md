# Model card: SkyWarden drone detector

## Overview
- **Task:** single-class object detection: locate drones in an image or video frame and return bounding boxes with confidence.
- **Architecture:** YOLOv8n (anchor-free, single-stage), ~3.1M parameters, ~8.6 GFLOPs at 512 px.
- **Method:** transfer learning: COCO-pretrained backbone + neck, detection head fine-tuned for one `drone` class.
- **Input:** RGB image, letterboxed to 512×512, normalized to [0, 1].
- **Output:** boxes `[x1, y1, x2, y2]` in source-image pixels + per-box confidence, after confidence thresholding and class-wise NMS.
- **Artifacts:** `models/skywarden.pt` (PyTorch), `models/skywarden.onnx` (opset 12, static 512², shared by the browser and the API).

## Training data
- Source: `kc34251/Drone-Detection` (Hugging Face Hub, public, no login).
- ~1,359 labelled images, one class (`drone`). Deterministic 85/15 split (seed 42): 1,156 train / 203 val.
- The set is single-class: birds, crewed aircraft and empty sky are **not** labelled, so the model learns to fire only on drones.

## Metrics (validation split, 203 images, 230 instances, 512 px)
<!-- METRICS:START -->
| Precision | Recall | mAP@50 | mAP@50-95 |
|:---:|:---:|:---:|:---:|
| 0.957 | 0.887 | 0.932 | 0.644 |

Measured by `python ml/evaluate.py` (written to `models/metrics.json`); the same numbers appear in the README.
<!-- METRICS:END -->

Metric definitions: **Precision** = correct drone boxes / predicted drone boxes; **Recall** = found drones / actual drones; **mAP@50** = mean AP at IoU 0.5; **mAP@50-95** = mean AP averaged over IoU 0.5→0.95.

## Intended use
- Defensive situational awareness: flag a likely drone in a camera frame and give an operator a quick, explainable read-out.
- A screening aid for a human, not an autonomous decision system.

## Out of scope / limitations
- **Drone detector, not a flying-object classifier.** It does not label birds or aircraft; non-drone content is reported as "no drone" (background/clear). The drone-vs-bird distinction is handled by the model staying silent on non-drones, which notebook 03 inspects qualitatively.
- **Optical only.** Accuracy degrades at night, in fog/rain, against cluttered backgrounds, and for very small/distant drones. It cannot see outside the camera's field of view.
- **Confidence ≠ intent.** The score reflects detection certainty, not whether a drone is hostile.
- Trained on a modest public dataset; real deployments should fine-tune on site-representative imagery.

## Ethical and responsible use
SkyWarden detects and classifies only. It does not, and must not be extended to, jam, spoof, or physically disable aircraft; interdiction is restricted to authorised operators and is illegal for civilians in most jurisdictions. Respect aviation and privacy law.

## Reproducibility
`python ml/download_data.py && python ml/prepare_data.py && python ml/train.py && python ml/evaluate.py && python ml/export.py`
Fixed seed, pinned input size, and a single `ml/config.py` keep the notebooks, the `.pt`, the `.onnx`, the API and the browser in agreement.
