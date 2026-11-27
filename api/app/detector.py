"""Drone detector: ONNX Runtime inference with pure-numpy pre/post-processing.

Deliberately free of torch/opencv so the service stays small. The same
letterbox + decode + NMS logic is mirrored in the browser runtime, so the API
and the client agree detection-for-detection.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

IMGSZ = 512
CLASSES = ["drone"]
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "skywarden.onnx"


@dataclass
class Detection:
    label: str
    score: float
    box: list[float]  # [x1, y1, x2, y2] in original-image pixels

    def as_dict(self) -> dict:
        return {"label": self.label, "score": round(self.score, 4),
                "box": [round(v, 1) for v in self.box]}


def _letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, float, float]:
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    pil = Image.fromarray(img).resize((nw, nh), Image.BILINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = np.asarray(pil)
    return canvas, scale, float(pad_x), float(pad_y)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thres]
    return keep


class DroneDetector:
    def __init__(self, model_path: str | os.PathLike | None = None):
        self.model_path = Path(model_path or os.getenv("MODEL_PATH") or DEFAULT_MODEL)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model artifact not found: {self.model_path}")
        self.session = ort.InferenceSession(
            str(self.model_path), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def detect(self, image: Image.Image, conf: float = 0.25,
               iou: float = 0.45) -> list[Detection]:
        rgb = np.asarray(image.convert("RGB"))
        canvas, scale, pad_x, pad_y = _letterbox(rgb, IMGSZ)
        blob = canvas.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        raw = self.session.run(None, {self.input_name: blob})[0]  # (1, 4+nc, N)

        preds = raw[0].T  # (N, 4+nc)
        boxes_xywh, cls_scores = preds[:, :4], preds[:, 4:]
        class_ids = cls_scores.argmax(1)
        scores = cls_scores.max(1)
        mask = scores >= conf
        boxes_xywh, scores, class_ids = boxes_xywh[mask], scores[mask], class_ids[mask]
        if len(boxes_xywh) == 0:
            return []

        cx, cy, w, h = boxes_xywh.T
        xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
        # undo letterbox -> original image pixels
        xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - pad_x) / scale
        xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - pad_y) / scale
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, rgb.shape[1])
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, rgb.shape[0])

        results: list[Detection] = []
        for c in np.unique(class_ids):
            idx = np.where(class_ids == c)[0]
            keep = _nms(xyxy[idx], scores[idx], iou)
            for k in keep:
                j = idx[k]
                results.append(Detection(CLASSES[int(c)], float(scores[j]),
                                         xyxy[j].tolist()))
        results.sort(key=lambda d: d.score, reverse=True)
        return results
