"""Evaluate the fine-tuned model on the validation split and write a metrics file.

Reports standard detection metrics (precision, recall, mAP@50, mAP@50-95)
exactly as measured — these feed the README and the model card.
"""
import json

from ultralytics import YOLO

from config import DATA_YAML, IMGSZ, MODELS_DIR


def main() -> None:
    model = YOLO(str(MODELS_DIR / "skywarden.pt"))
    m = model.val(data=str(DATA_YAML), imgsz=IMGSZ, split="val", verbose=True)
    metrics = {
        "precision": round(float(m.box.mp), 4),
        "recall": round(float(m.box.mr), 4),
        "map50": round(float(m.box.map50), 4),
        "map50_95": round(float(m.box.map), 4),
        "imgsz": IMGSZ,
        "classes": list(model.names.values()),
    }
    out = MODELS_DIR / "metrics.json"
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
