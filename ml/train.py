"""Fine-tune a pretrained YOLOv8n detector on the drone dataset.

Transfer learning: we start from COCO-pretrained YOLOv8n weights (80 classes,
3.2M params) and fine-tune the head for single-class drone detection. This is
fast and gives a strong honest result without training from scratch.

The best checkpoint is copied to models/skywarden.pt for export.
"""
from ultralytics import YOLO

from config import DATA_YAML, IMGSZ, MODELS_DIR, RUNS_DIR, SEED

EPOCHS = 40
BATCH = 16
PATIENCE = 10


def main() -> None:
    model = YOLO("yolov8n.pt")  # COCO-pretrained backbone + neck
    model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        patience=PATIENCE,
        seed=SEED,
        project=str(RUNS_DIR),
        name="skywarden",
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        cos_lr=True,
        close_mosaic=10,
        plots=True,
        verbose=True,
    )
    best = RUNS_DIR / "skywarden" / "weights" / "best.pt"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest = MODELS_DIR / "skywarden.pt"
    dest.write_bytes(best.read_bytes())
    print(f"Best checkpoint -> {dest}")


if __name__ == "__main__":
    main()
