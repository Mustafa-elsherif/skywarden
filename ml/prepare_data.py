"""Turn the raw flat dataset into a YOLO train/val layout + a data.yaml.

The raw set stores each image next to its YOLO label (``0001.jpg`` / ``0001.txt``)
in one folder. We make a deterministic 85/15 split and write the directory
structure Ultralytics expects, plus a dataset descriptor.
"""
import random
import shutil

import yaml

from config import CLASSES, DATA_YAML, RAW_DIR, SEED, VAL_FRACTION, YOLO_DIR


def main() -> None:
    if not RAW_DIR.exists():
        raise SystemExit(f"Raw data not found at {RAW_DIR}. Run download_data.py first.")

    images = sorted(p for p in RAW_DIR.glob("*.jpg") if (p.with_suffix(".txt")).exists())
    if not images:
        raise SystemExit("No labelled images found in the raw dataset.")

    random.seed(SEED)
    random.shuffle(images)
    n_val = max(1, int(len(images) * VAL_FRACTION))
    val, train = images[:n_val], images[n_val:]

    for split, items in (("train", train), ("val", val)):
        (YOLO_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (YOLO_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img in items:
            shutil.copy2(img, YOLO_DIR / "images" / split / img.name)
            shutil.copy2(img.with_suffix(".txt"), YOLO_DIR / "labels" / split / f"{img.stem}.txt")

    DATA_YAML.write_text(
        yaml.safe_dump(
            {
                "path": str(YOLO_DIR),
                "train": "images/train",
                "val": "images/val",
                "names": {i: c for i, c in enumerate(CLASSES)},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    print(f"Prepared {len(train)} train / {len(val)} val images -> {YOLO_DIR}")
    print(f"Wrote {DATA_YAML}")


if __name__ == "__main__":
    main()
