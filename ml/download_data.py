"""Download the public drone-detection dataset used for fine-tuning.

Source: kc34251/Drone-Detection on the Hugging Face Hub (public, no login).
It is the well-known single-class ("drone") YOLO dataset: ~1,359 images with
matching YOLO .txt labels. We pull a local snapshot into ml/data/raw.
"""
from pathlib import Path
from huggingface_hub import snapshot_download

RAW = Path(__file__).resolve().parent / "data" / "raw"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id="kc34251/Drone-Detection",
        repo_type="dataset",
        local_dir=str(RAW),
        allow_patterns=["drone_dataset_yolo/**", "README*"],
    )
    print("Downloaded to:", path)


if __name__ == "__main__":
    main()
