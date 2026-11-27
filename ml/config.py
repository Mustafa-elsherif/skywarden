"""Shared configuration for the training / export / evaluation pipeline.

A single source of truth keeps the fine-tuned model, the exported ONNX graph,
the backend and the browser runtime in agreement about input size and classes.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Input resolution (multiple of 32). Used for training, export and inference.
IMGSZ = 512

# Detection classes produced by the model.
CLASSES = ["drone"]

# Paths
RAW_DIR = ROOT / "ml" / "data" / "raw" / "drone_dataset_yolo" / "dataset_txt"
YOLO_DIR = ROOT / "ml" / "data" / "yolo"
DATA_YAML = YOLO_DIR / "drone.yaml"
RUNS_DIR = ROOT / "ml" / "runs"
MODELS_DIR = ROOT / "models"

# Split
VAL_FRACTION = 0.15
SEED = 42
