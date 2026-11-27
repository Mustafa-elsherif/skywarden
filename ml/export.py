"""Export the fine-tuned model to ONNX for the browser and the API.

Static input shape and a conservative opset keep the graph compatible with
ONNX Runtime Web (WASM) and ONNX Runtime in the FastAPI service. NMS is left
out of the graph and applied in the runtime so the same post-processing is
shared by the web and the API.
"""
import shutil
from pathlib import Path

from ultralytics import YOLO

from config import IMGSZ, MODELS_DIR, ROOT

OPSET = 12


def main() -> None:
    model = YOLO(str(MODELS_DIR / "skywarden.pt"))
    out = model.export(format="onnx", imgsz=IMGSZ, opset=OPSET, simplify=True, dynamic=False)
    onnx_path = Path(out)

    dest = MODELS_DIR / "skywarden.onnx"
    if onnx_path.resolve() != dest.resolve():
        shutil.copy2(onnx_path, dest)

    # Serve the same artifact to the browser as a static asset.
    web_models = ROOT / "web" / "public" / "models"
    web_models.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dest, web_models / "skywarden.onnx")

    print(f"Exported ONNX ({onnx_path.stat().st_size / 1e6:.1f} MB)")
    print(f" -> {dest}")
    print(f" -> {web_models / 'skywarden.onnx'}")


if __name__ == "__main__":
    main()
