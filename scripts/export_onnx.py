from ultralytics import YOLO
from pathlib import Path
import shutil


def main():
    model_path = Path("models/yolo26n.pt")

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = YOLO(str(model_path))

    exported_path = model.export(
        format="onnx",
        imgsz=640,
        opset=21
    )

    exported_path = Path(exported_path)
    target_path = Path("models/yolo26n.onnx")

    if exported_path.exists():
        shutil.move(str(exported_path), str(target_path))

    print(f"ONNX export completed: {target_path}")


if __name__ == "__main__":
    main()

