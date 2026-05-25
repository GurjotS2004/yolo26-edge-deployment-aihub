from ultralytics import YOLO
from pathlib import Path
import shutil


def main():
    model_path = Path("models/yolo26n.pt")

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = YOLO(str(model_path))

    exported_path = model.export(
        format="coreml",
        int8=True,
        imgsz=640
    )

    exported_path = Path(exported_path)
    target_path = Path("models/yolo26n_int8.mlpackage")

    if target_path.exists():
        shutil.rmtree(target_path)

    if exported_path.exists():
        shutil.move(str(exported_path), str(target_path))

    print(f"CoreML INT8/compressed export completed: {target_path}")


if __name__ == "__main__":
    main()

