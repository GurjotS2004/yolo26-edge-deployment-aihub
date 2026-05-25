from ultralytics import YOLO
from pathlib import Path


MODELS = {
    "PyTorch FP32": "models/yolo26n.pt",
    "ONNX FP32": "models/yolo26n.onnx",
    "CoreML FP16": "models/yolo26n_fp16.mlpackage",
    "CoreML INT8 Compressed": "models/yolo26n_int8.mlpackage",
}


def run_benchmark():
    image_path = Path("data/sample/bus.jpg")

    if not image_path.exists():
        raise FileNotFoundError(f"Sample image not found: {image_path}")

    for name, model_path in MODELS.items():
        path = Path(model_path)

        if not path.exists():
            print(f"Skipping {name}: file not found at {model_path}")
            continue

        print(f"\nRunning benchmark for: {name}")
        model = YOLO(str(path))

        results = model.predict(
            source=str(image_path),
            imgsz=640,
            save=True,
            project="outputs",
            name=name.lower().replace(" ", "_").replace("/", "_")
        )

        print(f"Completed: {name}")
        print(results)


if __name__ == "__main__":
    run_benchmark()

