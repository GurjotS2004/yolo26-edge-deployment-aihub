from ultralytics import YOLO
from pathlib import Path


def main():
    model_path = Path("models/yolo26n.pt")
    image_path = Path("data/sample/bus.jpg")

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    model = YOLO(str(model_path))

    results = model.predict(
        source=str(image_path),
        imgsz=640,
        save=True,
        project="outputs",
        name="pytorch_fp32"
    )

    print("PyTorch FP32 prediction completed.")
    print(results)


if __name__ == "__main__":
    main()

