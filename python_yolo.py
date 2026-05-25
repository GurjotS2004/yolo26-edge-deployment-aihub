from ultralytics import YOLO

model = YOLO("yolo26n.pt")

results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    save=True
)

print("YOLO26 prediction completed.")

