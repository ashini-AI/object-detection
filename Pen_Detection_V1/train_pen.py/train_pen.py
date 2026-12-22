
from ultralytics import YOLO

# Load pretrained YOLO26 nano model
model = YOLO("yolo26n.pt")

# Train on our custom pen dataset
results = model.train(
    data="Pen_Detection_V1/data.yaml",
    epochs=50,
    imgsz=640,
    batch=4,
    name="pen_detector"
)

print("Pen model training completed!")

