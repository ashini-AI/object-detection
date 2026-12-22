
from ultralytics import YOLO

# Load pretrained YOLO26 model
model = YOLO("yolo26n.pt")

# Train the biscuit detection model
model.train(
    data="DarkFantasy_Detection_V2/data.yaml",
    epochs=50,
    imgsz=640,
    batch=4,
    name="darkfantasy_detector"
)

print("Dark Fantasy detection training completed!")
