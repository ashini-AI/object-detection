
from ultralytics import YOLO

# Load your trained model
model = YOLO("runs/detect/pen_detector/weights/best.pt")

# Enter your actual video filenames
videos = ["pen_video1.mp4", "pen_video2.mp4"]

for video in videos:

    print("Testing:", video)

    model.predict(
        source=video,
        conf=0.25,
        save=True
    )

print("Testing completed!")
