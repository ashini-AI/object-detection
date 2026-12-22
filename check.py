from ultralytics import YOLO

model = YOLO("yolo26n.pt")
model.train(
    data="Pen_Detection_V1/data.yaml",
    epochs=80,
    imgsz=416,      # smaller images use less memory
    batch=4,
    workers=0,      # avoids multiprocessing problems on Windows
    device="cpu",
    patience=20,
)