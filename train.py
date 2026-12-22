from ultralytics import YOLO

model = YOLO(r"C:\Users\Admin\Documents\cv\runs\detect\darkfantasy_detector\weights\best.pt")
print(model.names)   # should show dark_fantasy

for r in model.predict(source=0, conf=0.5, show=True, stream=True):
    pass