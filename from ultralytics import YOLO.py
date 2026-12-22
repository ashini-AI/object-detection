from ultralytics import YOLO
import cv2

model = YOLO("yolo26n.pt")

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("Camera not detected!")
    exit()

print("Detection is running. Press Q to stop.")

while True:
    success, frame = camera.read()
    if not success:
        print("Cannot read camera!")
        break

    results = model.predict(frame, conf=0.4, verbose=False)
    annotated = results[0].plot()
    cv2.imshow("YOLO26n Detection", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
