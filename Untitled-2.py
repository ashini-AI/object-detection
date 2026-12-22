
from IPython.display import display, Javascript
from google.colab.output import eval_js
from google.colab.patches import cv2_imshow
from base64 import b64decode
import cv2
import numpy as np
import PIL.Image
import io
import time

def start_camera():
    js = Javascript("""
    async function startCamera() {
        const video = document.createElement('video');
        const div = document.createElement('div');
        div.appendChild(video);
        document.body.appendChild(div);

        const stream = await navigator.mediaDevices.getUserMedia({
            video: true
        });

        video.srcObject = stream;
        await video.play();

        const canvas = document.createElement('canvas');
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;

        window.cameraVideo = video;
        window.cameraCanvas = canvas;
        window.cameraContext = canvas.getContext('2d');

        return "Camera started!";
    }
    startCamera();
    """)
    return eval_js("startCamera()")

def get_frame():
    js = Javascript("""
    function getFrame() {
        const video = window.cameraVideo;
        const canvas = window.cameraCanvas;
        canvas.getContext('2d').drawImage(video, 0, 0);
        return canvas.toDataURL('image/jpeg');
    }
    getFrame();
    """)
    data = eval_js("getFrame()")
    return cv2.imdecode(
        np.frombuffer(b64decode(data.split(',')[1]), np.uint8),
        cv2.IMREAD_COLOR
    )

print(start_camera())

# Detect continuously
try:
    while True:
        frame = get_frame()

        results = model.predict(
            frame,
            imgsz=640,
            conf=0.4,
            verbose=False
        )

        annotated = results[0].plot()
        cv2_imshow(annotated)
        time.sleep(0.2)

except KeyboardInterrupt:
    print("Detection stopped.")
