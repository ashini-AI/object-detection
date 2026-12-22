
import cv2
import os
from tkinter import Tk, filedialog

# Open video selection window
root = Tk()
root.withdraw()

videos = filedialog.askopenfilenames(
    title="Select your two pen videos",
    filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")]
)

if not videos:
    print("No videos selected!")
    exit()

# Create output folder
os.makedirs("pen_images", exist_ok=True)

count = 0

for video_path in videos:

    print("Processing:", video_path)

    cap = cv2.VideoCapture(video_path)

    # Check whether video opened successfully
    if not cap.isOpened():
        print("Cannot open video:", video_path)
        continue

    frame_number = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # Extract one image every 30 frames
        if frame_number % 30 == 0:

            filename = f"pen_images/pen_{count}.jpg"

            success = cv2.imwrite(filename, frame)

            if success:
                count += 1

        frame_number += 1

    cap.release()

print("\nImage extraction completed!")
print("Total images extracted:", count)

