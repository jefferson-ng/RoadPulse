import cv2
from PIL import Image
import torch
import yt_dlp
import numpy as np
from ultralytics import YOLO

def enhance_image(frame):
    # Optional: Enhance visibility in low light
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    enhanced = cv2.merge((cl, a, b))
    frame = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    # Resize to YOLO input size
    input_size = 640
    frame_resized = cv2.resize(frame, (input_size, input_size))

    return frame_resized


url = "https://www.youtube.com/watch?v=vZrHl1x2W1c&pp=ygUHaGlnaHdheQ%3D%3D"

ydl_opts = {
    'quiet': True,
    'skip_download': True,
    'format': 'best[ext=mp4]'
}

with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    info = ydl.extract_info(url, download=False)

cap = cv2.VideoCapture(info['url'])
if not cap.isOpened():
    print("Error opening video file.")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model1 = YOLO("yolo12l.pt")  # Load YOLOv12 model (ensure you have the correct path)
model2 = YOLO("yolo12l.pt")  # Load another YOLOv12 model if needed

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("End of video or error reading frame.")
        break
    enhanced_image = enhance_image(frame)

    results1 = model1.track(
            frame,
            tracker="botsort.yaml",
            verbose=False,
            persist=True,
            classes=[2,7]  # Car class
        )
    results2 = model2.track(
            enhanced_image,
            tracker="botsort.yaml",
            verbose=False,
            persist=True,
            classes=[2,7]  # Car class
        )
    
    frame1 = results1[0].plot()
    frame2 = results2[0].plot()
    
    # For YOLOv12 inference (when you add it later):
    # yolo_ready_image = prepare_for_yolo(enhanced_image)
    # results = model(yolo_ready_image)
    
    # Display frames
    cv2.imshow("Original Video Frame", frame1)
    cv2.imshow("Enhanced Video Frame", frame2)
    cv2.imshow("Original Frame", frame)
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()