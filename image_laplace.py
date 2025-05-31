import cv2
from PIL import Image
import torch
import yt_dlp
import numpy as np
from ultralytics import YOLO

def enhance_image(image, alpha=1.8):  # alpha = Verstärkungsfaktor für Details
    # Konvertierung und Normalisierung
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # Gauß-Pyramide (4 Ebenen)
    G = image.copy()
    gp = [G]
    for _ in range(3):
        G = cv2.pyrDown(G)
        gp.append(G)

    # Laplace-Pyramide
    lp = [gp[-1]]  # Basisebene (grob)
    for i in range(3, 0, -1):
        GE = cv2.pyrUp(gp[i])
        GE = cv2.resize(GE, gp[i-1].shape[:2][::-1])  # Größenanpassung
        L = gp[i-1] - GE
        lp.append(L)  # Detail-Ebenen

    # Rekonstruktion mit Verstärkung der Details
    enhanced = lp[0]  # Beginne mit Basisebene
    for i in range(1, len(lp)):
        enhanced = cv2.pyrUp(enhanced)
        enhanced = cv2.resize(enhanced, lp[i].shape[:2][::-1])
        enhanced += alpha * lp[i]  # WICHTIG: Verstärkung der Details

    # Begrenzung und Rückkonvertierung
    enhanced = np.clip(enhanced, 0, 1)
    enhanced = (enhanced * 255).astype(np.uint8)
    return cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR)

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
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()