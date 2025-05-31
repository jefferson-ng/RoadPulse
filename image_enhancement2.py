import cv2
import numpy as np
from ultralytics import YOLO
import yt_dlp
import torch

def clahe_enhancement(image, clip_limit=2.5, grid_size=(8, 8)):
    """Adaptive contrast enhancement using CLAHE in LAB color space"""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    enhanced_l = clahe.apply(l_channel)
    enhanced_lab = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

def gamma_correction(image, gamma=1.2):
    """Gamma correction for brightness adjustment"""
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255
                      for i in range(256)]).astype("uint8")
    return cv2.LUT(image, table)

def fast_denoising(image, strength=7, color_strength=7):
    """Real-time denoising with edge preservation"""
    return cv2.fastNlMeansDenoisingColored(
        src=image,
        dst=None,
        h=strength,
        hColor=color_strength,
        templateWindowSize=7,
        searchWindowSize=21
    )

def adaptive_pipeline(image, brightness_threshold=40):
    """
    Adaptive preprocessing pipeline:
    - Uses CLAHE for low light, gamma correction otherwise.
    - Denoising is always applied first.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean_brightness = np.mean(gray)

    denoised = fast_denoising(image)

    if mean_brightness < brightness_threshold:
        enhanced = clahe_enhancement(denoised, clip_limit=3.0)
    else:
        gamma = 1.0 + (50 - mean_brightness) / 100  # Tuned auto-gamma
        gamma = np.clip(gamma, 0.8, 1.5)
        enhanced = gamma_correction(denoised, gamma)

    return enhanced

if __name__ == "__main__":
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
        print("Error opening video stream.")
        exit()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model_raw = YOLO("yolo12l.pt")       # Model for raw frames
    model_enhanced = YOLO("yolo12l.pt")  # Model for enhanced frames

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        enhanced_image = adaptive_pipeline(frame)

        results_raw = model_raw.track(
            frame,
            tracker="botsort.yaml",
            verbose=False,
            persist=True,
            classes=[2, 7]
        )
        results_enhanced = model_enhanced.track(
            enhanced_image,
            tracker="botsort.yaml",
            verbose=False,
            persist=True,
            classes=[2, 7]
        )

        frame_raw = results_raw[0].plot()
        frame_enhanced = results_enhanced[0].plot()

        cv2.imshow("YOLOv12 - Raw Input", frame_raw)
        cv2.imshow("YOLOv12 - Enhanced Input", frame_enhanced)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
