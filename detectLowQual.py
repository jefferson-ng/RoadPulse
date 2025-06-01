import cv2
import numpy as np
import yt_dlp
from ultralytics import YOLO

### --- QUALITY CHECK FUNCTIONS --- ###


def is_blurry(frame, threshold=100.0):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return lap_var < threshold, lap_var


def is_too_dark_or_bright(frame, dark_thresh=60, bright_thresh=200):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean_intensity = np.mean(gray)
    return mean_intensity < dark_thresh or mean_intensity > bright_thresh, mean_intensity


def is_noisy(frame, threshold=25):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    noise = cv2.Laplacian(gray, cv2.CV_64F).var()
    return noise > threshold, noise  # higher usually means more noise


def is_low_resolution(frame, min_width=640, min_height=480):
    h, w = frame.shape[:2]
    return w < min_width or h < min_height, (w, h)

### --- PREPROCESSING FIX FUNCTIONS --- ###


# Not used at the moment, worse Results than Gaussian Sharpening / lightweight
def sharpen_image(frame):
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    return cv2.filter2D(frame, -1, kernel)


def sharpen_image_gaussian(frame):  # heavyweight sharpening
    blurred = cv2.GaussianBlur(frame, (0, 0), sigmaX=3)
    sharpened = cv2.addWeighted(frame, 2.00, blurred, -1.0, 0)
    return sharpened


def denoise_frame(frame):
    return cv2.fastNlMeansDenoisingColored(frame, None, 10, 10, 7, 21)


# lightweight brightness adjustment
def adjust_brightness_contrast(frame, brightness=30, contrast=30):
    return cv2.convertScaleAbs(frame, alpha=1 + contrast/100, beta=brightness)


def apply_clahe(frame):  # Heavyweight brightness adjustment
    """
    Enhances the brightness and contrast of an image using the 
    CLACHE ( Contrast Limited Adaptive Histogram Equalization) Algorithm
    """

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def upscale_image(frame, scale=2):  # lightweight
    return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

### --- MASTER FUNCTION: Check & Fix --- ###


def check_and_fix_quality(frame, verbose=False):
    blurry, blur_val = is_blurry(frame)
    lighting_problem, brightness_val = is_too_dark_or_bright(frame)
    noisy, noise_val = is_noisy(frame)
    low_res, (w, h) = is_low_resolution(frame)

    # Apply fixes
    if blurry:
        if verbose:
            print("Image is blurry.")
        # frame = sharpen_image(frame)
        frame = sharpen_image_gaussian(frame)
    if lighting_problem:
        if verbose:
            print("Lighting problem detected.")
        frame = apply_clahe(frame)
    if noisy:
        if verbose:
            print("Image is noisy.")
        # frame = denoise_frame(frame)
    if low_res:
        if verbose:
            print("Image is low resolution.")
        frame = upscale_image(frame, scale=2)

    return frame


# This function uses yt-dlp to get the direct stream URL of a YouTube video as an
def get_youtube_stream_url(url):
    ydl_opts = {
        'quiet': True,  # No console Output
        'skip_download': True,  # No need to download the video
        'format': 'best[ext=mp4]/best',  # mp4 is prefered
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        return info['url']


def main():
    # Load video
    # If you need to use a smaller model, use "yolo11m.pt" or even "yolo11s.pt"
    model1 = YOLO("yolo11s.pt")
    # If you need to use a smaller model, use "yolo11m.pt" or even "yolo11s.pt"
    model2 = YOLO("yolo11s.pt")
    # Used a Video, Livestream from Youtube also possible
    youtube_url = 'https://www.youtube.com/watch?v=KBsqQez-O4w&t=11s'
    stream_url = get_youtube_stream_url(youtube_url)
    cap = cv2.VideoCapture(stream_url)  # Get exact stream URL
    if not cap.isOpened():
        print("[ERROR] Could not open video.")
        return
    # Calculate the delay between frames in milliseconds
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps > 0:
        delay = int(1000 / fps)
    else:
        delay = 30  # Default to 30

    # Process each frame
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        fixed_frame = check_and_fix_quality(frame)
        original_results = model1.track(
            frame, tracker="botsort.yaml", verbose=False, persist=True, classes=2)
        better_frame = model2.track(
            fixed_frame, tracker="botsort.yaml", verbose=False, persist=True, classes=2)
        original_frame = original_results[0].plot()
        better_frame = better_frame[0].plot()
        cv2.imwrite("OriginalFrame.jpg", original_frame)
        cv2.imwrite("FixedFrame.jpg", better_frame)
        if cv2.waitKey(delay) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
