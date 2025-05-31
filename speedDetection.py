
import cv2
import os
import json
from ultralytics import solutions

def list_calibration_files(calib_dir="calibrations"):
    files = [f for f in os.listdir(calib_dir) if f.endswith(".json")]
    return files

def select_camera(files):
    print("\nAvailable Calibrated Cameras:")
    for i, fname in enumerate(files):
        print(f"{i + 1}. {fname.replace('calibration_', '').replace('.json', '')}")

    try:
        choice = int(input("\nSelect a camera by number: ")) - 1
        if choice < 0 or choice >= len(files):
            print("Invalid selection.")
            return None
        return files[choice]
    except ValueError:
        print("Invalid input.")
        return None

def load_calibration(filepath):
    with open(filepath) as f:
        return json.load(f)

def run_speed_estimation(video_path, pixel_to_meter):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error reading video file.")
        return

    w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
    region = [(0,int(h*0.7)),(w,int(h*0.7)),(w,int(h*0.9)),(0,int(h*0.9))]
    speedestimator = solutions.SpeedEstimator(
        show=False,
        model="yolo12l.pt", 
        meter_per_pixel=pixel_to_meter,
        fps=fps,
        verbose=False,
        tracker="botsort.yaml",
        classes=[2,7],
        region=region,
    )

    delay = int(1000 / fps)

    while cap.isOpened():
        success, im0 = cap.read()
        if not success:
            print("Video frame is empty or processing is complete.")
            break

        results = speedestimator.process(im0)
        cv2.imshow("Speed Estimation", results.plot_im)
        
        if cv2.waitKey(delay) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()    

def main(video_path, pixel_to_meter):
    run_speed_estimation(video_path, pixel_to_meter)