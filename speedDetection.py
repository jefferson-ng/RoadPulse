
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
    video_writer = cv2.VideoWriter("speed_management.avi", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    speedestimator = solutions.SpeedEstimator(
        show=True,
        model="yolo11n.pt",  # Adjust path if needed
        meter_per_pixel=pixel_to_meter,
        fps=fps,
        verbose=False,
        tracker="botsort.yaml",
        classes=[0, 2],
    )

    delay = int(1000 / fps)

    while cap.isOpened():
        success, im0 = cap.read()
        if not success:
            print("Video frame is empty or processing is complete.")
            break

        results = speedestimator(im0)
        video_writer.write(results.plot_im)

        if cv2.waitKey(delay) & 0xFF == ord("q"):
            break

    cap.release()
    video_writer.release()
    cv2.destroyAllWindows()

def main():
    calib_dir = "calibrations"
    files = list_calibration_files(calib_dir)

    if not files:
        print("No calibration files found.")
        return

    selected_filename = select_camera(files)
    if not selected_filename:
        return

    calib = load_calibration(os.path.join(calib_dir, selected_filename))
    run_speed_estimation(calib["video_path"], calib["pixel_to_meter"])