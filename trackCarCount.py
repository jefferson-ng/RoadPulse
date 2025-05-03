import cv2
import json
import os
from ultralytics import YOLO

def list_calibration_files(calib_dir="calibrations"):
    return [f for f in os.listdir(calib_dir) if f.endswith(".json")]

def select_camera(files):
    print("\nAvailable Calibrated Cameras:")
    for i, fname in enumerate(files):
        print(f"{i + 1}. {fname.replace('calibration_', '').replace('.json', '')}")

    try:
        choice = int(input("\nSelect a camera by number: ")) - 1
        if 0 <= choice < len(files):
            return files[choice]
    except ValueError:
        pass

    print("Invalid selection.")
    return None

def load_calibration(filepath):
    with open(filepath) as f:
        return json.load(f)

def run_tracking(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Could not open video stream.")
        return

    model = YOLO("yolo11n.pt")
    fps = cap.get(cv2.CAP_PROP_FPS)
    delay = int(1000 / fps) if fps > 0 else 30

    total_cars_count = 0
    saved_ids = []

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        results = model.track(
            frame,
            tracker="botsort.yaml",
            verbose=False,
            persist=True,
            classes=2  # Car class
        )

        ids = results[0].boxes.id
        ids = ids.tolist() if ids is not None else []

        for obj_id in ids:
            if obj_id not in saved_ids:
                saved_ids.append(obj_id)
                total_cars_count += 1

        annotated_frame = results[0].plot()
        cv2.putText(
            annotated_frame,
            f'Total Cars Count: {total_cars_count}',
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("YOLO Inference", annotated_frame)
        if cv2.waitKey(delay) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

def main():
    calib_dir = "calibrations"
    files = list_calibration_files(calib_dir)

    if not files:
        print("No calibration files found.")
        return

    selected_file = select_camera(files)
    if not selected_file:
        return

    calib = load_calibration(os.path.join(calib_dir, selected_file))
    run_tracking(calib["video_path"])