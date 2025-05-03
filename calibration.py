# calibration.py

import cv2
import json
import os

def get_user_input():
    camera_name = input("Enter a name for this camera setup: ").strip().replace(" ", "_")
    video_path = input("Enter path to video or RTSP stream for calibration: ").strip()
    return camera_name, video_path

def load_first_frame(video_path):
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        print("Could not read video or stream.")
        return None
    return frame

def collect_calibration_points(frame):
    points = []

    def click_event(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
            if len(points) == 2:
                cv2.line(frame, points[0], points[1], (0, 255, 0), 2)
            cv2.imshow("Calibration", frame)

    print("Click two points that represent a known distance (e.g., 3.5 meters).")
    cv2.imshow("Calibration", frame)
    cv2.setMouseCallback("Calibration", click_event)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return points

def calculate_scale(points):
    if len(points) != 2:
        print("You must click exactly two points.")
        return None

    dx = points[1][0] - points[0][0]
    dy = points[1][1] - points[0][1]
    pixel_dist = (dx**2 + dy**2)**0.5

    real_dist = float(input("Enter real-world distance in meters: "))
    return real_dist / pixel_dist

def save_calibration(camera_name, video_path, scale):
    os.makedirs("calibrations", exist_ok=True)
    filename = f"calibrations/calibration_{camera_name}.json"
    data = {
        "camera_name": camera_name,
        "video_path": video_path,
        "pixel_to_meter": scale
    }
    with open(filename, "w") as f:
        json.dump(data, f, indent=4)
    print(f"Calibration saved to {filename}")

def main():
    camera_name, video_path = get_user_input()
    frame = load_first_frame(video_path)
    if frame is None:
        return

    points = collect_calibration_points(frame)
    scale = calculate_scale(points)
    if scale is not None:
        save_calibration(camera_name, video_path, scale)

# For terminal use or when imported from main.py
