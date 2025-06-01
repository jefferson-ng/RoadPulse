import cv2
import json
import numpy as np
import os

# Globals
lanes = [[]]
current_lane = 0
drawing = False

def click_event(event, x, y, flags, param):
    global lanes, current_lane, drawing
    if event == cv2.EVENT_LBUTTONDOWN:
        lanes[current_lane].append((x, y))
        drawing = True
    elif event == cv2.EVENT_RBUTTONDOWN:
        lanes.append([])
        current_lane += 1
        drawing = False

def annotate_lanes(camera_name, video_path):
    global lanes, current_lane, drawing
    lanes = [[]]
    current_lane = 0
    drawing = False

    # Fix for Linux GUI issues
    os.environ["QT_QPA_PLATFORM"] = "xcb"

    # Load image
    stream = cv2.VideoCapture(video_path)
    if not stream.isOpened():
        raise FileNotFoundError(f"Could not open video stream: {video_path}")
    ret, frame = stream.read()
    stream.release()
    if frame is None:
        raise FileNotFoundError(f"Could not read image from {video_path}")

    clone = frame.copy()
    cv2.namedWindow("Lane Annotation Tool")
    cv2.setMouseCallback("Lane Annotation Tool", click_event)

    while True:
        temp = clone.copy()
        for lane in lanes:
            if len(lane) >= 2:
                cv2.polylines(temp, [np.array(lane, dtype=np.int32)], isClosed=False, color=(0, 255, 0), thickness=2)
            for point in lane:
                cv2.circle(temp, point, 5, (0, 0, 255), -1)

        cv2.imshow("Lane Annotation Tool", temp)
        key = cv2.waitKey(1)

        if key == 27:  # ESC
            break
        elif key == ord('z'):  # Undo
            if lanes[current_lane]:
                lanes[current_lane].pop()

    cv2.destroyAllWindows()

    # Save to JSON
    os.makedirs("lane_data", exist_ok=True)
    filename = os.path.splitext(os.path.basename(video_path))[0]
    output_path = os.path.join("lane_data", f"{filename}_lanedata.json")

    lane_data = {
        "camera_name": camera_name,
        "lanes": [[list(p) for p in lane] for lane in lanes if lane]
    }

    with open(output_path, "w") as f:
        json.dump(lane_data, f, indent=2)

    print(f"✅ Lane data saved to: {output_path}")

# Example usage:
# annotate_lanes("Camera_1", "200.png")
