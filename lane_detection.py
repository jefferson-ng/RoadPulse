import cv2
import json
import numpy as np
import os
from ultralytics import YOLO

class LaneDetector:
    """A class to detect/annotate lanes and give the user the option to choose which ones to use."""

    def __init__(self):
        # Self trained model
        self.model = YOLO('models/lane_model_v2.pt')

    def get_frame(self, video_path):
        """ 
        Read the first frame of the given video stream.
        Returns the frame, or None if loading fails.
        """
        cap = cv2.VideoCapture(video_path)
        ret, frame = cap.read()
        if not ret:
            print('Stream could not be opened')
            return None
        return frame
    
    def annotate_lanes(self, camera_name, video_path):
        """
        Detects and annotates lanes using a self-trained model.
        Displays the detected lanes on the frame and allows the user to select which ones to save.
        After selection, the user can draw an ROI (4 points), which is also saved in JSON.
        Also saves frame_shape and each selected lane as a list of [x, y] points (OpenCV format).
        """
        frame = self.get_frame(video_path)
        if frame is None:
            return
        
        # Detect lanes
        results = self.model(frame, verbose=False)

        # Extract lanes (polygons) from results of the model
        polygons = []
        if results and results[0].masks and results[0].masks.xy is not None:
            polygons = [poly.astype(np.int32) for poly in results[0].masks.xy]
        
        selected = [False] * len(polygons)
        window_name = 'Select Lanes (Click to Toggle, ESC to finish)'

        # Mouse click handler for lane selection
        def click_event(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                for i, poly in enumerate(polygons):
                    if cv2.pointPolygonTest(poly, (x, y), False) >= 0:
                        selected[i] = not selected[i]

        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, click_event)

        # Show selected lanes and allow user to select them
        while True:
            display = frame.copy()
            for i, poly in enumerate(polygons):
                color = (0, 255, 0)
                if selected[i]:
                    cv2.fillPoly(display, [poly], color)
                else:
                    cv2.polylines(display, [poly], isClosed=True, color=color, thickness=2)
            cv2.imshow(window_name, display)
            key = cv2.waitKey(20) & 0xFF
            if key == 27:
                break
        cv2.destroyAllWindows()

        # Let user define ROI after lanes have been selected
        roi_points = []
        roi_window = "Draw ROI (4 clicks)"
        roi_frame = frame.copy()
        def roi_click(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and len(roi_points) < 4:
                roi_points.append([int(x), int(y)])

        cv2.namedWindow(roi_window)
        cv2.setMouseCallback(roi_window, roi_click)
        while len(roi_points) < 4:
            temp = roi_frame.copy()
            # Draw lines and circles for feedback
            for idx, pt in enumerate(roi_points):
                cv2.circle(temp, tuple(pt), 5, (0,0,255), -1)
                if idx > 0:
                    cv2.line(temp, tuple(roi_points[idx-1]), tuple(pt), (255,0,0), 2)
            # Optionally close the ROI for visualization
            if len(roi_points) == 4:
                cv2.line(temp, tuple(roi_points[3]), tuple(roi_points[0]), (255,0,0), 2)
            cv2.imshow(roi_window, temp)
            if cv2.waitKey(20) & 0xFF == 27:
                break
        cv2.destroyWindow(roi_window)

        if len(roi_points) != 4:
            print("ROI was not properly selected.")
            return

        # Save selected Polygons and ROI (each lane as a list of [x, y] points)
        saved_lanes = []
        for i, sel in enumerate(selected):
            if sel:
                saved_lanes.append(polygons[i].tolist())

        frame_shape = [frame.shape[0], frame.shape[1]]  # [height, width]

        os.makedirs("cameras", exist_ok=True)
        output_path = f"cameras/{os.path.basename(camera_name)}_data.json"
        output_data = {
            "camera_name": camera_name,
            "video_path": video_path,
            "roi": roi_points,
            "method": "automatic",
            "frame_shape": frame_shape,
            "lanes": saved_lanes,
        }
        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2)
        print(f"Saved {len(saved_lanes)} lanes, ROI and frame_shape to {output_path}")


