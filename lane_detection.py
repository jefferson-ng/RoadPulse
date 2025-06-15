import cv2
import json
import numpy as np
import os
from ultralytics import YOLO

class LaneDetector:
    """A class to detect/annotate lanes and give the user the option to choose which ones to use"""

    def __init__(self):
        # Self trained model
        self.model = YOLO('models/lane_model_v1.pt')

    def get_frame(self, video_path):
        """ 
        Read the first frame of the given video stream.

        Args:
            video_path: Video path / Stream URL of wanted video

        Returns: 
            frame: First frame of video or None when no stream is found     
        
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
        Selected lanes are then saved in JSON format.

        Args:
            camera_name: Name of video stream given by user, needed for saving and later getting the data
            video_path: Video path / Stream URL of wanted video
        
        Returns:
            None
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
        window_name = 'Select Lanes(Click to Toggle, ESC to finish)'

        # Handle Mousclick
        def click_event(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                for i, poly in enumerate(polygons):
                    if cv2.pointPolygonTest(poly, (x, y), False) >= 0:
                        selected[i] = not selected[i]

        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, click_event)

        # Show selected lanes and allow user to select them
        # Selected lanes are filled; unselected lanes are outlined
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

        # Save selected Polygons
        saved_lanes = [polygons[i].tolist() for i, sel in enumerate(selected) if sel]
        os.makedirs("cameras", exist_ok=True)
        output_path = f"cameras/{os.path.basename(camera_name)}_data.json"
        output_data = {
            "camera_name": camera_name,
            "video_path": video_path,
            "lanes": saved_lanes
        }
        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2)
        print(f"Saved {len(saved_lanes)} lanes to {output_path}")
            