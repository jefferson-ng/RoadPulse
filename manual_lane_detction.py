import cv2
import json
import numpy as np
import os

class ManualLaneDetector:
    """ A class to allow the user to mark lanes themselves """
    
    def __init__(self):
        self.lanes = [[]]
        self.current_lane = 0
        self.drawing = False
        self.roi = []

    def click_event(self, event, x, y, flags, param):
        """ 
        Method to handle left/right mouseclicks 
        
        Args:
            event: Type of event.
            x, y: x and y coodrinates of event on image.
            flags: 
            param: 
        """
        if event == cv2.EVENT_LBUTTONDOWN:
            self.lanes[self.current_lane].append((x, y))
            self.drawing = True
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.lanes.append([])
            self.current_lane += 1
            self.drawing = False

    def annotate(self, camera_name, video_path):
        """ 
        This method annotates takes the first rame of a stream and lets the user annotate the frame 
        
        Args:
            camera_name = Name of camera given by user
            video_path = Link of stream/video of camera
        """
        self.lanes = [[]]
        self.current_lane = 0
        self.drawing = False

        # Get first frame, handle errors
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video stream: {video_path}")
        ret, frame = cap.read()
        cap.release()
        if frame is None:
            raise FileNotFoundError(f"Could not read frame from {video_path}")

        clone = frame.copy()
        cv2.namedWindow("Manual Lane Annotation")
        cv2.setMouseCallback("Manual Lane Annotation", self.click_event)

        # Loop to mark lanes
        while True:
            temp = clone.copy()
            for lane in self.lanes:
                if len(lane) >= 2:
                    cv2.polylines(temp, [np.array(lane, dtype=np.int32)], isClosed=False, color=(0, 255, 0), thickness=2)
                for point in lane:
                    cv2.circle(temp, point, 5, (0, 0, 255), -1)

            cv2.imshow("Manual Lane Annotation", temp)
            key = cv2.waitKey(1)
            if key == 27:  # ESC
                break
            elif key == ord('z') and self.lanes[self.current_lane]:  # Undo last point
                self.lanes[self.current_lane].pop()

        cv2.destroyAllWindows()
        
        # Selection of roi points
        roi_points = []
        roi_window = "Draw ROI (4 clicks)"
        roi_frame = frame.copy()
        
        # Handle click event on image
        def roi_click(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and len(roi_points) < 4:
                roi_points.append([int(x), int(y)])

        cv2.namedWindow(roi_window)
        cv2.setMouseCallback(roi_window, roi_click)
        
        # Loop for roi point selection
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
        
        self.roi = roi_points
    
        self.save(camera_name, video_path)
        

    def save(self, camera_name, video_path):
        os.makedirs("cameras", exist_ok=True)
        output_path = os.path.join("cameras", f"{camera_name}_data.json")
        data = {
            "camera_name": camera_name,
            "video_path": video_path,
            "method": "manual",
            "roi": self.roi,
            "lanes": [[list(p) for p in lane] for lane in self.lanes if lane]
        }

        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
