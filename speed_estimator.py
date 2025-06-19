from vehicle_tracking import VehicleTracker
import json
import cv2
import os
import numpy as np
from collections import deque
import statistics


class SpeedEstimator:
    """ This class measures the speed of a moving object within the given Region of interest. """

    def __init__(self):
        self.cameras_dir = "cameras"
        self.vehicleTracker = VehicleTracker()
        # Fixed Lane width
        self.lane_width = 3.66

    def load_lane_polygons(self, camera_name):
        """ 
        This method extracts lane measurements from the saved JSON file

        Parameters:
            camera_name: Name of the camera given by user

        Returns:
            Lane data    
        """
        lane_file = os.path.join(self.cameras_dir, f"{camera_name}_data.json")
        with open(lane_file, "r") as f:
            data = json.load(f)
        return data["lanes"]

    def get_lane_for_point(self, point, polygons):
        """
        This method finds the lane polygon, in which the detected object is located

        Parameters:
            point: Coordinate of detected Object
            polygons: Lane polygons

        Returns:
            Id of one of the lanes or None      

        """
        for idx, poly in enumerate(polygons):
            poly_np = np.array(poly, dtype=np.int32)
            if cv2.pointPolygonTest(poly_np, point, False) >= 0:
                return idx
        return None

    def is_in_roi(self, point, roi_polygon):
        """
        This method checks if point is inside the region of interest.

        Parameters:
            point: Coordinate of detected Object
            roi_polygon: Points of the Region of interest

        Returns:
            True or False

        """
        roi_np = np.array(roi_polygon, dtype=np.int32)
        return cv2.pointPolygonTest(roi_np, point, False) >= 0

    def draw_detections(self, frame, detections):
        """ 
        This method draws the detection boxes and wanted values into the frame 

        Args:
            frame: The frame as an np.array
            detections: Result from the Detection Model

        Returns:
            Annotated Frame    
        """
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            class_name = det['type']
            lane_idx = det.get('lane_index')
            color = (0, 255, 0)
            label = f"{class_name} | Lane: {lane_idx}"
            speed = det.get('speed_kmh', None)
            if speed is not None:
                label += f" | {speed:.1f} km/h"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return frame

    def run_speed_estimation(self, camera_name, video_path, roi, history_interval=10):
        """
        This method is the key part to measure the speed, by mapping the image points to real world map
        and then using the coordinates and displacement of each detection to Calculate Speed

        Parameters:
            camera_name: Name of the camera, given by the user
            video_path: Video/Stream Path
            roi: list/array of 4 points
            history_interval: int, how many frames back to compare for speed
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("Stream could not be opened.")
            return
        w, h, fps = (int(cap.get(x)) for x in (
            cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))

        # o get right video speed
        delay = int(1000 / fps)

        lane_polygons = self.load_lane_polygons(camera_name)
        num_lanes = len(lane_polygons)
        total_width = num_lanes * self.lane_width

        # Mapping image points to real world map
        world_points = np.array([
            [0, 0],
            [total_width, 0],
            [total_width, 10],
            [0, 10]
        ], dtype=np.float32)
        H, _ = cv2.findHomography(
            np.array(roi, dtype=np.float32), world_points)

        # Method to convert point to real world map
        def pixel_to_world(pt, H):
            px = np.array([[pt[0], pt[1], 1]], dtype=np.float32).T
            wx = H @ px
            wx = wx / wx[2]
            return wx[0:2].flatten()

        position_history = {}   # Saves positions of tracked Objects
        speed_history = {}      # Saves speed of tracked Objects
        frame_num = 0

        # Speed Calculation Loop
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print('Stream ended.')
                break

            # Implemented Tracker class
            results = self.vehicleTracker.track_vehicles_in_frame(frame)
            current_ids = set()
            for det in results['current_detections']:
                center = det['center']
                lane_idx = self.get_lane_for_point(center, lane_polygons)
                det['lane_index'] = lane_idx
                world_center = pixel_to_world(center, H)
                det['world_center'] = world_center
                track_id = det.get('id', None)
                current_ids.add(track_id)

                # Measure Speed if inside ROI
                if self.is_in_roi(center, roi):
                    if track_id is not None:
                        history = position_history.setdefault(
                            track_id, deque(maxlen=history_interval + 1))
                        history.append((world_center, frame_num))

                        if len(history) > 1:
                            old_pos, old_frame = history[0]
                            dt = (frame_num - old_frame) / fps
                            if dt > 0:
                                dx = world_center[0] - old_pos[0]
                                dy = world_center[1] - old_pos[1]
                                dist = np.sqrt(dx**2 + dy**2)
                                speed = dist / dt
                                speed_kmh = speed * 3.6
                                speeds = speed_history.setdefault(
                                    track_id, deque(maxlen=history_interval))
                                speeds.append(speed_kmh)

                                # Prevent Outliers to take greate affect
                                if len(speeds) > 4:
                                    det['speed_kmh'] = statistics.median(
                                        speeds)
                                else:
                                    det['speed_kmh'] = None
                            else:
                                det['speed_kmh'] = None
                        else:
                            det['speed_kmh'] = None
                else:
                    det['speed_kmh'] = None  # Not in ROI

            # Cleanup old IDs
            position_history = {
                tid: v for tid, v in position_history.items() if tid in current_ids}
            speed_history = {tid: v for tid,
                             v in speed_history.items() if tid in current_ids}

            vis_frame = frame.copy()
            vis_frame = self.draw_detections(
                vis_frame, results['current_detections'])
            cv2.imshow("Lane & Detection Visualization", vis_frame)

            if cv2.waitKey(delay) & 0xFF == ord("q"):
                break

            frame_num += 1

        cap.release()
        cv2.destroyAllWindows()
