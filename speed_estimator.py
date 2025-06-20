from vehicle_tracking import VehicleTracker
import json
import cv2
import os
import numpy as np
from collections import deque
import statistics

class SpeedEstimator:
    """ This class measures the speed of a moving object within the given Region of interest. """

    def __init__(self, camera_name):
        """
        Initializes the SpeedEstimator with camera_name and gets all other needed informations.
        
        Parameters:
            camera_name: The name of the camera to use for speed estimation.
        """
        self.cameras_dir = "cameras"
        self.vehicleTracker = VehicleTracker()
        self.lane_width = 3.66
        self.camera_name = camera_name

        # Load camera data once during initialization
        lane_file = os.path.join(self.cameras_dir, f"{camera_name}_data.json")
        with open(lane_file, "r") as f:
            data = json.load(f)
        self.lane_polygons = data["lanes"]
        self.video_path = data["video_path"]
        self.roi = data["roi"]

        # Calculate num_lanes and total_width
        self.num_lanes = len(self.lane_polygons)
        self.total_width = self.num_lanes * self.lane_width

        # Prepare world points and homography for the ROI
        self.world_points = np.array([
            [0, 0], 
            [self.total_width, 0], 
            [self.total_width, 102], 
            [0, 102]
        ], dtype=np.float32)

        self.homography, _ = cv2.findHomography(
            np.array(self.roi, dtype=np.float32), self.world_points
        )

        # History-Objekte als Attribute
        self.position_history = {}
        self.speed_history = {}
        self.frame_num = 0

    def reset_history(self):
        """ Resets the position and speed history. """
        self.position_history = {}
        self.speed_history = {}
        self.frame_num = 0

    def get_lane_for_point(self, point):
        """  Determines the lane index for a given point. """
        for idx, poly in enumerate(self.lane_polygons):
            poly_np = np.array(poly, dtype=np.int32)
            if cv2.pointPolygonTest(poly_np, point, False) >= 0:
                return idx
        return None

    def is_in_roi(self, point):
        """ Checks if a point is within the defined ROI. """
        roi_np = np.array(self.roi, dtype=np.int32)
        return cv2.pointPolygonTest(roi_np, point, False) >= 0

    def draw_detections(self, frame, detections):
        """ Draws bounding boxes and labels on the frame for detected vehicles. """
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
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return frame

    def pixel_to_world(self, pt):
        """ Converts a pixel coordinate to a world coordinate using the homography matrix. """
        px = np.array([[pt[0], pt[1], 1]], dtype=np.float32).T
        wx = self.homography @ px
        wx = wx / wx[2]
        return wx[0:2].flatten()
    
    def run_speed_estimation_on_video(self, history_interval=10):
        """ Runs the speed estimation on the entire video stream. """
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print("Stream could not be opened.")
            return
        w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
        delay = int(1000 / fps)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print('Stream ended.') 
                break

            results = self.vehicleTracker.track_vehicles_in_frame(frame)
            current_ids = set()
            for det in results['current_detections']:
                x1, y1, x2, y2 = det['bbox']
                bottom_center = ((x1 + x2) // 2, y2)

                lane_idx = self.get_lane_for_point(bottom_center)
                det['lane_index'] = lane_idx
                world_center = self.pixel_to_world(bottom_center)
                det['world_center'] = world_center
                track_id = det.get('id', None)
                current_ids.add(track_id)

                if self.is_in_roi(bottom_center):
                    if track_id is not None:
                        history = self.position_history.setdefault(track_id, deque(maxlen=history_interval + 1))
                        history.append((world_center, self.frame_num))

                        if len(history) > 1:
                            old_pos, old_frame = history[0]
                            dt = (self.frame_num - old_frame) / fps
                            if dt > 0:
                                dx = world_center[0] - old_pos[0]
                                dy = world_center[1] - old_pos[1]
                                dist = np.sqrt(dx**2 + dy**2)
                                speed = dist / dt
                                speed_kmh = speed * 3.6
                                speeds = self.speed_history.setdefault(track_id, deque(maxlen=history_interval))
                                speeds.append(speed_kmh)

                                if len(speeds) > 4:
                                    det['speed_kmh'] = statistics.median(speeds)
                                else:
                                    det['speed_kmh'] = None    
                            else:
                                det['speed_kmh'] = None
                        else:
                            det['speed_kmh'] = None
                else:
                    det['speed_kmh'] = None

            # Nur aktuelle IDs behalten
            self.position_history = {tid: v for tid, v in self.position_history.items() if tid in current_ids}
            self.speed_history = {tid: v for tid, v in self.speed_history.items() if tid in current_ids}

            vis_frame = frame.copy()
            vis_frame = self.draw_detections(vis_frame, results['current_detections'])
            cv2.imshow("Lane & Detection Visualization", vis_frame)

            if cv2.waitKey(delay) & 0xFF == ord("q"):
                break

            self.frame_num += 1

        cap.release()
        cv2.destroyAllWindows()
        
    def estimate_speed(self, results, history_interval=10, fps=30):
        """
        Estimates speed for a single frame based on the detection results.

        Parameters:
            results: detection results (must contain 'current_detections'), result of VehicleTracker.track_vehicles_in_frame
            history_interval: how many frames back to compare
            fps: frames per second for dt

        Returns:
            List of Tuples(id, speed_kmh) for vehicles where speed could be reliably estimated.
            Empty list if vehicle speed was not reliably estimated.(History too short, no detections in ROI, etc.)
        """
        output = []
        current_ids = set()
        for det in results['current_detections']:
            x1, y1, x2, y2 = det['bbox']
            bottom_center = ((x1 + x2) // 2, y2)
            lane_idx = self.get_lane_for_point(bottom_center)
            det['lane_index'] = lane_idx
            world_center = self.pixel_to_world(bottom_center)
            det['world_center'] = world_center
            track_id = det.get('id', None)
            current_ids.add(track_id)

            if self.is_in_roi(bottom_center):
                if track_id is not None:
                    history = self.position_history.setdefault(track_id, deque(maxlen=history_interval + 1))
                    history.append((world_center, self.frame_num))

                    if len(history) > 1:
                        old_pos, old_frame = history[0]
                        dt = (self.frame_num - old_frame) / fps
                        if dt > 0:
                            dx = world_center[0] - old_pos[0]
                            dy = world_center[1] - old_pos[1]
                            dist = np.sqrt(dx**2 + dy**2)
                            speed = dist / dt
                            speed_kmh = speed * 3.6
                            speeds = self.speed_history.setdefault(track_id, deque(maxlen=history_interval))
                            speeds.append(speed_kmh)

                            if len(speeds) > 4:
                                median_speed = statistics.median(speeds)
                                output.append((track_id, median_speed))
                        # Sonst: kein gültiger speed
        # Remove history for cars not present anymore (optional in single-frame mode)
        self.position_history = {tid: v for tid, v in self.position_history.items() if tid in current_ids}
        self.speed_history = {tid: v for tid, v in self.speed_history.items() if tid in current_ids}
        self.frame_num += 1
        return output

