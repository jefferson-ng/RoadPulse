from vehicle_tracking import VehicleTracker
from heatmap_generator import HeatmapGenerator
import json
import cv2
import os
import numpy as np
from collections import deque
import statistics
import csv
import re
from datetime import datetime, timedelta
import pandas as pd
import matplotlib.pyplot as plt
from plotter import TrafficPlotter

class SpeedEstimator:
    """ Class to estimate vehicle speeds and manage lane data for a specific camera. """
    def __init__(self, camera_name):
        """ 
        Initialize the SpeedEstimator with camera-specific data.
        Args:
            camera_name (str): The name of the camera to use for speed estimation.
        """
        self.cameras_dir = "cameras"
        self.vehicleTracker = VehicleTracker()
        self.lane_width = 3.66
        self.camera_name = camera_name
        lane_file = os.path.join(self.cameras_dir, f"{camera_name}_data.json")
        with open(lane_file, "r") as f:
            data = json.load(f)
        # Anpassung für neue Struktur: lanes als Dict mit "id" und "points"
        self.lane_polygons = []
        self.lane_ids = []
        if isinstance(data["lanes"][0], dict):
            for lane in data["lanes"]:
                self.lane_polygons.append(lane["points"])
                self.lane_ids.append(lane["id"])
        else:
            self.lane_polygons = data["lanes"]
            self.lane_ids = list(range(1, len(self.lane_polygons) + 1))
        self.video_path = data["video_path"]
        self.roi = data["roi"]
        self.roi_length = data["roi_length"]
        self.num_lanes = len(self.lane_polygons)
        self.total_width = self.num_lanes * self.lane_width
        self.heatmap_gen = HeatmapGenerator(self.camera_name, lane_data_dir=self.cameras_dir, decay_factor=0.995)
        self.world_points = np.array([
            [0, 0],
            [self.total_width, 0],
            [self.total_width, self.roi_length],
            [0, self.roi_length]
        ], dtype=np.float32)
        self.homography, _ = cv2.findHomography(
            np.array(self.roi, dtype=np.float32), self.world_points
        )
        self.position_history = {}
        self.speed_history = {}
        self.lane_history = {}
        self.type_history = {}
        self.track_timestamp = {}
        self.frame_num = 0
        self.start_time = None

    def reset_history(self):
        """ Reset the internal histories for a new video run. """
        self.position_history = {}
        self.speed_history = {}
        self.lane_history = {}
        self.type_history = {}
        self.track_timestamp = {}
        self.frame_num = 0
        self.start_time = None

    def get_lane_for_point(self, point):
        """ 
        Determine which lane polygon contains the given point. 
        Args:
            point (tuple): A tuple (x, y) representing the point to check.
        Returns:
            int: Die ID der Lane, oder None falls nicht gefunden.
        """
        for idx, poly in enumerate(self.lane_polygons):
            poly_np = np.array(poly, dtype=np.int32)
            if cv2.pointPolygonTest(poly_np, point, False) >= 0:
                return self.lane_ids[idx]
        return None

    def is_in_roi(self, point):
        """ 
        Check if a point is within the region of interest (ROI). 
        Args:
            point (tuple): A tuple (x, y) representing the point to check.
        Returns:
            bool: True if the point is within the ROI, False otherwise.    
        """
        roi_np = np.array(self.roi, dtype=np.int32)
        return cv2.pointPolygonTest(roi_np, point, False) >= 0

    def draw_detections(self, frame, detections):
        """ 
        Draw bounding boxes and labels for detected vehicles on the frame. 
        Args:
            frame (numpy.ndarray): The image frame to draw on.
            detections (list): A list of detection dictionaries containing 'bbox', 'type', and optional 'lane_index' and 'speed_kmh'.
        """
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            class_name = det['type']
            lane_idx = det.get('lane_index')
            color = (0, 255, 0)
            label = f"{class_name} | Lane: {lane_idx}"
            speed = det.get('speed_kmh', None)
            if speed is not None:
                label += f" | {int(round(speed))} km/h"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return frame

    def pixel_to_world(self, pt):
        """ 
        Convert pixel coordinates to world coordinates using the homography matrix. 
        Args:
            pt (tuple): A tuple (x, y) representing the pixel coordinates.
        Returns:
            numpy.ndarray: A 2D array representing the world coordinates (x, y).
        """
        px = np.array([[pt[0], pt[1], 1]], dtype=np.float32).T
        wx = self.homography @ px
        wx = wx / wx[2]
        return wx[0:2].flatten()

    def update_detection_and_histories(self, det, history_interval, fps):
        """
        Update the detection with lane index and speed, and manage histories.
        Args:
            det (dict): A detection dictionary containing 'bbox', 'id', and 'type'.
            history_interval (int): The number of frames to keep in the speed history.
            fps (int): The frames per second of the video.
        Returns:
            tuple: A tuple containing the lane id and the estimated speed in km/h, or None if not applicable.    
        """
        x1, y1, x2, y2 = det['bbox']
        bottom_center = ((x1 + x2) // 2, y2)
        lane_id = self.get_lane_for_point(bottom_center)
        det['lane_index'] = lane_id
        world_center = self.pixel_to_world(bottom_center)
        det['world_center'] = world_center
        track_id = det.get('id', None)
        vehicle_type = det.get('type', None)
        if track_id is not None:
            if lane_id is not None:
                self.lane_history[track_id] = lane_id
            if vehicle_type is not None:
                self.type_history[track_id] = vehicle_type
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
                            det['speed_kmh'] = int(round(statistics.median(speeds)))
                            if self.start_time is not None:
                                elapsed = timedelta(seconds=(self.frame_num / fps))
                                self.track_timestamp[track_id] = self.start_time + elapsed
                        else:
                            det['speed_kmh'] = None
                    else:
                        det['speed_kmh'] = None
        else:
            det['speed_kmh'] = None
        return lane_id, det.get('speed_kmh')

    def update_heatmap(self, assignments):
        """ 
        Update the heatmap generator with new assignments.
        Args:
            assignments (list): A list of tuples where each tuple contains a bounding box and the corresponding lane index.
        """
        self.heatmap_gen.update_with_assignments(assignments)

    def get_lane_status(self, lane_idx, speeds_per_lane, HEAT_THRESHOLDS, SPEED_THRESHOLDS):
        """ Determine the status of a lane based on heatmap and speed data.
        Args:
            lane_idx (int): Die Lane-ID, nicht der Index im Array!
            speeds_per_lane (dict): A dictionary mapping lane ids to lists of speeds.
            HEAT_THRESHOLDS (list): A list of heatmap thresholds for status determination.
            SPEED_THRESHOLDS (list): A list of speed thresholds for status determination.
        Returns:
            tuple: A tuple containing the status string, color for visualization, and average speed.
        """
        if lane_idx not in self.lane_ids:
            return "Free", (0, 200, 0), 0
        idx = self.lane_ids.index(lane_idx)
        mask = self.heatmap_gen.lane_masks[idx]
        heatmap = self.heatmap_gen.lane_heatmaps[idx]
        values = heatmap[mask == 1]
        mean_heat = np.mean(values) if values.size > 0 else 0
        speeds = speeds_per_lane[lane_idx]
        avg_speed = np.mean(speeds) if speeds else 0
        if len(speeds) == 0 and mean_heat < HEAT_THRESHOLDS[0]:
            status = "Free"
            color = (0,200,0)
        elif mean_heat < HEAT_THRESHOLDS[0] and avg_speed > SPEED_THRESHOLDS[1]:
            status = "Free"
            color = (0,200,0)
        elif mean_heat < HEAT_THRESHOLDS[1] and avg_speed > SPEED_THRESHOLDS[0]:
            status = "Medium"
            color = (0,180,255)
        else:
            status = "Congested"
            color = (0,0,255)
        return status, color, avg_speed

    def run_speed_estimation_on_video(self, history_interval=10):
        """
        Run the speed estimation on the video stream for the specified camera.
        Args:
            history_interval (int): The number of frames to keep in the speed history.
        """
        HEAT_THRESHOLDS = [50, 100]
        SPEED_THRESHOLDS = [20, 50]
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print("Stream could not be opened.")
            return
        w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
        delay = int(1000 / fps)
        show_heatmap = False
        self.start_time = datetime.now()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print('Stream ended.')
                break
            results = self.vehicleTracker.track_vehicles_in_frame(frame)
            assignments = []
            speeds_per_lane = {lane_id: [] for lane_id in self.lane_ids}
            for det in results['current_detections']:
                lane_id, speed_kmh = self.update_detection_and_histories(det, history_interval, fps)
                if lane_id is not None:
                    x1, y1, x2, y2 = det['bbox']
                    assignments.append(([x1, y1, x2, y2], lane_id))
                    if speed_kmh is not None:
                        speeds_per_lane[lane_id].append(speed_kmh)
            self.update_heatmap(assignments)
            vis_frame = frame.copy()
            vis_frame = self.draw_detections(vis_frame, results['current_detections'])
            for idx, lane_id in enumerate(self.lane_ids):
                status, color, avg_speed = self.get_lane_status(lane_id, speeds_per_lane, HEAT_THRESHOLDS, SPEED_THRESHOLDS)
                label = f"Lane {lane_id}: {status} ({int(avg_speed)} km/h)"
                pos = (vis_frame.shape[1] - 400, 30 + idx * 40)
                cv2.putText(vis_frame, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
            if show_heatmap:
                vis_frame = self.heatmap_gen.overlay_on_frame(vis_frame)
            cv2.imshow("Lane & Detection Visualization", vis_frame)
            key = cv2.waitKey(delay) & 0xFF
            if key == ord("q"):
                self.save_final_speeds()
                self.reset_history()
                break
            elif key == ord("h"):
                show_heatmap = not show_heatmap
            self.frame_num += 1
        cap.release()
        cv2.destroyAllWindows()

    def estimate_speed(self, results, history_interval=10, fps=30):
        """ Estimate speeds for the current frame's detections.
        Args:
            results (dict): A dictionary containing the current detections.
            history_interval (int): The number of frames to keep in the speed history.
            fps (int): The frames per second of the video.
        Returns:
            list: A list of tuples containing track IDs and their estimated speeds in km/h."""
        HEAT_THRESHOLDS = [50, 100]
        SPEED_THRESHOLDS = [20, 50]
        assignments = []
        speeds_per_lane = {lane_id: [] for lane_id in self.lane_ids}
        output = []
        for det in results['current_detections']:
            lane_id, speed_kmh = self.update_detection_and_histories(det, history_interval, fps)
            if lane_id is not None:
                x1, y1, x2, y2 = det['bbox']
                assignments.append(([x1, y1, x2, y2], lane_id))
                if speed_kmh is not None:
                    speeds_per_lane[lane_id].append(speed_kmh)
            track_id = det.get('id', None)
            if track_id is not None and speed_kmh is not None:
                output.append((track_id, int(round(speed_kmh))))
        self.update_heatmap(assignments)
        self.frame_num += 1
        return output

    def save_final_speeds(self, base_dir="speeds"):
        """ Save the final speed estimates to a CSV file in the specified directory.
        Args:
            base_dir (str): The base directory where the speed files will be saved.
        """
        cam_dir = os.path.join(base_dir, self.camera_name)
        os.makedirs(cam_dir, exist_ok=True)
        existing = [f for f in os.listdir(cam_dir) if re.match(r'run\\d+\\.csv', f)]
        numbers = [int(re.findall(r'run(\\d+)\\.csv', f)[0]) for f in existing]
        next_run = 1 if not numbers else max(numbers) + 1
        filename = os.path.join(cam_dir, f"run{next_run}.csv")
        with open(filename, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "type", "lane", "median_speed", "timestamp"])
            for track_id, speeds in self.speed_history.items():
                if len(speeds) > 0:
                    median_speed = int(round(statistics.median(speeds)))
                    last_lane = self.lane_history.get(track_id, None)
                    last_type = self.type_history.get(track_id, None)
                    ts = self.track_timestamp.get(track_id, None)
                    ts_str = ts.strftime('%Y-%m-%d %H:%M:%S') if ts is not None else ""
                    writer.writerow([track_id, last_type, last_lane, median_speed, ts_str])
        print(f"Saved {len(self.speed_history)} vehicle records to {filename}")

        plotter = TrafficPlotter()
        plotter.plot_lane_stats(self.camera_name, f"run{next_run}.csv")
