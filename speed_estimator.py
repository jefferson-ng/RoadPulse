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
            camera_name (str): Name of the camera for speed estimation.
        """
        self.cameras_dir = "cameras"
        self.vehicleTracker = VehicleTracker()
        self.lane_width = 3.66
        self.camera_name = camera_name
        lane_file = os.path.join(self.cameras_dir, f"{camera_name}_data.json")
        with open(lane_file, "r") as f:
            data = json.load(f)

        self.lane_type = data.get("method", "automatic")
        self.lane_polygons = []
        self.lane_lines = []
        self.lane_ids = []
        if isinstance(data["lanes"][0], dict):
            for lane in data["lanes"]:
                if self.lane_type == "manual":
                    self.lane_lines.append(lane["points"])
                else:
                    self.lane_polygons.append(lane["points"])
                self.lane_ids.append(lane["id"])
        else:
            if self.lane_type == "manual":
                self.lane_lines = data["lanes"]
            else:
                self.lane_polygons = data["lanes"]
            self.lane_ids = list(range(1, len(self.lane_polygons) + 1)) if self.lane_type == "automatic" else list(range(1, len(self.lane_lines) + 1))

        self.video_path = data["video_path"]
        self.roi = data["roi"]
        self.roi_length = data["roi_length"]
        self.num_lanes = len(self.lane_ids)
        self.total_width = self.num_lanes * self.lane_width

        if self.lane_type == "automatic":
            self.heatmap_gen = HeatmapGenerator(
                self.camera_name, lane_data_dir=self.cameras_dir, decay_factor=0.995)
        else:
            self.heatmap_gen = None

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
        """ Reset all tracking, speed, lane, and timestamp histories. """
        self.position_history = {}
        self.speed_history = {}
        self.lane_history = {}
        self.type_history = {}
        self.track_timestamp = {}
        self.frame_num = 0
        self.start_time = None

    def safe_video_capture(self, video_path):
        """
        Open a video stream/file robustly.
        Returns: (cap, first_frame) or (None, None) if failed.
        """
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"Could not open video/stream: {video_path}")
                return None, None
            ret, frame = cap.read()
            if not ret or frame is None:
                print(f"Could not read first frame from {video_path}")
                cap.release()
                return None, None
            return cap, frame
        except Exception as e:
            print(f"Exception while opening/reading video/stream: {video_path}")
            print(f"{type(e).__name__}: {e}")
            return None, None

    def get_lane_for_point(self, point):
        """
        Determine which lane a given point belongs to.

        Args:
            point (tuple): Pixel coordinates (x, y).

        Returns:
            int or None: Lane ID if found, else None.
        """
        if self.lane_type == "automatic":
            for idx, poly in enumerate(self.lane_polygons):
                poly_np = np.array(poly, dtype=np.int32)
                if cv2.pointPolygonTest(poly_np, point, False) >= 0:
                    return self.lane_ids[idx]
        else:
            min_dist = float('inf')
            best_idx = None
            for idx, line_points in enumerate(self.lane_lines):
                for i in range(len(line_points) - 1):
                    p1 = np.array(line_points[i])
                    p2 = np.array(line_points[i + 1])
                    p = np.array(point)
                    line_vec = p2 - p1
                    if np.linalg.norm(line_vec) == 0:
                        continue
                    proj = np.dot(p - p1, line_vec) / np.dot(line_vec, line_vec)
                    proj = np.clip(proj, 0, 1)
                    closest = p1 + proj * line_vec
                    dist = np.linalg.norm(closest - p)
                    if dist < min_dist:
                        min_dist = dist
                        best_idx = idx
            threshold = 40
            if min_dist < threshold:
                return self.lane_ids[best_idx]
        return None

    def is_in_roi(self, point):
        """
        Check if a given point is inside the ROI polygon.

        Args:
            point (tuple): Pixel coordinates (x, y).

        Returns:
            bool: True if inside ROI, else False.
        """
        roi_np = np.array(self.roi, dtype=np.int32)
        return cv2.pointPolygonTest(roi_np, point, False) >= 0

    def draw_detections(self, frame, detections):
        """
        Draw detections with bounding boxes, lane ID, and speed.

        Args:
            frame (numpy.ndarray): Frame image.
            detections (list): List of detection dicts.

        Returns:
            numpy.ndarray: Frame with drawings.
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
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return frame

    def pixel_to_world(self, pt):
        """
        Convert pixel coordinates to real-world coordinates.

        Args:
            pt (tuple): Pixel coordinates.

        Returns:
            numpy.ndarray: Real-world coordinates.
        """
        px = np.array([[pt[0], pt[1], 1]], dtype=np.float32).T
        wx = self.homography @ px
        wx = wx / wx[2]
        return wx[0:2].flatten()

    def update_detection_and_histories(self, det, history_interval, fps):
        """
        Update detection history and compute speed.

        Args:
            det (dict): Detection data.
            history_interval (int): Max frames for history.
            fps (int): Frames per second.

        Returns:
            tuple: (lane_id, speed_kmh)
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
                history = self.position_history.setdefault(
                    track_id, deque(maxlen=history_interval + 1))
                history.append((world_center, self.frame_num))

                if self.start_time is not None and track_id not in self.track_timestamp:
                    elapsed = timedelta(seconds=(self.frame_num / fps))
                    self.track_timestamp[track_id] = self.start_time + elapsed

                if len(history) > 1:
                    old_pos, old_frame = history[0]
                    dt = (self.frame_num - old_frame) / fps
                    if dt > 0:
                        dx = world_center[0] - old_pos[0]
                        dy = world_center[1] - old_pos[1]
                        dist = np.sqrt(dx**2 + dy**2)
                        speed = dist / dt
                        speed_kmh = speed * 3.6
                        speeds = self.speed_history.setdefault(
                            track_id, deque(maxlen=history_interval))
                        speeds.append(speed_kmh)
                        if len(speeds) > 4:
                            det['speed_kmh'] = int(round(statistics.median(speeds)))
                        else:
                            det['speed_kmh'] = None
                    else:
                        det['speed_kmh'] = None
        else:
            det['speed_kmh'] = None

        return lane_id, det.get('speed_kmh')


    def update_heatmap(self, assignments):
        """
        Update the heatmap with bbox-to-lane assignments.

        Args:
            assignments (list): List of ([x1,y1,x2,y2], lane_id).
        """
        if self.lane_type == "automatic" and self.heatmap_gen is not None:
            self.heatmap_gen.update_with_assignments(assignments)

    def get_lane_status(self, lane_idx, speeds_per_lane, HEAT_THRESHOLDS, SPEED_THRESHOLDS):
        """
        Determine lane status (Free, Medium, Congested).

        Args:
            lane_idx (int): Lane ID.
            speeds_per_lane (dict): Speeds by lane.
            HEAT_THRESHOLDS (list): Heatmap thresholds.
            SPEED_THRESHOLDS (list): Speed thresholds.

        Returns:
            tuple: (status, color, avg_speed)
        """
        idx = self.lane_ids.index(lane_idx)
        speeds = speeds_per_lane[lane_idx]
        avg_speed = np.mean(speeds) if speeds else 0

        if self.lane_type == "manual":
            if len(speeds) == 0:
                return "Free", (0, 200, 0), avg_speed
            elif avg_speed > SPEED_THRESHOLDS[1]:
                return "Free", (0, 200, 0), avg_speed
            elif avg_speed > SPEED_THRESHOLDS[0]:
                return "Medium", (0, 180, 255), avg_speed
            else:
                return "Congested", (0, 0, 255), avg_speed
        else:
            mask = self.heatmap_gen.lane_masks[idx]
            heatmap = self.heatmap_gen.lane_heatmaps[idx]
            values = heatmap[mask == 1]
            mean_heat = np.mean(values) if values.size > 0 else 0
            if len(speeds) == 0 and mean_heat < HEAT_THRESHOLDS[0]:
                return "Free", (0, 200, 0), avg_speed
            elif mean_heat < HEAT_THRESHOLDS[0] and avg_speed > SPEED_THRESHOLDS[1]:
                return "Free", (0, 200, 0), avg_speed
            elif mean_heat < HEAT_THRESHOLDS[1] and avg_speed > SPEED_THRESHOLDS[0]:
                return "Medium", (0, 180, 255), avg_speed
            else:
                return "Congested", (0, 0, 255), avg_speed

    def run_speed_estimation_on_video(self, history_interval=5, enable_enhancement=False):
        """
        Run full video speed estimation with visualization.

        Args:
            history_interval (int): Max frames for smoothing.
            enable_enhancement (bool): Use enhancement.
        """
        HEAT_THRESHOLDS = [50, 100]
        SPEED_THRESHOLDS = [30, 70]
        cap, first_frame = self.safe_video_capture(self.video_path)
        if cap is None:
            print("Stream could not be opened.")
            return
        if not cap.isOpened():
            print("Stream could not be opened.")
            return
        w, h, fps = (int(cap.get(x)) for x in (
            cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
        delay = int(1000 / fps)
        show_heatmap = False
        self.start_time = datetime.now()

        safe_and_exit = False
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print('Stream ended.')
                break
            results = self.vehicleTracker.track_vehicles_in_frame(
                frame, enable_enhancement)
            assignments = []
            speeds_per_lane = {lane_id: [] for lane_id in self.lane_ids}
            for det in results['current_detections']:
                lane_id, speed_kmh = self.update_detection_and_histories(
                    det, history_interval, fps)
                if lane_id is not None:
                    x1, y1, x2, y2 = det['bbox']
                    assignments.append(([x1, y1, x2, y2], lane_id))
                    if speed_kmh is not None:
                        speeds_per_lane[lane_id].append(speed_kmh)
            self.update_heatmap(assignments)
            vis_frame = frame.copy()
            vis_frame = self.draw_detections(
                vis_frame, results['current_detections'])
            for idx, lane_id in enumerate(self.lane_ids):
                status, color, avg_speed = self.get_lane_status(
                    lane_id, speeds_per_lane, HEAT_THRESHOLDS, SPEED_THRESHOLDS)
                label = f"Lane {lane_id}: {status} ({int(avg_speed)} km/h)"
                pos = (vis_frame.shape[1] - 400, 30 + idx * 40)
                cv2.putText(vis_frame, label, pos,
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
            bottom_tip = ""
            if self.lane_type == "automatic" and self.heatmap_gen is not None:
                if show_heatmap:
                    bottom_tip = "Enter: Save and Exit | H: Hide Heatmap | ESC: Exit (no save)"
                else:
                    bottom_tip = "Enter: Save and Exit | H: Show Heatmap | ESC: Exit (no save)"
            else:
                bottom_tip = "Enter: Save and Exit | ESC: Exit (no save) | (Heatmap only with automatic lanes)"
            cv2.putText(
                vis_frame, bottom_tip,
                (30, vis_frame.shape[0]-20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
            )
            if show_heatmap and self.lane_type == "automatic" and self.heatmap_gen is not None:
                vis_frame = self.heatmap_gen.overlay_on_frame(vis_frame)
            cv2.imshow("Lane & Detection Visualization", vis_frame)
            key = cv2.waitKey(delay) & 0xFF
            if key == 13:
                safe_and_exit = True
            elif key == ord("h") and self.lane_type == "automatic":
                show_heatmap = not show_heatmap
            elif key == 27:
                break
            self.frame_num += 1

            if safe_and_exit:
                self.save_final_speeds()
                self.reset_history()
                break
        cap.release()
        cv2.destroyAllWindows()

    def estimate_speed(self, results, history_interval=5, fps=30):
        """
        Estimate speeds for given detections.

        Args:
            results (dict): Frame results.
            history_interval (int): Max frames for smoothing.
            fps (int): Video FPS.

        Returns:
            list: List of (track_id, speed_kmh).
        """
        HEAT_THRESHOLDS = [50, 100]
        SPEED_THRESHOLDS = [30, 70]
        assignments = []
        speeds_per_lane = {lane_id: [] for lane_id in self.lane_ids}
        output = []
        for det in results['current_detections']:
            lane_id, speed_kmh = self.update_detection_and_histories(
                det, history_interval, fps)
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
        """
        Save all speeds to CSV and plot results.

        Args:
            base_dir (str): Base output directory.
        """
        cam_dir = os.path.join(base_dir, self.camera_name)
        os.makedirs(cam_dir, exist_ok=True)
        existing = [f for f in os.listdir(
            cam_dir) if re.match(r'run\d+\.csv', f)]
        numbers = [int(re.findall(r'run(\d+)\.csv', f)[0]) for f in existing]
        next_run = 1 if not numbers else max(numbers) + 1
        filename = os.path.join(cam_dir, f"run{next_run}.csv")
        with open(filename, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["id", "type", "lane", "median_speed", "timestamp"])
            for track_id, speeds in self.speed_history.items():
                if len(speeds) > 0:
                    median_speed = int(round(statistics.median(speeds)))
                    last_lane = self.lane_history.get(track_id, None)
                    last_type = self.type_history.get(track_id, None)
                    ts = self.track_timestamp.get(track_id, None)
                    ts_str = ts.strftime(
                        '%Y-%m-%d %H:%M:%S') if ts is not None else ""
                    writer.writerow(
                        [track_id, last_type, last_lane, median_speed, ts_str])
        print(f"Saved {len(self.speed_history)} vehicle records to {filename}")

        plotter = TrafficPlotter()
        plotter.plot_lane_stats(self.camera_name, f"run{next_run}.csv")
