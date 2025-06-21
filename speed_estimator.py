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
from datetime import datetime, timedelta  # <-- hinzugefügt

class SpeedEstimator:
    """ This class measures the speed of a moving object within the given Region of interest. """

    def __init__(self, camera_name):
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
        
        # Prepare heatmap generator
        self.heatmap_gen = HeatmapGenerator(self.camera_name, lane_data_dir=self.cameras_dir, decay_factor=0.995)

        # Prepare world points and homography for the ROI
        self.world_points = np.array([
            [0, 0], 
            [self.total_width, 0], 
            [self.total_width, 90], 
            [0, 90]
        ], dtype=np.float32)

        self.homography, _ = cv2.findHomography(
            np.array(self.roi, dtype=np.float32), self.world_points
        )

        # History-Objekte als Attribute
        self.position_history = {}
        self.speed_history = {}
        self.lane_history = {}
        self.type_history = {}
        self.track_timestamp = {}   # <-- hinzugefügt
        self.frame_num = 0
        self.start_time = None      # <-- hinzugefügt

    def reset_history(self):
        self.position_history = {}
        self.speed_history = {}
        self.lane_history = {}
        self.type_history = {}
        self.track_timestamp = {}   # <-- hinzugefügt
        self.frame_num = 0
        self.start_time = None      # <-- hinzugefügt

    def get_lane_for_point(self, point):
        for idx, poly in enumerate(self.lane_polygons):
            poly_np = np.array(poly, dtype=np.int32)
            if cv2.pointPolygonTest(poly_np, point, False) >= 0:
                return idx
        return None

    def is_in_roi(self, point):
        roi_np = np.array(self.roi, dtype=np.int32)
        return cv2.pointPolygonTest(roi_np, point, False) >= 0

    def draw_detections(self, frame, detections):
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
        px = np.array([[pt[0], pt[1], 1]], dtype=np.float32).T
        wx = self.homography @ px
        wx = wx / wx[2]
        return wx[0:2].flatten()

    def run_speed_estimation_on_video(self, history_interval=10):
        HEAT_THRESHOLDS = [50, 100]   # Tune as needed
        SPEED_THRESHOLDS = [20, 50]   # km/h; tune as needed

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print("Stream could not be opened.")
            return
        w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
        delay = int(1000 / fps)

        show_heatmap = False  # Overlay toggle

        self.start_time = datetime.now()   # <-- Startzeit merken

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print('Stream ended.')
                break

            results = self.vehicleTracker.track_vehicles_in_frame(frame)

            assignments = []
            speeds_per_lane = {idx: [] for idx in range(self.num_lanes)}

            for det in results['current_detections']:
                x1, y1, x2, y2 = det['bbox']
                bottom_center = ((x1 + x2) // 2, y2)

                lane_idx = self.get_lane_for_point(bottom_center)
                det['lane_index'] = lane_idx
                world_center = self.pixel_to_world(bottom_center)
                det['world_center'] = world_center
                track_id = det.get('id', None)
                vehicle_type = det.get('type', None)

                # Update histories
                if track_id is not None:
                    self.lane_history[track_id] = lane_idx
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
                                    # --- Timestamp speichern ---
                                    elapsed = timedelta(seconds=(self.frame_num / fps))
                                    self.track_timestamp[track_id] = self.start_time + elapsed
                                else:
                                    det['speed_kmh'] = None
                            else:
                                det['speed_kmh'] = None
                else:
                    det['speed_kmh'] = None

                # Heatmap assignment & collect speed for lane stats
                if lane_idx is not None:
                    assignments.append(([x1, y1, x2, y2], lane_idx))
                    speed = det.get('speed_kmh')
                    if speed is not None:
                        speeds_per_lane[lane_idx].append(speed)

            # Update heatmap (with decay)
            self.heatmap_gen.update_with_assignments(assignments)

            vis_frame = frame.copy()
            vis_frame = self.draw_detections(vis_frame, results['current_detections'])

            # --- Traffic Analysis Overlay per lane (oben rechts) ---
            for lane_idx in range(self.num_lanes):
                mask = self.heatmap_gen.lane_masks[lane_idx]
                heatmap = self.heatmap_gen.lane_heatmaps[lane_idx]
                values = heatmap[mask == 1]
                mean_heat = np.mean(values) if values.size > 0 else 0
                speeds = speeds_per_lane[lane_idx]
                avg_speed = np.mean(speeds) if speeds else 0

                # Leere Lane: Free, wenn keine Autos und Heatmap kalt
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

                label = f"Lane {lane_idx+1}: {status} ({int(avg_speed)} km/h)"
                pos = (vis_frame.shape[1] - 400, 30 + lane_idx * 40)
                cv2.putText(vis_frame, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)

            # Heatmap-Overlay falls aktiviert
            if show_heatmap:
                vis_frame = self.heatmap_gen.overlay_on_frame(vis_frame)

            cv2.imshow("Lane & Detection Visualization", vis_frame)

            key = cv2.waitKey(delay) & 0xFF
            if key == ord("q"):
                self.save_final_speeds()
                self.reset_history()
                break
            elif key == ord("h"):
                show_heatmap = not show_heatmap  # Toggle Overlay

            self.frame_num += 1

        cap.release()
        cv2.destroyAllWindows()

    def estimate_speed(self, results, history_interval=10, fps=30):
        output = []
        for det in results['current_detections']:
            x1, y1, x2, y2 = det['bbox']
            bottom_center = ((x1 + x2) // 2, y2)
            lane_idx = self.get_lane_for_point(bottom_center)
            det['lane_index'] = lane_idx
            world_center = self.pixel_to_world(bottom_center)
            det['world_center'] = world_center
            track_id = det.get('id', None)
            vehicle_type = det.get('type', None)

            if track_id is not None:
                self.lane_history[track_id] = lane_idx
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
                                median_speed = int(round(statistics.median(speeds)))
                                output.append((track_id, median_speed))
        self.frame_num += 1
        return output

    def save_final_speeds(self, base_dir="speeds"):
        cam_dir = os.path.join(base_dir, self.camera_name)
        os.makedirs(cam_dir, exist_ok=True)

        existing = [f for f in os.listdir(cam_dir) if re.match(r'run\d+\.csv', f)]
        numbers = [int(re.findall(r'run(\d+)\.csv', f)[0]) for f in existing]
        next_run = 1 if not numbers else max(numbers) + 1
        filename = os.path.join(cam_dir, f"run{next_run}.csv")
        with open(filename, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "type", "lane", "median_speed", "timestamp"])  # <-- Zeitspalte dazu
            for track_id, speeds in self.speed_history.items():
                if len(speeds) > 0:
                    median_speed = int(round(statistics.median(speeds)))
                    last_lane = self.lane_history.get(track_id, None)
                    last_type = self.type_history.get(track_id, None)
                    ts = self.track_timestamp.get(track_id, None)
                    ts_str = ts.strftime('%Y-%m-%d %H:%M:%S') if ts is not None else ""
                    writer.writerow([track_id, last_type, last_lane, median_speed, ts_str])
        print(f"Saved {len(self.speed_history)} vehicle records to {filename}")



