import numpy as np
import cv2
import json
import os

class HeatmapGenerator:
    """ HeatmapGenerator für Lane-Heatmaps basierend auf Zuweisungen von BBoxen zu Lanes. """
    def __init__(self, camera_name, lane_data_dir="cameras", decay_factor=0.98):
        self.camera_name = camera_name
        self.decay_factor = decay_factor

        # Lade Lane-Polygone und frame_shape direkt aus der JSON
        json_path = os.path.join(lane_data_dir, f"{camera_name}_data.json")
        with open(json_path, "r") as f:
            data = json.load(f)

        # Anpassung für neue Lane-Struktur
        lanes = data["lanes"]
        if isinstance(lanes[0], dict):
            self.lane_polygons = [lane["points"] for lane in lanes]
            self.lane_ids = [lane["id"] for lane in lanes]
        else:
            self.lane_polygons = lanes
            self.lane_ids = list(range(len(lanes)))

        self.num_lanes = len(self.lane_polygons)
        self.frame_shape = tuple(data["frame_shape"])  # (height, width)

        # Heatmaps und Masken für jede Lane
        self.lane_heatmaps = [np.zeros(self.frame_shape, dtype=np.float32) for _ in self.lane_polygons]
        self.lane_masks = []
        for poly in self.lane_polygons:
            mask = np.zeros(self.frame_shape, dtype=np.uint8)
            poly_np = np.array(poly, dtype=np.int32)
            cv2.fillPoly(mask, [poly_np], 1)
            self.lane_masks.append(mask)

    def update_with_assignments(self, assignments):
        """
        assignments: Liste von [bbox, lane_idx]
        bbox = [x1, y1, x2, y2] (int oder float)
        lane_idx = int, Index der Spur, 0-basiert
        """
        # ---- Decay anwenden, damit alte Hitze langsam verblasst ----
        for idx in range(self.num_lanes):
            self.lane_heatmaps[idx] *= self.decay_factor

        for bbox, lane_id in assignments:
            if lane_id not in self.lane_ids:
                continue
            idx = self.lane_ids.index(lane_id)
            x1, y1, x2, y2 = map(int, bbox)
            y1c, y2c = max(0, y1), min(self.frame_shape[0], y2)
            x1c, x2c = max(0, x1), min(self.frame_shape[1], x2)
            if y2c <= y1c or x2c <= x1c:
                continue  # Leere Box
            submask = self.lane_masks[idx][y1c:y2c, x1c:x2c]
            self.lane_heatmaps[idx][y1c:y2c, x1c:x2c] += submask * 2

    def get_heatmap(self, lane_idx=None, color=True):
        """
        lane_idx: None = alle Lanes summiert (addiert), sonst einzelne Lane
        color: True = Farb-Overlay, False = Grauwert
        """
        if lane_idx is None:
            summed = np.sum(self.lane_heatmaps, axis=0)
            norm_map = np.clip(summed, 0, 255).astype(np.uint8)
            mask = np.clip(np.sum(self.lane_masks, axis=0), 0, 1).astype(np.uint8)
        else:
            if not (0 <= lane_idx < self.num_lanes):
                raise ValueError("Invalid lane_idx")
            norm_map = np.clip(self.lane_heatmaps[lane_idx], 0, 255).astype(np.uint8)
            mask = self.lane_masks[lane_idx]
        if not color:
            return norm_map
        colored = cv2.applyColorMap(norm_map, cv2.COLORMAP_JET)
        colored = cv2.bitwise_and(colored, colored, mask=mask)
        return colored

    def overlay_on_frame(self, frame, lane_idx=None, alpha=0.6):
        """
        Überlagert die Heatmap (aller oder einer Lane) auf das aktuelle Frame.
        """
        heatmap = self.get_heatmap(lane_idx=lane_idx, color=True)
        overlay = cv2.addWeighted(frame, 1 - alpha, heatmap, alpha, 0)
        return overlay
