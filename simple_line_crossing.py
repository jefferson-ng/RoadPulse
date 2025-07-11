"""
Simple Line-Crossing Detection Module
====================================

This module provides simple line-crossing detection for vehicle counting.
Vehicles are counted only when they cross a user-defined counting line.

Features:
- Interactive line definition (click two points)
- Simple line intersection mathematics
- Bidirectional crossing detection
- Anti-double-counting mechanism
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional, Set


class SimpleLineCrossing:
    """Simple line-crossing detection for vehicle counting."""

    def __init__(self):
        self.counting_line = None  # (point1, point2)
        self.vehicle_positions = {}  # track previous positions
        self.crossed_vehicles = set()  # prevent double counting
        self.crossing_counts = {
            'car': 0,
            'motorcycle': 0,
            'bus': 0,
            'truck': 0
        }
        self.color = (156, 59, 168)

    def set_counting_line(self, point1: Tuple[int, int], point2: Tuple[int, int]):
        """Set the counting line coordinates."""
        self.counting_line = (point1, point2)
        print(f"✅ Counting line set: {point1} to {point2}")

    def define_line_interactively(self, frame: np.ndarray) -> bool:
        """Interactive line definition - user clicks two points."""
        print("📏 Define Counting Line:")
        print("  - Click TWO points to define the counting line")
        print("  - Press ESC to cancel")

        points = []

        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
                points.append((x, y))
                print(f"Point {len(points)}: ({x}, {y})")

        # Create window and set callback
        window_name = "Define Counting Line"
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, mouse_callback)

        # Display frame with instructions
        display_frame = frame.copy()
        cv2.putText(display_frame, "Click 2 points to define counting line",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(display_frame, "Press ESC to cancel",
                    (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        while len(points) < 2:
            # Update display with current points
            temp_frame = display_frame.copy()

            # Draw existing points
            for i, point in enumerate(points):
                cv2.circle(temp_frame, point, 8, self.color, -1)
                cv2.putText(temp_frame, f"P{i+1}",
                            (point[0] + 15, point[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.color, 2)

            cv2.imshow(window_name, temp_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                cv2.destroyWindow(window_name)
                return False

        # Draw final line
        final_frame = display_frame.copy()
        cv2.line(final_frame, points[0], points[1], self.color, 3)
        cv2.circle(final_frame, points[0], 8, self.color, -1)
        cv2.circle(final_frame, points[1], 8, self.color, -1)
        cv2.putText(final_frame, "Line defined! Press any key to continue",
                    (20, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.color, 2)

        cv2.imshow(window_name, final_frame)
        cv2.waitKey(0)
        cv2.destroyWindow(window_name)

        # Set the counting line
        self.set_counting_line(points[0], points[1])
        return True

    def check_crossings(self, detections: List[Dict]) -> int:
        """Check for line crossings and return number of new crossings."""
        if not self.counting_line:
            return 0

        new_crossings = 0

        for detection in detections:
            vehicle_id = detection['id']
            vehicle_type = detection['type']
            current_pos = detection['center']

            # Skip if already counted
            if vehicle_id in self.crossed_vehicles:
                continue

            # Check if we have previous position
            if vehicle_id in self.vehicle_positions:
                previous_pos = self.vehicle_positions[vehicle_id]

                # Check for line crossing
                if self._has_crossed_line(previous_pos, current_pos):
                    # Count the crossing
                    self.crossing_counts[vehicle_type] += 1
                    self.crossed_vehicles.add(vehicle_id)
                    new_crossings += 1

                    print(
                        f"🚗 Vehicle #{vehicle_id} ({vehicle_type}) crossed counting line!")

            # Update position history
            self.vehicle_positions[vehicle_id] = current_pos

        return new_crossings

    def _has_crossed_line(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> bool:
        """Check if vehicle path from pos1 to pos2 crosses the counting line."""
        if not self.counting_line:
            return False

        # Vehicle path
        x1, y1 = pos1
        x2, y2 = pos2

        # Counting line
        x3, y3 = self.counting_line[0]
        x4, y4 = self.counting_line[1]

        # Line intersection algorithm
        def ccw(A, B, C):
            return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])

        # Check if line segments intersect
        return (ccw((x1, y1), (x3, y3), (x4, y4)) != ccw((x2, y2), (x3, y3), (x4, y4)) and
                ccw((x1, y1), (x2, y2), (x3, y3)) != ccw((x1, y1), (x2, y2), (x4, y4)))

    def get_crossing_statistics(self) -> Dict:
        """Get crossing statistics."""
        total_crossings = sum(self.crossing_counts.values())
        return {
            'total_crossings': total_crossings,
            'crossings_by_type': self.crossing_counts.copy(),
            'line_defined': self.counting_line is not None
        }

    def draw_counting_line(self, frame: np.ndarray) -> np.ndarray:
        """Draw the counting line on frame."""
        if not self.counting_line:
            return frame

        result_frame = frame.copy()
        cv2.line(result_frame, self.counting_line[0], self.counting_line[1],
                 self.color, 3)

        # Draw line endpoints
        cv2.circle(result_frame, self.counting_line[0], 8, self.color, -1)
        cv2.circle(result_frame, self.counting_line[1], 8, self.color, -1)

        # Add label
        mid_x = (self.counting_line[0][0] + self.counting_line[1][0]) // 2
        mid_y = (self.counting_line[0][1] + self.counting_line[1][1]) // 2
        cv2.putText(result_frame, "COUNTING LINE", (mid_x - 60, mid_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.color, 2)

        return result_frame

    def reset_statistics(self):
        """Reset all crossing statistics."""
        self.crossed_vehicles.clear()
        self.vehicle_positions.clear()
        self.crossing_counts = {
            'car': 0, 'motorcycle': 0, 'bus': 0, 'truck': 0}
        print("🔄 Line crossing statistics reset")


# Example usage and testing
if __name__ == "__main__":
    print("🧪 Testing Simple Line Crossing")

    # Create a test frame
    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    test_frame.fill(50)  # Dark gray background

    # Add some visual elements
    cv2.rectangle(test_frame, (50, 50), (590, 430), (100, 100, 100), 2)
    cv2.putText(test_frame, "Test Frame - Define Your Counting Line",
                (120, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Create line crossing detector
    line_crossing = SimpleLineCrossing()

    # Test interactive line definition
    if line_crossing.define_line_interactively(test_frame):
        print("✅ Line defined successfully!")

        # Show final result
        result_frame = line_crossing.draw_counting_line(test_frame)
        cv2.imshow("Final Line Definition", result_frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        print(f"Counting line: {line_crossing.counting_line}")
    else:
        print("❌ Line definition cancelled")
