"""
Enhanced Vehicle Tracking Module
================================

This module provides comprehensive vehicle tracking functionality for traffic surveillance systems.
It separates tracking logic from video handling and display for maximum reusability and integration.

Key Features:
- Multi-vehicle type tracking (cars, motorcycles, buses, trucks)
- Separate tracking IDs and counters per vehicle type
- Clean separation of concerns for easy integration
- Comprehensive statistics and data return
- Optimized for real-time performance


"""


import os
import cv2
import json
import numpy as np
from enum import Enum
from ultralytics import YOLO
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any
from simple_line_crossing import SimpleLineCrossing
from adaptive_enhancement_system import AdaptiveController


class VehicleType(Enum):
    """
    Enumeration of trackable vehicle types with their corresponding YOLO class IDs.

    YOLO COCO dataset class mapping:
    - CAR: Class 2 (car)
    - MOTORCYCLE: Class 3 (motorcycle)  
    - BUS: Class 5 (bus)
    - TRUCK: Class 7 (truck)
    """
    CAR = 2
    MOTORCYCLE = 3
    BUS = 5
    TRUCK = 7


@dataclass
class VehicleDetection:
    """
    Represents a single vehicle detection with all relevant information.

    Attributes:
        vehicle_id: Unique tracking ID assigned by YOLO tracker
        vehicle_type: Type of vehicle (car, motorcycle, bus, truck)
        confidence: Detection confidence score (0.0 to 1.0)
        bbox: Bounding box coordinates [x1, y1, x2, y2]
        center_point: Center point of bounding box (x, y)
        timestamp: Frame timestamp or frame number
    """
    vehicle_id: int
    vehicle_type: VehicleType
    confidence: float
    bbox: List[int]
    center_point: Tuple[int, int]
    timestamp: Optional[int] = None


@dataclass
class VehicleTrackingState:
    """
    Maintains the complete state of vehicle tracking across frames.

    This class serves as the memory of our tracking system, keeping track of:
    - All vehicles seen so far (to avoid double counting)
    - Current frame detections
    - Statistics per vehicle type
    """

    # Tracking memory - vehicles we've seen before (prevents double counting)
    seen_vehicle_ids: Dict[VehicleType, List[int]] = field(default_factory=lambda: {
        VehicleType.CAR: [],
        VehicleType.MOTORCYCLE: [],
        VehicleType.BUS: [],
        VehicleType.TRUCK: []
    })

    # Current frame data
    current_detections: List[VehicleDetection] = field(default_factory=list)

    # Statistics counters
    total_counts: Dict[VehicleType, int] = field(default_factory=lambda: {
        VehicleType.CAR: 0,
        VehicleType.MOTORCYCLE: 0,
        VehicleType.BUS: 0,
        VehicleType.TRUCK: 0
    })

    # Performance metrics
    frames_processed: int = 0
    last_update_timestamp: Optional[int] = None


class VehicleTracker:
    """
    Core vehicle tracking engine that processes frames and maintains vehicle statistics.

    This class encapsulates all the tracking logic while remaining independent of
    video sources or display methods. It can work with any frame source:
    - Video files
    - Live camera streams  
    - Individual images
    - Frames from UI applications
    """

    def __init__(self, model_path: str = "models/yolo11s.pt", confidence_threshold: float = 0.4, enable_enhancement: bool = True, use_line_crossing: bool = True):
        """
        Initialize the vehicle tracker with model and parameters.

        Args:
            model_path: Path to YOLO model file
            confidence_threshold: Minimum confidence for detections (0.0 to 1.0)
        """
        # Load YOLO model for vehicle detection and tracking
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold

        # Initialize tracking state
        self.tracking_state = VehicleTrackingState()

        if enable_enhancement:
            self.enhancement_controller = AdaptiveController(
                model_path="models/yolo11n.pt", max_steps=1)
        else:
            self.enhancement_controller = None

        # Define which YOLO classes we want to track
        self.target_classes = [
            vehicle_type.value for vehicle_type in VehicleType]

        self.use_line_crossing = use_line_crossing
        self.line_crossing = SimpleLineCrossing() if use_line_crossing else None

        if use_line_crossing:
            print("🚦 Line-crossing counting mode enabled")
        else:
            print("🆔 ID-based counting mode enabled")

        print(f"🚗 Vehicle Tracker initialized")
        print(f"📊 Tracking classes: {[vt.name for vt in VehicleType]}")
        print(f"🎯 Confidence threshold: {confidence_threshold}")

    def setup_counting_line(self, frame: np.ndarray) -> bool:
        """Setup counting line interactively using the provided frame."""
        if not self.use_line_crossing:
            print("❌ Line crossing mode not enabled")
            return False

        return self.line_crossing.define_line_interactively(frame)

    def track_vehicles_in_frame(self, frame: np.ndarray, frame_timestamp: Optional[int] = None, enable_enhancement: bool = False) -> Dict[str, Any]:
        """
        Process a single frame to detect and track vehicles.
        Now supports both ID_based and line-crossing counting modes.

        This is the core tracking function that:
        1. Runs YOLO detection on the frame
        2. Processes tracking results
        3. Updates vehicle counters (avoiding double counting)
        4. Returns comprehensive tracking data

        Args:
            frame: Input image frame (BGR format)
            frame_timestamp: Optional timestamp/frame number for tracking
            enable_enhancement: Toogle parameter to activate the adaptive frame enhancer

        Returns:
            Dictionary containing:
            - total_count: Total vehicles detected across all types
            - counts_by_type: Dictionary with counts per vehicle type
            - current_detections: List of current frame detections
            - tracking_ids: Current active tracking IDs per type
            - frame_info: Processing metadata
        """
        # Step 0: Frame enhancement
        if self.enhancement_controller is not None and enable_enhancement:
            try:
                enhanced_frame, _ = self.enhancement_controller.process_frame(
                    frame)
                processing_frame = enhanced_frame
            except Exception as e:
                print(
                    f"⚠️ Enhancement failed: {e} , defaulting to original frame")
                processing_frame = frame
        else:
            processing_frame = frame

        # Step 1: Run YOLO detection and tracking

        results = self.model.track(
            processing_frame,
            tracker="botsort.yaml",    # Use BoT-SORT tracker for better performance
            verbose=False,             # Suppress YOLO logging
            persist=True,              # Maintain tracking across frames
            classes=self.target_classes,  # Only detect our target vehicle types
            conf=self.confidence_threshold  # Filter low-confidence detections
        )

        # Step 2: Extract detection data from YOLO results
        current_detections = self._extract_detections(results, frame_timestamp)

        # Step 3: Update tracking state and statistics
        self._update_tracking_state(current_detections, frame_timestamp)

        # Step 4: Prepare comprehensive return data
        tracking_data = self._compile_tracking_results()

        if self.use_line_crossing and self.line_crossing.counting_line:
            # Use line-crossing counts instead of ID-based counts
            new_crossings = self.line_crossing.check_crossings(
                tracking_data['current_detections'])
            crossing_stats = self.line_crossing.get_crossing_statistics()

            # Replace the counts in tracking_data
            tracking_data['total_count'] = crossing_stats['total_crossings']
            tracking_data['counts_by_type'] = crossing_stats['crossings_by_type']
            tracking_data['line_crossing_info'] = {
                'new_crossings': new_crossings,
                'line_defined': crossing_stats['line_defined']
            }
        return tracking_data

    def _extract_detections(self, results, frame_timestamp: Optional[int]) -> List[VehicleDetection]:
        """
        Extract vehicle detections from YOLO results and convert to our data format.

        Args:
            results: YOLO tracking results object
            frame_timestamp: Current frame timestamp

        Returns:
            List of VehicleDetection objects for current frame
        """
        detections = []

        # Check if we have valid results
        if not results or len(results) == 0:
            return detections

        result = results[0]  # Get first (and only) result

        # Check if we have detection boxes and IDs
        if result.boxes is None or result.boxes.id is None:
            return detections

        # Extract detection data
        # Bounding boxes [x1, y1, x2, y2]
        boxes = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()  # Confidence scores
        class_ids = result.boxes.cls.cpu().numpy()     # Class IDs
        track_ids = result.boxes.id.cpu().numpy()      # Tracking IDs

        # Process each detection
        for i in range(len(boxes)):
            box = boxes[i]
            confidence = float(confidences[i])
            class_id = int(class_ids[i])
            track_id = int(track_ids[i])

            # Convert YOLO class ID to our VehicleType enum
            try:
                vehicle_type = VehicleType(class_id)
            except ValueError:
                # Skip if class ID doesn't match our vehicle types
                continue

            # Calculate bounding box center point
            x1, y1, x2, y2 = map(int, box)
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            # Create detection object
            detection = VehicleDetection(
                vehicle_id=track_id,
                vehicle_type=vehicle_type,
                confidence=confidence,
                bbox=[x1, y1, x2, y2],
                center_point=(center_x, center_y),
                timestamp=frame_timestamp
            )

            detections.append(detection)

        return detections

    def _update_tracking_state(self, current_detections: List[VehicleDetection], frame_timestamp: Optional[int]):
        """
        Update the tracking state with new detections.

        This method:
        1. Updates current frame detections
        2. Checks for new vehicles (to increment counters)
        3. Updates seen vehicle IDs to prevent double counting
        4. Updates performance metrics

        Args:
            current_detections: List of detections from current frame
            frame_timestamp: Current frame timestamp
        """

        # Update current detections
        self.tracking_state.current_detections = current_detections

        # Check each detection for new vehicles
        for detection in current_detections:
            vehicle_id = detection.vehicle_id
            vehicle_type = detection.vehicle_type

            # Check if this is a new vehicle we haven't seen before
            if vehicle_id not in self.tracking_state.seen_vehicle_ids[vehicle_type]:
                # New vehicle detected - increment counter
                self.tracking_state.total_counts[vehicle_type] += 1

                # Add to seen vehicles to prevent double counting
                self.tracking_state.seen_vehicle_ids[vehicle_type].append(
                    vehicle_id)

                print(f"🆕 New {vehicle_type.name} detected (ID: {vehicle_id})")

        # Update performance metrics
        self.tracking_state.frames_processed += 1
        self.tracking_state.last_update_timestamp = frame_timestamp

    def _compile_tracking_results(self) -> Dict[str, Any]:
        """
        Compile comprehensive tracking results for return to caller.

        Returns:
            Dictionary with complete tracking information including:
            - Counts and statistics
            - Current detections
            - Active tracking IDs
            - Performance metadata
        """

        # Calculate total count across all vehicle types
        total_count = sum(self.tracking_state.total_counts.values())

        # Create counts dictionary with string keys (easier for UI)
        counts_by_type = {
            vehicle_type.name.lower(): count
            for vehicle_type, count in self.tracking_state.total_counts.items()
        }

        # Get current active tracking IDs per vehicle type
        current_tracking_ids = {}
        for vehicle_type in VehicleType:
            current_ids = [
                detection.vehicle_id
                for detection in self.tracking_state.current_detections
                if detection.vehicle_type == vehicle_type
            ]
            current_tracking_ids[vehicle_type.name.lower()] = current_ids

        # Compile comprehensive results
        results = {
            # Main statistics
            'total_count': total_count,
            'counts_by_type': counts_by_type,

            # Current frame data
            'current_detections': [
                {
                    'id': det.vehicle_id,
                    'type': det.vehicle_type.name.lower(),
                    'confidence': round(det.confidence, 3),
                    'bbox': det.bbox,
                    'center': det.center_point,
                    'timestamp': det.timestamp
                }
                for det in self.tracking_state.current_detections
            ],

            # Tracking information
            'tracking_ids': current_tracking_ids,

            # Performance and metadata
            'frame_info': {
                'frames_processed': self.tracking_state.frames_processed,
                'detections_in_frame': len(self.tracking_state.current_detections),
                'last_update': self.tracking_state.last_update_timestamp
            }
        }

        return results

    def reset_tracking(self):
        """
        Reset all tracking state and counters.

        Useful when starting analysis of a new video or resetting the system.
        """
        self.tracking_state = VehicleTrackingState()
        print("🔄 Vehicle tracking state reset")

    def get_statistics_summary(self) -> Dict[str, Any]:
        """
        Get a summary of tracking statistics without processing a new frame.

        Returns:
            Dictionary with current statistics and performance metrics
        """
        if self.use_line_crossing and self.line_crossing:
            crossing_stats = self.line_crossing.get_crossing_statistics()
            return {
                'total_vehicles': crossing_stats['total_crossings'],
                'breakdown': crossing_stats['crossings_by_type'],
                'frames_processed': self.tracking_state.frames_processed,
                'counting_method': 'line_crossing'
            }
        else:
            total_count = sum(self.tracking_state.total_counts.values())

            return {
                'total_vehicles': total_count,
                'breakdown': {
                    vehicle_type.name.lower(): count
                    for vehicle_type, count in self.tracking_state.total_counts.items()
                },
                'frames_processed': self.tracking_state.frames_processed,
                'active_tracks': len(self.tracking_state.current_detections)
            }


# Wrapper Functions for Different Use Cases
# =========================================

def track_vehicles_in_single_frame(frame: np.ndarray,
                                   model_path: str = "models/yolo11s.pt",
                                   confidence_threshold: float = 0.6,
                                   enable_enhancement: bool = False) -> Dict[str, Any]:
    """
    Convenience function to track vehicles in a single frame.

    This function creates a new tracker, processes one frame, and returns results.
    Useful for one-off detections or testing.

    Args:
        frame: Input image frame
        model_path: Path to YOLO model
        confidence_threshold: Minimum detection confidence
        enable_enhancement: Toogle parameter to activate the adaptive frame enhancer

    Returns:
        Tracking results dictionary
    """
    tracker = VehicleTracker(model_path, confidence_threshold)
    return tracker.track_vehicles_in_frame(frame, enable_enhancement)


def run_tracking_on_video(video_path: str,
                          model_path: str = "models/yolo11s.pt",
                          display_results: bool = True,
                          max_frames: Optional[int] = None,
                          enable_enhancement: bool = False,
                          camera_name: str = "no_camera",
                          use_line_crossing: bool = True) -> VehicleTracker:
    """
    Run vehicle tracking on a complete video file.

    This function provides a complete video processing pipeline while using
    the modular tracking logic internally.

    Args:
        video_path: Path to video file or stream URL
        model_path: Path to YOLO model file
        display_results: Whether to show real-time visualization
        max_frames: Maximum frames to process (None for entire video)
        enable_enhancement: Toogle parameter to activate the adaptive frame enhancer

    Returns:
        VehicleTracker instance with complete tracking state
    """

    # Initialize video capture
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    delay = int(1000 / fps) if fps > 0 else 30

    print(f"🎥 Processing video: {video_path}")
    print(f"📊 Video info: {total_frames} frames at {fps:.1f} FPS")

    # Initialize tracker
    tracker = VehicleTracker(model_path, use_line_crossing=use_line_crossing)

    if use_line_crossing:
        print("🚦 Line-crossing counting mode enabled!")
        print("📏 Please define the counting line...")

        # Get first frame for line definition
        success, first_frame = cap.read()
        if success:
            if tracker.setup_counting_line(first_frame):
                print("✅ Counting line defined successfully!")
                # Reset video to beginning
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            else:
                print("❌ Line definition cancelled. Switching to ID-based counting.")
                tracker.use_line_crossing = False
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        else:
            print("❌ Could not read first frame. Switching to ID-based counting.")
            tracker.use_line_crossing = False

    if enable_enhancement:
        print("="*30)
        print("🎨 Adaptive enhancement enabled!")
        print("="*30)

    frame_count = 0

    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("✅ Video processing complete")
                break

            frame_count += 1

            # Process frame through tracker
            tracking_data = tracker.track_vehicles_in_frame(
                frame, frame_count, enable_enhancement)

            # Display results if requested
            if display_results:
                annotated_frame = _draw_tracking_annotations(
                    frame, tracking_data, tracker)
                cv2.imshow("Vehicle Tracking", annotated_frame)

                # Check for exit key
                if cv2.waitKey(delay) & 0xFF == ord('q'):
                    print("🛑 Processing stopped by user")
                    break

            # Check max frames limit
            if max_frames and frame_count >= max_frames:
                print(f"🎯 Reached maximum frame limit: {max_frames}")
                break

            # Progress update
            if frame_count % 100 == 0:
                stats = tracker.get_statistics_summary()
                method = stats.get('counting_method', 'unknown')
                print(
                    f"📈 Frame {frame_count}: {stats['total_vehicles']} vehicles ({method})")

    finally:
        # Cleanup
        cap.release()
        if display_results:
            cv2.destroyAllWindows()

    # Print final statistics
    final_stats = tracker.get_statistics_summary()

    counting_method = final_stats.get('counting_method', 'unknown')
    print(f"\n📊 Final Statistics ({counting_method.upper()}):")
    print(f"   Total vehicles: {final_stats['total_vehicles']}")
    for vehicle_type, count in final_stats['breakdown'].items():
        print(f"   {vehicle_type.capitalize()}s: {count}")
    print(f"   Frames processed: {final_stats['frames_processed']}")

    # Generate vehicle count plot
    print("\n📈 Generating vehicle count plot...")
    try:
        from plotter import TrafficPlotter
        plotter = TrafficPlotter()
        plotter.plot_vehicle_counts(camera_name, final_stats)
        print("✅ Vehicle count plot generated successfully!")
    except Exception as e:
        print(f"⚠️ Failed to generate vehicle count plot: {e}")

    return tracker


def _draw_tracking_annotations(frame: np.ndarray, tracking_data: Dict[str, Any], tracker: VehicleTracker = None) -> np.ndarray:
    """
    Draw tracking annotations on a frame for visualization.
    Now supportsacounting line visualization

    Args:
        frame: Input frame
        tracking_data: Tracking results from VehicleTracker

    Returns:
        Annotated frame with bounding boxes and statistics
    """
    annotated_frame = frame.copy()

    # Colors for different vehicle types (BGR format)
    colors = {
        'car': (0, 255, 0),        # Green
        'motorcycle': (255, 0, 0),  # Blue
        'bus': (0, 165, 255),      # Orange
        'truck': (0, 0, 255)       # Red
    }

    # Draw bounding boxes and labels for current detections
    for detection in tracking_data['current_detections']:
        x1, y1, x2, y2 = detection['bbox']
        vehicle_type = detection['type']
        vehicle_id = detection['id']
        confidence = detection['confidence']

        color = colors.get(vehicle_type, (128, 128, 128))  # Default gray

        # Draw bounding box
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)

        # Draw label with ID and confidence
        label = f"{vehicle_type.upper()} #{vehicle_id} ({confidence:.2f})"
        label_size = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]

        # Draw label background
        cv2.rectangle(annotated_frame,
                      (x1, y1 - label_size[1] - 10),
                      (x1 + label_size[0], y1),
                      color, -1)

        # Draw label text
        cv2.putText(annotated_frame, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if tracker and tracker.use_line_crossing and tracker.line_crossing:
            annotated_frame = tracker.line_crossing.draw_counting_line(
                annotated_frame)

    # Draw statistics panel
    _draw_statistics_panel(annotated_frame, tracking_data, tracker)

    return annotated_frame


"""
def _draw_statistics_panel(frame: np.ndarray, tracking_data: Dict[str, Any]):
    '''Draw statistics panel on the frame.'''

    # Panel background
    panel_height = 120
    cv2.rectangle(frame, (10, 10), (350, panel_height), (0, 0, 0), -1)
    cv2.rectangle(frame, (10, 10), (350, panel_height), (255, 255, 255), 2)

    # Title
    cv2.putText(frame, "Vehicle Tracking Statistics", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Total count
    total_text = f"Total Vehicles: {tracking_data['total_count']}"
    cv2.putText(frame, total_text, (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Breakdown by type
    y_offset = 80
    for vehicle_type, count in tracking_data['counts_by_type'].items():
        if count > 0:  # Only show types with detections
            type_text = f"{vehicle_type.capitalize()}s: {count}"
            cv2.putText(frame, type_text, (20, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += 20
"""


def _draw_statistics_panel(frame: np.ndarray, tracking_data: Dict[str, Any],
                           tracker: VehicleTracker = None):
    """Draw statistics panel on the frame."""

    # Panel background - make it bigger for line-crossing info
    panel_height = 140 if (tracker and tracker.use_line_crossing) else 120
    cv2.rectangle(frame, (10, 10), (400, panel_height), (0, 0, 0), -1)
    cv2.rectangle(frame, (10, 10), (400, panel_height), (255, 255, 255), 2)

    method = "Line-Crossing" if (
        tracker and tracker.use_line_crossing) else "ID-Based"
    cv2.putText(frame, f"Vehicle Tracking ({method})", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Total count
    total_text = f"Total Vehicles: {tracking_data['total_count']}"
    cv2.putText(frame, total_text, (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Breakdown by type
    y_offset = 80
    for vehicle_type, count in tracking_data['counts_by_type'].items():
        if count > 0:  # Only show types with detections
            type_text = f"{vehicle_type.capitalize()}s: {count}"
            cv2.putText(frame, type_text, (20, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += 20

    if tracker and tracker.use_line_crossing:
        line_info = tracking_data.get('line_crossing_info', {})
        if line_info.get('line_defined', False):
            cv2.putText(frame, "✓ Counting Line Active", (220, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        else:
            cv2.putText(frame, "✗ No Counting Line", (220, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)


# Example usage and testing
if __name__ == "__main__":
    """
    Example usage demonstrating different ways to use the vehicle tracking module.
    """

    # Example 1: Track vehicles in a video file with display
    print("🚀 Starting vehicle tracking demonstration...")

    # Replace with your video path
    video_path = "videos/test_video3.mp4"

    try:
        # Run tracking on video with visualization
        tracker = run_tracking_on_video(
            video_path=video_path,
            model_path="models/yolo11l.pt",
            display_results=True,
            max_frames=1000,  # Process first 100 frames for demo
            enable_enhancement=False,
            use_line_crossing=True
        )

        # Get final statistics
        stats = tracker.get_statistics_summary()
        print(
            f"\n🎯 Demo completed! Detected {stats['total_vehicles']} vehicles total.")

    except Exception as e:
        print(f"❌ Error running demo: {e}")
        print("💡 Please update the video_path variable with a valid video file.")
