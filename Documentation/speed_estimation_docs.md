# Speed Estimation System Documentation

## Overview  
The Speed Estimation System calculates the speed of a detected object inside a predefined region of interest (ROI). By mapping the ROI on screen to a real-world coordinate system, it is possible to calculate the speed of a crossing car.

### Speed Estimator

**Purpose**: Speed calculation for traffic flow analysis and lane-based congestion estimation

**Key Methods**:

- `run_speed_estimation_on_video(self, history_interval=5)`: Calculates and visualizes speed of tracked objects continuously in a video stream.
- `estimate_speed(self, results, history_interval=5, fps=30)`: Estimates speed of tracked objects for one frame and returns them.
- `save_final_speeds(self)`: Saves detected speeds and generates a lane plot.

**Usage Example**:

```python
speedEstimator = SpeedEstimator(camera_name)
speedEstimator.run_speed_estimation_on_video()
```

```python
speedEstimator = SpeedEstimator(camera_name)
vehicleTracker = VehicleTracker()
result = vehicleTracker.track_vehicles_in_frame(frame)
speeds = speedEstimator.estimate_speed(result)
speedEstimator.save_final_speeds()
```

## Workflow

1. **Initialize**: Load lane data, ROI, video source, and homography mapping.  
2. **Track Vehicles**: Use `VehicleTracker` to detect and track vehicles in each frame.  
3. **Assign Lanes**: Assign detected objects to lanes (polygons for automatic, lines for manual).  
4. **Check ROI**: Only vehicles inside ROI are considered for speed calculation.  
5. **Estimate Speed**: Calculate speed using world position changes over time.  
6. **Visualize**: Draw bounding boxes, lane info, speed, and optionally heatmaps.  
7. **Save**: When user confirms, save all speeds to CSV and plot lane stats.  
8. **Reset**: Clear data for next run.
