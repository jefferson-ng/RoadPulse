# Speed Estimation System Documentation

## Overview
The Speed Estimation System calculates the speed of a dectect object inside a pre defined region of interest. By mapping the region of interset on screen to a real world map,
it is possible to calculate the speed of a crossing car.

### Speed Estimator

**Purpose**: Speed calculation for traffic flow analysis

**Key Methods**:

-`run_speed_estimation_on_video(self, history_interval=10)`: Calculates speed of tracked objects and visualizes it
-`def estimate_speed(self, results, history_interval=10, fps=30):` Estimates speed of tracked objects and returns them

**Usage Example**:

```python
speedEstimator = SpeedEstimator(camera_name)
speedEstimator.run_speed_estimation_on_video()
```

```python
speedEstimator = SpeedEstimator(camera_name)
vehicleTracker = VehicleTracker()
result = vehicleTracker.track_vehicles_in_frame(frame)
speedEstimator.speed_estimation(result)
speedEstimator.save_final_speeds() // This only if detected speed of vehicles shall be saved.
```

## Workflow
    