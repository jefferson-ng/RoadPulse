# Speed Estimation System Documentation

## Overview
The Speed Estimation System calculates the speed of a dectect object inside a pre defined region of interest. By mapping the region of interset on screen to a real world map,
it is possible to calculate the speed of a crossing car.

### Speed Estimator

**Purpose**: Speed calculation for traffic flow analysis

**Key Methods**:

-`run_speed_estimation(self, camera_name, video_path, roi, history_interval=10)`: Calculates speed of tracked objectsa and visualizes it

**Usage Example**:

```python
speedEstimator = SpeedEstimator()
speedEstimator.run_speed_estimation(camera['camera_name'], camera['video_path'], camera['roi'])
```

## Workflow
    