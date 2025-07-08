# Lane Detection System Documentation

## Overview  
The Lane Detection System provides two ways to define lane positions for speed estimation: **automatic detection** using a trained model or **manual drawing** by the user.

Both methods save lane data, region of interest (ROI), and frame details in a JSON file for later use in speed estimation.

## Usage for User

### Automatic Detection

1. The system shows detected lane polygons using the trained YOLO model.  
2. Click on lanes to select or deselect them for tracking.  
   - **Left click**: Select/Deselect a lane polygon  
   - **ESC**: Cancel selection  
   - **Enter**: Save selection  
3. Mark the ROI by clicking 4 points in order: bottom-left, bottom-right, top-right, top-left.  
   - ROI defines the real-world measurement area for speed calculation.  
4. After marking ROI, input the length of the ROI in meters.

### Manual Drawing

1. Draw lane lines by placing points in the center of each lane.  
   - **Left click**: Add point to current lane  
   - **Right click**: Start a new lane  
   - **Z**: Undo last point  
   - **ESC**: Cancel  
   - **Enter**: Save all drawn lanes  
2. After drawing lanes, mark the ROI with 4 points:  
   - Click points in order: bottom-left, bottom-right, top-right, top-left.  
3. Enter the ROI length in meters after ROI is closed.

## Saves

After finishing, both methods create a JSON in the `cameras` folder with:

- `camera_name`: User-defined name  
- `video_path`: Stream or video source path  
- `method`: `"automatic"` or `"manual"`  
- `lanes`:  
  - Automatic → list of selected polygons  
  - Manual → list of user-drawn line points  
- `roi`: 4 corner points of ROI  
- `roi_length`: ROI real-world length in meters  
- `frame_shape`: Image dimensions

## Example Classes

**Automatic**:
```python
laneDetector = LaneDetector()
laneDetector.annotate_lanes(camera_name, video_path)
```

**Manual**:
```python
manualDetector = ManualLaneDetector()
manualDetector.annotate(camera_name, video_path)
```
