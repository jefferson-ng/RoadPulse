# Heatmap System Documentation

## Overview  
The Heatmap System generates lane-specific heatmaps based on detected vehicle positions. Each vehicle assigned to a lane increases the heat value inside that lane’s polygon mask. The heatmap visualizes traffic flow density over time.

### Heatmap Generator

**Purpose**: Visual lane usage analysis and traffic flow monitoring.

**Key Methods**:

- `update_with_assignments(self, assignments)`: Updates the lane heatmaps with new bounding box–to–lane assignments.  
- `get_heatmap(self, lane_idx=None, color=True)`: Generates a heatmap for all lanes combined or a specific lane.  
- `overlay_on_frame(self, frame, lane_idx=None, alpha=0.6)`: Overlays the generated heatmap on the current video frame.

**Usage Example**:

```python
heatmapGen = HeatmapGenerator(camera_name)
heatmapGen.update_with_assignments(assignments)
heatmap = heatmapGen.get_heatmap()
frame_with_overlay = heatmapGen.overlay_on_frame(frame)
```

## Workflow

1. **Initialize**: Load lane polygons and masks from camera JSON file.  
2. **Update Heatmap**: For every detection, increase heat values inside the assigned lane’s area.  
3. **Decay**: Older heat fades over time using a decay factor.  
4. **Generate Output**: Get raw or colored heatmaps for single or all lanes.  
5. **Overlay**: Overlay the heatmap on the original frame for visual feedback.
