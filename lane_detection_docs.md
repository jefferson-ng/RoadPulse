# Laned Detection System Documentation

## Usage for User
### Automatic
After Model show detected lanes, mark those which should actually be trackes. Save with ESC. 
Then choose region of interest. For that Mark 4 points on the image. First the bottom left of the wanted ROI, then bottom right, then top right and last top left.
The region of interest should have the width of all lanes detected and chosen.

### Manual
Place points for line in the middle of a lane

Left mouseclick: New Point for line
Right mouseclick: New lane
Z: Delete last point 
ESC: Save

Then choose region of interest. For that Mark 4 points on the image. First the bottom left of the wanted ROI, then bottom right, then top right and last top left.

## Saves
### Automatic
As json in folder cameras.
Attributes: 
    camera_name = Name of camera given by user
    video_pth = Stream path/link of camera
    method = "automatic"
    lanes = [[lane][lane]...] -> Each lane boundary as polygon
### Manual
As json in folder cameras.
Attributes: 
    camera_name = Name of camera given by User
    video_pth = Stream path/link of camera
    method = "manual"
    lanes = [[lane][lane]...] -> middle of lanes marked by User