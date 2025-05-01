import cv2
import os
import json
from ultralytics import solutions

calib_dir = "calibrations"
files = [f for f in os.listdir(calib_dir) if f.endswith(".json")]

if not files:
    print("No calibration files found.")
    exit()

# --- List options ---
print("\nAvailable Calibrated Cameras:")
for i, fname in enumerate(files):
    print(f"{i + 1}. {fname.replace('calibration_', '').replace('.json', '')}")

choice = int(input("\nSelect a camera by number: ")) - 1
if choice < 0 or choice >= len(files):
    print("Invalid selection.")
    exit()

# --- Load chosen calibration ---
selected_file = os.path.join(calib_dir, files[choice])
with open(selected_file) as f:
    calib = json.load(f)

pixel_to_meter = calib["pixel_to_meter"]
video_path = calib["video_path"]

cap = cv2.VideoCapture(video_path)  # Open the video file
assert cap.isOpened(), "Error reading video file"

# Video writer
w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
video_writer = cv2.VideoWriter("speed_management.avi", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

# Initialize speed estimation object
speedestimator = solutions.SpeedEstimator(
    show=True,  # display the output
    model="yolo11n.pt",  # path to the YOLO11 model file.
    fps=fps,
    verbose=False,
    persist=True,
    tracker="botsort.yaml",       
    meter_per_pixel=pixel_to_meter,  
    classes=[0, 2],
)
delay = int(1000/fps)  # delay in milliseconds
# Process video
while cap.isOpened():
    success, im0 = cap.read()

    if not success:
        print("Video frame is empty or processing is complete.")
        break

    results = speedestimator(im0)
    print(results)  # access the output

    video_writer.write(results.plot_im)  # write the processed frame.
    
    if cv2.waitKey(delay) & 0xFF == ord("q"): # Wait for the delay and check if 'q' is pressed to exit
        break

cap.release()
video_writer.release()
cv2.destroyAllWindows()  # destroy all opened windows