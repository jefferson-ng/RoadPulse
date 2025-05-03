import cv2
import json
import os
from ultralytics import YOLO
import torch as t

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

video_path = calib["video_path"]

cap = cv2.VideoCapture(video_path) # Use the stream URL for RTSP or a local video file
assert cap.isOpened(), "Could not open YouTube stream."

model = YOLO("yolo11n.pt") # If you need to use a smaller model, use "yolo11m.pt" or even "yolo11s.pt"

fps = cap.get(cv2.CAP_PROP_FPS) # Get the frames per second of the video
delay = int(1000 / fps) # Calculate the delay between frames in milliseconds

totalCarsCount = 0 
saved_ids = [] # Array of ids, used to check if car is already counted

while cap.isOpened(): # Loop through the frames of the video/stream till it ends
    success, frame = cap.read() # Read the next frame
    if success:
        results = model.track(frame, tracker="botsort.yaml", verbose=False, persist=True, classes=2) # Track with the model: with no concole output, only track the class 2(cars), persist=True to keep the tracker alive, and use the bytetrack.yaml tracker
        ids = results[0].boxes.id
        if ids is not None:
            ids = ids.tolist()
        else:
            ids = []
        for id in ids: # Iterate through the ids of the detected objects and add to count if new
            if id not in saved_ids:
                saved_ids.append(id)
                totalCarsCount += 1 
        annotated_frame = results[0].plot() # Annotate the frame with the results
        cv2.putText(annotated_frame, f'Total Cars Count: {totalCarsCount}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2) # Add the total count to the frame
        cv2.imshow("YOLO Inference", annotated_frame) # Show the analyzed frame
        if cv2.waitKey(delay) & 0xFF == ord("q"): # Wait for the delay and check if 'q' is pressed to exit
           break
    else:
        break
cap.release()
cv2.destroyAllWindows()