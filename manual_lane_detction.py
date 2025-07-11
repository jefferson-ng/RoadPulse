import cv2
import json
import numpy as np
import os

class ManualLaneDetector:
    """ A class to allow the user to mark lanes themselves """
    
    def __init__(self):
        self.lanes = [[]]
        self.current_lane = 0
        self.drawing = False
        self.roi = []

    def click_event(self, event, x, y, flags, param):
        """ 
        Method to handle left/right mouseclicks 
        
        Args:
            event: Type of event.
            x, y: x and y coodrinates of event on image.
            flags: 
            param: 
        """
        if event == cv2.EVENT_LBUTTONDOWN:
            self.lanes[self.current_lane].append((x, y))
            self.drawing = True
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.lanes.append([])
            self.current_lane += 1
            self.drawing = False

    def get_frame(self, video_path):
        """
        Read the first frame of the given video stream.
        Returns the frame, or None if loading fails.
        """
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"Could not open video/stream: {video_path}")
                return None
            ret, frame = cap.read()
            cap.release()
            if not ret or frame is None:
                print(f"Could not read frame from {video_path}")
                return None
            return frame
        except Exception as e:
            print(f"Exception while opening/reading video/stream: {video_path}")
            print(f"{type(e).__name__}: {e}")
            return None

    def annotate(self, camera_name, video_path):
        """ 
        This method annotates takes the first rame of a stream and lets the user annotate the frame 
        
        Args:
            camera_name = Name of camera given by user
            video_path = Link of stream/video of camera
        """
        self.lanes = [[]]
        self.current_lane = 0
        self.drawing = False

        frame = self.get_frame(video_path)

        clone = frame.copy()
        cv2.namedWindow("Manual Lane Annotation")
        cv2.setMouseCallback("Manual Lane Annotation", self.click_event)

        annotation_running = True
        while annotation_running:
            temp = clone.copy()
            for lane in self.lanes:
                if len(lane) >= 2:
                    cv2.polylines(temp, [np.array(lane, dtype=np.int32)], isClosed=False, color=(0, 255, 0), thickness=2)
                for point in lane:
                    cv2.circle(temp, point, 5, (0, 0, 255), -1)

            control_text = "Linksklick: Punkt setzen | Rechtsklick: Neue Lane | Z: Undo | ESC: Abbrechen | Enter: Speichern"
            cv2.putText(temp, control_text, (30, temp.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.imshow("Manual Lane Annotation", temp)
            key = cv2.waitKey(1)
            if key == 27:  # ESC
                cv2.destroyAllWindows()
                return
            elif key == ord('z') and self.lanes[self.current_lane]:
                self.lanes[self.current_lane].pop()
            elif key == 13:  # Enter
                annotation_running = False

        cv2.destroyAllWindows()
        
        roi_points = []
        roi_window = "Draw ROI (4 clicks)"
        roi_frame = frame.copy()
        input_mode = False
        roi_length_input = ""
        roi_length = None

        preview_img = cv2.imread("images/preview_roi.png", cv2.IMREAD_UNCHANGED)
        show_preview = True

        def roi_click(event, x, y, flags, param):
            if not input_mode and event == cv2.EVENT_LBUTTONDOWN and len(roi_points) < 4:
                roi_points.append([int(x), int(y)])

        cv2.namedWindow(roi_window)
        cv2.setMouseCallback(roi_window, roi_click)

        while True:
            temp = roi_frame.copy()
            for idx, pt in enumerate(roi_points):
                cv2.circle(temp, tuple(pt), 5, (0,0,255), -1)
                if idx > 0:
                    cv2.line(temp, tuple(roi_points[idx-1]), tuple(pt), (255,0,0), 2)
            if len(roi_points) == 4:
                cv2.line(temp, tuple(roi_points[3]), tuple(roi_points[0]), (255,0,0), 2)
            scale = max(temp.shape[1], temp.shape[0]) / 1280

            if show_preview and preview_img is not None:
                max_preview_width = 250
                scale_factor = max_preview_width / preview_img.shape[1]
                preview_width = int(preview_img.shape[1] * scale_factor)
                preview_height = int(preview_img.shape[0] * scale_factor)
                resized_preview = cv2.resize(preview_img, (preview_width, preview_height))

                x_offset = temp.shape[1] - preview_width
                y_offset = 0

                if resized_preview.shape[2] == 4:
                    alpha_s = resized_preview[:, :, 3] / 255.0
                    alpha_l = 1.0 - alpha_s
                    for c in range(0, 3):
                        temp[y_offset:y_offset+preview_height, x_offset:x_offset+preview_width, c] = (
                            alpha_s * resized_preview[:, :, c] +
                            alpha_l * temp[y_offset:y_offset+preview_height, x_offset:x_offset+preview_width, c]
                        )
                else:
                    temp[y_offset:y_offset+preview_height, x_offset:x_offset+preview_width] = resized_preview

            if input_mode:
                cv2.putText(temp, f"ROI-Länge in Metern: {roi_length_input}_", (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
                roi_control = "Numbers and . | Backspace: Delete | Enter: Save | ESC: Cancel | P: Toggle Preview"
                cv2.putText(temp, roi_control, (30, temp.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            elif len(roi_points) < 4:
                roi_control = "Leftclick: Set Point | Z: Undo | ESC: Cancel | P: Toggle Preview"
                cv2.putText(temp, roi_control, (30, temp.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            else:
                roi_control = "Enter: Close ROI and enter length | Z: Undo | ESC: Cancel | P: Toggle Preview"
                cv2.putText(temp, roi_control, (30, temp.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.imshow(roi_window, temp)
            key = cv2.waitKey(20) & 0xFF
            if not input_mode:
                if key == 27:
                    cv2.destroyWindow(roi_window)
                    return
                elif key == ord('z') and roi_points:
                    roi_points.pop()
                elif key == ord('p'):
                    show_preview = not show_preview
                elif key == 13 and len(roi_points) == 4:
                    input_mode = True
                    roi_length_input = ""
            else:
                if 48 <= key <= 57:
                    roi_length_input += chr(key)
                elif key == ord('.') or key == ord(','):
                    if '.' not in roi_length_input and ',' not in roi_length_input:
                        roi_length_input += '.'
                elif key == 8:
                    roi_length_input = roi_length_input[:-1]
                elif key == ord('p'):
                    show_preview = not show_preview
                elif key == 13:
                    try:
                        roi_length = float(roi_length_input.replace(',', '.'))
                    except Exception:
                        roi_length = None
                    if roi_length is not None:
                        break
                    else:
                        roi_length_input = ""
                elif key == 27:
                    cv2.destroyWindow(roi_window)
                    return
        cv2.destroyWindow(roi_window)

        if len(roi_points) != 4 or roi_length is None:
            print("ROI was not properly selected.")
            return    
        
        self.roi = roi_points

        frame_shape = [frame.shape[0], frame.shape[1]]

        self.save(camera_name, video_path, frame_shape, roi_length)
        

    def save(self, camera_name, video_path, frame_shape, roi_length):
        os.makedirs("cameras", exist_ok=True)
        output_path = os.path.join("cameras", f"{camera_name}_data.json")

        saved_lanes = []
        for idx, lane in enumerate(self.lanes):
            if lane:
                lane_data = {
                    "id": idx + 1,
                    "points": [list(p) for p in lane]
                }
                saved_lanes.append(lane_data)

        data = {
            "camera_name": camera_name,
            "video_path": video_path,
            "method": "manual",
            "roi": self.roi,
            "roi_length": roi_length,
            "frame_shape": frame_shape,
            "lanes": saved_lanes
        }

        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
