import cv2
import json
import numpy as np
import os
from ultralytics import YOLO

class LaneDetector:
    """A class to detect/annotate lanes and give the user the option to choose which ones to use."""

    def __init__(self):
        # Self trained model
        self.model = YOLO('models/lane_model_v3.pt')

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

    def annotate_lanes(self, camera_name, video_path):
        """
        Detects and annotates lanes using a self-trained model.
        Displays the detected lanes on the frame and allows the user to select which ones to save.
        After selection, the user can draw an ROI (4 points), which is also saved in JSON.
        Also saves frame_shape and each selected lane as a list of [x, y] points (OpenCV format).

        Args:
            camera_name = Name of camera given by user
            video_path = Link or Path of wanted video/stream
        """
        frame = self.get_frame(video_path)
        if frame is None:
            return

        results = self.model(frame, verbose=False)
        polygons = []
        if results and results[0].masks and results[0].masks.xy is not None:
            polygons = [poly.astype(np.int32) for poly in results[0].masks.xy]

        selected_order = []
        window_name = 'Select Lanes'

        def click_event(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                for i, poly in enumerate(polygons):
                    if cv2.pointPolygonTest(poly, (x, y), False) >= 0:
                        if i in selected_order:
                            selected_order.remove(i)
                        else:
                            selected_order.append(i)

        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, click_event)

        selecting_lanes = True
        while selecting_lanes:
            display = frame.copy()
            for i, poly in enumerate(polygons):
                if i in selected_order:
                    idx = selected_order.index(i) + 1
                    cv2.fillPoly(display, [poly], (0, 255, 0))
                    moments = cv2.moments(poly)
                    if moments["m00"] != 0:
                        cx = int(moments["m10"] / moments["m00"])
                        cy = int(moments["m01"] / moments["m00"])
                        cv2.putText(display, str(idx), (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
                else:
                    cv2.polylines(display, [poly], isClosed=True, color=(0, 255, 0), thickness=2)
            tip_text = "Leftclick: Select/Deselect Lane | ESC: Cancel | Enter: Save Selection"
            scale = max(display.shape[1], display.shape[0]) / 1280
            cv2.putText(display, tip_text, (int(display.shape[1]*0.02), int(display.shape[0]*0.97)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255,255,255), 2)
            cv2.imshow(window_name, display)
            key = cv2.waitKey(20) & 0xFF
            if key == 27:
                cv2.destroyWindow(window_name)
                return
            elif key == 13:
                selecting_lanes = False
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
                cv2.putText(temp, f"ROI-Lenght in meters: {roi_length_input}_", (int(temp.shape[1]*0.02), int(temp.shape[0]*0.05)), cv2.FONT_HERSHEY_SIMPLEX, scale*1.2, (0,0,255), 2)
                roi_tip = "Numbers and . | Backspace: Delete | Enter: Save | ESC: Cancel | P: Toggle Preview"
                cv2.putText(temp, roi_tip, (int(temp.shape[1]*0.02), int(temp.shape[0]*0.97)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255,255,255), 2)
            elif len(roi_points) < 4:
                roi_tip = "Leftclick: Set Point | Z: Undo | ESC: Cancel | P: Toggle Preview"
                cv2.putText(temp, roi_tip, (int(temp.shape[1]*0.02), int(temp.shape[0]*0.97)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255,255,255), 2)
            else:
                roi_tip = "Enter: Close ROI and enter length | Z: Undo | ESC: Cancel | P: Toggle Preview"
                cv2.putText(temp, roi_tip, (int(temp.shape[1]*0.02), int(temp.shape[0]*0.97)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255,255,255), 2)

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

        saved_lanes = []
        for idx, poly_index in enumerate(selected_order):
            lane_data = {
                "id": idx + 1,
                "points": polygons[poly_index].tolist()
            }
            saved_lanes.append(lane_data)

        frame_shape = [frame.shape[0], frame.shape[1]]

        os.makedirs("cameras", exist_ok=True)
        output_path = f"cameras/{os.path.basename(camera_name)}_data.json"
        output_data = {
            "camera_name": camera_name,
            "video_path": video_path,
            "roi": roi_points,
            "roi_length": roi_length,
            "method": "automatic",
            "frame_shape": frame_shape,
            "lanes": saved_lanes,
        }
        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2)
        print(f"Saved {len(saved_lanes)} lanes, ROI, ROI length and frame_shape to {output_path}")