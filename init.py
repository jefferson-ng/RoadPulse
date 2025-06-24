import sys
from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout,
                             QPushButton, QListWidget, QWidget, QLabel, QDialog,
                             QMessageBox, QInputDialog, QListWidgetItem)
from PyQt5.QtCore import Qt
import json
import os
import glob

from lane_detection import LaneDetector
from speed_estimator import SpeedEstimator
from manual_lane_detction import ManualLaneDetector
from plotter import TrafficPlotter


class CameraCalibrationUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Camera Calibration Manager")
        self.setGeometry(100, 100, 800, 600)

        # Path setup
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        self.cameras_dir = os.path.join(self.script_dir, "cameras")
        os.makedirs(self.cameras_dir, exist_ok=True)
        os.makedirs("speeds", exist_ok=True)

        # Camera data
        self.cameras = []
        self.load_camera_data()

        # UI Setup
        self.setup_ui()

    def setup_ui(self):
        self.main_widget = QWidget()
        self.main_layout = QVBoxLayout()

        self.title_label = QLabel("Camera Calibration Manager")
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setStyleSheet("font-size: 20px; font-weight: bold; margin-bottom: 15px;")

        self.camera_list = QListWidget()
        self.camera_list.setStyleSheet("font-size: 14px;")
        self.camera_list.itemDoubleClicked.connect(self.on_camera_selected)
        self.update_camera_list()

        self.button_layout = QHBoxLayout()

        self.calibrate_btn = QPushButton("➕ Calibrate New Camera")
        self.calibrate_btn.setStyleSheet("font-size: 14px; padding: 8px;")
        self.calibrate_btn.clicked.connect(self.calibrate_new_camera)

        self.delete_btn = QPushButton("🗑️ Delete Calibration")
        self.delete_btn.setStyleSheet("font-size: 14px; padding: 8px; background-color: #ffcccc;")
        self.delete_btn.clicked.connect(self.delete_calibration)

        self.exit_btn = QPushButton("🚪 Exit")
        self.exit_btn.setStyleSheet("font-size: 14px; padding: 8px; background-color: #ff9999;")
        self.exit_btn.clicked.connect(self.close)

        self.button_layout.addWidget(self.calibrate_btn)
        self.button_layout.addWidget(self.delete_btn)
        self.button_layout.addWidget(self.exit_btn)

        self.main_layout.addWidget(self.title_label)
        self.main_layout.addWidget(self.camera_list)
        self.main_layout.addLayout(self.button_layout)

        self.main_widget.setLayout(self.main_layout)
        self.setCentralWidget(self.main_widget)

    def load_camera_data(self):
        self.cameras = []
        for file_path in glob.glob(os.path.join(self.cameras_dir, "*_data.json")):
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                    if all(k in data for k in ['camera_name', 'video_path', 'lanes']):
                        data['filepath'] = file_path
                        data['filename'] = os.path.basename(file_path)
                        self.cameras.append(data)
                    else:
                        print(f"Invalid camera data file: {file_path}")
            except Exception as e:
                print(f"Error loading {file_path}: {str(e)}")

    def update_camera_list(self):
        self.camera_list.clear()
        for cam in self.cameras:
            item_text = (f"{cam['camera_name']}\n"
                         f"Video: {os.path.basename(cam['video_path'])}")
            self.camera_list.addItem(item_text)

    def on_camera_selected(self, item):
        index = self.camera_list.row(item)
        camera = self.cameras[index]

        dialog = OperationDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            self.start_operation(camera, dialog.selected_mode)

    def start_operation(self, camera, mode):
        msg = QMessageBox()
        msg.setWindowTitle("Operation Started")
        msg.setText(f"Starting {mode} for:\n\n"
                    f"Camera: {camera['camera_name']}\n"
                    f"Video: {camera['video_path']}")
        msg.exec_()

        if mode == "track":
            import vehicle_tracking
            vehicle_tracking.run_tracking_on_video(camera['video_path'])
        elif mode == "speed":
            speedEstimator = SpeedEstimator(camera["camera_name"])
            speedEstimator.run_speed_estimation_on_video()
        elif mode == "plot":
            camera_name = camera["camera_name"]
            runs_dir = os.path.join("speeds", camera_name)
            if not os.path.exists(runs_dir):
                QMessageBox.warning(self, "No Results", f"No results found for camera {camera_name}.")
                return
            csv_files = sorted([f for f in os.listdir(runs_dir) if f.endswith('.csv')])
            if not csv_files:
                QMessageBox.warning(self, "No Results", f"No result CSV files found for camera {camera_name}.")
                return
            
            run_dialog = QDialog(self)
            run_dialog.setWindowTitle("Select Result Run")
            vbox = QVBoxLayout()
            label = QLabel("Select a result run to plot:")
            vbox.addWidget(label)
            list_widget = QListWidget()
            for csv in csv_files:
                list_widget.addItem(QListWidgetItem(csv))
            vbox.addWidget(list_widget)
            ok_btn = QPushButton("Plot")
            ok_btn.setEnabled(False)
            vbox.addWidget(ok_btn)
            run_dialog.setLayout(vbox)
            def on_selection():
                ok_btn.setEnabled(bool(list_widget.selectedItems()))
            list_widget.itemSelectionChanged.connect(on_selection)
            def on_ok():
                run_dialog.accept()
            ok_btn.clicked.connect(on_ok)
            
            if run_dialog.exec_() == QDialog.Accepted:
                selected_items = list_widget.selectedItems()
                if not selected_items:
                    return
                csv_file = selected_items[0].text()
                plotter = TrafficPlotter()
                plotter.plot_lane_stats(camera_name, csv_file)
            


    def calibrate_new_camera(self):
        video_path, ok = QInputDialog.getText(self, "Video Path", "Enter a video stream path:")
        if not ok or not video_path:
            return

        camera_name, ok = QInputDialog.getText(self, "Camera Name", "Enter camera name:")
        if not ok or not camera_name:
            return

        method, ok = QInputDialog.getItem(
            self, "Lane Detection Method",
            "Select lane detection method:",
            ["manual", "automatic"],
            editable=False
        )
        if not ok:
            return

        if method == "manual":
            detector = ManualLaneDetector()
            detector.annotate(camera_name, video_path)
        else:
            detector = LaneDetector()
            detector.annotate_lanes(camera_name, video_path)

        self.load_camera_data()
        self.update_camera_list()

    def delete_calibration(self):
        if not self.camera_list.selectedItems():
            QMessageBox.warning(self, "Error", "No camera selected")
            return

        index = self.camera_list.currentRow()
        camera = self.cameras[index]

        reply = QMessageBox.question(
            self, "Confirm Delete",
            f"Delete calibration for:\n\n"
            f"Camera: {camera['camera_name']}\n"
            f"File: {camera['filename']}",
            QMessageBox.Yes | QMessageBox.No)

        if reply == QMessageBox.Yes:
            try:
                os.remove(camera['filepath'])
                self.load_camera_data()
                self.update_camera_list()
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to delete:\n{str(e)}")


class OperationDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Select Operation")
        self.setModal(True)

        layout = QVBoxLayout()
        self.setLayout(layout)

        label = QLabel("Select operation:")
        layout.addWidget(label)

        self.track_btn = QPushButton("Object Tracking")
        self.speed_btn = QPushButton("Speed Estimation")
        self.plot_btn = QPushButton("Plot Lane Stats")

        self.track_btn.clicked.connect(lambda: self.accept_with_mode("track"))
        self.speed_btn.clicked.connect(lambda: self.accept_with_mode("speed"))
        self.plot_btn.clicked.connect(lambda: self.accept_with_mode("plot"))

        layout.addWidget(self.track_btn)
        layout.addWidget(self.speed_btn)
        layout.addWidget(self.plot_btn)

        self.selected_mode = None

    def accept_with_mode(self, mode):
        self.selected_mode = mode
        self.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = CameraCalibrationUI()
    window.setWindowFlags(Qt.Window | Qt.WindowTitleHint |
                          Qt.WindowSystemMenuHint | Qt.WindowMinimizeButtonHint |
                          Qt.WindowMaximizeButtonHint | Qt.WindowCloseButtonHint)
    window.show()
    sys.exit(app.exec_())
