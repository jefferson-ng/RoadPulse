import sys
from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout,
                             QPushButton, QListWidget, QWidget, QLabel, QDialog,
                             QMessageBox, QInputDialog, QListWidgetItem, QComboBox, QLineEdit)
from PyQt5.QtCore import Qt
import json
import os
import glob

from lane_detection import LaneDetector
from speed_estimator import SpeedEstimator
from manual_lane_detction import ManualLaneDetector
from plotter import TrafficPlotter


class CameraCalibrationUI(QMainWindow):
    """Main window class for the Camera Calibration Manager UI."""

    def __init__(self):
        """Initialize the main window, directories and load camera data."""
        super().__init__()
        self.setWindowTitle("Camera Calibration Manager")
        self.setGeometry(100, 100, 800, 600)
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        self.cameras_dir = os.path.join(self.script_dir, "cameras")
        self.streams_file = os.path.join(self.script_dir, "saved_streams.json")
        os.makedirs(self.cameras_dir, exist_ok=True)
        os.makedirs("speeds", exist_ok=True)
        self.cameras = []
        self.load_camera_data()
        self.setup_ui()

    def setup_ui(self):
        """Set up all UI widgets, layouts and connect signals."""
        self.main_widget = QWidget()
        self.main_layout = QVBoxLayout()
        self.title_label = QLabel("Camera Calibration Manager")
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setStyleSheet(
            "font-size: 20px; font-weight: bold; margin-bottom: 15px;")
        self.camera_list = QListWidget()
        self.camera_list.setStyleSheet("font-size: 14px;")
        self.camera_list.itemDoubleClicked.connect(self.on_camera_selected)
        self.update_camera_list()
        self.button_layout = QHBoxLayout()
        self.calibrate_btn = QPushButton("➕ Calibrate New Camera")
        self.calibrate_btn.setStyleSheet("font-size: 14px; padding: 8px;")
        self.calibrate_btn.clicked.connect(self.calibrate_new_camera)
        self.delete_btn = QPushButton("🗑️ Delete Calibration")
        self.delete_btn.setStyleSheet(
            "font-size: 14px; padding: 8px; background-color: #ffcccc;")
        self.delete_btn.clicked.connect(self.delete_calibration)
        self.exit_btn = QPushButton("🚪 Exit")
        self.exit_btn.setStyleSheet(
            "font-size: 14px; padding: 8px; background-color: #ff9999;")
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
        """Load all saved camera calibration JSON files into self.cameras."""
        self.cameras = []
        for file_path in glob.glob(os.path.join(self.cameras_dir, "*_data.json")):
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                    if all(k in data for k in ['camera_name', 'video_path', 'lanes']):
                        data['filepath'] = file_path
                        data['filename'] = os.path.basename(file_path)
                        self.cameras.append(data)
            except Exception as e:
                print(f"Error loading {file_path}: {str(e)}")

    def update_camera_list(self):
        """Update the camera list widget with the loaded camera data."""
        self.camera_list.clear()
        for cam in self.cameras:
            method = cam.get('method', 'automatic')
            if method == "manual":
                method_str = "Manual calibration"
            else:
                method_str = "Automatic calibration"
            item_text = (f"{cam['camera_name']} ({method_str})\n"
                         f"Video: {os.path.basename(cam['video_path'])}")
            self.camera_list.addItem(item_text)

    def on_camera_selected(self, item):
        """Handle double-click on a camera item to open the operation dialog.

        Args:
            item (QListWidgetItem): The selected item from the list.
        """
        index = self.camera_list.row(item)
        camera = self.cameras[index]
        dialog = OperationDialog(camera, self)
        if dialog.exec_() == QDialog.Accepted:
            self.start_operation(
                camera, dialog.selected_mode, dialog.selected_csv, dialog.enhancement_enabled)

    def start_operation(self, camera, mode, csv_file=None, enhancement_enabled=False):
        """Start the selected operation (track, speed, or plot) for the camera.

        Args:
            camera (dict): The selected camera data.
            mode (str): The operation mode ('track', 'speed', 'plot').
            csv_file (str, optional): The CSV file for plotting, if needed.
            enhancement_enabled (bool, optional): Whether to enable video enhancement.
        """
        msg = QMessageBox()
        msg.setWindowTitle("Operation Started")
        msg.setText(f"Starting {mode} for:\n\n"
                    f"Camera: {camera['camera_name']}\n"
                    f"Video: {camera['video_path']}")
        msg.exec_()
        if mode == "track":
            import vehicle_tracking
            vehicle_tracking.run_tracking_on_video(
                camera['video_path'], "models/yolo11s.pt",
                enable_enhancement=enhancement_enabled,
                camera_name=camera['camera_name'])
        elif mode == "speed":
            speedEstimator = SpeedEstimator(camera["camera_name"])
            if hasattr(speedEstimator, "lane_type") and speedEstimator.lane_type == "manual":
                QMessageBox.information(
                    self, "Heatmap Info",
                    "Heatmap-Visualisierung ist nur mit automatischer Lane Detection verfügbar."
                )
            speedEstimator.run_speed_estimation_on_video(
                enable_enhancement=enhancement_enabled)
        elif mode == "plot":
            if not csv_file:
                QMessageBox.warning(
                    self, "No Results",
                    f"No result CSV file selected for camera {camera['camera_name']}.")
                return
            plotter = TrafficPlotter()
            plotter.plot_lane_stats(camera["camera_name"], csv_file)

    def calibrate_new_camera(self):
        """Open the calibration dialog, save new calibration and update the camera list."""
        streams = []
        if os.path.exists(self.streams_file):
            with open(self.streams_file, "r") as f:
                streams = json.load(f)
        dialog = CalibrateDialog(streams, self)
        if dialog.exec_() == QDialog.Accepted:
            video_path = dialog.video_path
            camera_name = dialog.camera_name
            method = dialog.method
            if video_path not in streams:
                streams.append(video_path)
                with open(self.streams_file, "w") as f:
                    json.dump(streams, f, indent=4)
            if method == "manual":
                detector = ManualLaneDetector()
                detector.annotate(camera_name, video_path)
            else:
                detector = LaneDetector()
                detector.annotate_lanes(camera_name, video_path)
            self.load_camera_data()
            self.update_camera_list()

    def delete_calibration(self):
        """Delete the selected camera calibration and optionally its collected data."""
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
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            data_reply = QMessageBox.question(
                self, "Delete Collected Data",
                f"Also delete all collected data (speeds & plots) for '{camera['camera_name']}'?",
                QMessageBox.Yes | QMessageBox.No
            )
            try:
                os.remove(camera['filepath'])

                if data_reply == QMessageBox.Yes:
                    speeds_dir = os.path.join("speeds", camera['camera_name'])
                    if os.path.exists(speeds_dir):
                        for f in os.listdir(speeds_dir):
                            os.remove(os.path.join(speeds_dir, f))
                        os.rmdir(speeds_dir)

                    plots_dir = os.path.join("plots", camera['camera_name'])
                    if os.path.exists(plots_dir):
                        for f in os.listdir(plots_dir):
                            os.remove(os.path.join(plots_dir, f))
                        os.rmdir(plots_dir)

                self.load_camera_data()
                self.update_camera_list()
            except Exception as e:
                QMessageBox.critical(
                    self, "Error", f"Failed to delete:\n{str(e)}"
                )


class OperationDialog(QDialog):
    """Dialog for selecting an operation to run for a selected camera."""

    def __init__(self, camera, parent=None):
        """Initialize the operation dialog.

        Args:
            camera (dict): The selected camera data.
            parent (QWidget, optional): The parent widget.
        """
        super().__init__(parent)
        self.setWindowTitle("Select Operation")
        self.selected_mode = None
        self.selected_csv = None
        layout = QVBoxLayout(self)
        label = QLabel("Select operation:")
        layout.addWidget(label)
        self.combo = QComboBox()
        self.combo.addItems(
            ["Vehicle Tracking & Stats", "Speed Estimation", "Plot Lane Stats"])
        layout.addWidget(self.combo)
        self.combo.currentIndexChanged.connect(self.on_operation_changed)
        self.csv_label = QLabel("Select a result run to plot:")
        self.csv_label.setVisible(False)
        layout.addWidget(self.csv_label)
        self.csv_list = QListWidget()
        self.csv_list.setVisible(False)
        layout.addWidget(self.csv_list)
        camera_name = camera["camera_name"]
        runs_dir = os.path.join("speeds", camera_name)
        csv_files = sorted([f for f in os.listdir(runs_dir) if f.endswith(
            '.csv')]) if os.path.exists(runs_dir) else []
        for csv in csv_files:
            self.csv_list.addItem(csv)
        btn_layout = QHBoxLayout()
        ok_btn = QPushButton("OK")
        cancel_btn = QPushButton("Cancel")
        btn_layout.addWidget(ok_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)
        ok_btn.clicked.connect(self.accept)
        cancel_btn.clicked.connect(self.reject)
        self.combo.setCurrentIndex(0)
        self.setup_enhancement_button()
        layout.addWidget(self.enhancement_button)

    def toggle_enhancement(self):
        """Toggle the enhancement mode on or off."""
        self.enhancement_enabled = not self.enhancement_enabled
        self.update_button_style()

    def setup_enhancement_button(self):
        """Set up the toggle button for video enhancement."""
        self.enhancement_button = QPushButton("✖️ Enhancement: OFF")
        self.enhancement_enabled = False
        self.enhancement_button.clicked.connect(self.toggle_enhancement)
        self.update_button_style()

    def update_button_style(self):
        """Update the enhancement button style based on current state."""
        if self.enhancement_enabled:
            self.enhancement_button.setText("🎨 Enhancement: ON")
            self.enhancement_button.setStyleSheet(
                "QPushButton {background-color: #4CAF50; color: white;}")
        else:
            self.enhancement_button.setText("✖️ Enhancement: OFF")
            self.enhancement_button.setStyleSheet(
                "QPushButton {background-color: #f44336; color: white;}")

    def on_operation_changed(self, idx):
        """Show or hide CSV selection widgets depending on selected operation.

        Args:
            idx (int): The index of the selected operation.
        """
        is_plot = (self.combo.currentIndex() == 2)
        self.csv_label.setVisible(is_plot)
        self.csv_list.setVisible(is_plot)

    def accept(self):
        """Accept the dialog and set selected mode and CSV if needed."""
        self.selected_mode = ["track", "speed", "plot"][self.combo.currentIndex()]
        if self.selected_mode == "plot":
            selected = self.csv_list.currentItem()
            if not selected:
                QMessageBox.warning(self, "No run selected",
                                    "Please select a result run to plot.")
                return
            self.selected_csv = selected.text()
        super().accept()


class CalibrateDialog(QDialog):
    """Dialog for calibrating a new camera."""

    def __init__(self, saved_streams, parent=None):
        """Initialize the calibration dialog.

        Args:
            saved_streams (list): Previously saved stream URLs.
            parent (QWidget, optional): The parent widget.
        """
        super().__init__(parent)
        self.setWindowTitle("Calibrate New Camera")
        self.video_path = None
        self.camera_name = None
        self.method = None
        layout = QVBoxLayout(self)
        label1 = QLabel("Select saved stream or enter new link:")
        layout.addWidget(label1)
        self.stream_combo = QComboBox()
        self.stream_combo.addItem("-- Enter new link --")
        for s in saved_streams:
            self.stream_combo.addItem(s)
        layout.addWidget(self.stream_combo)
        self.video_input = QLineEdit()
        layout.addWidget(self.video_input)
        self.info_label = QLabel("Note: Streams may be temporarily unavailable.")
        layout.addWidget(self.info_label)
        label2 = QLabel("Enter camera name:")
        layout.addWidget(label2)
        self.name_input = QLineEdit()
        layout.addWidget(self.name_input)
        label3 = QLabel("Select lane detection method:")
        layout.addWidget(label3)
        self.method_combo = QComboBox()
        self.method_combo.addItems(["manual", "automatic"])
        self.method_combo.setCurrentIndex(1)
        layout.addWidget(self.method_combo)
        btn_layout = QHBoxLayout()
        ok_btn = QPushButton("OK")
        cancel_btn = QPushButton("Cancel")
        btn_layout.addWidget(ok_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)
        ok_btn.clicked.connect(self.accept)
        cancel_btn.clicked.connect(self.reject)
        self.stream_combo.currentIndexChanged.connect(self.on_stream_changed)
        self.method_combo.currentIndexChanged.connect(self.on_method_changed)

    def on_stream_changed(self, idx):
        """Handle changes when a different stream is selected.

        Args:
            idx (int): Index of the selected stream.
        """
        if idx == 0:
            self.video_input.setEnabled(True)
        else:
            self.video_input.setText(self.stream_combo.currentText())
            self.video_input.setEnabled(False)

    def on_method_changed(self, idx):
        """Show information if manual method is selected.

        Args:
            idx (int): Index of the selected method.
        """
        method = self.method_combo.currentText()
        if method == "manual":
            QMessageBox.information(
                self, "Hinweis",
                "Heatmap-Visualisierung ist nur mit automatischer Lane Detection verfügbar. "
                "Resultiert in schlechterer Verkehrsanalyse."
            )

    def accept(self):
        """Validate input and accept the dialog if valid."""
        video = self.video_input.text().strip()
        name = self.name_input.text().strip()
        method = self.method_combo.currentText()
        if not video or not name:
            QMessageBox.warning(self, "Missing Information",
                                "Please enter both a video path and camera name.")
            return
        self.video_path = video
        self.camera_name = name
        self.method = method
        super().accept()


if __name__ == "__main__":
    """Entry point for launching the Camera Calibration Manager UI."""
    app = QApplication(sys.argv)
    window = CameraCalibrationUI()
    window.setWindowFlags(Qt.Window | Qt.WindowTitleHint |
                          Qt.WindowSystemMenuHint | Qt.WindowMinimizeButtonHint |
                          Qt.WindowMaximizeButtonHint | Qt.WindowCloseButtonHint)
    window.show()
    sys.exit(app.exec_())
