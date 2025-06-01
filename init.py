import sys
from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, 
                             QPushButton, QListWidget, QWidget, QLabel, QDialog, 
                             QMessageBox, QInputDialog)
from PyQt5.QtCore import Qt
import json
import os
import glob
import subprocess

class CameraCalibrationUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Camera Calibration Manager")
        self.setGeometry(100, 100, 800, 600)  # Slightly larger window
        
        # Path setup
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        self.calibrations_dir = os.path.join(self.script_dir, "calibrations")
        os.makedirs(self.calibrations_dir, exist_ok=True)
        
        # Camera data
        self.calibrated_cameras = []
        self.load_calibrations()
        
        # UI Setup
        self.setup_ui()
    
    def setup_ui(self):
        """Initialize all UI components"""
        self.main_widget = QWidget()
        self.main_layout = QVBoxLayout()
        
        # Title
        self.title_label = QLabel("Camera Calibration Manager")
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setStyleSheet("font-size: 20px; font-weight: bold; margin-bottom: 15px;")
        
        # Camera list
        self.camera_list = QListWidget()
        self.camera_list.setStyleSheet("font-size: 14px;")
        self.camera_list.itemDoubleClicked.connect(self.on_camera_selected)
        self.update_camera_list()
        
        # Buttons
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
        
        # Add components to main layout
        self.main_layout.addWidget(self.title_label)
        self.main_layout.addWidget(self.camera_list)
        self.main_layout.addLayout(self.button_layout)
        
        self.main_widget.setLayout(self.main_layout)
        self.setCentralWidget(self.main_widget)
    
    def load_calibrations(self):
        """Load all calibration files from the calibrations directory"""
        self.calibrated_cameras = []
        for file_path in glob.glob(os.path.join(self.calibrations_dir, "calibration_*.json")):
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                    # Validate required fields
                    if all(k in data for k in ['camera_name', 'video_path', 'pixel_to_meter']):
                        data['filepath'] = file_path
                        data['filename'] = os.path.basename(file_path)
                        self.calibrated_cameras.append(data)
                    else:
                        print(f"Invalid calibration file: {file_path}")
            except Exception as e:
                print(f"Error loading {file_path}: {str(e)}")
    
    def update_camera_list(self):
        """Update the list widget with current cameras"""
        self.camera_list.clear()
        for cam in self.calibrated_cameras:
            item_text = (f"{cam['camera_name']}\n"
                        f"Video: {os.path.basename(cam['video_path'])}\n"
                        f"Scale: {cam['pixel_to_meter']} px/m")
            self.camera_list.addItem(item_text)
    
    def on_camera_selected(self, item):
        """Handle when a camera is selected from the list"""
        index = self.camera_list.row(item)
        camera = self.calibrated_cameras[index]
        
        # Show operation dialog
        dialog = OperationDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            self.start_operation(camera, dialog.selected_mode)
    
    def start_operation(self, camera, mode):
        """Start tracking or speed estimation"""
        msg = QMessageBox()
        msg.setWindowTitle("Operation Started")
        msg.setText(f"Starting {mode} for:\n\n"
                   f"Camera: {camera['camera_name']}\n"
                   f"Video: {camera['video_path']}\n"
                   f"Scale: {camera['pixel_to_meter']} px/m")
        msg.exec_()
        
        if mode == "track":
            import trackCarCount
            trackCarCount.main(camera['video_path'])
            #subprocess.run(["python", "trackCarCount.py", camera['video_path']])
        elif mode == "speed":
            import speedDetection
            speedDetection.main(camera['video_path'], camera['pixel_to_meter'])
            #subprocess.run(["python", "speedDetection.py", camera['video_path'], str(camera['pixel_to_meter'])])

    def calibrate_new_camera(self):
        """Create a new camera calibration"""
        # Get video file path
        video_path, ok = QInputDialog.getText(
            self, "Video Path", "Enter a video stream path:")
        if not ok or not video_path:
            return
        
        # Get calibration parameters (in a real app, you'd run your calibration process)
        camera_name, ok = QInputDialog.getText(
            self, "Camera Name", "Enter camera name:")
        if not ok or not camera_name:
            return
        
        import calibration
        calibration.main(camera_name, video_path)

        import lane_detection
        lane_detection.annotate_lanes(camera_name, video_path)
        
        # Refresh UI
        self.load_calibrations()
        self.update_camera_list()
    
    def delete_calibration(self):
        """Delete selected calibration"""
        if not self.camera_list.selectedItems():
            QMessageBox.warning(self, "Error", "No camera selected")
            return
        
        index = self.camera_list.currentRow()
        camera = self.calibrated_cameras[index]
        
        reply = QMessageBox.question(
            self, "Confirm Delete",
            f"Delete calibration for:\n\n"
            f"Camera: {camera['camera_name']}\n"
            f"File: {camera['filename']}",
            QMessageBox.Yes | QMessageBox.No)
        
        if reply == QMessageBox.Yes:
            try:
                os.remove(camera['filepath'])
                self.load_calibrations()
                self.update_camera_list()
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to delete:\n{str(e)}")

class OperationDialog(QDialog):
    """Dialog to select tracking or speed estimation"""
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
        
        self.track_btn.clicked.connect(lambda: self.accept_with_mode("track"))
        self.speed_btn.clicked.connect(lambda: self.accept_with_mode("speed"))
        
        layout.addWidget(self.track_btn)
        layout.addWidget(self.speed_btn)
        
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