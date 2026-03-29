# Vision-based Traffic Scene Surveillance (VbTSS)

A desktop application for near real-time traffic analysis using computer vision. It detects and tracks vehicles, estimates speeds, generates heatmaps, and counts vehicles — from local video files or live traffic camera streams.

---

## Requirements

- Python 3.10 or 3.11
- Windows or macOS (recommended — see [Linux note](#linux) below)

---

## Setup

**1. Clone the repository**

```bash
git clone <repo-url>
cd BP_VbTSS_Group6
```

**2. Create and activate a virtual environment**

macOS / Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Launch the application**

```bash
python init.py
```

---

## How to use

The application is built around a **calibration-first** workflow. Before running any analysis, you need to calibrate the camera you want to analyse.

### Step 1 — Calibrate a camera

1. Click **"Calibrate New Camera"** in the main window
2. Select a video file from your machine or enter a stream URL
3. Choose a calibration method:
   - **Automatic** — the system detects lane markings using the built-in lane detection model
   - **Manual** — you draw lane boundaries directly on the video frame
4. If calibration succeeds, the camera appears in the **Calibration Manager** dashboard

Calibration data is saved to `cameras/` and reused in future sessions — you only need to calibrate once per camera.

### Step 2 — Run an analysis mode

Double-click a calibrated camera in the dashboard, then choose one of the following modes:

| Mode                   | What it does                                                        |
| ---------------------- | ------------------------------------------------------------------- |
| **Speed Estimation**   | Tracks vehicles and estimates their speed using lane geometry       |
| **Vehicle Tracking**   | Detects and tracks vehicles frame by frame with class labels        |
| **Heatmap Generation** | Builds a density heatmap showing where vehicles spend the most time |
| **Vehicle Counting**   | Counts vehicles crossing a defined line                             |
| **Data Visualization** | Plots and exports recorded speed and count data                     |

### Step 3 — View results

- Plots are saved to `plots/`
- Speed records are saved to `speeds/`
- Follow any on-screen instructions within each mode

---

## Live camera streams

`test_streams.json` contains a set of pre-configured California DOT traffic camera stream URLs you can use directly without a local video file.

---

## Module documentation

Detailed documentation for each module is in the `Documentation/` folder:

- `vehicle_tracking_docs.md`
- `speed_estimation_docs.md`
- `lane_detection_system_documentation.md`
- `heatmap_system_docs.md`
- `enhancement_system_docs.md`

---

## Linux

The application runs on Ubuntu 24.04 but requires manual configuration. OpenCV and PyQt5 both bundle Qt and can conflict when loaded together, causing GUI components (`cv2.imshow`, PyQt5 windows) to crash or not render.

To resolve this on Linux, replace `opencv-python` with `opencv-python-headless` after installing dependencies:

```bash
pip install -r requirements.txt
pip uninstall opencv-python
pip install opencv-python-headless
```

Windows and macOS are recommended for a hassle-free experience.
