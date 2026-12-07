# Andy Cauritongo | Engineering & Python Portfolio

Electronic engineering projects focused on industrial data processing, sensor fusion and computer vision.

## Projects

### 1. Industrial sensor data fusion
A Streamlit application for exploring industrial process data, grouping correlated signals and generating representative signals with robust statistical indicators and interactive visualizations.

- **Main file:** [app_andy_v2.py](app_andy_v2.py)
- **Dataset:** [dataset_distill.xlsx](dataset_distill.xlsx)
- **Technologies:** Python, NumPy, Pandas, Streamlit, Plotly.

This is a data-processing and sensor-fusion prototype, not a trained or production-deployed machine-learning model.

### 2. Computer vision

| Project | Main techniques |
|---|---|
| [CSRT object tracking](projects/computer-vision/object_tracking/README.md) | OpenCV, ROI selection, visual tracking |
| [Motion detection](projects/computer-vision/motion_detection/README.md) | Frame differencing, KNN, MOG2, morphology |
| [Face detection and LBPH recognition](projects/computer-vision/face_recognition/README.md) | Haar cascades, LBPH, labeled image datasets |
| [Vehicle detection and counting](projects/computer-vision/vehicle_counting/README.md) | YOLOv8, ByteTrack, ROI filtering, directional counting |

## Repository structure

```text
.
├── app_andy_v2.py
├── dataset_distill.xlsx
├── projects/
│   └── computer-vision/
│       ├── object_tracking/
│       ├── motion_detection/
│       ├── face_recognition/
│       └── vehicle_counting/
├── requirements.txt
└── .gitignore
```

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The YOLO vehicle-counting example uses a separate environment because Ultralytics and OpenCV-contrib may install competing OpenCV packages. In a second virtual environment, install its dedicated dependencies:

```bash
pip install -r requirements-yolo.txt
```

## Run

Industrial sensor dashboard:

```bash
streamlit run app_andy_v2.py
```

CSRT object tracker (webcam):

```bash
python projects/computer-vision/object_tracking/tracking_csrt.py
```

Motion detection:

```bash
python projects/computer-vision/motion_detection/motion_detection.py --input path/to/video.mp4 --show
```

Train LBPH face recognition (use a local dataset with permission):

```bash
python projects/computer-vision/face_recognition/train_lbph.py --dataset path/to/dataset
```

Predict on an image:

```bash
python projects/computer-vision/face_recognition/predict_lbph.py --image path/to/image.jpg
```

YOLO vehicle counting:

```bash
python projects/computer-vision/vehicle_counting/vehicle_count.py --input path/to/traffic.mp4 --show
```

## Skills demonstrated

- Python scripting and application development
- Data loading, cleaning, numerical processing and correlation analysis
- Robust statistics and interactive visualization
- OpenCV image/video processing, object tracking and background subtraction
- Classical face detection and LBPH recognition
- Pretrained object detection, multi-object tracking and line-crossing logic
- CLI configuration, dependency management and project documentation

## Scope and limitations

The computer-vision projects are educational prototypes. LBPH recognition is sensitive to image conditions and must not be treated as a reliable identity-verification system. YOLO uses pretrained weights and has not been fine-tuned or benchmarked in this repository. Vehicle counts depend on camera position, ROI geometry, tracking stability and line-crossing parameters. The sensor-fusion application is not represented as a trained ML model.

For a stronger ML engineering portfolio, the next step is a separate reproducible project that trains, validates and evaluates a model with documented metrics and leakage-safe data splits.

## Author

Andy Cauritongo  
[GitHub profile](https://github.com/cauritongoandy-hue)
