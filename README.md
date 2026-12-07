# Andy Cauritongo | Engineering & Python Portfolio

Electronic engineering projects focused on industrial data processing, sensor fusion and computer vision.

## Projects

### 1. Industrial sensor data fusion
A Streamlit application for exploring industrial process data, grouping correlated signals and generating representative signals. Includes robust statistical indicators and interactive visualizations.

- **Main file:** [app_andy_v2.py](app_andy_v2.py)
- **Dataset:** [dataset_distill.xlsx](dataset_distill.xlsx)
- **Technologies:** Python, NumPy, Pandas, Streamlit, Plotly, statistical processing.

This project is a data-processing and sensor-fusion prototype. It is not presented as a trained or production-deployed machine-learning model.

### 2. Computer vision

- **CSRT object tracking:** select an object in the video feed and track it frame by frame.
- **Motion detection:** compare consecutive frames and use KNN/MOG2 background subtraction to identify moving regions.

See the individual project folders for setup and usage.

## Repository structure

```text
.
├── app_andy_v2.py
├── dataset_distill.xlsx
├── projects/
│   └── computer-vision/
│       ├── object_tracking/
│       │   ├── tracking_csrt.py
│       │   └── README.md
│       └── motion_detection/
│           ├── motion_detection.py
│           └── README.md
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

## Run the projects

Industrial sensor dashboard:

```bash
streamlit run app_andy_v2.py
```

CSRT tracker (requires a webcam):

```bash
python projects/computer-vision/object_tracking/tracking_csrt.py
```

Motion detection (pass a video file):

```bash
python projects/computer-vision/motion_detection/motion_detection.py --input path/to/video.mp4
```

Press **s** or **q** to close the computer-vision windows.

## Skills demonstrated

- Python scripting and application development
- Data loading, cleaning and numerical processing
- Correlation analysis and hierarchical grouping
- Robust statistics for signal-quality assessment
- Interactive data visualization
- OpenCV video processing, object tracking and background subtraction
- Reproducible environment setup and project documentation

## Scope and next steps

The computer-vision examples use classical OpenCV methods; they do not train neural networks. The industrial project currently focuses on data fusion and exploratory analysis. Future work can add automated tests, command-line configuration, documented experiments and a separately evaluated machine-learning baseline.

## Author

Andy Cauritongo  
[GitHub profile](https://github.com/cauritongoandy-hue)
