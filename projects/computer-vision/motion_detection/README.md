# Motion Detection and Background Subtraction

This project compares three classical computer-vision approaches for detecting motion in a video:

- **Frame differencing:** compares consecutive grayscale frames.
- **KNN background subtraction:** estimates the background using a K-nearest-neighbors model.
- **MOG2 background subtraction:** uses a Gaussian-mixture background model.

The masks are filtered with thresholding and morphological operations. Contours above a configurable area are highlighted with bounding boxes.

## Requirements

From the repository root:

```bash
pip install -r requirements.txt
```

## Run

```bash
python projects/computer-vision/motion_detection/motion_detection.py --input path/to/video.mp4
```

Optional parameters:

```bash
python projects/computer-vision/motion_detection/motion_detection.py --input video.mp4 --min-area 900 --threshold 30
```

Press **s** or **q** to exit the windows.

## Notes and limitations

- Provide your own video file; video files are not included in this repository.
- Results depend on lighting changes, camera movement, shadows and scene dynamics.
- KNN and MOG2 are background-subtraction algorithms, not supervised machine-learning models trained on a labeled dataset.
- The script is intended as an educational comparison and may need parameter tuning for a particular video.
