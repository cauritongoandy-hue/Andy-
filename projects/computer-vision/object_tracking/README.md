# CSRT Object Tracking

A real-time object-tracking example using OpenCV's CSRT tracker and a webcam.

## How it works

1. Opens the default webcam.
2. Displays the first frame and lets the user select an object with the mouse.
3. Initializes a CSRT tracker with the selected region of interest (ROI).
4. Updates the object's bounding box on each subsequent frame.
5. Displays whether tracking is successful or has been lost.

## Requirements

From the repository root:

```bash
pip install -r requirements.txt
```

The `opencv-contrib-python` package is required for CSRT on common OpenCV Python builds. Avoid installing `opencv-python` and `opencv-contrib-python` together in the same environment because both provide the `cv2` module.

## Run

```bash
python projects/computer-vision/object_tracking/tracking_csrt.py
```

Select the object with the mouse and press Enter or Space to confirm. Press **s** or **q** to exit.

## Notes

- Uses the computer's default camera (device index 0).
- Performance depends on camera quality, lighting, object appearance and hardware.
- This is classical visual tracking, not a trained deep-learning detector.
