# Vehicle Detection, Tracking and Directional Counting

This project uses a pretrained Ultralytics YOLOv8 model to detect road vehicles, ByteTrack to associate detections across frames, polygonal regions of interest (ROI) to limit counting to road areas, and a virtual line to count directional crossings.

## Vehicle classes

The default COCO class IDs are car, motorcycle, bus and truck. The default model is `yolov8n.pt`; Ultralytics downloads the weights if they are not available locally.

## Requirements

Use a separate virtual environment for this project to avoid mixing the OpenCV package required by the CSRT/LBPH examples with the OpenCV dependency installed by Ultralytics.

```bash
pip install -r requirements-yolo.txt
```

## Run

```bash
python projects/computer-vision/vehicle_counting/vehicle_count.py --input path/to/video.mp4
```

Show the preview and ROI polygons:

```bash
python projects/computer-vision/vehicle_counting/vehicle_count.py --input traffic.mp4 --show --draw-roi
```

Change output path, processing stride or weights:

```bash
python projects/computer-vision/vehicle_counting/vehicle_count.py --input traffic.mp4 --output results/count.mp4 --stride 1 --weights yolov8n.pt
```

## Method

1. YOLO detects the configured vehicle classes.
2. ByteTrack assigns persistent track IDs across frames.
3. The center of each bounding box is checked against the road ROI polygons.
4. The track's vertical position is compared with the counting line.
5. Each track ID is counted once per direction.
6. An annotated video is written to the output path.

## Important configuration notes

- The default ROI polygons and line position are scaled from a reference frame of 848 × 480. They must be reviewed and adjusted for the camera angle and road geometry in your own video.
- The default execution device is CPU (`device="cpu"`, `half=False`). Processing stride trades temporal detail for speed.
- The tracker can lose or switch IDs when vehicles overlap or leave the scene. Counts are estimates, not ground truth.
- The line-crossing tolerance and ROI geometry affect the result; validate counts against manually labeled sample footage.
- This is transfer inference with pretrained YOLO weights, not a model trained from scratch in this repository. The weights are downloaded separately and are not committed here.
- Use traffic footage only when you have the right to process it and consider privacy requirements before sharing videos or outputs.
