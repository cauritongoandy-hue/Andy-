"""Detect, track and count road vehicles with YOLO and ByteTrack."""

import argparse
import tempfile
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO


# COCO class IDs: car=2, motorcycle=3, bus=5, truck=7.
VEHICLE_CLASSES = [2, 3, 5, 7]
BASE_WIDTH, BASE_HEIGHT = 848, 480
LEFT_ROAD = [(0, 480), (410, 480), (360, 120), (210, 120)]
RIGHT_ROAD = [(440, 480), (848, 480), (820, 120), (520, 120)]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input video path.")
    parser.add_argument("--output", default="vehicle_count_output.mp4")
    parser.add_argument("--weights", default="yolov8n.pt",
                        help="Ultralytics model weights, e.g. yolov8n.pt.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--stride", type=int, default=2,
                        help="Process every Nth frame; 1 processes all frames.")
    parser.add_argument("--confidence", type=float, default=0.20)
    parser.add_argument("--iou", type=float, default=0.60)
    parser.add_argument("--min-box-area", type=int, default=700)
    parser.add_argument("--line-y", type=float, default=300 / 480,
                        help="Counting-line vertical position as a fraction of video height.")
    parser.add_argument("--offset", type=float, default=30 / 480,
                        help="Crossing tolerance as a fraction of video height.")
    parser.add_argument("--track-buffer", type=int, default=90)
    parser.add_argument("--show", action="store_true", help="Display a live preview.")
    parser.add_argument("--draw-roi", action="store_true")
    return parser.parse_args()


def scale_polygon(points, sx, sy):
    return [(int(x * sx), int(y * sy)) for x, y in points]


def point_in_any_polygon(x, y, polygons):
    for polygon in polygons:
        contour = np.asarray(polygon, dtype=np.int32).reshape((-1, 1, 2))
        if cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0:
            return True
    return False


def write_tracker_config(track_buffer):
    config = {
        "tracker_type": "bytetrack",
        "track_high_thresh": 0.5,
        "track_low_thresh": 0.1,
        "new_track_thresh": 0.6,
        "track_buffer": int(track_buffer),
        "match_thresh": 0.8,
        "fuse_score": True,
    }
    handle = tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", encoding="utf-8", delete=False
    )
    with handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    return Path(handle.name)


def main():
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video not found: {input_path}")
    if args.stride < 1 or args.imgsz < 1 or args.track_buffer < 1:
        raise ValueError("Stride, image size and track buffer must be positive.")

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps > 1 else 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if width <= 0 or height <= 0:
        raise RuntimeError("Could not determine input video dimensions.")

    sx, sy = width / BASE_WIDTH, height / BASE_HEIGHT
    roi_polygons = [
        scale_polygon(LEFT_ROAD, sx, sy),
        scale_polygon(RIGHT_ROAD, sx, sy),
    ]
    line_y = int(args.line_y * height)
    offset = int(args.offset * height)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_fps = fps / args.stride
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"),
        output_fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {output_path}")

    tracker_config = write_tracker_config(args.track_buffer)
    previous_y = {}
    counted_down, counted_up = set(), set()
    count_down = count_up = 0
    processed = 0

    try:
        model = YOLO(args.weights)
        results = model.track(
            source=str(input_path),
            tracker=str(tracker_config),
            persist=True,
            imgsz=args.imgsz,
            conf=args.confidence,
            iou=args.iou,
            classes=VEHICLE_CLASSES,
            stream=True,
            vid_stride=args.stride,
            device="cpu",
            half=False,
            verbose=False,
        )

        for result in results:
            processed += 1
            frame = result.orig_img.copy()

            if args.draw_roi:
                for polygon in roi_polygons:
                    points = np.asarray(polygon, dtype=np.int32)
                    cv2.polylines(frame, [points], True, (0, 255, 255), 2)

            cv2.line(frame, (0, line_y), (width, line_y), (255, 0, 0), 2)
            boxes = result.boxes

            if boxes is not None and len(boxes) > 0 and boxes.id is not None:
                xyxy = boxes.xyxy.cpu().numpy()
                ids = boxes.id.cpu().numpy().astype(int)
                confidences = boxes.conf.cpu().numpy()

                for box, track_id, confidence in zip(xyxy, ids, confidences):
                    x1, y1, x2, y2 = map(int, box)
                    if (x2 - x1) * (y2 - y1) < args.min_box_area:
                        continue

                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    if not point_in_any_polygon(center_x, center_y, roi_polygons):
                        continue

                    if track_id in previous_y:
                        old_y = previous_y[track_id]
                        if old_y < line_y <= center_y:
                            if abs(center_y - line_y) <= offset and track_id not in counted_down:
                                counted_down.add(track_id)
                                count_down += 1
                        elif old_y > line_y >= center_y:
                            if abs(old_y - line_y) <= offset and track_id not in counted_up:
                                counted_up.add(track_id)
                                count_up += 1
                    previous_y[track_id] = center_y

                    color = (0, 255, 0) if (
                        track_id in counted_up or track_id in counted_down
                    ) else (255, 255, 0)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        frame, f"ID {track_id} {confidence:.2f}",
                        (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, color, 2, cv2.LINE_AA
                    )

            cv2.rectangle(frame, (0, 0), (width, 75), (0, 0, 0), -1)
            cv2.putText(
                frame, f"Down: {count_down}", (25, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 100, 255), 2
            )
            cv2.putText(
                frame, f"Up: {count_up}", (width - 200, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 255, 100), 2
            )
            writer.write(frame)

            if args.show:
                cv2.imshow("YOLO vehicle counting - ESC to exit", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break

            if processed % 100 == 0:
                print(
                    f"Processed: {processed} | down={count_down} | up={count_up}"
                )
    finally:
        writer.release()
        cv2.destroyAllWindows()
        tracker_config.unlink(missing_ok=True)

    print(f"Output video: {output_path}")
    print(f"Frames processed: {processed} of approximately {frame_count}")
    print(f"Down: {count_down} | Up: {count_up}")


if __name__ == "__main__":
    main()
