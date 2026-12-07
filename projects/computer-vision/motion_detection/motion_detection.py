"""Motion detection using frame differencing, KNN and MOG2 in OpenCV."""

import argparse

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare frame differencing and background subtraction methods."
    )
    parser.add_argument("--input", required=True, help="Path to an input video.")
    parser.add_argument("--min-area", type=int, default=700,
                        help="Minimum contour area to draw (default: 700).")
    parser.add_argument("--threshold", type=int, default=25,
                        help="Frame-difference threshold (default: 25).")
    return parser.parse_args()


def clean_mask(mask):
    """Remove shadows/noise and smooth the foreground mask."""
    _, binary = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
    binary = cv2.medianBlur(binary, 5)
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    return cv2.dilate(binary, kernel, iterations=2)


def draw_detections(frame, mask, min_area):
    """Highlight foreground pixels and draw boxes around large contours."""
    output = frame.copy()
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    overlay = np.zeros_like(output)
    overlay[mask > 0] = (0, 180, 0)
    output = cv2.addWeighted(output, 1.0, overlay, 0.35, 0)

    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        cv2.rectangle(output, (x, y), (x + width, y + height), (0, 255, 0), 2)

    return output


def main():
    args = parse_args()
    if args.min_area < 0:
        raise ValueError("--min-area must be zero or greater.")
    if not 0 <= args.threshold <= 255:
        raise ValueError("--threshold must be between 0 and 255.")

    video = cv2.VideoCapture(args.input)
    if not video.isOpened():
        raise RuntimeError(f"Could not open video: {args.input}")

    knn = cv2.createBackgroundSubtractorKNN(
        history=500, dist2Threshold=400.0, detectShadows=True
    )
    mog2 = cv2.createBackgroundSubtractorMOG2(
        history=500, varThreshold=36, detectShadows=True
    )

    previous_gray = None
    print("Processing video. Press 's' or 'q' to exit.")

    try:
        while True:
            ok, frame = video.read()
            if not ok or frame is None:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)

            if previous_gray is None:
                previous_gray = gray
                continue

            difference = cv2.absdiff(previous_gray, gray)
            _, frame_mask = cv2.threshold(
                difference, args.threshold, 255, cv2.THRESH_BINARY
            )
            previous_gray = gray

            knn_mask = knn.apply(frame)
            mog2_mask = mog2.apply(frame)

            frame_mask = clean_mask(frame_mask)
            knn_mask = clean_mask(knn_mask)
            mog2_mask = clean_mask(mog2_mask)

            cv2.imshow("Original video", frame)
            cv2.imshow(
                "Frame differencing",
                draw_detections(frame, frame_mask, args.min_area)
            )
            cv2.imshow(
                "KNN background subtraction",
                draw_detections(frame, knn_mask, args.min_area)
            )
            cv2.imshow(
                "MOG2 background subtraction",
                draw_detections(frame, mog2_mask, args.min_area)
            )

            if cv2.waitKey(1) & 0xFF in (ord("s"), ord("q")):
                break
    finally:
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
