"""Motion detection comparison: frame differencing, KNN and MOG2."""

import argparse

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input video path.")
    parser.add_argument("--min-area", type=int, default=150,
                        help="Minimum contour area for drawing boxes.")
    parser.add_argument("--threshold", type=int, default=20,
                        help="Pixel threshold for frame differencing.")
    parser.add_argument("--show", action="store_true",
                        help="Display processing windows.")
    return parser.parse_args()


def postprocess_mask(mask, median_k=5, open_k=3, close_k=9,
                     open_iterations=1, close_iterations=2, dilate_iterations=1):
    """Convert a foreground mask to binary and remove small noisy regions."""
    binary = np.where(mask == 255, 255, 0).astype(np.uint8)
    if median_k >= 3 and median_k % 2 == 1:
        binary = cv2.medianBlur(binary, median_k)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=open_iterations)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=close_iterations)
    if dilate_iterations > 0:
        binary = cv2.dilate(binary, kernel_open, iterations=dilate_iterations)
    return binary


def overlay_and_boxes(frame, mask, min_area):
    """Overlay foreground pixels and draw boxes around sufficiently large blobs."""
    output = frame.copy()
    output[mask == 255] = (0, 180, 0)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) >= min_area:
            x, y, width, height = cv2.boundingRect(contour)
            cv2.rectangle(output, (x, y), (x + width, y + height), (255, 0, 0), 2)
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

    knn = cv2.createBackgroundSubtractorKNN(history=500, dist2Threshold=400, detectShadows=True)
    mog2 = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=15, detectShadows=True)
    previous_gray = None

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
            _, simple_mask = cv2.threshold(difference, args.threshold, 255, cv2.THRESH_BINARY)
            previous_gray = gray
            masks = {
                "Frame differencing": simple_mask,
                "KNN": knn.apply(frame),
                "MOG2": mog2.apply(frame),
            }
            for name, mask in masks.items():
                cleaned = postprocess_mask(mask)
                if args.show:
                    cv2.imshow(name, overlay_and_boxes(frame, cleaned, args.min_area))
            if args.show:
                cv2.imshow("Original", frame)
                if cv2.waitKey(30) & 0xFF in (ord("s"), ord("q"), 27):
                    break
    finally:
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
