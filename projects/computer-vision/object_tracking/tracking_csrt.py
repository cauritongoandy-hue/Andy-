"""Track a user-selected object from the default webcam using OpenCV CSRT."""

import cv2


def create_csrt_tracker():
    """Create a CSRT tracker across OpenCV API variants."""
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
        return cv2.legacy.TrackerCSRT_create()
    if hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create()
    raise RuntimeError(
        "CSRT tracker is unavailable. Install opencv-contrib-python."
    )


def main():
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open the default webcam.")

    try:
        ok, frame = camera.read()
        if not ok or frame is None:
            raise RuntimeError("Could not read the first frame from the webcam.")

        roi = cv2.selectROI("Select object (ENTER to confirm)", frame, False)
        x, y, width, height = map(int, roi)
        if width <= 0 or height <= 0:
            print("No valid region selected. Exiting.")
            return

        tracker = create_csrt_tracker()
        initialized = tracker.init(frame, roi)
        if initialized is False:
            raise RuntimeError("The CSRT tracker could not be initialized.")

        print("Tracking started. Press 's' or 'q' to exit.")

        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                print("No more frames available from the webcam.")
                break

            success, bbox = tracker.update(frame)
            if success:
                x, y, width, height = map(int, bbox)
                cv2.rectangle(
                    frame, (x, y), (x + width, y + height), (0, 255, 0), 2
                )
                cv2.putText(
                    frame, "Tracking", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
                )
            else:
                cv2.putText(
                    frame, "Tracking lost", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2
                )

            cv2.imshow("CSRT Object Tracking", frame)
            if cv2.waitKey(1) & 0xFF in (ord("s"), ord("q")):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
