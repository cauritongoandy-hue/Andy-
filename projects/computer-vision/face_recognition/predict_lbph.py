"""Run LBPH face recognition on a single image."""

import argparse
import json
from pathlib import Path

import cv2


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Image to analyze.")
    parser.add_argument("--cascade", default="haarcascade_frontalface_default.xml")
    parser.add_argument("--model", default="face_trained.yml")
    parser.add_argument("--labels", default="labels.json")
    parser.add_argument("--max-distance", type=float, default=80.0,
                        help="Distance threshold; lower LBPH distances are better.")
    return parser.parse_args()


def main():
    args = parse_args()
    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    cascade = cv2.CascadeClassifier(args.cascade)
    if cascade.empty():
        raise FileNotFoundError(f"Could not load Haar cascade: {args.cascade}")
    if not Path(args.model).is_file() or not Path(args.labels).is_file():
        raise FileNotFoundError("Train the model first; model or labels file is missing.")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(args.model)
    with open(args.labels, encoding="utf-8") as file:
        labels = json.load(file)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30)
    )

    for x, y, width, height in faces:
        roi = gray[y:y + height, x:x + width]
        roi = cv2.resize(roi, (200, 200))
        label, distance = recognizer.predict(roi)
        name = labels.get(str(label), "Unknown")
        if distance > args.max_distance:
            name = "Unknown"

        print(f"Prediction: {name} | LBPH distance: {distance:.2f}")
        cv2.rectangle(
            image, (x, y), (x + width, y + height), (255, 255, 255), 2
        )
        cv2.putText(
            image, name, (x, max(25, y - 10)),
            cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 255, 0), 2
        )

    cv2.imshow("LBPH face recognition", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
