"""Train an LBPH face recognizer from consented, labeled face folders.

Expected dataset:
dataset/
    person_1/
        image_01.jpg
    person_2/
        image_01.jpg
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="dataset", help="Folder containing one subfolder per person.")
    parser.add_argument("--cascade", default="haarcascade_frontalface_default.xml")
    parser.add_argument("--model", default="face_trained.yml")
    parser.add_argument("--labels", default="labels.json")
    parser.add_argument("--face-size", type=int, default=200)
    return parser.parse_args()


def main():
    args = parse_args()
    dataset = Path(args.dataset)
    cascade = cv2.CascadeClassifier(args.cascade)
    if cascade.empty():
        raise FileNotFoundError(
            f"Could not load Haar cascade: {args.cascade}. "
            "Download it from the official OpenCV haarcascades repository."
        )
    if not dataset.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset}")

    people = sorted(path for path in dataset.iterdir() if path.is_dir())
    if not people:
        raise ValueError("Dataset must contain one subfolder per person.")

    features, labels = [], []
    label_names = {}

    for label, person_dir in enumerate(people):
        label_names[str(label)] = person_dir.name
        image_paths = [
            path for path in person_dir.iterdir()
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ]
        for image_path in image_paths:
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"Skipping unreadable image: {image_path}")
                continue

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30)
            )
            if len(faces) == 0:
                print(f"No face detected: {image_path}")
                continue

            # Use the largest detected face in each training image.
            x, y, width, height = max(faces, key=lambda box: box[2] * box[3])
            face_roi = gray[y:y + height, x:x + width]
            face_roi = cv2.resize(face_roi, (args.face_size, args.face_size))
            features.append(face_roi)
            labels.append(label)

    if not features:
        raise RuntimeError("No usable face samples were found.")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(features, np.asarray(labels, dtype=np.int32))
    recognizer.save(args.model)

    with open(args.labels, "w", encoding="utf-8") as file:
        json.dump(label_names, file, ensure_ascii=False, indent=2)

    print(f"Training samples: {len(features)}")
    print(f"Classes: {len(label_names)}")
    print(f"Model saved to: {args.model}")
    print(f"Labels saved to: {args.labels}")


if __name__ == "__main__":
    main()
