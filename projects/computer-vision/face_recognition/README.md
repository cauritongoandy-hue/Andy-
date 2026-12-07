# Face Detection and Recognition with LBPH

A classical computer-vision exercise that detects faces with a Haar cascade and trains an LBPH (Local Binary Patterns Histograms) recognizer using labeled image folders.

## Dataset structure

Create a local dataset. Each person must have their own folder:

```text
dataset/
├── person_1/
│   ├── image_01.jpg
│   └── image_02.jpg
└── person_2/
    ├── image_01.jpg
    └── image_02.jpg
```

Use images only when you have the person's permission. Do not use this example for surveillance, access control or consequential decisions. Recognition can be inaccurate and is sensitive to lighting, pose, image quality and dataset size.

## Haar cascade

Download `haarcascade_frontalface_default.xml` from the official OpenCV GitHub repository and place it in the working directory, or pass its path with `--cascade`.

## Train

```bash
python projects/computer-vision/face_recognition/train_lbph.py --dataset dataset
```

This generates `face_trained.yml` and `labels.json` locally. These model/data files are intentionally not included in the repository.

## Predict

```bash
python projects/computer-vision/face_recognition/predict_lbph.py --image path/to/image.jpg
```

The output reports an LBPH **distance**, not a probability or confidence score. Lower distances indicate a closer match; the default rejection threshold is a heuristic and should be calibrated with separate validation images.

## Method

1. Convert images to grayscale.
2. Detect face regions using Haar cascade.
3. Resize each selected face region to a consistent size.
4. Train the LBPH recognizer.
5. Detect and classify faces in a new image.

This is a traditional face-recognition method, not a deep-learning face embedding model.
