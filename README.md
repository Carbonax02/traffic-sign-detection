# Traffic Sign Detection & Classification

A traffic sign recognition project that combines YOLOv5-based object detection with a CNN classifier for traffic sign recognition.

## Project Overview

This repository includes:
- `app.py` — Flask web app for image upload, traffic sign detection and classification.
- `train_cnn.py` — CNN training script using the `GTSDB_CNN` dataset.
- `train_yolo.py` — YOLOv5 training wrapper for the GTSDB dataset.
- `GTSDB/` — dataset folder holding YOLO-formatted images and labels.
- `GTSDB_CNN/` — organized dataset for CNN training.
- `yolov5/` — local YOLOv5 repository used for training and detection.
- `templates/index.html` — web UI for uploading images.
- `static/uploads/` — storage for uploaded and result images.

## Requirements

Recommended:
- Python 3.8+ (Windows tested)
- `pip`
- GPU support optional for YOLO/TensorFlow training

Install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r yolov5/requirements.txt
pip install flask opencv-python tensorflow pyyaml
```

> If using GPU, install the matching `torch`/`cuda` packages for your environment.

## Setup

1. Activate your virtual environment.
2. Ensure the dataset folders are available:
   - `GTSDB/GTSDB_Train_and_Test/Train` and `Test`
   - `GTSDB_CNN/Train` and `Test_Organized`
3. Optionally, ensure `yolov5s.pt` or another YOLO weights file is present.

## Training

### Train the CNN classifier

```powershell
python train_cnn.py --data-dir . --epochs 10 --batch-size 64 --img-size 64 --output cnn_model.h5
```

This script expects `GTSDB_CNN/Train` for training images and `GTSDB_CNN/Test_Organized` for validation.

### Train YOLOv5

```powershell
python train_yolo.py --data-dir . --epochs 50 --img-size 640 --batch 8 --weights yolov5s.pt --exist-ok
```

This script generates `gtsdb_data.yaml` and then calls `yolov5/train.py` using the local YOLOv5 repo.

## Running the Web App

Start the Flask app:

```powershell
python app.py
```


The app will use:
- `cnn_model.h5` for sign classification
- `best.pt` for YOLO detection if available

If `best.pt` is missing, the app falls back to CNN-only classification.

## Usage

1. Upload a traffic sign image using the web UI.
2. The app detects signs with YOLO (if the model exists) and classifies each detected crop with the CNN.
3. Results are returned as annotated image output and prediction metadata.

## Notes

- `templates/index.html` contains the front-end upload UI.
- `static/uploads/` stores uploaded and annotated result images.
- `gtsdb_data.yaml` defines YOLO dataset paths and class names for training.
- `cnn_model.h5` is the saved CNN model file produced by `train_cnn.py`.

## Troubleshooting

- If the app returns `CNN model not found. Please train the model first.`, run `train_cnn.py`.
- If YOLO detection does not work, confirm `best.pt` exists in the project root.
- On Windows, set `--workers 0` for YOLO training to avoid dataloader issues.

## Project Structure

- `app.py`
- `train_cnn.py`
- `train_yolo.py`
- `gtsdb_data.yaml`
- `GTSDB/`
- `GTSDB_CNN/`
- `yolov5/`
- `templates/`
- `static/uploads/`
