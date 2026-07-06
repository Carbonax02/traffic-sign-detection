"""
Traffic Sign Detection & Classification Web Application
Uses YOLOv5 for detection and CNN for classification.
"""

import os
import uuid
import cv2
import numpy as np
import torch
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
TEMPLATE_FOLDER = os.path.join(BASE_DIR, 'templates')

# Model paths
YOLO_WEIGHTS = os.path.join(BASE_DIR, 'best.pt')
CNN_MODEL_PATH = os.path.join(BASE_DIR, 'cnn_model.h5')

# Traffic sign class labels (43 classes in GTSRB)
TRAFFIC_SIGN_LABELS = {
    0: "Speed limit (20km/h)",
    1: "Speed limit (30km/h)",
    2: "Speed limit (50km/h)",
    3: "Speed limit (60km/h)",
    4: "Speed limit (70km/h)",
    5: "Speed limit (80km/h)",
    6: "End of speed limit (80km/h)",
    7: "Speed limit (100km/h)",
    8: "Speed limit (120km/h)",
    9: "No passing",
    10: "No passing for vehicles over 3.5 metric tons",
    11: "Right-of-way at the next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No entry",
    16: "Vehicles over 3.5 metric tons prohibited",
    17: "No entry for vehicles over 3.5 metric tons",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children",
    29: "Bicycles",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing (vehicles over 3.5 metric tons)"
}

# Flask App
app = Flask(__name__, template_folder=TEMPLATE_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max

# Global Model Variables 
_cnn = None
_yolo = None


def load_cnn():
    """Lazy-load CNN model."""
    global _cnn
    if _cnn is None:
        if not os.path.exists(CNN_MODEL_PATH):
            return None
        _cnn = load_model(CNN_MODEL_PATH)
    return _cnn


def load_yolo():
    """Lazy-load YOLO model."""
    global _yolo
    if _yolo is None:
        if not os.path.exists(YOLO_WEIGHTS):
            return None
        _yolo = torch.hub.load('yolov5', 'custom', path=YOLO_WEIGHTS, source='local')
    return _yolo


def preprocess(image):
    """Preprocess image for CNN inference (64x64, normalized)."""
    resized = cv2.resize(image, (64, 64))
    normalized = resized.astype(np.float32) / 255.0
    return np.expand_dims(normalized, axis=0)


# Routes 
@app.route('/')
def home():
    """Serve the home page."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and run detection + classification."""
    # Check if CNN is available
    cnn_model = load_cnn()
    if cnn_model is None:
        return jsonify({
            'error': 'CNN model not found. Please train the model first.',
            'status': 'error'
        }), 400

    # Validate image upload
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided', 'status': 'error'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file', 'status': 'error'}), 400

    # Save uploaded image
    img_id = str(uuid.uuid4()) + '.jpg'
    img_path = os.path.join(app.config['UPLOAD_FOLDER'], img_id)
    file.save(img_path)

    # Read image
    img = cv2.imread(img_path)
    if img is None:
        return jsonify({'error': 'Invalid image file', 'status': 'error'}), 400

    # Initialize result
    result_img_path = None
    predictions = []

    # Load YOLO if available
    yolo_model = load_yolo()

    if yolo_model is None:
        # CNN-only mode: classify entire image
        pred = cnn_model.predict(preprocess(img), verbose=0)
        class_idx = np.argmax(pred)
        confidence = float(pred[0][class_idx])
        
        predictions.append({
            'class': TRAFFIC_SIGN_LABELS.get(class_idx, f'Unknown ({class_idx})'),
            'confidence': f'{confidence:.2%}',
            'bbox': None
        })

        # Annotate image
        cv2.putText(img, f'Class: {TRAFFIC_SIGN_LABELS.get(class_idx, "Unknown")}',
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(img, f'Confidence: {confidence:.2%}',
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    else:
        # YOLO+CNN mode: detect signs, then classify each
        results = yolo_model(img_path)
        detections = results.xyxy[0].cpu().numpy()

        for detection in detections:
            x1, y1, x2, y2, conf, class_id = detection[:6]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # Extract crop
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            # Classify crop
            pred = cnn_model.predict(preprocess(crop), verbose=0)
            class_idx = np.argmax(pred)
            cnn_conf = float(pred[0][class_idx])

            predictions.append({
                'class': TRAFFIC_SIGN_LABELS.get(class_idx, f'Unknown ({class_idx})'),
                'confidence': f'{cnn_conf:.2%}',
                'bbox': [x1, y1, x2, y2]
            })

            # Draw bounding box
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{TRAFFIC_SIGN_LABELS.get(class_idx, 'Unknown')}: {cnn_conf:.1%}"
            cv2.putText(img, label, (x1, max(y1 - 10, 0)), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Save annotated result
    result_img_id = str(uuid.uuid4()) + '_result.jpg'
    result_img_path = os.path.join(app.config['UPLOAD_FOLDER'], result_img_id)
    cv2.imwrite(result_img_path, img)
    result_img_url = f'/static/uploads/{result_img_id}'

    return jsonify({
        'status': 'success',
        'predictions': predictions,
        'result_image': result_img_url,
        'mode': 'YOLO+CNN' if yolo_model is not None else 'CNN-only'
    })


@app.route('/models-status')
def models_status():
    """Check which models are available."""
    cnn_exists = os.path.exists(CNN_MODEL_PATH)
    yolo_exists = os.path.exists(YOLO_WEIGHTS)
    
    return jsonify({
        'cnn': cnn_exists,
        'yolo': yolo_exists,
        'mode': 'YOLO+CNN' if yolo_exists else ('CNN-only' if cnn_exists else 'No models')
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
