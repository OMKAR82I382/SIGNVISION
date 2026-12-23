"""Shared settings and identical training/camera preprocessing."""
from pathlib import Path
import re
import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = BASE_DIR / 'dataset' / 'images'
MODEL_PATH = BASE_DIR / 'models' / 'gesture_model.keras'
LABELS_PATH = BASE_DIR / 'models' / 'labels.json'
REPORTS_PATH = BASE_DIR / 'reports'
IMAGE_SIZE = 100
CONFIDENCE_THRESHOLD = 0.80
CAMERA_INDEX = 0
PREPROCESS_VERSION = 'skeleton-stretched-v1'
CROP_PADDING = 20  # pixels around the hand, estimated from the dataset images
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}


def valid_label(value):
    value = value.strip().upper()
    if not re.fullmatch(r'[A-Z0-9][A-Z0-9 _-]{0,29}', value) or value.endswith(' '):
        raise ValueError('Enter a letter, number or short word (not a file path).')
    if value in {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))}:
        raise ValueError('This name is reserved by Windows.')
    return value


def hand_crop(frame, landmarks):
    """Crop all detected hands in the same style as the supplied dataset.

    Those images have MediaPipe's default skeleton drawn on them and a tight
    crop stretched to a square, so live and captured images must match.
    The input frame is not modified.
    """
    if not landmarks:
        return None, None
    import mediapipe as mp  # imported here so training does not need it
    frame = frame.copy()
    for hand in landmarks:
        mp.solutions.drawing_utils.draw_landmarks(
            frame, hand, mp.solutions.hands.HAND_CONNECTIONS)
    h, w = frame.shape[:2]
    points = [(lm.x * w, lm.y * h) for hand in landmarks for lm in hand.landmark]
    xs, ys = zip(*points)
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    left, top = int(x0)-CROP_PADDING, int(y0)-CROP_PADDING
    right, bottom = int(x1)+CROP_PADDING, int(y1)+CROP_PADDING
    a, b, c, d = max(0,left), max(0,top), min(w,right), min(h,bottom)
    if c <= a or d <= b:
        return None, None
    crop = frame[b:d, a:c]
    crop = cv2.copyMakeBorder(crop, b-top, bottom-d, a-left, right-c,
                              cv2.BORDER_CONSTANT, value=(0,0,0))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return gray, (a,b,c,d)


def model_input(gray):
    return gray.astype(np.float32).reshape(1, IMAGE_SIZE, IMAGE_SIZE, 1) / 255.0
