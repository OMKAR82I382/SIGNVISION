"""Export the trained model, labels and word lists for the browser version (web/).

Run this after every training: python src/export_web.py
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import json
import numpy as np
import tensorflow as tf
from common import (BASE_DIR, MODEL_PATH, LABELS_PATH, IMAGE_SIZE, PREPROCESS_VERSION,
                    CONFIDENCE_THRESHOLD, CROP_PADDING)
from suggestions import Suggestions, PHRASES

OUT = BASE_DIR / 'web' / 'data'
# The browser code rebuilds exactly this network (web/js/model.js).
EXPECTED = [(3, 3, 1, 32), (32,), (3, 3, 32, 64), (64,), (3, 3, 64, 128), (128,),
            (12800, 128), (128,)]


def main():
    if not MODEL_PATH.is_file() or not LABELS_PATH.is_file():
        raise SystemExit('Train the model first: python src/train.py')
    meta = json.loads(LABELS_PATH.read_text(encoding='utf-8'))
    labels = meta['labels']
    if meta.get('image_size') != IMAGE_SIZE or meta.get('preprocessing') != PREPROCESS_VERSION:
        raise SystemExit('Model preprocessing mismatch. Train again before exporting.')
    model = tf.keras.models.load_model(str(MODEL_PATH), compile=False)
    weights = [w.numpy() for w in model.trainable_weights]
    shapes = [w.shape for w in weights]
    if shapes != EXPECTED + [(128, len(labels)), (len(labels),)]:
        raise SystemExit('The network layout changed. Update web/js/model.js and this script.')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'weights.bin').write_bytes(
        b''.join(np.ascontiguousarray(w, dtype='<f4').tobytes() for w in weights))
    (OUT / 'model.json').write_text(json.dumps({
        'labels': labels, 'imageSize': IMAGE_SIZE, 'cropPadding': CROP_PADDING,
        'confidenceThreshold': CONFIDENCE_THRESHOLD, 'shapes': shapes}), encoding='utf-8')
    (OUT / 'words.json').write_text(json.dumps({
        'words': Suggestions(BASE_DIR / 'words.txt').words, 'phrases': PHRASES}), encoding='utf-8')
    print(f'Exported {len(labels)} classes to {OUT}')


if __name__ == '__main__':
    main()
