"""Train a CNN and save the exact class mapping and measured metrics."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import argparse, json, re
import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import (DATASET_PATH, MODEL_PATH, LABELS_PATH, REPORTS_PATH,
                    IMAGE_SIZE, IMAGE_EXTENSIONS, PREPROCESS_VERSION, valid_label)


def load_data():
    images, targets, groups, names = [], [], [], []
    DATASET_PATH.mkdir(parents=True, exist_ok=True)
    for folder in sorted(DATASET_PATH.iterdir(), key=lambda p:p.name):
        if not folder.is_dir(): continue
        try: label = valid_label(folder.name)
        except ValueError: print('Skipping invalid folder:', folder.name); continue
        if label != folder.name:
            raise SystemExit(f'Rename folder {folder.name!r} to {label!r}.')
        samples = []
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS: continue
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None: print('Skipping unreadable file:',path); continue
            img = cv2.resize(img,(IMAGE_SIZE,IMAGE_SIZE))
            match = re.fullmatch(r'([0-9a-f]{12})_\d+', path.stem)
            samples.append((img,match.group(1) if match else None))
        if not samples: continue
        print(f'{label}: {len(samples)} images')
        if len(samples) < 10:
            raise SystemExit(f'{label} has fewer than 10 valid images. Collect more (200 recommended).')
        idx = len(names); names.append(label)
        for img, group in samples:
            images.append(img); targets.append(idx); groups.append(group)
    if len(names) < 2:
        raise SystemExit('Capture at least two non-empty gesture classes first: python src/capture.py')
    return np.array(images,dtype=np.uint8), np.array(targets), np.array(groups,dtype=object), names


def split_data(y, groups):
    """Prefer independent capture sessions for train/validation/test."""
    rng = np.random.default_rng(42)
    classes = np.unique(y)
    enough = all(None not in groups[y == c] and len(set(groups[y == c])) >= 3 for c in classes)
    if enough:
        train, val, test = [], [], []
        for c in classes:
            idx = np.flatnonzero(y == c)
            sessions = sorted(set(groups[idx])); rng.shuffle(sessions)
            test.append(idx[groups[idx] == sessions[0]])
            val.append(idx[groups[idx] == sessions[1]])
            train.append(idx[np.isin(groups[idx],sessions[2:])])
        return *(rng.permutation(np.concatenate(part)) for part in (train,val,test)), 'session-disjoint'
    idx = np.arange(len(y))
    train, rest = train_test_split(idx,test_size=.30,random_state=42,stratify=y)
    val, test = train_test_split(rest,test_size=.50,random_state=42,stratify=y[rest])
    print('WARNING: Random image split; nearby frames may inflate accuracy. Collect at least 3 sessions per class for a better evaluation.')
    return train, val, test, 'random-image (possible same-session leakage)'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=20)
    args = parser.parse_args()
    if args.epochs < 1: parser.error('--epochs must be positive')
    tf.keras.utils.set_random_seed(42)
    x,y,groups,labels = load_data()
    tr,va,te,split = split_data(y,groups)
    x = x.astype(np.float32)[...,None] / 255.0
    print(f'Classes: {labels}\nTrain: {len(tr)}, Validation: {len(va)}, Test: {len(te)}')
    model = tf.keras.Sequential([
        tf.keras.layers.Input((IMAGE_SIZE,IMAGE_SIZE,1)),
        tf.keras.layers.RandomRotation(.04),
        tf.keras.layers.RandomTranslation(.07,.07),
        tf.keras.layers.Conv2D(32,3,activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64,3,activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(128,3,activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128,activation='relu'),
        tf.keras.layers.Dropout(.35),
        tf.keras.layers.Dense(len(labels),activation='softmax')
    ])
    model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    model.summary()
    history = model.fit(x[tr],y[tr],validation_data=(x[va],y[va]),epochs=args.epochs,batch_size=32,
                        callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=5,restore_best_weights=True)])
    loss,acc = model.evaluate(x[te],y[te],verbose=0)
    pred = model.predict(x[te],verbose=0).argmax(axis=1)
    report = classification_report(y[te],pred,labels=list(range(len(labels))),target_names=labels,zero_division=0)
    cm = confusion_matrix(y[te],pred,labels=list(range(len(labels))))
    MODEL_PATH.parent.mkdir(parents=True,exist_ok=True); REPORTS_PATH.mkdir(parents=True,exist_ok=True)
    model.save(str(MODEL_PATH))
    LABELS_PATH.write_text(json.dumps({'labels':labels,'image_size':IMAGE_SIZE,'preprocessing':PREPROCESS_VERSION},indent=2),encoding='utf-8')
    (REPORTS_PATH/'classification_report.txt').write_text(report,encoding='utf-8')
    (REPORTS_PATH/'metrics.json').write_text(json.dumps({'test_accuracy':float(acc),'test_loss':float(loss),'split':split,'train_images':len(tr),'validation_images':len(va),'test_images':len(te),'classes':labels},indent=2),encoding='utf-8')
    fig,axes = plt.subplots(1,2,figsize=(11,4))
    for ax,key in zip(axes,['accuracy','loss']):
        ax.plot(history.history[key],label='Training'); ax.plot(history.history['val_'+key],label='Validation'); ax.set_title(key.title()); ax.set_xlabel('Epoch (zero-based)'); ax.legend()
    fig.tight_layout(); fig.savefig(REPORTS_PATH/'training_curves.png',dpi=160); plt.close(fig)
    fig,ax = plt.subplots(figsize=(max(7,len(labels)*.32),max(6,len(labels)*.30)))
    im=ax.imshow(cm,cmap='Blues'); fig.colorbar(im,ax=ax); ax.set_xticks(range(len(labels)),labels,rotation=90); ax.set_yticks(range(len(labels)),labels); ax.set_xlabel('Predicted'); ax.set_ylabel('Actual'); ax.set_title('Test confusion matrix')
    if len(labels)<=15:
        for i in range(len(labels)):
            for j in range(len(labels)): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    fig.tight_layout(); fig.savefig(REPORTS_PATH/'confusion_matrix.png',dpi=160); plt.close(fig)
    print(f'\nTest accuracy: {acc:.2%}\n{report}\nModel: {MODEL_PATH}\nReports: {REPORTS_PATH}')

if __name__ == '__main__': main()
