"""Collect fresh gesture samples using MediaPipe, with independent session IDs."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import argparse
import time
from uuid import uuid4
import cv2
import mediapipe as mp
from common import DATASET_PATH, CAMERA_INDEX, valid_label, hand_crop, IMAGE_EXTENSIONS


def capture(label, target, camera):
    folder = DATASET_PATH / label
    folder.mkdir(parents=True, exist_ok=True)
    session = uuid4().hex[:12]
    existing = sum(p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in folder.iterdir())
    print(f'\nName the Gesture: {label}\nSaved location: {folder}\nExisting images: {existing}; new target: {target}')
    print('C = start/pause | Q = finish. Keep the correct gesture visible.')
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        cap.release()
        print('Camera unavailable. Close other camera apps or try --camera 1.')
        return
    saved, active, last = 0, False, 0.0
    drawing = mp.solutions.drawing_utils
    try:
        with mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=.7, min_tracking_confidence=.6) as hands:
            while saved < target:
                ok, frame = cap.read()
                if not ok:
                    print('Could not read camera frame.'); break
                frame = cv2.flip(frame, 1)
                result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                found = result.multi_hand_landmarks or []
                gray, box = hand_crop(frame, found)
                now = time.monotonic()
                if active and gray is not None and now-last >= .18:
                    path = folder / f'{session}_{saved+1:04d}.jpg'
                    if not cv2.imwrite(str(path), gray):
                        print(f'Could not save {path}'); break
                    saved += 1; last = now
                for hand in found:
                    drawing.draw_landmarks(frame, hand, mp.solutions.hands.HAND_CONNECTIONS)
                if box:
                    x,y,x2,y2 = box
                    cv2.rectangle(frame,(x,y),(x2,y2),(100,255,80),2)
                cv2.rectangle(frame,(0,0),(frame.shape[1],100),(15,18,28),-1)
                cv2.putText(frame,f'{label}: {saved}/{target} new images',(12,28),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,220,50),2)
                cv2.putText(frame,f'{"CAPTURING" if active else "PAUSED"} | Hands: {len(found)}',(12,58),cv2.FONT_HERSHEY_SIMPLEX,.65,(80,255,100) if found else (40,70,255),2)
                cv2.putText(frame,'C: Capture / Pause   Q: Finish',(12,86),cv2.FONT_HERSHEY_SIMPLEX,.55,(220,220,220),1)
                cv2.imshow('SIGNVISION - Dataset Capture',frame)
                key = cv2.waitKey(1) & 0xff
                if key in (ord('c'),ord('C')):
                    active = not active
                    if active and os.name == 'nt':
                        import winsound
                        winsound.MessageBeep()
                if key in (ord('q'),ord('Q'),27): break
                if cv2.getWindowProperty('SIGNVISION - Dataset Capture', cv2.WND_PROP_VISIBLE) < 1: break
    finally:
        cap.release(); cv2.destroyAllWindows()
    print(f'Saved {saved} new images for {label}.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--label', help='Capture one class, e.g. A')
    parser.add_argument('--count', type=int, default=100, help='New images per capture session')
    parser.add_argument('--camera', type=int, default=CAMERA_INDEX)
    args = parser.parse_args()
    if args.count < 1: parser.error('--count must be positive')
    if args.label:
        capture(valid_label(args.label), args.count, args.camera); return
    print('SIGNVISION | Dataset creator\nCapture one class at a time. Type EXIT to finish.')
    while True:
        try:
            name = input('\nName the Gesture: ').strip()
        except (EOFError, KeyboardInterrupt): break
        if name.upper() == 'EXIT': break
        try: label = valid_label(name)
        except ValueError as exc: print(exc); continue
        capture(label, args.count, args.camera)
    print('Dataset capture finished.')

if __name__ == '__main__': main()
