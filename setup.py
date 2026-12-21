"""
Project 1 - Step 1: Real-time hand tracking + feature normalisation
-------------------------------------------------------------------
What you learn here:
  * Webcam capture with OpenCV
  * MediaPipe Tasks API (HandLandmarker) in VIDEO mode
  * The 21 hand landmarks and how they connect
  * Turning raw landmarks into position/scale-invariant features
    (this is the input to the gesture classifier you'll train in Step 2)

Run:
  python step1_hand_tracking.py
Keys:
  q = quit,  f = toggle feature print
"""

import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"

# 21 landmarks: 0 = wrist, then 4 per finger (thumb 1-4, index 5-8,
# middle 9-12, ring 13-16, pinky 17-20). Tips are 4, 8, 12, 16, 20.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # pinky + palm
]
FINGERTIPS = [4, 8, 12, 16, 20]


def ensure_model():
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading hand_landmarker.task ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return str(MODEL_PATH)


def create_landmarker(num_hands=2):
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=ensure_model()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def normalise_landmarks(hand_landmarks):
    """
    Convert 21 landmarks -> 63-dim feature vector that does NOT depend on
    where the hand is in the frame or how close it is to the camera.
      1. translate so the wrist is the origin
      2. scale by the wrist -> middle-finger-MCP distance (palm size)
    This is the single most important trick for landmark-based classifiers.
    """
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float32)
    pts -= pts[0]
    scale = np.linalg.norm(pts[9]) + 1e-6
    return (pts / scale).flatten()


def draw_hand(frame, hand_landmarks, label):
    h, w = frame.shape[:2]
    px = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, px[a], px[b], (255, 255, 255), 2, cv2.LINE_AA)
    for i, p in enumerate(px):
        color = (0, 140, 255) if i in FINGERTIPS else (0, 200, 0)
        cv2.circle(frame, p, 5, color, -1, cv2.LINE_AA)
    cv2.putText(frame, label, (px[0][0] - 30, px[0][1] + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)


def main(camera_index=0):
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam. Try camera_index=1.")

    landmarker = create_landmarker()
    show_features = False
    t0 = time.perf_counter()
    prev = t0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)                    # selfie view
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # MediaPipe wants RGB
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode needs monotonically increasing timestamps (ms)
        ts_ms = int((time.perf_counter() - t0) * 1000)
        result = landmarker.detect_for_video(mp_image, ts_ms)

        for i, hand in enumerate(result.hand_landmarks):
            handed = result.handedness[i][0]
            draw_hand(frame, hand, f"{handed.category_name} {handed.score:.2f}")
            if show_features:
                feat = normalise_landmarks(hand)
                print(f"{handed.category_name}: shape={feat.shape} "
                      f"index_tip={feat[8*3:8*3+3].round(2)}")

        now = time.perf_counter()
        fps = 1.0 / max(now - prev, 1e-6)
        prev = now
        cv2.putText(frame, f"FPS {fps:.0f}  hands {len(result.hand_landmarks)}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        cv2.imshow("Step 1 - Hand tracking", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("f"):
            show_features = not show_features

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()