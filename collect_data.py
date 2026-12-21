"""
Project 1 - Step 2a: Gesture dataset collector
----------------------------------------------
Records normalised hand-landmark features for each gesture into
data/gestures.csv. One row = one frame = 63 features + label.

How to use:
  python step2_collect_data.py
  - Press a number key 0-7 to pick the gesture class (shown on screen)
  - Press SPACE to record a burst of SAMPLES_PER_BURST frames for that class
    (move/rotate your hand slightly, change distance while it records!)
  - Press q to quit (data is saved after every burst)

Tips for a GOOD dataset (this matters more than the model):
  * ~4-6 bursts per class, each in a different position / angle / distance
  * Use both hands (left hands are mirrored so one model works for both)
  * Do at least 2 separate sessions (different time, lighting, background)
  * Class 0 'none' = random hand poses / transitions that are NOT gestures.
    This "reject" class stops the system firing on accidental hand shapes.
"""

import csv
import time
import uuid
from pathlib import Path

import cv2
import mediapipe as mp

from setup import create_landmarker, draw_hand, normalise_landmarks

GESTURES = [
    "none",         # 0 - reject class
    "open_palm",    # 1 - play / pause
    "fist",         # 2 - mute
    "point",        # 3 - select / cursor
    "pinch",        # 4 - volume control
    "thumbs_up",    # 5 - accept call
    "thumbs_down",  # 6 - reject call
    "peace",        # 7 - next track
]
SAMPLES_PER_BURST = 150
DATA_FILE = Path(__file__).parent / "data" / "gestures.csv"


def mirror_if_left(features, handedness):
    """Flip x for left hands so both hands share one feature space."""
    if handedness == "Left":
        features = features.copy()
        features[0::3] *= -1
    return features


def open_writer():
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    new_file = not DATA_FILE.exists()
    f = open(DATA_FILE, "a", newline="")
    w = csv.writer(f)
    if new_file:
        header = ["session", "label", "handedness"]
        header += [f"{axis}{i}" for i in range(21) for axis in "xyz"]
        w.writerow(header)
    return f, w


def count_existing():
    counts = {g: 0 for g in GESTURES}
    if DATA_FILE.exists():
        with open(DATA_FILE) as f:
            for row in csv.DictReader(f):
                counts[row["label"]] = counts.get(row["label"], 0) + 1
    return counts


def main(camera_index=0):
    person = input("Person name/ID: ").strip() or "anon"
    session = f"{person}_{uuid.uuid4().hex[:6]}"         # used later for a fair train/test split
    counts = count_existing()
    f, writer = open_writer()

    cap = cv2.VideoCapture(camera_index)
    landmarker = create_landmarker(num_hands=1)
    t0 = time.perf_counter()

    current = 1
    recording_left = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(mp_image, int((time.perf_counter() - t0) * 1000))

        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            handed = result.handedness[0][0].category_name
            draw_hand(frame, hand, handed)

            if recording_left > 0:
                feat = mirror_if_left(normalise_landmarks(hand), handed)
                writer.writerow([session, GESTURES[current], handed] + feat.round(5).tolist())
                counts[GESTURES[current]] += 1
                recording_left -= 1
                if recording_left == 0:
                    f.flush()

        # ---- UI ----
        status = f"REC {recording_left}" if recording_left else "SPACE = record"
        color = (0, 0, 255) if recording_left else (0, 255, 0)
        cv2.putText(frame, f"Class [{current}] {GESTURES[current]}  |  {status}",
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        for i, g in enumerate(GESTURES):
            cv2.putText(frame, f"{i}: {g:<12} {counts.get(g, 0):>5}",
                        (10, 75 + i * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255) if i == current else (200, 200, 200), 1)
        cv2.putText(frame, f"session {session}", (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        cv2.imshow("Step 2 - Collect gestures", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if ord("0") <= key < ord("0") + len(GESTURES) and recording_left == 0:
            current = key - ord("0")
        if key == ord(" ") and recording_left == 0:
            recording_left = SAMPLES_PER_BURST

    f.close()
    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()
    print("Saved to", DATA_FILE)
    for g in GESTURES:
        print(f"  {g:<12} {counts.get(g, 0)}")


if __name__ == "__main__":
    main()