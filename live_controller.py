"""
Project 1 - Step 3: Real-time gesture controller
------------------------------------------------
Turns per-frame predictions into reliable ACTIONS. A raw classifier
flickers; a product must not. This file adds the "product layer":

  1. Probability smoothing   - average predict_proba over last N frames
  2. Confidence threshold    - low confidence => treated as 'none'
  3. Hold-to-trigger         - gesture must be stable for HOLD_S seconds
  4. Cooldown                - no repeat firing of the same action
  5. Dynamic gestures        - pinch + move up/down = volume,
                               open palm swipe left/right = prev/next track

Run:
  python step3_live_controller.py            # demo mode: actions shown on screen
  python step3_live_controller.py --actions  # also send real media keys (pip install pyautogui)
Keys: q = quit, d = toggle debug panel
"""

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np

from setup import create_landmarker, draw_hand, normalise_landmarks
from collect_data import mirror_if_left
from features import build_features

MODEL_FILE = Path(__file__).parent / "models" / "gesture_clf.joblib"

# ---- tuning knobs (experiment with these!) ----
SMOOTH_N = 6            # frames to average probabilities over
CONF_THRESH = 0.70      # below this => 'none'
HOLD_S = 0.5            # how long a static gesture must be held
COOLDOWN_S = 1.2        # min time between two static actions
SWIPE_WINDOW_S = 0.35   # time window to measure swipe speed
SWIPE_DIST = 0.25       # fraction of frame width moved within the window
VOLUME_STEP_DY = 0.04   # vertical movement (fraction of frame) per volume step

# static gesture -> (action name, pyautogui key)
STATIC_ACTIONS = {
    "open_palm":   ("PLAY / PAUSE", "playpause"),
    "fist":        ("MUTE",         "volumemute"),
    "thumbs_up":   ("ACCEPT CALL",  None),   # no OS key; hook your own app here
    "thumbs_down": ("REJECT CALL",  None),
    "peace":       ("NEXT TRACK",   "nexttrack"),
    "point":       ("SELECT",       None),
}


class ActionSink:
    """Where actions go. Demo mode only logs; --actions presses real keys."""

    def __init__(self, real):
        self.gui = None
        if real:
            import pyautogui
            self.gui = pyautogui
        self.last_text, self.last_time = "", 0.0

    def fire(self, text, key=None):
        print(f"[{time.strftime('%H:%M:%S')}] ACTION: {text}")
        self.last_text, self.last_time = text, time.perf_counter()
        if self.gui and key:
            self.gui.press(key)


class GestureEngine:
    def __init__(self, bundle, sink):
        self.model = bundle["model"]
        self.labels = bundle["labels"]
        self.feature_set = bundle.get("features", "raw")   # must match training!
        self.sink = sink
        self.probs = deque(maxlen=SMOOTH_N)
        self.track = deque()                 # (t, palm_x, palm_y)
        self.stable_label, self.stable_since = "none", 0.0
        self.fired_for_current = False
        self.last_static_fire = float("-inf")
        self.pinch_anchor_y = None

    def reset(self):
        self.probs.clear()
        self.track.clear()
        self.stable_label = "none"
        self.pinch_anchor_y = None

    def classify(self, hand, handed):
        feat = mirror_if_left(normalise_landmarks(hand), handed)
        p = self.model.predict_proba(build_features(feat, self.feature_set))[0]
        self.probs.append(p)
        avg = np.mean(self.probs, axis=0)
        i = int(np.argmax(avg))
        label, conf = self.labels[i], float(avg[i])
        if conf < CONF_THRESH:
            label = "none"
        return label, conf, avg

    def update(self, hand, handed, now):
        label, conf, avg = self.classify(hand, handed)

        # palm centre = mean of wrist + 4 finger MCPs (stable point to track)
        palm = np.mean([[hand[i].x, hand[i].y] for i in (0, 5, 9, 13, 17)], axis=0)
        self.track.append((now, palm[0], palm[1]))
        while self.track and now - self.track[0][0] > SWIPE_WINDOW_S:
            self.track.popleft()

        # ---- dynamic: swipe (open palm moving fast sideways) ----
        if label == "open_palm" and len(self.track) > 3:
            dx = self.track[-1][1] - self.track[0][1]
            if abs(dx) > SWIPE_DIST:
                self.sink.fire("SWIPE -> NEXT" if dx > 0 else "SWIPE <- PREVIOUS",
                               "nexttrack" if dx > 0 else "prevtrack")
                self.track.clear()
                self.fired_for_current = True      # don't also fire play/pause
                self.last_static_fire = now
                return label, conf, avg

        # ---- dynamic: pinch + vertical move = volume ----
        if label == "pinch":
            if self.pinch_anchor_y is None:
                self.pinch_anchor_y = palm[1]
            dy = self.pinch_anchor_y - palm[1]      # up = positive
            if abs(dy) >= VOLUME_STEP_DY:
                up = dy > 0
                self.sink.fire("VOLUME +" if up else "VOLUME -",
                               "volumeup" if up else "volumedown")
                self.pinch_anchor_y = palm[1]
        else:
            self.pinch_anchor_y = None

        # ---- static gestures: hold-to-trigger + cooldown ----
        if label != self.stable_label:
            self.stable_label, self.stable_since = label, now
            self.fired_for_current = False
        held = now - self.stable_since
        if (label in STATIC_ACTIONS and not self.fired_for_current
                and held >= HOLD_S and now - self.last_static_fire >= COOLDOWN_S):
            text, key = STATIC_ACTIONS[label]
            self.sink.fire(text, key)
            self.fired_for_current = True           # one fire per hold
            self.last_static_fire = now

        return label, conf, avg

    def hold_progress(self, now):
        if self.stable_label not in STATIC_ACTIONS or self.fired_for_current:
            return 0.0
        return min((now - self.stable_since) / HOLD_S, 1.0)


def draw_debug(frame, labels, avg):
    x0, y0 = frame.shape[1] - 260, 20
    for i, (lab, p) in enumerate(zip(labels, avg)):
        y = y0 + i * 24
        cv2.rectangle(frame, (x0 + 100, y), (x0 + 100 + int(p * 140), y + 16),
                      (0, 200, 0) if p >= CONF_THRESH else (0, 140, 255), -1)
        cv2.putText(frame, lab[:11], (x0, y + 13), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--actions", action="store_true", help="send real media keys")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    bundle = joblib.load(MODEL_FILE)
    print(f"Loaded {bundle['name']} ({bundle.get('features', 'raw')} features), "
          f"classes {bundle['labels']}")
    sink = ActionSink(real=args.actions)
    engine = GestureEngine(bundle, sink)

    cap = cv2.VideoCapture(args.camera)
    landmarker = create_landmarker(num_hands=1)
    t0 = time.perf_counter()
    prev = t0
    debug = True

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        now = time.perf_counter()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int((now - t0) * 1000))

        label, conf = "no hand", 0.0
        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            handed = result.handedness[0][0].category_name
            label, conf, avg = engine.update(hand, handed, now)
            draw_hand(frame, hand, handed)
            if debug:
                draw_debug(frame, engine.labels, avg)
        else:
            engine.reset()

        # gesture + hold progress bar
        cv2.putText(frame, f"{label} ({conf:.2f})", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        prog = engine.hold_progress(now)
        if prog > 0:
            cv2.rectangle(frame, (10, 55), (10 + int(200 * prog), 65), (0, 255, 0), -1)

        # last action banner (visible for 1.5 s)
        if now - sink.last_time < 1.5:
            cv2.rectangle(frame, (0, frame.shape[0] - 70), (frame.shape[1], frame.shape[0]),
                          (40, 40, 40), -1)
            cv2.putText(frame, sink.last_text, (20, frame.shape[0] - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        fps = 1.0 / max(now - prev, 1e-6)
        prev = now
        cv2.putText(frame, f"FPS {fps:.0f}", (10, frame.shape[0] - 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow("Step 3 - Gesture controller", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("d"):
            debug = not debug

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()