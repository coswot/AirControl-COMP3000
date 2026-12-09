import cv2, os, time, urllib.request
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL = "models/hand_landmarker.task"
URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
       "hand_landmarker/float16/latest/hand_landmarker.task")
os.makedirs("models", exist_ok=True)
if not os.path.exists(MODEL):
    urllib.request.urlretrieve(URL, MODEL)

# Which joints connect to which (the standard 21-point hand skeleton)
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                  # palm edge
]
FINGERTIPS = {4, 8, 12, 16, 20}
PAD = 25            # extra pixels around the box
PINCH_AT = 0.25     # pinch threshold (relative to palm size)

landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_tracking_confidence=0.6,
))

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 60)
print("Camera:", cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT), cap.get(cv2.CAP_PROP_FPS))

start, prev = time.time(), time.time()
fps = 0.0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)  # mirror view
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(img, int((time.time() - start) * 1000))

    if result.hand_landmarks:
        lm = result.hand_landmarks[0]
        pts = [(int(p.x * w), int(p.y * h)) for p in lm]

        # skeleton lines
        for a, b in CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (255, 200, 0), 2)
        # joints (fingertips bigger and red)
        for i, (x, y) in enumerate(pts):
            if i in FINGERTIPS:
                cv2.circle(frame, (x, y), 7, (0, 0, 255), -1)
            else:
                cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

        # bounding box
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        x1, y1 = max(min(xs) - PAD, 0), max(min(ys) - PAD, 0)
        x2, y2 = min(max(xs) + PAD, w - 1), min(max(ys) + PAD, h - 1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # label: Left/Right + confidence
        cat = result.handedness[0][0]
        label = f"{cat.category_name} hand {cat.score:.0%}"
        cv2.rectangle(frame, (x1, y1 - 28), (x1 + 230, y1), (0, 255, 0), -1)
        cv2.putText(frame, label, (x1 + 5, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # pinch indicator (thumb tip 4 <-> index tip 8)
        palm = np.hypot(pts[9][0] - pts[0][0], pts[9][1] - pts[0][1]) or 1
        pinch = np.hypot(pts[4][0] - pts[8][0], pts[4][1] - pts[8][1]) / palm
        pinching = pinch < PINCH_AT
        colour = (0, 255, 0) if pinching else (0, 0, 255)
        cv2.line(frame, pts[4], pts[8], colour, 4)
        cv2.putText(frame, f"pinch {pinch:.2f}" + ("  PINCHING" if pinching else ""),
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
    else:
        cv2.putText(frame, "NO HAND DETECTED", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    now = time.time()
    fps = 0.9 * fps + 0.1 * (1 / max(now - prev, 1e-6))
    prev = now
    cv2.putText(frame, f"{fps:.0f} FPS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    cv2.imshow("AirControl - tracking test (q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()