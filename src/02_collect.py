import cv2, os, time, csv, sys
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

SESSION = sys.argv[1] if len(sys.argv) > 1 else "s1"   # python src\02_collect.py s2
GESTURES = {ord("0"): "neutral", ord("1"): "open_palm", ord("2"): "fist",
            ord("3"): "point", ord("4"): "three_down"}
CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),
               (10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(17,18),
               (18,19),(19,20),(0,17)]

def normalise(lm):
    pts = np.array([[p.x, p.y, p.z] for p in lm])
    pts -= pts[0]                              # wrist = origin
    scale = np.linalg.norm(pts[9]) or 1.0      # wrist -> middle knuckle
    return (pts / scale).flatten()

landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="models/hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO, num_hands=1,
    min_hand_detection_confidence=0.6, min_tracking_confidence=0.6))

os.makedirs("data", exist_ok=True)
f = open("data/landmarks.csv", "a", newline="")
writer = csv.writer(f)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

label, recording, start = None, False, time.time()
counts = {name: 0 for name in GESTURES.values()}

while True:
    ok, frame = cap.read()
    if not ok: break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    res = landmarker.detect_for_video(img, int((time.time() - start) * 1000))

    hand_seen = bool(res.hand_landmarks)
    if hand_seen:
        lm = res.hand_landmarks[0]
        pts = [(int(p.x * w), int(p.y * h)) for p in lm]
        for a, b in CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (255, 200, 0), 2)
        if recording and label:
            writer.writerow([label, SESSION] + normalise(lm).tolist())
            counts[label] += 1

    colour = (0, 0, 255) if recording else (0, 255, 0)
    cv2.putText(frame, f"session={SESSION}  gesture={label}  REC={'ON' if recording else 'off'}"
                + ("" if hand_seen else "  (no hand)"), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
    for i, (name, n) in enumerate(counts.items()):
        cv2.putText(frame, f"{name}: {n}", (10, 70 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, "0-4 pick gesture | SPACE record | q quit", (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    cv2.imshow("AirControl - collect", frame)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"): break
    elif k == 32: recording = not recording
    elif k in GESTURES: label, recording = GESTURES[k], False   # stop recording when switching

f.close(); cap.release(); cv2.destroyAllWindows()
print("Saved. Totals this run:", counts)