import cv2
import mediapipe as mp
import numpy as np
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# -------- Mediapipe setup --------
base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    running_mode=vision.RunningMode.VIDEO
)

detector = vision.HandLandmarker.create_from_options(options)

# -------- Camera --------
cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("Camera not detected")
    exit()

canvas = None
frame_id = 0
prev_point = None

# -------- Drawing settings --------
color = (0, 255, 0)
brush = 5

palette = [
    ((10,10,60,60),(0,0,255)),   # red
    ((70,10,120,60),(0,255,0)),  # green
    ((130,10,180,60),(255,0,0)), # blue
    ((190,10,240,60),(0,0,0)),   # eraser
]

clear_button = (260,10,360,60)

while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    if canvas is None:
        canvas = np.zeros_like(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    results = detector.detect_for_video(mp_image, frame_id)
    frame_id += 1

    index_tip = None
    thumb_tip = None
    middle_tip = None

    # -------- Hand detection --------
    if results.hand_landmarks:

        hand = results.hand_landmarks[0]

        h, w, _ = frame.shape

        index_tip = (int(hand[8].x * w), int(hand[8].y * h))
        thumb_tip = (int(hand[4].x * w), int(hand[4].y * h))
        middle_tip = (int(hand[12].x * w), int(hand[12].y * h))

        cv2.circle(frame, index_tip, 8, (255,255,255), -1)

    # -------- UI palette --------
    for rect, c in palette:
        x1,y1,x2,y2 = rect
        cv2.rectangle(frame, (x1,y1), (x2,y2), c, -1)

    cv2.rectangle(frame,
                  (clear_button[0],clear_button[1]),
                  (clear_button[2],clear_button[3]),
                  (200,200,200), -1)

    cv2.putText(frame, "CLEAR",
                (clear_button[0]+5,45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0,0,0),
                2)

    # -------- Gesture logic --------
    if index_tip and thumb_tip:

        dist = np.linalg.norm(np.array(index_tip) - np.array(thumb_tip))

        # pinch = eraser
        if dist < 35:

            cv2.circle(canvas, index_tip, 40, (0,0,0), -1)
            prev_point = None

        else:

            x, y = index_tip

            # palette hover
            for rect, c in palette:
                x1,y1,x2,y2 = rect
                if x1 < x < x2 and y1 < y < y2:
                    color = c

            # clear button
            if clear_button[0] < x < clear_button[2] and clear_button[1] < y < clear_button[3]:
                canvas = np.zeros_like(frame)

            # draw only if index finger raised
            if middle_tip and index_tip[1] < middle_tip[1]:

                if prev_point is None:
                    prev_point = index_tip
                    speed = 0
                else:
                    speed = np.linalg.norm(np.array(index_tip) - np.array(prev_point))

                brush = max(2, min(12, int(15 - speed/5)))

                cv2.line(canvas, prev_point, index_tip, color, brush)

                prev_point = index_tip

            else:
                prev_point = None

    else:
        prev_point = None

    # -------- Merge canvas --------
    output = cv2.addWeighted(frame, 0.7, canvas, 0.7, 0)

    cv2.putText(output,
                "Index finger draw | Pinch erase",
                (10,90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255,255,255),
                2)

    cv2.imshow("AIR WHITEBOARD", output)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('c'):
        canvas = np.zeros_like(frame)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
