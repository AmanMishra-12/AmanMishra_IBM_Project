import cv2
import mediapipe as mp
from vpython import *
import numpy as np
import time

# ---------------- VPYTHON SETUP ----------------
scene.title = "IBM Gesture 3D Controller"
scene.width = 900
scene.height = 550
scene.background = color.black
scene.camera.pos = vector(0, 0, 12)

cubes = []
colors_list = [color.red, color.green, color.blue, color.orange, color.cyan]

for i in range(5):
    cube = box(pos=vector((i - 2) * 3, 0, 0),
               size=vector(2, 2, 2),
               color=colors_list[i])
    cubes.append(cube)

selected_index = None
control_mode = False

title_label = label(pos=vector(0, 4, 0),
                    text="IBM Gesture 3D Engine",
                    height=20,
                    box=False,
                    color=color.white)

mode_label = label(pos=vector(0, -4, 0),
                   text="Mode: Selection",
                   height=15,
                   box=False,
                   color=color.cyan)

# ---------------- MEDIAPIPE SETUP ----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    max_num_hands=1
)

mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

prev_x = None
prev_y = None
prev_distance = None
last_select_time = 0
select_cooldown = 1.2


# ---------------- Finger Detection ----------------
def count_fingers(lm):
    fingers = []

    tips = [8, 12, 16, 20]

    for tip in tips:
        if lm[tip].y < lm[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return sum(fingers)


# ---------------- Main Loop ----------------
while True:
    success, img = cap.read()
    if not success:
        continue

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:

        hand_landmarks = results.multi_hand_landmarks[0]
        lm = hand_landmarks.landmark
        h, w, _ = img.shape

        total_fingers = count_fingers(lm)
        current_time = time.time()

        # ---------------- SELECTION MODE ----------------
        if not control_mode:

            mode_label.text = "Mode: Selection"

            if 1 <= total_fingers <= 5:
                if current_time - last_select_time > select_cooldown:
                    selected_index = total_fingers - 1
                    last_select_time = current_time
                    print("Selected Cube:", selected_index + 1)

            # Open palm (4 fingers) → Enter control mode
            if total_fingers == 4:
                control_mode = True
                prev_x = None
                prev_y = None
                prev_distance = None
                print("Control Mode Activated")

        # ---------------- CONTROL MODE ----------------
        else:

            mode_label.text = "Mode: Control"

            wrist = lm[0]
            cx = int(wrist.x * w)
            cy = int(wrist.y * h)

            if selected_index is not None:

                # ----- Smooth Rotation -----
                if prev_x is not None:
                    dx = cx - prev_x
                    dy = cy - prev_y

                    cubes[selected_index].rotate(
                        angle=dx * 0.003,
                        axis=vector(0, 1, 0)
                    )

                    cubes[selected_index].rotate(
                        angle=dy * 0.003,
                        axis=vector(1, 0, 0)
                    )

                prev_x = cx
                prev_y = cy

                # ----- 3D Movement (Pinch Forward/Backward) -----
                thumb = lm[4]
                index = lm[8]

                x1 = int(thumb.x * w)
                y1 = int(thumb.y * h)
                x2 = int(index.x * w)
                y2 = int(index.y * h)

                distance = np.hypot(x2 - x1, y2 - y1)

                if prev_distance is not None:
                    dz = distance - prev_distance
                    cubes[selected_index].pos.z += dz * 0.01

                prev_distance = distance

            # Fist (0 fingers) → Exit control mode
            if total_fingers == 0:
                control_mode = False
                prev_x = None
                prev_y = None
                prev_distance = None
                print("Exited Control Mode")

        # ---------------- Highlight Selected Cube ----------------
        for i in range(5):
            cubes[i].opacity = 1 if i == selected_index else 0.4

        mp_draw.draw_landmarks(img,
                               hand_landmarks,
                               mp_hands.HAND_CONNECTIONS)

    else:
        prev_x = None
        prev_y = None
        prev_distance = None

    cv2.imshow("Gesture Tracking", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

    rate(60)

cap.release()
cv2.destroyAllWindows()