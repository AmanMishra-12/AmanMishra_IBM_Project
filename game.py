import cv2
import mediapipe as mp
from vpython import *
import random
import time

# ---------------- VPYTHON GAME ----------------
scene.title = "Gesture Catch Shooter"
scene.width = 900
scene.height = 600
scene.background = color.black
scene.camera.pos = vector(0,0,15)

# Player Paddle
paddle = box(pos=vector(0,-6,0),
             size=vector(4,0.5,1),
             color=color.green)

# Falling stars
stars = []

# Fired bullets
bullets = []

score = 0

score_label = label(pos=vector(0,8,0),
                    text="Score: 0",
                    height=20,
                    box=False,
                    color=color.white)

# ---------------- MEDIAPIPE ----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7,
                       min_tracking_confidence=0.7)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

last_shot_time = 0
shoot_cooldown = 0.5  # half second cooldown

def is_fist(lm):
    fingers = []
    tips = [8, 12, 16, 20]
    for tip in tips:
        fingers.append(lm[tip].y > lm[tip - 2].y)
    return all(fingers)

while True:
    rate(60)

    success, img = cap.read()
    if not success:
        continue

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            lm = hand_landmarks.landmark

            # Move Paddle
            wrist = lm[0]
            x_pos = (wrist.x - 0.5) * 20
            paddle.pos.x = x_pos

            # -------- FIST SHOOT --------
            current_time = time.time()
            if is_fist(lm) and current_time - last_shot_time > shoot_cooldown:
                bullet = sphere(pos=vector(paddle.pos.x, -5.5, 0),
                                radius=0.3,
                                color=color.red)
                bullets.append(bullet)
                last_shot_time = current_time

            mp_draw.draw_landmarks(img,
                                   hand_landmarks,
                                   mp_hands.HAND_CONNECTIONS)

    # -------- Spawn Stars --------
    if random.random() < 0.03:
        star = sphere(pos=vector(random.uniform(-8,8),8,0),
                      radius=0.5,
                      color=color.yellow)
        stars.append(star)

    # -------- Move Stars --------
    for star in stars[:]:
        star.pos.y -= 0.1
        if star.pos.y < -8:
            stars.remove(star)
            star.visible = False

    # -------- Move Bullets --------
    for bullet in bullets[:]:
        bullet.pos.y += 0.3

        # Check collision with stars
        for star in stars[:]:
            if mag(bullet.pos - star.pos) < 0.8:
                stars.remove(star)
                star.visible = False
                bullets.remove(bullet)
                bullet.visible = False
                score += 1
                score_label.text = f"Score: {score}"
                break

        if bullet.pos.y > 10:
            bullets.remove(bullet)
            bullet.visible = False

    cv2.imshow("Hand Control", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()