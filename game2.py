import cv2
import mediapipe as mp
from vpython import *
import random
import time

# ---------------- VPYTHON SETUP ----------------
scene.title = "Magic Gesture Arena"
scene.width = 1000
scene.height = 600
scene.background = color.black
scene.camera.pos = vector(0,0,18)

# Player orb
player = sphere(pos=vector(0,-6,0),
                radius=1,
                color=color.cyan,
                emissive=True)

shield = ring(pos=vector(0,-6,0),
              axis=vector(0,0,1),
              radius=1.5,
              thickness=0.2,
              color=color.green,
              visible=False)

enemies = []
score = 0

score_label = label(pos=vector(0,9,0),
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

last_spawn = time.time()

def count_fingers(hand_landmarks):
    tips = [4,8,12,16,20]
    fingers = []
    for tip in tips:
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip-2].y:
            fingers.append(1)
        else:
            fingers.append(0)
    return sum(fingers)

while True:
    rate(60)

    success, img = cap.read()
    if not success:
        continue

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    active_spell = None

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            # Move player with palm
            wrist = hand_landmarks.landmark[0]
            player.pos.x = (wrist.x - 0.5) * 20
            shield.pos = player.pos

            total = count_fingers(hand_landmarks)

            # Spell selection
            if total == 1:
                active_spell = "fire"
                player.color = color.red

            elif total == 2:
                active_spell = "ice"
                player.color = color.blue

            elif total == 0:
                active_spell = "shield"
                shield.visible = True
            else:
                shield.visible = False
                player.color = color.cyan

            mp_draw.draw_landmarks(img,
                                   hand_landmarks,
                                   mp_hands.HAND_CONNECTIONS)

    # Spawn enemies
    if time.time() - last_spawn > 1:
        enemy_type = random.choice(["fire","ice"])
        if enemy_type == "fire":
            enemy = sphere(pos=vector(random.uniform(-8,8),8,0),
                           radius=0.7,
                           color=color.red)
        else:
            enemy = sphere(pos=vector(random.uniform(-8,8),8,0),
                           radius=0.7,
                           color=color.blue)
        enemy.type = enemy_type
        enemies.append(enemy)
        last_spawn = time.time()

    # Move enemies
    for enemy in enemies[:]:
        enemy.pos.y -= 0.08

        # Collision with player
        if mag(enemy.pos - player.pos) < 1.5:

            if active_spell == enemy.type:
                enemies.remove(enemy)
                enemy.visible = False
                score += 1
                score_label.text = f"Score: {score}"

            elif active_spell == "shield":
                enemies.remove(enemy)
                enemy.visible = False

            else:
                enemies.remove(enemy)
                enemy.visible = False

        elif enemy.pos.y < -8:
            enemies.remove(enemy)
            enemy.visible = False

    cv2.imshow("Gesture Tracking", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()