import cv2
import mediapipe as mp
import socket
import time

HOST = '127.0.0.1'
PORT = 9999

client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

# Auto connect
while True:
    try:
        client.connect((HOST, PORT))
        print("Connected to Blender!")
        break
    except:
        print("Waiting for Blender...")
        time.sleep(1)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1)

cap = cv2.VideoCapture(0)

prev_x = None
prev_y = None

def fingers_up(lm):
    index = lm[8].y < lm[6].y
    middle = lm[12].y < lm[10].y
    ring = lm[16].y < lm[14].y
    pinky = lm[20].y < lm[18].y
    return index, middle, ring, pinky

while True:
    success, img = cap.read()
    if not success:
        continue

    img = cv2.flip(img, 1)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        hand_landmarks = results.multi_hand_landmarks[0]
        lm = hand_landmarks.landmark
        h, w, _ = img.shape

        mp_draw.draw_landmarks(
            img,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

        index, middle, ring, pinky = fingers_up(lm)

        # FIST → RESET
        if not index and not middle and not ring and not pinky:
            client.send("RESET".encode())
            prev_x = None
            prev_y = None

        else:
            wrist = lm[0]
            cx = int(wrist.x * w)
            cy = int(wrist.y * h)

            if prev_x is not None:
                dx = cx - prev_x
                dy = cy - prev_y
            else:
                dx = 0
                dy = 0

            prev_x = cx
            prev_y = cy

            rx = dy * 0.003
            ry = dx * 0.003

            data = f"{rx},{ry}"
            client.send(data.encode())

    else:
        prev_x = None
        prev_y = None

    cv2.imshow("Gesture Rotation Control", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
client.close()