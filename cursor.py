import cv2
import mediapipe as mp
import pyautogui

cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
draw = mp.solutions.drawing_utils

screen_w, screen_h = pyautogui.size()

while True:
    success, frame = cap.read()
    frame = cv2.flip(frame,1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:

            draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            landmarks = hand.landmark

            # index finger tip
            ix = int(landmarks[8].x * w)
            iy = int(landmarks[8].y * h)

            screen_x = screen_w * landmarks[8].x
            screen_y = screen_h * landmarks[8].y

            # move cursor
            pyautogui.moveTo(screen_x, screen_y)

            # finger states
            index_up = landmarks[8].y < landmarks[6].y
            middle_up = landmarks[12].y < landmarks[10].y
            thumb_up = landmarks[4].x < landmarks[3].x

            # right click
            if index_up and middle_up:
                pyautogui.rightClick()

            # left click
            if thumb_up and index_up:
                pyautogui.click()

    cv2.imshow("Gesture Mouse", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()