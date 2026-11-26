import cv2
import mediapipe as mp
import pyautogui
import math
import time

cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
draw = mp.solutions.drawing_utils

keys = [
['Q','W','E','R','T','Y','U','I','O','P'],
['A','S','D','F','G','H','J','K','L'],
['Z','X','C','V','B','N','M']
]

key_size = 60
last_press = time.time()

while True:

    ret, img = cap.read()
    img = cv2.flip(img,1)

    overlay = img.copy()

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    key_boxes = []

    # draw floating keyboard
    for r,row in enumerate(keys):
        for c,key in enumerate(row):

            x = 80 + c*key_size
            y = 80 + r*key_size

            cv2.rectangle(overlay,(x,y),(x+key_size,y+key_size),(255,255,0),2)
            cv2.putText(overlay,key,(x+18,y+40),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)

            key_boxes.append((key,x,y,x+key_size,y+key_size))

    img = cv2.addWeighted(overlay,0.6,img,0.4,0)

    if result.multi_hand_landmarks:

        for hand in result.multi_hand_landmarks:

            draw.draw_landmarks(img,hand,mp_hands.HAND_CONNECTIONS)

            h,w,_ = img.shape

            ix = int(hand.landmark[8].x*w)
            iy = int(hand.landmark[8].y*h)

            tx = int(hand.landmark[4].x*w)
            ty = int(hand.landmark[4].y*h)

            cv2.circle(img,(ix,iy),12,(0,255,255),-1)

            dist = math.hypot(ix-tx,iy-ty)

            for key,x1,y1,x2,y2 in key_boxes:

                if x1<ix<x2 and y1<iy<y2:

                    cv2.rectangle(img,(x1,y1),(x2,y2),(0,255,0),-1)
                    cv2.putText(img,key,(x1+18,y1+40),
                                cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,0),2)

                    if dist<40 and time.time()-last_press>0.4:

                        pyautogui.press(key.lower())
                        last_press=time.time()

    cv2.imshow("AR Gesture Keyboard",img)

    if cv2.waitKey(1)==27:
        break

cap.release()
cv2.destroyAllWindows()