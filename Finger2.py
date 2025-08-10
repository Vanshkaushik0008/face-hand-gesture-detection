import cv2
import mediapipe as mp


face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils


finger_tips_ids = [4, 8, 12, 16, 20]


members = {
    1: "Aryan Gahlot",
    2: "Aditya Tomar",
    3: "Rachit Vikal",
    4: "Aryan Tyagi"
}


cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    for (x, y, fw, fh) in faces:
        cv2.rectangle(frame, (x, y), (x + fw, y + fh), (0, 255, 0), 2)
        cv2.putText(frame, "Aryan", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 0), 2)

    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            finger_count = 0
            landmarks = hand_landmarks.landmark

            
            if landmarks[finger_tips_ids[0]].x < landmarks[finger_tips_ids[0] - 1].x:
                finger_count += 1

            
            for tip_id in finger_tips_ids[1:]:
                if landmarks[tip_id].y < landmarks[tip_id - 2].y:
                    finger_count += 1

            
            cv2.putText(frame, f'Fingers: {finger_count}', (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, (0, 0, 255), 3)

            
            if finger_count in members:
                cv2.putText(frame, f'{members[finger_count]}', (10, 100), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (255, 0, 255), 2)

    
    cv2.imshow("Team Member Recognizer", frame)

    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
