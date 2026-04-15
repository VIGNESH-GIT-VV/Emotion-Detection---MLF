import cv2
import numpy as np
from deepface import DeepFace
import time

# Initialize webcam
cap = cv2.VideoCapture(0)

print("🎥 Starting Emotion Detection... Press 'q' to quit.")

last_prediction = ""
last_time = 0
cooldown = 1.5  # seconds

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip frame (optional for mirror view)
    frame = cv2.flip(frame, 1)

    current_time = time.time()

    if current_time - last_time > cooldown:
        try:
            result = DeepFace.analyze(
                frame,
                actions=['emotion'],
                enforce_detection=True,   # ✅ MUST be True
                detector_backend='opencv' # ✅ more stable than retinaface
            )

            dominant_emotion = result[0]['dominant_emotion']
            confidence = result[0]['emotion'][dominant_emotion]

            last_prediction = f"{dominant_emotion.capitalize()} ({confidence:.1f}%)"
            last_time = current_time

        except:
            last_prediction = "Face not detected"

    # Display result
    cv2.putText(frame, last_prediction, (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3)

    cv2.imshow("😊 Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()