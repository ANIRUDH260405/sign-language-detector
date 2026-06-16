import cv2
import csv
import os
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request

MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Downloading hand landmarker model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        MODEL_PATH
    )
    print("Download complete!")

gestures = ["hello", "yes", "no", "okay", "thanks"]
samples_per_gesture = 100
os.makedirs("data", exist_ok=True)
output_file = "data/data.csv"

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

for gesture in gestures:
    count = 0
    started = False
    print(f"\nGet ready for gesture: {gesture}")
    print("Press SPACE to start collecting...")

    while count < samples_per_gesture:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect(mp_image)

        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            for lm in hand:
                cx, cy = int(lm.x * frame.shape[1]), int(lm.y * frame.shape[0])
                cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

            if started:
                landmarks = []
                for lm in hand:
                    landmarks.extend([lm.x, lm.y, lm.z])
                with open(output_file, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([gesture] + landmarks)
                count += 1

        status = f"Collecting '{gesture}': {count}/{samples_per_gesture}" if started else f"Press SPACE to start: {gesture}"
        cv2.putText(frame, status, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Collecting Data", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            started = True
        if key == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            exit()

print("\nData collection complete!")
cap.release()
cv2.destroyAllWindows()