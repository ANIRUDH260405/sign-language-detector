import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import joblib
from flask import Flask, render_template, Response, jsonify
import threading

app = Flask(__name__)

MODEL_PATH = "hand_landmarker.task"
CLASSIFIER_PATH = "gesture_model.pkl"

model = joblib.load(CLASSIFIER_PATH)

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

current_prediction = {"gesture": "No hand detected", "confidence": 0}
lock = threading.Lock()

def generate_frames():
    global current_prediction
    while True:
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
                cv2.circle(frame, (cx, cy), 4, (0, 255, 170), -1)

            landmarks = []
            for lm in hand:
                landmarks.extend([lm.x, lm.y, lm.z])

            prediction = model.predict([landmarks])[0]
            probs = model.predict_proba([landmarks])[0]
            confidence = max(probs) * 100

            with lock:
                current_prediction = {"gesture": prediction, "confidence": round(confidence, 1)}
        else:
            with lock:
                current_prediction = {"gesture": "No hand detected", "confidence": 0}

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/prediction')
def prediction():
    with lock:
        return jsonify(current_prediction)

import webbrowser
import threading

def open_browser():
    webbrowser.open("http://127.0.0.1:5000")

if __name__ == '__main__':
    threading.Timer(1, open_browser).start()
    app.run(debug=True, threaded=True, use_reloader=False)