import cv2
import numpy as np
from tensorflow.keras.models import load_model
from ultralytics import YOLO

# --- Load CNN model ---
model = load_model('models/best_model.h5')
emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# --- Load YOLO face detector ---
face_detect = YOLO('yolov8n-face.pt')

# --- Open webcam ---
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO expects RGB image
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect faces
    results = face_detect(rgb_frame)

    # Lấy bounding boxes
    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy()  # [[x1, y1, x2, y2], ...]
        for box in boxes:
            x1, y1, x2, y2 = box.astype(int)
            face = frame[y1:y2, x1:x2]
            
            # --- Preprocess for CNN ---
            gray_face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            gray_face = cv2.resize(gray_face, (48, 48))
            gray_face = gray_face.astype('float') / 255.0
            gray_face = np.expand_dims(gray_face, axis=0)
            gray_face = np.expand_dims(gray_face, axis=-1)  # (1,48,48,1)

            # --- Predict emotion ---
            preds = model.predict(gray_face, verbose=0)
            emotion = emotion_labels[np.argmax(preds)]

            # --- Draw box and label ---
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, emotion, (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    cv2.imshow('Emotion Recognition', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
