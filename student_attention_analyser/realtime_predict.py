import cv2
import numpy as np
import tensorflow as tf

# Load model
model = tf.keras.models.load_model("model.h5")

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

IMG_SIZE = 224

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Stricter face detection: minNeighbors=6, minimum size 100x100
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(100, 100))

    for (x,y,w,h) in faces:
        face = frame[y:y+h, x:x+w]
        face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
        face = face / 255.0
        face = np.reshape(face, (1, IMG_SIZE, IMG_SIZE, 3))

        prediction = model.predict(face, verbose=0)[0][0]

        # Original logic: low=distracted(0), high=focused(1)
        if prediction > 0.5:
            label = f"Focused ({prediction:.2f})"
            color = (0,255,0)
        else:
            label = f"Distracted ({prediction:.2f})"
            color = (0,0,255)

        cv2.rectangle(frame, (x,y), (x+w,y+h), color, 3)
        cv2.putText(frame, label, (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.imshow("Student Attention Analyzer", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
