from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "emotion_model.keras"
CLASS_NAMES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

_model = None
_face_detector = cv2.CascadeClassifier(CASCADE_PATH)


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "Trained model not found. Run `python train_model.py` first."
            )
        _model = tf.keras.models.load_model(MODEL_PATH)
    return _model


def prepare_face(image):
    if image is None:
        raise ValueError("The image could not be read.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    faces = _face_detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
    )
    if len(faces) == 0:
        print("No Face Detected!")
        return None
    if len(faces):
        # Use the largest detected face.
        x, y, w, h = max(faces, key=lambda item: item[2] * item[3])
        face = gray[y:y + h, x:x + w]
        box = [int(x), int(y), int(w), int(h)]
    else:
        # Fallback allows a tightly cropped face image to be used.
        face = gray
        box = None

    face = cv2.resize(face, (48, 48), interpolation=cv2.INTER_AREA)
    face = face.astype("float32")
    return np.expand_dims(face, axis=(0, -1)), box


def predict_image(image):
    model = get_model()
    batch, box = prepare_face(image)
    probabilities = model.predict(batch, verbose=0)[0]
    best_index = int(np.argmax(probabilities))
    scores = {
        name: round(float(probabilities[i]) * 100, 2)
        for i, name in enumerate(CLASS_NAMES)
    }
    return {
        "emotion": CLASS_NAMES[best_index],
        "confidence": round(float(probabilities[best_index]) * 100, 2),
        "scores": scores,
        "face_box": box,
    }
