from pathlib import Path
import base64
import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from predict import predict_image, MODEL_PATH

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}


@app.get("/")
def home():
    return render_template("index.html", model_ready=MODEL_PATH.exists())


def decode_image_bytes(data):
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid image. Please choose a JPG or PNG image.")
    return image


@app.post("/predict")
def predict_upload():
    if "image" not in request.files:
        return jsonify({"error": "Please select an image."}), 400

    file = request.files["image"]
    suffix = file.filename.rsplit(".", 1)[-1].lower() if file.filename else ""
    if suffix not in ALLOWED_EXTENSIONS:
        return jsonify({"error": "Please upload a JPG, PNG or WEBP image."}), 400

    try:
        result = predict_image(decode_image_bytes(file.read()))
        return jsonify(result)
    except FileNotFoundError as error:
        return jsonify({"error": str(error)}), 503
    except Exception as error:
        return jsonify({"error": str(error)}), 400


@app.post("/predict-frame")
def predict_frame():
    payload = request.get_json(silent=True) or {}
    image_data = payload.get("image", "")
    if not image_data.startswith("data:image/"):
        return jsonify({"error": "No webcam frame received."}), 400

    try:
        encoded = image_data.split(",", 1)[1]
        image_bytes = base64.b64decode(encoded, validate=True)
        image = decode_image_bytes(image_bytes)
        result = predict_image(image)
        return jsonify(result)
    except FileNotFoundError as error:
        return jsonify({"error": str(error)}), 503
    except Exception as error:
        return jsonify({"error": "Could not process webcam frame: " + str(error)}), 400


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "Image is too large. Maximum size is 8 MB."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
