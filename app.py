from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import base64
import cv2

from src.gradcam import make_gradcam_heatmap, overlay_heatmap

app = Flask(__name__)

model = load_model("models/pneumonia_model.h5")

IMG_SIZE = 224


def preprocess(img):
    img = img.convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))

    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)

    return arr


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["file"]

    img = Image.open(file.stream)

    arr = preprocess(img)

    pred = model.predict(arr)[0][0]

    label = "PNEUMONIA" if pred > 0.8 else "NORMAL"

    confidence = float(pred if pred > 0.5 else 1 - pred)

    heatmap = make_gradcam_heatmap(arr, model)

    original = np.array(img.resize((224, 224)))

    gradcam_img = overlay_heatmap(original, heatmap)

    _, buffer = cv2.imencode(".png", cv2.cvtColor(gradcam_img, cv2.COLOR_RGB2BGR))

    gradcam_b64 = base64.b64encode(buffer).decode("utf-8")

    return jsonify({
        "label": label,
        "confidence": round(confidence * 100, 2),
        "gradcam": gradcam_b64
    })


if __name__ == "__main__":
    app.run(debug=True)