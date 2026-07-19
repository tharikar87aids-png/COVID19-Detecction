import os
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request
from keras.utils import load_img, img_to_array

# -----------------------------
# Flask App
# -----------------------------
app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# -----------------------------
# Load Model
# -----------------------------
MODEL_PATH = os.path.join("models", "covid_model.keras")
model = tf.keras.models.load_model(MODEL_PATH)

CLASS_NAMES = ["COVID-19", "MERS", "SARS"]

# -----------------------------
# Home Page
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")

# -----------------------------
# Predict
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return "No file uploaded."

    file = request.files["image"]

    if file.filename == "":
        return "No file selected."

    from werkzeug.utils import secure_filename

    filename = secure_filename(file.filename or "")

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    file.save(filepath)

    img = load_img(filepath, target_size=(224,224))
    img = img_to_array(img)

    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    index = np.argmax(prediction)

    disease = CLASS_NAMES[index]

    confidence = round(float(np.max(prediction))*100,2)

    descriptions = {
        "COVID-19":
            "COVID-19 is a viral respiratory disease caused by SARS-CoV-2.",
        "MERS":
            "Middle East Respiratory Syndrome (MERS) is caused by MERS-CoV.",
        "SARS":
            "Severe Acute Respiratory Syndrome (SARS) is caused by SARS-CoV."
    }

    return render_template(
    "index.html",
    prediction=disease,
    confidence=confidence,
    image=filename,
    description=descriptions[disease]
)

# -----------------------------
# Run Flask App
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)