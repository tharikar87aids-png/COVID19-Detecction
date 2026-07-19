import os
import numpy as np
import tensorflow as tf
from keras.utils import load_img, img_to_array

# -----------------------------
# Project Path
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "covid_model.keras")

# -----------------------------
# Load Model
# -----------------------------
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model Loaded Successfully!")

# -----------------------------
# Class Names
# -----------------------------
class_names = ["COVID-19", "MERS", "SARS"]

# -----------------------------
# Get Image Path
# -----------------------------
image_path = input("\nEnter image path: ").strip().strip('"')

# Check if file exists
if not os.path.exists(image_path):
    print("Error: Image file not found!")
    exit()

# -----------------------------
# Load Image
# -----------------------------
img = load_img(image_path, target_size=(224, 224))
img_array = img_to_array(img)

img_array = img_array / 255.0

img_array = np.expand_dims(img_array, axis=0)

# -----------------------------
# Predict
# -----------------------------
prediction = model.predict(img_array)

predicted_class = class_names[np.argmax(prediction)]

confidence = np.max(prediction)

print("\nPrediction :", predicted_class)
print("Confidence :", round(confidence * 100, 2), "%")