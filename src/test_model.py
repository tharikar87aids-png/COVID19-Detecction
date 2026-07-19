import os
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "covid_model.keras")

print("Loading model from:")
print(MODEL_PATH)

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("\n✅ Model loaded successfully!")
    model.summary()

except Exception as e:
    print("\n❌ Error while loading the model:")
    print(e)