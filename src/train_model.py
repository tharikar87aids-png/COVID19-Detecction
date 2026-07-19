import os
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Rescaling,
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)

# -----------------------------
# Dataset Path
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "dataset")

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

# -----------------------------
# Load Datasets
# -----------------------------
train_dataset = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_PATH, "train"),
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True,
    seed=42
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_PATH, "validation"),
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True,
    seed=42
)

test_dataset = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_PATH, "test"),
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

# -----------------------------
# Build CNN Model
# -----------------------------
model = Sequential([

    Rescaling(1./255, input_shape=(224,224,3)),

    Conv2D(32,(3,3),activation="relu"),
    MaxPooling2D(),

    Conv2D(64,(3,3),activation="relu"),
    MaxPooling2D(),

    Conv2D(128,(3,3),activation="relu"),
    MaxPooling2D(),

    Flatten(),

    Dense(128,activation="relu"),

    Dropout(0.5),

    Dense(3,activation="softmax")
])

# -----------------------------
# Compile Model
# -----------------------------
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# -----------------------------
# Train Model
# -----------------------------
history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=10
)

# -----------------------------
# Evaluate Model
# -----------------------------
test_loss, test_accuracy = model.evaluate(test_dataset)

print("\nTest Accuracy :", test_accuracy)

# -----------------------------
# Save Model
# -----------------------------
os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)
model.save(os.path.join(BASE_DIR, "models", "covid_model.keras"))

print("\nModel saved successfully!")