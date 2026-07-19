import os
import tensorflow as tf
from keras.utils import image_dataset_from_directory

# Get the project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset path
dataset_path = os.path.join(BASE_DIR, "dataset")

# Image settings
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

# Load Training Dataset
train_dataset = image_dataset_from_directory(
    os.path.join(dataset_path, "train"),
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True,
    seed=42
)

# Load Validation Dataset
validation_dataset = image_dataset_from_directory(
    os.path.join(dataset_path, "validation"),
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True,
    seed=42
)

# Load Test Dataset
test_dataset = image_dataset_from_directory(
    os.path.join(dataset_path, "test"),
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

print("\nDataset loaded successfully!")
# Derive class names from the training directory to avoid attribute access issues
train_dir = os.path.join(dataset_path, "train")
if os.path.exists(train_dir):
    classes = [d for d in sorted(os.listdir(train_dir)) if os.path.isdir(os.path.join(train_dir, d))]
else:
    classes = []
print("Classes :", classes)
print("Training batches:", len(train_dataset))
print("Validation batches:", len(validation_dataset))
print("Test batches:", len(test_dataset))