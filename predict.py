
import sys
import tensorflow as tf
from tensorflow.keras.models import load_model
import cv2
import numpy as np

# Constants
IMG_HEIGHT = 256
IMG_WIDTH = 256

# Load the model
model = load_model("model.h5")

# Read image path from command line
image_path = sys.argv[1]

# Load and preprocess image
def load_image(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img = img / 255.0
    return img

# Predict
image = load_image(image_path)
image = np.expand_dims(image, axis=0)  # Add batch dimension

prediction = model.predict(image)
predicted_class = np.argmax(prediction, axis=1)[0]

# You can change these labels according to your training classes
class_labels = ["No Lung Cancer", "Lung Cancer Type 1", "Lung Cancer Type 2"]

print(class_labels[predicted_class])
