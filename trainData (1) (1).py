#!/usr/bin/env python
# coding: utf-8

# In[2]:


import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pandas as pd
import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical


# In[1]:


get_ipython().system('pip install tensorflow')
get_ipython().system('pip install opencv-python')


# In[3]:


# ✅ Image Size
IMG_HEIGHT = 256
IMG_WIDTH = 256
NUM_CLASSES = 3  # Assuming 3 classes in the mask


# In[4]:


df = pd.read_csv(r"C:\Users\isha shukla\Downloads\train.csv")


# In[5]:


# ✅ Function to load images
def load_image(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img = img / 255.0
    return img


# In[6]:


def load_mask(mask_path):
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (IMG_WIDTH, IMG_HEIGHT))
    
    # ✅ Normalize mask values to class indices (0, 1, 2)
    mask = np.where(mask == 255, 2, np.where(mask == 127, 1, 0))
    
    return mask


# In[7]:


# ✅ Load images and masks
print("📂 Loading images and masks...")
X = np.array([load_image(os.path.join(r"C:\Users\isha shukla\Downloads\images", os.path.basename(img))) for img in df["images"]])
Y = np.array([load_mask(os.path.join(r"C:\Users\isha shukla\Downloads\masks", os.path.basename(mask))) for mask in df["masks"]])
print("✅ Images and masks loaded successfully!")


# In[8]:


# ✅ Split the data
X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=0.2, random_state=42)


# In[9]:


# ✅ Ensure Y_train is one-hot encoded
Y_train = to_categorical(Y_train, num_classes=3).reshape(Y_train.shape[0], IMG_HEIGHT, IMG_WIDTH, 3)
Y_val = to_categorical(Y_val, num_classes=3).reshape(Y_val.shape[0], IMG_HEIGHT, IMG_WIDTH, 3)


print("✅ Data split into training and validation sets.")



# In[10]:


def mlc3net_model():
    inputs = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))

    # Feature extraction
    x = layers.Conv2D(32, (3,3), activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D((2,2))(x)

    # Multi-level convolutions
    x1 = layers.Conv2D(128, (3,3), activation='relu', padding='same')(x)
    x2 = layers.Conv2D(128, (5,5), activation='relu', padding='same')(x)
    x3 = layers.Conv2D(128, (7,7), activation='relu', padding='same')(x)

    # Merge all convolutions
    x = layers.concatenate([x1, x2, x3])

    # ✅ Upsample to match input size (segmentation output)
    x = layers.Conv2DTranspose(128, (3,3), strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2D(3, (1,1), activation="softmax", padding="same")(x)  # 3 classes

    # ✅ Model now outputs a 256x256x3 mask
    model = keras.Model(inputs, x)
    model.compile(optimizer='adam', 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])

    return model



# In[11]:


model = mlc3net_model()
print("✅ Model compiled successfully!")

print("🚀 Training the model now...")
history = model.fit(X_train, Y_train, 
                    validation_data=(X_val, Y_val), 
                    epochs=10, batch_size=16)

print("✅ Model training completed successfully!")


# In[12]:


# ✅ Save the model
print("💾 Saving the model...")
model.save(r"C:\Users\isha shukla\Downloads\mlc3net_lung_cancer_model.keras")

print("✅ Model saved successfully!")


# In[15]:


# ✅ Evaluate the model
print("📊 Evaluating the model...")
loss, accuracy = model.evaluate(X_val, Y_val)
print(f"✅ Validation Loss: {loss:.4f}")
print(f"✅ Validation Accuracy: {accuracy:.4f}")



# In[18]:


get_ipython().system('pip install matplotlib')


# In[19]:


import matplotlib.pyplot as plt


# In[20]:


# ✅ Predict on validation data
preds = model.predict(X_val)

# ✅ Plot the first 5 predictions
for i in range(5):
    plt.figure(figsize=(10, 5))
    
    # Original Image
    plt.subplot(1, 3, 1)
    plt.imshow(X_val[i])
    plt.title("Original Image")
    
    # Ground Truth (actual mask)
    plt.subplot(1, 3, 2)
    plt.imshow(np.argmax(Y_val[i], axis=-1), cmap='viridis')
    plt.title("Ground Truth Mask")
    
    # Prediction (model output)
    plt.subplot(1, 3, 3)
    plt.imshow(np.argmax(preds[i], axis=-1), cmap='viridis')
    plt.title("Predicted Mask")
    
    plt.show()


# In[21]:


# ✅ Load a new image
test_img_path = r"C:\Users\isha shukla\Downloads\test_img.jpg"
test_img = load_image(test_img_path)
test_img = np.expand_dims(test_img, axis=0)

# ✅ Predict
pred_mask = model.predict(test_img)[0]

# ✅ Show the result
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(test_img[0])
plt.title("Test Image")

plt.subplot(1, 2, 2)
plt.imshow(np.argmax(pred_mask, axis=-1), cmap='viridis')
plt.title("Predicted Mask")
plt.show()


# In[ ]:




