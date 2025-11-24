import pandas as pd
import numpy as np
import os
import cv2
from tensorflow.keras.utils import to_categorical #One-hot encode label
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.layers import RandomFlip, RandomRotation, RandomContrast, RandomBrightness
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Input
import pickle

dataset_path = 'data/train'
img_size = 48
batch_size = 64
validation_split = 0.2
seed = 42

# --- Load dataset train/validation ---
train_dataset = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=validation_split,
    subset="training",
    seed=seed,
    color_mode='grayscale',
    image_size=(img_size, img_size),
    label_mode='categorical',
    batch_size=batch_size
)

val_dataset = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=validation_split,
    subset="validation",
    seed=seed,
    color_mode='grayscale',
    image_size=(img_size, img_size),
    label_mode="categorical",
    batch_size=batch_size
)
# get class_names and num_classes
class_names = train_dataset.class_names
num_classes = len(train_dataset.class_names) 

# Normalize img into [0, 1] range values
train_dataset = train_dataset.map(lambda x, y: (x/255.0, y))
val_dataset = val_dataset.map(lambda x, y: (x/255.0, y))


# Optimize pipeline
train_dataset = train_dataset.cache().prefetch(tf.data.AUTOTUNE)
val_dataset = val_dataset.cache().prefetch(tf.data.AUTOTUNE)

# --- Kiểm tra thử 1 batch ---
for images, labels in train_dataset.take(1):
    print(images.shape)  # (64, 48, 48, 1)
    print(labels.shape)  # (64, num_classes)
    
#--- Build CNN ---

# Data augmentation
data_augmentation = Sequential([
    RandomFlip("horizontal"),
    RandomRotation(0.1)
           # brightness ±30%
])

model = Sequential([
    Input(shape=(img_size, img_size, 1)),
    data_augmentation,
    
    Conv2D(32, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2, 2),
    
    Conv2D(64, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2, 2),
    
    Conv2D(128, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2, 2),
    
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(num_classes, activation='softmax')
    ])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)


model.summary()


# --- Popular Callbacks ---
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5, 
    restore_best_weights=True
)
checkpoint = ModelCheckpoint(
    'models/best_model.h5',
    monitor='val_loss',
    save_best_only=True
)

# --- Train model ---
epochs = 30
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=epochs,
    callbacks=[early_stop, checkpoint]
)


# Lưu history vào file
with open("models/history.pkl", "wb") as f:
    pickle.dump(history.history, f)


