# evaluate_model.py
import tensorflow as tf
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import numpy as np
import os
import pickle

# --- Config ---
dataset_path = 'data/test'
img_size = 48
batch_size = 32
seed = 42
model_path = 'models/best_model.h5'
history_path = 'models/history.pkl'
SAVE_PLOTS = True  # nếu True sẽ lưu hình vào folder 'plots'
class_names = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

# --- Load trained model ---
model = load_model(model_path)

# --- Load test dataset ---
img_size = 48
batch_size = 32
class_names = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

test_dataset = tf.keras.utils.image_dataset_from_directory(
    "data/test",
    labels="inferred",
    label_mode="int",
    image_size=(img_size, img_size),
    color_mode="grayscale",
    batch_size=batch_size,
    shuffle=False
)
test_dataset = test_dataset.map(lambda x, y: (x/255.0, y))

# --- Dự đoán ---
y_true = np.concatenate([y.numpy() for x, y in test_dataset], axis=0)
y_pred_probs = model.predict(test_dataset)
y_pred = np.argmax(y_pred_probs, axis=1)


print("All class names:", class_names)
print("Classes in y_true:", np.unique(y_true))


# --- Classification report (precision, recall, F1) ---
report = classification_report(y_true, y_pred, target_names=class_names)
print("Classification Report:\n", report)
with open("plots/classification_report.txt", "w") as f:
    f.write(report)

# --- Confusion matrix ---
cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(cmap='Blues', xticks_rotation=45)
plt.title("Confusion Matrix")
if SAVE_PLOTS:
    os.makedirs('plots', exist_ok=True)
    plt.savefig('plots/confusion_matrix.png', bbox_inches='tight')
plt.show()

# --- Plot accuracy/loss if history.pkl exists ---
if os.path.exists(history_path):
    with open(history_path, "rb") as f:
        history = pickle.load(f)

    # Accuracy
    plt.plot(history['accuracy'], label='train')
    plt.plot(history['val_accuracy'], label='val')
    plt.title("Accuracy")
    plt.legend()
    if SAVE_PLOTS:
        plt.savefig('plots/accuracy.png', bbox_inches='tight')
    plt.show()

    # Loss
    plt.plot(history['loss'], label='train')
    plt.plot(history['val_loss'], label='val')
    plt.title("Loss")
    plt.legend()
    if SAVE_PLOTS:
        plt.savefig('plots/loss.png', bbox_inches='tight')
    plt.show()
else:
    print("history.pkl not found, skip plotting accuracy/loss.")
