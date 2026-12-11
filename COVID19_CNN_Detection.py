import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report

# 1. Project settings
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 10

DATASET_PATH = "Dataset"
MODEL_PATH = "Model"
RESULT_PATH = "Result"

os.makedirs(MODEL_PATH, exist_ok=True)
os.makedirs(RESULT_PATH, exist_ok=True)

# 2. Check dataset folders
classes = ["COVID", "NORMAL", "PNEUMONIA"]

for folder in classes:
    path = os.path.join(DATASET_PATH, folder)
    if not os.path.isdir(path):
        raise FileNotFoundError(
            f"Missing folder: {path}"
        )

# 3. Prepare images
datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    classes=classes,
    subset="training",
    shuffle=True,
    seed=42
)

validation_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    classes=classes,
    subset="validation",
    shuffle=False,
    seed=42
)

print("\nClass labels:", train_data.class_indices)

# 4. Build CNN model
model = models.Sequential([
    layers.Input(shape=(128, 128, 3)),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),

    layers.Dense(3, activation="softmax")
])

# 5. Compile model
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# 6. Display model
model.summary()

# 7. Train model
history = model.fit(
    train_data,
    validation_data=validation_data,
    epochs=EPOCHS
)


# 8. Save trained model
model.save(
    os.path.join(MODEL_PATH, "covid19_cnn_model.keras")
)
# 9. Accuracy graph
plt.figure(figsize=(8, 5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("CNN Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(RESULT_PATH, "training_accuracy.png")
)
plt.show()

# 10. Loss graph
plt.figure(figsize=(8, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("CNN Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(RESULT_PATH, "training_loss.png")
)
plt.show()

# 11. Evaluate validation images
validation_data.reset()

predictions = model.predict(validation_data)

predicted_classes = np.argmax(predictions, axis=1)
actual_classes = validation_data.classes

class_names = list(train_data.class_indices.keys())

# 12. Confusion matrix
cm = confusion_matrix(
    actual_classes,
    predicted_classes
)

plt.figure(figsize=(7, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("COVID-19 CNN Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.savefig(
    os.path.join(RESULT_PATH, "confusion_matrix.png")
)
plt.show()

# 13. Classification report
print("\nCLASSIFICATION REPORT\n")

print(
    classification_report(
        actual_classes,
        predicted_classes,
        target_names=class_names,
        zero_division=0
    )
)

print("\nModel training completed!")
print("Trained model saved successfully.")
print("Graphs saved in the Result folder.")
# Plot Training and Validation Loss

plt.figure(figsize=(8, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["validation_loss"], label="Validation Loss")

plt.title("CNN Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.savefig("Result/training_loss.png")
plt.show()