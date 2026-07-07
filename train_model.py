import os

import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.callbacks import Callback, EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# Set the input folders that contain the training and validation image splits.
TRAIN_DIR = os.path.join("data", "split", "train")
VAL_DIR = os.path.join("data", "split", "val")


# Set the output locations for the best trained model and the training curves plot.
MODEL_DIR = "models"
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.h5")
CURVES_PATH = "training_curves.png"


# Use the four brain tumor classes in a fixed order so the generators stay aligned.
CLASS_NAMES = ["glioma", "meningioma", "pituitary", "no_tumor"]


# Create the model output directory if it does not already exist.
os.makedirs(MODEL_DIR, exist_ok=True)


# Build the image generator for the training set with augmentation.
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    horizontal_flip=True,
    rotation_range=15,
    zoom_range=0.1,
)


# Build the image generator for the validation set with rescaling only.
val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)


# Load the training images from disk and apply the requested class order.
train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(224, 224),
    batch_size=32,
    classes=CLASS_NAMES,
    class_mode="categorical",
    shuffle=True,
)


# Load the validation images from disk and keep the same class order.
val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=(224, 224),
    batch_size=32,
    classes=CLASS_NAMES,
    class_mode="categorical",
    shuffle=False,
)


# Load the ResNet50 base model without the top classification layers.
base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3),
)


# Freeze the entire base model before training the new classification head.
base_model.trainable = False


# Add the custom classification layers on top of ResNet50.
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)
output_layer = Dense(4, activation="softmax")(x)
model = Model(inputs=base_model.input, outputs=output_layer)


# Compile the model for the first training stage.
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)


# Print epoch-by-epoch accuracy after each epoch finishes.
class AccuracyPrinter(Callback):
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        print(
            f"Epoch {epoch + 1}: "
            f"accuracy={logs.get('accuracy', 0):.4f}, "
            f"val_accuracy={logs.get('val_accuracy', 0):.4f}"
        )


# Save only the best model based on validation accuracy.
checkpoint = ModelCheckpoint(
    BEST_MODEL_PATH,
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1,
)


# Stop early if validation accuracy stops improving.
early_stopping = EarlyStopping(
    monitor="val_accuracy",
    patience=5,
    restore_best_weights=True,
    mode="max",
    verbose=1,
)


# Train the new classification head while keeping the ResNet50 base frozen.
initial_history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=20,
    callbacks=[early_stopping, checkpoint, AccuracyPrinter()],
    verbose=1,
)


# Unfreeze the last 20 layers of the base model for fine-tuning.
base_model.trainable = True
for layer in base_model.layers[:-20]:
    layer.trainable = False


# Recompile with a much smaller learning rate for fine-tuning.
model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)


# Fine-tune the model for a few more epochs.
fine_tune_history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=10,
    callbacks=[early_stopping, checkpoint, AccuracyPrinter()],
    verbose=1,
)


# Combine the training history from both stages so the curves are continuous.
train_accuracy = initial_history.history["accuracy"] + fine_tune_history.history["accuracy"]
val_accuracy = initial_history.history["val_accuracy"] + fine_tune_history.history["val_accuracy"]
train_loss = initial_history.history["loss"] + fine_tune_history.history["loss"]
val_loss = initial_history.history["val_loss"] + fine_tune_history.history["val_loss"]


# Create the training curves plot with accuracy and loss side by side.
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(train_accuracy, label="train_accuracy")
plt.plot(val_accuracy, label="val_accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(train_loss, label="train_loss")
plt.plot(val_loss, label="val_loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()

plt.tight_layout()
plt.savefig(CURVES_PATH)
plt.close()


# Print the final model and curve locations for easy confirmation.
print(f"Best model saved to: {BEST_MODEL_PATH}")
print(f"Training curves saved to: {CURVES_PATH}")
