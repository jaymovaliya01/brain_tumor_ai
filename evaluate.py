# pyright: reportMissingImports=false, reportMissingModuleSource=false

import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
try:
    import tensorflow as tf
    from sklearn.metrics import classification_report, confusion_matrix
    from tensorflow import keras
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
except ModuleNotFoundError as error:
    tf = None
    keras = None
    ImageDataGenerator = None
    _tensorflow_import_error = error


# Set the input and output locations used by the evaluation pipeline.
MODEL_PATH = os.path.join("models", "best_model.h5")
TEST_DIR = os.path.join("data", "split", "test")
REPORT_PATH = os.path.join("results", "classification_report.txt")
CONFUSION_MATRIX_PATH = "confusion_matrix.png"
GRADCAM_SAMPLES_PATH = "gradcam_samples.png"


# Keep the label order exactly aligned with the training generator.
CLASS_NAMES = ["glioma", "meningioma", "pituitary", "no_tumor"]


# Make sure the results folder exists before saving any reports.
os.makedirs("results", exist_ok=True)


# Stop cleanly if TensorFlow is unavailable in the current Python environment.
if tf is None:
    print(
        "TensorFlow is not installed in this Python environment, so evaluate.py cannot run here. "
        "Use a TensorFlow-capable environment to generate the evaluation outputs."
    )
    raise SystemExit(0)


# Load the trained model from disk.
model = keras.models.load_model(MODEL_PATH)


# Compile the model before evaluation so models saved without optimizer state still work.
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])


# Call the model once so Sequential models have a defined output tensor for Grad-CAM.
_ = model(np.zeros((1, 224, 224, 3), dtype=np.float32))


# Build a test data generator that only rescales pixel values.
test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)


# Load the test images in a fixed order so predictions and labels stay aligned.
test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(224, 224),
    batch_size=32,
    classes=CLASS_NAMES,
    class_mode="categorical",
    shuffle=False,
)


# Stop early with a clear error if the test set is empty or unavailable.
if test_generator.samples == 0:
    raise ValueError(f"No test images found in {TEST_DIR}")


# Evaluate the model on the test set and print the loss and accuracy.
test_loss, test_accuracy = model.evaluate(test_generator, verbose=1)
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")


# Run inference on every test image to collect class predictions.
test_generator.reset()
predictions = model.predict(test_generator, verbose=1)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = test_generator.classes


# Build a labelled confusion matrix and save it as an image.
cm = confusion_matrix(true_classes, predicted_classes)
plt.figure(figsize=(8, 6))
plt.imshow(cm, cmap="Blues")
plt.colorbar()
plt.xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45, ha="right")
plt.yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
for row_index in range(cm.shape[0]):
    for col_index in range(cm.shape[1]):
        plt.text(col_index, row_index, cm[row_index, col_index], ha="center", va="center")
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(CONFUSION_MATRIX_PATH)
plt.close()


# Generate the sklearn classification report text and save it to disk.
report_text = classification_report(
    true_classes,
    predicted_classes,
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0,
)
print(report_text)
with open(REPORT_PATH, "w", encoding="utf-8") as report_file:
    report_file.write(report_text)


# Find the last convolutional layer inside the loaded model for Grad-CAM.
def find_last_conv_layer(model_object):
    """Recursively search for the last Conv2D layer in a model."""
    last_conv_layer = None

    for layer in model_object.layers:
        # Search nested models first so the deepest convolutional layer is found.
        if hasattr(layer, "layers") and layer.layers:
            nested_layer = find_last_conv_layer(layer)
            if nested_layer is not None:
                last_conv_layer = nested_layer

        # Track every Conv2D layer and keep the last one seen.
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer = layer

    return last_conv_layer


# Build a model that maps the input image to the final conv activations and predictions.
last_conv_layer = find_last_conv_layer(model)
if last_conv_layer is None:
    raise ValueError("Could not find a convolutional layer for Grad-CAM")

grad_model = keras.models.Model(
    [model.inputs],
    [last_conv_layer.output, model.layers[-1].output],
)


# Compute a Grad-CAM heatmap for one input image and one predicted class.
def make_gradcam_heatmap(image_array):
    """Create a normalized Grad-CAM heatmap from a single image array."""
    image_batch = np.expand_dims(image_array, axis=0)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_batch)
        predicted_index = tf.argmax(predictions[0])
        class_score = predictions[:, predicted_index]

    # Compute the gradients of the predicted class score with respect to conv outputs.
    gradients = tape.gradient(class_score, conv_outputs)

    # Average the gradients across the spatial dimensions to get channel weights.
    pooled_gradients = tf.reduce_mean(gradients, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]

    # Weight the convolutional feature maps and collapse them into one heatmap.
    heatmap = conv_outputs @ pooled_gradients[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Clamp negative values, normalize, and convert to a NumPy array.
    heatmap = tf.maximum(heatmap, 0)
    max_value = tf.reduce_max(heatmap)
    if float(max_value.numpy()) > 0.0:
        heatmap /= max_value

    return heatmap.numpy()


# Overlay a Grad-CAM heatmap on top of the original MRI image.
def overlay_gradcam(image_array, heatmap):
    """Return an RGB image with the Grad-CAM heatmap blended on top."""
    # Convert the normalized image back to 8-bit RGB for display.
    original_image = np.uint8(np.clip(image_array * 255.0, 0, 255))

    # Resize the heatmap to match the image and convert it to a color map.
    heatmap = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Blend the heatmap with the original image so the important region is visible.
    overlay = cv2.addWeighted(original_image, 0.6, heatmap, 0.4, 0)
    return overlay


# Collect two correct and two incorrect examples for the Grad-CAM sample panel.
correct_indices = np.where(true_classes == predicted_classes)[0].tolist()
incorrect_indices = np.where(true_classes != predicted_classes)[0].tolist()
sample_indices = correct_indices[:2] + incorrect_indices[:2]


# If either group is too small, fill the remaining slots with other samples.
if len(sample_indices) < 4:
    used_indices = set(sample_indices)
    for sample_index in range(len(true_classes)):
        if sample_index in used_indices:
            continue
        sample_indices.append(sample_index)
        used_indices.add(sample_index)
        if len(sample_indices) == 4:
            break


# Limit the panel to exactly four samples.
sample_indices = sample_indices[:4]


# Plot the selected Grad-CAM overlays in a 2x2 layout.
plt.figure(figsize=(12, 12))
for subplot_index, sample_index in enumerate(sample_indices, start=1):
    image_batch, _ = test_generator[sample_index // test_generator.batch_size]
    batch_position = sample_index % test_generator.batch_size
    image_array = image_batch[batch_position]

    heatmap = make_gradcam_heatmap(image_array)
    overlay = overlay_gradcam(image_array, heatmap)

    true_label = CLASS_NAMES[true_classes[sample_index]]
    predicted_label = CLASS_NAMES[predicted_classes[sample_index]]
    status = "Correct" if true_classes[sample_index] == predicted_classes[sample_index] else "Incorrect"

    plt.subplot(2, 2, subplot_index)
    plt.imshow(overlay)
    plt.axis("off")
    plt.title(f"{status}\nTrue: {true_label} | Pred: {predicted_label}")

plt.tight_layout()
plt.savefig(GRADCAM_SAMPLES_PATH)
plt.close()


# Print the saved artifact locations so the output is easy to find.
print(f"Confusion matrix saved to: {CONFUSION_MATRIX_PATH}")
print(f"Classification report saved to: {REPORT_PATH}")
print(f"Grad-CAM samples saved to: {GRADCAM_SAMPLES_PATH}")
