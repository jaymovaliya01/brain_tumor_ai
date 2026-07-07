import os

import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, flash, redirect, render_template, request, url_for
from tensorflow import keras
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename


# Create the Flask application and point it to the static and template folders.
app = Flask(__name__)
app.secret_key = "brain-tumor-mri-secret"


# Define the model path, upload folder, and output image path used by the app.
MODEL_PATH = os.path.join("models", "best_model.h5")
UPLOAD_FOLDER = os.path.join("static", "uploads")
HEATMAP_PATH = os.path.join("static", "heatmap.png")


# Keep the class order aligned with the training and evaluation scripts.
CLASS_NAMES = ["glioma", "meningioma", "pituitary", "no_tumor"]


# Restrict uploads to common image extensions only.
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tif", "tiff"}


# Create the upload directory if it does not already exist.
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# Cache the model so it is loaded only once.
loaded_model = None


# Store the latest uploaded image so the result page can display it if needed.
latest_upload_path = None


# Load the trained model from disk on demand.
def get_model():
    """Load the model once and reuse it for later requests."""
    global loaded_model

    if loaded_model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
        loaded_model = load_model(MODEL_PATH)

    return loaded_model


# Check whether the uploaded file has an allowed image extension.
def allowed_file(filename):
    """Return True only for filenames with a valid image extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# Find the last convolutional layer inside the model for Grad-CAM.
def find_last_conv_layer(model):
    """Search the model recursively for the last Conv2D layer."""
    last_conv_layer = None

    for layer in model.layers:
        if hasattr(layer, "layers") and layer.layers:
            nested_layer = find_last_conv_layer(layer)
            if nested_layer is not None:
                last_conv_layer = nested_layer

        if isinstance(layer, keras.layers.Conv2D):
            last_conv_layer = layer

    return last_conv_layer


# Build a Grad-CAM heatmap from the input image and the predicted class.
def make_gradcam_heatmap(model, image_array):
    """Compute a Grad-CAM heatmap for the supplied input image."""
    last_conv_layer = find_last_conv_layer(model)
    if last_conv_layer is None:
        return None
    # Build a model that maps the original model inputs to the
    # activations of the last conv layer and the model predictions.
    grad_model = keras.models.Model(
        model.inputs,
        [last_conv_layer.output, model.output],
    )

    # Ensure we have a batch dimension and correct dtype.
    image_batch = np.expand_dims(image_array, axis=0).astype("float32")

    # Some models expect a list/dict of inputs; prepare accordingly.
    if isinstance(model.inputs, list) and len(model.inputs) == 1:
        inputs_for_model = image_batch
    elif isinstance(model.inputs, list):
        # If model has multiple inputs (unlikely here), replicate the batch.
        inputs_for_model = [image_batch for _ in model.inputs]
    else:
        inputs_for_model = image_batch

    # Compute gradients of the predicted class score w.r.t conv layer outputs.
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(inputs_for_model)
        predicted_index = tf.argmax(predictions[0])
        class_channel = predictions[:, predicted_index]

    gradients = tape.gradient(class_channel, conv_outputs)
    pooled_gradients = tf.reduce_mean(gradients, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]

    # Weighted combination of forward activation maps and gradients
    heatmap = tf.reduce_sum(tf.multiply(conv_outputs, pooled_gradients), axis=-1)
    heatmap = tf.nn.relu(heatmap)
    heatmap = heatmap.numpy()

    if np.max(heatmap) > 0:
        heatmap /= np.max(heatmap)

    return heatmap


# Overlay the Grad-CAM heatmap on top of the original MRI image.
def overlay_heatmap(image_array, heatmap):
    """Return a blended MRI image with the Grad-CAM overlay applied."""
    original_image = np.uint8(np.clip(image_array * 255.0, 0, 255))
    heatmap = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(original_image, 0.6, heatmap, 0.4, 0)
    return blended


# Render the upload form when the user opens the site.
@app.route("/")
def index():
    """Show the MRI upload page."""
    return render_template("index.html")


# Accept an uploaded MRI image, run prediction, and show the result page.
@app.route("/predict", methods=["POST"])
def predict():
    """Handle file upload, preprocessing, prediction, and Grad-CAM generation."""
    global latest_upload_path

    if "file" not in request.files:
        flash("Please choose an MRI image before submitting.")
        return redirect(url_for("index"))

    file = request.files["file"]
    if file.filename == "":
        flash("Please choose an MRI image before submitting.")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash("Only image files are allowed: png, jpg, jpeg, bmp, tif, tiff.")
        return redirect(url_for("index"))

    try:
        model = get_model()
    except FileNotFoundError as error:
        flash(str(error))
        return redirect(url_for("index"))

    # Save the upload so the original image can be reused for debugging or display.
    filename = secure_filename(file.filename)
    upload_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(upload_path)
    latest_upload_path = upload_path

    # Load the image with OpenCV, resize it to 224x224, and normalize the pixel values.
    image = cv2.imread(upload_path)
    if image is None:
        flash("The uploaded file could not be read as an image.")
        return redirect(url_for("index"))

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized_image = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
    normalized_image = resized_image.astype("float32") / 255.0
    input_tensor = np.expand_dims(normalized_image, axis=0).astype("float32")

    # Prepare model input based on the model's expected input structure.
    if isinstance(model.inputs, list) and len(model.inputs) == 1:
        model_input = input_tensor
    elif isinstance(model.inputs, list):
        model_input = [input_tensor for _ in model.inputs]
    else:
        model_input = input_tensor

    # Run inference and convert the output vector into a class label and confidence score.
    predictions = model.predict(model_input, verbose=0)[0]
    predicted_index = int(np.argmax(predictions))
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(predictions[predicted_index]) * 100.0

    # Compute the Grad-CAM heatmap and save the blended overlay to static/heatmap.png.
    heatmap = make_gradcam_heatmap(model, normalized_image)
    if heatmap is None:
        flash("Grad-CAM could not be generated for this model.")
        return redirect(url_for("index"))

    overlay = overlay_heatmap(normalized_image, heatmap)
    cv2.imwrite(HEATMAP_PATH, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    # Mark tumor cases in red and no_tumor cases in green on the result page.
    result_color = "green" if predicted_class == "no_tumor" else "red"
    result_label = "No Tumor Detected" if predicted_class == "no_tumor" else "Tumor Detected"

    return render_template(
        "result.html",
        predicted_class=predicted_class,
        confidence=confidence,
        result_color=result_color,
        result_label=result_label,
        heatmap_url=url_for("static", filename="heatmap.png"),
    )


# Start the Flask development server when the file is executed directly.
if __name__ == "__main__":
    app.run(debug=True)
