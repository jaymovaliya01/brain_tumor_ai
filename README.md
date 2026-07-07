# Brain Tumor MRI Classifier

This repository contains a Flask web app for brain tumor classification using a pre-trained TensorFlow/Keras model.

## Project Structure

- `app.py` — Flask application entrypoint.
- `train_model.py` — model training script using TensorFlow and ResNet50.
- `evaluate.py` — evaluation script for test dataset performance and report generation.
- `split_data.py` — dataset split helper for train/validation/test folders.
- `verify_resize.py` — optional check for resized image dimensions.
- `data/` — dataset folders and split output.
- `models/` — trained model artifacts.
- `results/` — generated reports and visualizations.
- `static/` — CSS and uploaded images.
- `templates/` — Flask HTML templates.

## Setup

1. Create and activate a Python virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   ```

2. Install dependencies:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Run the Flask app:
   ```powershell
   .\.venv\Scripts\python.exe app.py
   ```

4. Open the browser at `http://127.0.0.1:5000/`.

## Notes

- The app expects a model at `models/best_model.h5`.
- Upload an MRI image file in one of the allowed formats: PNG, JPG, JPEG, BMP, TIF, TIFF.
- Evaluation outputs are saved in `results/`.
- Use `split_data.py` and `train_model.py` only if you have the dataset available in `data/`.
