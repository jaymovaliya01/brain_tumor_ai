import os
from pathlib import Path

import cv2


# Point to the resized dataset created by resize_images.py.
PROCESSED_DIR = Path("data/processed")
TARGET_SIZE = (224, 224)


# Search for the first image we can use as a sample check.
image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
sample_image = None

for root, _, files in os.walk(PROCESSED_DIR):
    for filename in sorted(files):
        file_path = Path(root) / filename
        if file_path.suffix.lower() in image_extensions:
            sample_image = file_path
            break
    if sample_image is not None:
        break


# Stop early if there is no resized image available to inspect.
if sample_image is None:
    print("No resized image found in data/processed")
    raise SystemExit(1)


# Load the sample image and check its shape.
image = cv2.imread(str(sample_image))
if image is None:
    print(f"Could not read sample image: {sample_image}")
    raise SystemExit(1)


# Print the image shape so you can confirm the resize worked.
print(f"Sample image: {sample_image}")
print(f"Shape: {image.shape}")


# Validate the resized dimensions.
if image.shape[0] == TARGET_SIZE[1] and image.shape[1] == TARGET_SIZE[0]:
    print("Resize verification passed")
else:
    print("Resize verification failed")
    raise SystemExit(1)
