from csv import DictWriter
from pathlib import Path
import shutil

from sklearn.model_selection import train_test_split


# Use the processed resized dataset when it exists, and fall back to the existing
# resized output in this workspace so the script still runs before data/processed is created.
SOURCE_ROOT = Path("data/processed")
if not SOURCE_ROOT.exists():
    SOURCE_ROOT = Path("data/resized")


# Create the final dataset split folders under data/split.
OUTPUT_ROOT = Path("data/split")


# Save the per-class counts in a simple CSV report at the project root data folder.
SUMMARY_CSV = Path("data/split_summary.csv")


# Keep the class names consistent with the requested output structure.
CLASS_NAME_MAP = {
    "notumor": "no_tumor",
}


# Only files with these extensions will be treated as images.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# Collect the resized image paths grouped by class name.
class_to_files = {}


# Walk the source tree and collect every image file under its class folder.
for file_path in SOURCE_ROOT.rglob("*"):
    if not file_path.is_file():
        continue
    if file_path.suffix.lower() not in IMAGE_EXTENSIONS:
        continue

    # Normalize folder names so the output always uses the requested labels.
    class_name = CLASS_NAME_MAP.get(file_path.parent.name, file_path.parent.name)
    class_to_files.setdefault(class_name, []).append(file_path)


# Make sure the output root exists before copying any files.
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


# Store rows for the summary CSV and final console table.
summary_rows = []


# Split each class independently so every label is represented in train, val, and test.
for class_name in sorted(class_to_files):
    image_files = sorted(class_to_files[class_name])

    # Handle very small classes safely without crashing.
    if len(image_files) < 4:
        train_files = image_files
        val_files = []
        test_files = []
    else:
        # First split: 70% train and 30% temporary validation/test set.
        train_files, temp_files = train_test_split(
            image_files,
            test_size=0.30,
            random_state=42,
            shuffle=True,
        )

        # Second split: split the temporary 30% evenly into validation and test.
        val_files, test_files = train_test_split(
            temp_files,
            test_size=0.50,
            random_state=42,
            shuffle=True,
        )

    # Create the destination folders for the current class.
    for subset_name in ("train", "val", "test"):
        (OUTPUT_ROOT / subset_name / class_name).mkdir(parents=True, exist_ok=True)

    # Copy the train images into the train folder.
    for source_file in train_files:
        destination_file = OUTPUT_ROOT / "train" / class_name / source_file.name
        shutil.copy2(source_file, destination_file)

    # Copy the validation images into the val folder.
    for source_file in val_files:
        destination_file = OUTPUT_ROOT / "val" / class_name / source_file.name
        shutil.copy2(source_file, destination_file)

    # Copy the test images into the test folder.
    for source_file in test_files:
        destination_file = OUTPUT_ROOT / "test" / class_name / source_file.name
        shutil.copy2(source_file, destination_file)

    # Print a one-line progress update for the current class.
    print(f"{class_name} done")

    # Save the counts for the CSV report and console summary.
    summary_rows.append(
        {
            "class_name": class_name,
            "train_count": len(train_files),
            "val_count": len(val_files),
            "test_count": len(test_files),
        }
    )


# Write the split counts to a CSV file for easy checking later.
with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as csv_file:
    writer = DictWriter(csv_file, fieldnames=["class_name", "train_count", "val_count", "test_count"])
    writer.writeheader()
    writer.writerows(summary_rows)


# Print a compact summary table so the split can be verified quickly.
print("\nSummary")
print(f"{'class name':<15}{'train':>8}{'val':>8}{'test':>8}")
for row in summary_rows:
    print(f"{row['class_name']:<15}{row['train_count']:>8}{row['val_count']:>8}{row['test_count']:>8}")
