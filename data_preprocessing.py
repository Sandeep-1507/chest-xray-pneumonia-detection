
import csv
import os
import cv2
import numpy as np

CSV_PATH = r"C:\NIH dataset\NIH_Clinical_Metadata_2862_Local.csv"

OUTPUT_PATH = r"C:\NIH dataset\preprocessed"

IMAGE_SIZE = 224

os.makedirs(OUTPUT_PATH, exist_ok=True)

splits = {
    "train": [],
    "val": [],
    "test": []
}

# Read CSV
with open(CSV_PATH, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        split = row["Split"].lower()

        if split in splits:
            splits[split].append(row)


# Process images and metadata
for split_name, records in splits.items():

    output_folder = os.path.join(OUTPUT_PATH, split_name)

    os.makedirs(output_folder, exist_ok=True)

    metadata_file = os.path.join(
        output_folder,
        "metadata.csv"
    )

    with open(metadata_file, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Image_Name",
            "Age",
            "Sex",
            "View_Position",
            "Label"
        ])

        for row in records:

            image_path = row["Image_Path"]

            image = cv2.imread(image_path)

            if image is None:
                print("Image loading failed:", image_path)
                continue

            # BGR to RGB
            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            # Resize
            image = cv2.resize(
                image,
                (IMAGE_SIZE, IMAGE_SIZE)
            )

            # Normalize
            image = image.astype(np.float32) / 255.0

            # Encode metadata
            age = float(row["Age"]) / 100.0

            sex = 1 if row["Sex"].upper() == "M" else 0

            view = 1 if row["View_Position"].upper() == "PA" else 0

            # Save preprocessed image
            image_name = row["Image_Name"]

            output_name = os.path.splitext(image_name)[0] + ".npy"

            output_image_path = os.path.join(
                output_folder,
                output_name
            )

            np.save(output_image_path, image)

            # Save metadata
            writer.writerow([
                output_name,
                age,
                sex,
                view,
                row["Label"]
            ])

    print(split_name, "preprocessing completed")

print("\n========== PREPROCESSING SUMMARY ==========")

for split_name, records in splits.items():
    print(split_name, "records:", len(records))

print("Preprocessing completed successfully!")
