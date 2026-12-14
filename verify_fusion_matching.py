
import pandas as pd
from pathlib import Path

original = pd.read_csv("NIH_Clinical_Metadata_2862_Local.csv")

for split in ["train", "val", "test"]:

    processed = pd.read_csv(
        f"preprocessed/{split}/metadata.csv"
    )

    processed["Image_Key"] = processed["Image_Name"].apply(
        lambda x: Path(str(x)).stem
    )

    original["Image_Key"] = original["Image_Name"].apply(
        lambda x: Path(str(x)).stem
    )

    merged = processed.merge(
        original[
            [
                "Image_Key",
                "Patient_ID",
                "Age",
                "Sex",
                "View_Position",
                "Label",
                "Split"
            ]
        ],
        on="Image_Key",
        how="left",
        suffixes=("_processed", "_original"),
        validate="one_to_one"
    )

    print(f"\n========== {split.upper()} ==========")

    print("Total images:", len(merged))
    print("Unmatched records:", merged["Patient_ID"].isna().sum())

    print(
        "Label mismatches:",
        (
            merged["Label_processed"]
            != merged["Label_original"]
        ).sum()
    )

    print(
        "Split mismatches:",
        (
            merged["Split"].str.lower()
            != split
        ).sum()
    )

    print("\nSample matched records:")

print(
    merged[
        [
            "Image_Key",
            "Patient_ID",
            "Age_original",
            "Sex_original",
            "View_Position_original",
            "Label_processed",
            "Label_original",
            "Split_original"
        ]
    ].head(5).to_string(index=False)
)