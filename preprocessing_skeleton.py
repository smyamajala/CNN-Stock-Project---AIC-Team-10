
"""
Load, preprocess, and chronologically split sample candlestick images.

Features:
- Loads images using ImageFolder.
- Reads metadata from sample_manifest.csv.
- Groups images with the same start date.
- Creates chronological 70/15/15 splits.
- Removes samples whose target dates cross split boundaries.
- Prints class distributions for each split.
"""

import os
import pandas as pd

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_DIR = "sample_candlesticks"
MANIFEST = "sample_manifest.csv"


class DataConfig:

    img_size = (256, 256)
    batch_size = 8

    train_split = 0.70
    val_split = 0.15
    test_split = 0.15


# ==========================================
# 2. IMAGE TRANSFORMATIONS
# ==========================================

transform = transforms.Compose([

    transforms.Resize(DataConfig.img_size),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )

])


# ==========================================
# 3. PRINT CLASS DISTRIBUTION
# ==========================================

def print_class_counts(name, subset, dataset):

    labels = [
        dataset.targets[i]
        for i in subset.indices
    ]

    down_count = labels.count(0)
    up_count = labels.count(1)
    total = len(labels)

    print(f"\n{name} class distribution:")
    print(f"DOWN: {down_count} ({down_count / total:.1%})")
    print(f"UP:   {up_count} ({up_count / total:.1%})")


# ==========================================
# 4. LOAD AND PREPROCESS DATASET
# ==========================================

def get_dataloaders():

    # Load images
    dataset = datasets.ImageFolder(
        root=DATA_DIR,
        transform=transform
    )

    if len(dataset) == 0:
        raise ValueError("No images found in sample dataset.")

    print("Dataset size:", len(dataset))
    print("Class mapping:", dataset.class_to_idx)

    if dataset.class_to_idx != {"DOWN": 0, "UP": 1}:
        raise ValueError("Unexpected class mapping.")

    # --------------------------------------
    # LOAD MANIFEST
    # --------------------------------------

    if not os.path.exists(MANIFEST):

        raise FileNotFoundError(
            f"{MANIFEST} not found. "
            "Run generate_images.py first."
        )

    manifest = pd.read_csv(MANIFEST)

    required_columns = {
        "filename",
        "ticker",
        "label",
        "start_date",
        "end_date",
        "target_date"
    }

    if not required_columns.issubset(manifest.columns):
        raise ValueError("Manifest is missing required columns.")

    manifest["start_date"] = pd.to_datetime(
        manifest["start_date"]
    )

    manifest["target_date"] = pd.to_datetime(
        manifest["target_date"]
    )

    if manifest["filename"].duplicated().any():
        raise ValueError("Duplicate filenames found in manifest.")

    metadata = manifest.set_index("filename").to_dict("index")

    # --------------------------------------
    # MATCH IMAGES WITH METADATA
    # --------------------------------------

    image_metadata = []

    for index, (path, label) in enumerate(dataset.samples):

        filename = os.path.basename(path)

        if filename not in metadata:
            raise ValueError(
                f"Missing metadata for {filename}"
            )

        info = metadata[filename]

        if info["label"] not in dataset.class_to_idx:
            raise ValueError(
                f"Invalid label for {filename}"
            )

        expected_label = dataset.class_to_idx[
            info["label"]
        ]

        if label != expected_label:
            raise ValueError(
                f"Label mismatch for {filename}"
            )

        image_metadata.append({

            "index": index,
            "ticker": info["ticker"],
            "start_date": info["start_date"],
            "target_date": info["target_date"]

        })

    # Check that manifest and image folder agree
    if len(image_metadata) != len(dataset):
        raise ValueError("Image/manifest count mismatch.")

    if len(metadata) != len(dataset):
        raise ValueError(
            "Manifest and image folder contain different "
            "numbers of samples."
        )

    print("Manifest successfully matched with images.")

    # ======================================
    # 5. GROUP IMAGES BY START DATE
    # ======================================

    unique_dates = sorted({

        item["start_date"]
        for item in image_metadata

    })

    date_count = len(unique_dates)

    print("Unique start dates:", date_count)

    if date_count < 3:
        raise ValueError(
            "Not enough unique dates for three splits."
        )

    if abs(
        DataConfig.train_split
        + DataConfig.val_split
        + DataConfig.test_split
        - 1.0
    ) > 1e-9:

        raise ValueError(
            "Split percentages must add up to 1."
        )

    # --------------------------------------
    # CALCULATE CHRONOLOGICAL BOUNDARIES
    # --------------------------------------

    train_end = int(
        date_count * DataConfig.train_split
    )

    val_end = int(
        date_count *
        (DataConfig.train_split + DataConfig.val_split)
    )

    train_end = max(1, train_end)

    val_end = max(train_end + 1, val_end)
    val_end = min(val_end, date_count - 1)

    train_dates = set(unique_dates[:train_end])

    val_dates = set(
        unique_dates[train_end:val_end]
    )

    test_dates = set(
        unique_dates[val_end:]
    )

    val_start = min(val_dates)
    test_start = min(test_dates)

    # ======================================
    # 6. CREATE CHRONOLOGICAL GROUPS
    # ======================================

    train_candidates = [

        item for item in image_metadata

        if item["start_date"] in train_dates

    ]

    val_candidates = [

        item for item in image_metadata

        if item["start_date"] in val_dates

    ]

    test_candidates = [

        item for item in image_metadata

        if item["start_date"] in test_dates

    ]

    # ======================================
    # 7. TEMPORAL PURGE
    # ======================================

    # Remove training samples whose target dates
    # reach or cross the validation boundary.

    train_items = [

        item for item in train_candidates

        if item["target_date"] < val_start

    ]

    # Remove validation samples whose target dates
    # reach or cross the testing boundary.

    val_items = [

        item for item in val_candidates

        if item["target_date"] < test_start

    ]

    test_items = test_candidates

    print("\nTemporal purge:")

    print(
        "Training candidates:",
        len(train_candidates)
    )

    print(
        "Training samples removed:",
        len(train_candidates) - len(train_items)
    )

    print(
        "Validation candidates:",
        len(val_candidates)
    )

    print(
        "Validation samples removed:",
        len(val_candidates) - len(val_items)
    )

    # ======================================
    # 8. CONVERT TO DATASET INDICES
    # ======================================

    train_indices = [
        item["index"]
        for item in train_items
    ]

    val_indices = [
        item["index"]
        for item in val_items
    ]

    test_indices = [
        item["index"]
        for item in test_items
    ]

    if not train_indices or not val_indices or not test_indices:

        raise ValueError(
            "A dataset split is empty after temporal purging. "
            "The sample may be too small for these boundaries."
        )

    # ======================================
    # 9. CREATE SUBSETS
    # ======================================

    train_dataset = Subset(
        dataset,
        train_indices
    )

    val_dataset = Subset(
        dataset,
        val_indices
    )

    test_dataset = Subset(
        dataset,
        test_indices
    )

    # ======================================
    # 10. CREATE DATALOADERS
    # ======================================

    train_loader = DataLoader(
        train_dataset, sample_candlesticks
        batch_size=DataConfig.batch_size, 
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=DataConfig.batch_size, 
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=DataConfig.batch_size, 
        shuffle=False,
        num_workers=0
    )

    # ======================================
    # 11. DISPLAY DATASET INFORMATION
    # ======================================

    print("\nPreprocessing complete!")

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Testing samples:", len(test_dataset))

    total = len(dataset)

    print("\nSplit percentages:")

    print(
        f"Training: {len(train_dataset) / total:.1%}"
    )

    print(
        f"Validation: {len(val_dataset) / total:.1%}"
    )

    print(
        f"Testing: {len(test_dataset) / total:.1%}"
    )

    # ======================================
    # 12. DISPLAY DATE BOUNDARIES
    # ======================================

    print("\nSplit date boundaries:")

    print(
        "Training:",
        min(train_dates),
        "to",
        max(train_dates)
    )

    print(
        "Validation:",
        min(val_dates),
        "to",
        max(val_dates)
    )

    print(
        "Testing:",
        min(test_dates),
        "to",
        max(test_dates)
    )

    # ======================================
    # 13. DISPLAY CLASS DISTRIBUTIONS
    # ======================================

    print_class_counts(
        "Training",
        train_dataset,
        dataset
    )

    print_class_counts(
        "Validation",
        val_dataset,
        dataset
    )

    print_class_counts(
        "Testing",
        test_dataset,
        dataset
    )

    return (
        train_loader,
        val_loader,
        test_loader
    )


# ==========================================
# 14. MAIN
# ==========================================

if __name__ == "__main__":

    get_dataloaders()
