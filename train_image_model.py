
import os
import csv
import random
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from baseline_model import BaselineEfficientNetB0


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"C:\NIH dataset\preprocessed"
MODEL_DIR = r"C:\NIH dataset\outputs\models"

os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "nih_improved_efficientnet_b0.pth"
)

BATCH_SIZE = 16
EPOCHS = 40
LEARNING_RATE = 0.0003
PATIENCE = 8

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# TRANSFORMS
# ============================================================

train_transform = transforms.Compose([

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomAffine(
        degrees=7,
        translate=(0.03, 0.03),
        scale=(0.95, 1.05)
    ),

    transforms.ColorJitter(
        brightness=0.10,
        contrast=0.10
    ),

    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


eval_transform = transforms.Normalize(
    mean=[0.5, 0.5, 0.5],
    std=[0.5, 0.5, 0.5]
)


# ============================================================
# NIH IMAGE DATASET
# ============================================================

class NIHImageDataset(Dataset):

    def __init__(self, split):

        self.folder = os.path.join(BASE_DIR, split)
        self.records = []

        self.transform = (
            train_transform if split == "train"
            else eval_transform
        )

        metadata_path = os.path.join(
            self.folder, "metadata.csv"
        )

        with open(metadata_path, "r", newline="") as file:

            reader = csv.DictReader(file)

            for row in reader:
                self.records.append(row)

        print(split, "images:", len(self.records))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        row = self.records[index]

        image_path = os.path.join(
            self.folder,
            row["Image_Name"]
        )

        image = np.load(image_path)

        image = np.transpose(image, (2, 0, 1)).copy()

        image = torch.tensor(
            image,
            dtype=torch.float32
        )

        image = self.transform(image)

        label = torch.tensor(
            int(row["Label"]),
            dtype=torch.long
        )

        return image, label


# ============================================================
# DATA LOADERS
# ============================================================

train_dataset = NIHImageDataset("train")
val_dataset = NIHImageDataset("val")
test_dataset = NIHImageDataset("test")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)


# ============================================================
# MODEL, LOSS AND OPTIMIZER
# ============================================================

model = BaselineEfficientNetB0(
    num_classes=2
).to(device)

criterion = nn.CrossEntropyLoss(
    label_smoothing=0.05
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=3
)


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_one_epoch():

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return (
        total_loss / len(train_loader),
        100 * correct / total
    )


# ============================================================
# VALIDATION FUNCTION
# ============================================================

def validate():

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return (
        total_loss / len(val_loader),
        100 * correct / total
    )


# ============================================================
# TRAINING LOOP WITH EARLY STOPPING
# ============================================================

print("\n========== IMPROVED IMAGE TRAINING ==========")

best_val_loss = float("inf")
epochs_without_improvement = 0

for epoch in range(EPOCHS):

    train_loss, train_accuracy = train_one_epoch()

    val_loss, val_accuracy = validate()

    scheduler.step(val_loss)

    current_lr = optimizer.param_groups[0]["lr"]

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
    print(f"Learning Rate: {current_lr:.7f}")
    print(f"Training Loss: {train_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        print("Best model saved!")

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping activated.")
        break


# ============================================================
# TEST EVALUATION
# ============================================================

print("\n========== FINAL TEST EVALUATION ==========")

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)

model.eval()

tn = 0
fp = 0
fn = 0
tp = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        tp += ((predictions == 1) & (labels == 1)).sum().item()
        tn += ((predictions == 0) & (labels == 0)).sum().item()
        fp += ((predictions == 1) & (labels == 0)).sum().item()
        fn += ((predictions == 0) & (labels == 1)).sum().item()


accuracy = (tp + tn) / (tp + tn + fp + fn) * 100

precision = tp / (tp + fp) * 100 if (tp + fp) else 0

recall = tp / (tp + fn) * 100 if (tp + fn) else 0

specificity = tn / (tn + fp) * 100 if (tn + fp) else 0

f1_score = (
    2 * precision * recall / (precision + recall)
    if (precision + recall) else 0
)

print("\nConfusion Matrix:")
print("TN:", tn, "FP:", fp)
print("FN:", fn, "TP:", tp)

print(f"\nTest Accuracy: {accuracy:.2f}%")
print(f"Precision: {precision:.2f}%")
print(f"Recall / Sensitivity: {recall:.2f}%")
print(f"Specificity: {specificity:.2f}%")
print(f"F1 Score: {f1_score:.2f}%")

print("\nImproved image model evaluation completed.")
print("Saved model:", MODEL_PATH)
