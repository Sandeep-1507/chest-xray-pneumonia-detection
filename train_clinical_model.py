
import pandas as pd
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path

from clinical_model import ClinicalModel

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

df = pd.read_csv("NIH_Clinical_Metadata_2862_Local.csv")

df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
df["Sex"] = df["Sex"].replace({"F": 0, "M": 1})
df["View_Position"] = df["View_Position"].replace({"AP": 0, "PA": 1})

for col in ["Sex", "View_Position", "Label"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["Split"] = df["Split"].str.lower()

# Separate existing patient-level splits
train = df[df["Split"] == "train"].copy()
val = df[df["Split"] == "val"].copy()
test = df[df["Split"] == "test"].copy()

# Normalize age using training data only
age_mean = train["Age"].mean()
age_std = train["Age"].std()

def prepare_data(data):
    age = (
        (data["Age"] - age_mean) / age_std
    ).to_numpy(dtype=np.float32).reshape(-1, 1)

    sex = np.eye(2)[data["Sex"].astype(int).to_numpy()]
    view = np.eye(2)[data["View_Position"].astype(int).to_numpy()]

    features = np.concatenate([age, sex, view], axis=1)

    x = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(
        data["Label"].to_numpy(),
        dtype=torch.long
    )

    return TensorDataset(x, y)

train_data = prepare_data(train)
val_data = prepare_data(val)
test_data = prepare_data(test)

train_loader = DataLoader(
    train_data, batch_size=32, shuffle=True
)

val_loader = DataLoader(
    val_data, batch_size=32
)

test_loader = DataLoader(
    test_data, batch_size=32
)

print("Train records:", len(train_data))
print("Validation records:", len(val_data))
print("Test records:", len(test_data))

model = ClinicalModel(input_size=5).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.01
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=4
)

Path("outputs/models").mkdir(
    parents=True, exist_ok=True
)

best_val_loss = float("inf")
patience = 10
epochs_without_improvement = 0

model_path = "outputs/models/nih_clinical_improved.pth"

for epoch in range(100):

    model.train()
    train_correct = 0
    train_total = 0

    for x, y in train_loader:

        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()

        outputs = model(x)
        loss = criterion(outputs, y)

        loss.backward()
        optimizer.step()

        predictions = outputs.argmax(dim=1)

        train_correct += (predictions == y).sum().item()
        train_total += y.size(0)

    train_acc = 100 * train_correct / train_total

    model.eval()
    val_correct = 0
    val_total = 0
    val_loss = 0

    with torch.no_grad():

        for x, y in val_loader:

            x, y = x.to(device), y.to(device)

            outputs = model(x)
            loss = criterion(outputs, y)

            val_loss += loss.item() * y.size(0)

            predictions = outputs.argmax(dim=1)

            val_correct += (predictions == y).sum().item()
            val_total += y.size(0)

    val_acc = 100 * val_correct / val_total
    val_loss /= val_total

    scheduler.step(val_loss)

    print(
        f"Epoch [{epoch+1}/100] "
        f"Train Accuracy: {train_acc:.2f}% "
        f"Val Accuracy: {val_acc:.2f}% "
        f"Val Loss: {val_loss:.4f}"
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epochs_without_improvement = 0

        torch.save(model.state_dict(), model_path)

    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= patience:
        print("Early stopping triggered.")
        break

# Load best validation checkpoint
model.load_state_dict(
    torch.load(model_path, map_location=device)
)

model.eval()
correct = 0
total = 0

with torch.no_grad():

    for x, y in test_loader:

        x, y = x.to(device), y.to(device)

        outputs = model(x)
        predictions = outputs.argmax(dim=1)

        correct += (predictions == y).sum().item()
        total += y.size(0)

test_accuracy = 100 * correct / total

print("\n========== IMPROVED CLINICAL MODEL ==========")
print(f"Best Validation Loss: {best_val_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.2f}%")
