
# ---------------- IMPORTS ----------------
import os
import pickle
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

# ---------------- CONFIG ----------------
CSV_PATH = r"C:\Users\archa\OneDrive\Desktop\proj-end\dataset\coconut_with_weather.csv"

OUTPUT_DIR = "models"
os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = 32
EPOCHS = 50
LR = 1e-4   #  learning rate
VAL_SPLIT = 0.2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_FEATURES = 6

# ---------------- LOAD DATA ----------------
print("🔄 Loading dataset...")
df = pd.read_csv(CSV_PATH)

required_cols = [
    "temperature", "humidity", "rainfall",
    "sunshine", "wind_speed", "season", "maturity_label"
]

missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

# ---------------- ENCODE LABEL ----------------
label_encoder = LabelEncoder()
df["label"] = label_encoder.fit_transform(df["maturity_label"])

# ---------------- FEATURE ENGINEERING ----------------
# One-hot encode season
season_encoded = pd.get_dummies(df["season"], prefix="season")

df_features = pd.concat([
    df[["temperature", "humidity", "rainfall", "sunshine", "wind_speed"]],
    season_encoded
], axis=1)

X = df_features.values.astype(np.float32)
y = df["label"].values

# ---------------- SCALING ----------------
scaler = StandardScaler()
X = scaler.fit_transform(X)

print("Feature shape:", X.shape)
print("Max:", np.max(X), "Min:", np.min(X))

# ---------------- CLASS WEIGHTS ----------------
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y),
    y=y
)

class_weights = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)

# ---------------- DATASET ----------------
class WeatherDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

dataset = WeatherDataset(X, y)

# Split
val_size = int(len(dataset) * VAL_SPLIT)
train_size = len(dataset) - val_size

train_ds, val_ds = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

print(f"Train: {train_size} | Val: {val_size}")

# ---------------- MODEL ----------------
class WeatherModel(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)

model = WeatherModel(X.shape[1], len(label_encoder.classes_)).to(DEVICE)

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# ---------------- TRAINING ----------------
best_acc = 0
patience = 5
counter = 0

print("\n🚀 Training started...\n")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)

        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()

    # ---------------- VALIDATION ----------------
    model.eval()
    preds, labels = [], []

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            outputs = model(X_batch.to(DEVICE))
            pred = torch.argmax(outputs, dim=1).cpu().numpy()

            preds.extend(pred)
            labels.extend(y_batch.numpy())

    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="weighted")

    print(f"Epoch {epoch+1:02d} | Loss: {total_loss:.4f} | Acc: {acc:.4f} | F1: {f1:.4f}")

    # ---------------- EARLY STOPPING ----------------
    if acc > best_acc:
        best_acc = acc
        counter = 0

        torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "weather_model.pth"))
    else:
        counter += 1

    if counter >= patience:
        print("⛔ Early stopping triggered")
        break

# ---------------- SAVE ----------------
with open(os.path.join(OUTPUT_DIR, "weather_scaler.pkl"), "wb") as f:
    pickle.dump(scaler, f)

with open(os.path.join(OUTPUT_DIR, "weather_label_encoder.pkl"), "wb") as f:
    pickle.dump(label_encoder, f)

print("\n✅ Training Complete!")
print(f"Best Accuracy: {best_acc:.4f}")