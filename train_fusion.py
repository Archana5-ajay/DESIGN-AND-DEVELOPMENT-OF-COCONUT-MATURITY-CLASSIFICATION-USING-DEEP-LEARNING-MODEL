
# ---------------- IMPORTS ----------------
import torch
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image
import cv2

from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import models, transforms
from sklearn.metrics import accuracy_score, f1_score

# ---------------- CONFIG ----------------
CSV_PATH = r"C:\Users\archa\OneDrive\Desktop\proj-end\dataset\coconut_with_weather.csv"

IMAGE_MODEL_PATH = r"C:\Users\archa\OneDrive\Desktop\proj-end\models\image_branch_model.pth"
WEATHER_MODEL_PATH = r"C:\Users\archa\OneDrive\Desktop\proj-end\models\weather_model.pth"

ENCODER_PATH = r"C:\Users\archa\OneDrive\Desktop\proj-end\models\weather_label_encoder.pkl"
SCALER_PATH = r"C:\Users\archa\OneDrive\Desktop\proj-end\models\weather_scaler.pkl"

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 25
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- LOAD ----------------
with open(ENCODER_PATH, "rb") as f:
    label_encoder = pickle.load(f)

with open(SCALER_PATH, "rb") as f:
    scaler = pickle.load(f)

num_classes = len(label_encoder.classes_)

# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# ---------------- CONTOUR ----------------
def extract_contour_features(path):
    img = cv2.imread(path)

    if img is None:
        return np.zeros(5, dtype=np.float32)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return np.zeros(5, dtype=np.float32)

    cnt = max(contours, key=cv2.contourArea)

    area = cv2.contourArea(cnt)
    peri = cv2.arcLength(cnt, True)
    x, y, w, h = cv2.boundingRect(cnt)
    ratio = w / (h + 1e-5)

    return np.array([area, peri, w, h, ratio], dtype=np.float32)

# ---------------- DATASET ----------------
class FusionDataset(Dataset):
    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # IMAGE
        img_path = row["image_path"]
        try:
            image = Image.open(img_path).convert("RGB")
        except:
            image = Image.fromarray(np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8))

        image_tensor = transform(image)

        # CONTOUR
        contour = extract_contour_features(img_path)
        contour_tensor = torch.tensor(contour, dtype=torch.float32)

        # WEATHER (8 FEATURES)
        base_features = [
            row["temperature"],
            row["humidity"],
            row["rainfall"],
            row["sunshine"],
            row["wind_speed"]
        ]

        season = int(row["season"])
        season_onehot = [0, 0, 0]
        if season < 3:
            season_onehot[season] = 1

        weather = np.array(base_features + season_onehot, dtype=np.float32)

        weather = scaler.transform([weather])[0]
        weather_tensor = torch.tensor(weather, dtype=torch.float32)

        # LABEL (FIXED)
        label = label_encoder.transform([row["maturity_label"]])[0]
        label_tensor = torch.tensor(label, dtype=torch.long)

        return image_tensor, contour_tensor, weather_tensor, label_tensor

# ---------------- DATA LOADERS ----------------
dataset = FusionDataset(CSV_PATH)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_ds, val_ds = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

# ---------------- MODEL ----------------
class ImageExtractor(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn = models.mobilenet_v2(weights="DEFAULT")
        self.cnn.classifier = nn.Identity()

        self.contour_fc = nn.Sequential(
            nn.Linear(5, 32),
            nn.ReLU(),
            nn.Linear(32, 32)
        )

    def forward(self, img, cont):
        return torch.cat([self.cnn(img), self.contour_fc(cont)], dim=1)

class WeatherExtractor(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(8, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32)
        )

    def forward(self, x):
        return self.net(x)

class FusionModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.img = ImageExtractor()
        self.weather = WeatherExtractor()

        self.fc = nn.Sequential(
            nn.Linear(1312 + 32, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, img, cont, weather):
        x1 = self.img(img, cont)
        x2 = self.weather(weather)
        return self.fc(torch.cat([x1, x2], dim=1))

model = FusionModel(num_classes).to(DEVICE)

# ---------------- SAFE LOAD ----------------
def safe_load(model_part, path):
    try:
        weights = torch.load(path, map_location=DEVICE)
        model_dict = model_part.state_dict()

        filtered = {k: v for k, v in weights.items()
                    if k in model_dict and model_dict[k].shape == v.shape}

        model_dict.update(filtered)
        model_part.load_state_dict(model_dict)

        print(f" Loaded {len(filtered)} layers from {path}")
    except Exception as e:
        print(f" Could not load: {e}")

print("\n Loading pretrained weights...")
safe_load(model.img, IMAGE_MODEL_PATH)
safe_load(model.weather, WEATHER_MODEL_PATH)

# ---------------- TRAIN ----------------
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

best_acc = 0

print("\n Training started...\n")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for img, cont, weather, labels in tqdm(train_loader):
        img = img.to(DEVICE)
        cont = cont.to(DEVICE)
        weather = weather.to(DEVICE)
        labels = labels.long().to(DEVICE)  # EXTRA SAFETY

        outputs = model(img, cont, weather)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()

    # ---------------- VALIDATION ----------------
    model.eval()
    preds, y_true = [], []

    with torch.no_grad():
        for img, cont, weather, labels in val_loader:
            img = img.to(DEVICE)
            cont = cont.to(DEVICE)
            weather = weather.to(DEVICE)

            outputs = model(img, cont, weather)
            pred = torch.argmax(outputs, dim=1).cpu().numpy()

            preds.extend(pred)
            y_true.extend(labels.numpy())

    acc = accuracy_score(y_true, preds)
    f1 = f1_score(y_true, preds, average="weighted")

    print(f"\n Epoch {epoch+1} | Loss: {total_loss:.4f} | Acc: {acc:.4f} | F1: {f1:.4f}")

    if acc > best_acc:
        best_acc = acc
        torch.save(model.state_dict(), "fusion_model.pth")
        print(" Best model saved!")

print("\n Training Complete!")
print(f"Best Accuracy: {best_acc:.4f}")