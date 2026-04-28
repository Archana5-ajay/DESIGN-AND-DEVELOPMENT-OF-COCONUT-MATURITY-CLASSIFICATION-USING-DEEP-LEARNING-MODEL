import os
import cv2
import torch
import numpy as np
from tqdm import tqdm
from torch import nn
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image

#  CONFIG 
DATASET_PATH = r"C:\Users\archa\OneDrive\Desktop\proj-end\dataset\train"
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 12
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# TRANSFORMS (WITH AUGMENTATION)
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
])

# CONTOUR FEATURES
def extract_contour_features(image_path):
    img = cv2.imread(image_path)

    if img is None:
        return np.zeros(5, dtype=np.float32)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return np.zeros(5, dtype=np.float32)

    cnt = max(contours, key=cv2.contourArea)

    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)
    x, y, w, h = cv2.boundingRect(cnt)
    aspect_ratio = float(w) / (h + 1e-5)

    features = np.array([area, perimeter, w, h, aspect_ratio], dtype=np.float32)

    # CRITICAL NORMALIZATION 
    features[0] /= 100000.0   # area
    features[1] /= 10000.0    # perimeter
    features[2] /= 1000.0     # width
    features[3] /= 1000.0     # height

    return features

# DATASET
class CoconutDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.samples = []
        self.transform = transform

        self.class_names = sorted([
            d for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d))
        ])

        for label, class_name in enumerate(self.class_names):
            class_dir = os.path.join(root_dir, class_name)

            for file in os.listdir(class_dir):
                path = os.path.join(class_dir, file)

                if os.path.isfile(path) and not file.startswith("."):
                    self.samples.append((path, label))

        print(f"Loaded {len(self.samples)} images from {len(self.class_names)} classes.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        try:
            image = Image.open(img_path).convert("RGB")
        except:
            image = Image.fromarray(np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8))

        image_tensor = self.transform(image)

        contour_features = extract_contour_features(img_path)
        contour_tensor = torch.tensor(contour_features, dtype=torch.float32)

        return image_tensor, contour_tensor, torch.tensor(label, dtype=torch.long)

# MODEL
class ImageBranchModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.cnn = models.mobilenet_v2(weights="DEFAULT")
        self.cnn.classifier = nn.Identity()

        self.contour_fc = nn.Sequential(
            nn.Linear(5, 32),
            nn.ReLU(),
            nn.Linear(32, 32)
        )

        self.classifier = nn.Sequential(
            nn.Linear(1280 + 32, 128),
            nn.ReLU(),
            nn.Dropout(0.3),          # Regularization
            nn.Linear(128, num_classes)
        )

    def forward(self, image, contour):
        img_features = self.cnn(image)
        contour_features = self.contour_fc(contour)

        fused = torch.cat([img_features, contour_features], dim=1)
        return self.classifier(fused)

# LOAD DATA 
dataset = CoconutDataset(DATASET_PATH, transform)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

num_classes = len(dataset.class_names)
model = ImageBranchModel(num_classes).to(DEVICE)

# Label smoothing - stability
criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

# AdamW 
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

#  TRAIN LOOP 
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for images, contours, labels in tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):

        images = images.to(DEVICE)
        contours = contours.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images, contours)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()

        # Prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()
        total_loss += loss.item()

    scheduler.step()

    print(f"Epoch {epoch+1} Loss: {total_loss:.4f}")

# SAVE MODEL
torch.save(model.state_dict(), "image_branch_model.pth")
print("Image branch training complete.")