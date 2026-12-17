import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

# ---------------- PATH FIX ----------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

# ---------------- CONFIG ------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

VOX_RES = 48
BATCH_SIZE = 4
EPOCHS = 15
LR = 2e-4
NOISE_DIM = 128

DATA_DIR = "data/processed_48"
SAVE_DIR = "checkpoints_48"
os.makedirs(SAVE_DIR, exist_ok=True)

RESUME_CHECKPOINT = os.path.join(SAVE_DIR, "G_epoch_11.pt")
START_EPOCH = 12

# ---------------- CATEGORY MAP (STRICT) ------------------
with open("categories.json", "r") as f:
    synset_to_name = json.load(f)

SORTED_SYNSETS = sorted(synset_to_name.keys())
CATEGORY_TO_ID = {synset: idx for idx, synset in enumerate(SORTED_SYNSETS)}
NUM_CLASSES = len(CATEGORY_TO_ID)

print("\n✅ Category Mapping (Training):")
for k, v in CATEGORY_TO_ID.items():
    print(f"{k} → {v}")

# ---------------- DATASET -----------------
class VoxelDataset(Dataset):
    def __init__(self, data_dir):
        self.data = []
        self.labels = []

        files = sorted(f for f in os.listdir(data_dir) if f.endswith(".npy"))

        for f in files:
            synset = f.replace(".npy", "")

            if synset not in CATEGORY_TO_ID:
                print(f"⚠️ Skipping unknown synset: {synset}")
                continue

            label = CATEGORY_TO_ID[synset]
            voxels = np.load(os.path.join(data_dir, f))

            for v in voxels:
                self.data.append(v)
                self.labels.append(label)

        self.data = torch.tensor(self.data, dtype=torch.float32)
        self.labels = torch.tensor(self.labels, dtype=torch.long)

        print(f"\nLoaded {len(self.data)} samples across {NUM_CLASSES} categories")

        # 🔴 CRITICAL DEBUG PRINT
        print("\n🔎 Label Distribution Check:")
        unique, counts = np.unique(self.labels.numpy(), return_counts=True)
        for u, c in zip(unique, counts):
            print(f"Label {u}: {c} samples")

        if len(unique) < NUM_CLASSES:
            print("\n🚨 WARNING: Some categories have ZERO samples!")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx].unsqueeze(0), self.labels[idx]

# ---------------- MODELS ------------------
class Generator(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.embed = nn.Embedding(num_classes, 32)

        self.net = nn.Sequential(
            nn.Linear(NOISE_DIM + 32, 1024),
            nn.ReLU(),
            nn.Linear(1024, 4096),
            nn.ReLU(),
            nn.Linear(4096, VOX_RES ** 3),
            nn.Sigmoid()
        )

    def forward(self, z, labels):
        c = self.embed(labels)
        x = torch.cat([z, c], dim=1)
        out = self.net(x)
        return out.view(-1, 1, VOX_RES, VOX_RES, VOX_RES)

class DiscriminatorShape(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(1, 32, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv3d(32, 64, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Linear(64 * 12 * 12 * 12, 1)
        )

    def forward(self, x):
        return self.net(x)

class DiscriminatorCategory(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.embed = nn.Embedding(num_classes, 32)
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(VOX_RES ** 3 + 32, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1)
        )

    def forward(self, x, labels):
        c = self.embed(labels)
        x = x.view(x.size(0), -1)
        return self.net(torch.cat([x, c], dim=1))

# ---------------- TRAIN SETUP ------------------
dataset = VoxelDataset(DATA_DIR)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

G = Generator(NUM_CLASSES).to(DEVICE)
D_shape = DiscriminatorShape().to(DEVICE)
D_cat = DiscriminatorCategory(NUM_CLASSES).to(DEVICE)

if RESUME_CHECKPOINT and os.path.exists(RESUME_CHECKPOINT):
    G.load_state_dict(torch.load(RESUME_CHECKPOINT, map_location=DEVICE))
    print(f"\n✅ Resumed from {RESUME_CHECKPOINT}")

opt_G = optim.Adam(G.parameters(), lr=LR, betas=(0.5, 0.999))
opt_Ds = optim.Adam(D_shape.parameters(), lr=LR, betas=(0.5, 0.999))
opt_Dc = optim.Adam(D_cat.parameters(), lr=LR, betas=(0.5, 0.999))

criterion = nn.BCEWithLogitsLoss()
scaler = GradScaler()

# ---------------- TRAIN ------------------
print("\n🚀 Training started on", DEVICE)

for epoch in range(START_EPOCH, EPOCHS + 1):
    loop = tqdm(loader, desc=f"Epoch {epoch}/{EPOCHS}")

    for real, labels in loop:
        real, labels = real.to(DEVICE), labels.to(DEVICE)
        bs = real.size(0)

        valid = torch.ones(bs, 1, device=DEVICE)
        fake = torch.zeros(bs, 1, device=DEVICE)

        z = torch.randn(bs, NOISE_DIM, device=DEVICE)

        with autocast():
            gen = G(z, labels)

            loss_ds = criterion(D_shape(real), valid) + criterion(D_shape(gen.detach()), fake)
            loss_dc = criterion(D_cat(real, labels), valid) + criterion(D_cat(gen.detach(), labels), fake)

        opt_Ds.zero_grad()
        scaler.scale(loss_ds).backward()
        scaler.step(opt_Ds)

        opt_Dc.zero_grad()
        scaler.scale(loss_dc).backward()
        scaler.step(opt_Dc)

        z = torch.randn(bs, NOISE_DIM, device=DEVICE)

        with autocast():
            gen = G(z, labels)
            g_loss = criterion(D_shape(gen), valid) + criterion(D_cat(gen, labels), valid)

        opt_G.zero_grad()
        scaler.scale(g_loss).backward()
        scaler.step(opt_G)
        scaler.update()

        loop.set_postfix(G=g_loss.item(), Ds=loss_ds.item(), Dc=loss_dc.item())

    torch.save(G.state_dict(), f"{SAVE_DIR}/G_epoch_{epoch}.pt")
    print(f"\n✅ Saved checkpoint: G_epoch_{epoch}.pt")

print("\n🎉 TRAINING COMPLETE")
