import os
import sys
import json
from typing import cast
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ---------------- PATH FIX ----------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ---------------- CONFIG ------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

VOX_RES = 48
BATCH_SIZE = 4
EPOCHS = 15
LR = 2e-4
NOISE_DIM = 128

DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed_48")
SAVE_DIR = os.path.join(PROJECT_ROOT, "checkpoints_48")
CATEGORIES_PATH = os.path.join(PROJECT_ROOT, "categories.json")

# ---------------- CATEGORY MAP (STRICT) ------------------
with open(CATEGORIES_PATH, "r") as f:
    synset_to_name = json.load(f)

SORTED_SYNSETS = sorted(synset_to_name.keys())
CATEGORY_TO_ID = {synset: idx for idx, synset in enumerate(SORTED_SYNSETS)}
NUM_CLASSES = len(CATEGORY_TO_ID)


# ---------------- DATASET -----------------
class VoxelDataset(Dataset):
    def __init__(self, data_dir):
        data_list = []
        labels_list = []

        if not os.path.isdir(data_dir):
            raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

        files = sorted(f for f in os.listdir(data_dir) if f.endswith(".npy"))

        for f in files:
            synset = f.replace(".npy", "")

            if synset not in CATEGORY_TO_ID:
                print(f"Skipping unknown synset: {synset}")
                continue

            label = CATEGORY_TO_ID[synset]
            voxels = np.load(os.path.join(data_dir, f))

            for v in voxels:
                data_list.append(v)
                labels_list.append(label)

        if not data_list:
            raise RuntimeError(f"No valid voxel samples loaded from {data_dir}")

        self.data: torch.Tensor = torch.from_numpy(np.asarray(data_list, dtype=np.float32))
        self.labels: torch.Tensor = torch.tensor(labels_list, dtype=torch.long)

        print(f"\nLoaded {len(self.data)} samples across {NUM_CLASSES} categories")

        print("\nLabel Distribution Check:")
        unique, counts = np.unique(self.labels.numpy(), return_counts=True)
        for u, c in zip(unique, counts):
            print(f"Label {u}: {c} samples")

        if len(unique) < NUM_CLASSES:
            print("\nWARNING: Some categories have ZERO samples!")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index].unsqueeze(0), self.labels[index]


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
            nn.Sigmoid(),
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
            nn.Linear(64 * 12 * 12 * 12, 1),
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
            nn.Linear(512, 1),
        )

    def forward(self, x, labels):
        c = self.embed(labels)
        x = x.view(x.size(0), -1)
        return self.net(torch.cat([x, c], dim=1))


def train(epochs=EPOCHS, batch_size=BATCH_SIZE, max_batches=None):
    os.makedirs(SAVE_DIR, exist_ok=True)
    resume_checkpoint = os.path.join(SAVE_DIR, "G_epoch_11.pt")

    print("\nCategory Mapping (Training):")
    for k, v in CATEGORY_TO_ID.items():
        print(f"{k} -> {v}")

    dataset = VoxelDataset(DATA_DIR)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    G = Generator(NUM_CLASSES).to(DEVICE)
    D_shape = DiscriminatorShape().to(DEVICE)
    D_cat = DiscriminatorCategory(NUM_CLASSES).to(DEVICE)

    start_epoch = 1
    if os.path.exists(resume_checkpoint):
        G.load_state_dict(torch.load(resume_checkpoint, map_location=DEVICE))
        start_epoch = 12
        print(f"\nResumed from {resume_checkpoint}")

    opt_G = optim.Adam(G.parameters(), lr=LR, betas=(0.5, 0.999))
    opt_Ds = optim.Adam(D_shape.parameters(), lr=LR, betas=(0.5, 0.999))
    opt_Dc = optim.Adam(D_cat.parameters(), lr=LR, betas=(0.5, 0.999))

    criterion = nn.BCEWithLogitsLoss()
    use_amp = DEVICE == "cuda"
    scaler = torch.amp.GradScaler(DEVICE, enabled=use_amp)

    print("\nTraining started on", DEVICE)

    for epoch in range(start_epoch, epochs + 1):
        loop = tqdm(loader, desc=f"Epoch {epoch}/{epochs}")

        for step, (real, labels) in enumerate(loop):
            if max_batches is not None and step >= max_batches:
                break

            real, labels = real.to(DEVICE), labels.to(DEVICE)
            bs = real.size(0)

            valid = torch.ones(bs, 1, device=DEVICE)
            fake = torch.zeros(bs, 1, device=DEVICE)

            z = torch.randn(bs, NOISE_DIM, device=DEVICE)

            with torch.amp.autocast(device_type=DEVICE, enabled=use_amp):
                gen = G(z, labels)
                loss_ds = criterion(D_shape(real), valid) + criterion(D_shape(gen.detach()), fake)
                loss_dc = criterion(D_cat(real, labels), valid) + criterion(D_cat(gen.detach(), labels), fake)

            opt_Ds.zero_grad()
            cast(torch.Tensor, scaler.scale(loss_ds)).backward()
            scaler.step(opt_Ds)

            opt_Dc.zero_grad()
            cast(torch.Tensor, scaler.scale(loss_dc)).backward()
            scaler.step(opt_Dc)

            z = torch.randn(bs, NOISE_DIM, device=DEVICE)

            with torch.amp.autocast(device_type=DEVICE, enabled=use_amp):
                gen = G(z, labels)
                g_loss = criterion(D_shape(gen), valid) + criterion(D_cat(gen, labels), valid)

            opt_G.zero_grad()
            cast(torch.Tensor, scaler.scale(g_loss)).backward()
            scaler.step(opt_G)
            scaler.update()

            loop.set_postfix(G=g_loss.item(), Ds=loss_ds.item(), Dc=loss_dc.item())

        torch.save(G.state_dict(), os.path.join(SAVE_DIR, f"G_epoch_{epoch}.pt"))
        print(f"\nSaved checkpoint: G_epoch_{epoch}.pt")

    print("\nTRAINING COMPLETE")


if __name__ == "__main__":
    train()
