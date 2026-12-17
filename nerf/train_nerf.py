import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from nerf_model import NeRF
from utils import sample_points, nerf_to_mesh

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

VOX_RES = 48
NERF_RES = 64
EPOCHS = 300
LR = 1e-3

# -------- LOAD GAN VOXEL --------
# Change this path if needed
vox = np.load("outputs/gan_epoch10/sofa_0.npy") if False else None
# Instead load from OBJ → voxel OR directly reuse voxel before mesh conversion

# For now, load voxel saved manually
vox = np.load("outputs/gan_epoch10/sofa_0_voxel.npy")

vox = torch.tensor(vox, dtype=torch.float32, device=DEVICE)
vox = vox.view(-1, 1)

# -------- SAMPLE POINTS --------
coords = sample_points(VOX_RES).to(DEVICE)

# -------- TRAIN NERF --------
model = NeRF().to(DEVICE)
opt = optim.Adam(model.parameters(), lr=LR)
loss_fn = nn.MSELoss()

print("🚀 Training NeRF refinement")

for epoch in range(EPOCHS):
    pred = model(coords)
    loss = loss_fn(pred, vox)

    opt.zero_grad()
    loss.backward()
    opt.step()

    if epoch % 50 == 0:
        print(f"Epoch {epoch}: Loss = {loss.item():.6f}")

# -------- EXPORT REFINED MESH --------
coords_hr = sample_points(NERF_RES).to(DEVICE)
with torch.no_grad():
    density = model(coords_hr)

mesh = nerf_to_mesh(density, NERF_RES)
os.makedirs("nerf/outputs", exist_ok=True)
mesh.export("nerf/outputs/sofa_refined.obj")

print("✅ NeRF refinement complete")
