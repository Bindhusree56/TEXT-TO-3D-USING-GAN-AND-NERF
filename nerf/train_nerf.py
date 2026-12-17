import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from nerf.nerf_model import NeRF
from nerf.utils import sample_points, nerf_to_mesh

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

VOX_RES = 48
NERF_RES = 64
EPOCHS = 300
LR = 1e-3


def refine_voxel(
    input_path,
    output_path,
    vox_res=VOX_RES,
    nerf_res=NERF_RES,
    epochs=EPOCHS,
    lr=LR,
):
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input voxel file not found: {input_path}")

    vox_np = np.load(input_path)
    vox = torch.tensor(vox_np, dtype=torch.float32, device=DEVICE).view(-1, 1)

    coords = sample_points(vox_res).to(DEVICE)

    model = NeRF().to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    print("Training NeRF refinement")

    for epoch in range(epochs):
        pred = model(coords)
        loss = loss_fn(pred, vox)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if epoch % 50 == 0:
            print(f"Epoch {epoch}: Loss = {loss.item():.6f}")

    coords_hr = sample_points(nerf_res).to(DEVICE)
    with torch.no_grad():
        density = model(coords_hr)

    mesh = nerf_to_mesh(density, nerf_res)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    mesh.export(output_path)

    print(f"NeRF refinement complete -> {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Refine a voxel grid using NeRF")
    parser.add_argument(
        "--input",
        type=str,
        default=os.path.join(PROJECT_ROOT, "outputs", "gan_epoch10", "sofa_0_voxel.npy"),
        help="Path to input .npy voxel grid",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(PROJECT_ROOT, "nerf", "outputs", "sofa_refined.obj"),
        help="Path to save refined .obj mesh",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    args = parser.parse_args()

    refine_voxel(args.input, args.output, epochs=args.epochs, lr=args.lr)


if __name__ == "__main__":
    main()
