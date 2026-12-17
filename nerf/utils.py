import torch
import numpy as np
from skimage import measure
import trimesh

def sample_points(resolution):
    """
    Uniform grid in [-1, 1]^3
    """
    lin = torch.linspace(-1, 1, resolution)
    grid = torch.stack(torch.meshgrid(lin, lin, lin, indexing="ij"), dim=-1)
    return grid.reshape(-1, 3)

from skimage import measure
import numpy as np
import trimesh

def nerf_to_mesh(density, resolution):

    # reshape flat density to 3D
    density = density.view(resolution, resolution, resolution).cpu().numpy()

    min_val = density.min()
    max_val = density.max()

    print(f"Density range: {min_val:.6f} → {max_val:.6f}")

    # If completely flat, avoid crash
    if max_val - min_val < 1e-6:
        print("⚠ Density nearly constant. Skipping mesh extraction.")
        return trimesh.Trimesh()

    # Use mid-range threshold
    threshold = min_val + 0.5 * (max_val - min_val)

    verts, faces, _, _ = measure.marching_cubes(density, threshold)

    return trimesh.Trimesh(vertices=verts, faces=faces)
