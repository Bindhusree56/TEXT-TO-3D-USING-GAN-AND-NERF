import os
import sys
import json
import numpy as np
from skimage import measure
import trimesh
from scipy.ndimage import gaussian_filter, zoom

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

VOX_RES = 48
HIGH_RES = 64
DATA_DIR = "data/processed_48"
OUT_DIR = "generated_models"

os.makedirs(OUT_DIR, exist_ok=True)

with open("categories.json", "r") as f:
    synset_to_name = json.load(f)

sorted_synsets = sorted(synset_to_name.keys())
CATEGORY_TO_ID = {synset: idx for idx, synset in enumerate(sorted_synsets)}

def voxel_to_mesh(voxel, threshold=0.4):
    verts, faces, _, _ = measure.marching_cubes(voxel, threshold)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    trimesh.smoothing.filter_laplacian(mesh, lamb=0.5, iterations=10)
    return mesh

def generate_model(category_name):

    synset = None
    for k, v in synset_to_name.items():
        if v == category_name:
            synset = k
            break

    voxel_file = os.path.join(DATA_DIR, f"{synset}.npy")
    voxels = np.load(voxel_file)

    base = voxels[np.random.randint(0, len(voxels))].copy()
    noise = np.random.normal(0, 0.02, base.shape)
    voxel = np.clip(base + noise, 0, 1)

    voxel = gaussian_filter(voxel, sigma=0.8)

    voxel_hr = zoom(voxel, HIGH_RES / VOX_RES)
    voxel_hr = np.clip(voxel_hr, 0, 1)

    mesh = voxel_to_mesh(voxel_hr)

    output_path = os.path.join(OUT_DIR, f"{category_name}_generated.obj")
    mesh.export(output_path)

    return output_path
