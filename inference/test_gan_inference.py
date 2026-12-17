import os
import sys
import json
import numpy as np
from skimage import measure
import trimesh
from scipy.ndimage import gaussian_filter, zoom

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

VOX_RES = 48
HIGH_RES = 64
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed_48")
SAMPLES_DIR = os.path.join(PROJECT_ROOT, "data", "samples_48")
OUT_DIR = os.path.join(PROJECT_ROOT, "generated_models")
CATEGORIES_PATH = os.path.join(PROJECT_ROOT, "categories.json")

os.makedirs(OUT_DIR, exist_ok=True)

with open(CATEGORIES_PATH, "r") as f:
    synset_to_name = json.load(f)

sorted_synsets = sorted(synset_to_name.keys())
CATEGORY_TO_ID = {synset: idx for idx, synset in enumerate(sorted_synsets)}
NAME_TO_SYNSET = {name.strip().lower(): synset for synset, name in synset_to_name.items()}


def voxel_to_mesh(voxel, threshold=0.4):
    v_min = float(voxel.min())
    v_max = float(voxel.max())
    if v_max - v_min < 1e-6:
        return trimesh.Trimesh()

    if not (v_min < threshold < v_max):
        threshold = v_min + 0.5 * (v_max - v_min)

    verts, faces, _, _ = measure.marching_cubes(voxel, threshold)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    if len(mesh.faces) > 0:
        trimesh.smoothing.filter_laplacian(
            mesh, lamb=0.5, iterations=10, volume_constraint=False
        )
    return mesh


def _load_random_voxel(synset, category_name):
    voxel_file = os.path.join(DATA_DIR, f"{synset}.npy")
    if os.path.exists(voxel_file):
        voxels = np.load(voxel_file, mmap_mode="r")
        if len(voxels) == 0:
            raise ValueError(f"No voxel samples found for category: {category_name}")
        return np.array(voxels[np.random.randint(0, len(voxels))], dtype=np.float32)

    sample_file = os.path.join(SAMPLES_DIR, f"{synset}.npz")
    if os.path.exists(sample_file):
        with np.load(sample_file) as data:
            voxels = data["voxels"]
            if len(voxels) == 0:
                raise ValueError(f"No voxel samples found for category: {category_name}")
            return voxels[np.random.randint(0, len(voxels))].astype(np.float32)

    raise FileNotFoundError(
        f"Voxel dataset not found: {voxel_file} (or fallback {sample_file})"
    )


def generate_model(category_name):
    normalized_name = category_name.strip().lower() if isinstance(category_name, str) else ""
    synset = NAME_TO_SYNSET.get(normalized_name)
    if synset is None:
        raise ValueError(f"Unknown category: {category_name}")

    base = _load_random_voxel(synset, normalized_name)
    noise = np.random.normal(0, 0.02, base.shape)
    voxel = np.clip(base + noise, 0, 1)

    voxel = gaussian_filter(voxel, sigma=0.8)

    voxel_hr = zoom(voxel, HIGH_RES / VOX_RES)
    voxel_hr = np.clip(voxel_hr, 0, 1)

    mesh = voxel_to_mesh(voxel_hr)
    if len(mesh.faces) == 0:
        raise RuntimeError(f"Failed to extract valid mesh for category: {normalized_name}")

    output_path = os.path.join(OUT_DIR, f"{normalized_name}_generated.obj")
    mesh.export(output_path)

    return output_path
