import os
import json
import numpy as np
import trimesh
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SHAPENET_ROOT = os.path.join(PROJECT_ROOT, "shape net core")
OUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed_48")
CATEGORIES_PATH = os.path.join(PROJECT_ROOT, "categories.json")
VOX_RES = 48
MAX_MODELS_PER_CAT = 1200


def load_categories():
    if os.path.exists(CATEGORIES_PATH):
        with open(CATEGORIES_PATH, "r") as f:
            return json.load(f)
    return {
        "03001627": "chair",
        "04256520": "sofa",
        "04379243": "table",
        "03261776": "earphone",
        "03467517": "guitar",
        "03761084": "microwave",
        "04090263": "rifle",
        "04460130": "tower",
        "04554684": "washer",
    }


def load_mesh_safe(path):
    mesh = trimesh.load(path, force="scene")
    if isinstance(mesh, trimesh.Scene):
        meshes = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            return None
        mesh = trimesh.util.concatenate(meshes)
    if mesh.is_empty:
        return None
    return mesh


def voxelize_mesh(mesh, resolution=48):
    mesh.vertices -= mesh.centroid
    scale = np.max(np.linalg.norm(mesh.vertices, axis=1))
    if scale > 0:
        mesh.vertices /= scale

    vox = mesh.voxelized(pitch=2.0 / resolution)
    grid = vox.matrix.astype(np.float32)

    out = np.zeros((resolution, resolution, resolution), dtype=np.float32)
    sx, sy, sz = grid.shape
    out[:min(sx, resolution), :min(sy, resolution), :min(sz, resolution)] = (
        grid[:resolution, :resolution, :resolution]
    )

    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    categories = load_categories()

    for synset, name in categories.items():
        print(f"\nProcessing {name} ({synset})")

        # IMPORTANT: go two levels deep
        cat_dir = os.path.join(SHAPENET_ROOT, synset, synset)

        if not os.path.exists(cat_dir):
            print(f"Missing directory: {cat_dir}")
            continue

        model_ids = os.listdir(cat_dir)
        print(f"Found {len(model_ids)} model folders")

        voxels = []
        processed = 0

        for mid in tqdm(model_ids[:MAX_MODELS_PER_CAT]):
            mesh_path = os.path.join(
                cat_dir, mid, "models", "model_normalized.obj"
            )

            if not os.path.exists(mesh_path):
                continue

            try:
                mesh = load_mesh_safe(mesh_path)
                if mesh is None:
                    continue

                grid = voxelize_mesh(mesh, VOX_RES)
                if grid.sum() == 0:
                    continue

                voxels.append(grid)
                processed += 1

            except Exception:
                continue

        voxels_arr = np.array(voxels, dtype=np.float32)

        print(f"Successfully voxelized {processed} models")

        if processed == 0:
            print(f"WARNING: {synset} produced ZERO samples")
            continue

        np.save(os.path.join(OUT_DIR, f"{synset}.npy"), voxels_arr)
        print(f"Saved {synset}.npy -> shape {voxels_arr.shape}")


if __name__ == "__main__":
    main()
