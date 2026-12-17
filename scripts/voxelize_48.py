import os
import numpy as np
import trimesh
from tqdm import tqdm

SHAPENET_ROOT = "shape net core"
OUT_DIR = "data/processed_48"
VOX_RES = 48
MAX_MODELS_PER_CAT = 1200

os.makedirs(OUT_DIR, exist_ok=True)

CATEGORIES = {
    "03001627": "chair",
    "04256520": "sofa",
    "04379243": "table",
    "03261776": "earphone",
    "03467517": "guitar",
    "03761084": "microwave",
    "04090263": "rifle",
    "04460130": "tower",
    "04554684": "washer"
}

def load_mesh_safe(path):
    mesh = trimesh.load(path, force="scene")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(
            [g for g in mesh.geometry.values()
             if isinstance(g, trimesh.Trimesh)]
        )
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
    out[:min(sx,resolution), :min(sy,resolution), :min(sz,resolution)] = \
        grid[:resolution, :resolution, :resolution]

    return out

for synset, name in CATEGORIES.items():
    print(f"\nProcessing {name} ({synset})")

    # IMPORTANT: go two levels deep
    cat_dir = os.path.join(SHAPENET_ROOT, synset, synset)

    if not os.path.exists(cat_dir):
        print(f"❌ Missing directory: {cat_dir}")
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

    voxels = np.array(voxels, dtype=np.float32)

    print(f"✔ Successfully voxelized {processed} models")

    if processed == 0:
        print(f"❌ WARNING: {synset} produced ZERO samples")
        continue

    np.save(os.path.join(OUT_DIR, f"{synset}.npy"), voxels)
    print(f"Saved {synset}.npy → shape {voxels.shape}")
