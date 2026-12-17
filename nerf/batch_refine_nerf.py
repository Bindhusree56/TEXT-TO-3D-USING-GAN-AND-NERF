import os
import numpy as np
import argparse
from skimage import measure
from scipy.ndimage import gaussian_filter
import trimesh
import trimesh.smoothing

# ---------------- CONFIG ----------------
VOXEL_DIR = "outputs/proxy_generation"
OUT_DIR = "nerf/outputs/final_nerfs"

SMOOTH_SIGMA = 0.8
THRESHOLD = 0.5

os.makedirs(OUT_DIR, exist_ok=True)

# ---------------- ARGUMENTS ----------------
parser = argparse.ArgumentParser()
parser.add_argument(
    "--prefix",
    type=str,
    default=None,
    help="Only refine voxel files starting with this prefix (e.g. 'chair')"
)
args = parser.parse_args()

# ---------------- FIND VOXEL FILES ----------------
voxel_files = [
    f for f in os.listdir(VOXEL_DIR)
    if f.endswith("_voxel.npy")
]

if args.prefix is not None:
    voxel_files = [
        f for f in voxel_files
        if f.startswith(f"{args.prefix}_")
    ]

voxel_files = sorted(voxel_files)

if len(voxel_files) == 0:
    raise RuntimeError("❌ No matching voxel files found.")

print(f"Found {len(voxel_files)} voxel files for refinement")

# ---------------- PROCESS EACH VOXEL ----------------
for vf in voxel_files:

    print(f"\n🔧 Refining {vf}")

    voxel_path = os.path.join(VOXEL_DIR, vf)
    vox = np.load(voxel_path)

    if vox.mean() < 0.01:
        print("⚠ Skipping nearly-empty voxel:", vf)
        continue

    # ---------------- GAUSSIAN SMOOTHING ----------------
    smoothed = gaussian_filter(vox, sigma=SMOOTH_SIGMA)

    # Normalize
    min_val = smoothed.min()
    max_val = smoothed.max()

    if max_val - min_val < 1e-6:
        print("⚠ Skipping flat voxel:", vf)
        continue

    smoothed = (smoothed - min_val) / (max_val - min_val)

    # ---------------- MARCHING CUBES ----------------
    try:
        verts, faces, _, _ = measure.marching_cubes(smoothed, THRESHOLD)
        mesh = trimesh.Trimesh(vertices=verts, faces=faces)

        # ---------------- SAFE LAPLACIAN SMOOTHING ----------------
        trimesh.smoothing.filter_laplacian(mesh, lamb=0.5, iterations=5)

        out_name = vf.replace("_voxel.npy", "_refined.obj")
        out_path = os.path.join(OUT_DIR, out_name)

        mesh.export(out_path)

        print(f"✅ Saved refined mesh → {out_path}")

    except Exception as e:
        print(f"❌ Failed on {vf}: {e}")

print("\n🎉 Refinement complete (stable smoothing pipeline)")
