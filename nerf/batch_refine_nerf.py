import os
import argparse
import numpy as np
from skimage import measure
from scipy.ndimage import gaussian_filter
import trimesh
import trimesh.smoothing

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_VOXEL_DIR = os.path.join(PROJECT_ROOT, "outputs", "proxy_generation")
DEFAULT_OUT_DIR = os.path.join(PROJECT_ROOT, "nerf", "outputs", "final_nerfs")

SMOOTH_SIGMA = 0.8
THRESHOLD = 0.5


def refine_batch(voxel_dir=DEFAULT_VOXEL_DIR, out_dir=DEFAULT_OUT_DIR, prefix=None):
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.isdir(voxel_dir):
        raise FileNotFoundError(f"Voxel directory not found: {voxel_dir}")

    voxel_files = [
        f for f in os.listdir(voxel_dir)
        if f.endswith("_voxel.npy")
    ]

    if prefix is not None:
        voxel_files = [
            f for f in voxel_files
            if f.startswith(f"{prefix}_")
        ]

    voxel_files = sorted(voxel_files)

    if len(voxel_files) == 0:
        raise RuntimeError(f"No matching voxel files found in {voxel_dir}.")

    print(f"Found {len(voxel_files)} voxel files for refinement")

    for vf in voxel_files:
        print(f"\nRefining {vf}")

        voxel_path = os.path.join(voxel_dir, vf)
        vox = np.load(voxel_path)

        if vox.mean() < 0.01:
            print("Skipping nearly-empty voxel:", vf)
            continue

        smoothed = gaussian_filter(vox, sigma=SMOOTH_SIGMA)

        min_val = smoothed.min()
        max_val = smoothed.max()

        if max_val - min_val < 1e-6:
            print("Skipping flat voxel:", vf)
            continue

        smoothed = (smoothed - min_val) / (max_val - min_val)

        try:
            verts, faces, _, _ = measure.marching_cubes(smoothed, THRESHOLD)
            mesh = trimesh.Trimesh(vertices=verts, faces=faces)

            if len(mesh.faces) > 0:
                trimesh.smoothing.filter_laplacian(
                    mesh, lamb=0.5, iterations=5, volume_constraint=False
                )

            out_name = vf.replace("_voxel.npy", "_refined.obj")
            out_path = os.path.join(out_dir, out_name)

            mesh.export(out_path)
            print(f"Saved refined mesh -> {out_path}")

        except Exception as e:
            print(f"Failed on {vf}: {e}")

    print("\nRefinement complete (stable smoothing pipeline)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prefix",
        type=str,
        default=None,
        help="Only refine voxel files starting with this prefix (e.g. 'chair')",
    )
    parser.add_argument("--voxel-dir", type=str, default=DEFAULT_VOXEL_DIR)
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    refine_batch(voxel_dir=args.voxel_dir, out_dir=args.out_dir, prefix=args.prefix)


if __name__ == "__main__":
    main()
