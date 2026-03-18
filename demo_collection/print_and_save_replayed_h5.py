#!/usr/bin/env python3
"""
Print summary of the two replayed trajectory .h5 files (pick_cube_blue_rgb, pull_cube_red_rgb)
and save all images + actions to example/.
"""
import sys
from pathlib import Path
from typing import Optional

import h5py
import numpy as np

# Non-GUI backend for saving images
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Paths: replayed trajectories from convert_demo.sh
DEMO_DIR = Path(__file__).resolve().parent.parent
H5_FILES = [
    DEMO_DIR / "demos/PickCubeColor-v1/motionplanning/pick_cube_blue_rgb.h5",
    DEMO_DIR / "demos/PullCubeColor-v1/motionplanning/pull_cube_red_rgb.h5",
]
OUT_BASE = DEMO_DIR / "example"


def _get_cam_keys(cam_group):
    """Return list of available keys in camera group (rgb, depth, segmentation, etc.)."""
    if not isinstance(cam_group, h5py.Group):
        return []
    return list(cam_group.keys())


# Map H5 camera names to output folder names (agent view = base, camera view = in-hand)
CAM_FOLDER_NAMES = {"base_camera": "agent_view", "hand_camera": "camera_view"}


def _save_images_one_cam(cam, out_cam_dir: Path, n_frames: int):
    """Save rgb/depth/seg for one camera to out_cam_dir. out_cam_dir is e.g. traj_0/agent_view."""
    keys = _get_cam_keys(cam)
    if not keys:
        return
    for key in keys:
        subdir = out_cam_dir / key
        subdir.mkdir(parents=True, exist_ok=True)
        ds = cam[key]
        for t in range(n_frames):
            arr = np.asarray(ds[t])
            if key == "rgb" and arr.ndim == 3 and arr.shape[-1] == 3:
                plt.imsave(subdir / f"step_{t:04d}.png", arr)
            elif key == "depth":
                arr = np.squeeze(arr)
                valid = np.isfinite(arr) & (arr > 0)
                if np.any(valid):
                    vmin, vmax = np.min(arr[valid]), np.max(arr[valid])
                    if vmax <= vmin:
                        vmax = vmin + 1
                    norm = np.clip((arr - vmin) / (vmax - vmin), 0, 1)
                    try:
                        cmap = plt.colormaps["viridis"]
                    except (AttributeError, KeyError):
                        cmap = plt.cm.get_cmap("viridis")
                    rgb = (cmap(norm)[:, :, :3] * 255).astype(np.uint8)
                    rgb[~valid] = 0
                else:
                    rgb = np.zeros((*arr.shape, 3), dtype=np.uint8)
                plt.imsave(subdir / f"step_{t:04d}.png", rgb)
            elif key == "segmentation":
                seg = np.squeeze(arr).astype(np.int64)
                ids = np.unique(seg)
                ids = ids[ids >= 0]
                if len(ids) == 0:
                    out = np.zeros((*seg.shape, 3), dtype=np.uint8)
                else:
                    try:
                        cmap = plt.colormaps["tab20"].resampled(max(len(ids), 20))
                    except (AttributeError, KeyError):
                        cmap = plt.cm.get_cmap("tab20", max(len(ids), 20))
                    out = np.zeros((*seg.shape, 3), dtype=np.uint8)
                    for i, sid in enumerate(ids):
                        out[seg == sid] = (np.array(cmap(i % 20)[:3]) * 255).astype(np.uint8)
                plt.imsave(subdir / f"step_{t:04d}.png", out)


def _save_images(traj_group, out_traj_dir, cam_name=None):
    """Save rgb/depth/seg from all cameras in obs/sensor_data. Uses agent_view (base_camera) and camera_view (hand_camera). Returns num frames."""
    if "obs" not in traj_group or "sensor_data" not in traj_group["obs"]:
        return 0
    sensor = traj_group["obs"]["sensor_data"]
    cams = list(sensor.keys())
    if not cams:
        return 0
    n_frames = None
    for h5_cam_name in cams:
        cam = sensor[h5_cam_name]
        keys = _get_cam_keys(cam)
        if not keys:
            continue
        if n_frames is None:
            n_frames = cam[keys[0]].shape[0]
        folder_name = CAM_FOLDER_NAMES.get(h5_cam_name, h5_cam_name)
        out_cam_dir = out_traj_dir / folder_name
        out_cam_dir.mkdir(parents=True, exist_ok=True)
        _save_images_one_cam(cam, out_cam_dir, n_frames)
    return n_frames or 0


def process_one(h5_path: Path, out_dir: Path, name: str, max_traj: Optional[int] = None):
    """Print summary and save images/actions for one .h5 file. If max_traj is set, only process that many (e.g. 2 for quick viz)."""
    if not h5_path.exists():
        print(f"[SKIP] not found: {h5_path}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"  {h5_path}")
    print(f"  output: {out_dir}")
    print("="*60)

    with h5py.File(h5_path, "r") as f:
        traj_keys = sorted([k for k in f.keys() if k.startswith("traj_")], key=lambda x: int(x.split("_")[1]))
        total = len(traj_keys)
        if max_traj is not None:
            traj_keys = traj_keys[:max_traj]
            print(f"  trajectories: {total} total, processing first {len(traj_keys)}")
        else:
            print(f"  trajectories: {len(traj_keys)}")

        first = f[traj_keys[0]]
        actions = first["actions"][:]
        print(f"  actions shape (first traj): {actions.shape} (T, action_dim)")
        has_obs = "obs" in first and "sensor_data" in first["obs"]
        if has_obs:
            for cam_name in first["obs"]["sensor_data"].keys():
                cam = first["obs"]["sensor_data"][cam_name]
                keys = _get_cam_keys(cam)
                folder = CAM_FOLDER_NAMES.get(cam_name, cam_name)
                print(f"  {cam_name} -> {folder}/: {keys}")
        else:
            print(f"  obs/sensor_data: (none)")
        print()

        for traj_key in traj_keys:
            traj = f[traj_key]
            out_traj = out_dir / traj_key
            out_traj.mkdir(parents=True, exist_ok=True)
            acts = traj["actions"][:]
            np.savetxt(out_traj / "actions.csv", acts, delimiter=",", fmt="%.6f")
            np.save(out_traj / "actions.npy", acts)
            n = _save_images(traj, out_traj)
            print(f"    {traj_key}: {acts.shape[0]} actions, {n} image frames -> {out_traj}")


def main():
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    # Only visualize first 2 trajectories per file to keep example/ small
    MAX_TRAJ = 2
    print(f"Replayed trajectory .h5 files: print summary + save images (first {MAX_TRAJ} traj each) to example/")
    for h5_path in H5_FILES:
        name = h5_path.stem  # e.g. pick_cube_blue_rgb
        out_dir = OUT_BASE / name
        process_one(h5_path, out_dir, name, max_traj=MAX_TRAJ)
    print(f"\nDone. All outputs under: {OUT_BASE.resolve()}")


if __name__ == "__main__":
    main()
