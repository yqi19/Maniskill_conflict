# Load ManiSkill .h5 trajectory data and save all observations (images) and actions to separate files.

import os
from pathlib import Path

import h5py
import numpy as np

# Use non-GUI backend when saving images (works headless).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def depth_to_rgb(depth: np.ndarray, invalid_val: float = 0.0) -> np.ndarray:
    """Convert depth array to RGB for visualization (viridis colormap)."""
    depth = np.squeeze(depth)
    valid = np.isfinite(depth) & (depth > invalid_val)
    if not np.any(valid):
        return np.zeros((*depth.shape, 3), dtype=np.uint8)
    vmin, vmax = np.min(depth[valid]), np.max(depth[valid])
    if vmax <= vmin:
        vmax = vmin + 1
    norm = np.clip((depth - vmin) / (vmax - vmin), 0, 1)
    try:
        cmap = plt.colormaps["viridis"]
    except (AttributeError, KeyError):
        cmap = plt.cm.get_cmap("viridis")
    rgb = (cmap(norm)[:, :, :3] * 255).astype(np.uint8)
    rgb[~valid] = 0
    return rgb


def segmentation_to_rgb(seg: np.ndarray) -> np.ndarray:
    """Convert segmentation IDs to RGB using a deterministic colormap."""
    seg = np.squeeze(seg).astype(np.int64)
    ids = np.unique(seg)
    ids = ids[ids >= 0]
    if len(ids) == 0:
        return np.zeros((*seg.shape, 3), dtype=np.uint8)
    try:
        cmap = plt.colormaps["tab20"].resampled(max(len(ids), 20))
    except (AttributeError, KeyError):
        cmap = plt.cm.get_cmap("tab20", max(len(ids), 20))
    out = np.zeros((*seg.shape, 3), dtype=np.uint8)
    for i, sid in enumerate(ids):
        out[seg == sid] = (np.array(cmap(i % 20)[:3]) * 255).astype(np.uint8)
    return out


def main():
    traj_path = "demos/PickCubeColor-v1/motionplanning/20260315_202148.h5"
    out_dir = Path("maniskill_export")  # all outputs under this folder
    out_dir.mkdir(parents=True, exist_ok=True)

    h5_file = h5py.File(traj_path, "r")
    traj_keys = sorted([k for k in h5_file.keys() if k.startswith("traj_")], key=lambda x: int(x.split("_")[1]))

    print(f"Trajectory file: {traj_path}")
    print(f"Output directory: {out_dir.resolve()}")
    print(f"Trajectories: {traj_keys}\n")

    for traj_key in traj_keys:
        traj = h5_file[traj_key]
        base = out_dir / traj_key
        base.mkdir(parents=True, exist_ok=True)

        # Actions: shape (T, action_dim) — one action per step (ManiSkill records T actions for T transitions)
        actions = traj["actions"][:]
        T_actions = actions.shape[0]

        # Observations: only present if recorded with obs_mode that includes sensor_data (e.g. rgbd)
        has_obs = "obs" in traj and "sensor_data" in traj["obs"] and "base_camera" in traj["obs"]["sensor_data"]
        if has_obs:
            rgb_dir = base / "rgb"
            depth_dir = base / "depth"
            seg_dir = base / "segmentation"
            rgb_dir.mkdir(exist_ok=True)
            depth_dir.mkdir(exist_ok=True)
            seg_dir.mkdir(exist_ok=True)
            cam = traj["obs"]["sensor_data"]["base_camera"]
            rgb_ds = cam["rgb"]
            depth_ds = cam["depth"]
            seg_ds = cam["segmentation"]
            T = rgb_ds.shape[0]
            assert actions.shape[0] == T - 1 or actions.shape[0] == T, (
                f"actions length {actions.shape[0]} vs obs steps {T}"
            )
            print(f"{traj_key}: {T} observation frames, {actions.shape[0]} actions (shape {actions.shape[1]})")
            for t in range(T):
                rgb = rgb_ds[t]
                if rgb.ndim == 3 and rgb.shape[-1] == 3:
                    plt.imsave(rgb_dir / f"step_{t:04d}.png", rgb)
                depth = depth_ds[t]
                depth_rgb = depth_to_rgb(np.asarray(depth))
                plt.imsave(depth_dir / f"step_{t:04d}.png", depth_rgb)
                seg = seg_ds[t]
                seg_rgb = segmentation_to_rgb(np.asarray(seg))
                plt.imsave(seg_dir / f"step_{t:04d}.png", seg_rgb)
        else:
            print(f"{traj_key}: no obs/sensor_data in H5 (recorded with obs_mode='none'?), {T_actions} actions (shape {actions.shape[1]})")

        # Save actions for this trajectory
        actions_file = base / "actions.npy"
        np.save(actions_file, actions)
        np.savetxt(base / "actions.csv", actions, delimiter=",", fmt="%.6f")

    h5_file.close()
    print(f"\nDone. Output under: {out_dir.resolve()}")
    print("Structure: <out_dir>/traj_<i>/actions.npy, actions.csv; rgb|depth|segmentation/ only if H5 had obs/sensor_data.")


if __name__ == "__main__":
    main()
