#!/usr/bin/env python3
"""Print the structure of a ManiSkill (or any) HDF5 trajectory file."""
import argparse
import sys
from pathlib import Path

try:
    import h5py
except ImportError:
    print("pip install h5py", file=sys.stderr)
    sys.exit(1)


def _top_level_key_order(key):
    if key.startswith("traj_"):
        try:
            return (0, int(key.split("_")[1]))
        except (IndexError, ValueError):
            return (0, 999999)
    return (1, key)


def print_group(g, prefix="", max_traj=None):
    keys = list(g.keys())
    if prefix == "" and any(k.startswith("traj_") for k in keys):
        keys = sorted(keys, key=_top_level_key_order)
    else:
        keys = sorted(keys)
    for key in keys:
        item = g[key]
        path_str = f"{prefix}/{key}" if prefix else key
        if isinstance(item, h5py.Dataset):
            shape = item.shape
            dtype = item.dtype
            print(f"  {path_str}  dataset  shape={shape}  dtype={dtype}")
        else:
            # If top-level and key is traj_*, optionally skip expanding after first max_traj
            if prefix == "" and key.startswith("traj_") and max_traj is not None:
                try:
                    idx = int(key.split("_")[1])
                    if idx >= max_traj:
                        print(f"  {path_str}  group  (same structure as traj_0, ...)")
                        continue
                except (IndexError, ValueError):
                    pass
            print(f"  {path_str}  group")
            print_group(item, path_str, max_traj=max_traj)


def main():
    parser = argparse.ArgumentParser(description="Print H5 file structure")
    parser.add_argument("h5_path", type=str, nargs="?", default="demos/PickCubeColor-v1/motionplanning/20260315_202148.h5", help="Path to .h5 file")
    parser.add_argument("--max-traj", type=int, default=1, help="Expand at most this many traj_* groups (default 1). Use 0 for all.")
    args = parser.parse_args()
    path = Path(args.h5_path)
    if not path.exists():
        print(f"File not found: {path}", file=sys.stderr)
        sys.exit(1)
    max_traj = None if args.max_traj == 0 else args.max_traj
    print(f"# {path}\n")
    with h5py.File(path, "r") as f:
        if max_traj is not None:
            traj_keys = [k for k in f.keys() if k.startswith("traj_")]
            print(f"# Top-level keys: {list(f.keys())}")
            print(f"# Trajectories: {len(traj_keys)} (showing full structure for first {max_traj})\n")
        print_group(f, max_traj=max_traj)


if __name__ == "__main__":
    main()
