#!/usr/bin/env python3
"""Dump actions from a ManiSkill H5 file to a .txt file."""
import argparse
import sys
from pathlib import Path

try:
    import h5py
    import numpy as np
except ImportError as e:
    print(f"pip install h5py numpy: {e}", file=sys.stderr)
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Dump H5 actions to .txt")
    parser.add_argument("h5_path", type=str, nargs="?", default="demos/PickCubeColor-v1/motionplanning/20260315_202148.h5")
    parser.add_argument("-o", "--output", type=str, default=None, help="Output .txt path (default: <h5_stem>_actions.txt)")
    args = parser.parse_args()
    path = Path(args.h5_path)
    if not path.exists():
        print(f"File not found: {path}", file=sys.stderr)
        sys.exit(1)
    out_path = Path(args.output) if args.output else path.with_name(path.stem + "_actions.txt")

    with h5py.File(path, "r") as f:
        traj_keys = sorted([k for k in f.keys() if k.startswith("traj_")], key=lambda x: int(x.split("_")[1]))
        with open(out_path, "w") as out:
            for key in traj_keys:
                actions = f[key]["actions"][:]
                T, dim = actions.shape
                out.write(f"# {key}  shape=({T}, {dim})\n")
                np.savetxt(out, actions, fmt="%.6f")
                out.write("\n")
    print(f"Wrote actions to {out_path}")


if __name__ == "__main__":
    main()
