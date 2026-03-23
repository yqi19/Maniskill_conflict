#!/usr/bin/env python3
"""Print the first N trajectories in a ManiSkill-style replay .h5 to a text file."""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


def _preview_dataset(name: str, ds: h5py.Dataset, preview_rows: int) -> list[str]:
    arr = np.asarray(ds[...])
    lines = [f"{name}: shape={arr.shape} dtype={arr.dtype}"]
    if arr.size == 0:
        lines.append("  (empty)")
        return lines
    if arr.ndim == 1:
        lines.append(f"  first values: {arr[:preview_rows]}")
    elif arr.ndim >= 2:
        lines.append(f"  first {min(preview_rows, arr.shape[0])} rows:\n{arr[:preview_rows]}")
    return lines


def walk_group(grp: h5py.Group, indent: str, depth: int, max_depth: int, preview_rows: int) -> list[str]:
    lines: list[str] = []
    for key in sorted(grp.keys()):
        item = grp[key]
        path = f"{indent}{key}"
        if isinstance(item, h5py.Dataset):
            lines.extend(_preview_dataset(path, item, preview_rows))
            lines.append("")
        elif depth < max_depth:
            lines.append(f"{path}/")
            lines.extend(walk_group(item, indent + "  ", depth + 1, max_depth, preview_rows))
        else:
            lines.append(f"{path}/ (subgroup, max_depth={max_depth})")
            lines.append("")
    return lines


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("h5_path", type=Path, help="Path to .h5 (e.g. pull_sphere_red_rgb.h5)")
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output .txt (default: <h5_stem>_trajectory_preview.txt next to .h5)",
    )
    p.add_argument("-n", "--num-traj", type=int, default=3, help="How many traj_* groups to dump")
    p.add_argument("-r", "--preview-rows", type=int, default=4, help="Rows to show per dataset (time dim)")
    p.add_argument("--max-depth", type=int, default=6, help="Max nesting under each traj_*")
    args = p.parse_args()

    h5_path = args.h5_path.expanduser().resolve()
    if not h5_path.is_file():
        raise SystemExit(f"not a file: {h5_path}")

    out_path = args.output
    if out_path is None:
        out_path = h5_path.parent / f"{h5_path.stem}_trajectory_preview.txt"
    else:
        out_path = out_path.expanduser().resolve()

    chunks: list[str] = [f"file: {h5_path}", ""]
    traj_keys: list[str] = []

    with h5py.File(h5_path, "r") as f:
        traj_keys = sorted(
            [k for k in f.keys() if k.startswith("traj_")],
            key=lambda x: int(x.split("_")[1]),
        )
        if not traj_keys:
            chunks.append("(no traj_* groups at root)")
        for k in traj_keys[: args.num_traj]:
            chunks.append(f"=== {k} ===")
            chunks.extend(walk_group(f[k], "", 0, args.max_depth, args.preview_rows))
            chunks.append("")

    text = "\n".join(chunks) + "\n"
    out_path.write_text(text, encoding="utf-8")
    ntot = len(traj_keys)
    nd = min(args.num_traj, ntot) if ntot else 0
    print(f"Wrote {out_path} ({ntot} traj_* in file, dumped {nd})")


if __name__ == "__main__":
    main()
