#!/usr/bin/env python3
"""
Convert LeRobot v2.1 parquet datasets (next to lerobot_dataset/) into Cosmos Policy
LIBERODataset-compatible HDF5 under cosmos_dataset/success_only/.

Output layout (per run):
  <output_root>/cosmos_dataset/success_only/<suite_name>/<task_stem>_demo.hdf5

Formats (--format):
  * raw_rgb (default, backward-compatible): gzip uint8 RGB stacks
      obs/agentview_rgb, obs/eye_in_hand_rgb; actions / robot_states same shape as LeRobot
      (e.g. Panda ManiSkill: both (T,8)). No padding/truncation to LIBERO-style 7/9.
  * libero_cosmos: JPEG obs + LIBERO-Cosmos-Policy-like extras (success_only layout).
      obs/agentview_rgb_jpeg, obs/eye_in_hand_rgb_jpeg; actions & robot_states (T,8) as source.
      joint_states / gripper_states split from first 7 + 1 dims of state when Ds==8;
      ee_pos / ee_ori / ee_states filled with zeros if full EE layout is unavailable.
      rewards (sparse), dones, states. Optional --filter-noop drops static zero-action steps.

Filename MUST end with _demo.hdf5 so LIBERODataset parses the language command from it.

Does not modify lerobot_dataset/.

Usage:
  python lerobot_to_cosmos_success_only.py \\
    --lerobot-root /path/to/data_gen/0316_verb_color/lerobot_dataset \\
    --output-root /path/to/data_gen/0316_verb_color

  # Second dataset:
  python lerobot_to_cosmos_success_only.py \\
    --lerobot-root /path/to/data_gen/0316_verb_color_1/lerobot_dataset \\
    --output-root /path/to/data_gen/0316_verb_color_1

Each output-root gets its own cosmos_dataset (sibling to lerobot_dataset); no merging required.
After libero_cosmos conversion, run demo_collection/build_cosmos_t5_embeddings.py to create
t5_embeddings.pkl (Cosmos Policy language conditioning).
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore

try:
    from tqdm import tqdm as _tqdm
except ImportError:
    _tqdm = None  # type: ignore

class _NullPbar:
    def set_postfix_str(self, *a, **kw) -> None:
        pass

    def update(self, n: int = 1) -> None:
        pass

    def close(self) -> None:
        pass

def _tqdm_iter(it, **kw):
    if _tqdm is None:
        return it
    return _tqdm(it, **kw)


def _tqdm_total(**kw):
    if _tqdm is None:
        return _NullPbar()
    return _tqdm(**kw)


def _task_to_stem(task: str) -> str:
    """Underscore stem; LIBERODataset builds command by splitting stem on '_'."""
    t = task.strip().lower()
    t = re.sub(r"[^a-z0-9_]+", " ", t)
    t = "_".join(t.split())
    t = re.sub(r"_+", "_", t).strip("_")
    if not t:
        t = "task"
    return t


def _decode_image_cell(cell) -> np.ndarray:
    """LeRobot parquet image -> (H,W,3) uint8 RGB."""
    if cell is None:
        raise ValueError("Missing image cell")
    if isinstance(cell, np.ndarray):
        arr = cell
        if arr.ndim == 3 and arr.shape[2] == 3:
            if arr.dtype != np.uint8:
                if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0:
                    arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
                else:
                    arr = np.clip(arr, 0, 255).astype(np.uint8)
            return arr
        if arr.ndim == 3 and arr.shape[0] == 3:
            arr = np.transpose(arr, (1, 2, 0))
            return _decode_image_cell(arr)
    if Image is not None and hasattr(cell, "convert"):
        return np.array(cell.convert("RGB"), dtype=np.uint8)
    if isinstance(cell, dict):
        if cell.get("bytes"):
            if Image is None:
                raise RuntimeError("Pillow required for image bytes")
            return np.array(Image.open(io.BytesIO(cell["bytes"])).convert("RGB"), dtype=np.uint8)
        p = cell.get("path")
        if p:
            if Image is None:
                raise RuntimeError("Pillow required for image path")
            path = Path(p)
            if not path.is_file():
                raise FileNotFoundError(f"Image path not found: {path}")
            return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)
    if hasattr(cell, "numpy"):
        return _decode_image_cell(cell.numpy())
    raise TypeError(f"Unsupported image type: {type(cell)}")


def _actions_robot_states_native(actions: np.ndarray, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep LeRobot dimensions (e.g. 8-dim actions + state); no LIBERO 7/9 alignment."""
    a = np.asarray(actions, dtype=np.float32)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    s = np.asarray(state, dtype=np.float32)
    if s.ndim == 1:
        s = s.reshape(1, -1)
    return a, s


def _resize_rgb(frame: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """hw = (H, W)."""
    H, W = hw
    if frame.shape[0] == H and frame.shape[1] == W:
        return frame
    if Image is None:
        raise RuntimeError("Pillow required for --image-size resize")
    im = Image.fromarray(frame)
    im = im.resize((W, H), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.uint8)


def _filter_noop_timesteps(
    agent: np.ndarray,
    wrist: np.ndarray,
    actions: np.ndarray,
    proprio: np.ndarray,
    state_raw: np.ndarray,
    *,
    eps_action: float = 1e-5,
    eps_state: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Drop timesteps with ~zero action and unchanged proprio (LIBERO-Cosmos-style)."""
    T = int(actions.shape[0])
    if T <= 2:
        return agent, wrist, actions, proprio, state_raw
    keep = [0]
    for t in range(1, T):
        az = np.all(np.abs(actions[t]) < eps_action)
        unchanged = np.allclose(proprio[t], proprio[t - 1], atol=eps_state, rtol=0)
        if az and unchanged:
            continue
        keep.append(t)
    if len(keep) < 2:
        return agent, wrist, actions, proprio, state_raw
    idx = np.array(keep, dtype=np.int64)
    return (
        agent[idx],
        wrist[idx],
        actions[idx],
        proprio[idx],
        state_raw[idx],
    )


def _frames_to_jpeg_vlen_dset(
    grp: h5py.Group,
    name: str,
    frames: np.ndarray,
    *,
    jpeg_quality: int,
) -> None:
    """frames (T,H,W,3) uint8 -> dataset of vlen uint8 JPEG bytes per frame."""
    if Image is None:
        raise RuntimeError("Pillow required for JPEG export")
    T = frames.shape[0]
    dt = h5py.special_dtype(vlen=np.dtype("uint8"))
    ds = grp.create_dataset(name, (T,), dtype=dt)
    for t in range(T):
        buf = io.BytesIO()
        Image.fromarray(frames[t]).save(buf, format="JPEG", quality=int(jpeg_quality))
        ds[t] = np.frombuffer(buf.getvalue(), dtype=np.uint8)


def load_lerobot_meta(lerobot_root: Path) -> tuple[dict, list[dict], dict[int, str]]:
    meta = lerobot_root / "meta"
    info_path = meta / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing {info_path}")
    with open(info_path) as f:
        info = json.load(f)
    episodes_path = meta / "episodes.jsonl"
    if not episodes_path.is_file():
        raise FileNotFoundError(f"Missing {episodes_path}")
    episodes = []
    with open(episodes_path) as f:
        for line in f:
            line = line.strip()
            if line:
                episodes.append(json.loads(line))
    tasks_path = meta / "tasks.jsonl"
    task_map: dict[int, str] = {}
    if tasks_path.is_file():
        with open(tasks_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    o = json.loads(line)
                    task_map[int(o["task_index"])] = o["task"]
    return info, episodes, task_map


def episode_parquet_path(lerobot_root: Path, info: dict, episode_index: int) -> Path:
    chunks_size = int(info.get("chunks_size", 1000))
    chunk = episode_index // chunks_size
    pattern = info["data_path"]
    rel = pattern.format(episode_chunk=chunk, episode_index=episode_index)
    return lerobot_root / rel


def convert_one_episode(
    lerobot_root: Path,
    info: dict,
    episode_index: int,
    *,
    image_hw: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (agent_rgb, wrist_rgb, actions, proprio, state_raw); Da/Ds as in LeRobot."""
    pq = episode_parquet_path(lerobot_root, info, episode_index)
    if not pq.is_file():
        raise FileNotFoundError(f"Episode parquet missing: {pq}")
    if pd is None:
        raise RuntimeError("pandas + pyarrow required: pip install pandas pyarrow")
    df = pd.read_parquet(pq)
    n = len(df)
    if n == 0:
        raise ValueError(f"Empty episode {episode_index}")
    imgs = []
    wrists = []
    acts = []
    states = []
    for i in range(n):
        row = df.iloc[i]
        im = _decode_image_cell(row["image"])
        wm = _decode_image_cell(row["wrist_image"])
        if image_hw is not None:
            im = _resize_rgb(im, image_hw)
            wm = _resize_rgb(wm, image_hw)
        imgs.append(im)
        wrists.append(wm)
        acts.append(np.asarray(row["actions"], dtype=np.float32).ravel())
        states.append(np.asarray(row["state"], dtype=np.float32).ravel())
    agent = np.stack(imgs, axis=0).astype(np.uint8)
    wrist = np.stack(wrists, axis=0).astype(np.uint8)
    state_raw = np.stack(states, axis=0).astype(np.float32)
    actions, proprio = _actions_robot_states_native(np.stack(acts, axis=0), state_raw)
    return agent, wrist, actions, proprio, state_raw


def write_task_hdf5(
    out_path: Path,
    demos: list[tuple],
    *,
    show_progress: bool = True,
) -> None:
    """raw_rgb: demos entries are (agent, wrist, actions, proprio) or + state_raw ignored."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pairs = list(enumerate(demos))
    if show_progress and len(demos) > 0 and _tqdm is not None:
        pairs = _tqdm_iter(
            pairs,
            desc="  write HDF5 (gzip)",
            unit="demo",
            leave=False,
            total=len(demos),
        )
    with h5py.File(out_path, "w") as f:
        grp = f.create_group("data")
        for i, demo in pairs:
            agent, wrist, actions, proprio = demo[0], demo[1], demo[2], demo[3]
            dk = f"demo_{i}"
            dgrp = grp.create_group(dk)
            og = dgrp.create_group("obs")
            og.create_dataset("agentview_rgb", data=agent, compression="gzip", compression_opts=4)
            og.create_dataset("eye_in_hand_rgb", data=wrist, compression="gzip", compression_opts=4)
            dgrp.create_dataset("actions", data=actions)
            dgrp.create_dataset("robot_states", data=proprio)


def write_task_hdf5_libero_cosmos(
    out_path: Path,
    demos: list[tuple],
    *,
    jpeg_quality: int = 92,
    filter_noop: bool = True,
    show_progress: bool = True,
) -> None:
    """
    NVIDIA LIBERO-Cosmos-Policy success_only-style HDF5 per
    https://huggingface.co/datasets/nvidia/LIBERO-Cosmos-Policy
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pairs = list(enumerate(demos))
    if show_progress and len(demos) > 0 and _tqdm is not None:
        pairs = _tqdm_iter(
            pairs,
            desc="  write HDF5 (JPEG obs)",
            unit="demo",
            leave=False,
            total=len(demos),
        )
    with h5py.File(out_path, "w") as f:
        grp = f.create_group("data")
        for i, demo in pairs:
            agent, wrist, actions, proprio, state_raw = demo
            if filter_noop:
                agent, wrist, actions, proprio, state_raw = _filter_noop_timesteps(
                    agent, wrist, actions, proprio, state_raw
                )
            T, d = int(state_raw.shape[0]), int(state_raw.shape[1])
            dp = int(proprio.shape[1])
            if d >= 7:
                joint_states = state_raw[:, :7].astype(np.float32)
            else:
                joint_states = np.pad(
                    state_raw.astype(np.float32),
                    ((0, 0), (0, 7 - d)),
                    mode="constant",
                )
            if d >= 8:
                g = state_raw[:, 7:8].astype(np.float32)
                gripper_states = np.concatenate([g, g], axis=1)
            else:
                gripper_states = proprio[:, :2].astype(np.float32) if dp >= 2 else np.zeros((T, 2), np.float32)
            # EE layout only when state has >=9 dims (LIBERO-style); else zeros (e.g. ManiSkill 8-dim qpos)
            if dp >= 9:
                ee_pos = proprio[:, 2:5].astype(np.float32)
                ee_ori = proprio[:, 5:9].astype(np.float32)
            else:
                ee_pos = np.zeros((T, 3), dtype=np.float32)
                ee_ori = np.zeros((T, 4), dtype=np.float32)
            ee_states = np.concatenate([ee_pos, ee_ori], axis=1).astype(np.float32)
            rewards = np.zeros(T, dtype=np.float32)
            rewards[-1] = 1.0
            dones = np.zeros(T, dtype=np.bool_)
            dones[-1] = True
            sr = state_raw.astype(np.float32)
            if d >= 32:
                env_state = sr[:, :32]
            else:
                env_state = np.pad(sr, ((0, 0), (0, 32 - d)), mode="constant")

            dk = f"demo_{i}"
            dgrp = grp.create_group(dk)
            og = dgrp.create_group("obs")
            _frames_to_jpeg_vlen_dset(og, "agentview_rgb_jpeg", agent, jpeg_quality=jpeg_quality)
            _frames_to_jpeg_vlen_dset(og, "eye_in_hand_rgb_jpeg", wrist, jpeg_quality=jpeg_quality)
            og.create_dataset("gripper_states", data=gripper_states)
            og.create_dataset("joint_states", data=joint_states)
            og.create_dataset("ee_pos", data=ee_pos)
            og.create_dataset("ee_ori", data=ee_ori)
            og.create_dataset("ee_states", data=ee_states)
            dgrp.create_dataset("actions", data=actions.astype(np.float32))
            dgrp.create_dataset("robot_states", data=proprio.astype(np.float32))
            dgrp.create_dataset("rewards", data=rewards)
            dgrp.create_dataset("dones", data=dones)
            dgrp.create_dataset("states", data=env_state)


def main() -> None:
    ap = argparse.ArgumentParser(description="LeRobot -> Cosmos LIBERODataset success_only HDF5")
    ap.add_argument(
        "--lerobot-root",
        type=Path,
        required=True,
        help="Path to .../lerobot_dataset (contains meta/ and data/).",
    )
    ap.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Parent folder where cosmos_dataset/success_only/ will be created (e.g. data_gen/0316_verb_color).",
    )
    ap.add_argument(
        "--suite-name",
        type=str,
        default="",
        help="Subfolder under success_only (default: basename of output-root).",
    )
    ap.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    ap.add_argument(
        "--format",
        choices=("raw_rgb", "libero_cosmos"),
        default="raw_rgb",
        help="raw_rgb: legacy uint8 stacks. libero_cosmos: JPEG obs + extras (NVIDIA success_only).",
    )
    ap.add_argument(
        "--image-size",
        type=int,
        default=0,
        help="Resize H=W to this (0=native). libero_cosmos defaults to 256 if 0.",
    )
    ap.add_argument("--jpeg-quality", type=int, default=92, help="JPEG quality for libero_cosmos.")
    ap.add_argument(
        "--no-filter-noop",
        action="store_true",
        help="Keep all timesteps (libero_cosmos only; default filters static zero-action steps).",
    )
    ap.add_argument(
        "--include-failed-episodes",
        action="store_true",
        help="Include episodes with success=false in episodes.jsonl (default: skip for libero_cosmos).",
    )
    args = ap.parse_args()
    lerobot_root = args.lerobot_root.resolve()
    output_root = args.output_root.resolve()
    suite = args.suite_name or output_root.name
    if not lerobot_root.is_dir():
        print(f"ERROR: lerobot-root not found: {lerobot_root}", file=sys.stderr)
        sys.exit(1)

    info, episodes, task_map = load_lerobot_meta(lerobot_root)
    by_task: dict[str, list[int]] = defaultdict(list)
    cosmos_mode = args.format == "libero_cosmos"
    for ep in episodes:
        if cosmos_mode and not args.include_failed_episodes:
            if ep.get("success") is False:
                continue
        eidx = int(ep["episode_index"])
        tlist = ep.get("tasks") or []
        if tlist:
            task_str = tlist[0]
        else:
            ti = int(ep.get("task_index", 0))
            task_str = task_map.get(ti, f"task_{ti}")
        by_task[task_str].append(eidx)

    if not by_task:
        print(
            "ERROR: no episodes to export (check lerobot meta / success filter).",
            file=sys.stderr,
        )
        sys.exit(1)

    ih = args.image_size
    image_hw: tuple[int, int] | None = (ih, ih) if ih > 0 else None
    if cosmos_mode and image_hw is None:
        image_hw = (256, 256)

    success_only = output_root / "cosmos_dataset" / "success_only" / suite
    success_only.mkdir(parents=True, exist_ok=True)

    show = not args.no_progress
    task_items = sorted(by_task.items(), key=lambda x: x[0])
    total_episodes = sum(len(es) for _, es in task_items)

    load_bar = (
        _tqdm_total(
            total=total_episodes,
            desc="Load parquet → frames",
            unit="ep",
            disable=not show,
            smoothing=0.05,
        )
        if show and _tqdm is not None
        else _NullPbar()
    )
    try:
        for task_str, eindices in task_items:
            stem = _task_to_stem(task_str)
            out_h5 = success_only / f"{stem}_demo.hdf5"
            demos = []
            for eidx in sorted(eindices):
                load_bar.set_postfix_str(f"{stem[:28]}… ep{eidx}", refresh=False)
                try:
                    demos.append(
                        convert_one_episode(
                            lerobot_root, info, eidx, image_hw=image_hw
                        )
                    )
                except Exception as ex:
                    load_bar.close()
                    print(f"ERROR episode {eidx} task {task_str!r}: {ex}", file=sys.stderr)
                    sys.exit(1)
                load_bar.update(1)
            load_bar.set_postfix_str(f"writing {stem}_demo.hdf5", refresh=True)
            if cosmos_mode:
                write_task_hdf5_libero_cosmos(
                    out_h5,
                    demos,
                    jpeg_quality=args.jpeg_quality,
                    filter_noop=not args.no_filter_noop,
                    show_progress=show,
                )
            else:
                write_task_hdf5(out_h5, demos, show_progress=show)
            if show and _tqdm is not None:
                _tqdm.write(
                    f"  ✓ {out_h5.name}  ({len(demos)} demos)  "
                    f"lang≈「{stem.replace('_', ' ')}」"
                )
            else:
                print(f"Wrote {out_h5} ({len(demos)} demos) command_parsed_as={stem.replace('_', ' ')}")
    finally:
        load_bar.close()

    out_hint = success_only.parent
    if cosmos_mode:
        print(
            f"\nDone ({args.format}). Next:\n"
            f"  python {Path(__file__).resolve().parent / 'build_cosmos_t5_embeddings.py'} "
            f"--success-only-dir {success_only}\n"
            f"  → writes t5_embeddings.pkl for Cosmos T5 conditioning."
        )
    else:
        print(f"\nDone ({args.format}). For T5 + libero_cosmos use --format libero_cosmos, then:")
        print(f"  python {Path(__file__).resolve().parent / 'build_cosmos_t5_embeddings.py'} "
              f"--success-only-dir {out_hint}/<suite>")


if __name__ == "__main__":
    main()
