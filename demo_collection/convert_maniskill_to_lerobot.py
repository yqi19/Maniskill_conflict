#!/usr/bin/env python3
"""
Convert ManiSkill replayed trajectory H5 files to LeRobot format using LeRobotDataset API.

使用两个 H5：pick_cube_blue_rgb.h5、pull_cube_red_rgb.h5，输出一个 LeRobot 数据集
（image=base_camera, wrist_image=hand_camera, state, actions）。

推荐：maniskill39 与 lerobot 易冲突，转换请用单独环境安装 lerobot 后运行本脚本
（脚本只读 H5 文件，不 import ManiSkill，无需在转换环境装 ManiSkill）：

  conda create -n lerobot_convert python=3.10 -y
  conda activate lerobot_convert
  pip install -r demo_collection/requirements_lerobot_convert.txt
  cd ManiSkill && python demo_collection/convert_maniskill_to_lerobot.py --output-dir ./lerobot_dataset

Usage:
  cd ManiSkill && python demo_collection/convert_maniskill_to_lerobot.py
  python demo_collection/convert_maniskill_to_lerobot.py --output-dir ./lerobot_dataset
"""

import shutil
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
except ModuleNotFoundError:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
REPO_NAME = "maniskill_pick_pull"
FPS = 30
IMAGE_SIZE = (256, 256)

# ---------------------------------------------------------------------------
# Task label 映射：写入 Hugging Face / LeRobot 数据集的 task 名称
# 键 = H5 相对路径（相对 REPO_ROOT），值 = 该 H5 在 dataset 里使用的 task label
# （会出现在 meta/tasks.parquet 以及每条 frame 的 task 字段）
# 与 convert_demo.sh 中的 TASK_MAP 保持一致（collect_demo.sh 的 --save-traj-name 对应路径里的 stem）
# ---------------------------------------------------------------------------
TASK_LABEL_FOR_HF_DATASET = {
    "demos/PickCubeColor-v1/motionplanning/pick_cube_blue_rgb.h5": "Pick blue cube",
    "demos/PullCubeColor-v1/motionplanning/pull_cube_red_rgb.h5": "Pull red cube",
}

# (Path -> task label)，供脚本使用；可被 --task-map 覆盖
DEFAULT_H5_TO_TASK = {
    (REPO_ROOT / p): label for p, label in TASK_LABEL_FOR_HF_DATASET.items()
}
DEFAULT_OUTPUT_DIR = REPO_ROOT / "lerobot_dataset"


def load_episodes_from_h5(h5_path: Path, task_name: str):
    """Load all trajectories from one H5. Yields (task_name, rgb_base, rgb_hand, state, actions) per episode."""
    if not h5_path.exists():
        return
    with h5py.File(h5_path, "r") as f:
        traj_keys = sorted([k for k in f.keys() if k.startswith("traj_")], key=lambda x: int(x.split("_")[1]))
        if not traj_keys:
            return
        first = f[traj_keys[0]]
        has_state = "obs" in first and "agent" in first["obs"] and "qpos" in first["obs"]["agent"]
        for traj_key in traj_keys:
            traj = f[traj_key]
            actions = np.asarray(traj["actions"][:], dtype=np.float32)
            T = actions.shape[0]
            rgb_base = traj["obs"]["sensor_data"]["base_camera"]["rgb"][:T]
            rgb_hand = traj["obs"]["sensor_data"]["hand_camera"]["rgb"][:T]
            if has_state:
                qpos = np.asarray(traj["obs"]["agent"]["qpos"][:T], dtype=np.float32)
                state = qpos[:, :8] if qpos.shape[1] >= 8 else np.pad(qpos, ((0, 0), (0, 8 - qpos.shape[1])))
            else:
                state = np.zeros((T, 8), dtype=np.float32)
            yield task_name, rgb_base, rgb_hand, state, actions


def add_episode_to_dataset(dataset: LeRobotDataset, task_label: str, rgb_base, rgb_hand, state, actions):
    """Add one episode (one trajectory) to the dataset."""
    from PIL import Image
    n = len(actions)
    if n == 0:
        return
    for i in range(n):
        img = np.asarray(rgb_base[i])
        if img.shape[:2] != IMAGE_SIZE:
            img = np.array(Image.fromarray(img).resize((IMAGE_SIZE[1], IMAGE_SIZE[0])))
        wrist_img = np.asarray(rgb_hand[i])
        if wrist_img.shape[:2] != IMAGE_SIZE:
            wrist_img = np.array(Image.fromarray(wrist_img).resize((IMAGE_SIZE[1], IMAGE_SIZE[0])))
        # lerobot requires "task" in every frame (special key, not in features)
        frame = {
            "task": str(task_label),
            "image": img,
            "wrist_image": wrist_img,
            "state": state[i],
            "actions": actions[i],
        }
        dataset.add_frame(frame)
    dataset.save_episode()


def main():
    import argparse
    import json
    p = argparse.ArgumentParser(description="Convert ManiSkill H5 to LeRobot format (LeRobotDataset API)")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output dataset root")
    p.add_argument("--demos-dir", type=Path, default=None, help="Root dir of demos (e.g. exp_data/run_name/demos). When set, H5 files are discovered by matching filename stem to --task-map keys; requires --task-map.")
    p.add_argument("--max-episodes", type=int, default=None, help="Max episodes per H5 (default: all)")
    p.add_argument(
        "--task-map",
        type=str,
        default=None,
        help='JSON dict from H5 filename stem to task label, e.g. \'{"pick_cube_blue_rgb":"Pick blue cube","pull_cube_red_rgb":"Pull red cube"}\'. Required when using --demos-dir.',
    )
    args = p.parse_args()

    # 建立 H5 -> task 映射
    if args.demos_dir is not None:
        if not args.task_map:
            raise ValueError("--demos-dir requires --task-map")
        demos_dir = Path(args.demos_dir)
        if not demos_dir.is_dir():
            raise FileNotFoundError(f"--demos-dir not a directory: {demos_dir}")
        try:
            task_map_dict = json.loads(args.task_map)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid --task-map JSON: {e}") from e
        stem_to_paths = {}
        for p in demos_dir.rglob("*.h5"):
            stem_to_paths.setdefault(p.stem, []).append(p)
        h5_to_task = {}
        for stem, label in task_map_dict.items():
            if stem not in stem_to_paths:
                raise FileNotFoundError(f"No .h5 with stem {stem!r} under {demos_dir}")
            paths = stem_to_paths[stem]
            if len(paths) > 1:
                raise ValueError(f"Multiple .h5 with stem {stem!r} under {demos_dir}: {paths}")
            h5_to_task[paths[0]] = str(label)
    else:
        h5_to_task = dict(DEFAULT_H5_TO_TASK)
        if args.task_map:
            try:
                override = json.loads(args.task_map)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid --task-map JSON: {e}") from e
            for h5_path in list(h5_to_task.keys()):
                stem = h5_path.stem
                if stem in override:
                    h5_to_task[h5_path] = str(override[stem])
    h5_files = list(h5_to_task.keys())

    output_dir = Path(args.output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)
        print(f"Removed existing dataset at {output_dir}")

    dataset = LeRobotDataset.create(
        repo_id=REPO_NAME,
        root=output_dir,
        robot_type="panda",
        fps=FPS,
        features={
            "image": {"dtype": "image", "shape": (*IMAGE_SIZE, 3)},
            "wrist_image": {"dtype": "image", "shape": (*IMAGE_SIZE, 3)},
            "state": {"dtype": "float32", "shape": (8,)},
            "actions": {"dtype": "float32", "shape": (8,)},
        },
        image_writer_threads=8,
        image_writer_processes=4,
    )

    for h5_path in h5_files:
        task_name = h5_to_task[h5_path]
        if not h5_path.exists():
            print(f"Skip (not found): {h5_path}")
            continue
        episodes = list(load_episodes_from_h5(h5_path, task_name))
        if args.max_episodes is not None:
            episodes = episodes[: args.max_episodes]
        print(f"Converting {h5_path.name} -> task '{task_name}' ({len(episodes)} episodes)")
        for task_label, rgb_base, rgb_hand, state, actions in tqdm(episodes, desc=task_name):
            add_episode_to_dataset(dataset, task_label, rgb_base, rgb_hand, state, actions)

    print("Conversion complete.")
    print(f"Output saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
