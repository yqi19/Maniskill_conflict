import os
import pickle
import json
from pathlib import Path
from tqdm import tqdm
import numpy as np
from PIL import Image
import cv2
import shutil

from lerobot.constants import HF_LEROBOT_HOME
from lerobot.datasets.lerobot_dataset import LeRobotDataset

REPO_NAME = "lerobot_rlbench"
FPS = 10
IMAGE_SIZE = (256, 256)

DEFAULT_RLBENCH_ROOT = Path("/home/yu/dataset/train_3")
DEFAULT_OUTPUT_ROOT = Path("/home/yu/dataset/convert_xxy/output")



def load_low_dim(path):
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data


def convert_one_task(task_dir: Path, dataset: LeRobotDataset):
    print(f"\nConverting task: {task_dir.name}")
    episodes_dir = task_dir / "all_variations" / "episodes"

    if not episodes_dir.exists():
        print(f"Skipping {episodes_dir} (not found)")
        return

    episodes = sorted(episodes_dir.glob("episode*"))
    if len(episodes) == 0:
        print(f"No episodes found in {episodes_dir}")
        return
    
    variation_descriptions = None
    for ep in episodes:
        variation_desc_path = ep / "variation_descriptions.pkl"
        if variation_desc_path.exists():
            with open(variation_desc_path, "rb") as f:
                variation_descriptions = pickle.load(f)
            break

    for ep_path in tqdm(episodes, desc=f"{task_dir.name}"):
        low_dim_path = ep_path / "low_dim_obs.pkl"
        if not low_dim_path.exists():
            print(f"Missing {low_dim_path}")
            continue

        low_dim = load_low_dim(low_dim_path)
        front_imgs = sorted((ep_path / "front_rgb").glob("*.png"))
        wrist_imgs = sorted((ep_path / "wrist_rgb").glob("*.png"))

        instruction = task_dir.name
        variation_number_path = ep_path / "variation_number.pkl"

        vid = None

        if variation_number_path.exists():
            with open(variation_number_path, "rb") as f:
                vid = pickle.load(f)

        if variation_descriptions and vid is not None and vid < len(variation_descriptions):
            instruction = variation_descriptions[vid]
        elif vid is not None:
            instruction = f"{task_dir.name}_variation_{vid}"  # ← 恢复这行！
        else:
            instruction = task_dir.name


        n = min(len(front_imgs), len(wrist_imgs), len(low_dim))
        if n == 0:
            print(f"Empty episode skipped: {ep_path}")
            continue
        frame_count = 0
        for i in range(n-1):
            try:
                img = np.array(Image.open(front_imgs[i]).resize(IMAGE_SIZE))
                wrist_img = np.array(Image.open(wrist_imgs[i]).resize(IMAGE_SIZE))
                obs = low_dim[i]

                obs_next = low_dim[i+1] if i+1 < len(low_dim) else low_dim[i]

                dataset.add_frame(
                    {
                        "image": img,
                        "wrist_image": wrist_img,
                        "state": np.array(
                            list(obs.gripper_pose) + [float(obs.gripper_open)],
                            dtype=np.float32,
                        ),
                        "actions": np.array(
                            list(obs_next.gripper_pose) + [float(obs_next.gripper_open)],
                            dtype=np.float32,
                        ),
                    },
                    task=instruction,
                )
                frame_count += 1
            except Exception as e:
                print(f"Frame {i} failed in {ep_path}: {e}")
                continue
        
        if frame_count > 0:  
            dataset.save_episode()
        else:
            print(f"No valid frames in episode: {ep_path}")



def main():
    rlbench_root = DEFAULT_RLBENCH_ROOT
    dataset_dir = DEFAULT_OUTPUT_ROOT 

    
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
        print(f"Removed existing dataset at {dataset_dir}")

    dataset = LeRobotDataset.create(
        repo_id=REPO_NAME,
        root=dataset_dir,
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

    tasks = []
    for d in rlbench_root.iterdir():
        if d.is_dir() and not d.name.endswith(".zip"):
            if d.exists():
                tasks.append(d)

    if not tasks:
        print(f"No valid tasks found in {DEFAULT_RLBENCH_ROOT}")
        return

    for task_dir in tasks:
        convert_one_task(task_dir, dataset)

    print("Conversion complete.")
    print(f"Output saved to: {dataset_dir.resolve()}")


if __name__ == "__main__":
    main()
