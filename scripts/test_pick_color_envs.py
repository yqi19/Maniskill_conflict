#!/usr/bin/env python3
"""
Test *Color envs (Pick/Push/Pull Cube/Sphere): run a few episodes with random actions
and save videos to demos/<env_id>/test_<env_id>/.

支持 object_color_id：0=红, 1=绿, 2=蓝。

Run from the ManiSkill repo root. Use the local package so color envs are registered:
  pip install -e .
  # or: PYTHONPATH=/path/to/ManiSkill python scripts/test_pick_color_envs.py --env pick_cube --object-color-id 1
"""
import argparse
import os
import time

import gymnasium as gym
import numpy as np

# Import envs so @register_env runs for all color tasks
import mani_skill.envs  # noqa: F401
from mani_skill.utils.wrappers import RecordEpisode

# env choice -> (gym id, display name)
COLOR_ENV_IDS = {
    "pick_cube": "PickCubeColor-v1",
    "pick_sphere": "PickSphereColor-v1",
    "push_cube": "PushCubeColor-v1",
    "pull_cube": "PullCubeColor-v1",
    "push_sphere": "PushSphereColor-v1",
    "pull_sphere": "PullSphereColor-v1",
}
COLOR_NAMES = {0: "红", 1: "绿", 2: "蓝"}


def run_env(
    env_id: str,
    num_episodes: int = 2,
    max_steps_per_ep: int = 50,
    seed: int = 0,
    object_color_id: int = 0,
):
    out_dir = os.path.join("demos", env_id, f"test_{env_id}")
    os.makedirs(out_dir, exist_ok=True)
    traj_name = time.strftime("%Y%m%d_%H%M%S")

    env = gym.make(
        env_id,
        obs_mode="rgbd",
        control_mode="pd_joint_pos",
        render_mode="rgb_array",
        sim_backend="cpu",
        render_backend="cpu",
        object_color_id=object_color_id,
    )
    env = RecordEpisode(
        env,
        output_dir=out_dir,
        trajectory_name=traj_name,
        save_video=True,
        video_fps=30,
        record_reward=False,
        save_on_reset=False,
    )

    color_str = COLOR_NAMES.get(object_color_id, str(object_color_id))
    print(f"Testing {env_id} (robot: {env.unwrapped.robot_uids}, 颜色: {color_str})")
    for ep in range(num_episodes):
        obs, info = env.reset(seed=seed + ep)
        done = False
        step = 0
        while not done and step < max_steps_per_ep:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            step += 1
        env.flush_trajectory()
        env.flush_video(ignore_empty_transition=False)
        print(f"  Episode {ep + 1}: {step} steps, success={info.get('success', False)}")
    env.close()
    print(f"  Videos saved to: {os.path.abspath(out_dir)}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Test Color envs (Pick/Push/Pull Cube/Sphere). object_color_id: 0=红, 1=绿, 2=蓝."
    )
    parser.add_argument(
        "--env",
        type=str,
        default="all",
        choices=list(COLOR_ENV_IDS.keys()) + ["all", "cube", "sphere", "both"],
        help="Which env(s) to run: pick_cube, pick_sphere, push_cube, pull_cube, push_sphere, pull_sphere, all; "
        "cube=pick_cube, sphere=pick_sphere, both=pick_cube+pick_sphere",
    )
    parser.add_argument("--num-episodes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--object-color-id",
        type=int,
        default=0,
        choices=[0, 1, 2],
        metavar="ID",
        help="Object color: 0=红, 1=绿, 2=蓝",
    )
    args = parser.parse_args()

    if args.env == "all":
        env_choices = list(COLOR_ENV_IDS.keys())
    elif args.env == "cube":
        env_choices = ["pick_cube"]
    elif args.env == "sphere":
        env_choices = ["pick_sphere"]
    elif args.env == "both":
        env_choices = ["pick_cube", "pick_sphere"]
    else:
        env_choices = [args.env]

    for key in env_choices:
        env_id = COLOR_ENV_IDS[key]
        run_env(
            env_id,
            num_episodes=args.num_episodes,
            seed=args.seed,
            object_color_id=args.object_color_id,
        )


if __name__ == "__main__":
    main()
