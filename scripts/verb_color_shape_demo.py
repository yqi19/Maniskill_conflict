#!/usr/bin/env python3
"""
Verb × Color × Shape tabletop demos. Run a few episodes with random actions
and save videos to demos/<env_id>/test_<env_id>/.

  Verb:   pick, push, pull
  Color:  red, yellow, blue   (object_color_id: 0, 1, 2)
  Shape:  cube, sphere, ring

Workspace: x, y in [-0.1, 0.1] m.

Run from ManiSkill repo root:
  pip install -e .
  python scripts/verb_color_shape_demo.py --verb pick --color red --shape cube
  python scripts/verb_color_shape_demo.py --verb push --color yellow --shape ring --num-episodes 3
"""
import argparse
import os
import sys
import time

# ManiSkill root
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_MANI_ROOT = os.path.dirname(_SCRIPT_DIR)
if _MANI_ROOT not in sys.path:
    sys.path.insert(0, _MANI_ROOT)

import gymnasium as gym
import numpy as np

import mani_skill.envs  # noqa: F401
from mani_skill.utils.wrappers import RecordEpisode

VERBS = ("pick", "push", "pull")
COLORS = ("red", "yellow", "blue")
SHAPES = ("cube", "sphere", "ring")

COLOR_TO_ID = {"red": 0, "yellow": 1, "blue": 2}
COLOR_NAMES = {0: "red", 1: "yellow", 2: "blue"}

VERB_SHAPE_TO_ENV_ID = {
    ("pick", "cube"): "PickCubeColor-v1",
    ("pick", "sphere"): "PickSphereColor-v1",
    ("pick", "ring"): "PickRingColor-v1",
    ("push", "cube"): "PushCubeColor-v1",
    ("push", "sphere"): "PushSphereColor-v1",
    ("push", "ring"): "PushRingColor-v1",
    ("pull", "cube"): "PullCubeColor-v1",
    ("pull", "sphere"): "PullSphereColor-v1",
    ("pull", "ring"): "PullRingColor-v1",
}


def get_env_id_and_color(verb: str, color: str, shape: str) -> tuple[str, int]:
    """(verb, color, shape) -> (env_id, object_color_id)."""
    verb, color, shape = verb.lower().strip(), color.lower().strip(), shape.lower().strip()
    if verb not in VERBS or color not in COLORS or shape not in SHAPES:
        raise ValueError(f"verb in {VERBS}, color in {COLORS}, shape in {SHAPES}")
    env_id = VERB_SHAPE_TO_ENV_ID[(verb, shape)]
    return env_id, COLOR_TO_ID[color]


def run_env(
    env_id: str,
    num_episodes: int = 2,
    max_steps_per_ep: int = 50,
    seed: int = 0,
    object_color_id: int = 0,
    show_goal_site: bool = False,
):
    """Run env with random actions and save videos to demos/<env_id>/test_<env_id>/.
    show_goal_site: for Pick envs, if True show the green goal sphere (default hidden).
    """
    out_dir = os.path.join("demos", env_id, f"test_{env_id}")
    os.makedirs(out_dir, exist_ok=True)
    traj_name = time.strftime("%Y%m%d_%H%M%S")

    env_kwargs = dict(
        obs_mode="rgbd",
        control_mode="pd_joint_pos",
        render_mode="rgb_array",
        sim_backend="cpu",
        render_backend="cpu",
        object_color_id=object_color_id,
    )
    if "Pick" in env_id and "Color" in env_id:
        env_kwargs["show_goal_site"] = show_goal_site
    env = gym.make(env_id, **env_kwargs)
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
    print(f"Testing {env_id} (robot: {env.unwrapped.robot_uids}, color: {color_str})")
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
        success = info.get("evaluation_results", {}).get("success", info.get("success", False))
        if hasattr(success, "item"):
            success = bool(success.item())
        elif isinstance(success, (list, np.ndarray)) and len(success):
            success = bool(success[0])
        else:
            success = bool(success)
        print(f"  Episode {ep + 1}: {step} steps, success={success}")
    env.close()
    print(f"  Videos saved to: {os.path.abspath(out_dir)}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Verb×Color×Shape tabletop demos. Color: 0=red, 1=yellow, 2=blue."
    )
    parser.add_argument("--verb", type=str, default="pick", choices=VERBS)
    parser.add_argument("--color", type=str, default="red", choices=COLORS)
    parser.add_argument("--shape", type=str, default="cube", choices=SHAPES)
    parser.add_argument("--num-episodes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--show-goal-site",
        action="store_true",
        help="Show the green goal sphere in Pick tasks (default: hidden)",
    )
    args = parser.parse_args()

    env_id, color_id = get_env_id_and_color(args.verb, args.color, args.shape)
    run_env(
        env_id,
        num_episodes=args.num_episodes,
        seed=args.seed,
        object_color_id=color_id,
        show_goal_site=args.show_goal_site,
    )


if __name__ == "__main__":
    main()
