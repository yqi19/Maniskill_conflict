#!/usr/bin/env python3
"""
Wrapper to run motion planning on the 6 Color envs (Pick/Push/Pull x Cube/Sphere).

Parameters:
  - task: pick | push | pull
  - object_type: cube | sphere
  - color: 0=红, 1=绿, 2=蓝
  - obj_xy: optional [x, y] to fix object spawn; omit for random sampling (use seed)
  - seed: for reproducible random xy sampling

CLI Usage:
  python scripts/run_color_motion_planning.py --task push --object-type cube --color 0
  python scripts/run_color_motion_planning.py --task pick --object-type sphere --color 1 --obj-xy 0.05 0.0
  python scripts/run_color_motion_planning.py --task pull --object-type cube --obj-xy-range -0.1 0.1 -0.1 0.1 -n 5

Programmatic usage:
  from scripts.run_color_motion_planning import run_color_motion_planning
  run_color_motion_planning(task="push", object_type="cube", color=0, obj_xy=[0.05, 0.0])
  run_color_motion_planning(task="pull", object_type="sphere", obj_xy_range=((-0.1, 0.1), (-0.1, 0.1)))

Run from ManiSkill repo root. Use: pip install -e .  (or PYTHONPATH)
If mplib segfaults, defaults use -b cpu --render-backend cpu.
"""
import argparse
import os
import sys
import time

import gymnasium as gym
import numpy as np
from tqdm import tqdm

# Add ManiSkill examples to path for motion planning imports
script_dir = os.path.dirname(os.path.abspath(__file__))
maniskill_root = os.path.dirname(script_dir)
examples_dir = os.path.join(maniskill_root, "mani_skill", "examples", "motionplanning", "panda")
if examples_dir not in sys.path:
    sys.path.insert(0, maniskill_root)

import mani_skill.envs  # noqa: F401
from mani_skill.examples.motionplanning.panda.run import MP_SOLUTIONS, parse_args as _parse_run_args
from mani_skill.utils.wrappers.record import RecordEpisode

# Map (task, object_type) -> env_id
TASK_OBJECT_TO_ENV_ID = {
    ("pick", "cube"): "PickCubeColor-v1",
    ("pick", "sphere"): "PickSphereColor-v1",
    ("push", "cube"): "PushCubeColor-v1",
    ("push", "sphere"): "PushSphereColor-v1",
    ("pull", "cube"): "PullCubeColor-v1",
    ("pull", "sphere"): "PullSphereColor-v1",
}
COLOR_NAMES = {0: "红", 1: "绿", 2: "蓝"}


def get_env_id(task: str, object_type: str) -> str:
    key = (task.lower(), object_type.lower())
    if key not in TASK_OBJECT_TO_ENV_ID:
        raise ValueError(
            f"Unknown task/object_type: {task}/{object_type}. "
            f"Valid: task in {list(set(k[0] for k in TASK_OBJECT_TO_ENV_ID))}, "
            f"object_type in {list(set(k[1] for k in TASK_OBJECT_TO_ENV_ID))}"
        )
    return TASK_OBJECT_TO_ENV_ID[key]


def run_color_motion_planning(
    task: str,
    object_type: str,
    color: int = 0,
    obj_xy=None,
    obj_xy_range=None,
    num_traj: int = 1,
    only_count_success: bool = False,
    seed_start: int = 0,
    sim_backend: str = "cpu",
    render_backend: str = "cpu",
    save_video: bool = False,
    vis: bool = False,
    record_dir: str = "demos",
    obs_mode: str = "none",
    **kwargs,
):
    """
    Run motion planning on a Color env.

    Args:
        task: pick | push | pull
        object_type: cube | sphere
        color: 0=红, 1=绿, 2=蓝
        obj_xy: optional [x, y] to fix object spawn position (single point)
        obj_xy_range: optional ((x_min, x_max), (y_min, y_max)) to sample object xy
            within ranges; each episode samples uniformly. Overrides obj_xy if both set.
        num_traj: number of trajectories to generate
        only_count_success: if True, keep generating until num_traj successful demos
            (failed ones are discarded and not counted)
        seed_start: starting seed for episode sampling (used when obj_xy and obj_xy_range both None)
        sim_backend: cpu | gpu
        render_backend: cpu | gpu
        save_video: whether to save videos
        vis: whether to show GUI
        record_dir: output directory
        obs_mode: observation mode (default "none")

    Returns:
        output_h5_path or None
    """
    env_id = get_env_id(task, object_type)
    if env_id not in MP_SOLUTIONS:
        raise RuntimeError(f"No motion planning solver for {env_id}")

    env = gym.make(
        env_id,
        obs_mode=obs_mode,
        control_mode="pd_joint_pos",
        render_mode="rgb_array",
        sim_backend=sim_backend,
        render_backend=render_backend,
        object_color_id=color,
    )

    traj_name = time.strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(record_dir, env_id, "motionplanning")
    os.makedirs(output_dir, exist_ok=True)
    env = RecordEpisode(
        env,
        output_dir=output_dir,
        trajectory_name=traj_name,
        save_video=save_video,
        source_type="motionplanning",
        source_desc="run_color_motion_planning wrapper",
        video_fps=30,
        record_reward=False,
        save_on_reset=False,
    )
    output_h5_path = env._h5_file.filename

    solve = MP_SOLUTIONS[env_id]
    rng = np.random.default_rng(seed_start)
    successes = []
    passed = 0
    attempt = 0
    target = num_traj  # number of successful demos when only_count_success, else total attempts
    pbar = tqdm(
        desc=f"{env_id} color={COLOR_NAMES.get(color, color)}",
        total=target,
        unit="demo",
    )
    while (only_count_success and passed < num_traj) or (not only_count_success and attempt < num_traj):
        options = {}
        if obj_xy_range is not None:
            (x_min, x_max), (y_min, y_max) = obj_xy_range
            x = float(rng.uniform(x_min, x_max))
            y = float(rng.uniform(y_min, y_max))
            options["obj_xy"] = [x, y]
        elif obj_xy is not None:
            options["obj_xy"] = [float(obj_xy[0]), float(obj_xy[1])]
        seed = seed_start + attempt
        try:
            res = solve(env, seed=seed, debug=False, vis=vis, options=options)
        except Exception as e:
            print(f"Motion planning failed: {e}")
            res = -1

        if res == -1:
            success = False
        else:
            success = res[-1]["success"].item()

        successes.append(success)
        if success:
            env.flush_trajectory()
            if save_video:
                env.flush_video()
            passed += 1
            pbar.update(1)
        else:
            env.flush_trajectory(save=False)
            if save_video:
                env.flush_video(save=False)
            if not only_count_success:
                passed += 1
                pbar.update(1)
        pbar.set_postfix(
            success_rate=f"{sum(successes)}/{len(successes)}" if successes else "0/0",
            passed=passed,
        )
        attempt += 1

    pbar.close()
    env.close()
    print(f"Success rate: {sum(successes)}/{len(successes)} ({100*sum(successes)/len(successes):.1f}%)")
    return output_h5_path


def main():
    parser = argparse.ArgumentParser(
        description="Run motion planning on Color envs (Pick/Push/Pull x Cube/Sphere)"
    )
    parser.add_argument(
        "-t", "--task",
        type=str,
        required=True,
        choices=["pick", "push", "pull"],
        help="Task: pick, push, or pull",
    )
    parser.add_argument(
        "-o", "--object-type",
        type=str,
        required=True,
        choices=["cube", "sphere"],
        help="Object type: cube or sphere",
    )
    parser.add_argument(
        "-c", "--color",
        type=int,
        default=0,
        choices=[0, 1, 2],
        help="Object color: 0=红, 1=绿, 2=蓝",
    )
    parser.add_argument(
        "--obj-xy",
        type=float,
        nargs=2,
        default=None,
        metavar=("X", "Y"),
        help="Fix object spawn at point (x, y); omit for random sampling",
    )
    parser.add_argument(
        "--obj-xy-range",
        type=float,
        nargs=4,
        default=None,
        metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"),
        help="Sample object xy within x_range and y_range (e.g. -0.1 0.1 -0.1 0.1)",
    )
    parser.add_argument(
        "-n", "--num-traj",
        type=int,
        default=1,
        help="Number of trajectories (successful ones when --only-count-success)",
    )
    parser.add_argument(
        "--only-count-success",
        action="store_true",
        help="Keep generating until num_traj successful demos (discard failures)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Starting seed for episode sampling",
    )
    parser.add_argument(
        "-b", "--sim-backend",
        type=str,
        default="cpu",
        choices=["cpu", "gpu"],
        help="Simulation backend",
    )
    parser.add_argument(
        "--render-backend",
        type=str,
        default="cpu",
        choices=["cpu", "gpu"],
        help="Render backend (use cpu if mplib segfaults)",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Save videos",
    )
    parser.add_argument(
        "--vis",
        action="store_true",
        help="Show GUI during execution",
    )
    parser.add_argument(
        "--record-dir",
        type=str,
        default="demos",
        help="Output directory for trajectories",
    )
    args = parser.parse_args()

    obj_xy_range = None
    if args.obj_xy_range is not None:
        x_min, x_max, y_min, y_max = args.obj_xy_range
        obj_xy_range = ((x_min, x_max), (y_min, y_max))

    run_color_motion_planning(
        task=args.task,
        object_type=args.object_type,
        color=args.color,
        obj_xy=args.obj_xy,
        obj_xy_range=obj_xy_range,
        num_traj=args.num_traj,
        only_count_success=args.only_count_success,
        seed_start=args.seed,
        sim_backend=args.sim_backend,
        render_backend=args.render_backend,
        save_video=args.save_video,
        vis=args.vis,
        record_dir=args.record_dir,
    )


if __name__ == "__main__":
    main()
