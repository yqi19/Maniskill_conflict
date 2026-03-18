#!/usr/bin/env python3
"""
Motion planning for Verb × Color × Shape tabletop envs.

  Verb:   pick | push | pull
  Color:  red | yellow | blue  (object_color_id 0, 1, 2)
  Shape:  cube | sphere | ring

Output: demos/<env_id>/motionplanning/

CLI:
  python scripts/run_verb_color_shape_motion_planning.py --verb push --color red --shape cube
  python scripts/run_verb_color_shape_motion_planning.py --verb pick --color yellow --shape sphere --obj-xy 0.05 0.0 -n 5
  python scripts/run_verb_color_shape_motion_planning.py --verb pull --color blue --shape cube --obj-xy-range -0.1 0.1 -0.1 0.1 --only-count-success -n 10

Programmatic:
  from scripts.run_verb_color_shape_motion_planning import run_verb_color_shape_motion_planning
  run_verb_color_shape_motion_planning(verb="push", color="yellow", shape="sphere", save_video=True)

Run from ManiSkill repo root. Use: pip install -e .  (or PYTHONPATH)
If mplib segfaults, use -b cpu --render-backend cpu.
"""
import argparse
import os
import sys
import time

import gymnasium as gym
import numpy as np
from tqdm import tqdm

script_dir = os.path.dirname(os.path.abspath(__file__))
maniskill_root = os.path.dirname(script_dir)
if maniskill_root not in sys.path:
    sys.path.insert(0, maniskill_root)

import mani_skill.envs  # noqa: F401
from mani_skill.examples.motionplanning.panda.run import MP_SOLUTIONS
from mani_skill.utils.wrappers.record import RecordEpisode

# Verb × Shape -> env_id (cube, sphere, ring all have motion planning solvers)
VERBS = ("pick", "push", "pull")
COLORS = ("red", "yellow", "blue")
SHAPES_MP = ("cube", "sphere", "ring")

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
    """(verb, color, shape) -> (env_id, object_color_id). Cube, sphere, ring supported for MP."""
    verb = verb.lower().strip()
    color = color.lower().strip()
    shape = shape.lower().strip()
    if verb not in VERBS:
        raise ValueError(f"verb must be one of {VERBS}, got {verb!r}")
    if color not in COLORS:
        raise ValueError(f"color must be one of {COLORS}, got {color!r}")
    if shape not in SHAPES_MP:
        raise ValueError(f"shape must be one of {SHAPES_MP}, got {shape!r}")
    env_id = VERB_SHAPE_TO_ENV_ID[(verb, shape)]
    color_id = COLOR_TO_ID[color]
    return env_id, color_id


def run_verb_color_shape_motion_planning(
    verb: str,
    color: str,
    shape: str,
    *,
    obj_xy=None,
    obj_xy_range=None,
    num_traj: int = 1,
    only_count_success: bool = False,
    seed_start: int = 0,
    sim_backend: str = "cpu",
    render_backend: str = "cpu",
    save_video: bool = True,
    vis: bool = False,
    record_dir: str = "demos",
    obs_mode: str = "none",
    object_sizes_path: str = None,
    traj_name: str = None,
    debug: bool = False,
    **kwargs,
):
    """
    Run motion planning on a Verb×Color×Shape env (cube, sphere, ring).

    Args:
        verb: pick | push | pull
        color: red | yellow | blue
        shape: cube | sphere | ring
        obj_xy: optional [x, y] to fix object spawn
        obj_xy_range: optional ((x_min, x_max), (y_min, y_max)) to sample object xy
        num_traj: number of trajectories (or number of successful when only_count_success)
        only_count_success: if True, keep generating until num_traj successful demos
        seed_start: starting seed
        sim_backend: cpu | gpu
        render_backend: cpu | gpu
        save_video: whether to save videos
        vis: show GUI
        record_dir: output base dir (writes to record_dir/<env_id>/motionplanning/)
        obs_mode: env obs_mode (default "none")
        object_sizes_path: optional path to .txt with object sizes (default: tabletop/object_sizes_default.txt)
        traj_name: base name for trajectory .h5/.json (default: timestamp like 20260315_123456). Videos will be 0.mp4, 1.mp4, ... in same dir.

    Returns:
        output_h5_path or None
    """
    env_id, color_id = get_env_id_and_color(verb, color, shape)
    if env_id not in MP_SOLUTIONS:
        raise RuntimeError(f"No motion planning solver for {env_id}. Available: {list(MP_SOLUTIONS.keys())}")

    make_kw = dict(
        obs_mode=obs_mode,
        control_mode="pd_joint_pos",
        render_mode="rgb_array",
        sim_backend=sim_backend,
        render_backend=render_backend,
        object_color_id=color_id,
    )
    if object_sizes_path is not None:
        make_kw["object_sizes_path"] = object_sizes_path
    env = gym.make(env_id, **make_kw)

    if traj_name is None:
        traj_name = time.strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(record_dir, env_id, "motionplanning")
    os.makedirs(output_dir, exist_ok=True)
    env = RecordEpisode(
        env,
        output_dir=output_dir,
        trajectory_name=traj_name,
        save_video=save_video,
        source_type="motionplanning",
        source_desc="run_verb_color_shape_motion_planning",
        video_fps=30,
        record_reward=False,
        save_on_reset=False,
    )
    output_h5_path = env._h5_file.filename

    if debug:
        env.unwrapped._debug_motionplan = True
    solve = MP_SOLUTIONS[env_id]
    rng = np.random.default_rng(seed_start)
    successes = []
    passed = 0
    attempt = 0
    target = num_traj
    pbar = tqdm(
        desc=f"{env_id} color={color}",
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
            res = solve(env, seed=seed, debug=debug, vis=vis, options=options)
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
            # Only flush if we have trajectory data (solve may have failed before any step)
            try:
                if getattr(env, "_trajectory_buffer", None) is not None:
                    env.flush_trajectory(save=False)
                    if save_video:
                        env.flush_video(save=False)
            except Exception:
                pass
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
        description="Motion planning for Verb×Color×Shape (pick/push/pull × red/yellow/blue × cube/sphere)"
    )
    parser.add_argument(
        "--verb",
        type=str,
        required=True,
        choices=VERBS,
        help="Verb: pick, push, or pull",
    )
    parser.add_argument(
        "--color",
        type=str,
        default="red",
        choices=COLORS,
        help="Object color: red, yellow, blue",
    )
    parser.add_argument(
        "--shape",
        type=str,
        required=True,
        choices=SHAPES_MP,
        help="Object shape: cube, sphere, or ring",
    )
    parser.add_argument(
        "--obj-xy",
        type=float,
        nargs=2,
        default=None,
        metavar=("X", "Y"),
        help="Fix object spawn at (x, y); omit for random sampling",
    )
    parser.add_argument(
        "--obj-xy-range",
        type=float,
        nargs=4,
        default=None,
        metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"),
        help="Sample object xy in range (e.g. -0.1 0.1 -0.1 0.1)",
    )
    parser.add_argument(
        "-n", "--num-traj",
        type=int,
        default=1,
        help="Number of trajectories (successful when --only-count-success)",
    )
    parser.add_argument(
        "--only-count-success",
        action="store_true",
        help="Generate until num_traj successful demos (discard failures)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Starting seed",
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
        "--no-save-video",
        action="store_true",
        help="Do not save videos (default: save videos)",
    )
    parser.add_argument(
        "--vis",
        action="store_true",
        help="Show GUI",
    )
    parser.add_argument(
        "--record-dir",
        type=str,
        default="demos",
        help="Output directory (writes to <record-dir>/<env_id>/motionplanning/)",
    )
    parser.add_argument(
        "--object-sizes",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to .txt file with object sizes (default: use built-in object_sizes_default.txt)",
    )
    parser.add_argument(
        "--traj-name",
        type=str,
        default=None,
        metavar="NAME",
        help="Base name for trajectory file (e.g. pick_cube_blue). Output: <name>.h5, <name>.json, 0.mp4, 1.mp4, ... (default: timestamp)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print progress before mplib.Planner() and other steps (to locate segfault; see ManiSkill #1100).",
    )
    args = parser.parse_args()

    obj_xy_range = None
    if args.obj_xy_range is not None:
        x_min, x_max, y_min, y_max = args.obj_xy_range
        obj_xy_range = ((x_min, x_max), (y_min, y_max))

    run_verb_color_shape_motion_planning(
        verb=args.verb,
        color=args.color,
        shape=args.shape,
        obj_xy=args.obj_xy,
        obj_xy_range=obj_xy_range,
        num_traj=args.num_traj,
        only_count_success=args.only_count_success,
        seed_start=args.seed,
        sim_backend=args.sim_backend,
        render_backend=args.render_backend,
        save_video=not args.no_save_video,
        vis=args.vis,
        record_dir=args.record_dir,
        object_sizes_path=args.object_sizes,
        traj_name=args.traj_name,
        debug=args.debug,
    )


if __name__ == "__main__":
    main()
