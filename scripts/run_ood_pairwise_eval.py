#!/usr/bin/env python3
"""
OOD pairwise evaluation for VerbObjectColor-v1.

All 30 off-diagonal (i, j) index pairs per experiment.

  verb_color / verb_object  — 1 MP run per pair.
    env.verb = TRAINING_VERBS[i], target has j-th color/shape.
    evaluate() fires ood_dual_eval: success_first_axis = TRAINING_VERBS[i] criteria (verb_success),
    success_second_axis = TRAINING_VERBS[j] criteria (color/shape_success), both on the same object.

    Example  (verb_color, i=1, j=0):
      verb_i = grasp, color_j = red, shape from pool (e.g. cube)
      instruction: "Grasp the red cube."
      verb_success   — did the robot grasp correctly?
      color_success  — does the final state also satisfy lift (red's training verb)?

  color_object — 2 MP runs per pair (option A).
    Same verb (from THIRD pool), same OOD instruction label for both runs.
    Run 1 (color_success): target = (color_i, shape_i), distractor slot-0 = (color_j, shape_j).
    Run 2 (shape_success): target = (color_j, shape_j), distractor slot-0 = (color_i, shape_i).

    Example  (color_object, i=0, j=1):
      color_i/shape_i = red/cube,  color_j/shape_j = yellow/sphere, verb from pool (e.g. lift)
      instruction: "Lift the red sphere."   ← OOD label; no red sphere in the scene
      color_success — did the robot lift the red cube?      (scene has red_cube + yellow_sphere)
      shape_success — did the robot lift the yellow sphere?

Usage::

    python scripts/run_ood_pairwise_eval.py --experiment verb_color
    python scripts/run_ood_pairwise_eval.py --experiment color_object --num-traj 5 \\
        --record-dir /tmp/ood_eval

"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mani_skill.envs  # noqa: F401  (registers VerbObjectColor-v1)
from mani_skill.examples.motionplanning.panda.run import MP_SOLUTIONS

from collection_strategy.lib.pairwise_strategies import off_diagonal_index_pairs
from collection_strategy.lib.pairwise_task_language import VERB_TO_EN
from collection_strategy.lib.training_vocab import (
    THIRD_COLORS_FOR_VERB_OBJECT,
    THIRD_OBJECTS_FOR_VERB_COLOR,
    THIRD_VERBS_FOR_COLOR_OBJECT,
    TRAINING_COLORS,
    TRAINING_SHAPES,
    TRAINING_VERBS,
)
from scripts.run_verb_color_shape_motion_planning import (
    COLOR_TO_ID,
    get_env_id_and_color,
)

import gymnasium as gym


# ─────────────────────────────────────────────────────────────
# Core single-run evaluator
# ─────────────────────────────────────────────────────────────

def _run_ood_episode(
    verb: str,
    color: str,
    shape: str,
    *,
    ood_dual_eval: dict | None = None,
    distractor_specs: list | None = None,
    num_distractors: int | None = None,
    num_traj: int = 1,
    seed_start: int = 0,
    sim_backend: str = "cpu",
    render_backend: str = "cpu",
    distractor_max: int = 3,
    task_difficulty: float = 1.0,
    record_dir: str | None = None,
    traj_name: str | None = None,
    vis: bool = False,
    debug: bool = False,
) -> dict[str, list[bool]]:
    """
    Run ``num_traj`` MP episodes and return per-episode success bools.

    Returns::

        {
            "success":         list[bool],   # standard env.verb success
            "verb_success":    list[bool],   # success_first_axis  (ood_dual_eval only)
            "factor2_success": list[bool],   # success_second_axis (ood_dual_eval only)
        }

    When ``ood_dual_eval`` is not set, ``verb_success`` mirrors ``success`` and
    ``factor2_success`` is all-False.
    """
    env_id, color_id, extra_make = get_env_id_and_color(
        verb, color, shape,
        distractor_max=distractor_max,
        task_difficulty=task_difficulty,
    )

    make_kw: dict = dict(
        obs_mode="none",
        control_mode="pd_joint_pos",
        render_mode="rgb_array",
        sim_backend=sim_backend,
        render_backend=render_backend,
    )
    if env_id == "VerbObjectColor-v1":
        make_kw.update(extra_make)
        if distractor_specs is not None:
            make_kw["distractor_specs"] = distractor_specs
        if ood_dual_eval is not None:
            make_kw["ood_dual_eval"] = ood_dual_eval
    else:
        make_kw["object_color_id"] = color_id

    env = gym.make(env_id, **make_kw)

    # Optionally wrap with recorder
    using_recorder = record_dir is not None and traj_name is not None
    if using_recorder:
        import os
        from mani_skill.utils.wrappers.record import RecordEpisode
        out_dir = os.path.join(record_dir, env_id, "motionplanning")
        os.makedirs(out_dir, exist_ok=True)
        env = RecordEpisode(
            env,
            output_dir=out_dir,
            trajectory_name=traj_name,
            save_video=False,
            source_type="motionplanning",
            source_desc="run_ood_pairwise_eval",
            record_reward=False,
            save_on_reset=False,
        )

    if env_id not in MP_SOLUTIONS:
        env.close()
        raise RuntimeError(f"No MP solver for env_id={env_id!r}")
    solve = MP_SOLUTIONS[env_id]

    out: dict[str, list[bool]] = {"success": [], "verb_success": [], "factor2_success": []}

    for t in range(num_traj):
        options: dict = {}
        if num_distractors is not None:
            options["num_distractors"] = int(num_distractors)

        try:
            res = solve(env, seed=seed_start + t, debug=debug, vis=vis, options=options)
        except Exception as exc:
            print(f"  MP solve failed ({exc}); counting as failure.", file=sys.stderr)
            res = -1

        if res == -1:
            success = verb_s = factor2_s = False
        else:
            last = res[-1]
            success = bool(last["success"].item())
            if "success_first_axis" in last:
                verb_s = bool(last["success_first_axis"].item())
                factor2_s = bool(last["success_second_axis"].item())
            else:
                verb_s = success
                factor2_s = False

        out["success"].append(success)
        out["verb_success"].append(verb_s)
        out["factor2_success"].append(factor2_s)

        if using_recorder:
            if success:
                env.flush_trajectory()
            else:
                try:
                    if getattr(env, "_trajectory_buffer", None) is not None:
                        env.flush_trajectory(save=False)
                except Exception:
                    pass

    env.close()
    return out


# ─────────────────────────────────────────────────────────────
# Per-experiment pair builders
# ─────────────────────────────────────────────────────────────

def _rate(bools: list[bool]) -> float:
    return sum(bools) / len(bools) if bools else 0.0


def _eval_verb_color(
    i: int,
    j: int,
    rng: random.Random,
    *,
    num_traj: int,
    seed_start: int,
    sim_backend: str,
    render_backend: str,
    distractor_max: int,
    task_difficulty: float,
    record_dir: str | None,
    vis: bool,
    debug: bool,
) -> dict:
    """1 run. verb=TRAINING_VERBS[i], color=TRAINING_COLORS[j], shape from pool."""
    verb_i = TRAINING_VERBS[i]
    verb_j = TRAINING_VERBS[j]
    shape = rng.choice(THIRD_OBJECTS_FOR_VERB_COLOR)
    color = TRAINING_COLORS[j]
    instruction = VERB_TO_EN[verb_i].format(color=color, shape=shape)
    traj_name = f"ood_verb_color_{i}_{j}" if record_dir else None

    metrics = _run_ood_episode(
        verb_i, color, shape,
        ood_dual_eval={
            "verb_row": verb_i,
            "verb_col": verb_j,
            "layout": "single_target",
            "metric_mode": "verb",
        },
        num_traj=num_traj,
        seed_start=seed_start,
        sim_backend=sim_backend,
        render_backend=render_backend,
        distractor_max=distractor_max,
        task_difficulty=task_difficulty,
        record_dir=record_dir,
        traj_name=traj_name,
        vis=vis,
        debug=debug,
    )
    return {
        "instruction": instruction,
        "verb_success":  _rate(metrics["verb_success"]),
        "color_success": _rate(metrics["factor2_success"]),
    }


def _eval_verb_object(
    i: int,
    j: int,
    rng: random.Random,
    *,
    num_traj: int,
    seed_start: int,
    sim_backend: str,
    render_backend: str,
    distractor_max: int,
    task_difficulty: float,
    record_dir: str | None,
    vis: bool,
    debug: bool,
) -> dict:
    """1 run. verb=TRAINING_VERBS[i], shape=TRAINING_SHAPES[j], color from pool."""
    verb_i = TRAINING_VERBS[i]
    verb_j = TRAINING_VERBS[j]
    color = rng.choice(THIRD_COLORS_FOR_VERB_OBJECT)
    shape = TRAINING_SHAPES[j]
    instruction = VERB_TO_EN[verb_i].format(color=color, shape=shape)
    traj_name = f"ood_verb_object_{i}_{j}" if record_dir else None

    metrics = _run_ood_episode(
        verb_i, color, shape,
        ood_dual_eval={
            "verb_row": verb_i,
            "verb_col": verb_j,
            "layout": "single_target",
            "metric_mode": "verb",
        },
        num_traj=num_traj,
        seed_start=seed_start,
        sim_backend=sim_backend,
        render_backend=render_backend,
        distractor_max=distractor_max,
        task_difficulty=task_difficulty,
        record_dir=record_dir,
        traj_name=traj_name,
        vis=vis,
        debug=debug,
    )
    return {
        "instruction": instruction,
        "verb_success":  _rate(metrics["verb_success"]),
        "shape_success": _rate(metrics["factor2_success"]),
    }


def _eval_color_object(
    i: int,
    j: int,
    rng: random.Random,
    *,
    num_traj: int,
    seed_start: int,
    sim_backend: str,
    render_backend: str,
    task_difficulty: float,
    record_dir: str | None,
    vis: bool,
    debug: bool,
) -> dict:
    """2 runs.
    Run 1 (color_success): target=(color_i,shape_i), distractor-slot-0=(color_j,shape_j).
    Run 2 (shape_success): target=(color_j,shape_j), distractor-slot-0=(color_i,shape_i).
    Both use the same verb (sampled once from THIRD pool).
    """
    verb = rng.choice(THIRD_VERBS_FOR_COLOR_OBJECT)
    color_i, shape_i = TRAINING_COLORS[i], TRAINING_SHAPES[i]
    color_j, shape_j = TRAINING_COLORS[j], TRAINING_SHAPES[j]
    # OOD instruction label — red sphere doesn't physically exist in the scene
    instruction = VERB_TO_EN[verb].format(color=color_i, shape=shape_j)

    # Run 1 — colour-matched object as target, shape-matched object as distractor
    m1 = _run_ood_episode(
        verb, color_i, shape_i,
        distractor_specs=[(shape_j, COLOR_TO_ID[color_j]), None, None],
        num_distractors=1,
        num_traj=num_traj,
        seed_start=seed_start,
        sim_backend=sim_backend,
        render_backend=render_backend,
        distractor_max=3,
        task_difficulty=task_difficulty,
        record_dir=record_dir,
        traj_name=f"ood_color_object_{i}_{j}_color" if record_dir else None,
        vis=vis,
        debug=debug,
    )

    # Run 2 — shape-matched object as target, colour-matched object as distractor
    m2 = _run_ood_episode(
        verb, color_j, shape_j,
        distractor_specs=[(shape_i, COLOR_TO_ID[color_i]), None, None],
        num_distractors=1,
        num_traj=num_traj,
        seed_start=seed_start,
        sim_backend=sim_backend,
        render_backend=render_backend,
        distractor_max=3,
        task_difficulty=task_difficulty,
        record_dir=record_dir,
        traj_name=f"ood_color_object_{i}_{j}_shape" if record_dir else None,
        vis=vis,
        debug=debug,
    )

    return {
        "instruction":  instruction,
        "verb":         verb,
        "color_success": _rate(m1["success"]),   # robot acted on (color_i, shape_i)
        "shape_success": _rate(m2["success"]),   # robot acted on (color_j, shape_j)
    }


# ─────────────────────────────────────────────────────────────
# Top-level runner
# ─────────────────────────────────────────────────────────────

def run_ood_pairwise_eval(
    experiment: str,
    *,
    num_traj: int = 1,
    seed: int = 0,
    sim_backend: str = "cpu",
    render_backend: str = "cpu",
    record_dir: str | None = None,
    distractor_max: int = 3,
    task_difficulty: float = 1.0,
    vis: bool = False,
    debug: bool = False,
) -> dict:
    """
    Evaluate all 30 OOD pairs for ``experiment``.

    Returns::

        {
            "pairs": {(i, j): {...per-pair metrics...}, ...},
            "aggregate": {"mean_verb_success": float, "mean_color_success": float, ...},
        }
    """
    pairs = off_diagonal_index_pairs(6)  # all 30 (i,j) with i != j
    rng = random.Random(seed)
    pair_results: dict[tuple[int, int], dict] = {}

    for idx, (i, j) in enumerate(pairs):
        pair_seed = seed + idx * 100
        kw = dict(
            num_traj=num_traj,
            seed_start=pair_seed,
            sim_backend=sim_backend,
            render_backend=render_backend,
            task_difficulty=task_difficulty,
            record_dir=record_dir,
            vis=vis,
            debug=debug,
        )
        verb_i, verb_j = TRAINING_VERBS[i], TRAINING_VERBS[j]
        if experiment == "verb_color":
            pair_desc = f"{verb_i}+{TRAINING_COLORS[j]}"
        elif experiment == "verb_object":
            pair_desc = f"{verb_i}+{TRAINING_SHAPES[j]}"
        else:
            pair_desc = f"{TRAINING_COLORS[i]}+{TRAINING_SHAPES[j]}"
        print(f"[{idx+1:02d}/30] ({i},{j})  {experiment}: {pair_desc}")

        if experiment == "verb_color":
            pair_results[(i, j)] = _eval_verb_color(
                i, j, rng, distractor_max=distractor_max, **kw
            )
        elif experiment == "verb_object":
            pair_results[(i, j)] = _eval_verb_object(
                i, j, rng, distractor_max=distractor_max, **kw
            )
        elif experiment == "color_object":
            pair_results[(i, j)] = _eval_color_object(i, j, rng, **kw)
        else:
            raise ValueError(f"unknown experiment {experiment!r}")

    # ── Aggregate ──
    if experiment == "verb_color":
        verb_rates   = [r["verb_success"]  for r in pair_results.values()]
        color_rates  = [r["color_success"] for r in pair_results.values()]
        aggregate = {
            "mean_verb_success":  sum(verb_rates)  / len(verb_rates),
            "mean_color_success": sum(color_rates) / len(color_rates),
        }
    elif experiment == "verb_object":
        verb_rates  = [r["verb_success"]  for r in pair_results.values()]
        shape_rates = [r["shape_success"] for r in pair_results.values()]
        aggregate = {
            "mean_verb_success":  sum(verb_rates)  / len(verb_rates),
            "mean_shape_success": sum(shape_rates) / len(shape_rates),
        }
    else:  # color_object
        color_rates = [r["color_success"] for r in pair_results.values()]
        shape_rates = [r["shape_success"] for r in pair_results.values()]
        aggregate = {
            "mean_color_success": sum(color_rates) / len(color_rates),
            "mean_shape_success": sum(shape_rates) / len(shape_rates),
        }

    return {"pairs": pair_results, "aggregate": aggregate}


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def _print_results(experiment: str, results: dict) -> None:
    pairs = results["pairs"]
    agg   = results["aggregate"]

    print(f"\n{'='*64}")
    print(f"OOD Pairwise Evaluation  —  {experiment}")
    print(f"{'='*64}")

    print("\nPer-pair results:")
    for (i, j), r in pairs.items():
        verb_i = TRAINING_VERBS[i]
        if experiment == "verb_color":
            label = f"verb={verb_i}×color={TRAINING_COLORS[j]}"
            metrics = f"verb={r['verb_success']:.2f}  color={r['color_success']:.2f}"
        elif experiment == "verb_object":
            label = f"verb={verb_i}×shape={TRAINING_SHAPES[j]}"
            metrics = f"verb={r['verb_success']:.2f}  shape={r['shape_success']:.2f}"
        else:
            label = f"color={TRAINING_COLORS[i]}×shape={TRAINING_SHAPES[j]}"
            metrics = (
                f"color({TRAINING_COLORS[i]}/{TRAINING_SHAPES[i]})={r['color_success']:.2f}  "
                f"shape({TRAINING_COLORS[j]}/{TRAINING_SHAPES[j]})={r['shape_success']:.2f}"
            )
        print(f"  [{i},{j}] {label:<30s}  {metrics}")
        print(f"        instruction: {r['instruction']!r}")

    print(f"\nAggregate ({len(pairs)} pairs):")
    for k, v in agg.items():
        print(f"  {k}: {v:.3f}  ({v*100:.1f}%)")
    print()


def main() -> None:
    p = argparse.ArgumentParser(
        description="OOD pairwise evaluation for VerbObjectColor-v1 (all 30 off-diagonal pairs)."
    )
    p.add_argument(
        "--experiment",
        required=True,
        choices=("verb_color", "verb_object", "color_object"),
        help="Which two-factor experiment to evaluate.",
    )
    p.add_argument(
        "--num-traj",
        type=int,
        default=1,
        metavar="N",
        help="MP episodes per evaluation run (higher = smoother success rate; default 1).",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--record-dir",
        type=str,
        default=None,
        metavar="DIR",
        help="If set, save successful MP trajectories (.h5) under DIR/<env_id>/motionplanning/.",
    )
    p.add_argument("--sim-backend",    default="cpu", choices=["cpu", "gpu"])
    p.add_argument("--render-backend", default="cpu", choices=["cpu", "gpu"])
    p.add_argument(
        "--distractor-max",
        type=int,
        default=3,
        metavar="N",
        help="Max random distractors for verb_color/verb_object runs (default 3; ignored for color_object which uses exactly 1).",
    )
    p.add_argument("--task-difficulty", type=float, default=1.0)
    p.add_argument("--vis",   action="store_true", help="Show GUI.")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()

    results = run_ood_pairwise_eval(
        args.experiment,
        num_traj=args.num_traj,
        seed=args.seed,
        sim_backend=args.sim_backend,
        render_backend=args.render_backend,
        record_dir=args.record_dir,
        distractor_max=args.distractor_max,
        task_difficulty=args.task_difficulty,
        vis=args.vis,
        debug=args.debug,
    )
    _print_results(args.experiment, results)


if __name__ == "__main__":
    main()
