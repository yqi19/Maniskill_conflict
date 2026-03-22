#!/usr/bin/env python3
"""
Collect VerbObjectColor-v1 demos for pairwise comparison (random / diagonal / L / ours).

Run from repo root::

    python collection_strategy/collect_pairwise.py --experiment verb_color --strategy ours

Demos go under ``--record-base`` (default ``/home/yu/ext_ssd/demo_gen``) in
``<experiment>/<strategy>/``.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from collection_strategy.lib.pairwise_strategies import (
    Experiment,
    Strategy,
    pairs_L,
    pairs_ours,
    pairs_diagonal,
)
from collection_strategy.lib.training_vocab import (
    THIRD_COLORS_FOR_VERB_OBJECT,
    THIRD_OBJECTS_FOR_VERB_COLOR,
    THIRD_VERBS_FOR_COLOR_OBJECT,
    TRAINING_COLORS,
    TRAINING_SHAPES,
    TRAINING_VERBS,
)
from scripts.run_verb_color_shape_motion_planning import run_verb_color_shape_motion_planning


def _materialize_full(
    experiment: Experiment,
    pair: tuple,
    rng: random.Random,
) -> tuple[str, str, str]:
    """Return (verb, color, shape) for env; third factor sampled from its 3-value pool."""
    if experiment == "verb_color":
        v, c = pair
        s = rng.choice(THIRD_OBJECTS_FOR_VERB_COLOR)
        return v, c, s
    if experiment == "verb_object":
        v, sh = pair
        c = rng.choice(THIRD_COLORS_FOR_VERB_OBJECT)
        return v, c, sh
    if experiment == "color_object":
        c, sh = pair
        v = rng.choice(THIRD_VERBS_FOR_COLOR_OBJECT)
        return v, c, sh
    raise ValueError(experiment)


def _random_pair(rng: random.Random, experiment: Experiment) -> tuple:
    if experiment == "verb_color":
        return (rng.choice(TRAINING_VERBS), rng.choice(TRAINING_COLORS))
    if experiment == "verb_object":
        return (rng.choice(TRAINING_VERBS), rng.choice(TRAINING_SHAPES))
    if experiment == "color_object":
        return (rng.choice(TRAINING_COLORS), rng.choice(TRAINING_SHAPES))
    raise ValueError(experiment)


def _get_structured_pairs(
    experiment: Experiment,
    strategy: Strategy,
    fixed_index: int,
) -> list[tuple]:
    if strategy == "diagonal":
        return pairs_diagonal(experiment)
    if strategy == "L":
        return pairs_L(experiment, fixed_index)
    if strategy == "ours":
        return pairs_ours(experiment, fixed_index)
    raise ValueError(strategy)


def main() -> None:
    p = argparse.ArgumentParser(description="Pairwise VerbObjectColor demo collection")
    p.add_argument(
        "--experiment",
        type=str,
        required=True,
        choices=("verb_color", "verb_object", "color_object"),
    )
    p.add_argument(
        "--strategy",
        type=str,
        required=True,
        choices=("random", "diagonal", "L", "ours"),
    )
    p.add_argument(
        "--record-base",
        type=str,
        default="/home/yu/ext_ssd/demo_gen",
        help="Root directory; demos go to <record-base>/<experiment>/<strategy>/",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--fixed-index",
        type=int,
        default=0,
        help="For L and ours: which index (0–5) to fix the swept row/column on.",
    )
    p.add_argument(
        "--num-demos",
        type=int,
        default=36,
        help="For random only: how many (verb,color) or equivalent pairs to sample.",
    )
    p.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Trajectories per structured pair (diagonal / L / ours).",
    )
    p.add_argument("--num-traj", type=int, default=1, help="Passed to motion planning loop.")
    p.add_argument("--sim-backend", type=str, default="cpu")
    p.add_argument("--render-backend", type=str, default="cpu")
    p.add_argument("--save-video", action="store_true", default=True)
    p.add_argument("--no-save-video", action="store_false", dest="save_video")
    p.add_argument("--vis", action="store_true")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()

    experiment: Experiment = args.experiment  # type: ignore[assignment]
    strategy: Strategy = args.strategy  # type: ignore[assignment]
    rng = random.Random(args.seed)

    record_dir = Path(args.record_base) / experiment / strategy
    record_dir.mkdir(parents=True, exist_ok=True)

    distractor_max = 3
    num_distractors = 3

    demo_idx = 0

    if strategy == "random":
        n = max(1, args.num_demos)
        for _ in range(n):
            pair = _random_pair(rng, experiment)
            verb, color, shape = _materialize_full(experiment, pair, rng)
            traj_name = f"{strategy}_{demo_idx:04d}_{verb}_{color}_{shape}"
            run_verb_color_shape_motion_planning(
                verb,
                color,
                shape,
                num_traj=args.num_traj,
                seed_start=args.seed + demo_idx,
                sim_backend=args.sim_backend,
                render_backend=args.render_backend,
                save_video=args.save_video,
                vis=args.vis,
                record_dir=str(record_dir),
                debug=args.debug,
                distractor_max=distractor_max,
                num_distractors=num_distractors,
                traj_name=traj_name,
            )
            demo_idx += 1
    else:
        pairs = _get_structured_pairs(experiment, strategy, args.fixed_index)
        repeats = max(1, args.repeats)
        for pair in pairs:
            for r in range(repeats):
                verb, color, shape = _materialize_full(experiment, pair, rng)
                traj_name = f"{strategy}_{demo_idx:04d}_{verb}_{color}_{shape}_r{r}"
                run_verb_color_shape_motion_planning(
                    verb,
                    color,
                    shape,
                    num_traj=args.num_traj,
                    seed_start=args.seed + demo_idx,
                    sim_backend=args.sim_backend,
                    render_backend=args.render_backend,
                    save_video=args.save_video,
                    vis=args.vis,
                    record_dir=str(record_dir),
                    debug=args.debug,
                    distractor_max=distractor_max,
                    num_distractors=num_distractors,
                    traj_name=traj_name,
                )
                demo_idx += 1


if __name__ == "__main__":
    main()
