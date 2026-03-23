#!/usr/bin/env python3
"""
Collect VerbObjectColor-v1 demos for pairwise comparison (random / diagonal / L / ours).

Run from repo root::

    python collection_strategy/collect_pairwise.py --experiment verb_color --strategy ours

Demos go under ``--record-base`` (default ``/home/yu/ext_ssd/demo_gen``) in
``<experiment>/<strategy>/``. ``--num-demos`` is how many **successful** MP trajectories to keep;
failed MP (after ``--max-attempts``) triggers a new task until the count is reached.

Defaults ``--sim-backend cpu`` and ``--render-backend cpu`` for stable collection
(VerbObjectColor lift / ``hide_visual`` on GPU sim); set ``gpu`` for speed if your setup supports it.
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


def _random_primary_pair(rng: random.Random, experiment: Experiment) -> tuple:
    """I.i.d. uniform on each primary factor (full 6×6 product, independent draws)."""
    if experiment == "verb_color":
        return (rng.choice(TRAINING_VERBS), rng.choice(TRAINING_COLORS))
    if experiment == "verb_object":
        return (rng.choice(TRAINING_VERBS), rng.choice(TRAINING_SHAPES))
    if experiment == "color_object":
        return (rng.choice(TRAINING_COLORS), rng.choice(TRAINING_SHAPES))
    raise ValueError(experiment)


def _infinite_shuffled_primary_pairs(
    base_pairs: list[tuple],
    rng: random.Random,
):
    """Yield primary pairs forever: repeated full passes, each pass a fresh shuffle."""
    b = base_pairs
    if not b:
        raise ValueError("empty pair support")
    while True:
        cyc = list(b)
        rng.shuffle(cyc)
        yield from cyc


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
        help="For L (0–5): row/column anchor on both axes. For ours (0–5): verb_color/verb_object "
        "fix the second factor (color or shape) and sweep verbs; color_object fix color and sweep shapes.",
    )
    p.add_argument(
        "--num-demos",
        type=int,
        default=36,
        help="Target number of successful MP demos on disk. Each failure is followed by a new task until "
        "this many successes. random: i.i.d. primary pair per attempt. "
        "diagonal/L/ours: primary pairs drawn from infinite shuffled passes over the strategy support. "
        "collect_convert.sh sets this to MP_RUNS (oversample); replay/HF target is NUM_DEMOS.",
    )
    p.add_argument(
        "--num-traj",
        type=int,
        default=1,
        help="Per scheduled episode: number of successful MP trajectories to record (when --only-count-success, "
        "the inner loop retries until this many successes; default 1).",
    )
    p.add_argument(
        "--only-count-success",
        dest="only_count_success",
        action="store_true",
        help="Retry motion planning until num_traj successes per episode (failed solves are not counted).",
    )
    p.add_argument(
        "--no-only-count-success",
        dest="only_count_success",
        action="store_false",
        help="Count failed MP attempts as completed episodes (not recommended).",
    )
    p.set_defaults(only_count_success=True)
    p.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        metavar="N",
        help="With only-count-success: max total MP attempts per scheduled episode; on exhaustion skip that episode (0 = unlimited).",
    )
    p.add_argument(
        "--sim-backend",
        type=str,
        default="cpu",
        help="Simulation backend (default cpu; use gpu for speed if supported).",
    )
    p.add_argument(
        "--render-backend",
        type=str,
        default="cpu",
        help="Render backend (default cpu; use gpu for speed if supported).",
    )
    p.add_argument("--save-video", action="store_true", default=True)
    p.add_argument("--no-save-video", action="store_false", dest="save_video")
    p.add_argument("--vis", action="store_true")
    p.add_argument("--debug", action="store_true")
    p.add_argument(
        "--obj-xy-range",
        type=float,
        nargs=4,
        metavar=("XMIN", "XMAX", "YMIN", "YMAX"),
        default=None,
        help="Sample object xy each episode from [xmin,xmax]×[ymin,ymax] (passed to motion planning).",
    )
    args = p.parse_args()

    experiment: Experiment = args.experiment  # type: ignore[assignment]
    strategy: Strategy = args.strategy  # type: ignore[assignment]
    rng = random.Random(args.seed)

    record_dir = Path(args.record_base) / experiment / strategy
    record_dir.mkdir(parents=True, exist_ok=True)

    distractor_max = 3
    num_distractors = 3
    obj_xy_range = None
    if args.obj_xy_range is not None:
        x0, x1, y0, y1 = args.obj_xy_range
        obj_xy_range = ((float(x0), float(x1)), (float(y0), float(y1)))

    n = max(1, args.num_demos)
    success_count = 0
    attempt_id = 0

    if strategy == "random":
        while success_count < n:
            pair = _random_primary_pair(rng, experiment)
            verb, color, shape = _materialize_full(experiment, pair, rng)
            traj_name = f"{strategy}_{success_count:04d}_{verb}_{color}_{shape}"
            out = run_verb_color_shape_motion_planning(
                verb,
                color,
                shape,
                num_traj=args.num_traj,
                only_count_success=args.only_count_success,
                max_attempts=(None if args.max_attempts <= 0 else args.max_attempts),
                seed_start=args.seed + attempt_id,
                sim_backend=args.sim_backend,
                render_backend=args.render_backend,
                save_video=args.save_video,
                vis=args.vis,
                record_dir=str(record_dir),
                debug=args.debug,
                distractor_max=distractor_max,
                num_distractors=num_distractors,
                traj_name=traj_name,
                obj_xy_range=obj_xy_range,
            )
            attempt_id += 1
            if out is None:
                print(
                    f"WARNING: MP failed for attempt {attempt_id} ({traj_name}); trying new task.",
                    file=sys.stderr,
                )
            else:
                success_count += 1
    else:
        base_pairs = _get_structured_pairs(experiment, strategy, args.fixed_index)
        pair_iter = _infinite_shuffled_primary_pairs(base_pairs, rng)
        while success_count < n:
            pair = next(pair_iter)
            verb, color, shape = _materialize_full(experiment, pair, rng)
            traj_name = f"{strategy}_{success_count:04d}_{verb}_{color}_{shape}"
            out = run_verb_color_shape_motion_planning(
                verb,
                color,
                shape,
                num_traj=args.num_traj,
                only_count_success=args.only_count_success,
                max_attempts=(None if args.max_attempts <= 0 else args.max_attempts),
                seed_start=args.seed + attempt_id,
                sim_backend=args.sim_backend,
                render_backend=args.render_backend,
                save_video=args.save_video,
                vis=args.vis,
                record_dir=str(record_dir),
                debug=args.debug,
                distractor_max=distractor_max,
                num_distractors=num_distractors,
                traj_name=traj_name,
                obj_xy_range=obj_xy_range,
            )
            attempt_id += 1
            if out is None:
                print(
                    f"WARNING: MP failed for attempt {attempt_id} ({traj_name}); trying new task.",
                    file=sys.stderr,
                )
            else:
                success_count += 1


if __name__ == "__main__":
    main()
