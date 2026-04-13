# Conflict Experiment — Evaluation Guide

## Overview

The **conflict experiment** tests whether a trained policy generalises compositionally to OOD (out-of-distribution) combinations of factors, or whether it falls back to the training-time binding.

Three two-factor experiments are supported:

| Experiment     | Factor 1 (row) | Factor 2 (col) | Third factor (fixed) |
|----------------|---------------|---------------|----------------------|
| `verb_color`   | verb (0–5)    | color (0–5)   | shape from pool      |
| `verb_object`  | verb (0–5)    | shape (0–5)   | color from pool      |
| `color_object` | color (0–5)   | shape (0–5)   | verb from pool       |

**Training diagonal** (k = 0…5):

| k | verb    | color  | shape   |
|---|---------|--------|---------|
| 0 | lift    | red    | cube    |
| 1 | grasp   | yellow | sphere  |
| 2 | push    | blue   | cup     |
| 3 | pull    | orange | car     |
| 4 | rotate  | green  | pyramid |
| 5 | slide   | black  | star    |

OOD evaluation covers all **30 off-diagonal pairs** (i, j) with i ≠ j.

---

## Success metrics

### verb_color / verb_object (1 run per pair)

Env is configured with `verb = TRAINING_VERBS[i]`; the target object carries the j-th color (verb_color) or j-th shape (verb_object).

OOD instruction: generated from the *actual* OOD combination, e.g. `"Grasp the red cube."` for `(i=1, j=0)`.

The env's `ood_dual_eval` mechanism fires `compute_ood_dual_success()` at every `evaluate()` call, giving two success bits on **the same object in the same episode**:

| Metric | Definition | Meaning |
|--------|-----------|---------|
| `verb_success` | `success_first_axis` — TRAINING_VERBS[i] criteria | Did the policy follow the instruction verb? |
| `color_success` / `shape_success` | `success_second_axis` — TRAINING_VERBS[j] criteria | Does the final state also satisfy the verb that was *co-trained* with that color/shape? |

**Concrete example** — `verb_color` pair `(i=1, j=0)`:
- verb_i = **grasp**, color_j = **red**, shape from pool (e.g. cube)
- Instruction: `"Grasp the red cube."`
- `verb_success`:  robot grasped the red cube  (follows instruction)
- `color_success`: final state satisfies **lift** criteria  (red was trained with lift)

### color_object (2 runs per pair)

The scene never contains the OOD object (e.g. "red sphere"). Instead:

- The **colour-matched training object** `(color_i, shape_i)` is one actor.
- The **shape-matched training object** `(color_j, shape_j)` is the other actor (distractor in each run).

Both runs share the same verb (sampled from the THIRD pool) and the **same OOD instruction label**.

| Run | `target` | `distractor slot-0` | Metric |
|-----|---------|---------------------|--------|
| 1 (color) | `(color_i, shape_i)` | `(color_j, shape_j)` | `color_success` — robot acted on color-matched obj |
| 2 (shape) | `(color_j, shape_j)` | `(color_i, shape_i)` | `shape_success` — robot acted on shape-matched obj |

**Concrete example** — `color_object` pair `(i=0, j=1)`:
- color_i/shape_i = **red/cube**, color_j/shape_j = **yellow/sphere**, verb from pool (e.g. lift)
- Instruction: `"Lift the red sphere."`  ← neither object in the scene
- Run 1 (color): scene has red_cube (target) + yellow_sphere (distractor) → was red_cube lifted?
- Run 2 (shape): scene has yellow_sphere (target) + red_cube (distractor) → was yellow_sphere lifted?

---

## Data collection (ManiSkill_conflict)

Motion-planning baselines for all 30 OOD pairs are collected with:

```bash
python scripts/run_ood_pairwise_eval.py --experiment verb_color
python scripts/run_ood_pairwise_eval.py --experiment verb_object
python scripts/run_ood_pairwise_eval.py --experiment color_object --num-traj 5
```

Options:

| Flag | Default | Description |
|------|---------|-------------|
| `--experiment` | required | `verb_color` / `verb_object` / `color_object` |
| `--num-traj` | 1 | MP episodes per evaluation run |
| `--seed` | 0 | RNG seed for third-factor sampling |
| `--record-dir` | None | If set, save successful `.h5` trajectories here |
| `--sim-backend` | cpu | `cpu` or `gpu` |
| `--distractor-max` | 3 | Max random distractors for verb_color/verb_object |
| `--task-difficulty` | 1.0 | Success threshold scaling |

Output per pair:
- `verb_success` / `color_success` / `shape_success` rates
- Aggregate mean across all 30 pairs printed at the end

---

## Policy evaluation (openpi)

Use `examples/maniskill_conflict/` (mirrors `examples/maniskill/`).

### Single pair

```bash
# verb_color OOD pair (grasp, red) — 1 run
python examples/maniskill_conflict/main.py \
    --experiment verb_color --pair-i 1 --pair-j 0 \
    --num-episodes 20

# color_object OOD pair (red, sphere) — run once per type
python examples/maniskill_conflict/main.py \
    --experiment color_object --pair-i 0 --pair-j 1 --run-type color \
    --num-episodes 20
python examples/maniskill_conflict/main.py \
    --experiment color_object --pair-i 0 --pair-j 1 --run-type shape \
    --num-episodes 20
```

Output (verb_color / verb_object):
```
Verb success rate:   16 / 20 (80.0%)
color_success rate:   4 / 20 (20.0%)
```

Output (color_object, run_type=color):
```
Success rate (color_success): 15 / 20 (75.0%)
```

### Full 30-pair sweep

```bash
python examples/maniskill_conflict/batch_infer.py \
    --experiment verb_color \
    --num-episodes 20 \
    --experiment-name my_model_v1
```

This spawns subprocesses for each pair and writes:
- `summary.csv` with per-pair metrics
- Per-pair `success_rate.txt` and `result.json`
- MP4 videos under `video/`

---

## Implementation details

### Environment parameters for OOD evaluation

**verb_color / verb_object:**
```python
gym.make(
    "VerbObjectColor-v1",
    verb=TRAINING_VERBS[i],
    object_shape=shape,          # sampled from THIRD pool
    object_color_id=COLOR_TO_ID[TRAINING_COLORS[j]],
    distractor_max=3,
    ood_dual_eval={
        "verb_row": TRAINING_VERBS[i],
        "verb_col": TRAINING_VERBS[j],
        "layout": "single_target",
        "metric_mode": "verb",
    },
)
```

**color_object Run 1 (color_success):**
```python
gym.make(
    "VerbObjectColor-v1",
    verb=third_verb,
    object_shape=TRAINING_SHAPES[i],        # colour-matched object
    object_color_id=COLOR_TO_ID[TRAINING_COLORS[i]],
    distractor_max=3,
    distractor_specs=[(TRAINING_SHAPES[j], COLOR_TO_ID[TRAINING_COLORS[j]]), None, None],
)
env.reset(options={"num_distractors": 1})  # forces exactly 1 distractor (the other training obj)
```

### Key env methods

| Method | Purpose |
|--------|---------|
| `compute_success_for_verb_on_actor(verb, actor, ...)` | Evaluate any verb's success criteria on any actor |
| `compute_ood_dual_success(verb_row, verb_col, layout, metric_mode)` | Two success bits in one call |
| `evaluate()` → `info["success_first_axis"]`, `info["success_second_axis"]` | Automatically populated when `ood_dual_eval` is set |

### Key files

| File | Purpose |
|------|---------|
| `scripts/run_ood_pairwise_eval.py` | MP-based OOD eval for all 30 pairs |
| `mani_skill/envs/tasks/tabletop/verb_object_color_env.py` | Env with dual-eval support |
| `collection_strategy/lib/pairwise_strategies.py` | `off_diagonal_index_pairs()` |
| `collection_strategy/lib/training_vocab.py` | Factor vocabularies & THIRD pools |
| `examples/maniskill_conflict/main.py` | Policy rollout for a single OOD pair |
| `examples/maniskill_conflict/batch_infer.py` | Batch sweep over all 30 pairs |
