# Data collection — training setting

This document fixes the **VerbObjectColor-style** vocabulary used when planning **data collection strategies** for this project. Treat it as the canonical reference for what “verbs”, “objects”, and “colors” mean in collection discussions.

## Verbs (动作)

| Verb | Meaning |
|------|---------|
| `lift` | 抬起；aliases: `pick`, `pick_up`, `pickup` |
| `grasp` | 原地抓持；alias: `press` |
| `push` | 沿 +x 推 |
| `pull` | 沿 −x 拉 |
| `rotate` | 绕世界 z 的朝向变化达标 |
| `slide` | 主要沿 y 滑动 |

## Object shapes (名词)

| Shape | Notes |
|-------|--------|
| `cube` | 方块 |
| `sphere` | 球 |
| `cup` | 杯（优先 `cup.obj`，否则程序化杯） |
| `car` | 车（`car.obj`） |
| `pyramid` | 四棱锥 |
| `star` | 星形棱柱 |

## Colors (`object_color_id`)

| ID | Name (EN) | 说明 |
|----|-----------|------|
| 0 | red | 红 |
| 1 | yellow | 黄 |
| 2 | blue | 蓝 |
| 3 | orange | 橙 |
| 4 | green | 绿 |
| 5 | black | 黑（略偏灰便于渲染） |

## Distractors (干扰物)

- **Maximum 3** distractor objects per episode (when the env supports distractors).
- For pairwise collection scripts, each episode requests **exactly 3** distractors via `reset(..., options={"num_distractors": 3})`.

---

## Pairwise comparison experiments (6×6 grids)

Three experiment groups sweep two **primary** factors at full training resolution (6 values each). The **third** factor is sampled uniformly from **three** allowed values only (passed through the env each episode).

| Experiment folder | Primary factors | Third factor (3 values) |
|-------------------|-----------------|---------------------------|
| `verb_color/` | verb × color | **shape**: `cube`, `sphere`, `cup` |
| `verb_object/` | verb × shape | **color**: `red`, `yellow`, `blue` (ids 0–2) |
| `color_object/` | color × shape | **verb**: `lift`, `grasp`, `push` |

### Strategies (same 6×6 logic as the grid figure)

- **random:** Uniform random primary pair; third factor uniform over its 3 values. Use `--num-demos` (default 36).
- **diagonal:** The six pairs `(i,i)` for `i=0..5` — matched indices on the two ordered lists (no repeated verb index or color/shape index across pairs).
- **L:** Fix one index on both axes (default `--fixed-index 0`): full row + full column, corner deduped (11 pairs for 6×6).
- **ours:** One “spoke” **union** the full diagonal (deduped). For `verb_color` / `verb_object`, fix the first factor (verb) at `--fixed-index` and sweep the second. For `color_object`, fix **shape** at `--fixed-index` and sweep **colors**, plus diagonal.

### Code layout

- Shared implementation: `collection_strategy/collect_pairwise.py` (also runnable as `python -m collection_strategy.collect_pairwise`).
- Per-group launchers (repo root as cwd): `verb_color/collect.py`, `verb_object/collect.py`, `color_object/collect.py`.
- Default output root: **`/home/yu/ext_ssd/demo_gen/<experiment>/<strategy>/`**.

Example (from repo root):

```bash
python -m collection_strategy.collect_pairwise --experiment verb_color --strategy ours
```

```bash
python collection_strategy/verb_color/collect.py --strategy random --num-demos 48 --seed 1
```

---

**Note:** The in-repo `VerbObjectColor-v1` environment may register extra verbs/shapes (e.g. for legacy or extended demos). For **training data collection** discussed in this folder, use **only** the verb and shape lists above unless you explicitly expand the scope.

*When proposing collection strategies, align sampling / balancing / CLI defaults with this table unless a task explicitly extends it.*
