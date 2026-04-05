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

Three experiment groups sweep two **primary** factors at full training resolution (6 values each). The **third** factor is sampled uniformly from **n** allowed values: set **`--third-pool-size N`** on **`collect_pairwise`** / **`verb_color|verb_object|color_object/collect.py`**, or **`THIRD_POOL_SIZE`** when using **`collect_convert.sh`**. The pool is the first **N** entries of that experiment’s third-factor list (table order). **N = 1** fixes the third factor to the first entry only (no cross-episode variation along that axis). Default **N = 3** matches the rows below.

| Experiment folder | Primary factors | Third factor (n values) |
|-------------------|-----------------|---------------------------|
| `verb_color/` | verb × color | **shape**: `cube`, `sphere`, `cup` (first **n** of this list) |
| `verb_object/` | verb × shape | **color**: `red`, `yellow`, `blue` (ids 0–2; first **n**) |
| `color_object/` | color × shape | **verb**: `lift`, `grasp`, `push` (first **n**) |

### Strategies (same 6×6 logic as the grid figure)

When you call **`collect_pairwise` / `collect.py`**, **`--num-demos`** is the **target number of successful MP demos** written under `record-base` (failed episodes are discarded and replaced by a **new** task until that count is reached). The **third** factor is still drawn independently per episode (uniform over the first **`--third-pool-size`** entries; **`--third-pool-size 1`** → always the same level).

When you use **`*/collect_convert.sh`**, **`NUM_DEMOS`** is the **HF / replay** target; Step 1 passes **`MP_RUNS = max(NUM_DEMOS, NUM_DEMOS × MP_OVERSAMPLE)`** to **`--num-demos`** so motion planning collects that many **successful** raw trajectories (oversample for replay selection). Step 2b then takes the first **`NUM_DEMOS`** successful replays in sorted order into **`selected_rgb_stems.txt`**. If fewer than **`NUM_DEMOS`** replays succeed, the script **exits with an error** (increase **`MP_OVERSAMPLE`** or fix replay).

- **random:** At run start, pick an **11-pair subset** uniformly from the full **36 pairs** (seed-controlled). Then each **attempt** samples a primary pair uniformly from that chosen subset (with replacement).
- **diagonal** (11 pairs), **L** (11 pairs), **ours** (11 pairs): primary pairs are drawn from **repeated shuffled full passes** over the strategy’s discrete support until **`num_demos`** successes are collected (same support definitions as below; not a single fixed-length schedule).

- **diagonal:** main diagonal plus a small parallel diagonal: pairs `(i,i)` for `i=0..5` plus `(i,i+1)` for `i=0..4` (total 11 pairs).
- **L:** Unchanged: fix **the same** index on **both** axes (default `--fixed-index 0`): full row + full column in the 6×6 grid, corner deduped (11 pairs).
- **ours:** One “spoke” **union** the full diagonal (deduped, 11 pairs). `--fixed-index` selects **which level is held fixed** on the spoke; the **other** primary factor runs through all 6 values. This is **not** “fix verb”: for `verb_color` / `verb_object` the spoke fixes the **second** listed primary factor and **varies verb**:
  - `verb_color`: fix **`TRAINING_COLORS[fixed_index]`**, sweep all **6 verbs**; plus diagonal.
  - `verb_object`: fix **`TRAINING_SHAPES[fixed_index]`**, sweep all **6 verbs**; plus diagonal.
  - `color_object`: fix **`TRAINING_COLORS[fixed_index]`**, sweep all **6 shapes**; plus diagonal.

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

### End-to-end: collect → replay → LeRobot (Hugging Face–style dataset)

Shell scripts (run from **repo root** or `chmod +x` and run directly). Each script is **self-contained** (collect, replay, convert in one file) so you can open and edit the exact commands:

- `verb_color/collect_convert.sh`
- `verb_object/collect_convert.sh`
- `color_object/collect_convert.sh`

**Paths (required):** set `PIPELINE_OUT` (total base) as env or **first CLI arg** to `collect_convert.sh`. The script then uses **`PIPELINE_OUT/<NUM_DEMOS>/`** as the run root (folder name is the integer `NUM_DEMOS`, e.g. `200`). Under that run root:

| Subfolder | Contents |
|-----------|----------|
| `original_data/<experiment>/<strategy>/` | Motion-planning trajectories: `*/motionplanning/*.h5` under each env id (**VerbObjectColor-v1** and legacy **Push*Color-v1** / **Pull*Color-v1** when routing uses them), plus MP videos. |
| `replay_data/<experiment>/<strategy>/` | **Copies** of raw `.h5`/`.json` (mirrors env subdirs) + `*_rgb.h5`, `selected_rgb_stems.txt`, `task_map.json`. Optional mp4s: `SAVE_DUAL_MP4=1` (dual-camera from H5), `REPLAY_SAVE_HUMAN_VIDEO=1` (replay render), `MP_SAVE_VIDEO=1` (MP motionplanning videos). |
| `huggingface_data/<experiment>/<strategy>/` | LeRobot dataset for this segment only (`CLEAN_LEROBOT=1` removes this subtree, not other strategies). |

Example: `PIPELINE_OUT=/home/yu/ext_ssd/demo_gen` and `NUM_DEMOS=200` →  
`/home/yu/ext_ssd/demo_gen/200/original_data/verb_color/random/...` etc.

Replay writes next to the trajectory path; raw files stay under `original_data`, and the script **copies** every raw `.h5` + `.json` from **all** `*/motionplanning/` trees (not only `VerbObjectColor-v1`) into `replay_data` with the **same relative paths**, then replays each copy so `*_rgb.h5` land beside them (no symlinks — works on exFAT).

**Language / task labels:** replayed H5 stems keep the naming from `collect_pairwise` (`<strategy>_<idx>_<verb>_<color>_<shape>_rgb`). `build_pairwise_task_map.py` is invoked with **`--stems-file selected_rgb_stems.txt`** when that file exists so the JSON matches the **selected** episodes only (same order as the stems file).

**Python (copies under `collection_strategy/`, `demo_collection/` is untouched):**

- `build_pairwise_task_map.py` — writes JSON `stem → task` for all `*_rgb.h5` under the given `--demos-dir` (the `replay_data/...` subtree).
- `rgb_h5_to_dual_camera_mp4.py` — from each `*_rgb.h5`, writes `base_camera` / `hand_camera` streams as `_agent_view.mp4` and `_in_hand.mp4` (native H5 resolution, usually **256×256**).
- `convert_maniskill_to_lerobot.py` — same role as `demo_collection/convert_maniskill_to_lerobot.py`, plus `--task-map-file` and `--repo-id`. It only deletes **`--output-dir`**, not your demo H5s.

**Resolution vs `demo_collection/collect_convert_verb_color_1.sh`:** that script uses legacy Pick/Push Sphere envs whose **sensor** RGB is **256×256**, same as **VerbObjectColor-v1** (`base_camera` + Panda `hand_camera`). The **LeRobot** converter resizes frames to **256×256**. Optional **MP / replay `--save-video`** uses the human **render** camera, typically **512×512** — different from the two sensor mp4s above.

**Conda:** Step 3 activates `${LEROBOT_CONDA_ENV}` (default `openpi`). Install deps with `pip install -r demo_collection/requirements_lerobot_convert.txt` in that env.

**Environment variables (optional):**

| Variable | Default | Meaning |
|----------|---------|---------|
| `PIPELINE_OUT` | *(required)* | Base directory; actual run is **`PIPELINE_OUT/<NUM_DEMOS>/`** with `original_data`, `replay_data`, `huggingface_data` inside (or pass base as **first CLI arg**) |
| `STRATEGY` | `random` | `random` \| `diagonal` \| `L` \| `ours` |
| `NUM_DEMOS` | `36` | **`collect_convert.sh`:** HF/replay target; Step 1 uses `MP_RUNS` as `--num-demos` (successful MP files). **Direct `collect.py`:** set `--num-demos` = how many **successful** MP demos to collect. |
| `MP_OVERSAMPLE` | `1.15` | `collect_convert.sh`: `MP_RUNS = ceil(NUM_DEMOS × MP_OVERSAMPLE)` (at least `NUM_DEMOS`) is passed as `--num-demos` to collection |
| `MP_ONLY_COUNT_SUCCESS` | `1` | `1`: pass `--only-count-success` to pairwise collect (retry MP until each scheduled episode has `--num-traj` successes; default `num_traj=1`). `0`: `--no-only-count-success` (old behavior). |
| `MP_MAX_ATTEMPTS` | `3` | Max total MP attempts **per scheduled episode** when only-count-success is on (`--max-attempts`). If still fewer than `num_traj` successes, that episode is **skipped** (pairwise collect continues). `0` = unlimited attempts. |
| `PRUNE_UNSELECTED_RGB` | `0` | `1`: after replay selection, delete extra `*_rgb.h5` under `replay_data` that are not listed in `selected_rgb_stems.txt` |
| `SEED` | `0` | Collection seed |
| `FIXED_INDEX` | `0` | `L`: same index on both axes (row+column corner). `ours`: which color/shape row is fixed on the spoke (`verb_*` fixes color or shape, **not** verb; `color_object` fixes color). |
| `THIRD_POOL_SIZE` | `3` | `collect_convert.sh`: passed as **`--third-pool-size`** — third factor samples uniformly from the first **N** vocabulary entries (**1** = fixed to the first only). |
| `REPO_ID` | `maniskill_${experiment}_${strategy}_n${NUM_DEMOS}` | `--repo-id` |
| `CLEAN_LEROBOT` | `1` | `1` = remove `PIPELINE_OUT/<NUM_DEMOS>/huggingface_data/<experiment>/<strategy>/` + that segment’s `task_map.json` (`0` to keep / append) |
| `CLEAN_RECORD` | `1` | `1` = remove this run’s `original_data/<exp>/<strat>` and `replay_data/<exp>/<strat>`; auto `0` if `SKIP_COLLECT=1` |
| `CLEAN_RUN` | `0` | `1` = same as `CLEAN_LEROBOT=1` (redundant when defaults already clean LeRobot) |
| `SAVE_DUAL_MP4` | `0` | `1` = after replay, encode each `*_rgb.h5` → `<stem>_agent_view.mp4` + `<stem>_in_hand.mp4` |
| `MP_SAVE_VIDEO` | `0` | `1` = save motion-planning `.mp4` under `original_data/.../motionplanning/` (`--save-video` for `collect_pairwise`) |
| `DUAL_MP4_FPS` | `30` | FPS for those two mp4s |
| `REPLAY_SAVE_HUMAN_VIDEO` | `0` | `1` = `--save-video` during replay (human render ~512², separate from sensor mp4s) |
| `SKIP_COLLECT` / `SKIP_REPLAY` / `SKIP_CONVERT` | `0` | Skip pipeline steps |
| `REPLAY_ALLOW_FAILURE` | `0` | **Legacy / ignored in `collect_convert.sh` Step 2b:** selective replay always passes `--allow-failure` per trajectory until `NUM_DEMOS` successes. |
| `LEROBOT_CONDA_ENV` | `openpi` | Conda env for conversion |
| `OBJ_XY_RANGE` | `-0.1 0.1 -0.1 0.1` | Four floats for `collect_pairwise --obj-xy-range` |
| `SIM_BACKEND` / `RENDER_BACKEND` | `cpu` / `cpu` | Passed to collection (`gpu` for speed if supported) |

If **`SKIP_REPLAY=1`** but **`selected_rgb_stems.txt`** is missing, Step 3 falls back to scanning **all** `*_rgb.h5` under `replay_data` (legacy behavior; episode count may not equal **`NUM_DEMOS`**).

Example:

```bash
# 数据在 PIPELINE_OUT/<NUM_DEMOS>/ 下
PIPELINE_OUT=/home/yu/ext_ssd/demo_gen STRATEGY=random NUM_DEMOS=200 \
  ./collection_strategy/verb_color/collect_convert.sh
# → .../demo_gen/200/original_data/verb_color/random/...

STRATEGY=random NUM_DEMOS=48 SEED=1 CLEAN_LEROBOT=0 CLEAN_RECORD=0 \
  ./collection_strategy/verb_color/collect_convert.sh /home/yu/ext_ssd/runs/my_base
# → .../my_base/48/...

PIPELINE_OUT=/data/run_co STRATEGY=ours FIXED_INDEX=0 NUM_DEMOS=22 \
  ./collection_strategy/color_object/collect_convert.sh
# → .../run_co/22/...
```

---

**Note:** The in-repo `VerbObjectColor-v1` environment may register extra verbs/shapes (e.g. for legacy or extended demos). For **training data collection** discussed in this folder, use **only** the verb and shape lists above unless you explicitly expand the scope.

*When proposing collection strategies, align sampling / balancing / CLI defaults with this table unless a task explicitly extends it.*


## DEBUG:

python scripts/run_verb_color_shape_motion_planning.py   --verb rotate --color blue  --shape ring   
--obj-xy-range -0.08 0.08 -0.08 0.08 --distractor-max 3 --only-count-success -n 6