# VerbObjectColor-v1

Tabletop task: **verb × target shape × target color**, optional **distractor** objects. Env id: `VerbObjectColor-v1`.

## Counts (summary)

| 类别 | 数量 | 说明 |
|------|------|------|
| **动词 (verbs)** | **8** | `lift`, `push`, `pull`, `rotate`, `grasp`, `slide`, `nudge`, `touch` |
| **目标形状 (shapes)** | **7** | `cube`, `sphere`, `cup`, `ring`, `car`, `pyramid`, `star` |
| **颜色 (colors)** | **6** | `red`, `yellow`, `blue`, `orange`, `green`, `black`（`object_color_id` 0–5） |
| **每回合桌面刚体数** | **1 + k** | 1 个目标 + **k** 个干扰物，`k ∈ {0,1,2,3}`（由 `distractor_max` 与采样决定） |

**目标配置组合（无干扰物、仅形状×颜色×动词）:**  
8 × 7 × 6 = **336** 种（每种动词语义不同）。

**干扰物：** 每个干扰物独立从 7 形 × 6 色中采样，且避免与目标 **(shape, color)** 完全相同。

## Verbs（简要）

| Verb | 含义要点 |
|------|-----------|
| `lift` | 相对回合初始位置抬升 ≥ `pick_height_thresh`（默认 **0.08 m**，随 `task_difficulty` 缩放），且世界系 `z > lift_min_world_z`，机械臂近似静止。别名：`pick` / `pick_up` |
| `grasp` | 物体基本不离地、夹爪足够闭、双手指与物体有接触力。别名：`press` |
| `push` / `pull` | 桌面内沿 ±x 滑动超过阈值，侧向偏差小 |
| `nudge` | 较小推距的 `push` |
| `slide` | 主要沿 y 大位移，x 小 |
| `rotate` | 物体绕世界 z 的朝向变化 \|Δyaw\| **> 约 50°**（`rotate_eval_min_abs_delta_rad`，随 `task_difficulty` 缩放） |
| `touch` | TCP 接近 + 夹爪闭 + 手指接触（无桌面力要求） |

**Rotate：** 运动规划为 **小幅竖直抬起** 后 TCP **绕世界 z 轴 90°**；成功判定仍为物体 \|Δyaw\| **> 约 50°**（与 `lift` 的高 Δz 要求区分）。

## Shapes

| Shape | 来源 |
|-------|------|
| `cube` / `sphere` / `ring` / `pyramid` / `star` | 程序几何 |
| `cup` | 优先 `asset/cup.obj`，失败则程序杯 |
| `car` | `asset/car.obj`（需仓库 `asset/` 可加载） |

形状别名：`can` / `mug` / `cylinder` → `cup`。

## 常用脚本

- 采集 MP 轨迹：`demo_collection/collect_demo.sh`（调用 `scripts/run_verb_color_shape_motion_planning.py`）
- 网格测试 MP（需本机 mplib 可用）：`scripts/benchmark_verb_object_mp.py`

环境实现与阈值：`mani_skill/envs/tasks/tabletop/verb_object_color_env.py`  
运动规划：`mani_skill/examples/motionplanning/panda/solutions/verb_object_color.py`
