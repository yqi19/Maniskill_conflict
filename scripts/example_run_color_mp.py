#!/usr/bin/env python3
# motion planning scripts for rendering demos
"""
示例：调用 run_color_motion_planning 对 6 个 Color 任务做 motion planning。
"""
import sys
import os

# 将 ManiSkill 根目录加入 path，使 from scripts.xxx 可用（需在 repo 根目录执行）
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_MANISKILL_ROOT = os.path.dirname(_SCRIPT_DIR)
if _MANISKILL_ROOT not in sys.path:
    sys.path.insert(0, _MANISKILL_ROOT)

# 参数说明：task, object_type, color, obj_xy, obj_xy_range, seed 等
from scripts.run_color_motion_planning import run_color_motion_planning

# ---------------------------------------------------------------------------
# 示例 1：固定物体位置 obj_xy=[x, y]，跑 3 条轨迹
# obj_xy 是物体中心的初始 (x, y) 坐标，单位米。x 朝前（夹爪方向），y 朝左。
# 使用 obj_xy 时，每条轨迹的物体都在同一位置。
# ---------------------------------------------------------------------------
# run_color_motion_planning(
#     task="push",
#     object_type="cube",
#     color=0,  # 红色
#     obj_xy=[0.05, 0.0],  # 固定初始位置：x=0.05m, y=0m
#     num_traj=3,
#     save_video=True,
# )

# ---------------------------------------------------------------------------
# 示例 2：在 XY 范围内采样 obj_xy_range=((x_min, x_max), (y_min, y_max))
# x 和 y 各是一个范围，物体在范围内随机采样。
# 例如 x ∈ [-0.1, 0.1], y ∈ [-0.1, 0.1] 对应默认 workspace。

# 计算一下(x,y)的极限是多少
# (x,y)的极限是 x_min = -0.1,  x_max = 0.1
# y_min = -0.22, y_max = 0.22
# ---------------------------------------------------------------------------

# 生成 50 个成功的 demo 为止（失败的会重试，不计数）
# in-distribution and out-of-distribution of SPATIAL evaluation of sphere-based motion planning
run_color_motion_planning(
    task="pull",
    object_type="sphere",
    color=1,
    obj_xy_range=((-0.1, 0.1), (0, 0.15)),  # x范围, y范围
    num_traj=50,
    only_count_success=True,  # 只保存成功的，直到 50 个
    save_video=True,
)

# in-distribution and out-of-distribution COLOR evaluation of sphere-based motion planning
run_color_motion_planning(
    task="pull",
    object_type="sphere",
    color=2,
    obj_xy_range=((-0.1, 0.1), (0, 0.15)),
    num_traj=50,
    only_count_success=True,
    save_video=True,
)

# in-distribution and out-of-distribution ACTION evaluation of sphere-based motion planning
run_color_motion_planning(
    task="pick",
    object_type="sphere",
    color=1,
    obj_xy_range=((-0.1, 0.1), (0, 0.15)),
    num_traj=50,
    only_count_success=True,
    save_video=True,
)


# ---------------------------------------------------------------------------
# 示例 3：不传 obj_xy / obj_xy_range，用 seed 随机（env 默认采样）
# ---------------------------------------------------------------------------
# run_color_motion_planning(
#     task="pick",
#     object_type="cube",
#     color=2,
#     num_traj=2,
#     seed_start=42,
#     save_video=True,
# )
