#!/usr/bin/env bash
# 一键脚本：先收集 ManiSkill demos（collect_demo），再转换成 LeRobot 数据集（convert_demo）。
# 相当于依次运行：
#   1) collect_demo.sh
#   2) convert_demo.sh
#
# 可在这里统一改一些「全局参数」，例如：
#   - N_EPISODES_PICK / N_EPISODES_PULL：每个任务的 motion planning 轨迹数量
#   - TRAJ_NAME_PICK / TRAJ_NAME_PULL：run_verb_color_shape_motion_planning 的 --traj-name
#   - REPLAY_TRAJ_PICK / REPLAY_TRAJ_PULL：replay_trajectory 时读取的原始 H5 路径
#   - SAVE_TRAJ_NAME_PICK / SAVE_TRAJ_NAME_PULL：replay_trajectory 的 --save-traj-name（也就是 H5 stem）
#   - OUTPUT_DIR：LeRobot 数据集输出目录
#   - TASK_MAP：写入 HF / LeRobot 数据集的 task label（键为 SAVE_TRAJ_NAME_*）

set -e
cd "$(dirname "$0")/.."

############################
# 可调参数（两步脚本共用）
############################

# 每个任务 motion planning 的成功 episode 数
N_EPISODES_PICK=100
N_EPISODES_PULL=100

# motion planning 生成的 base 轨迹文件名（不带后缀）
TRAJ_NAME_1=trajectory
TRAJ_NAME_2=trajectory

# replay_trajectory 读取的轨迹 H5 路径
REPLAY_TRAJ_PICK="demos/PickCubeColor-v1/motionplanning/${TRAJ_NAME_1}.h5"
REPLAY_TRAJ_PULL="demos/PullCubeColor-v1/motionplanning/${TRAJ_NAME_2}.h5"

# replay_trajectory 输出的带 RGB 的 H5 名称（也用作 TASK_MAP 的键）
SAVE_TRAJ_NAME_PICK=pick_cube_blue_rgb
SAVE_TRAJ_NAME_PULL=pull_cube_red_rgb

# LeRobot 数据集输出目录
OUTPUT_DIR=./lerobot_dataset

# 写入 HF / LeRobot 数据集的 task label
# 键为 H5 文件名 stem（即 --save-traj-name），值为人类可读的任务描述
TASK_MAP=$(printf '{"%s":"%s","%s":"%s"}' \
  "${SAVE_TRAJ_NAME_PICK}" "Pick blue cube" \
  "${SAVE_TRAJ_NAME_PULL}" "Pull red cube")

echo "=== Step 1: collect ManiSkill demos (pick / pull) ==="

python scripts/run_verb_color_shape_motion_planning.py \
  --verb pick --color blue --shape cube --traj-name "${TRAJ_NAME_1}" \
  --obj-xy-range -0.1 0.1 -0.1 0.1 --only-count-success -n "${N_EPISODES_PICK}"

python scripts/run_verb_color_shape_motion_planning.py \
  --verb pull --color red --shape cube --traj-name "${TRAJ_NAME_2}" \
  --obj-xy-range -0.1 0.1 -0.1 0.1 --only-count-success -n "${N_EPISODES_PULL}"

echo "=== Step 2: replay trajectories to RGB H5 ==="

python -m mani_skill.trajectory.replay_trajectory \
  --traj-path "${REPLAY_TRAJ_PICK}" \
  --save-traj \
  --save-traj-name "${SAVE_TRAJ_NAME_PICK}" \
  --obs-mode rgb

python -m mani_skill.trajectory.replay_trajectory \
  --traj-path "${REPLAY_TRAJ_PULL}" \
  --save-traj \
  --save-traj-name "${SAVE_TRAJ_NAME_PULL}" \
  --obs-mode rgb

echo "=== Step 3: convert to LeRobot dataset ==="

python demo_collection/convert_maniskill_to_lerobot.py \
  --output-dir "${OUTPUT_DIR}" \
  --task-map "${TASK_MAP}"

echo "All done. LeRobot dataset saved to: ${OUTPUT_DIR}"

