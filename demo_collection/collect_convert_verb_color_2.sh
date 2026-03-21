#!/usr/bin/env bash
# 收集 motion planning 轨迹 → replay 成 RGB H5 → 转 LeRobot，全部输出到 exp_data/<RUN_NAME>/ 下。
# 批量跑不同 run 时只需复制本脚本并修改下面变量即可。

set -e
cd "$(dirname "$0")/.."

# =============================================================================
# 实验与输出路径（所有 demo 与 lerobot 数据集都放在 exp_data 下）
# =============================================================================

# conda activate maniskill39
EXP_BASE=exp_data
RUN_NAME=verb_color_2
RECORD_DIR=${EXP_BASE}/${RUN_NAME}/demos
OUTPUT_DIR=${EXP_BASE}/${RUN_NAME}/lerobot_dataset

# =============================================================================
# Motion planning：轨迹文件名与数量（多收 10 条作 buffer，replay 后取 100 条进 LeRobot）
# =============================================================================
TRAJ_NAME=trajectory
N_EPISODES=110
LEROBOT_MAX_EPISODES=100
OBJ_XY_RANGE="-0.1 0.1 -0.1 0.1"

# =============================================================================
# 任务 1：pick up blue cube（100 条）
# =============================================================================
TASK1_VERB=pick
TASK1_COLOR=blue
TASK1_SHAPE=cube
ENV_ID_1=PickCubeColor-v1
SAVE_TRAJ_NAME_1=pick_cube_blue_rgb
TASK_LABEL_1="Pick up blue cube"

# =============================================================================
# 任务 2：pull red sphere（100 条）
# =============================================================================
TASK2_VERB=pull
TASK2_COLOR=red
TASK2_SHAPE=sphere
ENV_ID_2=PullSphereColor-v1
SAVE_TRAJ_NAME_2=pull_sphere_red_rgb
TASK_LABEL_2="Pull red sphere"

# =============================================================================
# 任务 3：push yellow ring（100 条）
# =============================================================================
TASK3_VERB=push
TASK3_COLOR=yellow
TASK3_SHAPE=ring
ENV_ID_3=PushRingColor-v1
SAVE_TRAJ_NAME_3=push_ring_yellow_rgb
TASK_LABEL_3="Push yellow ring"

# =============================================================================
# LeRobot 转换：task-map 的 key 为各 H5 的 filename stem（即 SAVE_TRAJ_NAME_*）
# =============================================================================
TASK_MAP=$(printf '{"%s":"%s","%s":"%s","%s":"%s"}' \
  "${SAVE_TRAJ_NAME_1}" "${TASK_LABEL_1}" \
  "${SAVE_TRAJ_NAME_2}" "${TASK_LABEL_2}" \
  "${SAVE_TRAJ_NAME_3}" "${TASK_LABEL_3}")

# # -----------------------------------------------------------------------------
# # 跑前清理：删除本次 run 的输出目录，保证每次从头生成
# # -----------------------------------------------------------------------------
# RUN_OUTPUT=${EXP_BASE}/${RUN_NAME}
# if [[ -d "${RUN_OUTPUT}" ]]; then
#   echo "=== Cleaning ${RUN_OUTPUT} ==="
#   rm -rf "${RUN_OUTPUT}"
# fi

# # -----------------------------------------------------------------------------
# # Step 1: Motion planning（写入 RECORD_DIR/<env_id>/motionplanning/<TRAJ_NAME>.h5）
# # -----------------------------------------------------------------------------
# echo "=== Step 1: Motion planning -> ${RECORD_DIR} ==="
# python scripts/run_verb_color_shape_motion_planning.py \
#   --verb "${TASK1_VERB}" --color "${TASK1_COLOR}" --shape "${TASK1_SHAPE}" \
#   --traj-name "${TRAJ_NAME}" --record-dir "${RECORD_DIR}" \
#   --obj-xy-range ${OBJ_XY_RANGE} --only-count-success -n "${N_EPISODES}"

# python scripts/run_verb_color_shape_motion_planning.py \
#   --verb "${TASK2_VERB}" --color "${TASK2_COLOR}" --shape "${TASK2_SHAPE}" \
#   --traj-name "${TRAJ_NAME}" --record-dir "${RECORD_DIR}" \
#   --obj-xy-range ${OBJ_XY_RANGE} --only-count-success -n "${N_EPISODES}"

# python scripts/run_verb_color_shape_motion_planning.py \
#   --verb "${TASK3_VERB}" --color "${TASK3_COLOR}" --shape "${TASK3_SHAPE}" \
#   --traj-name "${TRAJ_NAME}" --record-dir "${RECORD_DIR}" \
#   --obj-xy-range ${OBJ_XY_RANGE} --only-count-success -n "${N_EPISODES}"

# # -----------------------------------------------------------------------------
# # Step 2: Replay 成带 RGB 的 H5（输出到同目录，文件名 SAVE_TRAJ_NAME_*）
# # -----------------------------------------------------------------------------
# echo "=== Step 2: Replay -> RGB H5 in ${RECORD_DIR} ==="
# python -m mani_skill.trajectory.replay_trajectory \
#   --traj-path "${RECORD_DIR}/${ENV_ID_1}/motionplanning/${TRAJ_NAME}.h5" \
#   --save-traj --save-traj-name "${SAVE_TRAJ_NAME_1}" --obs-mode rgb

# python -m mani_skill.trajectory.replay_trajectory \
#   --traj-path "${RECORD_DIR}/${ENV_ID_2}/motionplanning/${TRAJ_NAME}.h5" \
#   --save-traj --save-traj-name "${SAVE_TRAJ_NAME_2}" --obs-mode rgb

# python -m mani_skill.trajectory.replay_trajectory \
#   --traj-path "${RECORD_DIR}/${ENV_ID_3}/motionplanning/${TRAJ_NAME}.h5" \
#   --save-traj --save-traj-name "${SAVE_TRAJ_NAME_3}" --obs-mode rgb

# -----------------------------------------------------------------------------
# # Step 3: 转 LeRobot 数据集（从 RECORD_DIR 扫描 H5，输出到 OUTPUT_DIR）
# -----------------------------------------------------------------------------

# conda activate openpi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate openpi

echo "=== Step 3: Convert to LeRobot -> ${OUTPUT_DIR}, max ${LEROBOT_MAX_EPISODES} episodes per task ==="
python demo_collection/convert_maniskill_to_lerobot.py \
  --demos-dir "${RECORD_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --task-map "${TASK_MAP}" \
  --max-episodes "${LEROBOT_MAX_EPISODES}"

echo "Done. Demos: ${RECORD_DIR}  LeRobot: ${OUTPUT_DIR}"

