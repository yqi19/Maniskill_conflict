#!/usr/bin/env bash
# 使用 collect_demo.sh 生成的 H5 转成 LeRobot 数据集。
# 依赖：先运行 collect_demo.sh，得到
#   demos/PickCubeColor-v1/motionplanning/pick_cube_blue_rgb.h5
#   demos/PullCubeColor-v1/motionplanning/pull_cube_red_rgb.h5
# task label 与 convert_maniskill_to_lerobot.py 里的 TASK_LABEL_FOR_HF_DATASET 一致；
# 若改 task 名，请同时改该 Python 文件中的 TASK_LABEL_FOR_HF_DATASET。

set -e
cd "$(dirname "$0")/.."

OUTPUT_DIR=./lerobot_dataset
# 与 TASK_LABEL_FOR_HF_DATASET 保持一致；键为 H5 文件名 stem（即 collect_demo.sh 的 --save-traj-name）
TASK_MAP='{"pick_cube_blue_rgb":"Pick up blue cube","pull_cube_red_rgb":"Pull red cube"}'

python demo_collection/convert_maniskill_to_lerobot.py \
  --output-dir "$OUTPUT_DIR" \
  --task-map "$TASK_MAP"
