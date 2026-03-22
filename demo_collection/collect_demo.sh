#!/usr/bin/env bash
# Collect motion-planning demos for VerbObjectColor-v1 (8 verbs × 6 colors × 7 shapes: cube,sphere,cup,ring,car,pyramid,star).
# Adjust TASK_* and run from repo root:  bash demo_collection/collect_demo.sh
#
# Requires: conda env with ManiSkill, CPU render if GPU segfaults: --render-backend cpu -b cpu

set -euo pipefail
cd "$(dirname "$0")/.."

EXP_BASE="${EXP_BASE:-exp_data}"
RUN_NAME="${RUN_NAME:-verb_object_v1}"
RECORD_DIR="${EXP_BASE}/${RUN_NAME}/demos"
TRAJ_NAME="${TRAJ_NAME:-trajectory}"
N_EPISODES="${N_EPISODES:-20}"
OBJ_XY_RANGE="${OBJ_XY_RANGE:--0.1 0.1 -0.1 0.1}"
BACKEND="${BACKEND:-cpu}" # cpu | gpu

mkdir -p "${RECORD_DIR}"

# Example tasks (edit freely)
TASK1_VERB="${TASK1_VERB:-push}"
TASK1_COLOR="${TASK1_COLOR:-orange}"
TASK1_SHAPE="${TASK1_SHAPE:-ring}"

TASK2_VERB="${TASK2_VERB:-lift}"
TASK2_COLOR="${TASK2_COLOR:-blue}"
TASK2_SHAPE="${TASK2_SHAPE:-cube}"

TASK3_VERB="${TASK3_VERB:-rotate}"
TASK3_COLOR="${TASK3_COLOR:-black}"
TASK3_SHAPE="${TASK3_SHAPE:-sphere}"

echo "=== Motion planning -> ${RECORD_DIR} (VerbObjectColor-v1) ==="

python scripts/run_verb_color_shape_motion_planning.py \
  --verb "${TASK1_VERB}" --color "${TASK1_COLOR}" --shape "${TASK1_SHAPE}" \
  --traj-name "${TRAJ_NAME}_task1" --record-dir "${RECORD_DIR}" \
  --obj-xy-range ${OBJ_XY_RANGE} --only-count-success -n "${N_EPISODES}" \
  -b "${BACKEND}" --render-backend "${BACKEND}" --distractor-max 3

python scripts/run_verb_color_shape_motion_planning.py \
  --verb "${TASK2_VERB}" --color "${TASK2_COLOR}" --shape "${TASK2_SHAPE}" \
  --traj-name "${TRAJ_NAME}_task2" --record-dir "${RECORD_DIR}" \
  --obj-xy-range ${OBJ_XY_RANGE} --only-count-success -n "${N_EPISODES}" \
  -b "${BACKEND}" --render-backend "${BACKEND}" --distractor-max 3

python scripts/run_verb_color_shape_motion_planning.py \
  --verb "${TASK3_VERB}" --color "${TASK3_COLOR}" --shape "${TASK3_SHAPE}" \
  --traj-name "${TRAJ_NAME}_task3" --record-dir "${RECORD_DIR}" \
  --obj-xy-range ${OBJ_XY_RANGE} --only-count-success -n "${N_EPISODES}" \
  -b "${BACKEND}" --render-backend "${BACKEND}" --distractor-max 3

echo "Done. H5 under: ${RECORD_DIR}/VerbObjectColor-v1/motionplanning/"
