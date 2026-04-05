#!/usr/bin/env bash
# Color × Object (shape): collect → replay RGB H5 → LeRobot. All steps in this file (edit here).
#
# PIPELINE_OUT 为总根；数据在 PIPELINE_OUT/<NUM_DEMOS>/original_data|replay_data|huggingface_data/
#
# Example:
#   PIPELINE_OUT=/home/yu/ext_ssd/demo_gen STRATEGY=ours FIXED_INDEX=0 NUM_DEMOS=22 ./collection_strategy/color_object/collect_convert.sh
#   → .../demo_gen/22/...
#   ./collection_strategy/color_object/collect_convert.sh /data/run1
#
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)
cd "${REPO_ROOT}"

COLLECTION_EXPERIMENT=color_object

if [[ -n "${1:-}" && "${1}" != -* ]]; then
  PIPELINE_OUT="${1}"
  shift
fi
if [[ -z "${PIPELINE_OUT:-}" ]]; then
  echo "错误：必须指定总根 PIPELINE_OUT；会在 PIPELINE_OUT/<NUM_DEMOS>/ 下创建 original_data、replay_data、huggingface_data" >&2
  echo "  用法: PIPELINE_OUT=/path/to/base $0   或   $0 /path/to/base" >&2
  exit 1
fi
mkdir -p "${PIPELINE_OUT}"
PIPELINE_OUT=$(cd "${PIPELINE_OUT}" && pwd)

: "${STRATEGY:=random}"
: "${NUM_DEMOS:=36}"
: "${SEED:=0}"
: "${FIXED_INDEX:=0}"
: "${CLEAN_RUN:=0}"
: "${CLEAN_LEROBOT:=1}"
: "${CLEAN_RECORD:=1}"
: "${SAVE_DUAL_MP4:=0}"
: "${MP_SAVE_VIDEO:=0}"
: "${DUAL_MP4_FPS:=30}"
: "${REPLAY_SAVE_HUMAN_VIDEO:=0}"
: "${SKIP_COLLECT:=0}"
: "${SKIP_REPLAY:=0}"
: "${SKIP_CONVERT:=0}"
: "${REPLAY_ALLOW_FAILURE:=0}"
: "${LEROBOT_CONDA_ENV:=openpi}"
: "${SIM_BACKEND:=cpu}"
: "${RENDER_BACKEND:=cpu}"
: "${OBJ_XY_RANGE:=-0.1 0.1 -0.1 0.1}"
: "${MP_OVERSAMPLE:=1.15}"
: "${PRUNE_UNSELECTED_RGB:=0}"
: "${MP_ONLY_COUNT_SUCCESS:=1}"
: "${MP_MAX_ATTEMPTS:=3}"
: "${THIRD_POOL_SIZE:=3}"

MP_RUNS=$(NUM_DEMOS="${NUM_DEMOS}" MP_OVERSAMPLE="${MP_OVERSAMPLE}" python3 - <<'PY'
import math
import os
n = int(os.environ["NUM_DEMOS"])
o = float(os.environ["MP_OVERSAMPLE"])
print(max(n, math.ceil(n * o)))
PY
)

if [[ "${SKIP_COLLECT}" == "1" ]]; then
  CLEAN_RECORD=0
fi

RUN_ROOT="${PIPELINE_OUT}/${NUM_DEMOS}"
mkdir -p "${RUN_ROOT}"
RUN_ROOT=$(cd "${RUN_ROOT}" && pwd)

RECORD_BASE_ORIGINAL="${RUN_ROOT}/original_data"
SEGMENT="${COLLECTION_EXPERIMENT}/${STRATEGY}"
ORIGINAL_DATA_ROOT="${RECORD_BASE_ORIGINAL}/${SEGMENT}"
REPLAY_DATA_ROOT="${RUN_ROOT}/replay_data/${SEGMENT}"
HUGGINGFACE_DATA_ROOT="${RUN_ROOT}/huggingface_data/${SEGMENT}"

RUN_STAMP="${COLLECTION_EXPERIMENT}_${STRATEGY}"
REPO_ID="${REPO_ID:-maniskill_${RUN_STAMP}_n${NUM_DEMOS}}"
TASK_MAP_JSON="${REPLAY_DATA_ROOT}/task_map.json"
SELECTED_STEMS_FILE="${REPLAY_DATA_ROOT}/selected_rgb_stems.txt"
LEROBOT_MAX_EPISODES="${LEROBOT_MAX_EPISODES:-}"

echo "=== Pairwise pipeline (${COLLECTION_EXPERIMENT}) ==="
echo "  PIPELINE_OUT(base)=${PIPELINE_OUT}"
echo "  RUN_ROOT=${RUN_ROOT}  (NUM_DEMOS=${NUM_DEMOS})"
echo "  target HF episodes=${NUM_DEMOS}  MP collect runs=${MP_RUNS}  (MP_OVERSAMPLE=${MP_OVERSAMPLE})  MP_ONLY_COUNT_SUCCESS=${MP_ONLY_COUNT_SUCCESS}  MP_MAX_ATTEMPTS=${MP_MAX_ATTEMPTS}  THIRD_POOL_SIZE=${THIRD_POOL_SIZE}  MP_SAVE_VIDEO=${MP_SAVE_VIDEO}  SAVE_DUAL_MP4=${SAVE_DUAL_MP4}"
echo "  strategy=${STRATEGY}"
echo "  original_data -> ${ORIGINAL_DATA_ROOT}"
echo "  replay_data   -> ${REPLAY_DATA_ROOT}"
echo "  huggingface_data -> ${HUGGINGFACE_DATA_ROOT}"

if [[ "${CLEAN_RUN}" == "1" ]]; then
  CLEAN_LEROBOT=1
fi
if [[ "${CLEAN_LEROBOT}" == "1" ]]; then
  echo "=== Cleaning huggingface_data + task_map + selected_rgb_stems ==="
  rm -rf "${HUGGINGFACE_DATA_ROOT}"
  rm -f "${TASK_MAP_JSON}" "${SELECTED_STEMS_FILE}"
fi
if [[ "${CLEAN_RECORD}" == "1" ]]; then
  echo "=== Cleaning this run under original_data + replay_data ==="
  rm -rf "${ORIGINAL_DATA_ROOT}" "${REPLAY_DATA_ROOT}"
fi

if [[ "${SKIP_COLLECT}" != "1" ]]; then
  echo "=== Step 1: collect_pairwise -> ${ORIGINAL_DATA_ROOT} ==="
  MP_OCS_ARGS=()
  if [[ "${MP_ONLY_COUNT_SUCCESS}" == "1" ]]; then
    MP_OCS_ARGS=(--only-count-success)
  else
    MP_OCS_ARGS=(--no-only-count-success)
  fi
  MP_VID_ARGS=()
  if [[ "${MP_SAVE_VIDEO}" == "1" ]]; then
    MP_VID_ARGS=(--save-video)
  fi
  # shellcheck disable=SC2086
  python "${REPO_ROOT}/collection_strategy/${COLLECTION_EXPERIMENT}/collect.py" \
    --strategy "${STRATEGY}" \
    --num-demos "${MP_RUNS}" \
    --seed "${SEED}" \
    --fixed-index "${FIXED_INDEX}" \
    --record-base "${RECORD_BASE_ORIGINAL}" \
    --sim-backend "${SIM_BACKEND}" \
    --render-backend "${RENDER_BACKEND}" \
    --obj-xy-range ${OBJ_XY_RANGE} \
    --max-attempts "${MP_MAX_ATTEMPTS}" \
    --third-pool-size "${THIRD_POOL_SIZE}" \
    "${MP_OCS_ARGS[@]}" \
    "${MP_VID_ARGS[@]}"
else
  echo "=== Step 1: skipped (SKIP_COLLECT=1) ==="
fi

N_RAW_MP=$(find "${ORIGINAL_DATA_ROOT}" -type f -name '*.h5' ! -name '*_rgb.h5' 2>/dev/null | wc -l)
if [[ "${N_RAW_MP}" -eq 0 ]]; then
  echo "No raw MP .h5 under ${ORIGINAL_DATA_ROOT}" >&2
  exit 1
fi

if [[ "${SKIP_REPLAY}" != "1" ]]; then
  echo "=== Step 2a: copy raw h5 + json (all env */motionplanning) -> replay_data ==="
  while IFS= read -r -d '' h5; do
    base=$(basename "${h5}" .h5)
    if [[ "${base}" == *_rgb ]]; then
      continue
    fi
    rel="${h5#"${ORIGINAL_DATA_ROOT}/"}"
    dest_dir="${REPLAY_DATA_ROOT}/$(dirname "${rel}")"
    mkdir -p "${dest_dir}"
    cp -f "${h5}" "${dest_dir}/${base}.h5"
    json_src="$(dirname "${h5}")/${base}.json"
    if [[ -f "${json_src}" ]]; then
      cp -f "${json_src}" "${dest_dir}/${base}.json"
    fi
  done < <(find "${ORIGINAL_DATA_ROOT}" -type f -name '*.h5' ! -name '*_rgb.h5' -print0 2>/dev/null)

  echo "=== Step 2b: replay -> first ${NUM_DEMOS} successful *_rgb.h5 -> ${SELECTED_STEMS_FILE} ==="
  mkdir -p "${REPLAY_DATA_ROOT}"
  : > "${SELECTED_STEMS_FILE}"
  REPLAY_EXTRA=(--allow-failure)
  if [[ "${REPLAY_SAVE_HUMAN_VIDEO}" == "1" ]]; then
    REPLAY_EXTRA+=(--save-video)
  fi
  SUCCESS_COUNT=0
  while IFS= read -r -d '' h5; do
    if [[ "${SUCCESS_COUNT}" -ge "${NUM_DEMOS}" ]]; then
      break
    fi
    base=$(basename "${h5}" .h5)
    if [[ "${base}" == *_rgb ]]; then
      continue
    fi
    d=$(dirname "${h5}")
    out_rgb="${d}/${base}_rgb.h5"
    if [[ -f "${out_rgb}" ]]; then
      echo "  count existing rgb: ${out_rgb}"
      echo "$(basename "${out_rgb}" .h5)" >> "${SELECTED_STEMS_FILE}"
      SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
      continue
    fi
    echo "  replay ${base}.h5"
    set +e
    python -m mani_skill.trajectory.replay_trajectory \
      --traj-path "${h5}" \
      --save-traj \
      --save-traj-name "${base}_rgb" \
      --obs-mode rgb \
      "${REPLAY_EXTRA[@]}"
    rp=$?
    set -e
    if [[ ! -f "${out_rgb}" ]]; then
      echo "  no rgb output (exit ${rp}): ${out_rgb}" >&2
      continue
    fi
    echo "$(basename "${out_rgb}" .h5)" >> "${SELECTED_STEMS_FILE}"
    SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
  done < <(find "${REPLAY_DATA_ROOT}" -type f -name '*.h5' ! -name '*_rgb.h5' -print0 2>/dev/null | LC_ALL=C sort -z)

  if [[ "${SUCCESS_COUNT}" -lt "${NUM_DEMOS}" ]]; then
    echo "错误：需要 ${NUM_DEMOS} 条成功的 *_rgb.h5，当前仅 ${SUCCESS_COUNT} 条（可增大 MP_OVERSAMPLE）" >&2
    exit 1
  fi

  if [[ "${PRUNE_UNSELECTED_RGB}" == "1" ]]; then
    echo "=== Step 2b-prune: remove *_rgb.h5 not in selected_rgb_stems.txt ==="
    while IFS= read -r -d '' rgb; do
      stem=$(basename "${rgb}" .h5)
      if ! grep -qxF "${stem}" "${SELECTED_STEMS_FILE}"; then
        echo "  rm unselected ${rgb}"
        rm -f "${rgb}"
      fi
    done < <(find "${REPLAY_DATA_ROOT}" -type f -name '*_rgb.h5' -print0 2>/dev/null)
  fi
else
  echo "=== Step 2: skipped (SKIP_REPLAY=1) ==="
fi

mkdir -p "${REPLAY_DATA_ROOT}"

if [[ "${SAVE_DUAL_MP4}" == "1" ]]; then
  echo "=== Step 2c: *_rgb.h5 -> agent_view + in_hand mp4 ==="
  DUAL_ARGS=(--motion-dir "${REPLAY_DATA_ROOT}" --fps "${DUAL_MP4_FPS}")
  if [[ -f "${SELECTED_STEMS_FILE}" ]] && [[ -s "${SELECTED_STEMS_FILE}" ]]; then
    DUAL_ARGS+=(--stems-file "${SELECTED_STEMS_FILE}")
  fi
  python "${REPO_ROOT}/collection_strategy/rgb_h5_to_dual_camera_mp4.py" "${DUAL_ARGS[@]}"
fi

if [[ "${SKIP_CONVERT}" != "1" ]]; then
  echo "=== Step 3a: build task_map.json -> ${TASK_MAP_JSON} ==="
  mkdir -p "${REPLAY_DATA_ROOT}"
  MAP_EXTRA=()
  if [[ -f "${SELECTED_STEMS_FILE}" ]] && [[ -s "${SELECTED_STEMS_FILE}" ]]; then
    MAP_EXTRA=(--stems-file "${SELECTED_STEMS_FILE}")
  fi
  python "${REPO_ROOT}/collection_strategy/build_pairwise_task_map.py" \
    --demos-dir "${REPLAY_DATA_ROOT}" \
    --output "${TASK_MAP_JSON}" \
    "${MAP_EXTRA[@]}"

  echo "=== Step 3b: convert to LeRobot -> ${HUGGINGFACE_DATA_ROOT} ==="
  mkdir -p "${HUGGINGFACE_DATA_ROOT}"
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${LEROBOT_CONDA_ENV}"

  MAX_ARGS=()
  if [[ -n "${LEROBOT_MAX_EPISODES:-}" ]]; then
    MAX_ARGS=(--max-episodes "${LEROBOT_MAX_EPISODES}")
  fi

  python "${REPO_ROOT}/collection_strategy/convert_maniskill_to_lerobot.py" \
    --demos-dir "${REPLAY_DATA_ROOT}" \
    --task-map-file "${TASK_MAP_JSON}" \
    --repo-id "${REPO_ID}" \
    --output-dir "${HUGGINGFACE_DATA_ROOT}" \
    "${MAX_ARGS[@]}"
else
  echo "=== Step 3: skipped (SKIP_CONVERT=1) ==="
fi

echo "Done. RUN_ROOT=${RUN_ROOT}"
echo "  original_data=${ORIGINAL_DATA_ROOT}"
echo "  replay_data=${REPLAY_DATA_ROOT}"
echo "  huggingface_data=${HUGGINGFACE_DATA_ROOT}"
