#!/usr/bin/env bash
# Verb × Color: collect → replay RGB H5 → LeRobot. All steps in this file (edit here).
#
# 必须指定 PIPELINE_OUT（总根目录）。会先建子目录 **NUM_DEMOS**（数字名，如 200），再在其下与 original/replay 同构：
#   <PIPELINE_OUT>/<NUM_DEMOS>/original_data/<experiment>/<strategy>/   MP 原始轨迹
#   <PIPELINE_OUT>/<NUM_DEMOS>/replay_data/<experiment>/<strategy>/     *_rgb.h5、task_map.json（mp4 默认不写，见 SAVE_DUAL_MP4 …）
#   <PIPELINE_OUT>/<NUM_DEMOS>/huggingface_data/<experiment>/<strategy>/  LeRobot 输出（不同 strategy 互不覆盖）
#
# Example:
#   PIPELINE_OUT=/home/yu/ext_ssd/demo_gen STRATEGY=random NUM_DEMOS=200 ./collection_strategy/verb_color/collect_convert.sh
#   → 数据在 .../demo_gen/200/original_data/verb_color/random/...
#   ./collection_strategy/verb_color/collect_convert.sh /data/run1
#   → 配合 NUM_DEMOS=48 则 .../run1/48/...
#
set -euo pipefail

# SCRIPT_DIR  本脚本所在目录（如 …/collection_strategy/verb_color）
# REPO_ROOT   ManiSkill 仓库根；后面所有 python 路径都相对这里
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)
cd "${REPO_ROOT}"

# 本文件只跑 verb×color  pairwise；另两个实验有各自副本脚本
COLLECTION_EXPERIMENT=verb_color

# 第一个参数可作为 PIPELINE_OUT（也可用环境变量 PIPELINE_OUT）
if [[ -n "${1:-}" && "${1}" != -* ]]; then
  PIPELINE_OUT="${1}"
  shift
fi
if [[ -z "${PIPELINE_OUT:-}" ]]; then
  echo "错误：必须指定总根目录 PIPELINE_OUT；脚本会在 PIPELINE_OUT/<NUM_DEMOS>/ 下再建 original_data、replay_data、huggingface_data" >&2
  echo "  用法: PIPELINE_OUT=/path/to/base $0" >&2
  echo "    或: $0 /path/to/base" >&2
  exit 1
fi
mkdir -p "${PIPELINE_OUT}"
PIPELINE_OUT=$(cd "${PIPELINE_OUT}" && pwd)

# =============================================================================
# 环境变量（运行前可 export VAR=value 覆盖下面默认值）
# =============================================================================
# STRATEGY
#   主因子采样策略：random | diagonal | L | ours（含义见 collection_strategy/README.md）
#
# NUM_DEMOS
#   **最终**要进 HuggingFace / task_map 的成功条数（replay 按排序取前 NUM_DEMOS 条成功的 *_rgb.h5）。
#
# MP_OVERSAMPLE（默认 1.15）
#   Step 1 实际 MP 条数 MP_RUNS = ceil(NUM_DEMOS * MP_OVERSAMPLE)（且至少 NUM_DEMOS），用于多采一些 raw，replay 再筛到 NUM_DEMOS。
#
# MP_ONLY_COUNT_SUCCESS（默认 1）
#   1：collect_pairwise 传 --only-count-success，每条计划内的 episode 在 MP 里失败会重试直到成功（见 run_verb_color_shape_motion_planning）。
#   0：--no-only-count-success（失败也算一条，不推荐）。
#
# MP_MAX_ATTEMPTS（默认 3）
#   与 only-count-success 配合：每条 episode 最多尝试多少次 MP（仍达不到 num_traj 次成功则跳过该条、继续下一条）。0 表示不限制次数。
#
# PRUNE_UNSELECTED_RGB（默认 0）
#   1：在 Step 2b 之后删掉 replay_data 里未入选 selected_rgb_stems.txt 的额外 *_rgb.h5（省磁盘）
#
# SEED
#   随机种子：影响 random 策略、结构化策略每轮 shuffle、以及第三维（object/color/verb）抽样
#
# FIXED_INDEX
#   L：同一索引同时锚定 verb 行与 color 列（见 README）。
#   ours：固定「第几个 color」（0–5），沿 spoke 扫 6 个 verb，再并上 diagonal（不是固定 verb）。
#
# CLEAN_LEROBOT（默认 1）
#   1：删 PIPELINE_OUT/<NUM_DEMOS>/huggingface_data/ 与 replay_data 下本段的 task_map.json
# CLEAN_RECORD（默认 1）
#   1：删本 run 的 original_data/<exp>/<strat> 与 replay_data/<exp>/<strat>（与下面 huggingface 一起 = 每次完整跑前清空这三块）
#   SKIP_COLLECT=1 时会自动改为不删 original/replay（保留已有 MP 供 replay）
# CLEAN_RUN
#   兼容旧变量：设为 1 时等价于 **仅** CLEAN_LEROBOT=1（默认已是 1，一般不必设）
#
# SAVE_DUAL_MP4
#   默认 0：不写双相机 mp4；设为 1 才对 *_rgb.h5 生成 _agent_view.mp4 与 _in_hand.mp4
#
# MP_SAVE_VIDEO
#   默认 0：MP 收集不写 motionplanning/*.mp4；1 时传 --save-video 给 collect_pairwise
# DUAL_MP4_FPS
#   双相机 mp4 帧率，默认 30
# REPLAY_SAVE_HUMAN_VIDEO
#   设为 1：replay 时加 --save-video（人类视角 mp4，约 512×512）
#
# REPLAY_ALLOW_FAILURE
#   在「按条数截断」的 Step 2b 中固定对每条 replay 使用 --allow-failure，直到凑满 NUM_DEMOS 条成功；
#   此变量对截断逻辑无影响（与旧版「replay 全部 raw」不同）。
#
# 分辨率说明（与 demo_collection/collect_convert_verb_color_1.sh）：
#   Legacy Sphere 任务与 VerbObjectColor-v1 的传感器 RGB 多为 **256×256**；LeRobot convert 也 resize 到 **256×256**。
#   MP / replay 的 save-video 人类视角多为 **512×512**。
#
# SKIP_COLLECT / SKIP_REPLAY / SKIP_CONVERT
# REPLAY_ALLOW_FAILURE / LEROBOT_CONDA_ENV / SIM_BACKEND / RENDER_BACKEND / OBJ_XY_RANGE
#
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

# -----------------------------------------------------------------------------
# 目录布局（三者同构，避免不同 STRATEGY 互相覆盖）：
#   PIPELINE_OUT/<NUM_DEMOS>/{original_data,replay_data,huggingface_data}/<experiment>/<strategy>/
# -----------------------------------------------------------------------------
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
echo "  RUN_ROOT=${RUN_ROOT}  (子目录名 = NUM_DEMOS=${NUM_DEMOS})"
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

# -----------------------------------------------------------------------------
# Step 1: MP 收集 -> original_data/<exp>/<strategy>/.../motionplanning/*.h5
# -----------------------------------------------------------------------------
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
  echo "No raw MP .h5 under ${ORIGINAL_DATA_ROOT} (expected */motionplanning/*.h5)" >&2
  exit 1
fi

# -----------------------------------------------------------------------------
# Step 2: 复制 original 下**所有** env（VerbObjectColor-v1、Push*Color-v1 等）的 raw .h5+.json
# 到 replay_data 的**相同相对路径**，再逐条 replay（之前只扫 VerbObjectColor-v1，会丢掉 legacy 的 2 条）
# -----------------------------------------------------------------------------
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

  echo "=== Step 2b: replay -> first ${NUM_DEMOS} successful *_rgb.h5 (sorted raw paths) -> ${SELECTED_STEMS_FILE} ==="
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
    echo "错误：需要 ${NUM_DEMOS} 条成功的 *_rgb.h5，当前仅 ${SUCCESS_COUNT} 条（可增大 MP_OVERSAMPLE 或检查 MP 轨迹）" >&2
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

# -----------------------------------------------------------------------------
# Step 2c: *_rgb.h5 -> agent_view / in_hand mp4（递归 replay_data）
# -----------------------------------------------------------------------------
if [[ "${SAVE_DUAL_MP4}" == "1" ]]; then
  echo "=== Step 2c: *_rgb.h5 -> agent_view + in_hand mp4 ==="
  DUAL_ARGS=(--motion-dir "${REPLAY_DATA_ROOT}" --fps "${DUAL_MP4_FPS}")
  if [[ -f "${SELECTED_STEMS_FILE}" ]] && [[ -s "${SELECTED_STEMS_FILE}" ]]; then
    DUAL_ARGS+=(--stems-file "${SELECTED_STEMS_FILE}")
  fi
  python "${REPO_ROOT}/collection_strategy/rgb_h5_to_dual_camera_mp4.py" "${DUAL_ARGS[@]}"
fi

# -----------------------------------------------------------------------------
# Step 3a–b: task_map + LeRobot -> huggingface_data/
# -----------------------------------------------------------------------------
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
