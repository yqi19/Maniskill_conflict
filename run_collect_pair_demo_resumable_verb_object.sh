#!/usr/bin/env bash
set -euo pipefail

# Resumable runner for verb×object(shape) pipeline (`collection_strategy/verb_object/collect_convert.sh`).
# Same layout as verb_color resumable, but under replay_data|original_data|huggingface_data/verb_object/.
#
# Note: There is no separate `verb_shape/` experiment in collection_strategy; verb_object covers
# Verb × Object (shape). For verb×color use `run_collect_pair_demo_resumable.sh`.
#
# Default PIPELINE_OUT can be the same as verb_color (paths differ by experiment name under <NUM_DEMOS>/).
PIPELINE_OUT="${PIPELINE_OUT:-/home/yu/ext_ssd/demo_gen}"
MAX_HOURS_PER_RUN="${MAX_HOURS_PER_RUN:-8}"

STRATEGIES=(ours random diagonal)
NUM_DEMOS_LIST=(200 500)

EXPERIMENT=verb_object
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SCRIPT_DIR}"

count_lines() {
  if [[ ! -f "$1" ]]; then
    echo 0
    return
  fi
  wc -l <"$1" 2>/dev/null | awk '{print $1}'
}

is_done_one() {
  local nd="$1"
  local strat="$2"

  local run_root="${PIPELINE_OUT}/${nd}"
  local stems="${run_root}/replay_data/${EXPERIMENT}/${strat}/selected_rgb_stems.txt"
  local task_map="${run_root}/replay_data/${EXPERIMENT}/${strat}/task_map.json"
  local hf_dir="${run_root}/huggingface_data/${EXPERIMENT}/${strat}"
  local mp_oversample="${MP_OVERSAMPLE_FACTOR:-1.15}"
  local mp_target
  mp_target="$(python3 - <<PY
import math
nd=${nd}
o=float(${mp_oversample})
print(max(nd, math.ceil(nd * o)))
PY
  )"

  if [[ ! -f "$stems" ]]; then
    return 1
  fi
  local nstems
  nstems="$(count_lines "$stems")"
  if [[ "$nstems" -lt "$nd" ]]; then
    return 1
  fi
  if [[ ! -s "$task_map" ]]; then
    return 1
  fi
  if [[ ! -d "$hf_dir" ]]; then
    return 1
  fi
  if [[ -z "$(ls -A "$hf_dir" 2>/dev/null)" ]]; then
    return 1
  fi

  local orig_dir="${run_root}/original_data/${EXPERIMENT}/${strat}"
  if [[ ! -d "$orig_dir" ]]; then
    return 1
  fi
  declare -A idxs=()
  while IFS= read -r -d '' h5; do
    local stem
    stem="$(basename "$h5" .h5)"
    [[ "$stem" == *_rgb ]] && continue
    if [[ "$stem" =~ ^${strat}_([0-9]+)_ ]]; then
      idxs["${BASH_REMATCH[1]}"]=1
    fi
  done < <(find "$orig_dir" -type f -name '*.h5' -print0 2>/dev/null)
  local raw_count="${#idxs[@]}"
  if [[ "$raw_count" -lt "$mp_target" ]]; then
    return 1
  fi

  return 0
}

run_one() {
  local nd="$1"
  local strat="$2"

  echo "=== Running segment (${EXPERIMENT}): NUM_DEMOS=${nd} STRATEGY=${strat} ==="

  export SIM_BACKEND=cpu
  export RENDER_BACKEND=cpu
  export MP_ONLY_COUNT_SUCCESS=1
  export MP_MAX_ATTEMPTS=3
  export MP_SAVE_VIDEO=0
  export SAVE_DUAL_MP4=0
  export REPLAY_SAVE_HUMAN_VIDEO=0

  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  export NUMEXPR_NUM_THREADS=1
  export VECLIB_MAXIMUM_THREADS=1
  export TORCH_NUM_THREADS=1
  export TOKENIZERS_PARALLELISM=false
  export PYTHONUNBUFFERED=1

  timeout "${MAX_HOURS_PER_RUN}h" bash -lc "
    set -euo pipefail
    CLEAN_RECORD=0 CLEAN_LEROBOT=0 SKIP_COLLECT=0 SKIP_REPLAY=0 SKIP_CONVERT=0 \
    PIPELINE_OUT='${PIPELINE_OUT}' STRATEGY='${strat}' FIXED_INDEX=0 NUM_DEMOS='${nd}' \
    '${REPO_ROOT}/collection_strategy/${EXPERIMENT}/collect_convert.sh'
  "
}

main() {
  for nd in "${NUM_DEMOS_LIST[@]}"; do
    for strat in "${STRATEGIES[@]}"; do
      if is_done_one "$nd" "$strat"; then
        echo "=== Skip (already done): ${EXPERIMENT} NUM_DEMOS=${nd} STRATEGY=${strat} ==="
        continue
      fi
      while true; do
        if is_done_one "$nd" "$strat"; then
          echo "=== Done after retry: ${EXPERIMENT} NUM_DEMOS=${nd} STRATEGY=${strat} ==="
          break
        fi
        set +e
        run_one "$nd" "$strat"
        rc=$?
        set -e
        if [[ "$rc" -eq 124 ]]; then
          echo "WARNING: segment timed out (rc=124). Will retry..."
        else
          echo "WARNING: segment failed (rc=${rc}). Will retry..."
        fi
        sleep 30
      done
    done
  done

  echo "All ${EXPERIMENT} segments checked."
}

main "$@"
