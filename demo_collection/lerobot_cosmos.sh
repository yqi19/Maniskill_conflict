#!/usr/bin/env bash
# Convert LeRobot datasets under data_gen to LIBERO-Cosmos-style HDF5 + T5 embeddings.
# Does not modify lerobot_dataset/ or any existing scripts.
#
# Usage:
#   export DATAGEN_ROOT=/path/to/data_gen   # parent of 0316_verb_color folders
#   bash demo_collection/lerobot_cosmos.sh
#
# Default DATAGEN_ROOT: parent directory of ManiSkill (../data_gen from repo root).

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANISKILL_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DATAGEN="${DATAGEN_ROOT:-$MANISKILL_ROOT/../data_gen}"
PY="${PYTHON:-python3}"

for NAME in 0316_verb_color 0316_verb_color_1; do
  D="$DATAGEN/$NAME"
  LR="$D/lerobot_dataset"
  if [[ ! -d "$LR" ]]; then
    echo "[skip] missing lerobot_dataset: $LR"
    continue
  fi
  echo "========== $NAME =========="
  "$PY" "$SCRIPT_DIR/convert_lerobot_cosmos.py" \
    --lerobot-root "$LR" \
    --output-root "$D" \
    --format libero_cosmos \
    --suite-name "$NAME"

  SUITE_DIR="$D/cosmos_dataset/success_only/$NAME"
  "$PY" "$SCRIPT_DIR/build_cosmos_t5_embeddings.py" \
    --success-only-dir "$SUITE_DIR"
done

echo "Done. Outputs:"
echo "  <data_gen>/<name>/cosmos_dataset/success_only/<name>/*_demo.hdf5"
echo "  <data_gen>/<name>/cosmos_dataset/success_only/<name>/t5_embeddings.pkl"
