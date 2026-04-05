#!/usr/bin/env bash
set -euo pipefail

# --------- * -------- * ---------
# verb color 200 demos

# ours
PIPELINE_OUT=/home/yu/ext_ssd/demo_gen STRATEGY=ours FIXED_INDEX=0 NUM_DEMOS=200 ./collection_strategy/verb_color/collect_convert.sh

# random
PIPELINE_OUT=/home/yu/ext_ssd/demo_gen STRATEGY=random FIXED_INDEX=0 NUM_DEMOS=200 ./collection_strategy/verb_color/collect_convert.sh

# diagonal
PIPELINE_OUT=/home/yu/ext_ssd/demo_gen STRATEGY=diagonal FIXED_INDEX=0 NUM_DEMOS=200 ./collection_strategy/verb_color/collect_convert.sh

# verb_color 500 demos

PIPELINE_OUT=/home/yu/ext_ssd/demo_gen STRATEGY=diagonal FIXED_INDEX=0 NUM_DEMOS=200 THIRD_POOL_SIZE=1 \
  ./collection_strategy/verb_color/collect_convert.sh

CLEAN_RECORD=0 CLEAN_LEROBOT=0 SKIP_COLLECT=0 SKIP_REPLAY=0 SKIP_CONVERT=0 PIPELINE_OUT=/home/yu/ext_ssd/demo_gen STRATEGY=ours FIXED_INDEX=0 NUM_DEMOS=500 ./collection_strategy/verb_color/collect_convert.sh

CLEAN_RECORD=0 CLEAN_LEROBOT=0 SKIP_COLLECT=0 SKIP_REPLAY=0 SKIP_CONVERT=0 PIPELINE_OUT=/home/yu/ext_ssd/demo_gen STRATEGY=random FIXED_INDEX=0 NUM_DEMOS=500 ./collection_strategy/verb_color/collect_convert.sh

CLEAN_RECORD=0 CLEAN_LEROBOT=0 SKIP_COLLECT=0 SKIP_REPLAY=0 SKIP_CONVERT=0 PIPELINE_OUT=/home/yu/ext_ssd/demo_gen STRATEGY=diagonal FIXED_INDEX=0 NUM_DEMOS=500 ./collection_strategy/verb_color/collect_convert.sh
