#!/usr/bin/env bash
set -euo pipefail


# verb_color 200 demos

# ours
PIPELINE_OUT=/home/yu/ext_ssd/demo_gen STRATEGY=ours FIXED_INDEX=0 NUM_DEMOS=200 ./collection_strategy/verb_color/collect_convert.sh

# random
PIPELINE_OUT=/home/yu/ext_ssd/demo_gen STRATEGY=random FIXED_INDEX=0 NUM_DEMOS=200 ./collection_strategy/verb_color/collect_convert.sh

# diagonal
PIPELINE_OUT=/home/yu/ext_ssd/demo_gen STRATEGY=diagonal FIXED_INDEX=0 NUM_DEMOS=200 ./collection_strategy/verb_color/collect_convert.sh

# verb_color 500 demos

PIPELINE_OUT=/home/yu/ext_ssd/demo_gen STRATEGY=ours FIXED_INDEX=0 NUM_DEMOS=500 ./collection_strategy/verb_color/collect_convert.sh

PIPELINE_OUT=/home/yu/ext_ssd/demo_gen STRATEGY=random FIXED_INDEX=0 NUM_DEMOS=500 ./collection_strategy/verb_color/collect_convert.sh

PIPELINE_OUT=/home/yu/ext_ssd/demo_gen STRATEGY=diagonal FIXED_INDEX=0 NUM_DEMOS=500 ./collection_strategy/verb_color/collect_convert.sh
