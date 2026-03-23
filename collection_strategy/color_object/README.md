# Color × Object (shape)

Sweeps **6 colors** × **6 shapes**. Third factor **verb** is uniform over `lift`, `grasp`, `push` each episode.

**ours:** `--fixed-index` picks which **color** is fixed; the spoke runs all **shapes** (then ∪ diagonal).

Run from **ManiSkill repo root**:

```bash
python collection_strategy/color_object/collect.py --strategy random --num-demos 36
python collection_strategy/color_object/collect.py --strategy diagonal
python collection_strategy/color_object/collect.py --strategy L --fixed-index 0
python collection_strategy/color_object/collect.py --strategy ours --fixed-index 0
```

Default demos: `/home/yu/ext_ssd/demo_gen/color_object/<strategy>/`.
