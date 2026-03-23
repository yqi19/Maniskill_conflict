# Verb × Color

Sweeps **6 verbs** × **6 colors**. Third factor **shape** is uniform over `cube`, `sphere`, `cup` each episode.

**ours:** `--fixed-index` picks which **color** is fixed; the spoke runs all **verbs** (then ∪ diagonal). It does **not** fix verb.

Run from **ManiSkill repo root**:

```bash
python collection_strategy/verb_color/collect.py --strategy random --num-demos 36
python collection_strategy/verb_color/collect.py --strategy diagonal
python collection_strategy/verb_color/collect.py --strategy L --fixed-index 0
python collection_strategy/verb_color/collect.py --strategy ours --fixed-index 0
```

Default demos: `/home/yu/ext_ssd/demo_gen/verb_color/<strategy>/`.
