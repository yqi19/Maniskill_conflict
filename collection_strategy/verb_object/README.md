# Verb × Object (shape)

Sweeps **6 verbs** × **6 shapes**. Third factor **color** is uniform over `red`, `yellow`, `blue` each episode.

**ours:** `--fixed-index` picks which **shape** is fixed; the spoke runs all **verbs** (then ∪ diagonal). It does **not** fix verb.

Run from **ManiSkill repo root**:

```bash
python collection_strategy/verb_object/collect.py --strategy random --num-demos 36
python collection_strategy/verb_object/collect.py --strategy diagonal
python collection_strategy/verb_object/collect.py --strategy L --fixed-index 0
python collection_strategy/verb_object/collect.py --strategy ours --fixed-index 0
```

Default demos: `/home/yu/ext_ssd/demo_gen/verb_object/<strategy>/`.
