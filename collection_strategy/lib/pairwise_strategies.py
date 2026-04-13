"""Pair lists for random / diagonal / L / ours over two 6×6 training factors."""
from __future__ import annotations

from typing import Literal

from collection_strategy.lib.training_vocab import (
    TRAINING_COLORS,
    TRAINING_SHAPES,
    TRAINING_VERBS,
)

Experiment = Literal["verb_color", "verb_object", "color_object"]
Strategy = Literal["random", "diagonal", "L", "ours"]


def _dedupe_pairs(pairs: list[tuple]) -> list[tuple]:
    seen: set[tuple] = set()
    out: list[tuple] = []
    for p in pairs:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def pairs_diagonal(experiment: Experiment) -> list[tuple]:
    """Diagonal coverage: main diagonal (6) + a small parallel diagonal (5) = 11 pairs.

    The intended coverage is comparable across strategies (all use 11 pairs).
    """
    if experiment == "verb_color":
        main = [(TRAINING_VERBS[i], TRAINING_COLORS[i]) for i in range(6)]
        extra = [(TRAINING_VERBS[i], TRAINING_COLORS[i + 1]) for i in range(5)]
        return main + extra
    if experiment == "verb_object":
        main = [(TRAINING_VERBS[i], TRAINING_SHAPES[i]) for i in range(6)]
        extra = [(TRAINING_VERBS[i], TRAINING_SHAPES[i + 1]) for i in range(5)]
        return main + extra
    if experiment == "color_object":
        main = [(TRAINING_COLORS[i], TRAINING_SHAPES[i]) for i in range(6)]
        extra = [(TRAINING_COLORS[i], TRAINING_SHAPES[i + 1]) for i in range(5)]
        return main + extra
    raise ValueError(experiment)


def pairs_L(experiment: Experiment, fixed_index: int = 0) -> list[tuple]:
    """One full row + one full column in factor space (L shape), fixed index on both axes."""
    fi = int(fixed_index) % 6
    if experiment == "verb_color":
        row = [(TRAINING_VERBS[fi], TRAINING_COLORS[j]) for j in range(6)]
        col = [(TRAINING_VERBS[i], TRAINING_COLORS[fi]) for i in range(6)]
        return _dedupe_pairs(row + col)
    if experiment == "verb_object":
        row = [(TRAINING_VERBS[fi], TRAINING_SHAPES[j]) for j in range(6)]
        col = [(TRAINING_VERBS[i], TRAINING_SHAPES[fi]) for i in range(6)]
        return _dedupe_pairs(row + col)
    if experiment == "color_object":
        row = [(TRAINING_COLORS[fi], TRAINING_SHAPES[j]) for j in range(6)]
        col = [(TRAINING_COLORS[i], TRAINING_SHAPES[fi]) for i in range(6)]
        return _dedupe_pairs(row + col)
    raise ValueError(experiment)


def pairs_ours(experiment: Experiment, fixed_index: int = 0) -> list[tuple]:
    """Union of full diagonal with one \"spoke\" (deduped).

    - ``verb_color``: fix **color** at ``fixed_index``, sweep **verbs**; plus diagonal.
    - ``verb_object``: fix **shape** at ``fixed_index``, sweep **verbs**; plus diagonal.
    - ``color_object``: fix **color** at ``fixed_index``, sweep **shapes**; plus diagonal.
    """
    fi = int(fixed_index) % 6
    d = pairs_diagonal(experiment)
    if experiment == "verb_color":
        spoke = [(TRAINING_VERBS[j], TRAINING_COLORS[fi]) for j in range(6)]
        return _dedupe_pairs(spoke + d)
    if experiment == "verb_object":
        spoke = [(TRAINING_VERBS[j], TRAINING_SHAPES[fi]) for j in range(6)]
        return _dedupe_pairs(spoke + d)
    if experiment == "color_object":
        spoke = [(TRAINING_COLORS[fi], TRAINING_SHAPES[j]) for j in range(6)]
        return _dedupe_pairs(spoke + d)
    raise ValueError(experiment)


def off_diagonal_index_pairs(n: int = 6) -> list[tuple[int, int]]:
    """All ``n * (n - 1)`` OOD index pairs ``(i, j)`` with ``i != j`` (e.g. 30 for ``n=6``).

    Used for evaluation: primary instruction uses factor levels ``i`` and ``j`` on the two
    training axes (see ``scripts/run_ood_pairwise_eval.py``), while success is scored twice
    using ``TRAINING_VERBS[i]`` and ``TRAINING_VERBS[j]`` semantics.
    """
    nn = int(n)
    return [(i, j) for i in range(nn) for j in range(nn) if i != j]


def count_pairs(strategy: Strategy, experiment: Experiment, fixed_index: int = 0) -> int:
    if strategy == "random":
        raise ValueError("random has no fixed discrete support; use --num-demos only")
    if strategy == "diagonal":
        return 11
    if strategy == "L":
        return len(pairs_L(experiment, fixed_index))
    if strategy == "ours":
        return len(pairs_ours(experiment, fixed_index))
    raise ValueError(strategy)
