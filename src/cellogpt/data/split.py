"""Strict piece-level (work_id) train/val split: zero leakage by construction."""

from __future__ import annotations

import random
from collections import defaultdict

from .schema import Piece


def split_by_work(
    pieces: list[Piece], val_frac: float = 0.10, seed: int = 1337, max_overshoot: float = 1.5
) -> tuple[list[Piece], list[Piece]]:
    """Assign whole works to val until ~val_frac of all notes is reached.

    Works are visited in a seeded random order; a work is skipped if adding it would push
    val beyond `max_overshoot * val_frac` (prevents one huge collection dominating val).
    Splitting by notes (not work count) keeps val size meaningful when works differ in size.
    """
    works: dict[str, list[Piece]] = defaultdict(list)
    for p in pieces:
        works[p.work_id].append(p)
    total = sum(p.n_notes() for p in pieces)
    target, ceiling = val_frac * total, max_overshoot * val_frac * total

    order = sorted(works)
    random.Random(seed).shuffle(order)
    val_ids: set[str] = set()
    val_notes = 0
    for wid in order:
        if val_notes >= target:
            break
        n = sum(p.n_notes() for p in works[wid])
        if val_notes + n > ceiling or len(val_ids) + 1 >= len(works):
            continue
        val_ids.add(wid)
        val_notes += n

    train = [p for wid in sorted(works) if wid not in val_ids for p in works[wid]]
    val = [p for wid in sorted(works) if wid in val_ids for p in works[wid]]
    assert not ({p.work_id for p in train} & {p.work_id for p in val})
    return train, val
