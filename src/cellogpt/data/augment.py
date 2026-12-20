"""Key-transposition augmentation (train set only), keeping every note inside C2-A5."""

from __future__ import annotations

from dataclasses import replace

from .schema import MAX_PITCH, MIN_PITCH, Bar, Note, Piece, infer_controls


def valid_shifts(piece: Piece, max_shift: int = 6) -> list[int]:
    ps = piece.pitches()
    if not ps:
        return [0]
    lo, hi = min(ps), max(ps)
    return [k for k in range(-max_shift, max_shift + 1) if lo + k >= MIN_PITCH and hi + k <= MAX_PITCH]


def transpose(piece: Piece, k: int) -> Piece:
    bars = [Bar(b.ts, [Note(n.pos, n.pitch + k, n.dur, n.vel) for n in b.notes]) for b in piece.bars]
    shifted = replace(piece, piece_id=f"{piece.piece_id}@{k:+d}", bars=bars, transpose=piece.transpose + k)
    shifted.era, shifted.register, shifted.density, shifted.double_stops = infer_controls(shifted)
    return shifted


def augment(pieces: list[Piece], max_shift: int = 6) -> list[Piece]:
    """Return every piece at every in-range shift in [-max_shift, +max_shift] (including 0)."""
    out = []
    for p in pieces:
        for k in valid_shifts(p, max_shift):
            out.append(p if k == 0 else transpose(p, k))
    return out
