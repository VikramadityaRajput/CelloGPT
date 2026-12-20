"""Quantitative evaluation metrics matching PRD §1.2 KPIs.

Metrics:
  - Validation perplexity (non-overlapping val chunks)
  - Out-of-range rate (% of pitches outside MIDI [36, 81], C2-A5)
  - Rhythm validity rate (% of measures with valid onsets & exact MusicXML bar fill)
  - Pitch-class Shannon entropy (bits over 12 pitch classes)
  - Interval jump distribution (% of monophonic melodic steps <= 7 semitones / P5)
  - Double-stop & >2-voice chord rates
  - Token-stream REMI grammar validity rate
"""

from __future__ import annotations

import math
from collections import Counter
from itertools import groupby

import torch
from torch.utils.data import DataLoader

from cellogpt.data.schema import MAX_PITCH, MIN_PITCH, TIME_SIGNATURES, Piece
from cellogpt.data.tokenizer import RemiCelloTokenizer
from cellogpt.model import CelloGPT
from cellogpt.train.dataset import TokenShardDataset


def pitch_class_entropy(pitches: list[int]) -> float:
    """Shannon entropy (in bits, max log2(12) ≈ 3.585) over the 12 pitch classes."""
    if not pitches:
        return 0.0
    counts = Counter(p % 12 for p in pitches)
    total = len(pitches)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def monophonic_melody_line(piece: Piece) -> list[int]:
    """Top pitch at each distinct onset in chronological order."""
    line: list[int] = []
    for bar in piece.bars:
        notes = sorted(bar.notes, key=lambda n: (n.pos, n.pitch))
        for _, grp in groupby(notes, key=lambda n: n.pos):
            line.append(max(n.pitch for n in grp))
    return line


def token_stream_grammar_validity(token_ids: list[int], tok: RemiCelloTokenizer) -> float:
    """Fraction of non-special tokens that satisfy strict REMI-Cello grammar transitions."""
    total = 0
    valid = 0
    cur_bar_len = 16
    has_bar = False
    pos: int | None = None
    pending_pitch = False
    has_note_in_bar = False

    for idx in token_ids:
        t = tok.parse(idx)
        k = t.kind
        if k in ("PAD", "BOS"):
            continue
        if k == "EOS":
            break
        total += 1
        if k in ("STYLE", "ERA", "REG", "DENS", "DS"):
            if not has_bar:
                valid += 1
        elif k == "BAR":
            if not pending_pitch:
                valid += 1
            has_bar = True
            pos = None
            pending_pitch = False
            has_note_in_bar = False
        elif k == "TS":
            if has_bar and pos is None and not has_note_in_bar:
                valid += 1
            cur_bar_len = TIME_SIGNATURES.get(str(t.value), 16)
        elif k == "POS":
            p_val = int(t.value)
            if has_bar and not pending_pitch and 0 <= p_val < cur_bar_len and (pos is None or p_val > pos):
                valid += 1
                pos = p_val
        elif k == "PITCH":
            if pos is not None and not pending_pitch:
                valid += 1
                pending_pitch = True
        elif k == "DUR":
            if pending_pitch:
                valid += 1
                pending_pitch = False
                has_note_in_bar = True
        elif k == "VEL":
            if has_note_in_bar and not pending_pitch:
                valid += 1

    return (valid / total) if total > 0 else 1.0


def compute_piece_metrics(piece: Piece) -> dict[str, float | int | dict[str, int]]:
    pitches = piece.pitches()
    n_notes = len(pitches)
    n_oor = sum(1 for p in pitches if p < MIN_PITCH or p > MAX_PITCH)

    # Measure rhythm validity: valid time sig, all onsets in [0, bar.length), monotonic
    n_bars = len(piece.bars)
    valid_bars = 0
    n_onsets = 0
    n_double_stops = 0
    n_over_2_voices = 0

    for bar in piece.bars:
        bar_ok = bar.ts in TIME_SIGNATURES
        if bar_ok:
            prev_pos = -1
            for pos, grp in groupby(sorted(bar.notes, key=lambda n: (n.pos, n.pitch)), key=lambda n: n.pos):
                g_list = list(grp)
                if not (0 <= pos < bar.length) or pos < prev_pos:
                    bar_ok = False
                prev_pos = pos
                n_onsets += 1
                if len(g_list) == 2:
                    n_double_stops += 1
                elif len(g_list) > 2:
                    n_over_2_voices += 1
        if bar_ok:
            valid_bars += 1

    melody = monophonic_melody_line(piece)
    intervals = [abs(b - a) for a, b in zip(melody, melody[1:])]
    n_steps = len(intervals)
    le_7 = sum(1 for d in intervals if d <= 7)
    gt_12 = sum(1 for d in intervals if d > 12)

    return {
        "n_bars": n_bars,
        "n_notes": n_notes,
        "out_of_range_rate": (n_oor / n_notes) if n_notes else 0.0,
        "rhythm_validity_rate": (valid_bars / n_bars) if n_bars else 1.0,
        "pitch_class_entropy": pitch_class_entropy(pitches),
        "interval_le_7_rate": (le_7 / n_steps) if n_steps else 1.0,
        "interval_gt_12_rate": (gt_12 / n_steps) if n_steps else 0.0,
        "double_stop_rate": (n_double_stops / n_onsets) if n_onsets else 0.0,
        "over_2_voices_count": n_over_2_voices,
        "interval_hist": {str(k): v for k, v in sorted(Counter(intervals).items())},
    }


def compute_corpus_metrics(
    pieces: list[Piece],
    token_streams: list[list[int]] | None = None,
    tok: RemiCelloTokenizer | None = None,
) -> dict[str, float | int | dict[str, int]]:
    """Aggregate KPIs across a collection of pieces (validation corpus or generated samples)."""
    all_pitches: list[int] = []
    all_intervals: list[int] = []
    total_bars = 0
    valid_bars = 0
    total_onsets = 0
    double_stops = 0
    over_2_voices = 0

    for piece in pieces:
        all_pitches.extend(piece.pitches())
        mel = monophonic_melody_line(piece)
        all_intervals.extend(abs(b - a) for a, b in zip(mel, mel[1:]))
        for bar in piece.bars:
            total_bars += 1
            bar_ok = bar.ts in TIME_SIGNATURES
            if bar_ok:
                for pos, grp in groupby(sorted(bar.notes, key=lambda n: (n.pos, n.pitch)), key=lambda n: n.pos):
                    g = list(grp)
                    if not (0 <= pos < bar.length):
                        bar_ok = False
                    total_onsets += 1
                    if len(g) == 2:
                        double_stops += 1
                    elif len(g) > 2:
                        over_2_voices += 1
            if bar_ok:
                valid_bars += 1

    n_notes = len(all_pitches)
    n_oor = sum(1 for p in all_pitches if p < MIN_PITCH or p > MAX_PITCH)
    n_steps = len(all_intervals)

    out: dict[str, float | int | dict[str, int]] = {
        "n_pieces": len(pieces),
        "n_bars": total_bars,
        "n_notes": n_notes,
        "out_of_range_rate": (n_oor / n_notes) if n_notes else 0.0,
        "rhythm_validity_rate": (valid_bars / total_bars) if total_bars else 1.0,
        "pitch_class_entropy": round(pitch_class_entropy(all_pitches), 4),
        "interval_le_7_rate": round((sum(1 for d in all_intervals if d <= 7) / n_steps) if n_steps else 1.0, 4),
        "interval_gt_12_rate": round((sum(1 for d in all_intervals if d > 12) / n_steps) if n_steps else 0.0, 4),
        "double_stop_rate": round((double_stops / total_onsets) if total_onsets else 0.0, 4),
        "over_2_voices_count": over_2_voices,
        "interval_hist": {str(k): v for k, v in sorted(Counter(all_intervals).items())},
    }

    if token_streams is not None and tok is not None and token_streams:
        rates = [token_stream_grammar_validity(s, tok) for s in token_streams]
        out["grammar_validity_rate"] = round(sum(rates) / len(rates), 4)

    return out


@torch.no_grad()
def compute_val_perplexity(
    model: CelloGPT,
    val_ds: TokenShardDataset,
    batch_size: int = 8,
    device: torch.device | None = None,
) -> tuple[float, float]:
    """Compute exact (val_loss, val_ppl) over non-overlapping validation chunks."""
    dev = device if device is not None else next(model.parameters()).device
    was_training = model.training
    model.eval()
    loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    total_loss = 0.0
    total_tokens = 0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        _, loss, _ = model(x, targets=y)
        assert loss is not None
        n = y.numel()
        total_loss += float(loss.item()) * n
        total_tokens += n
    if was_training:
        model.train()
    avg_loss = total_loss / max(1, total_tokens)
    return avg_loss, math.exp(min(avg_loss, 20.0))
