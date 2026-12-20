"""Tests for REMI-Cello tokenizer, split leakage, and transposition bounds."""

from __future__ import annotations

import pytest

from cellogpt.data.augment import augment, valid_shifts
from cellogpt.data.schema import (
    DEFAULT_VELOCITY,
    MAX_PITCH,
    MIN_PITCH,
    Bar,
    Note,
    Piece,
)
from cellogpt.data.split import split_by_work
from cellogpt.data.tokenizer import RemiCelloTokenizer


def _sample_piece() -> Piece:
    return Piece(
        piece_id="sample_01",
        work_id="work_a",
        bars=[
            # 4/4 bar with single notes, a double-stop at pos=4, and dynamic change
            Bar(
                "4_4",
                [
                    Note(0, 36, 4, 3),
                    Note(4, 43, 4, 3),
                    Note(4, 52, 4, 5),
                    Note(8, 57, 8, 5),
                ],
            ),
            # Empty bar (full-bar rest)
            Bar("4_4", []),
            # Meter change to 3/4, high note near A5, tied duration > bar length
            Bar(
                "3_4",
                [
                    Note(0, 81, 16, 6),
                    Note(6, 69, 6, 2),
                ],
            ),
            # Meter change to 6/8
            Bar(
                "6_8",
                [
                    Note(0, 48, 3, 2),
                    Note(3, 55, 3, 4),
                    Note(6, 60, 6, 4),
                ],
            ),
        ],
    )


def test_vocab_structure_and_size():
    tok = RemiCelloTokenizer()
    assert len(tok) == 126
    assert len(tok) <= 128
    assert tok.itos[0] == "<PAD>"
    assert tok.itos[1] == "<BOS>"
    assert tok.itos[2] == "<EOS>"
    assert tok.itos[3] == "<UNK>"
    assert tok.itos[4] == "<BAR>"
    assert len(tok.ranges["STYLE"]) == 3
    assert len(tok.ranges["ERA"]) == 3
    assert len(tok.ranges["REG"]) == 3
    assert len(tok.ranges["DENS"]) == 3
    assert len(tok.ranges["DS"]) == 2
    assert len(tok.ranges["PITCH"]) == MAX_PITCH - MIN_PITCH + 1 == 46
    assert len(tok.ranges["POS"]) == 16
    assert len(tok.ranges["DUR"]) == 32
    assert len(tok.ranges["VEL"]) == 8
    assert len(tok.ranges["TS"]) == 5


def test_roundtrip_fidelity():
    tok = RemiCelloTokenizer()
    piece = _sample_piece()
    ids = tok.encode(piece)
    assert ids[0] == tok.bos_id
    assert ids[1] == tok.style_id("SOLO")
    assert ids[-1] == tok.eos_id

    decoded = tok.decode(ids, strict=True)
    assert decoded.style == piece.style
    assert len(decoded.bars) == len(piece.bars)
    for orig_bar, dec_bar in zip(piece.bars, decoded.bars):
        assert dec_bar.ts == orig_bar.ts
        assert dec_bar.notes == sorted(orig_bar.notes, key=lambda n: (n.pos, n.pitch))


def test_roundtrip_double_stop_ordering_and_velocity_carry():
    tok = RemiCelloTokenizer()
    # Unsorted notes at same onset; encoder must sort low -> high pitch
    piece = Piece(
        piece_id="ds",
        work_id="w",
        bars=[Bar("2_4", [Note(0, 60, 4, 4), Note(0, 48, 4, 4), Note(4, 55, 4, 4)])],
    )
    ids = tok.encode(piece)
    # Only one VEL token should be emitted because all notes share vel=4
    vel_tokens = [i for i in ids if i in tok.ranges["VEL"]]
    assert len(vel_tokens) == 1
    dec = tok.decode(ids, strict=True)
    assert dec.bars[0].notes == [Note(0, 48, 4, 4), Note(0, 60, 4, 4), Note(4, 55, 4, 4)]


def test_non_strict_decode_handles_noise():
    tok = RemiCelloTokenizer()
    # Missing VEL before note, out-of-range POS for 3/8 bar (len 6), dangling PITCH before BAR
    ids = [
        tok.bos_id,
        tok.bar_id,
        tok.ts_id("3_8"),
        tok.pos_id(0),
        tok.pitch_id(48),
        tok.dur_id(2),
        tok.pos_id(10),  # invalid for 3/8 (length 6) -> skipped
        tok.pitch_id(55),  # dangling without DUR
        tok.bar_id,
        tok.pos_id(2),
        tok.pitch_id(50),
        tok.dur_id(4),
        tok.eos_id,
    ]
    dec = tok.decode(ids, strict=False)
    assert len(dec.bars) == 2
    assert dec.bars[0].notes == [Note(0, 48, 2, DEFAULT_VELOCITY)]
    assert dec.bars[1].notes == [Note(2, 50, 4, DEFAULT_VELOCITY)]
    with pytest.raises(ValueError):
        tok.decode(ids, strict=True)


def test_vocab_save_load(tmp_path):
    tok = RemiCelloTokenizer()
    p = tmp_path / "vocab.json"
    tok.save(p)
    tok2 = RemiCelloTokenizer.load(p)
    assert tok2.itos == tok.itos


def test_json_roundtrip():
    piece = _sample_piece()
    rebuilt = Piece.from_json(piece.to_json())
    assert rebuilt == piece


def test_split_by_work_zero_leakage():
    pieces = [
        Piece(piece_id=f"w{w}_m{m}", work_id=f"work_{w}", bars=[Bar("4_4", [Note(0, 48, 4, 4)] * 20)])
        for w in range(10)
        for m in range(3)
    ]
    train, val = split_by_work(pieces, val_frac=0.10, seed=42)
    assert train and val
    assert not ({p.work_id for p in train} & {p.work_id for p in val})
    assert len(train) + len(val) == len(pieces)


def test_augment_stays_in_cello_range():
    # Piece spanning C2 (36) to F5 (77): can shift up by +4 max, cannot shift down at all
    piece = Piece(
        piece_id="range_test",
        work_id="w",
        bars=[Bar("4_4", [Note(0, MIN_PITCH, 4, 4), Note(4, MAX_PITCH - 4, 4, 4)])],
    )
    assert valid_shifts(piece, max_shift=6) == [0, 1, 2, 3, 4]
    aug = augment([piece], max_shift=6)
    assert len(aug) == 5
    for p in aug:
        ps = p.pitches()
        assert min(ps) >= MIN_PITCH and max(ps) <= MAX_PITCH
