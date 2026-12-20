"""Tests for playability constraints (PRD §8), KV-cached generation, MusicXML export, and metrics."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from music21 import converter, instrument, stream

from cellogpt.config import ModelConfig
from cellogpt.data.schema import OPEN_STRINGS, Bar, Note, Piece
from cellogpt.data.tokenizer import RemiCelloTokenizer
from cellogpt.eval import compute_piece_metrics, token_stream_grammar_validity
from cellogpt.generate import (
    CelloConstraintState,
    ConstraintConfig,
    SamplingConfig,
    export_musicxml,
    generate_tokens,
    make_seed_prompt,
)
from cellogpt.model import CelloGPT


def test_hard_range_mask_zero_probability_outside_bounds():
    """PRD §8: Assert P(out_of_range) == 0.0 under custom and default range masks."""
    tok = RemiCelloTokenizer()
    # Narrower range [48, 72] so in-vocab pitches outside [48, 72] must get 0.0 probability
    cfg = ConstraintConfig(min_pitch=48, max_pitch=72)
    state = CelloConstraintState(tok, cfg)
    state.feed_prompt([tok.bos_id, tok.style_id("SOLO"), tok.bar_id, tok.ts_id("4_4"), tok.pos_id(0)])

    raw = torch.zeros(128)
    masked = state.apply(raw)
    probs = F.softmax(masked, dim=-1)

    for tid in tok.ranges["PITCH"]:
        midi = int(tok.parse(tid).value)
        if midi < 48 or midi > 72:
            assert probs[tid].item() == 0.0
        else:
            assert probs[tid].item() > 0.0

    # Padding slots beyond len(tok) must also have 0 probability
    assert probs[len(tok) :].sum().item() == 0.0


def test_fsm_enforces_valid_transitions_only():
    """PRD §8: FSM allows only grammatically valid next tokens at each state."""
    tok = RemiCelloTokenizer()
    state = CelloConstraintState(tok, ConstraintConfig(min_bars_before_eos=2))
    raw = torch.zeros(128)

    # After BOS -> STYLE or BAR only
    state.advance(tok.bos_id)
    allowed = set(torch.where(torch.isfinite(state.apply(raw)))[0].tolist())
    assert allowed == set(tok.ranges["STYLE"]) | {tok.bar_id}

    # After STYLE -> ERA or BAR
    state.advance(tok.style_id("SOLO"))
    allowed = set(torch.where(torch.isfinite(state.apply(raw)))[0].tolist())
    assert allowed == set(tok.ranges["ERA"]) | {tok.bar_id}

    # After BAR + TS_3_8 (bar length 6) -> POS_0..5 or BAR only
    state.advance(tok.bar_id)
    state.advance(tok.ts_id("3_8"))
    allowed = set(torch.where(torch.isfinite(state.apply(raw)))[0].tolist())
    assert allowed == {tok.pos_id(p) for p in range(6)} | {tok.bar_id}

    # After POS_2 -> PITCH only
    state.advance(tok.pos_id(2))
    allowed = set(torch.where(torch.isfinite(state.apply(raw)))[0].tolist())
    assert allowed == set(tok.ranges["PITCH"])

    # After PITCH -> DUR only
    state.advance(tok.pitch_id(48))
    allowed = set(torch.where(torch.isfinite(state.apply(raw)))[0].tolist())
    assert allowed == set(tok.ranges["DUR"])

    # After DUR -> VEL, POS_3..5 (strictly > 2), BAR, or a 2nd PITCH (not 48)
    state.advance(tok.dur_id(2))
    allowed = set(torch.where(torch.isfinite(state.apply(raw)))[0].tolist())
    assert tok.pos_id(0) not in allowed and tok.pos_id(2) not in allowed
    assert tok.pos_id(3) in allowed and tok.pos_id(5) in allowed
    assert tok.pitch_id(48) not in allowed  # cannot duplicate same pitch at same onset
    assert tok.pitch_id(55) in allowed


def test_leap_penalty_strictly_lowers_large_jump_probability():
    """PRD §8: Leap penalty strictly lowers probability of jumps > 12 semitones (with open-string exception)."""
    tok = RemiCelloTokenizer()
    raw = torch.zeros(128)

    # Set last_pitch = 48 (C3)
    def get_probs(enable_leap: bool) -> torch.Tensor:
        st = CelloConstraintState(tok, ConstraintConfig(enable_leap_penalty=enable_leap))
        st.feed_prompt([
            tok.bos_id, tok.style_id("SOLO"), tok.bar_id, tok.ts_id("4_4"),
            tok.pos_id(0), tok.pitch_id(48), tok.dur_id(2), tok.pos_id(2),
        ])
        return F.softmax(st.apply(raw), dim=-1)

    p_no_pen = get_probs(enable_leap=False)
    p_pen = get_probs(enable_leap=True)

    # 62 (D4, jump=14 > 12, not open string) -> strictly lower probability with penalty
    assert p_pen[tok.pitch_id(62)] < p_no_pen[tok.pitch_id(62)]
    # 70 (Bb4, jump=22 > 19, not open string) -> penalized even harder than 62
    assert p_pen[tok.pitch_id(70)] < p_pen[tok.pitch_id(62)]
    # Open strings (e.g., A3=57, C2=36) are never penalized relative to stepwise notes like 50
    for open_p in OPEN_STRINGS:
        assert torch.isclose(p_pen[tok.pitch_id(open_p)], p_pen[tok.pitch_id(50)], atol=1e-6)


def test_double_stop_cap_enforced():
    """At most 2 concurrent pitches at the same <POS_k>; 3rd pitch is masked out."""
    tok = RemiCelloTokenizer()
    state = CelloConstraintState(tok, ConstraintConfig(max_concurrent_pitches=2))
    state.feed_prompt([
        tok.bos_id, tok.style_id("SOLO"), tok.bar_id, tok.ts_id("4_4"),
        tok.pos_id(0), tok.pitch_id(48), tok.dur_id(4),
        tok.pitch_id(55), tok.dur_id(4),
    ])
    masked = state.apply(torch.zeros(128))
    # Every PITCH token must now be -inf (already 2 notes at pos=0)
    for tid in tok.ranges["PITCH"]:
        assert not torch.isfinite(masked[tid])


def test_consecutive_pitch_repeat_penalty():
    """Repeating the same pitch >= max_pitch_repeats times progressively lowers its logit."""
    tok = RemiCelloTokenizer()
    state = CelloConstraintState(tok, ConstraintConfig(max_pitch_repeats=2, repeat_penalty=2.5))
    state.feed_prompt([
        tok.bos_id, tok.style_id("SOLO"), tok.bar_id, tok.ts_id("4_4"),
        tok.pos_id(0), tok.pitch_id(53), tok.dur_id(2),
        tok.pos_id(2), tok.pitch_id(53), tok.dur_id(2),
        tok.pos_id(4),
    ])
    out2 = state.apply(torch.zeros(128))
    assert out2[tok.pitch_id(53)].item() == -2.5
    assert out2[tok.pitch_id(55)].item() == 0.0

    # A 3rd consecutive F3 doubles the penalty
    state.feed_prompt([tok.pitch_id(53), tok.dur_id(2), tok.pos_id(6)])
    out3 = state.apply(torch.zeros(128))
    assert out3[tok.pitch_id(53)].item() == -5.0


def test_parse_note_prompt_shorthand():
    from cellogpt.generate import parse_note_prompt

    tok = RemiCelloTokenizer()
    ids = parse_note_prompt(
        tok,
        "C2+G2:h D3:q r:q | F#3:q. G3:e A3:h",
        ts="4_4",
        era="ROMANTIC",
        register="HIGH",
        density="MID",
        double_stops="YES",
    )
    piece = tok.decode(ids, strict=True)
    assert piece.era == "ROMANTIC" and piece.register == "HIGH" and piece.double_stops == "YES"
    assert len(piece.bars) == 2
    assert [n.pitch for n in piece.bars[0].notes] == [36, 43, 50]
    assert [n.pitch for n in piece.bars[1].notes] == [54, 55, 57]


def test_constrained_generation_and_musicxml_export(tmp_path: Path):
    """End-to-end: random tiny model + constraints produces 100% grammar-valid, playable MusicXML."""
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=128, max_seq_len=256, n_layers=2, n_heads=2, d_model=32, d_ff=64, dropout=0.0)
    model = CelloGPT(cfg)
    tok = RemiCelloTokenizer()

    prompt = make_seed_prompt(tok, motif="c_major", ts="4_4", style="SOLO")
    ids = generate_tokens(
        model,
        tok,
        prompt,
        sampling_cfg=SamplingConfig(temperature=1.0, max_bars=6, max_new_tokens=160, seed=123),
        constraint_cfg=ConstraintConfig(enabled=True, min_bars_before_eos=4),
    )

    assert token_stream_grammar_validity(ids, tok) == 1.0
    piece = tok.decode(ids, strict=True)
    metrics = compute_piece_metrics(piece)
    assert metrics["out_of_range_rate"] == 0.0
    assert metrics["rhythm_validity_rate"] == 1.0
    assert metrics["over_2_voices_count"] == 0

    xml_path = tmp_path / "test_out.musicxml"
    export_musicxml(piece, xml_path, title="Test Export", also_midi=True)
    assert xml_path.exists() and xml_path.stat().st_size > 500
    assert xml_path.with_suffix(".mid").exists()

    # Re-parse with music21 and verify Violoncello part + exact measure durations
    parsed = converter.parse(str(xml_path))
    parts = list(parsed.parts)
    assert len(parts) == 1
    insts = list(parts[0].recurse().getElementsByClass(instrument.Violoncello))
    assert len(insts) >= 1
    measures = list(parts[0].getElementsByClass(stream.Measure))
    assert len(measures) == len(piece.bars)
    for m in measures:
        assert abs(float(m.duration.quarterLength) - float(m.barDuration.quarterLength)) < 1e-4
