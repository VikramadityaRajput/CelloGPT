"""Parse raw MIDI / MusicXML into canonical `Piece`s on a 16th-note grid.

Pipeline per file:
  1. extract raw notes (onset/duration in quarter notes, pitch, velocity) + time signatures
  2. quantize to the 16th grid; drop grace notes; resolve 32nd-note collisions
  3. collapse polyphony to <= 2 notes per onset (PRD 4.3 rule)
  4. fit pitches to C2-A5 (global octave correction, then octave folding of outliers)
  5. cut into bars of supported meters (unsupported meters are split or rejected)
"""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .schema import (
    DEFAULT_VELOCITY,
    MAX_DURATION,
    MAX_PITCH,
    MIN_PITCH,
    N_VELOCITY_BINS,
    OPEN_STRINGS,
    STEPS_PER_QUARTER,
    TIME_SIGNATURES,
    Bar,
    Note,
    Piece,
    infer_controls,
)

log = logging.getLogger(__name__)

MAX_OUT_OF_RANGE_FRAC = 0.05  # reject piece if more than this is outside C2-A5 after octave fit
MIN_NOTES_PER_PIECE = 16


class IngestError(ValueError):
    pass


@dataclass
class RawNote:
    onset_q: float  # quarter notes from start
    dur_q: float
    pitch: int
    vel: int  # 0..N_VELOCITY_BINS-1


@dataclass
class RawTS:
    offset_q: float
    num: int
    den: int


# ---- meter handling ------------------------------------------------------------------
def meter_to_supported(num: int, den: int) -> list[str] | None:
    """Map an arbitrary meter onto a sequence of supported sub-bars of equal total length."""
    key = f"{num}_{den}"
    if key in TIME_SIGNATURES:
        return [key]
    length_q = num * 4 / den
    steps = length_q * STEPS_PER_QUARTER
    if steps != int(steps):
        return None
    steps = int(steps)
    compound = den >= 8 and num % 3 == 0
    by_len = {16: "4_4", 8: "2_4", 12: "6_8" if compound else "3_4", 6: "3_8"}
    if steps in by_len:
        return [by_len[steps]]
    for sub in ((12, 6) if compound else (16, 12, 8)):
        if steps % sub == 0 and steps // sub <= 4:
            return [by_len[sub]] * (steps // sub)
    if steps == 20:  # 5/4 -> 3/4 + 2/4
        return ["3_4", "2_4"]
    return None


# ---- extraction ----------------------------------------------------------------------
def _vel_bin(midi_velocity: float) -> int:
    return max(0, min(N_VELOCITY_BINS - 1, int(midi_velocity) * N_VELOCITY_BINS // 128))


def extract_midi(path: Path, target_program: int | None = None) -> tuple[list[RawNote], list[RawTS], float]:
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(str(path))
    res = pm.resolution
    notes: list[RawNote] = []
    matched_tracks = 0
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        if target_program is not None and inst.program != target_program:
            continue
        matched_tracks += 1
        for n in inst.notes:
            on = pm.time_to_tick(n.start) / res
            off = pm.time_to_tick(n.end) / res
            notes.append(RawNote(on, off - on, n.pitch, _vel_bin(n.velocity)))
    if target_program is not None and matched_tracks == 0:
        raise IngestError(f"no track with GM program {target_program}")
    ts = [RawTS(pm.time_to_tick(t.time) / res, t.numerator, t.denominator) for t in pm.time_signature_changes]
    return notes, ts, -1.0  # pickup unknown for MIDI -> inferred later


def extract_musicxml(path: Path) -> tuple[list[RawNote], list[RawTS], float]:
    from music21 import converter, dynamics, meter, note, chord, stream

    score = converter.parse(str(path))
    parts = list(score.parts) if isinstance(score, stream.Score) else [score]
    parts = [p for p in parts if p.recurse().notes]
    if len(parts) != 1:
        raise IngestError(f"expected 1 sounding part, found {len(parts)}")
    part = parts[0].stripTies()

    pickup_q = 0.0
    measures = list(part.getElementsByClass(stream.Measure))
    if measures:
        m0 = measures[0]
        ts0 = m0.timeSignature or m0.getContextByClass(meter.TimeSignature)
        if ts0 is not None:
            bar_q = float(ts0.barDuration.quarterLength)
            dur0 = float(m0.highestTime)
            if 0 < dur0 < bar_q and len(measures) > 1:  # anacrusis
                pickup_q = bar_q - dur0

    notes: list[RawNote] = []
    ts: list[RawTS] = []
    cur_vel = DEFAULT_VELOCITY
    for el in part.flatten():
        off = float(el.offset)
        if isinstance(el, meter.TimeSignature):
            ts.append(RawTS(off, el.numerator, el.denominator))
        elif isinstance(el, dynamics.Dynamic):
            if el.volumeScalar is not None:
                cur_vel = _vel_bin(el.volumeScalar * 127)
        elif isinstance(el, (note.Note, chord.Chord)):
            ql = float(el.quarterLength)
            if el.duration.isGrace or ql <= 0:
                continue
            for p in el.pitches:
                notes.append(RawNote(off, ql, int(p.midi), cur_vel))
    return notes, ts, pickup_q


# ---- quantization & cleanup ------------------------------------------------------------
def quantize(notes: list[RawNote]) -> list[tuple[int, int, int, int]]:
    """-> list of (onset_step, dur_step, pitch, vel) with <=2 notes per onset."""
    # group by exact original onset (true chords), then quantize groups
    groups: dict[float, list[RawNote]] = defaultdict(list)
    for n in notes:
        if n.dur_q > 0:
            groups[round(n.onset_q, 6)].append(n)
    by_step: dict[int, tuple[float, list[RawNote]]] = {}
    for onset_q in sorted(groups):
        step = round(onset_q * STEPS_PER_QUARTER)
        if step in by_step:  # 32nd-note (or finer) collision: keep the earlier group
            continue
        by_step[step] = (onset_q, groups[onset_q])

    out: list[tuple[int, int, int, int]] = []
    for step, (_, grp) in sorted(by_step.items()):
        uniq: dict[int, RawNote] = {}
        for n in sorted(grp, key=lambda n: -n.dur_q):
            uniq.setdefault(n.pitch, n)
        chord = sorted(uniq.values(), key=lambda n: n.pitch)
        if len(chord) > 1:
            lo, hi = chord[0], chord[-1]
            if hi.pitch - lo.pitch > 12 and lo.pitch not in OPEN_STRINGS:
                chord = [hi]  # keep the top melodic line
            else:
                chord = [lo, hi]
        for n in chord:
            dur = max(1, min(MAX_DURATION, round(n.dur_q * STEPS_PER_QUARTER)))
            out.append((step, dur, n.pitch, n.vel))
    return out


def fit_range(qnotes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Global octave correction then octave-fold stragglers into [MIN_PITCH, MAX_PITCH]."""
    pitches = [p for _, _, p, _ in qnotes]

    def oor(shift: int) -> int:
        return sum(1 for p in pitches if not MIN_PITCH <= p + shift <= MAX_PITCH)

    shift = min((0, -12, 12, -24, 24), key=lambda s: (oor(s), abs(s)))
    if oor(shift) > MAX_OUT_OF_RANGE_FRAC * len(pitches):
        raise IngestError(f"{oor(shift)}/{len(pitches)} notes outside C2-A5 even after octave shift")
    out = []
    for on, dur, p, v in qnotes:
        p += shift
        while p < MIN_PITCH:
            p += 12
        while p > MAX_PITCH:
            p -= 12
        out.append((on, dur, p, v))
    # folding can create duplicate pitches at one onset; dedupe
    seen, dedup = set(), []
    for n in out:
        if (n[0], n[2]) not in seen:
            seen.add((n[0], n[2]))
            dedup.append(n)
    return dedup


def infer_pickup(qnotes: list[tuple[int, int, int, int]], bar_len: int) -> int:
    """For MIDI (no measure info): choose the left shift that best aligns long notes to downbeats."""
    best, best_score = 0, float("-inf")
    for shift in range(bar_len):
        score = 0.0
        for on, dur, _, _ in qnotes[:400]:
            pos = (on + shift) % bar_len
            if pos == 0:
                score += 2.0 + dur / 4
            elif pos % (bar_len // 2 if bar_len % 2 == 0 else bar_len) == 0:
                score += 0.5
        score -= 0.01 * shift  # prefer no shift on ties
        if score > best_score:
            best, best_score = shift, score
    return best


def to_bars(qnotes: list[tuple[int, int, int, int]], ts_events: list[RawTS], pickup_steps: int) -> list[Bar]:
    """Lay quantized notes into bars following the meter map."""
    if not ts_events or ts_events[0].offset_q > 0:
        ts_events = [RawTS(0.0, 4, 4)] + list(ts_events)
    # (start_step, [supported ts sub-bars]) segments, in shifted (pickup-padded) time
    segments: list[tuple[int, list[str]]] = []
    for e in sorted(ts_events, key=lambda e: e.offset_q):
        sup = meter_to_supported(e.num, e.den)
        if sup is None:
            raise IngestError(f"unsupported meter {e.num}/{e.den}")
        start = round(e.offset_q * STEPS_PER_QUARTER) + (pickup_steps if e.offset_q > 0 else 0)
        if segments and segments[-1][0] == start:
            segments[-1] = (start, sup)
        else:
            segments.append((start, sup))

    notes = sorted(((on + pickup_steps, dur, p, v) for on, dur, p, v in qnotes), key=lambda n: (n[0], n[2]))
    end = max(on + 1 for on, *_ in notes)
    bars: list[Bar] = []
    bar_starts: list[int] = []
    t, seg_i = 0, 0
    while t < end:
        while seg_i + 1 < len(segments) and segments[seg_i + 1][0] <= t:
            seg_i += 1
        for ts in segments[seg_i][1]:
            bars.append(Bar(ts))
            bar_starts.append(t)
            t += TIME_SIGNATURES[ts]
    bi = 0
    for on, dur, p, v in notes:
        while bi + 1 < len(bars) and bar_starts[bi + 1] <= on:
            bi += 1
        bars[bi].notes.append(Note(on - bar_starts[bi], p, dur, v))
    # trim trailing empty bars
    while bars and not bars[-1].notes:
        bars.pop()
    return bars


def ingest_file(
    path: str | Path,
    piece_id: str,
    work_id: str,
    target_program: int | None = None,
    **meta: str,
) -> Piece:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".mid", ".midi"):
        raw, ts, pickup_q = extract_midi(path, target_program=target_program)
    elif suffix in (".mxl", ".musicxml", ".xml"):
        raw, ts, pickup_q = extract_musicxml(path)
    else:
        raise IngestError(f"unsupported file type {suffix}")
    if len(raw) < MIN_NOTES_PER_PIECE:
        raise IngestError(f"too few notes ({len(raw)})")
    q = fit_range(quantize(raw))
    if pickup_q < 0:  # MIDI: infer anacrusis from metric alignment
        first = sorted(ts, key=lambda e: e.offset_q)
        sup = meter_to_supported(first[0].num, first[0].den) if first else ["4_4"]
        bar_len = TIME_SIGNATURES[sup[0]] if sup else 16
        pickup_steps = infer_pickup(q, bar_len)
    else:
        pickup_steps = round(pickup_q * STEPS_PER_QUARTER)
    bars = to_bars(q, ts, pickup_steps)
    piece = Piece(piece_id=piece_id, work_id=work_id, bars=bars, **meta)
    piece.era, piece.register, piece.density, piece.double_stops = infer_controls(piece)
    return piece


def content_hash(piece: Piece, n: int = 256) -> str:
    """Transposition-invariant fingerprint of the opening (for de-duplication)."""
    seq = [(b_i, n_.pos, n_.dur) for b_i, b in enumerate(piece.bars) for n_ in b.notes][:n]
    ps = [n_.pitch for b in piece.bars for n_ in b.notes][:n]
    ivs = [b - a for a, b in zip(ps, ps[1:])]
    return hashlib.sha1(repr((seq, ivs)).encode()).hexdigest()
