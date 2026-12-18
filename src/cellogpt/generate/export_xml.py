"""Export decoded REMI-Cello `Piece` objects to MusicXML (and optional MIDI) via music21."""

from __future__ import annotations

from itertools import groupby
from pathlib import Path

from music21 import chord, clef, instrument, key, metadata, meter, note, stream

from cellogpt.data.schema import N_VELOCITY_BINS, STEPS_PER_QUARTER, Piece


def _vel_bin_to_midi(vel_bin: int) -> int:
    # Center of each of the 8 dynamic bins (0..7) in MIDI velocity [1..127]
    return max(1, min(127, int((vel_bin + 0.5) * (128 / N_VELOCITY_BINS))))


def piece_to_score(
    piece: Piece,
    title: str = "CelloGPT Composition",
    composer: str = "CelloGPT",
    estimate_key: bool = True,
) -> stream.Score:
    """Convert a `Piece` on the 16th-note grid into an engraved-ready `music21.stream.Score`.

    - Assigns `music21.instrument.Violoncello()` and explicit Bass Clef.
    - Clips note durations at bar boundaries so every measure sums cleanly to its time signature
      and fills any gaps/trailing space with explicit rests (`measure.isFull`).
    """
    score = stream.Score()
    score.insert(0, metadata.Metadata(title=title, composer=composer))

    part = stream.Part(id="Violoncello")
    part.insert(0, instrument.Violoncello())
    part.insert(0, clef.BassClef())

    prev_ts: str | None = None
    for bar_idx, bar in enumerate(piece.bars, start=1):
        m = stream.Measure(number=bar_idx)
        bar_ql = bar.length / STEPS_PER_QUARTER

        if bar.ts != prev_ts:
            num, den = bar.ts.split("_")
            m.insert(0, meter.TimeSignature(f"{num}/{den}"))
            prev_ts = bar.ts

        # Group notes by onset position (double-stops become music21.chord.Chord)
        sorted_notes = sorted(bar.notes, key=lambda n: (n.pos, n.pitch))
        grouped = [(pos, list(grp)) for pos, grp in groupby(sorted_notes, key=lambda n: n.pos)]

        for g_idx, (pos, grp) in enumerate(grouped):
            if pos >= bar.length:
                continue
            next_pos = grouped[g_idx + 1][0] if g_idx + 1 < len(grouped) else bar.length
            # Clip duration to avoid overlapping the next onset or overflowing the barline
            max_steps = max(1, min(next_pos, bar.length) - pos)
            dur_steps = min(max(n.dur for n in grp), max_steps)
            dur_ql = dur_steps / STEPS_PER_QUARTER
            offset_ql = pos / STEPS_PER_QUARTER
            vel_midi = _vel_bin_to_midi(grp[0].vel)

            if len(grp) == 1:
                el = note.Note(grp[0].pitch, quarterLength=dur_ql)
                el.volume.velocity = vel_midi
            else:
                el = chord.Chord([n.pitch for n in grp], quarterLength=dur_ql)
                el.volume.velocity = vel_midi
            m.insert(offset_ql, el)

        # Fill any gaps and pad partial final measure with rests so bar duration is exact
        m.makeRests(fillGaps=True, inPlace=True, hideRests=False)
        cur_end = float(m.highestTime)
        if cur_end < bar_ql - 1e-6:
            m.insert(cur_end, note.Rest(quarterLength=bar_ql - cur_end))
        elif cur_end == 0.0:
            m.insert(0.0, note.Rest(quarterLength=bar_ql))

        part.append(m)

    score.insert(0, part)

    if estimate_key and piece.n_notes() >= 4:
        try:
            est = score.analyze("key")
            if isinstance(est, key.Key):
                first_m = part.measure(1)
                if first_m is not None:
                    first_m.insert(0, est.asKeySignature())
        except Exception:
            pass

    return score


def export_musicxml(
    piece: Piece,
    out_path: str | Path,
    title: str = "CelloGPT Composition",
    composer: str = "CelloGPT",
    also_midi: bool = False,
) -> Path:
    """Write `.musicxml` (and optionally sibling `.mid`) for a decoded `Piece`."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    score = piece_to_score(piece, title=title, composer=composer)
    score.write("musicxml", fp=str(path))
    if also_midi:
        score.write("midi", fp=str(path.with_suffix(".mid")))
    return path
