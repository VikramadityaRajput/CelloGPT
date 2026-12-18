"""Canonical intermediate representation shared by ingest, augment, and tokenizer.

A `Piece` is a list of `Bar`s on a 16th-note grid. Each bar carries its (supported)
time signature and its notes; each note has an onset position within the bar, a MIDI
pitch, a duration in 16th-note steps (may extend past the bar line), and a velocity bin.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

MIN_PITCH = 36  # C2, open C string
MAX_PITCH = 81  # A5
OPEN_STRINGS = (36, 43, 50, 57)  # C2, G2, D3, A3
STEPS_PER_QUARTER = 4
MAX_DURATION = 32
N_VELOCITY_BINS = 8
DEFAULT_VELOCITY = 4  # ~mf

# Supported meters -> bar length in 16th-note steps.
TIME_SIGNATURES: dict[str, int] = {
    "4_4": 16,
    "3_4": 12,
    "2_4": 8,
    "6_8": 12,
    "3_8": 6,
}
MAX_POSITIONS = 16
STYLES = ("SOLO", "CHAMBER", "SOLO_STRING")
DEFAULT_STYLE = "SOLO"


@dataclass(frozen=True, order=True)
class Note:
    pos: int  # onset within bar, 0..bar_len-1
    pitch: int  # MIDI, MIN_PITCH..MAX_PITCH
    dur: int  # 1..MAX_DURATION
    vel: int = DEFAULT_VELOCITY  # 0..N_VELOCITY_BINS-1


@dataclass
class Bar:
    ts: str
    notes: list[Note] = field(default_factory=list)

    @property
    def length(self) -> int:
        return TIME_SIGNATURES[self.ts]


@dataclass
class Piece:
    piece_id: str
    work_id: str
    bars: list[Bar]
    composer: str = ""
    title: str = ""
    source: str = ""
    license: str = ""
    style: str = DEFAULT_STYLE
    transpose: int = 0

    def pitches(self) -> list[int]:
        return [n.pitch for b in self.bars for n in b.notes]

    def n_notes(self) -> int:
        return sum(len(b.notes) for b in self.bars)

    def to_json(self) -> str:
        d = asdict(self)
        d["bars"] = [{"ts": b.ts, "notes": [[n.pos, n.pitch, n.dur, n.vel] for n in b.notes]} for b in self.bars]
        return json.dumps(d, ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> "Piece":
        d = json.loads(line)
        d["bars"] = [Bar(b["ts"], [Note(*n) for n in b["notes"]]) for b in d["bars"]]
        return cls(**d)
