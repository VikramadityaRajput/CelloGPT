"""REMI-Cello tokenizer: deterministic Piece <-> token-id stream.

Grammar (one piece):
    <BOS> ( <BAR> [<TS_x>] ( <POS_k> ( <PITCH_p> <DUR_d> [<VEL_v>] )+ )* )* <EOS>

- `<TS_x>` is emitted on the first bar and whenever the meter changes.
- Notes sharing an onset (double stops) share one `<POS_k>`, ordered low -> high pitch.
- `<VEL_v>` is emitted only when the dynamic bin changes (first note always carries one).
- An empty bar (full-bar rest) is just `<BAR>`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from .schema import (
    DEFAULT_STYLE,
    DENSITIES,
    DOUBLE_STOPS,
    ERAS,
    MAX_DURATION,
    MAX_PITCH,
    MAX_POSITIONS,
    MIN_PITCH,
    N_VELOCITY_BINS,
    REGISTERS,
    STYLES,
    TIME_SIGNATURES,
    Bar,
    Note,
    Piece,
)

PAD, BOS, EOS, UNK = "<PAD>", "<BOS>", "<EOS>", "<UNK>"
BAR = "<BAR>"


def _build_vocab() -> list[str]:
    toks = [PAD, BOS, EOS, UNK, BAR]
    toks += [f"<STYLE_{s}>" for s in STYLES]
    toks += [f"<ERA_{e}>" for e in ERAS]
    toks += [f"<REG_{r}>" for r in REGISTERS]
    toks += [f"<DENS_{d}>" for d in DENSITIES]
    toks += [f"<DS_{x}>" for x in DOUBLE_STOPS]
    toks += [f"<TS_{ts}>" for ts in TIME_SIGNATURES]
    toks += [f"<POS_{i}>" for i in range(MAX_POSITIONS)]
    toks += [f"<PITCH_{p}>" for p in range(MIN_PITCH, MAX_PITCH + 1)]
    toks += [f"<DUR_{d}>" for d in range(1, MAX_DURATION + 1)]
    toks += [f"<VEL_{v}>" for v in range(N_VELOCITY_BINS)]
    return toks


@dataclass(frozen=True)
class Token:
    kind: str  # PAD/BOS/EOS/UNK/BAR/TS/POS/PITCH/DUR/VEL
    value: int | str | None = None


class RemiCelloTokenizer:
    def __init__(self) -> None:
        self.itos: list[str] = _build_vocab()
        self.stoi: dict[str, int] = {t: i for i, t in enumerate(self.itos)}
        self.pad_id, self.bos_id, self.eos_id, self.unk_id = (self.stoi[t] for t in (PAD, BOS, EOS, UNK))
        self.bar_id = self.stoi[BAR]
        # Contiguous id ranges per category (used by constrained decoding).
        self.ranges: dict[str, range] = {}
        for kind in ("STYLE", "ERA", "REG", "DENS", "DS", "TS", "POS", "PITCH", "DUR", "VEL"):
            ids = [i for i, t in enumerate(self.itos) if t.startswith(f"<{kind}_")]
            self.ranges[kind] = range(ids[0], ids[-1] + 1)

    def __len__(self) -> int:
        return len(self.itos)

    # ---- id helpers -------------------------------------------------------------
    def style_id(self, style: str) -> int:
        return self.stoi[f"<STYLE_{style}>"]

    def era_id(self, era: str) -> int:
        return self.stoi[f"<ERA_{era}>"]

    def reg_id(self, reg: str) -> int:
        return self.stoi[f"<REG_{reg}>"]

    def dens_id(self, dens: str) -> int:
        return self.stoi[f"<DENS_{dens}>"]

    def ds_id(self, ds: str) -> int:
        return self.stoi[f"<DS_{ds}>"]

    def ts_id(self, ts: str) -> int:
        return self.stoi[f"<TS_{ts}>"]

    def pos_id(self, pos: int) -> int:
        return self.stoi[f"<POS_{pos}>"]

    def pitch_id(self, pitch: int) -> int:
        return self.stoi[f"<PITCH_{pitch}>"]

    def dur_id(self, dur: int) -> int:
        return self.stoi[f"<DUR_{dur}>"]

    def vel_id(self, vel: int) -> int:
        return self.stoi[f"<VEL_{vel}>"]

    def parse(self, idx: int) -> Token:
        if not 0 <= idx < len(self.itos):
            return Token("UNK")
        s = self.itos[idx][1:-1]
        if s in ("PAD", "BOS", "EOS", "UNK", "BAR"):
            return Token(s)
        kind, _, val = s.partition("_")
        return Token(kind, val if kind in ("TS", "STYLE", "ERA", "REG", "DENS", "DS") else int(val))

    # ---- encode -----------------------------------------------------------------
    def encode(self, piece: Piece, add_bos: bool = True, add_eos: bool = True) -> list[int]:
        out: list[int] = [self.bos_id] if add_bos else []
        out.extend([
            self.style_id(piece.style),
            self.era_id(piece.era),
            self.reg_id(piece.register),
            self.dens_id(piece.density),
            self.ds_id(piece.double_stops),
        ])
        cur_ts: str | None = None
        cur_vel: int | None = None
        for bar in piece.bars:
            out.append(self.bar_id)
            if bar.ts != cur_ts:
                out.append(self.ts_id(bar.ts))
                cur_ts = bar.ts
            notes = sorted(bar.notes, key=lambda n: (n.pos, n.pitch))
            for pos, group in groupby(notes, key=lambda n: n.pos):
                if not 0 <= pos < bar.length:
                    raise ValueError(f"{piece.piece_id}: onset {pos} outside bar of length {bar.length}")
                out.append(self.pos_id(pos))
                for n in group:
                    out.append(self.pitch_id(n.pitch))
                    out.append(self.dur_id(n.dur))
                    if n.vel != cur_vel:
                        out.append(self.vel_id(n.vel))
                        cur_vel = n.vel
        if add_eos:
            out.append(self.eos_id)
        return out

    # ---- decode -----------------------------------------------------------------
    def decode(self, ids: list[int], strict: bool = False, piece_id: str = "decoded") -> Piece:
        """Rebuild a Piece. Non-strict mode skips grammar violations (for model output)."""
        bars: list[Bar] = []
        style = DEFAULT_STYLE
        era, register, density, double_stops = "ROMANTIC", "MID", "MID", "NO"
        cur_ts = "4_4"
        cur_vel: int | None = None
        pos: int | None = None
        pending_pitch: int | None = None
        last_note_idx: int | None = None  # index into bars[-1].notes of last note (for VEL)

        def bad(msg: str) -> None:
            if strict:
                raise ValueError(f"Invalid token stream: {msg}")

        for i, idx in enumerate(ids):
            tok = self.parse(idx)
            k = tok.kind
            if k in ("PAD", "BOS"):
                continue
            if k == "EOS":
                break
            if k in ("STYLE", "ERA", "REG", "DENS", "DS"):
                if bars:
                    bad(f"{k} after BAR at {i}")
                    continue
                val = str(tok.value)
                if k == "STYLE":
                    style = val
                elif k == "ERA":
                    era = val
                elif k == "REG":
                    register = val
                elif k == "DENS":
                    density = val
                elif k == "DS":
                    double_stops = val
                continue
            if k == "BAR":
                if pending_pitch is not None:
                    bad(f"pitch without duration before BAR at {i}")
                bars.append(Bar(cur_ts))
                pos, pending_pitch, last_note_idx = None, None, None
            elif k == "TS":
                if not bars or bars[-1].notes or pos is not None:
                    bad(f"TS not directly after BAR at {i}")
                    continue
                cur_ts = str(tok.value)
                bars[-1].ts = cur_ts
            elif k == "POS":
                if not bars or pending_pitch is not None:
                    bad(f"misplaced POS at {i}")
                    continue
                if int(tok.value) >= bars[-1].length:
                    bad(f"POS {tok.value} exceeds bar length at {i}")
                    continue
                pos = int(tok.value)
                pending_pitch = None
            elif k == "PITCH":
                if pos is None or pending_pitch is not None:
                    bad(f"misplaced PITCH at {i}")
                    continue
                pending_pitch = int(tok.value)
            elif k == "DUR":
                if pending_pitch is None:
                    bad(f"DUR without PITCH at {i}")
                    continue
                vel = cur_vel if cur_vel is not None else -1
                bars[-1].notes.append(Note(pos, pending_pitch, int(tok.value), vel))
                last_note_idx = len(bars[-1].notes) - 1
                pending_pitch = None
            elif k == "VEL":
                if last_note_idx is None or pending_pitch is not None:
                    bad(f"misplaced VEL at {i}")
                    continue
                cur_vel = int(tok.value)
                n = bars[-1].notes[last_note_idx]
                bars[-1].notes[last_note_idx] = Note(n.pos, n.pitch, n.dur, cur_vel)
            else:
                bad(f"unknown token {idx} at {i}")

        # Notes decoded before any VEL token get the default bin.
        from .schema import DEFAULT_VELOCITY

        for b in bars:
            b.notes = [n if n.vel >= 0 else Note(n.pos, n.pitch, n.dur, DEFAULT_VELOCITY) for n in b.notes]
        return Piece(
            piece_id=piece_id,
            work_id=piece_id,
            bars=bars,
            style=style,
            era=era,
            register=register,
            density=density,
            double_stops=double_stops,
        )

    # ---- persistence ------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"itos": self.itos}, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "RemiCelloTokenizer":
        tok = cls()
        saved = json.loads(Path(path).read_text())["itos"]
        if saved != tok.itos:
            raise ValueError("Saved vocab does not match current tokenizer definition")
        return tok
