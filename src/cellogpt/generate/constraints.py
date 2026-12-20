"""Playability constraints applied directly to raw logits prior to softmax (PRD §7.2).

Enforces:
  1. REMI-Cello finite-state-machine (FSM) grammar masking (including monotonic POS < bar_len)
  2. Hard pitch range masking: MIDI [36, 81] (C2-A5) -> -inf outside
  3. Interval leap penalty: >12 semitones (-2.5), >19 semitones (-6.0), with open-string exceptions
  4. Double-stop cap: at most 2 simultaneous pitches at one <POS_k>, penalizing >16 semitones
     unless one note is an open string (C2=36, G2=43, D3=50, A3=57)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from cellogpt.data.schema import MAX_PITCH, MIN_PITCH, OPEN_STRINGS, TIME_SIGNATURES
from cellogpt.data.tokenizer import RemiCelloTokenizer

OPEN_STRING_SET = frozenset(OPEN_STRINGS)


@dataclass
class ConstraintConfig:
    enabled: bool = True
    enable_fsm: bool = True
    enable_range_mask: bool = True
    enable_leap_penalty: bool = True
    enable_double_stop_cap: bool = True
    enable_repeat_penalty: bool = True
    enable_rhythm_anti_loop: bool = True
    min_pitch: int = MIN_PITCH
    max_pitch: int = MAX_PITCH
    leap_penalty: float = 2.5
    extreme_leap_penalty: float = 6.0
    double_stop_wide_penalty: float = 4.0
    max_pitch_repeats: int = 2
    repeat_penalty: float = 2.5
    rhythm_loop_penalty: float = 2.5
    max_consecutive_double_stops: int = 2
    double_stop_boost: float = 0.0
    max_concurrent_pitches: int = 2
    min_bars_before_eos: int = 4


class CelloConstraintState:
    """Stateful logit processor enforcing REMI-Cello grammar and physical cello playability."""

    def __init__(self, tok: RemiCelloTokenizer, cfg: ConstraintConfig | None = None) -> None:
        self.tok = tok
        self.cfg = cfg if cfg is not None else ConstraintConfig()

        # FSM states: START, AFTER_STYLE, AFTER_BAR, AFTER_TS, AFTER_POS, AFTER_PITCH, AFTER_DUR, AFTER_VEL
        self.state: str = "START"
        self.cur_ts: str = "4_4"
        self.bar_len: int = TIME_SIGNATURES[self.cur_ts]
        self.bar_count: int = 0
        self.cur_pos: int | None = None
        self.pitches_at_pos: list[int] = []
        self.last_pitch: int | None = None
        self.consecutive_pitch_count: int = 0
        self.consecutive_double_stops: int = 0
        self.cur_bar_rhythm: list[tuple[int, int]] = []  # (pos, dur) pairs in current bar
        self.prev_bar_rhythms: list[tuple[tuple[int, int], ...]] = []  # last 2 completed bars

        # Precompute pitch token ID -> MIDI pitch map
        self._pitch_id_to_midi: dict[int, int] = {
            tid: int(tok.parse(tid).value) for tid in tok.ranges["PITCH"]
        }

    def feed_prompt(self, token_ids: list[int]) -> None:
        for tid in token_ids:
            self.advance(int(tid))

    def advance(self, token_id: int) -> None:
        tok = self.tok.parse(token_id)
        k = tok.kind
        if k in ("PAD", "BOS", "UNK"):
            return
        if k == "EOS":
            self.state = "END"
            return
        if k == "STYLE":
            self.state = "AFTER_STYLE"
        elif k == "ERA":
            self.state = "AFTER_ERA"
        elif k == "REG":
            self.state = "AFTER_REG"
        elif k == "DENS":
            self.state = "AFTER_DENS"
        elif k == "DS":
            self.state = "AFTER_DS"
        elif k == "BAR":
            if self.bar_count > 0:
                self.prev_bar_rhythms.append(tuple(self.cur_bar_rhythm))
                if len(self.prev_bar_rhythms) > 2:
                    self.prev_bar_rhythms.pop(0)
            self.cur_bar_rhythm = []
            self.bar_count += 1
            self.cur_pos = None
            self.pitches_at_pos = []
            self.state = "AFTER_BAR"
        elif k == "TS":
            self.cur_ts = str(tok.value)
            self.bar_len = TIME_SIGNATURES[self.cur_ts]
            self.state = "AFTER_TS"
        elif k == "POS":
            if len(self.pitches_at_pos) >= 2:
                self.consecutive_double_stops += 1
            elif len(self.pitches_at_pos) == 1:
                self.consecutive_double_stops = 0
            self.cur_pos = int(tok.value)
            self.pitches_at_pos = []
            self.state = "AFTER_POS"
        elif k == "PITCH":
            p = int(tok.value)
            # Only update consecutive-repeat counter on the first pitch of a new onset
            if not self.pitches_at_pos:
                if p == self.last_pitch:
                    self.consecutive_pitch_count += 1
                else:
                    self.consecutive_pitch_count = 1
            self.pitches_at_pos.append(p)
            self.last_pitch = p
            self.state = "AFTER_PITCH"
        elif k == "DUR":
            if self.cur_pos is not None and len(self.pitches_at_pos) == 1:
                self.cur_bar_rhythm.append((self.cur_pos, int(tok.value)))
            self.state = "AFTER_DUR"
        elif k == "VEL":
            self.state = "AFTER_VEL"

    def _allowed_tokens(self) -> list[int]:
        t = self.tok
        allowed: list[int] = []
        can_eos = self.bar_count >= self.cfg.min_bars_before_eos

        if self.state == "START":
            allowed.extend(t.ranges["STYLE"])
            allowed.append(t.bar_id)
        elif self.state == "AFTER_STYLE":
            allowed.extend(t.ranges["ERA"])
            allowed.append(t.bar_id)
        elif self.state == "AFTER_ERA":
            allowed.extend(t.ranges["REG"])
        elif self.state == "AFTER_REG":
            allowed.extend(t.ranges["DENS"])
        elif self.state == "AFTER_DENS":
            allowed.extend(t.ranges["DS"])
        elif self.state == "AFTER_DS":
            allowed.append(t.bar_id)
        elif self.state == "AFTER_BAR":
            allowed.extend(t.ranges["TS"])
            allowed.extend(t.pos_id(p) for p in range(self.bar_len))
            allowed.append(t.bar_id)
            if can_eos:
                allowed.append(t.eos_id)
        elif self.state == "AFTER_TS":
            allowed.extend(t.pos_id(p) for p in range(self.bar_len))
            allowed.append(t.bar_id)
        elif self.state == "AFTER_POS":
            allowed.extend(t.ranges["PITCH"])
        elif self.state == "AFTER_PITCH":
            allowed.extend(t.ranges["DUR"])
        elif self.state in ("AFTER_DUR", "AFTER_VEL"):
            if self.state == "AFTER_DUR":
                allowed.extend(t.ranges["VEL"])
            # Next onset strictly after cur_pos within current bar
            start_pos = (self.cur_pos + 1) if self.cur_pos is not None else 0
            allowed.extend(t.pos_id(p) for p in range(start_pos, self.bar_len))
            # Optional double-stop at the same onset
            if (
                self.cur_pos is not None
                and (not self.cfg.enable_double_stop_cap or len(self.pitches_at_pos) < self.cfg.max_concurrent_pitches)
            ):
                taken = set(self.pitches_at_pos)
                allowed.extend(
                    tid for tid, midi in self._pitch_id_to_midi.items() if midi not in taken
                )
            allowed.append(t.bar_id)
            if can_eos:
                allowed.append(t.eos_id)
        else:  # END
            allowed.append(t.eos_id)

        return allowed

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        """Return a modified copy of 1D logits `(vocab_size,)` with constraints applied."""
        out = logits.clone()
        vocab_n = len(self.tok)

        # Always mask unused padding slots beyond real vocab and special non-emittable tokens
        if out.size(-1) > vocab_n:
            out[vocab_n:] = float("-inf")
        out[self.tok.pad_id] = float("-inf")
        out[self.tok.bos_id] = float("-inf")
        out[self.tok.unk_id] = float("-inf")

        if not self.cfg.enabled:
            return out

        # 1. FSM grammar mask
        if self.cfg.enable_fsm:
            mask = torch.full_like(out, float("-inf"))
            allowed = self._allowed_tokens()
            if allowed:
                idx = torch.tensor(allowed, dtype=torch.long, device=out.device)
                mask[idx] = out[idx]
            out = mask

        # 2. Hard range masking: [min_pitch, max_pitch] (C2-A5)
        if self.cfg.enable_range_mask:
            for tid, midi in self._pitch_id_to_midi.items():
                if midi < self.cfg.min_pitch or midi > self.cfg.max_pitch:
                    out[tid] = float("-inf")

        # 3 & 4. Leap penalty and double-stop interval penalty on candidate PITCH tokens
        in_double_stop = self.state in ("AFTER_DUR", "AFTER_VEL") and len(self.pitches_at_pos) >= 1
        for tid, midi in self._pitch_id_to_midi.items():
            if not torch.isfinite(out[tid]):
                continue
            if in_double_stop and self.cfg.enable_double_stop_cap:
                if (
                    len(self.pitches_at_pos) >= self.cfg.max_concurrent_pitches
                    or self.consecutive_double_stops >= self.cfg.max_consecutive_double_stops
                    or midi in self.pitches_at_pos
                ):
                    out[tid] = float("-inf")
                    continue
                p0 = self.pitches_at_pos[0]
                interval = abs(midi - p0)
                if interval > 16 and midi not in OPEN_STRING_SET and p0 not in OPEN_STRING_SET:
                    out[tid] = out[tid] - self.cfg.double_stop_wide_penalty
                elif self.cfg.double_stop_boost > 0.0 and interval in (3, 4, 5, 7, 8, 9, 12) and (self.cur_pos in (0, 4, 8, 12)):
                    # Gently boost playable consonant double stops (3rds, 4ths, 5ths, 6ths, octaves) on strong beats
                    out[tid] = out[tid] + self.cfg.double_stop_boost
            elif self.cfg.enable_leap_penalty and self.last_pitch is not None and midi not in OPEN_STRING_SET:
                jump = abs(midi - self.last_pitch)
                if jump > 19:
                    out[tid] = out[tid] - self.cfg.extreme_leap_penalty
                elif jump > 12:
                    out[tid] = out[tid] - self.cfg.leap_penalty

        # 5. Consecutive same-pitch repetition penalty (breaks Trommelbass / degeneration loops)
        if (
            self.cfg.enable_repeat_penalty
            and not in_double_stop
            and self.last_pitch is not None
            and self.consecutive_pitch_count >= self.cfg.max_pitch_repeats
        ):
            rep_tid = self.tok.pitch_id(self.last_pitch)
            if torch.isfinite(out[rep_tid]):
                excess = self.consecutive_pitch_count - self.cfg.max_pitch_repeats + 1
                out[rep_tid] = out[rep_tid] - (self.cfg.repeat_penalty * excess)

        # 6. Bar-rhythm anti-loop: if the last 2 bars shared an identical (pos, dur) template
        #    and the current bar is copying it again, penalize the matching next POS/DUR token.
        if (
            self.cfg.enable_rhythm_anti_loop
            and len(self.prev_bar_rhythms) == 2
            and self.prev_bar_rhythms[0] == self.prev_bar_rhythms[1]
            and len(self.prev_bar_rhythms[1]) > 0
        ):
            template = self.prev_bar_rhythms[1]
            k_idx = len(self.cur_bar_rhythm)
            if tuple(self.cur_bar_rhythm) == template[:k_idx] and k_idx < len(template):
                next_pos, next_dur = template[k_idx]
                if self.state in ("AFTER_BAR", "AFTER_TS", "AFTER_DUR", "AFTER_VEL"):
                    pos_tid = self.tok.pos_id(next_pos)
                    if torch.isfinite(out[pos_tid]):
                        out[pos_tid] = out[pos_tid] - self.cfg.rhythm_loop_penalty
                elif self.state == "AFTER_PITCH" and self.cur_pos == next_pos:
                    dur_tid = self.tok.dur_id(next_dur)
                    if torch.isfinite(out[dur_tid]):
                        out[dur_tid] = out[dur_tid] - self.cfg.rhythm_loop_penalty

        return out
