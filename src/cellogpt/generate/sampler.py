"""KV-cached autoregressive sampler with temperature, top-k, top-p, and playability constraints."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from cellogpt.data.schema import DEFAULT_VELOCITY, Bar, Note, Piece
from cellogpt.data.tokenizer import RemiCelloTokenizer
from cellogpt.generate.constraints import CelloConstraintState, ConstraintConfig
from cellogpt.model import CelloGPT


@dataclass
class SamplingConfig:
    temperature: float = 0.9
    top_k: int = 40
    top_p: float = 0.92
    max_bars: int = 32
    max_new_tokens: int = 1024
    seed: int | None = None


def make_seed_prompt(
    tok: RemiCelloTokenizer,
    motif: str = "c_major",
    ts: str = "4_4",
    style: str = "SOLO",
) -> list[int]:
    """Build a short musical seed motif prompt (without <EOS>) to prime generation."""
    motifs: dict[str, list[tuple[int, int, int]]] = {
        # (pos, midi_pitch, dur) — idiomatic solo cello openings
        "c_major": [(0, 36, 2), (2, 43, 2), (4, 52, 2), (6, 55, 2)],
        "d_minor": [(0, 38, 2), (2, 45, 2), (4, 53, 2), (6, 57, 2)],
        "g_major": [(0, 43, 2), (2, 50, 2), (4, 59, 2), (6, 57, 2)],
        "a_minor": [(0, 45, 4), (4, 52, 2), (6, 57, 2)],
        # Expressive mixed-rhythm & virtuosic openings (avoid motoric straight-8th priming)
        "romantic_cantabile": [
            (0, 38, 6), (6, 45, 2), (8, 53, 4), (12, 52, 1), (13, 53, 1), (14, 55, 2),
        ],
        "concerto_heroic": [
            (0, 36, 4), (0, 43, 4), (4, 52, 2), (6, 55, 1), (7, 57, 1), (8, 60, 6), (14, 59, 2),
        ],
        "elegy_3_4": [
            (0, 45, 6), (6, 48, 2), (8, 52, 3), (11, 53, 1),
        ],
        "baroque_16ths": [
            (0, 43, 1), (1, 50, 1), (2, 59, 1), (3, 57, 1), (4, 59, 1), (5, 50, 1), (6, 59, 1), (7, 50, 1),
        ],
        "empty": [],
    }
    if motif not in motifs:
        raise ValueError(f"Unknown motif '{motif}'; choose from {sorted(motifs)}")

    notes = [Note(pos, pitch, dur, DEFAULT_VELOCITY) for pos, pitch, dur in motifs[motif]]
    piece = Piece(piece_id="prompt", work_id="prompt", bars=[Bar(ts, notes)], style=style)
    return tok.encode(piece, add_bos=True, add_eos=False)


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.9,
    top_k: int = 40,
    top_p: float = 0.92,
    generator: torch.Generator | None = None,
) -> int:
    """Sample one token ID from 1D logits `(V,)` using temperature, top-k, and nucleus (top-p)."""
    if temperature <= 0.0:
        return int(torch.argmax(logits).item())

    scaled = logits.float() / temperature

    if top_k > 0:
        k = min(top_k, int(torch.isfinite(scaled).sum().item()))
        if k > 0:
            top_vals, _ = torch.topk(scaled, k)
            scaled = scaled.masked_fill(scaled < top_vals[-1], float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        # Keep the first token that pushes cumulative mass past top_p
        remove = cum_probs > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        scaled = torch.full_like(scaled, float("-inf")).scatter(0, sorted_idx, sorted_logits)

    probs = F.softmax(scaled, dim=-1)
    if not torch.isfinite(probs).all() or probs.sum() <= 0:
        return int(torch.argmax(logits).item())
    # Sample on CPU if a CPU generator is supplied (MPS does not support CPU generators)
    probs_cpu = probs.cpu()
    return int(torch.multinomial(probs_cpu, num_samples=1, generator=generator).item())


@torch.no_grad()
def generate_tokens(
    model: CelloGPT,
    tok: RemiCelloTokenizer,
    prompt_ids: list[int],
    sampling_cfg: SamplingConfig | None = None,
    constraint_cfg: ConstraintConfig | None = None,
) -> list[int]:
    """Autoregressively generate a REMI-Cello token stream using KV-cache."""
    scfg = sampling_cfg if sampling_cfg is not None else SamplingConfig()
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    gen = torch.Generator(device="cpu")
    if scfg.seed is not None:
        gen.manual_seed(scfg.seed)
    else:
        gen.seed()

    state = CelloConstraintState(tok, constraint_cfg)
    state.feed_prompt(prompt_ids)

    generated = list(prompt_ids)
    max_total = min(model.cfg.max_seq_len, len(prompt_ids) + scfg.max_new_tokens)

    # Prefill KV-cache on the prompt
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    logits, _, kvs = model(idx, use_cache=True)
    next_logits = logits[0, -1]

    while len(generated) < max_total:
        constrained = state.apply(next_logits)
        next_id = sample_next_token(
            constrained,
            temperature=scfg.temperature,
            top_k=scfg.top_k,
            top_p=scfg.top_p,
            generator=gen,
        )

        # Stop cleanly right before starting bar max_bars + 1
        if next_id == tok.bar_id and state.bar_count >= scfg.max_bars:
            generated.append(tok.eos_id)
            break

        generated.append(next_id)
        state.advance(next_id)

        if next_id == tok.eos_id:
            break
        if len(generated) >= max_total:
            break

        step_idx = torch.tensor([[next_id]], dtype=torch.long, device=device)
        logits, _, kvs = model(step_idx, past_kvs=kvs, use_cache=True)
        next_logits = logits[0, -1]

    if was_training:
        model.train()
    return generated
