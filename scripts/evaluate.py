"""CLI: evaluate a checkpoint on val PPL and compare raw vs. playability-constrained samples.

Usage:
    python scripts/evaluate.py --checkpoint checkpoints/best_val.pt --out outputs/eval_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cellogpt.config import config_from_dict
from cellogpt.data.schema import Piece
from cellogpt.data.tokenizer import RemiCelloTokenizer
from cellogpt.eval import compute_corpus_metrics, compute_val_perplexity
from cellogpt.generate import ConstraintConfig, SamplingConfig, generate_tokens, make_seed_prompt
from cellogpt.model import CelloGPT
from cellogpt.train import TokenShardDataset, resolve_device


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--shards-dir", type=Path, default=Path("data/shards"))
    ap.add_argument("--val-jsonl", type=Path, default=Path("data/processed/val.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("outputs/eval_report.json"))
    ap.add_argument("--num-samples", type=int, default=8)
    ap.add_argument("--max-bars", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.92)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    device = resolve_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = config_from_dict(ckpt["config"])
    model = CelloGPT(cfg.model).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    tok = RemiCelloTokenizer()

    # 1. Exact validation perplexity on non-overlapping val chunks
    val_ds = TokenShardDataset(args.shards_dir / "val.pt", seq_len=cfg.model.max_seq_len, random_crop=False)
    val_loss, val_ppl = compute_val_perplexity(model, val_ds, batch_size=cfg.train.micro_batch_size, device=device)

    # 2. Validation corpus reference metrics
    val_pieces = [Piece.from_json(l) for l in args.val_jsonl.read_text().splitlines() if l.strip()]
    val_metrics = compute_corpus_metrics(val_pieces)

    # 3. Generate raw vs. constrained samples across diverse seed motifs
    motifs = ["c_major", "d_minor", "g_major", "a_minor"]
    raw_pieces, raw_streams = [], []
    con_pieces, con_streams = [], []

    for i in range(args.num_samples):
        prompt = make_seed_prompt(tok, motif=motifs[i % len(motifs)], ts="4_4", style="SOLO")
        scfg = SamplingConfig(
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            max_bars=args.max_bars,
            seed=args.seed + i,
        )

        raw_ids = generate_tokens(model, tok, prompt, sampling_cfg=scfg, constraint_cfg=ConstraintConfig(enabled=False))
        raw_streams.append(raw_ids)
        raw_pieces.append(tok.decode(raw_ids, strict=False, piece_id=f"raw_{i}"))

        con_ids = generate_tokens(model, tok, prompt, sampling_cfg=scfg, constraint_cfg=ConstraintConfig(enabled=True))
        con_streams.append(con_ids)
        con_pieces.append(tok.decode(con_ids, strict=False, piece_id=f"constrained_{i}"))

    raw_metrics = compute_corpus_metrics(raw_pieces, token_streams=raw_streams, tok=tok)
    con_metrics = compute_corpus_metrics(con_pieces, token_streams=con_streams, tok=tok)

    val_ent = float(val_metrics["pitch_class_entropy"])
    con_ent = float(con_metrics["pitch_class_entropy"])
    entropy_rel_diff = abs(con_ent - val_ent) / val_ent if val_ent > 0 else 0.0

    report = {
        "checkpoint": str(args.checkpoint),
        "step": int(ckpt.get("step", -1)),
        "num_parameters": model.num_parameters(),
        "val_loss": round(val_loss, 5),
        "val_ppl": round(val_ppl, 4),
        "val_corpus": val_metrics,
        "raw_samples": raw_metrics,
        "constrained_samples": con_metrics,
        "kpi_checks": {
            "val_ppl_lt_8": val_ppl < 8.0,
            "constrained_oor_eq_0": con_metrics["out_of_range_rate"] == 0.0,
            "constrained_rhythm_ge_98pct": con_metrics["rhythm_validity_rate"] >= 0.98,
            "constrained_entropy_within_15pct": entropy_rel_diff <= 0.15,
            "constrained_steps_le_7_ge_85pct": con_metrics["interval_le_7_rate"] >= 0.85,
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved evaluation report -> {args.out}")
    print(f"  val_ppl={val_ppl:.3f} | raw grammar={raw_metrics['grammar_validity_rate']:.1%} -> constrained={con_metrics['grammar_validity_rate']:.1%}")
    print(f"  step<=7: val={val_metrics['interval_le_7_rate']:.1%} | raw={raw_metrics['interval_le_7_rate']:.1%} | constrained={con_metrics['interval_le_7_rate']:.1%}")
    print(f"  entropy: val={val_ent:.3f} | raw={raw_metrics['pitch_class_entropy']:.3f} | constrained={con_ent:.3f}")


if __name__ == "__main__":
    main()
